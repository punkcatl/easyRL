"""World-model learner: k-step autoregressive fit on logged replay windows (paper Eq. 1).

``L_WM(ω) = E_B Σ_{j=1..k} [ ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ō̂_j − ō_j‖² + BCE(d̂_j, d_j) ]``

The rollout is seeded at the logged state ``ŝ_0 = s_0`` and driven by the logged
(executed, noisy) actions. Our reward, observation and termination heads are
analytic (see ``representation.py``), so only the state term remains.

What the paper does not specify follows the official ``wm_learner.py``:

- **Which channels the state term scores, and how they are weighted.** The scored
  groups are the integrated root pose (position, and rotation as ``sqrt(1/2)``-scaled
  matrix entries so the squared difference ≈ θ² in radians) and the joint positions
  and velocities. ``z``, ``g_b`` and the root twist are not scored: they follow from
  the integrated pose. Each group is weighted by Bryson's rule, ``1 / nominal_error²``,
  and the per-step loss is the width-weighted average
  ``Σ_g mse_g · w_g · width_g / Σ_g width_g``. This normalized per-step error is also
  the "prediction error normalized by a predefined nominal error" of Figure 3(c).
- Windows come from ``ReplayBuffer.sample``, which never crosses a reset; the last
  row may be the pre-terminal state of a fall, which is a valid target.

Where the paper is explicit we follow it: ``k = 8`` *predicted* steps (windows of
``k + 1`` rows) and the loss *summed* over the k steps. The official code samples
windows of 8 rows and predicts 7 steps, averaging over them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat

from g1_supermimic.runner.replay_buffer import ReplayBuffer
from g1_supermimic.wm.representation import GenCoordRepresentation

# Official ``WorldModelLearnerCfg`` nominal errors for the gencoord representation.
LOSS_GROUP_NOMINAL: dict[str, float] = {
  "root_pos": 0.01,  # m
  "root_ori": 0.02,  # rad
  "joint_pos": 0.1,  # rad
  "joint_vel": 3.14,  # rad/s
}


@dataclass
class WorldModelLearnerCfg:
  lr: float = 2e-4  # paper Table A.5 (one GPU)
  num_batches: int = 10  # "10 batches of 2048 windows per update"
  batch_size: int = 2048
  horizon: int = 8  # k, predicted steps per window (paper §3.2)
  max_grad_norm: float = 1.0


def loss_blocks(rep: GenCoordRepresentation, rep_state: torch.Tensor, aux: torch.Tensor) -> dict[str, torch.Tensor]:
  """The channel groups the state loss scores, in ``LOSS_GROUP_NOMINAL`` order."""
  _, _, _, _, qj, vj = rep.split_rep_state(rep_state)
  rot = matrix_from_quat(aux[..., 3:7]).flatten(-2, -1) * math.sqrt(0.5)
  return {"root_pos": aux[..., :3], "root_ori": rot, "joint_pos": qj, "joint_vel": vj}


class WorldModelLearner:
  def __init__(self, dynamics: nn.Module, representation: GenCoordRepresentation, cfg: WorldModelLearnerCfg) -> None:
    self.dynamics = dynamics
    self.rep = representation
    self.cfg = cfg
    self.params = [p for p in dynamics.parameters() if p.requires_grad]
    self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr)
    self.weights = {k: 1.0 / v ** 2 for k, v in LOSS_GROUP_NOMINAL.items()}

  # --- core pieces -------------------------------------------------------------------------

  def rollout(self, full_state0: torch.Tensor, actions: torch.Tensor, sim_ctx: torch.Tensor):
    """Autoregressive k-step prediction from ``s_0`` on logged actions ``(B, k, A)``.

    Returns predicted ``(rep_states, aux_states)`` for steps ``1..k``, each ``(B, k, ·)``.
    """
    aux, rep_state = self.rep.aux_state(full_state0), self.rep.represent(full_state0)
    reps, auxs = [], []
    for j in range(actions.shape[1]):
      aux, rep_state = self.dynamics(rep_state, actions[:, j], aux, sim_ctx)
      reps.append(rep_state)
      auxs.append(aux)
    return torch.stack(reps, 1), torch.stack(auxs, 1)

  def state_loss(self, pred_rep, pred_aux, gt_rep, gt_aux) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Σ_j L_j, [L_1..L_k])`` with ``L_j`` the Bryson-weighted, width-averaged squared error of step j."""
    pb, gb = loss_blocks(self.rep, pred_rep, pred_aux), loss_blocks(self.rep, gt_rep, gt_aux)
    per_step = 0.0
    total_width = 0
    self._group_mse = {}
    for name in LOSS_GROUP_NOMINAL:
      sq = (pb[name] - gb[name]) ** 2  # (B, k, width)
      width = sq.shape[-1]
      mse_step = sq.mean(dim=(0, 2))  # (k,)
      self._group_mse[name] = mse_step.mean().detach()
      per_step = per_step + mse_step * self.weights[name] * width
      total_width += width
    per_step = per_step / total_width
    return per_step.sum(), per_step

  def _window_loss(self, window) -> tuple[torch.Tensor, torch.Tensor]:
    k = self.cfg.horizon
    states = window["state"]  # (B, k+1, D)
    pred_rep, pred_aux = self.rollout(states[:, 0], window["action"][:, :k], window["sim_ctx"][:, 0])
    gt = states[:, 1:]
    return self.state_loss(pred_rep, pred_aux, self.rep.represent(gt), self.rep.aux_state(gt))

  # --- training ----------------------------------------------------------------------------

  def update(self, buffer: ReplayBuffer) -> dict[str, float]:
    """One world-model update: ``num_batches`` Adam steps, each on ``batch_size`` fresh windows."""
    self.dynamics.train()
    stats: dict[str, float] = {}
    for _ in range(self.cfg.num_batches):
      window = buffer.sample(self.cfg.horizon + 1, self.cfg.batch_size)
      loss, per_step = self._window_loss(window)
      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
      self.optimizer.step()
      step = {"Loss/state": per_step.mean().item(), "Loss/sum": loss.item(), "Grad/norm": grad_norm.item(),
              **{f"Loss/{k}": v.item() for k, v in self._group_mse.items()}}
      for k, v in step.items():
        stats[k] = stats.get(k, 0.0) + v / self.cfg.num_batches
    return stats

  def update_normalization_from(self, buffer: ReplayBuffer, num_rows: int = 65536) -> None:
    """Update the dynamics input normalizers from rows of the buffer."""
    rows = buffer.sample(1, num_rows)[:, 0]
    self.dynamics.update_normalization(self.rep.represent(rows["state"]), rows["action"])

  # --- evaluation (paper Figure 3c) -----------------------------------------------------------

  @torch.no_grad()
  def multi_step_error(self, buffer: ReplayBuffer, num_windows: int = 4096, horizon: int | None = None) -> float:
    """k-step prediction error, state only, normalized by the nominal errors (mean over the k steps)."""
    was_training = self.dynamics.training
    self.dynamics.eval()
    k = self.cfg.horizon if horizon is None else horizon
    window = buffer.sample(k + 1, num_windows)
    states = window["state"]
    pred_rep, pred_aux = self.rollout(states[:, 0], window["action"][:, :k], window["sim_ctx"][:, 0])
    _, per_step = self.state_loss(pred_rep, pred_aux, self.rep.represent(states[:, 1:]), self.rep.aux_state(states[:, 1:]))
    self.dynamics.train(was_training)
    return per_step.mean().item()
