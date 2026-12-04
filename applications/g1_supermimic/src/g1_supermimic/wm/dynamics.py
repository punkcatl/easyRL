"""Dynamics f_ω: ``ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`` (paper §3.2, Table A.4: MLP 2048×3).

The MLP predicts accel-level deltas ``[Δv_b, Δw_b, Δvj]`` in the current root frame;
the representation integrates them into a kinematically consistent next state
(``GenCoordRepresentation.apply_prediction``). Details the paper leaves open
follow the official ``models.py``:

- hidden blocks are ``Linear → LayerNorm → GELU``;
- inputs are normalized: running mean/std of ``ŝ`` and of the *processed* action, the
  joint setpoint ``q_sp = α a + q_0`` (the action term's scale/offset), while ξ is already in [-1, 1];
- the output (the delta vector) is not normalized.

One difference: the official code runs the MLP under bfloat16 autocast on CUDA; the
paper reports the world model at TF32 precision (Figure 5), so we keep fp32 (TF32
matmuls if enabled globally).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization

from g1_supermimic.wm.representation import GenCoordRepresentation


def build_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
  """``input → (Linear → LayerNorm → GELU) × len(hidden) → Linear(output)``."""
  layers: list[nn.Module] = []
  d = input_dim
  for h in hidden_dims:
    layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
    d = h
  layers.append(nn.Linear(d, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  def __init__(
    self,
    representation: GenCoordRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
  ) -> None:
    super().__init__()
    self.representation = representation
    self.register_buffer("action_scale", action_scale.clone().float())
    self.register_buffer("action_offset", action_offset.clone().float())
    self.state_normalizer = EmpiricalNormalization(representation.rep_state_dim)
    self.action_normalizer = EmpiricalNormalization(num_actions)
    self.state_normalizer.eval()
    self.action_normalizer.eval()
    self.mlp = build_mlp(representation.rep_state_dim + num_actions + sim_ctx_dim, hidden_dims,
                         representation.prediction_dim)

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    """Raw policy output → joint setpoint ``q_sp = α a + q_0`` (paper Appendix A, "Action")."""
    return action * self.action_scale + self.action_offset

  def predict(self, rep_state: torch.Tensor, action: torch.Tensor, sim_ctx: torch.Tensor) -> torch.Tensor:
    x = torch.cat([self.state_normalizer(rep_state), self.action_normalizer(self.proc(action)), sim_ctx], dim=-1)
    return self.mlp(x)

  def forward(self, rep_state: torch.Tensor, action: torch.Tensor, aux_state: torch.Tensor,
              sim_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One world-model step ``(ŝ_t, a_t, ξ) → (next_aux, ŝ_{t+1})``."""
    return self.representation.apply_prediction(aux_state, rep_state, self.predict(rep_state, action, sim_ctx))

  @torch.no_grad()
  def update_normalization(self, rep_states: torch.Tensor, actions: torch.Tensor) -> None:
    """Fold fresh collected data into the input normalizers (frozen otherwise)."""
    for norm, x in ((self.state_normalizer, rep_states), (self.action_normalizer, self.proc(actions))):
      norm.train()
      norm.update(x.reshape(-1, x.shape[-1]))
      norm.eval()

  @classmethod
  def from_env(cls, env, representation: GenCoordRepresentation, sim_ctx_dim: int,
               hidden_dims: tuple[int, ...] = (2048, 2048, 2048)) -> Dynamics:
    term = env.action_manager.get_term("joint_pos")
    n = env.action_manager.total_action_dim
    scale = term._scale if torch.is_tensor(term._scale) else torch.full((env.num_envs, n), float(term._scale))
    offset = term._offset if torch.is_tensor(term._offset) else torch.full((env.num_envs, n), float(term._offset))
    return cls(representation, n, sim_ctx_dim, scale[0], offset[0], hidden_dims).to(env.device)
