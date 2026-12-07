"""Imagined rollouts through the frozen world model (paper §3.3).

Each rollout starts from a replay-buffer state ``s_0 ~ ρ_0`` with its recorded sim
context ξ (Dyna style). At step t the world model gives the noise-free observation
``ō̂_t`` analytically, sensor noise ``η_t`` is re-added outside the model, and the
deterministic policy acts on the last 10 noisy frames and the goal window:
``a_t = π_θ(ō̂_t + η_t, g_t)``.

Details the paper leaves open follow the official ``WorldModelEnv``:

- the observation history is seeded from the buffer: the 10 rows ending at the start
  state (``ReplayBuffer.sample_causal``), each frame rebuilt from the stored noise-free
  state and previous action and freshly noised; slots before the episode start repeat
  the first real frame *with one shared noise draw*, like the simulator's history ring
  after a reset;
- reward and termination score the post-step state against the *pre-step* reference
  frame, as the simulator does before it advances the clip;
- the reference then advances one frame and holds on its clip's last frame (no clip
  switch inside an imagined rollout).

The world-model weights must be frozen by the caller (``requires_grad_(False)``):
gradients still flow through ``ŝ`` and ``a`` into the policy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from g1_supermimic.task.motion_library import clip_ends_of
from g1_supermimic.task.observations import goal_vectors
from g1_supermimic.wm.representation import GenCoordRepresentation, reference_frame
from g1_supermimic.wm.sim_context import SimContext


def proprio_frames(rep: GenCoordRepresentation, ctx: SimContext, full_states: torch.Tensor,
                   xi: torch.Tensor, prev_actions: torch.Tensor) -> torch.Tensor:
  """Noise-free proprio frames (Table A.1 order) from stored full states."""
  return rep.proprio_obs(rep.represent(full_states), ctx.denormalize(xi, "encoder_bias"), prev_actions)


def history_frames(rep: GenCoordRepresentation, ctx: SimContext, full_states: torch.Tensor, xi: torch.Tensor,
                   prev_actions: torch.Tensor, actor_obs: str = "proprio") -> torch.Tensor:
  """Noise-free actor frames: proprioception (paper, Table A.1) or the WM state ``ŝ`` (official ``rep_state``)."""
  if actor_obs == "rep_state":
    return rep.represent(full_states)
  return proprio_frames(rep, ctx, full_states, xi, prev_actions)


def noisy_history(rep: GenCoordRepresentation, frames: torch.Tensor, padded: torch.Tensor,
                  noise: bool = True) -> torch.Tensor:
  """Noise a ``(B, H, D)`` frame window; padded slots share the first real frame's single noise draw.

  ``noise=False`` (``rep_state`` actor observation, as in the official code) returns the frames unchanged.
  """
  if not noise:
    return frames
  noisy = rep.add_sensor_noise(frames)
  first_real = (~padded).int().argmax(dim=1)
  shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
  return torch.where(padded.unsqueeze(-1), shared.unsqueeze(1), noisy)


def advance_reference(motion, motion_times: torch.Tensor) -> torch.Tensor:
  """``t + 1``, holding on the clip's last frame."""
  return torch.where(motion_times + 1 >= clip_ends_of(motion, motion_times), motion_times, motion_times + 1)


class Imagination:
  """A differentiable stand-in for the simulator: ``reset(window) → obs``, ``step(a) → (obs, r̂, d̂)``.

  Observations are a dict with ``goal`` (actor goal), ``history`` (``(B, H, frame_dim)``,
  oldest first) and ``critic`` (``[ŝ, wm_goal, ξ]``).
  """

  def __init__(self, dynamics: nn.Module, rep: GenCoordRepresentation, sim_context: SimContext, motion,
               history_length: int = 10, anchor_index: int = 0, actor_obs: str = "proprio") -> None:
    if actor_obs not in ("proprio", "rep_state"):
      raise ValueError(f"actor_obs must be 'proprio' or 'rep_state', got {actor_obs!r}")
    self.actor_obs = actor_obs
    self.dynamics = dynamics
    self.rep = rep
    self.ctx = sim_context
    self.motion = motion
    self.history_length = history_length
    self.anchor_index = anchor_index

  @property
  def dt(self) -> float:
    return self.rep.dt

  def reset(self, window: TensorDict, padded: torch.Tensor) -> dict[str, torch.Tensor]:
    """``window``: ``(B, H)`` buffer rows ending at the start state (``sample_causal``)."""
    if window.shape[1] != self.history_length:
      raise ValueError(f"window length {window.shape[1]} != history length {self.history_length}")
    cur = window[:, -1]
    full = cur["state"]
    self.aux = self.rep.aux_state(full)
    self.rep_state = self.rep.represent(full)
    self.xi = cur["sim_ctx"]
    self.bias = self.ctx.denormalize(self.xi, "encoder_bias")
    self.last_action = cur["prev_action"]
    self.motion_times = cur["motion_time"].long()
    frames = history_frames(self.rep, self.ctx, window["state"], window["sim_ctx"], window["prev_action"],
                            self.actor_obs)
    self.history = noisy_history(self.rep, frames, padded, noise=self.actor_obs == "proprio")
    return self.observations()

  def reset_from(self, full_state: torch.Tensor, xi: torch.Tensor, motion_time: torch.Tensor,
                 last_action: torch.Tensor, history: torch.Tensor) -> dict[str, torch.Tensor]:
    """Start from live simulator states with their (already noised) observation history."""
    self.aux = self.rep.aux_state(full_state)
    self.rep_state = self.rep.represent(full_state)
    self.xi = xi
    self.bias = self.ctx.denormalize(xi, "encoder_bias")
    self.last_action = last_action
    self.motion_times = motion_time.long()
    self.history = history
    return self.observations()

  def observations(self) -> dict[str, torch.Tensor]:
    wm_goal, actor_goal = goal_vectors(self.motion, self.motion_times, self.aux[:, :3], self.aux[:, 3:7],
                                       self.anchor_index)
    return {"goal": actor_goal, "history": self.history,
            "critic": torch.cat([self.rep_state, wm_goal, self.xi], dim=-1)}

  def step(self, action: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    ref = reference_frame(self.motion, self.motion_times)
    self.aux, self.rep_state = self.dynamics(self.rep_state, action, self.aux, self.xi)
    reward = self.rep.reward(self.aux, self.rep_state, action, self.last_action, ref)
    term_prob = self.rep.termination_prob(self.aux, ref)
    self.last_action = action
    self.motion_times = advance_reference(self.motion, self.motion_times)
    if self.actor_obs == "rep_state":
      frame = self.rep_state
    else:
      frame = self.rep.add_sensor_noise(self.rep.proprio_obs(self.rep_state, self.bias, action))
    self.history = torch.cat([self.history[:, 1:], frame.unsqueeze(1)], dim=1)
    return self.observations(), reward, term_prob
