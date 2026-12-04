"""Policy and critic networks (paper Table A.4, Appendix B).

- Motion encoder ``enc_θ``: the K = 10 future reference frames → latent ``z``
  (32-D, bounded by tanh); MLP (2048, 1024, 512, 256).
- Shared decoder ``dec_θ``: ``z`` and the last 10 proprioceptive frames → action;
  MLP (2048, 1024, 512, 256).
- Critic ``V_ψ``: ``(ŝ, g, ξ)`` → scalar; MLP (256, 128).

The policy is deterministic (paper §3.1). Only the motion-tracking interface is
built here (no velocity encoder). Hidden blocks and input normalization follow the
official ``models.py``: ``Linear → LayerNorm → GELU`` blocks; running mean/std of the
goal and of each proprio frame, frozen except in ``update_normalization``; the critic
input is not normalized.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization

from g1_supermimic.wm.dynamics import build_mlp

ACTOR_HIDDEN = (2048, 1024, 512, 256)
CRITIC_HIDDEN = (256, 128)
LATENT_DIM = 32


class MotionTrackingActor(nn.Module):
  """``a = dec_θ(enc_θ(g), o_{t-9..t})``, deterministic."""

  def __init__(self, goal_dim: int, frame_dim: int, action_dim: int, history_length: int = 10,
               latent_dim: int = LATENT_DIM, hidden_dims: tuple[int, ...] = ACTOR_HIDDEN) -> None:
    super().__init__()
    self.history_length = history_length
    self.frame_dim = frame_dim
    self.goal_normalizer = EmpiricalNormalization(goal_dim)
    self.obs_normalizer = EmpiricalNormalization(frame_dim)
    for n in (self.goal_normalizer, self.obs_normalizer):
      n.eval()
    self.encoder = build_mlp(goal_dim, hidden_dims, latent_dim)
    self.decoder = build_mlp(latent_dim + history_length * frame_dim, hidden_dims, action_dim)

  def latent(self, goal: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.encoder(self.goal_normalizer(goal)))

  def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """``goal (B, G)``, ``history (B, H, frame_dim)`` oldest first → action ``(B, A)``."""
    obs = self.obs_normalizer(history).flatten(1)
    return self.decoder(torch.cat([self.latent(goal), obs], dim=-1))

  @torch.no_grad()
  def update_normalization(self, goal: torch.Tensor, frame: torch.Tensor) -> None:
    """Fold collected goals and the newest proprio frames into the normalizers."""
    for n, x in ((self.goal_normalizer, goal), (self.obs_normalizer, frame)):
      n.train()
      n.update(x.reshape(-1, x.shape[-1]))
      n.eval()


class Critic(nn.Module):
  """``V_ψ(ŝ, g, ξ)``; input is the concatenation ``[ŝ, wm_goal, ξ]``."""

  def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = CRITIC_HIDDEN) -> None:
    super().__init__()
    self.mlp = build_mlp(input_dim, hidden_dims, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.mlp(x).squeeze(-1)
