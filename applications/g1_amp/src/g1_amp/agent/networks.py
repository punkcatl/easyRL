"""Policy and value networks (AMP §6.2).

* Policy: pi(a|s, g) = N(mu(s, g), Sigma). mu is an MLP with 1024 and 512 ReLU
  units and a linear output; Sigma is a *fixed*, manually specified diagonal
  covariance that is never trained.
* Value function V(s, g): separate MLP of the same shape.

Observation normalization (running mean/std) is not described in the paper; the
authors' code uses it, and the 450-D link state has very different scales per
dimension, so both networks normalize their input.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from g1_amp.amp.discriminator import RunningNorm


def mlp(in_dim: int, hidden: Sequence[int], out_dim: int) -> nn.Sequential:
  layers: list[nn.Module] = []
  d = in_dim
  for h in hidden:
    layers += [nn.Linear(d, h), nn.ReLU()]
    d = h
  layers.append(nn.Linear(d, out_dim))
  return nn.Sequential(*layers)


class Actor(nn.Module):
  def __init__(
    self,
    obs_dim: int,
    act_dim: int,
    hidden: Sequence[int] = (1024, 512),
    action_std: float = 0.05,
    init_output_scale: float = 0.01,
  ) -> None:
    super().__init__()
    self.obs_norm = RunningNorm(obs_dim)
    self.mu = mlp(obs_dim, hidden, act_dim)
    out = self.mu[-1]
    assert isinstance(out, nn.Linear)
    nn.init.uniform_(out.weight, -init_output_scale, init_output_scale)
    nn.init.zeros_(out.bias)
    # Fixed covariance: a buffer, not a parameter, so no optimizer can touch it.
    self.register_buffer("log_std", torch.full((act_dim,), float(torch.log(torch.tensor(action_std)))))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mu(self.obs_norm(obs))

  def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
    mean = self(obs)
    return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


class Critic(nn.Module):
  def __init__(self, obs_dim: int, hidden: Sequence[int] = (1024, 512)) -> None:
    super().__init__()
    self.obs_norm = RunningNorm(obs_dim)
    self.v = mlp(obs_dim, hidden, 1)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.v(self.obs_norm(obs)).squeeze(-1)
