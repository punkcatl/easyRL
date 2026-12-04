"""AMP discriminator, its least-squares loss, and the gradient penalty.

Paper (default, ``variant="paper"``):

* Eq. 6  min_D  E_M[(D(phi) - 1)^2] + E_pi[(D(phi) + 1)^2]
* Eq. 8  ... + (w_gp / 2) * E_M[ ||grad_phi D(phi)||^2 ],  w_gp = 10,
  evaluated on dataset (M) samples only.

Here phi = (Phi(s), Phi(s')) is the concatenated transition feature.

Network (§6.2): an MLP with the same shape as the policy, 1024-512 ReLU units,
and a linear scalar output.

Input normalization is not described in the paper; we use a running mean/std
normalizer (as the authors' code does), and the gradient penalty is taken with
respect to the normalized features that enter the MLP.

``variant="mimickit"`` reproduces the authors' current code (xbpeng/MimicKit,
``amp_agent.py``): binary cross-entropy, gradient penalty on dataset *and*
policy samples, and an L2 penalty on the output-layer weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningNorm(nn.Module):
  """Running mean/variance normalizer (parallel Welford update)."""

  def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0) -> None:
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(0.0))
    self.eps = eps
    self.clip = clip

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    x = x.reshape(-1, x.shape[-1]).to(self.mean)
    n = x.shape[0]
    if n == 0:
      return
    b_mean = x.mean(0)
    b_var = x.var(0, unbiased=False)
    total = self.count + n
    delta = b_mean - self.mean
    self.mean += delta * n / total
    m2 = self.var * self.count + b_var * n + delta.pow(2) * self.count * n / total
    self.var = m2 / total
    self.count = total

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    z = (x - self.mean) / torch.sqrt(self.var + self.eps)
    return z.clamp(-self.clip, self.clip)


class Discriminator(nn.Module):
  """D(phi): transition features -> scalar score (AMP §6.2)."""

  def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (1024, 512)) -> None:
    super().__init__()
    self.norm = RunningNorm(input_dim)
    layers: list[nn.Module] = []
    d = input_dim
    for h in hidden_dims:
      layers += [nn.Linear(d, h), nn.ReLU()]
      d = h
    self.trunk = nn.Sequential(*layers)
    self.out = nn.Linear(d, 1)

  def normalize(self, phi: torch.Tensor) -> torch.Tensor:
    return self.norm(phi)

  def logits_from_normalized(self, phi_norm: torch.Tensor) -> torch.Tensor:
    return self.out(self.trunk(phi_norm)).squeeze(-1)

  def forward(self, phi: torch.Tensor) -> torch.Tensor:
    return self.logits_from_normalized(self.normalize(phi))


def lsgan_loss(d_demo: torch.Tensor, d_agent: torch.Tensor) -> torch.Tensor:
  """AMP Eq. 6: regress dataset scores to +1 and policy scores to -1."""
  return (d_demo - 1.0).pow(2).mean() + (d_agent + 1.0).pow(2).mean()


def bce_loss(d_demo: torch.Tensor, d_agent: torch.Tensor) -> torch.Tensor:
  """GAIL cross-entropy (Eq. 5 with logits), as in MimicKit."""
  return 0.5 * (
    F.binary_cross_entropy_with_logits(d_agent, torch.zeros_like(d_agent))
    + F.binary_cross_entropy_with_logits(d_demo, torch.ones_like(d_demo))
  )


def gradient_penalty(d_out: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
  """E[ ||dD/d inputs||^2 ] (the expectation in AMP Eq. 8)."""
  (grad,) = torch.autograd.grad(d_out.sum(), inputs, create_graph=True)
  return grad.pow(2).sum(-1).mean()


def discriminator_loss(
  disc: Discriminator,
  demo_phi: torch.Tensor,
  agent_phi: torch.Tensor,
  w_gp: float = 10.0,
  variant: str = "paper",
  logit_reg: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
  """Full discriminator objective; returns (loss, logging info).

  ``demo_phi``: dataset transitions; ``agent_phi``: policy transitions
  (fresh rollout data and/or replay-buffer samples).
  """
  demo_n = disc.normalize(demo_phi).detach().requires_grad_(True)
  agent_n = disc.normalize(agent_phi).detach().requires_grad_(variant == "mimickit")
  d_demo = disc.logits_from_normalized(demo_n)
  d_agent = disc.logits_from_normalized(agent_n)

  if variant == "paper":
    adv = lsgan_loss(d_demo, d_agent)
    gp = gradient_penalty(d_demo, demo_n)
    loss = adv + 0.5 * w_gp * gp
  elif variant == "mimickit":
    adv = bce_loss(d_demo, d_agent)
    gp = 0.5 * (gradient_penalty(d_demo, demo_n) + gradient_penalty(d_agent, agent_n))
    loss = adv + w_gp * gp
    if logit_reg > 0.0:
      loss = loss + logit_reg * disc.out.weight.pow(2).sum()
  else:
    raise ValueError(f"unknown variant {variant!r}")

  info = {
    "loss": loss.item(),
    "adv_loss": adv.item(),
    "grad_penalty": gp.item(),
    "d_demo": d_demo.mean().item(),
    "d_agent": d_agent.mean().item(),
    "acc_demo": (d_demo > 0).float().mean().item(),
    "acc_agent": (d_agent < 0).float().mean().item(),
  }
  return loss, info
