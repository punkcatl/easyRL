"""Policy improvement through the world model (paper §3.3, Eq. 2 and Eq. 3).

Actor (Eq. 2): ``Ĵ(θ) = E[ Σ_{t<H} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V_ψ(ŝ_H, g_H, ξ) ]`` with the soft
survival weight ``ĉ_0 = 1``, ``ĉ_{t+1} = ĉ_t (1 − d̂_{t+1})``. BPTT differentiates the return
through the frozen world model's Jacobians w.r.t. ``ŝ_t`` and ``a_t``. Adam
β = (0.9, 0.95); gradients clipped to global norm 1.0, then element-wise to 0.1.

Critic (Eq. 3): λ-returns over the imagined transitions only,
``R̂_t = r̂_{t+1} + γ (1 − d̂_{t+1}) ((1 − λ) V_{t+1} + λ R̂_{t+1})``, ``R̂_H = V_H``, computed once
per rollout and held fixed while the critic is fit for 5 epochs × 4 shuffled minibatches.
No target network.

Two choices follow the official ``policy_learner.py``: the bootstrap value and the
λ-return targets are clamped from above at ``v_max = max_step_reward / (1 − γ)``, and the
critic is frozen during the actor step (its *input* ``ŝ_H`` still carries gradient).
Two differences from the official code, following the paper: Adam for every actor
parameter (the official code uses Muon on hidden matrices) and a fresh shuffle in each
critic epoch (the official code reuses one permutation).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PolicyLearnerCfg:
  lr: float = 2e-4  # paper Table A.5: "same as α_ω"
  batch_size: int = 4096  # imagined rollouts per update
  horizon: int = 32  # H
  gamma: float = 0.99
  lam: float = 0.95
  betas: tuple[float, float] = (0.9, 0.95)
  max_grad_norm: float = 1.0
  grad_clip_value: float = 0.1
  critic_epochs: int = 5
  critic_minibatches: int = 4
  use_critic: bool = True  # False: the critic-free H-step objective (ablation S5)


def survival_weights(term_probs: torch.Tensor) -> torch.Tensor:
  """``ĉ_0..ĉ_H`` from ``d̂_1..d̂_H`` (time-major ``(H, B)``): ``ĉ_0 = 1``, ``ĉ_{t+1} = ĉ_t (1 − d̂_{t+1})``."""
  ones = torch.ones_like(term_probs[:1])
  return torch.cat([ones, torch.cumprod(1.0 - term_probs, dim=0)], dim=0)


def lambda_returns(rewards: torch.Tensor, dones: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor,
                   gamma: float, lam: float) -> torch.Tensor:
  """Eq. 3 targets, time-major. ``rewards[t] = r̂_{t+1}``, ``dones[t] = d̂_{t+1}``, ``values[t] = V_t``."""
  returns = torch.empty_like(rewards)
  next_return, next_value = last_value, last_value
  for t in reversed(range(rewards.shape[0])):
    returns[t] = rewards[t] + gamma * (1.0 - dones[t]) * ((1.0 - lam) * next_value + lam * next_return)
    next_return, next_value = returns[t], values[t]
  return returns


class PolicyLearner:
  def __init__(self, actor: nn.Module, critic: nn.Module, imagination, cfg: PolicyLearnerCfg,
               max_step_reward: float) -> None:
    self.actor = actor
    self.critic = critic
    self.imagination = imagination
    self.cfg = cfg
    self.v_max = max_step_reward / (1.0 - cfg.gamma) if cfg.gamma < 1.0 else float("inf")
    self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.lr, betas=cfg.betas)
    self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

  def update(self, window, padded) -> dict[str, float]:
    """One actor step (Eq. 2) and one critic fit (Eq. 3) on a batch of imagined rollouts."""
    cfg, imag = self.cfg, self.imagination
    dyn_flags = [p.requires_grad for p in imag.dynamics.parameters()]
    imag.dynamics.requires_grad_(False)  # stop-gradient on ω only
    self.critic.requires_grad_(False)
    self.actor.train()
    try:
      obs = imag.reset(window, padded)
      survival = torch.ones(obs["critic"].shape[0], device=obs["critic"].device)
      ret = 0.0
      critic_obs, rewards, dones = [], [], []
      for t in range(cfg.horizon):
        action = self.actor(obs["goal"], obs["history"])
        critic_obs.append(obs["critic"].detach())
        obs, reward, term_prob = imag.step(action)
        ret = ret + cfg.gamma ** t * survival * reward
        survival = survival * (1.0 - term_prob)
        rewards.append(reward.detach())
        dones.append(term_prob.detach())
      imagined_return = ret.detach()
      if cfg.use_critic:
        ret = ret + cfg.gamma ** cfg.horizon * survival * self.critic(obs["critic"]).clamp(max=self.v_max)
      loss = -ret.mean()
      self.actor_optimizer.zero_grad(set_to_none=True)
      loss.backward()
      grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
      torch.nn.utils.clip_grad_value_(self.actor.parameters(), cfg.grad_clip_value)
      self.actor_optimizer.step()
    finally:
      for p, flag in zip(imag.dynamics.parameters(), dyn_flags, strict=True):
        p.requires_grad_(flag)
      self.critic.requires_grad_(True)

    rewards_t, dones_t = torch.stack(rewards), torch.stack(dones)
    stats = {
      "Policy/objective": -loss.item(),
      "Policy/imagined_return": imagined_return.mean().item(),
      "Policy/imagined_reward_per_step": (rewards_t.mean() / imag.dt).item(),
      "Policy/final_survival": survival.detach().mean().item(),
      "Policy/grad_norm": grad_norm.item(),
    }
    if cfg.use_critic:
      stats["Critic/loss"] = self.fit_critic(torch.stack(critic_obs), obs["critic"].detach(), rewards_t, dones_t)
    return stats

  def fit_critic(self, critic_obs: torch.Tensor, last_obs: torch.Tensor, rewards: torch.Tensor,
                 dones: torch.Tensor) -> float:
    """Fit ``V_ψ`` to fixed λ-return targets; ``critic_obs (H, B, D)``."""
    cfg = self.cfg
    with torch.no_grad():
      values = self.critic(critic_obs)
      targets = lambda_returns(rewards, dones, values, self.critic(last_obs), cfg.gamma, cfg.lam).clamp(max=self.v_max)
    x, y = critic_obs.flatten(0, 1), targets.flatten(0, 1)
    n = len(y) // cfg.critic_minibatches * cfg.critic_minibatches
    losses = []
    for _ in range(cfg.critic_epochs):
      for idx in torch.randperm(len(y), device=y.device)[:n].view(cfg.critic_minibatches, -1):
        loss = (self.critic(x[idx]) - y[idx]).pow(2).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)
