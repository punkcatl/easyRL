"""PPO-Sim baseline (paper §4.1, Figure 4a).

"PPO-Sim is PPO trained in the simulator. PPO-Sim shares SuperMimic's motions,
observations, reward, termination, domain randomization, actor and critic network
sizes, and evaluation protocol. It uses BeyondMimic's PPO hyperparameters and 8192
parallel environments per GPU, twice SuperMimic's."

- Task and observations: the same ``SimRunner`` pipeline as SuperMimic (proprio ring,
  actor goal, critic input ``[ŝ, wm_goal, ξ]``, return-based resets, normalized return).
- Actor: SuperMimic's encoder + decoder as the Gaussian mean, with a learned per-action
  std initialized to 1.0 (BeyondMimic's rsl-rl ``GaussianDistribution``, ``std_type="scalar"``).
- Critic: SuperMimic's critic network (256, 128) with input normalization
  (BeyondMimic: ``obs_normalization=True``).
- PPO hyperparameters from mjlab's ``tracking/config/g1/rl_cfg.py``: 24 steps per env per
  iteration, 5 epochs × 4 minibatches, clip 0.2, Adam 1e-3 with the adaptive KL schedule
  (target 0.01), entropy 0.005, value coefficient 1.0 with clipped value loss, γ = 0.99,
  λ = 0.95, max grad norm 1.0; time-outs bootstrap with γ V(s) as in rsl-rl.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization

from g1_supermimic.policy.networks import ACTOR_HIDDEN, CRITIC_HIDDEN, LATENT_DIM, Critic, MotionTrackingActor
from g1_supermimic.runner.reset_sampler import ReturnSamplerCfg
from g1_supermimic.runner.sim_side import SimRunner


@dataclass
class PPOSimCfg:
  num_steps_per_env: int = 24
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 1e-3
  schedule: str = "adaptive"
  desired_kl: float = 0.01
  lr_min: float = 1e-5  # adaptive-schedule floor (rsl-rl: 1e-5); S4-r2 raises it (non-paper)
  lr_max: float = 1e-2
  gamma: float = 0.99
  lam: float = 0.95
  entropy_coef: float = 0.005
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  max_grad_norm: float = 1.0
  init_std: float = 1.0
  history_length: int = 10
  actor_hidden: tuple[int, ...] = ACTOR_HIDDEN
  critic_hidden: tuple[int, ...] = CRITIC_HIDDEN
  latent_dim: int = LATENT_DIM
  sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)
  max_iterations: int = 30_000  # PPO iterations (each = num_steps_per_env simulator steps)
  max_wall_seconds: float = 0.0
  log_interval: int = 10
  save_every_seconds: float = 3600.0
  keep_checkpoints: int = 3
  tf32: bool = False
  seed: int = 0


class GaussianActor(nn.Module):
  """Gaussian policy: mean from SuperMimic's actor network, learned state-independent std."""

  def __init__(self, mean_net: MotionTrackingActor, num_actions: int, init_std: float) -> None:
    super().__init__()
    self.mean_net = mean_net
    self.std = nn.Parameter(torch.full((num_actions,), init_std))

  def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.distributions.Normal:
    mean = self.mean_net(goal, history)
    return torch.distributions.Normal(mean, self.std.clamp(min=1e-6).expand_as(mean))


class NormalizedCritic(nn.Module):
  def __init__(self, input_dim: int, hidden: tuple[int, ...]) -> None:
    super().__init__()
    self.normalizer = EmpiricalNormalization(input_dim)
    self.normalizer.eval()
    self.net = Critic(input_dim, hidden)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(self.normalizer(x))

  @torch.no_grad()
  def update_normalization(self, x: torch.Tensor) -> None:
    self.normalizer.train()
    self.normalizer.update(x.reshape(-1, x.shape[-1]))
    self.normalizer.eval()


def gae(rewards, values, dones, last_value, gamma, lam):
  """Time-major GAE: returns and advantages. ``dones`` cut the bootstrap (rsl-rl convention)."""
  adv = torch.zeros_like(rewards)
  last_adv = torch.zeros_like(last_value)
  next_value = last_value
  for t in reversed(range(rewards.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + gamma * next_value * not_done - values[t]
    last_adv = delta + gamma * lam * not_done * last_adv
    adv[t] = last_adv
    next_value = values[t]
  return adv + values, adv


class PPOSimRunner(SimRunner):
  def __init__(self, env, cfg: PPOSimCfg, log_dir: str | Path) -> None:
    self.cfg = cfg
    super().__init__(env, log_dir, cfg.seed, cfg.history_length, cfg.sampler, cfg.save_every_seconds,
                     cfg.keep_checkpoints)
    mean_net = MotionTrackingActor(self.actor_goal_dim, self.frame_dim, self.num_actions, cfg.history_length,
                                   cfg.latent_dim, cfg.actor_hidden)
    self.actor = GaussianActor(mean_net, self.num_actions, cfg.init_std).to(self.device)
    self.critic = NormalizedCritic(self.critic_input_dim, cfg.critic_hidden).to(self.device)
    self.params = list(self.actor.parameters()) + list(self.critic.parameters())
    self.optimizer = torch.optim.Adam(self.params, lr=cfg.learning_rate)
    self.lr = cfg.learning_rate
    self.iteration = 0
    self.sim_steps = 0
    if cfg.tf32:
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True

  # --- rollout ---------------------------------------------------------------------------------

  @torch.no_grad()
  def rollout(self) -> dict[str, torch.Tensor]:
    cfg, T = self.cfg, self.cfg.num_steps_per_env
    store = {k: [] for k in ("goal", "history", "critic", "action", "logp", "mean", "std", "value", "reward", "done")}
    self.actor.eval()
    for _ in range(T):
      goal, hist, crit = self._policy_inputs(), self._ring.clone(), self.critic_inputs()
      dist = self.actor(goal, hist)
      action = dist.sample()
      value = self.critic(crit)
      motion_time = self.cmd.time_steps.clone()
      reward, terminated, truncated, clip_end = self._sim_step(action)
      if self.sampler is not None:
        self.sampler.record(motion_time, reward, terminated & ~truncated, clip_end, truncated & ~clip_end)
      self._track_episodes(reward, terminated & ~truncated, truncated)
      # Log the raw simulator reward, before the bootstrap term below is folded in.
      self._accumulate("Sim/reward_per_step", (reward.mean() / self.env.step_dt).item())
      self._accumulate("Sim/fall_rate", (terminated & ~truncated).float().mean().item())
      # rsl-rl: bootstrap time-outs (here: time limit and clip end) with γ V(s).
      reward = reward + cfg.gamma * value * truncated.float()
      for k, v in (("goal", goal), ("history", hist), ("critic", crit), ("action", action),
                   ("logp", dist.log_prob(action).sum(-1)), ("mean", dist.mean), ("std", dist.stddev),
                   ("value", value), ("reward", reward), ("done", (terminated | truncated).float())):
        store[k].append(v)
      self.actor.mean_net.update_normalization(goal, hist[:, -1])
      self.critic.update_normalization(crit)
      self.sim_steps += 1
    batch = {k: torch.stack(v) for k, v in store.items()}
    last_value = self.critic(self.critic_inputs())
    batch["return"], batch["advantage"] = gae(batch["reward"], batch["value"], batch["done"], last_value,
                                              cfg.gamma, cfg.lam)
    return batch

  # --- PPO update -------------------------------------------------------------------------------

  def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    cfg = self.cfg
    flat = {k: v.flatten(0, 1) for k, v in batch.items()}
    adv = flat["advantage"]
    flat["advantage"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = flat["reward"].shape[0]
    mb = n // cfg.num_mini_batches
    self.actor.train()
    stats = {"PPO/surrogate": 0.0, "PPO/value_loss": 0.0, "PPO/entropy": 0.0, "PPO/kl": 0.0, "PPO/grad_norm": 0.0}
    count = 0
    for _ in range(cfg.num_learning_epochs):
      perm = torch.randperm(n, device=self.device)
      for i in range(cfg.num_mini_batches):
        idx = perm[i * mb:(i + 1) * mb]
        dist = self.actor(flat["goal"][idx], flat["history"][idx])
        logp = dist.log_prob(flat["action"][idx]).sum(-1)
        entropy = dist.entropy().sum(-1).mean()
        with torch.no_grad():  # KL(old || new) of diagonal Gaussians, for the adaptive LR
          old_mu, old_sigma = flat["mean"][idx], flat["std"][idx]
          mu, sigma = dist.mean, dist.stddev
          kl = (torch.log(sigma / old_sigma) + (old_sigma ** 2 + (old_mu - mu) ** 2) / (2 * sigma ** 2) - 0.5).sum(-1).mean()
          if cfg.schedule == "adaptive":
            if kl > 2 * cfg.desired_kl:
              self.lr = max(cfg.lr_min, self.lr / 1.5)
            elif 0 < kl < cfg.desired_kl / 2:
              self.lr = min(cfg.lr_max, self.lr * 1.5)
            for g in self.optimizer.param_groups:
              g["lr"] = self.lr
        ratio = torch.exp(logp - flat["logp"][idx])
        a = flat["advantage"][idx]
        surrogate = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param) * a).mean()
        value = self.critic(flat["critic"][idx])
        ret, old_v = flat["return"][idx], flat["value"][idx]
        if cfg.use_clipped_value_loss:
          v_clip = old_v + (value - old_v).clamp(-cfg.clip_param, cfg.clip_param)
          value_loss = torch.max((value - ret) ** 2, (v_clip - ret) ** 2).mean()
        else:
          value_loss = ((value - ret) ** 2).mean()
        loss = surrogate + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
        self.optimizer.step()
        for k, v in (("PPO/surrogate", surrogate), ("PPO/value_loss", value_loss), ("PPO/entropy", entropy),
                     ("PPO/kl", kl), ("PPO/grad_norm", grad_norm)):
          stats[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
        count += 1
    stats = {k: v / count for k, v in stats.items()}
    stats["PPO/learning_rate"] = self.lr
    stats["PPO/action_std"] = float(self.actor.std.mean())
    return stats

  # --- loop ---------------------------------------------------------------------------------------

  def learn(self, num_iterations: int | None = None) -> None:
    target = self.cfg.max_iterations if num_iterations is None else self.iteration + num_iterations
    if self._obs is None:
      self.reset()
    t0 = start = time.time()
    while self.iteration < target:
      if self.cfg.max_wall_seconds and time.time() - start > self.cfg.max_wall_seconds:
        print(f"[INFO] wall-clock budget reached at PPO iteration {self.iteration}")
        break
      stats = self.update(self.rollout())
      self.iteration += 1
      bad = [k for k, v in stats.items() if not math.isfinite(v)]
      if bad:
        path = self.save(self.log_dir / f"nonfinite_{self.iteration}.pt")
        from g1_supermimic.runner.runner import NonFiniteError
        raise NonFiniteError(f"non-finite {bad} at PPO iteration {self.iteration} (checkpoint {path})")
      for k, v in stats.items():
        self._accumulate(k, v)
      if self.iteration % self.cfg.log_interval == 0:
        means = {k: s / n for k, (s, n) in self._log.items()}
        means["Perf/sim_steps"] = float(self.sim_steps)
        means["Perf/seconds_per_log_interval"] = time.time() - t0
        self.write_scalars(means, self.sim_steps)  # x-axis: simulator steps, like SuperMimic's iterations
        self.last_logged = means
        self._log = {}
        t0 = time.time()
      self.maybe_checkpoint(self.iteration, self.last_logged.get("Sim/normalized_return"))

  # --- checkpoints -----------------------------------------------------------------------------

  def save(self, path: str | Path | None = None) -> Path:
    path = Path(path) if path is not None else self.log_dir / f"model_{self.iteration}.pt"
    torch.save({"iteration": self.iteration, "sim_steps": self.sim_steps, "wall_seconds": self.wall_seconds(),
                "lr": self.lr, "cfg": asdict(self.cfg), "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(), "optimizer": self.optimizer.state_dict(),
                "sampler": self.sampler.state_dict() if self.sampler is not None else None}, path)
    return path

  def load(self, path: str | Path) -> None:
    ckpt = torch.load(path, map_location=self.device, weights_only=False)
    self.actor.load_state_dict(ckpt["actor"])
    self.critic.load_state_dict(ckpt["critic"])
    self.optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt.get("sampler") is not None and self.sampler is not None:
      self.sampler.load_state_dict(ckpt["sampler"])
    self.iteration, self.sim_steps, self.lr = ckpt["iteration"], ckpt["sim_steps"], ckpt["lr"]
    self.wall_offset, self.wall_start = ckpt.get("wall_seconds", 0.0), time.time()
    self._last_ckpt_wall = self.wall_offset

  def policy_snapshot(self) -> dict:
    return {"kind": "ppo", "actor": self.actor.mean_net.state_dict(),
            "actor_cfg": {"latent_dim": self.cfg.latent_dim, "hidden": list(self.cfg.actor_hidden),
                          "history_length": self.cfg.history_length}}
