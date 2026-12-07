"""PPO + AMP (AMP Algorithm 1).

One iteration:

1. Collect ``num_steps`` steps from every env with the current policy, recording
   the task reward r_G and the discriminator transition (Phi(s_t), Phi(s_{t+1})).
   The env runs with ``auto_reset=False``: Phi(s_{t+1}) and the bootstrap value of
   a done step come from the *pre-reset* terminal state, then done envs are reset.
2. Style reward r_S = Eq. 7 of D(Phi(s), Phi(s')) for every transition (D frozen),
   and r = w_G r_G + w_S r_S (Eq. 4).
3. Store policy transitions in the replay buffer B (Algorithm 1, line 15).
4. Update D (Eq. 8) with minibatches of K dataset transitions and K transitions
   from B (Algorithm 1, lines 19-21).
5. Update pi and V with PPO, GAE(lambda) advantages and TD(lambda) returns
   (Algorithm 1, line 22).

Choices the paper leaves open (all configurable, documented in training_log.md):

* Discriminator input normalizer: updated with *both* dataset and policy
  transitions each iteration, after the style rewards of that iteration are
  computed (so r_S uses the same D that was trained) and before D is updated.
  Using both keeps the normalized inputs of the two distributions on a common,
  bounded scale; the dataset part makes the statistics stable while the policy
  distribution drifts. Updates stop after ``norm_max_samples``.
* Replay buffer input: a random subset of ``replay_push_per_iter`` (default 4096,
  the paper's samples per iteration) of each iteration's transitions, so a 1e5
  buffer spans ~25 iterations as in the paper. Pushing all ~131k GPU samples
  would overwrite the whole buffer every iteration.
* Step sizes are GPU-scale defaults (spec §6.2): the paper's 2e-6..1e-4 were
  tuned for 4096-sample CPU batches.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch

from g1_amp.agent.networks import Actor, Critic
from g1_amp.amp.discriminator import Discriminator, discriminator_loss
from g1_amp.amp.replay_buffer import TransitionReplayBuffer
from g1_amp.amp.style_reward import style_reward

DemoSampler = Callable[[int], tuple[torch.Tensor, torch.Tensor]]


@dataclass
class AMPConfig:
  # Rollout
  num_steps: int = 32
  # Reward (Eq. 4); E1 single-clip imitation uses w_G = 0.
  w_G: float = 0.5
  w_S: float = 0.5
  # Discriminator (Eq. 6-8)
  variant: str = "paper"  # "paper" or "mimickit"
  w_gp: float = 10.0
  logit_reg: float = 0.0  # MimicKit: 0.01
  disc_batch_size: int = 4096  # K dataset + K replay samples per D step
  disc_epochs: int = 1  # D steps per iteration = disc_epochs * samples / K
  replay_capacity: int = 100_000  # Table 4
  replay_push_per_iter: int = 4096
  use_replay: bool = True
  """False (ablation E3c): D's policy samples come only from the current
  iteration's transitions; the replay buffer B is not used."""
  mimickit_reward_scale: float = 2.0
  # PPO
  gamma: float = 0.99  # Table 4 (tasks); 0.95 for single-clip imitation
  lam: float = 0.95  # GAE(lambda) and TD(lambda)
  clip: float = 0.2  # Table 4 says 0.02; 0.2 from E1-r2 (necessary deviation, docs/deviations.md)
  ppo_epochs: int = 5
  num_minibatches: int = 4
  normalize_advantages: bool = True
  max_grad_norm: float | None = None  # paper: no gradient clipping
  # Optimizers: SGD with momentum 0.9 (Table 4), GPU-scale step sizes (spec §6.2)
  momentum: float = 0.9
  actor_lr: float = 1e-4
  critic_lr: float = 1e-4
  disc_lr: float = 2.5e-4
  disc_weight_decay: float = 0.0  # MimicKit: 1e-4
  # Learning-rate schedule (E1-r4): linear decay of all three step sizes from
  # their base value to ``lr_final_frac`` x base over ``lr_decay_iters``
  # iterations, then constant. 0 disables the schedule (constant step sizes).
  lr_decay_iters: int = 0
  lr_final_frac: float = 0.1
  # Networks
  hidden: tuple[int, ...] = (1024, 512)
  action_std: float = 0.05  # fixed Sigma
  norm_max_samples: int = 100_000_000


def compute_gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  next_values: torch.Tensor,
  terminated: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """GAE advantages and TD(lambda) returns, shapes (T, N).

  ``next_values[t]`` is V(s_{t+1}) evaluated on the *pre-reset* next state.
  ``terminated`` zeroes the bootstrap (true termination); ``dones`` = terminated
  or truncated cuts the advantage recursion at episode boundaries. A time-out
  therefore still bootstraps from V(s_T).
  """
  T = rewards.shape[0]
  adv = torch.zeros_like(rewards)
  last = torch.zeros_like(rewards[0])
  for t in reversed(range(T)):
    delta = rewards[t] + gamma * (1.0 - terminated[t]) * next_values[t] - values[t]
    last = delta + gamma * lam * (1.0 - dones[t]) * last
    adv[t] = last
  return adv, adv + values


class AMPAgent:
  def __init__(
    self,
    env,
    demo_sampler: DemoSampler,
    cfg: AMPConfig | None = None,
    device: str | torch.device = "cpu",
  ) -> None:
    self.env = env
    self.cfg = cfg or AMPConfig()
    self.device = torch.device(device)
    self.demo_sampler = demo_sampler
    obs, _ = env.reset()
    self.obs = {k: v.to(self.device).clone() for k, v in obs.items()}
    self.num_envs = obs["policy"].shape[0]
    obs_dim, phi_dim = obs["policy"].shape[1], obs["amp"].shape[1]
    act_dim = env.action_manager.total_action_dim
    c = self.cfg
    self.actor = Actor(obs_dim, act_dim, c.hidden, c.action_std).to(self.device)
    self.critic = Critic(obs_dim, c.hidden).to(self.device)
    self.disc = Discriminator(2 * phi_dim, c.hidden).to(self.device)
    self.replay = TransitionReplayBuffer(c.replay_capacity, 2 * phi_dim, self.device)
    self.actor_opt = torch.optim.SGD(self.actor.parameters(), lr=c.actor_lr, momentum=c.momentum)
    self.critic_opt = torch.optim.SGD(self.critic.parameters(), lr=c.critic_lr, momentum=c.momentum)
    self.disc_opt = torch.optim.SGD(
      self.disc.parameters(), lr=c.disc_lr, momentum=c.momentum, weight_decay=c.disc_weight_decay
    )
    self.iteration = 0
    self._ep_len = torch.zeros(self.num_envs, device=self.device)
    self._ep_ret = torch.zeros(self.num_envs, device=self.device)

  # -- rollout --------------------------------------------------------------

  @torch.no_grad()
  def collect(self) -> dict[str, torch.Tensor]:
    c, N = self.cfg, self.num_envs
    buf: dict[str, list[torch.Tensor]] = {k: [] for k in (
      "obs", "act", "logp", "val", "next_val", "r_task", "term", "done", "phi_s", "phi_s1")}
    finished_len, finished_ret, n_term, n_trunc = [], [], 0, 0
    obs = self.obs
    for _ in range(c.num_steps):
      p_obs = obs["policy"].to(self.device)
      dist = self.actor.distribution(p_obs)
      act = dist.sample()
      next_obs, r_task, term, trunc, _ = self.env.step(act)
      # mjlab returns its internal buffers (reward, termination, and possibly
      # observations) and overwrites them in place on the next step: copy.
      next_obs = {k: v.to(self.device).clone() for k, v in next_obs.items()}
      r_task, term, trunc = r_task.to(self.device).clone().float(), term.to(self.device).clone(), trunc.to(self.device).clone()
      next_p = next_obs["policy"]
      buf["obs"].append(p_obs)
      buf["act"].append(act)
      buf["logp"].append(dist.log_prob(act).sum(-1))
      buf["val"].append(self.critic(p_obs))
      buf["next_val"].append(self.critic(next_p))  # pre-reset s_{t+1}
      buf["r_task"].append(r_task)
      buf["term"].append(term.float())
      done = term | trunc
      buf["done"].append(done.float())
      buf["phi_s"].append(obs["amp"])
      buf["phi_s1"].append(next_obs["amp"])  # pre-reset Phi(s_{t+1})

      self._ep_len += 1
      self._ep_ret += r_task
      done_ids = done.nonzero().flatten()
      if len(done_ids) > 0:
        finished_len.append(self._ep_len[done_ids].clone())
        finished_ret.append(self._ep_ret[done_ids].clone())
        n_term += int(term.sum())
        n_trunc += int(trunc.sum())
        self._ep_len[done_ids] = 0
        self._ep_ret[done_ids] = 0
        obs, _ = self.env.reset(env_ids=done_ids.to(self.env.device))
        obs = {k: v.to(self.device).clone() for k, v in obs.items()}
      else:
        obs = next_obs
    self.obs = obs
    out = {k: torch.stack(v) for k, v in buf.items()}
    out["ep_len"] = torch.cat(finished_len) if finished_len else torch.zeros(0, device=self.device)
    out["ep_ret"] = torch.cat(finished_ret) if finished_ret else torch.zeros(0, device=self.device)
    out["n_term"] = torch.tensor(n_term)
    out["n_trunc"] = torch.tensor(n_trunc)
    return out

  # -- rewards --------------------------------------------------------------

  @torch.no_grad()
  def style_rewards(self, transitions: torch.Tensor) -> torch.Tensor:
    self.disc.eval()
    d = self.disc(transitions)
    self.disc.train()
    return style_reward(d, variant=self.cfg.variant, scale=self.cfg.mimickit_reward_scale)

  # -- updates --------------------------------------------------------------

  def update_discriminator(self, agent_trans: torch.Tensor) -> dict[str, float]:
    c = self.cfg
    n = agent_trans.shape[0]
    # Normalizer: dataset + policy transitions (see module docstring).
    if self.disc.norm.count < c.norm_max_samples:
      demo_s, demo_s1 = self.demo_sampler(min(n, 4 * c.disc_batch_size))
      self.disc.norm.update(torch.cat([demo_s, demo_s1], -1).to(self.device))
      self.disc.norm.update(agent_trans)
    steps = max(1, c.disc_epochs * n // c.disc_batch_size)
    logs: dict[str, float] = {}
    for _ in range(steps):
      demo_s, demo_s1 = self.demo_sampler(c.disc_batch_size)
      demo = torch.cat([demo_s, demo_s1], -1).to(self.device)
      if c.use_replay:
        agent = self.replay.sample(c.disc_batch_size)
      else:  # current iteration only (no replay buffer)
        agent = agent_trans[torch.randint(0, n, (c.disc_batch_size,), device=self.device)]
      loss, info = discriminator_loss(self.disc, demo, agent, c.w_gp, c.variant, c.logit_reg)
      self.disc_opt.zero_grad()
      loss.backward()
      self.disc_opt.step()
      for k, v in info.items():
        logs[f"disc/{k}"] = logs.get(f"disc/{k}", 0.0) + v / steps
    return logs

  def update_policy(self, data: dict[str, torch.Tensor], adv: torch.Tensor, ret: torch.Tensor) -> dict[str, float]:
    c = self.cfg
    obs = data["obs"].flatten(0, 1)
    act = data["act"].flatten(0, 1)
    old_logp = data["logp"].flatten(0, 1)
    adv = adv.flatten()
    ret = ret.flatten()
    if c.normalize_advantages:
      adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = obs.shape[0]
    mb = max(1, n // c.num_minibatches)
    logs = {"ppo/policy_loss": 0.0, "ppo/value_loss": 0.0, "ppo/clip_frac": 0.0, "ppo/approx_kl": 0.0}
    count = 0
    for _ in range(c.ppo_epochs):
      perm = torch.randperm(n, device=self.device)
      for i in range(0, n, mb):
        idx = perm[i : i + mb]
        dist = self.actor.distribution(obs[idx])
        logp = dist.log_prob(act[idx]).sum(-1)
        ratio = torch.exp(logp - old_logp[idx])
        surr = torch.min(ratio * adv[idx], ratio.clamp(1 - c.clip, 1 + c.clip) * adv[idx])
        policy_loss = -surr.mean()
        value_loss = (self.critic(obs[idx]) - ret[idx]).pow(2).mean()
        self.actor_opt.zero_grad()
        policy_loss.backward()
        if c.max_grad_norm:
          torch.nn.utils.clip_grad_norm_(self.actor.parameters(), c.max_grad_norm)
        self.actor_opt.step()
        self.critic_opt.zero_grad()
        value_loss.backward()
        if c.max_grad_norm:
          torch.nn.utils.clip_grad_norm_(self.critic.parameters(), c.max_grad_norm)
        self.critic_opt.step()
        with torch.no_grad():
          logs["ppo/policy_loss"] += policy_loss.item()
          logs["ppo/value_loss"] += value_loss.item()
          logs["ppo/clip_frac"] += ((ratio - 1).abs() > c.clip).float().mean().item()
          logs["ppo/approx_kl"] += (old_logp[idx] - logp).mean().item()
        count += 1
    return {k: v / count for k, v in logs.items()}

  # -- one iteration of Algorithm 1 ----------------------------------------

  def lr_factor(self) -> float:
    """Step-size multiplier for the current iteration (1 without a schedule)."""
    c = self.cfg
    if c.lr_decay_iters <= 0:
      return 1.0
    return 1.0 - (1.0 - c.lr_final_frac) * min(self.iteration / c.lr_decay_iters, 1.0)

  def _apply_lr_schedule(self) -> float:
    c, f = self.cfg, self.lr_factor()
    for opt, base in ((self.actor_opt, c.actor_lr), (self.critic_opt, c.critic_lr), (self.disc_opt, c.disc_lr)):
      for g in opt.param_groups:
        g["lr"] = base * f
    return f

  def train_iteration(self) -> dict[str, float]:
    c = self.cfg
    lr_f = self._apply_lr_schedule()
    t0 = time.time()
    data = self.collect()
    t_collect = time.time() - t0
    trans = torch.cat([data["phi_s"], data["phi_s1"]], -1)  # (T, N, 2*phi)
    flat_trans = trans.flatten(0, 1)
    r_style = self.style_rewards(flat_trans).view_as(data["r_task"])
    rewards = c.w_G * data["r_task"] + c.w_S * r_style  # Eq. 4

    if c.use_replay:
      k = min(c.replay_push_per_iter, flat_trans.shape[0])
      self.replay.push(flat_trans[torch.randperm(flat_trans.shape[0], device=self.device)[:k]])
    logs = self.update_discriminator(flat_trans)

    adv, ret = compute_gae(rewards, data["val"], data["next_val"], data["term"], data["done"], c.gamma, c.lam)
    logs.update(self.update_policy(data, adv, ret))
    # Observation normalizer: updated after PPO so that the rollout's log-probs
    # and values were computed with the same statistics the update uses.
    if self.actor.obs_norm.count < c.norm_max_samples:
      self.actor.obs_norm.update(data["obs"].flatten(0, 1))
      self.critic.obs_norm.load_state_dict(self.actor.obs_norm.state_dict())

    self.iteration += 1
    logs.update({
      "iteration": float(self.iteration),
      "reward/task_mean": data["r_task"].mean().item(),
      "reward/style_mean": r_style.mean().item(),
      "reward/style_std": r_style.std().item(),
      "reward/total_mean": rewards.mean().item(),
      "episode/length_mean": data["ep_len"].mean().item() if data["ep_len"].numel() else float("nan"),
      "episode/task_return_mean": data["ep_ret"].mean().item() if data["ep_ret"].numel() else float("nan"),
      "episode/terminations": float(data["n_term"]),
      "episode/timeouts": float(data["n_trunc"]),
      "policy/out_w_abs": self.actor.mu[-1].weight.abs().mean().item(),  # init ~0.005
      "lr/factor": lr_f,
      "policy/mean_abs_action": data["act"].abs().mean().item(),
      "time/collect_s": t_collect,
      "time/iteration_s": time.time() - t0,
    })
    return logs

  # -- checkpointing ----------------------------------------------------------

  def state_dict(self, include_replay: bool = True) -> dict:
    """Everything needed to resume: networks (with their normalizers), optimizers,
    iteration counter, and optionally the discriminator replay buffer."""
    sd = {
      "actor": self.actor.state_dict(),
      "critic": self.critic.state_dict(),
      "disc": self.disc.state_dict(),
      "actor_opt": self.actor_opt.state_dict(),
      "critic_opt": self.critic_opt.state_dict(),
      "disc_opt": self.disc_opt.state_dict(),
      "cfg": asdict(self.cfg),
      "iteration": self.iteration,
    }
    if include_replay:
      sd["replay"] = {"data": self.replay.data.clone(), "head": self.replay._head, "size": len(self.replay)}
    return sd

  def load_state_dict(self, sd: dict, load_optimizers: bool = True) -> None:
    self.actor.load_state_dict(sd["actor"])
    self.critic.load_state_dict(sd["critic"])
    self.disc.load_state_dict(sd["disc"])
    if load_optimizers:
      self.actor_opt.load_state_dict(sd["actor_opt"])
      self.critic_opt.load_state_dict(sd["critic_opt"])
      self.disc_opt.load_state_dict(sd["disc_opt"])
    self.iteration = int(sd.get("iteration", 0))
    rep = sd.get("replay")
    if rep is not None and rep["data"].shape[1] == self.replay._data.shape[1]:
      n = min(rep["size"], self.replay.capacity)
      self.replay._data[:n] = rep["data"][:n].to(self.device)
      self.replay._size = n
      self.replay._head = rep["head"] % self.replay.capacity
