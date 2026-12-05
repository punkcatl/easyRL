"""SuperMimic training loop (paper Algorithm A.1).

**Iteration = one simulator step of all envs**, as in the official loop. Each iteration
collects one step with the current policy plus action noise ``N(0, 0.1²)`` (storing the
executed noisy action; resets drawn by return-based sampling). *Update rounds* run at
the update-to-data rate (0.4 per iteration at the paper's sizes); one round is

1. a world-model update on ``num_batches`` × ``batch_size`` k-step windows (Eq. 1),
2. a policy update on ``batch_size`` imagined rollouts of ``H`` steps (Eq. 2),
3. a critic fit to the rollout's λ-returns (Eq. 3).

So the paper's 320k iterations are 320k simulator steps, about 128k update rounds;
``max_iterations``, the LR schedule, logging and checkpoints all count iterations.

**Update-to-data ratio.** Table A.5 gives "update-to-data ratio 0.4" and the official
runner uses ``replay_ratio = 16`` with ``updates per env step = num_envs × replay_ratio /
(num_batches × batch_size × horizon)``. At the paper's sizes (4096 envs, 10 × 2048
windows, k = 8) this is exactly 0.4: the two are the same quantity. We keep
``replay_ratio`` (how often each collected transition is replayed by the world model)
as the knob, so reduced batch sizes keep the same data reuse, and derive the
updates-per-env-step ratio from it. A fractional ratio is realized with an accumulator.

**Learning rate.** Cosine decay from the base rate to 0.03× over 250k iterations (simulator
steps), then constant, for the world model, actor and critic (Table A.5; the official code
has no schedule).

**Imagined vs. simulator gap.** ``Gap/approx_*`` compares running means of imagined and
collected per-step rewards (different start states, noisy collection). ``Gap/strict_*``
(every ``gap_interval`` iterations) starts an H-step imagined rollout and an H-step
simulator rollout of the deterministic policy from the *same* live simulator states
(state, ξ, reference time, observation history) and compares per-step rewards and the
final states (normalized like the world-model loss). The simulator steps of the strict
evaluation are not stored; the buffer gets an episode break so no window spans them.

Simulator-side observations use the same pipeline as imagination: the proprio frame is
rebuilt from the noise-free ``full_state`` by the analytic observation head and noised
with the Table A.1 widths, and a 10-frame ring is kept per env (official runner).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from g1_supermimic.policy.imagination import Imagination, noisy_history
from g1_supermimic.policy.networks import ACTOR_HIDDEN, CRITIC_HIDDEN, LATENT_DIM, Critic, MotionTrackingActor
from g1_supermimic.policy.policy_learner import PolicyLearner, PolicyLearnerCfg
from g1_supermimic.runner.replay_buffer import FieldSpec, ReplayBuffer
from g1_supermimic.runner.reset_sampler import ReturnSampler, ReturnSamplerCfg
from g1_supermimic.task.observations import NUM_GOAL_FRAMES
from g1_supermimic.wm.dynamics import Dynamics
from g1_supermimic.wm.representation import build_representation
from g1_supermimic.wm.sim_context import SimContext
from g1_supermimic.wm.wm_learner import WorldModelLearner, WorldModelLearnerCfg


@dataclass
class RunnerCfg:
  buffer_size: int = 1000  # steps per env (Table A.5)
  history_length: int = 10
  action_noise_std: float = 0.1
  replay_ratio: float = 16.0
  max_iterations: int = 320_000
  lr_decay_iterations: int = 250_000
  lr_final_fraction: float = 0.03
  dynamics_hidden: tuple[int, ...] = (2048, 2048, 2048)
  actor_hidden: tuple[int, ...] = ACTOR_HIDDEN
  critic_hidden: tuple[int, ...] = CRITIC_HIDDEN
  latent_dim: int = LATENT_DIM
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  policy: PolicyLearnerCfg = field(default_factory=PolicyLearnerCfg)
  sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)
  log_interval: int = 100  # iterations (simulator steps)
  save_interval: int = 10_000
  gap_interval: int = 5_000  # 0 disables the strict gap evaluation
  compile: bool = False  # torch.compile the FK and the dynamics MLP (checkpoints stay compatible)
  tf32: bool = False
  max_wall_seconds: float = 0.0  # stop after this wall-clock time (0: no limit)
  seed: int = 0


def cosine_lr_factor(iteration: int, decay_iterations: int, final_fraction: float) -> float:
  """1 → ``final_fraction`` along a half cosine over ``decay_iterations``, then constant."""
  x = min(iteration, decay_iterations) / max(decay_iterations, 1)
  return final_fraction + (1.0 - final_fraction) * 0.5 * (1.0 + math.cos(math.pi * x))


def updates_per_env_step(num_envs: int, replay_ratio: float, wm: WorldModelLearnerCfg) -> float:
  """Update rounds per iteration (one simulator step of all envs), official ``Ratio`` formula."""
  return num_envs * replay_ratio / (wm.num_batches * wm.batch_size * wm.horizon)


def split_wm_goal(wm_goal: torch.Tensor, num_joints: int) -> torch.Tensor:
  """Actor goal ``[content, rel_rot6d]`` from the env's ``goal`` group ``[content, rel_pos, rel_rot6d]``."""
  content = NUM_GOAL_FRAMES * 2 * num_joints
  return torch.cat([wm_goal[:, :content], wm_goal[:, content + 3 * NUM_GOAL_FRAMES:]], dim=-1)


def apply_compile(rep, dynamics) -> None:
  """``torch.compile`` the FK and the dynamics MLP in place (bound ``forward`` only, so
  ``state_dict`` keys do not change)."""
  rep.fk.forward = torch.compile(rep.fk.forward)
  dynamics.mlp.forward = torch.compile(dynamics.mlp.forward)


class NonFiniteError(RuntimeError):
  """A world-model or policy update produced NaN/inf (a red flag: training stops)."""


class SuperMimicRunner:
  def __init__(self, env, cfg: RunnerCfg, log_dir: str | Path) -> None:
    self.env, self.cfg = env, cfg
    self.device = env.device
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    self.cmd = env.command_manager.get_term("motion")
    self.motion = self.cmd.motion
    self.rep = build_representation(env)
    self.ctx = SimContext.from_env(env)
    self.num_actions = env.action_manager.total_action_dim
    self.num_envs = env.num_envs

    self.dynamics = Dynamics.from_env(env, self.rep, self.ctx.output_dim, cfg.dynamics_hidden)
    self.wm_learner = WorldModelLearner(self.dynamics, self.rep, cfg.wm)
    frame_dim = 3 * self.rep.num_joints + 6
    actor_goal_dim = NUM_GOAL_FRAMES * (2 * self.rep.num_joints + 6)
    wm_goal_dim = NUM_GOAL_FRAMES * (2 * self.rep.num_joints + 9)
    self.actor = MotionTrackingActor(actor_goal_dim, frame_dim, self.num_actions, cfg.history_length,
                                     cfg.latent_dim, cfg.actor_hidden).to(self.device)
    self.critic = Critic(self.rep.rep_state_dim + wm_goal_dim + self.ctx.output_dim, cfg.critic_hidden).to(self.device)
    self.imagination = Imagination(self.dynamics, self.rep, self.ctx, self.motion, cfg.history_length,
                                   self.cmd.motion_anchor_body_index)
    self.policy_learner = PolicyLearner(self.actor, self.critic, self.imagination, cfg.policy,
                                        self.rep.max_step_reward())

    schema = {"state": FieldSpec(self.rep.full_state_dim), "action": FieldSpec(self.num_actions),
              "prev_action": FieldSpec(self.num_actions), "sim_ctx": FieldSpec(self.ctx.output_dim),
              "motion_time": FieldSpec(dtype=torch.long), "terminated": FieldSpec(dtype=torch.bool),
              "truncated": FieldSpec(dtype=torch.bool)}
    self.buffer = ReplayBuffer(schema, cfg.buffer_size, self.num_envs, device=self.device)

    self.sampler = ReturnSampler(cfg.sampler, self.motion.motion_starts, self.motion.motion_ends, env.step_dt,
                                 self.rep.max_step_reward(), self.num_envs, self.device)
    self.cmd.cfg.sampling_mode = "return"
    self.cmd.return_sampler = self.sampler

    self.updates_per_env_step = updates_per_env_step(self.num_envs, cfg.replay_ratio, cfg.wm)
    self.iteration = 0  # simulator steps
    self.update_rounds = 0
    self._credit = 0.0
    if cfg.compile:
      apply_compile(self.rep, self.dynamics)
    if cfg.tf32:
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
    self.writer = SummaryWriter(str(self.log_dir))
    self._obs = None
    self._ring = None
    self._log = {}
    # Per-env episode bookkeeping for the normalized return (paper §4: undiscounted return
    # divided by the largest value it can take over the episode).
    self._ep_reward = torch.zeros(self.num_envs, device=self.device)
    self._ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._ep_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

  # --- simulator-side observation ring ------------------------------------------------------------

  def _frames(self, obs) -> torch.Tensor:
    xi = self.ctx.read(self.env)
    prev = self.env.action_manager.action
    return self.rep.proprio_obs(self.rep.represent(obs["full_state"]), self.ctx.denormalize(xi, "encoder_bias"), prev)

  def _seed_ring(self, frames: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    """Fill the ring with one shared noise draw of the current frame (as after a reset)."""
    h = self.cfg.history_length
    window = frames.unsqueeze(1).expand(-1, h, -1)
    padded = torch.ones(frames.shape[0], h, dtype=torch.bool, device=self.device)
    padded[:, -1] = False
    seeded = noisy_history(self.rep, window, padded)
    if env_ids is None:
      self._ring = seeded
    else:
      self._ring[env_ids] = seeded[env_ids]

  def _advance_ring(self, frames: torch.Tensor, done: torch.Tensor) -> None:
    noisy = self.rep.add_sensor_noise(frames)
    self._ring = torch.cat([self._ring[:, 1:], noisy.unsqueeze(1)], dim=1)
    if done.any():
      self._seed_ring(frames, torch.where(done)[0])

  # --- collection --------------------------------------------------------------------------------

  def reset(self) -> None:
    obs, _ = self.env.reset()
    self._obs = obs
    self._seed_ring(self._frames(obs))
    self._ep_reward.zero_()
    self._ep_len.zero_()
    self._ep_start.copy_(self.cmd.time_steps)

  def _track_episodes(self, reward: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor) -> None:
    """Accumulate rewards; on episode end log the normalized return and length."""
    self._ep_reward += reward
    self._ep_len += 1
    done = terminated | truncated
    if not done.any():
      return
    ids = torch.where(done)[0]
    to_clip_end = self.motion.clip_end(self._ep_start[ids]) - self._ep_start[ids]
    possible = torch.minimum(to_clip_end, torch.full_like(to_clip_end, self.env.max_episode_length))
    possible = torch.where(truncated[ids], self._ep_len[ids], torch.maximum(possible, self._ep_len[ids]))
    norm = self._ep_reward[ids] / (self.rep.max_step_reward() * possible.clamp(min=1))
    for v in norm.tolist():
      self._accumulate("Sim/normalized_return", v)
    for v in self._ep_len[ids].tolist():
      self._accumulate("Sim/episode_length", float(v))
    self._ep_reward[ids] = 0.0
    self._ep_len[ids] = 0
    self._ep_start[ids] = self.cmd.time_steps[ids]

  def _sim_step(self, action: torch.Tensor):
    """Step the simulator, advance the observation ring; returns ``(reward, terminated, truncated, clip_end)``."""
    obs, reward, terminated, truncated, _ = self.env.step(action)
    clip_end = self.env.termination_manager.get_term("motion_end").bool()
    terminated, truncated = terminated.bool(), truncated.bool()
    self._advance_ring(self._frames(obs), terminated | truncated)
    self._obs = obs
    return reward, terminated, truncated, clip_end

  def _policy_inputs(self) -> torch.Tensor:
    return split_wm_goal(self._obs["goal"], self.rep.num_joints)

  @torch.no_grad()
  def collect_step(self) -> None:
    """One iteration's data: a simulator step with the noisy policy, stored in the buffer."""
    state = self._obs["full_state"].clone()
    xi = self.ctx.read(self.env).clone()
    prev_action = self.env.action_manager.action.clone()
    motion_time = self.cmd.time_steps.clone()
    goal = self._policy_inputs()
    newest_frame = self._ring[:, -1].clone()
    action = self.actor(goal, self._ring)
    action = action + self.cfg.action_noise_std * torch.randn_like(action)

    reward, terminated, truncated, clip_end = self._sim_step(action)
    self.buffer.insert(TensorDict({"state": state, "action": action, "prev_action": prev_action, "sim_ctx": xi,
                                   "motion_time": motion_time, "terminated": terminated, "truncated": truncated},
                                  batch_size=[self.num_envs]))
    self.sampler.record(motion_time, reward, terminated & ~truncated, clip_end, truncated & ~clip_end)
    self._track_episodes(reward, terminated & ~truncated, truncated)
    self.dynamics.update_normalization(self.rep.represent(state), action)
    self.actor.update_normalization(goal, newest_frame)
    self._accumulate("Sim/reward_per_step", (reward.mean() / self.env.step_dt).item())
    self._accumulate("Sim/fall_rate", terminated.float().mean().item())

  # --- training ------------------------------------------------------------------------------------

  def _ready(self) -> bool:
    need = max(self.cfg.wm.horizon + 1, self.cfg.history_length)
    return self.buffer.num_transitions >= need

  def lr_factor(self) -> float:
    return cosine_lr_factor(self.iteration, self.cfg.lr_decay_iterations, self.cfg.lr_final_fraction)

  def _set_lr(self) -> None:
    f = self.lr_factor()
    for opt, base in ((self.wm_learner.optimizer, self.cfg.wm.lr),
                      (self.policy_learner.actor_optimizer, self.cfg.policy.lr),
                      (self.policy_learner.critic_optimizer, self.cfg.policy.lr)):
      for g in opt.param_groups:
        g["lr"] = base * f

  def update_round(self) -> dict[str, float]:
    """World-model update, policy update and critic fit (Algorithm A.1 steps 4-8)."""
    self._set_lr()
    stats = self.wm_learner.update(self.buffer)
    window, padded = self.buffer.sample_causal(self.cfg.history_length, self.cfg.policy.batch_size)
    stats.update(self.policy_learner.update(window, padded))
    self.update_rounds += 1
    bad = [k for k in ("Loss/state", "Grad/norm", "Policy/objective", "Policy/grad_norm", "Critic/loss")
           if k in stats and not math.isfinite(stats[k])]
    if bad:
      path = self.save(self.log_dir / f"nonfinite_{self.iteration}.pt")
      raise NonFiniteError(f"non-finite {bad} at iteration {self.iteration} (checkpoint {path})")
    return stats

  def learn(self, num_iterations: int | None = None) -> None:
    """Run ``num_iterations`` more iterations (simulator steps); default: up to ``max_iterations``."""
    target = self.cfg.max_iterations if num_iterations is None else self.iteration + num_iterations
    if self._obs is None:
      self.reset()
    t0 = start = time.time()
    while self.iteration < target:
      if self.cfg.max_wall_seconds and time.time() - start > self.cfg.max_wall_seconds:
        print(f"[INFO] wall-clock budget reached at iteration {self.iteration}")
        break
      self.collect_step()
      self.iteration += 1
      if self._ready():
        self._credit += self.updates_per_env_step
        while self._credit >= 1.0:
          self._credit -= 1.0
          for k, v in self.update_round().items():
            self._accumulate(k, v)
      if self.cfg.gap_interval and self.iteration % self.cfg.gap_interval == 0 and self._ready():
        for k, v in self.strict_gap().items():
          self._accumulate(k, v)
      if self.iteration % self.cfg.log_interval == 0:
        self._flush_logs(time.time() - t0)
        t0 = time.time()
      if self.iteration % self.cfg.save_interval == 0:
        self.save()

  # --- imagined vs. simulator gap ------------------------------------------------------------

  @torch.no_grad()
  def strict_gap(self, horizon: int | None = None) -> dict[str, float]:
    """Imagined and simulator rollouts of the deterministic policy from the same live states."""
    h = self.cfg.policy.horizon if horizon is None else horizon
    was_training = self.actor.training
    self.actor.eval()
    self.buffer.mark_episode_break()
    imag = self.imagination
    obs = imag.reset_from(self._obs["full_state"], self.ctx.read(self.env), self.cmd.time_steps,
                          self.env.action_manager.action, self._ring.clone())
    r_im = []
    for _ in range(h):
      obs, r, _ = imag.step(self.actor(obs["goal"], obs["history"]))
      r_im.append(r)
    r_sim, alive_steps = [], []
    alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    for _ in range(h):
      alive_steps.append(alive.clone())
      reward, terminated, truncated, _ = self._sim_step(self.actor(self._policy_inputs(), self._ring))
      r_sim.append(reward)
      alive &= ~(terminated | truncated)
    r_im, r_sim, mask = torch.stack(r_im), torch.stack(r_sim), torch.stack(alive_steps).float()
    dt = self.env.step_dt
    stats = {
      "Gap/strict_reward_per_step": ((r_im - r_sim) * mask).sum().item() / max(mask.sum().item(), 1.0) / dt,
      "Gap/strict_imagined_reward_per_step": (r_im * mask).sum().item() / max(mask.sum().item(), 1.0) / dt,
      "Gap/strict_sim_reward_per_step": (r_sim * mask).sum().item() / max(mask.sum().item(), 1.0) / dt,
      "Gap/strict_alive_fraction": alive.float().mean().item(),
    }
    if alive.any():
      full = self._obs["full_state"][alive]
      pred_rep, pred_aux = imag.rep_state[alive].unsqueeze(1), imag.aux[alive].unsqueeze(1)
      _, per_step = self.wm_learner.state_loss(pred_rep, pred_aux, self.rep.represent(full).unsqueeze(1),
                                               self.rep.aux_state(full).unsqueeze(1))
      stats["Gap/strict_final_state_error"] = per_step.item()
    self.actor.train(was_training)
    return stats

  # --- logging -------------------------------------------------------------------------------------

  def _accumulate(self, key: str, value: float) -> None:
    s, n = self._log.get(key, (0.0, 0))
    self._log[key] = (s + value, n + 1)

  def _flush_logs(self, elapsed: float) -> dict[str, float]:
    means = {k: s / n for k, (s, n) in self._log.items()}
    if "Policy/imagined_reward_per_step" in means and "Sim/reward_per_step" in means:
      means["Gap/approx_imagined_minus_sim_reward_per_step"] = (means["Policy/imagined_reward_per_step"]
                                                                - means["Sim/reward_per_step"])
    means["Perf/update_rounds"] = float(self.update_rounds)
    means["Perf/seconds_per_log_interval"] = elapsed
    means["LR/factor"] = self.lr_factor()
    for k, v in means.items():
      self.writer.add_scalar(k, v, self.iteration)
    self.writer.flush()
    self._log = {}
    self.last_logged = means
    return means

  # --- checkpointing -----------------------------------------------------------------------------

  def save(self, path: str | Path | None = None) -> Path:
    path = Path(path) if path is not None else self.log_dir / f"model_{self.iteration}.pt"
    torch.save({
      "iteration": self.iteration, "update_rounds": self.update_rounds, "credit": self._credit,
      "cfg": asdict(self.cfg),
      "dynamics": self.dynamics.state_dict(), "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
      "wm_optimizer": self.wm_learner.optimizer.state_dict(),
      "actor_optimizer": self.policy_learner.actor_optimizer.state_dict(),
      "critic_optimizer": self.policy_learner.critic_optimizer.state_dict(),
      "sampler": self.sampler.state_dict(),
    }, path)
    return path

  def load(self, path: str | Path, load_sampler: bool = True) -> None:
    """Resume from a checkpoint. The replay buffer is not saved; it refills before updates resume.

    ``load_sampler=False`` skips the reset-sampler state (e.g. evaluating on another motion set).
    """
    ckpt = torch.load(path, map_location=self.device, weights_only=False)
    self.dynamics.load_state_dict(ckpt["dynamics"])
    self.actor.load_state_dict(ckpt["actor"])
    self.critic.load_state_dict(ckpt["critic"])
    self.wm_learner.optimizer.load_state_dict(ckpt["wm_optimizer"])
    self.policy_learner.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
    self.policy_learner.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
    if load_sampler:
      self.sampler.load_state_dict(ckpt["sampler"])
    self.iteration, self.update_rounds, self._credit = ckpt["iteration"], ckpt["update_rounds"], ckpt["credit"]
