"""Simulator-side machinery shared by SuperMimic, the PPO-Sim baseline and evaluation.

Both methods must see the same task (paper §4.1: PPO-Sim "shares SuperMimic's motions,
observations, reward, termination, domain randomization, ... and evaluation protocol"),
so the observation pipeline lives here once: the proprio frame is rebuilt from the
noise-free ``full_state`` by the analytic observation head, noised with the Table A.1
widths, and kept in a 10-frame ring per env; the actor goal is the env's ``goal`` group
without ``rel_pos``; the critic input is ``[ŝ, wm_goal, ξ]``. Also here: return-based
reset sampling, per-episode normalized return, logging, and wall-clock checkpointing
with retention (latest ``keep`` full checkpoints + the best one + a small policy-only
snapshot per checkpoint for offline evaluation).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from g1_supermimic.policy.imagination import noisy_history
from g1_supermimic.runner.reset_sampler import ReturnSampler, ReturnSamplerCfg
from g1_supermimic.task.observations import NUM_GOAL_FRAMES
from g1_supermimic.wm.representation import build_representation
from g1_supermimic.wm.sim_context import SimContext


def split_wm_goal(wm_goal: torch.Tensor, num_joints: int) -> torch.Tensor:
  """Actor goal ``[content, rel_rot6d]`` from the env's ``goal`` group ``[content, rel_pos, rel_rot6d]``."""
  content = NUM_GOAL_FRAMES * 2 * num_joints
  return torch.cat([wm_goal[:, :content], wm_goal[:, content + 3 * NUM_GOAL_FRAMES:]], dim=-1)


class SimRunner:
  """Base for runners that act in the mjlab tracking env."""

  def __init__(self, env, log_dir: str | Path, seed: int, history_length: int,
               sampler_cfg: ReturnSamplerCfg | None, save_every_seconds: float = 0.0, keep: int = 3,
               actor_obs: str = "proprio") -> None:
    self.env = env
    self.device = env.device
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    self.history_length = history_length
    self.cmd = env.command_manager.get_term("motion")
    self.motion = self.cmd.motion
    self.rep = build_representation(env)
    self.ctx = SimContext.from_env(env)
    self.num_actions = env.action_manager.total_action_dim
    self.num_envs = env.num_envs
    # Actor observation: "proprio" (paper Table A.1, noisy, 10 frames) or "rep_state"
    # (official default: the noise-free WM state ŝ, usually with history 1).
    self.actor_obs = actor_obs
    self.frame_dim = self.rep.rep_state_dim if actor_obs == "rep_state" else 3 * self.rep.num_joints + 6
    self.actor_goal_dim = NUM_GOAL_FRAMES * (2 * self.rep.num_joints + 6)
    self.wm_goal_dim = NUM_GOAL_FRAMES * (2 * self.rep.num_joints + 9)
    self.critic_input_dim = self.rep.rep_state_dim + self.wm_goal_dim + self.ctx.output_dim
    self.sampler = None
    if sampler_cfg is not None:
      self.sampler = ReturnSampler(sampler_cfg, self.motion.motion_starts, self.motion.motion_ends, env.step_dt,
                                   self.rep.max_step_reward(), self.num_envs, self.device)
      self.cmd.cfg.sampling_mode = "return"
      self.cmd.return_sampler = self.sampler
    self.writer = SummaryWriter(str(self.log_dir))
    self._obs = None
    self._ring = None
    self._log = {}
    self.last_logged: dict[str, float] = {}
    # Per-env episode bookkeeping for the normalized return (paper §4: undiscounted return
    # divided by the largest value it can take over the episode).
    self._ep_reward = torch.zeros(self.num_envs, device=self.device)
    self._ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._ep_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    # Wall-clock checkpointing.
    self.save_every_seconds = save_every_seconds
    self.keep = keep
    self.wall_start = time.time()
    self.wall_offset = 0.0  # wall-clock seconds of earlier runs (resume)
    self._last_ckpt_wall = 0.0
    self._best_return = -float("inf")

  # --- simulator-side observation ring ------------------------------------------------------------

  def _frames(self, obs) -> torch.Tensor:
    if self.actor_obs == "rep_state":
      return self.rep.represent(obs["full_state"])
    xi = self.ctx.read(self.env)
    prev = self.env.action_manager.action
    return self.rep.proprio_obs(self.rep.represent(obs["full_state"]), self.ctx.denormalize(xi, "encoder_bias"), prev)

  def _seed_ring(self, frames: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    """Fill the ring with one shared noise draw of the current frame (as after a reset)."""
    h = self.history_length
    window = frames.unsqueeze(1).expand(-1, h, -1)
    padded = torch.ones(frames.shape[0], h, dtype=torch.bool, device=self.device)
    padded[:, -1] = False
    seeded = noisy_history(self.rep, window, padded, noise=self.actor_obs == "proprio")
    if env_ids is None:
      self._ring = seeded
    else:
      self._ring[env_ids] = seeded[env_ids]

  def _advance_ring(self, frames: torch.Tensor, done: torch.Tensor) -> None:
    noisy = self.rep.add_sensor_noise(frames) if self.actor_obs == "proprio" else frames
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

  def _accumulate(self, key: str, value: float) -> None:
    s, n = self._log.get(key, (0.0, 0))
    self._log[key] = (s + value, n + 1)


  def critic_inputs(self) -> torch.Tensor:
    """``[ŝ, wm_goal, ξ]`` of the current simulator state (same layout as the imagination's)."""
    full = self._obs["full_state"]
    return torch.cat([self.rep.represent(full), self._obs["goal"], self.ctx.read(self.env)], dim=-1)

  def write_scalars(self, means: dict[str, float], step: int) -> None:
    means["Perf/wall_clock_hours"] = self.wall_seconds() / 3600.0
    for k, v in means.items():
      self.writer.add_scalar(k, v, step)
    self.writer.flush()

  # --- wall-clock checkpoints ------------------------------------------------------------------

  def wall_seconds(self) -> float:
    return self.wall_offset + time.time() - self.wall_start

  def policy_snapshot(self) -> dict:
    """Small checkpoint for offline evaluation; subclasses add the actor and its kind."""
    raise NotImplementedError

  def save(self, path: str | Path | None = None) -> Path:
    raise NotImplementedError

  def maybe_checkpoint(self, iteration: int, score: float | None) -> Path | None:
    """Every ``save_every_seconds`` of wall clock: a full checkpoint (keep the latest ``keep``),
    a policy snapshot (kept, for return-vs-wall-clock evaluation) and ``best.pt`` when
    ``score`` (training normalized return of the last log window) improves."""
    if not self.save_every_seconds or self.wall_seconds() - self._last_ckpt_wall < self.save_every_seconds:
      return None
    self._last_ckpt_wall = self.wall_seconds()
    path = self.save(self.log_dir / f"ckpt_{iteration}.pt")
    snap = self.policy_snapshot()
    snap.update(iteration=iteration, wall_seconds=self.wall_seconds(), score=score)
    torch.save(snap, self.log_dir / f"policy_{int(self.wall_seconds()):07d}s_it{iteration}.pt")
    if score is not None and score > self._best_return:
      self._best_return = score
      (self.log_dir / "best.pt").write_bytes(path.read_bytes())
    ckpts = sorted(self.log_dir.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for old in ckpts[:-self.keep]:
      old.unlink()
    return path
