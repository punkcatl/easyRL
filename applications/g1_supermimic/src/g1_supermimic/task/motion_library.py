"""Multi-clip motion library for the tracking task (needed for the 40-clip LAFAN1 run).

mjlab 1.4.0's ``MotionLoader`` holds one npz. SuperMimic trains on a motion
library (paper §3.1), so this module concatenates many clips and keeps their
boundaries, following the official ``mjlab_research`` loader:

- frames are indexed globally; ``motion_ends[i]`` is the exclusive end frame of
  clip ``i`` (cumulative lengths), ``motion_starts[i]`` its first frame;
- a reset frame is never a clip's last frame, so every episode can advance at least once;
- reaching the last frame of a clip ends the episode as a truncation
  (``motion_end`` termination, ``time_out=True``), after which the reset draws a
  new start frame, possibly in another clip. Time never runs into the next clip.

``MultiClipMotionLoader`` exposes the same attributes as mjlab's ``MotionLoader``
(``joint_pos``, ``body_pos_w``, ..., ``time_step_total``), so mjlab's
``MotionCommand`` logic, rewards and observations work unchanged on it.
"""

from __future__ import annotations

import copy
import glob
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

BODY_FIELDS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def resolve_motion_files(source: str | list[str] | tuple[str, ...]) -> list[str]:
  """An npz path, a list of paths, a directory (all ``*.npz``, sorted) or a glob pattern."""
  if isinstance(source, (list, tuple)):
    files = [str(s) for s in source]
  elif os.path.isdir(source):
    files = sorted(glob.glob(os.path.join(source, "*.npz")))
  elif any(c in source for c in "*?["):
    files = sorted(glob.glob(source))
  else:
    files = [source]
  if not files or any(not os.path.isfile(f) for f in files):
    raise FileNotFoundError(f"no motion files for {source!r}")
  return files


class MultiClipMotionLoader:
  """Concatenated reference clips (mjlab ``csv_to_npz`` layout) with per-clip boundaries.

  Only the tracked bodies (``body_indexes``, robot-local indices) are kept, like
  mjlab's loader exposes them.
  """

  def __init__(self, motion_file: str | list[str], body_indexes: torch.Tensor, device: str = "cpu") -> None:
    files = resolve_motion_files(motion_file)
    idx = np.asarray(body_indexes.cpu())
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("joint_pos", "joint_vel", *BODY_FIELDS)}
    lengths, fps = [], None
    for path in files:
      with np.load(path) as data:
        clip_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        if fps is None:
          fps = clip_fps
        elif clip_fps != fps:
          raise ValueError(f"{path}: fps {clip_fps} differs from {fps} of {files[0]}")
        n = data["joint_pos"].shape[0]
        if n < 2:
          raise ValueError(f"{path}: {n} frame(s), fewer than 2")
        lengths.append(n)
        parts["joint_pos"].append(data["joint_pos"].astype(np.float32))
        parts["joint_vel"].append(data["joint_vel"].astype(np.float32))
        for k in BODY_FIELDS:
          parts[k].append(data[k][:, idx].astype(np.float32))
    t = lambda k: torch.from_numpy(np.concatenate(parts[k])).to(device)
    self.joint_pos, self.joint_vel = t("joint_pos"), t("joint_vel")
    self.body_pos_w, self.body_quat_w = t("body_pos_w"), t("body_quat_w")
    self.body_lin_vel_w, self.body_ang_vel_w = t("body_lin_vel_w"), t("body_ang_vel_w")
    self.fps = fps
    self.motion_names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    self.motion_ends = torch.as_tensor(np.cumsum(lengths), dtype=torch.long, device=device)
    self.motion_starts = torch.cat([self.motion_ends.new_zeros(1), self.motion_ends[:-1]])
    self.time_step_total = int(self.motion_ends[-1])

  @property
  def duration_s(self) -> float:
    return self.time_step_total / self.fps

  def clip_of(self, frames: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(self.motion_ends, frames.contiguous(), right=True).clamp(max=len(self.motion_ends) - 1)

  def clip_end(self, frames: torch.Tensor) -> torch.Tensor:
    """Exclusive end frame of the clip containing each frame."""
    return self.motion_ends[self.clip_of(frames)]

  def is_last_frame(self, frames: torch.Tensor) -> torch.Tensor:
    return frames + 1 == self.clip_end(frames)


def clip_ends_of(motion, frames: torch.Tensor) -> torch.Tensor:
  """Exclusive clip end per frame; a single-clip mjlab ``MotionLoader`` has one clip."""
  if hasattr(motion, "clip_end"):
    return motion.clip_end(frames)
  return torch.full_like(frames, motion.time_step_total)


class MultiClipMotionCommand(MotionCommand):
  """mjlab's ``MotionCommand`` over a :class:`MultiClipMotionLoader`.

  Overrides only what must know about clip boundaries: building the loader,
  drawing reset frames and advancing time.
  """

  cfg: MultiClipMotionCommandCfg

  def __init__(self, cfg: MultiClipMotionCommandCfg, env: ManagerBasedRlEnv) -> None:
    files = resolve_motion_files(cfg.motion_file)
    # The parent constructor loads ``motion_file`` with mjlab's single-clip loader;
    # give it the first clip, then swap in the full library and resize the bins.
    first = copy.copy(cfg)
    first.motion_file = files[0]
    super().__init__(first, env)
    self.cfg = cfg
    self.motion = MultiClipMotionLoader(files, self.body_indexes, device=self.device)
    self.bin_count = int(self.motion.time_step_total // (1 / env.step_dt)) + 1
    self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
    self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
    # Set by the runner for ``sampling_mode="return"`` (paper Appendix D.1).
    self.return_sampler = None

  def _draw_frames(self, env_ids: torch.Tensor) -> None:
    mode = self.cfg.sampling_mode
    if mode == "start":
      clips = torch.randint(len(self.motion.motion_starts), (len(env_ids),), device=self.device)
      self.time_steps[env_ids] = self.motion.motion_starts[clips]
    elif mode == "uniform":
      self._uniform_sampling(env_ids)
    elif mode == "return":
      if self.return_sampler is None:  # before the runner attaches it: uniform
        self._uniform_sampling(env_ids)
      else:
        self.time_steps[env_ids] = self.return_sampler.sample_frames(len(env_ids))
    else:
      assert mode == "adaptive"
      self._adaptive_sampling(env_ids)
    # A reset frame is never a clip's last frame (official loader rule).
    frames = self.time_steps[env_ids]
    self.time_steps[env_ids] = torch.where(self.motion.is_last_frame(frames), frames - 1, frames)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Draw reset frames, then reset the robot to the reference there (mjlab's RSI with noise)."""
    self._draw_frames(env_ids)
    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()
    keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    pose = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
    r = sample_uniform(pose[:, 0], pose[:, 1], (len(env_ids), 6), device=self.device)
    root_pos += r[:, 0:3]
    root_ori = quat_mul(quat_from_euler_xyz(r[:, 3], r[:, 4], r[:, 5]), root_ori)
    vel = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
    r = sample_uniform(vel[:, 0], vel[:, 1], (len(env_ids), 6), device=self.device)
    root_lin_vel += r[:, :3]
    root_ang_vel += r[:, 3:]
    joint_pos = self.joint_pos[env_ids].clone()
    joint_pos += sample_uniform(
      self.cfg.joint_position_range[0], self.cfg.joint_position_range[1], joint_pos.shape, device=self.device
    )
    self._write_reference_state_to_sim(
      env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, self.joint_vel[env_ids]
    )

  def _update_command(self) -> None:
    self.time_steps += 1
    # Normally ``motion_end`` truncates the episode on a clip's last frame first;
    # this guard keeps time inside its clip if that termination is disabled.
    left = torch.where(self.time_steps == clip_ends_of(self.motion, self.time_steps - 1))[0]
    if left.numel() > 0:
      self._resample_command(left)
      self._env.sim.forward()
    self.update_relative_body_poses()
    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class MultiClipMotionCommandCfg(MotionCommandCfg):
  motion_file: str | list[str]  # npz path, list of paths, directory or glob
  # Adds "return" (return-based reset sampling, set via ``command.return_sampler``).
  sampling_mode: str = "adaptive"

  def build(self, env: ManagerBasedRlEnv) -> MultiClipMotionCommand:
    return MultiClipMotionCommand(self, env)


def motion_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  """True where the current reference frame is the last frame of its clip (truncation)."""
  cmd = cast(MotionCommand, env.command_manager.get_term(command_name))
  return cmd.time_steps + 1 == clip_ends_of(cmd.motion, cmd.time_steps)
