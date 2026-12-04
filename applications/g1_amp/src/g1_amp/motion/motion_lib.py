"""Motion library for AMP.

Provides the two things AMP needs from the reference data:

* random dataset transitions (Phi(s), Phi(s')) for the discriminator (AMP Eq. 6/8,
  "d_M(s, s')"), where s' is the frame one *control step* after s;
* random full states for reference state initialization (RSI, AMP §6.3).

Features of every frame are precomputed once with ``features.features_from_body_arrays``,
the same function used on simulator states.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from g1_amp.amp.features import features_from_body_arrays
from g1_amp.robots import BODY_NAMES, KEY_BODY_NAMES


class MotionLib:
  def __init__(
    self,
    files: Sequence[str | Path],
    control_dt: float = 0.02,
    device: str | torch.device = "cpu",
    include_root_tilt: bool = True,
    include_root_height: bool = False,
  ) -> None:
    assert len(files) > 0, "no motion files"
    self.device = torch.device(device)
    self.clip_names = [Path(f).stem for f in files]
    data = [np.load(f) for f in files]
    fps = {float(d["fps"][0]) for d in data}
    assert len(fps) == 1, f"clips have different fps: {fps}"
    self.fps = fps.pop()
    step = control_dt * self.fps
    assert abs(step - round(step)) < 1e-6 and round(step) >= 1, (
      f"control_dt {control_dt} is not a multiple of the motion frame time 1/{self.fps}"
    )
    self.step = int(round(step))
    self.control_dt = control_dt

    def cat(key):
      return torch.from_numpy(np.concatenate([d[key] for d in data])).float().to(self.device)

    self.joint_pos = cat("joint_pos")
    self.joint_vel = cat("joint_vel")
    self.body_pos_w = cat("body_pos_w")
    self.body_quat_w = cat("body_quat_w")
    self.body_lin_vel_w = cat("body_lin_vel_w")
    self.body_ang_vel_w = cat("body_ang_vel_w")
    assert self.body_pos_w.shape[1] == len(BODY_NAMES), "body layout must follow BODY_NAMES"

    lengths = [d["joint_pos"].shape[0] for d in data]
    self.clip_num_frames = torch.tensor(lengths, device=self.device)
    self.clip_start = torch.cumsum(self.clip_num_frames, 0) - self.clip_num_frames
    self.clip_id_of_frame = torch.repeat_interleave(torch.arange(len(lengths), device=self.device), self.clip_num_frames)
    self.total_duration = sum((n - 1) / self.fps for n in lengths)

    self.key_body_ids = [BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
    self.features = features_from_body_arrays(
      self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w,
      self.joint_pos, self.joint_vel, self.key_body_ids,
      include_root_tilt=include_root_tilt, include_root_height=include_root_height,
    )

    # Global frame indices that can start a transition (s' stays in the same clip).
    starts = []
    for c, n in enumerate(lengths):
      if n > self.step:
        starts.append(torch.arange(n - self.step, device=self.device) + int(self.clip_start[c]))
    self._pair_starts = torch.cat(starts)
    # RSI may start on any frame.
    self._num_frames = int(self.clip_num_frames.sum())

  @property
  def num_clips(self) -> int:
    return len(self.clip_names)

  def _randint(self, high: int, n: int, generator: torch.Generator | None) -> torch.Tensor:
    idx = torch.randint(0, high, (n,), generator=generator)
    return idx.to(self.device)

  def sample_transitions(self, n: int, generator: torch.Generator | None = None):
    """n dataset transitions (Phi(s), Phi(s')), uniform over all valid frames."""
    start = self._pair_starts[self._randint(len(self._pair_starts), n, generator)]
    return self.features[start], self.features[start + self.step]

  def sample_states(self, n: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """n full states for RSI, uniform over all frames of all clips."""
    idx = self._randint(self._num_frames, n, generator)
    clip = self.clip_id_of_frame[idx]
    return {
      "root_pos": self.body_pos_w[idx, 0],
      "root_quat": self.body_quat_w[idx, 0],
      "root_lin_vel_w": self.body_lin_vel_w[idx, 0],
      "root_ang_vel_w": self.body_ang_vel_w[idx, 0],
      "joint_pos": self.joint_pos[idx],
      "joint_vel": self.joint_vel[idx],
      "clip_ids": clip,
      "frame_ids": idx - self.clip_start[clip],
    }
