"""Milestone 2 A: multi-clip motion library with per-clip boundaries."""

from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import REAL_MOTION_DIR
from g1_supermimic.task.motion_library import MultiClipMotionLoader, resolve_motion_files
from g1_supermimic.task.observations import NUM_GOAL_FRAMES, goal_frame_indices

TRACKED_IDX = torch.tensor([0, 4, 6, 12])  # any subset of the 30 robot bodies


def test_resolve_motion_files(synthetic_clips):
  d = synthetic_clips[0].parent
  assert resolve_motion_files(str(synthetic_clips[0])) == [str(synthetic_clips[0])]
  assert resolve_motion_files([str(p) for p in synthetic_clips]) == [str(p) for p in synthetic_clips]
  assert resolve_motion_files(str(d)) == sorted(str(p) for p in d.glob("*.npz"))
  assert resolve_motion_files(str(d / "clip*.npz")) == sorted(str(p) for p in d.glob("clip*.npz"))
  with pytest.raises(FileNotFoundError):
    resolve_motion_files(str(d / "nothing*.npz"))


def test_concatenation_and_boundaries(synthetic_clips):
  m = MultiClipMotionLoader([str(p) for p in synthetic_clips], TRACKED_IDX)
  assert m.motion_ends.tolist() == [40, 95, 125]
  assert m.motion_starts.tolist() == [0, 40, 95]
  assert m.time_step_total == 125
  assert m.motion_names == ["clip0", "clip1", "clip2"]
  assert m.fps == 50.0
  assert m.body_pos_w.shape == (125, 4, 3) and m.joint_pos.shape == (125, 29)
  raw = np.load(synthetic_clips[1])
  torch.testing.assert_close(m.joint_pos[40:95], torch.as_tensor(raw["joint_pos"]))
  torch.testing.assert_close(m.body_quat_w[40:95], torch.as_tensor(raw["body_quat_w"][:, TRACKED_IDX.numpy()]))
  frames = torch.tensor([0, 39, 40, 94, 95, 124])
  assert m.clip_of(frames).tolist() == [0, 0, 1, 1, 2, 2]
  assert m.clip_end(frames).tolist() == [40, 40, 95, 95, 125, 125]
  assert m.is_last_frame(frames).tolist() == [False, True, False, True, False, True]
  assert m.duration_s == pytest.approx(125 / 50.0)


def test_single_file_matches_mjlab_loader(synthetic_clips):
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  ours = MultiClipMotionLoader(str(synthetic_clips[0]), TRACKED_IDX)
  ref = MotionLoader(str(synthetic_clips[0]), TRACKED_IDX)
  for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
    torch.testing.assert_close(getattr(ours, k), getattr(ref, k))
  assert ours.time_step_total == ref.time_step_total
  assert ours.motion_ends.tolist() == [ref.time_step_total]


def test_rejects_bad_clips(synthetic_clips, tmp_path):
  short = tmp_path / "short.npz"
  raw = dict(np.load(synthetic_clips[0]))
  np.savez(short, **{k: v[:1] if k != "fps" else v for k, v in raw.items()})
  with pytest.raises(ValueError, match="fewer than 2"):
    MultiClipMotionLoader([str(synthetic_clips[0]), str(short)], TRACKED_IDX)
  other_fps = tmp_path / "fps30.npz"
  np.savez(other_fps, **{**raw, "fps": np.array([30.0])})
  with pytest.raises(ValueError, match="fps"):
    MultiClipMotionLoader([str(synthetic_clips[0]), str(other_fps)], TRACKED_IDX)


def test_goal_window_never_crosses_a_clip_boundary(synthetic_clips):
  m = MultiClipMotionLoader([str(p) for p in synthetic_clips], TRACKED_IDX)
  t = torch.arange(m.time_step_total)
  idx = goal_frame_indices(t, m)
  assert idx.shape == (m.time_step_total, NUM_GOAL_FRAMES)
  clip = m.clip_of(t)
  assert (m.clip_of(idx.flatten()).view_as(idx) == clip[:, None]).all()  # same clip as t
  assert (idx[:, 0] == t).all()
  assert ((idx[:, 1:] - idx[:, :-1]) >= 0).all()
  last = m.clip_end(t) - 1
  assert (idx[m.is_last_frame(t)] == last[m.is_last_frame(t), None]).all()


def test_goal_window_single_clip_loader_still_works(synthetic_clips):
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  ref = MotionLoader(str(synthetic_clips[0]), TRACKED_IDX)
  idx = goal_frame_indices(torch.tensor([0, 38, 39]), ref)
  assert idx[0].tolist() == [0, 5, 10, 15, 20, 25, 30, 35, 39, 39]
  assert (idx[1:] >= 38).all() and (idx <= 39).all()


def test_all_lafan1_clips_total_duration():
  files = sorted(REAL_MOTION_DIR.glob("*.npz")) if REAL_MOTION_DIR.exists() else []
  if len(files) != 40:
    pytest.skip(f"expected 40 LAFAN1 npz files in {REAL_MOTION_DIR}, found {len(files)}")
  m = MultiClipMotionLoader(str(REAL_MOTION_DIR), torch.tensor([0]))
  assert len(m.motion_names) == 40
  hours = m.duration_s / 3600.0
  assert hours == pytest.approx(2.45, abs=0.05), hours  # paper Figure 4: 40 clips, 2.45 h
