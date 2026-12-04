"""Motion library: (Phi(s), Phi(s')) sampling and RSI states."""

from pathlib import Path

import numpy as np
import pytest
import torch

from g1_amp.amp import features as F
from g1_amp.motion.motion_lib import MotionLib
from g1_amp.robots import BODY_NAMES, KEY_BODY_NAMES

NPZ = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz")
J0 = 12  # feature index of joint_pos[0] with the default flags (tilt on, height off)


def _fake_clip(path: Path, n: int, offset: float):
  """Synthetic clip whose joint_pos[t, 0] encodes (offset + t) for index checks."""
  B = len(BODY_NAMES)
  body_pos = np.zeros((n, B, 3), np.float32)
  body_pos[:, :, 2] = 0.8
  body_pos[:, 0, 0] = np.arange(n) * 0.02  # root moves +x at 1 m/s
  quat = np.zeros((n, B, 4), np.float32)
  quat[..., 0] = 1.0
  lin = np.zeros((n, B, 3), np.float32)
  lin[:, 0, 0] = 1.0
  jp = np.zeros((n, 29), np.float32)
  jp[:, 0] = offset + np.arange(n)
  np.savez(path, fps=np.array([50.0]), joint_pos=jp, joint_vel=np.zeros_like(jp), body_pos_w=body_pos,
           body_quat_w=quat, body_lin_vel_w=lin, body_ang_vel_w=np.zeros_like(lin))


@pytest.fixture
def lib(tmp_path):
  _fake_clip(tmp_path / "a.npz", 10, 0.0)
  _fake_clip(tmp_path / "b.npz", 30, 1000.0)
  return MotionLib([tmp_path / "a.npz", tmp_path / "b.npz"], control_dt=0.02)


def test_metadata(lib):
  assert lib.num_clips == 2
  assert lib.clip_num_frames.tolist() == [10, 30]
  assert abs(lib.total_duration - (9 + 29) * 0.02) < 1e-9
  assert lib.features.shape == (40, F.feature_dim(len(KEY_BODY_NAMES)))


def test_pairs_are_consecutive_frames_of_one_clip(lib):
  g = torch.Generator().manual_seed(0)
  phi_s, phi_s1 = lib.sample_transitions(5000, generator=g)
  # joint_pos[0] sits at feature index 12 (after 6D tilt and root lin/ang velocity).
  j0, j1 = phi_s[:, J0], phi_s1[:, J0]
  torch.testing.assert_close(j1 - j0, torch.ones_like(j0))  # next frame, never across clips
  assert set(j0[j0 < 1000].long().tolist()) <= set(range(0, 9))  # clip a: start frames 0..8
  assert set((j0[j0 >= 1000] - 1000).long().tolist()) <= set(range(0, 29))


def test_sampling_weighted_by_clip_length(lib):
  g = torch.Generator().manual_seed(1)
  phi_s, _ = lib.sample_transitions(20000, generator=g)
  frac_b = (phi_s[:, J0] >= 1000).float().mean().item()
  assert abs(frac_b - 29 / 38) < 0.02


def test_control_step_two(tmp_path):
  _fake_clip(tmp_path / "a.npz", 10, 0.0)
  lib = MotionLib([tmp_path / "a.npz"], control_dt=0.04)
  phi_s, phi_s1 = lib.sample_transitions(1000, generator=torch.Generator().manual_seed(0))
  torch.testing.assert_close(phi_s1[:, J0] - phi_s[:, J0], torch.full((1000,), 2.0))


def test_rsi_states_match_stored_frames(lib):
  s = lib.sample_states(256, generator=torch.Generator().manual_seed(2))
  expected = s["clip_ids"].float() * 1000.0 + s["frame_ids"].float()
  torch.testing.assert_close(s["joint_pos"][:, 0], expected)
  torch.testing.assert_close(s["root_pos"][:, 0], s["frame_ids"].float() * 0.02)
  assert s["root_quat"].shape == (256, 4) and s["joint_vel"].shape == (256, 29)


@pytest.mark.skipif(not (NPZ / "walk1_subject5.npz").exists(), reason="converted data missing")
def test_real_clip_loads():
  lib = MotionLib([NPZ / "walk1_subject5.npz"])
  assert abs(lib.total_duration - 261.3) < 0.1
  phi_s, phi_s1 = lib.sample_transitions(64)
  assert torch.isfinite(phi_s).all() and torch.isfinite(phi_s1).all()
