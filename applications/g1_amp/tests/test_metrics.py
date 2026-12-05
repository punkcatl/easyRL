"""Evaluation metrics on synthetic rollouts."""

import numpy as np
import pytest

from g1_amp import metrics as M
from g1_amp.robots import JOINT_NAMES

DT = 0.02


def biped_contact(freq_hz, duty, seconds=10.0, phase_offset=0.5):
  """Square-wave contact for two feet, foot 2 shifted by half a cycle."""
  t = np.arange(int(seconds / DT)) * DT
  ph = (t * freq_hz) % 1.0
  left = ph < duty
  right = ((ph + phase_offset) % 1.0) < duty
  return np.stack([left, right], 1)


def test_stride_frequency_known():
  c = biped_contact(1.25, duty=0.6)
  assert M.stride_frequency(c, DT) == pytest.approx(1.25, abs=0.11)  # 12 or 13 onsets in 10 s


def test_flight_fraction_walk_vs_run():
  walk = biped_contact(1.0, duty=0.6)  # double support, never airborne
  run = biped_contact(1.5, duty=0.35)  # 2 x (0.5 - 0.35) of the cycle airborne
  assert M.flight_fraction(walk) == 0.0
  assert M.flight_fraction(run) == pytest.approx(0.3, abs=0.03)


def test_touchdowns_counts_onsets_only():
  c = np.array([[0, 1], [1, 1], [1, 0], [0, 0], [1, 1]], bool)
  assert M.touchdowns(c).tolist() == [2, 1]


def test_normalized_return_and_survival():
  assert M.normalized_task_return([500.0, 250.0], 500) == pytest.approx(0.75)
  assert M.survival_fraction([False, False, True, False]) == pytest.approx(0.75)


def test_speed_bins():
  out = M.bin_by_speed([0.6, 0.9, 1.2, 2.0, 1.99], [1.0, 3.0, 5.0, 7.0, 9.0])
  assert out == {"0.5-1.0": 2.0, "1.0-1.5": 5.0, "1.5-2.0": 8.0}


def test_discriminator_accuracy():
  acc = M.discriminator_accuracy(np.array([-1.0, -0.5, 0.3]), np.array([1.0, 0.2, -0.1, 0.5]))
  assert acc["acc_agent"] == pytest.approx(2 / 3) and acc["acc_demo"] == pytest.approx(0.75)


def test_velocity_tracking_error():
  a = np.array([[1.0, 0.0], [1.0, 1.0]])
  c = np.array([[1.0, 0.0], [1.0, 0.0]])
  assert M.velocity_tracking_error(a, c) == pytest.approx(0.5)


def test_smoothness_and_upper_body_amplitude():
  T = 100
  qd = np.zeros((T, 29))
  qd[::2, 0] = 1.0  # alternating 0/1 on one joint -> |Δ| = 1 every step
  assert M.joint_velocity_smoothness(qd) == pytest.approx(1.0 / 29)
  q = np.zeros((T, 29))
  ids = M.upper_body_joint_ids(JOINT_NAMES)
  assert len(ids) == 3 + 14  # waist + two 7-DoF arms
  q[:, ids[0]] = np.sin(np.linspace(0, 6.28, T)) * 0.5  # 1.0 rad peak-to-peak on one joint
  q[:, 0] = 10.0 * np.arange(T)  # a leg joint must not count
  assert M.upper_body_amplitude(q, JOINT_NAMES) == pytest.approx(1.0 / 17, rel=1e-3)


def test_debounce_removes_chatter():
  x = np.array([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1], bool)[:, None]
  y = M.debounce_contact(x, 3)[:, 0].astype(int).tolist()
  #             1-step air gap filled ^        1-step contact blip removed ^
  assert y == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]


def test_stride_frequency_robust_to_chatter():
  clean = biped_contact(1.5, duty=0.55)
  noisy = clean.copy()
  rng = np.random.default_rng(0)
  flips = rng.random(noisy.shape) < 0.04  # 4% single-step flicker
  noisy ^= flips
  assert M.stride_frequency(noisy, DT, debounce_steps=1) > 2.0  # raw count is inflated
  assert M.stride_frequency(noisy, DT) == pytest.approx(M.stride_frequency(clean, DT), abs=0.15)
  assert M.flight_fraction(biped_contact(1.0, duty=0.6) ^ (rng.random((500, 2)) < 0.03)) < 0.01


def test_e4_summarize_warmup_and_leg_subset():
  from g1_amp.scripts.e4_compare import _summarize

  T, N, dt = 100, 2, 0.02
  head = np.tile(np.array([1.0, 0.0]), (T, N, 1))
  com = head * 1.0
  com[:25] = 0.0  # first 0.5 s standing still (start-up transient)
  qd = np.zeros((T, N, 29))
  qd[::2, :, 15] = 1.0  # a shoulder joint chatters; legs are smooth
  rec = {"com": com, "cmd": head * 1.0, "q": np.zeros((T, N, 29)), "qd": qd, "heading": head}
  alive = np.ones((T, N), bool)
  res = _summarize(rec, alive, np.zeros(N, bool), JOINT_NAMES, 1.0, dt, warmup_s=0.5)
  assert res["track"] == pytest.approx(0.0) and res["speed_ratio"] == pytest.approx(1.0)  # transient excluded
  assert res["smooth_legs"] == pytest.approx(0.0) and res["smooth_all"] > 0.0
  assert res["len"] == pytest.approx(T * dt) and res["survival"] == 1.0
  res0 = _summarize(rec, alive, np.zeros(N, bool), JOINT_NAMES, 1.0, dt, warmup_s=0.0)
  assert res0["speed_ratio"] == pytest.approx(0.75)
