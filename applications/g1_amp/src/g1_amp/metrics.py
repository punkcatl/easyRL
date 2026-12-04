"""Evaluation metrics on recorded rollouts (spec §7).

All functions are pure numpy on arrays recorded from *any* policy, so the same
metrics can later be computed on a g1_mjlab policy for experiment E4.

Shape convention: per-episode arrays are (T, ...) with T the number of valid
control steps of that episode; batch helpers take lists of such arrays.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

UPPER_BODY_KEYWORDS = ("waist", "shoulder", "elbow", "wrist")


# ---------------------------------------------------------------------------
# E1: survival and discriminator accuracy
# ---------------------------------------------------------------------------


def survival_fraction(terminated: Sequence[bool]) -> float:
  """Fraction of episodes that reached the time limit without early termination."""
  t = np.asarray(terminated, dtype=bool)
  return float(1.0 - t.mean()) if t.size else float("nan")


def discriminator_accuracy(d_agent: np.ndarray, d_demo: np.ndarray) -> dict[str, float]:
  """Accuracy with threshold 0 (LSGAN targets are -1 for policy and +1 for data)."""
  d_agent, d_demo = np.asarray(d_agent), np.asarray(d_demo)
  acc_agent = float((d_agent < 0).mean())
  acc_demo = float((d_demo > 0).mean())
  return {"acc_agent": acc_agent, "acc_demo": acc_demo, "acc": 0.5 * (acc_agent + acc_demo)}


# ---------------------------------------------------------------------------
# E2: task return and gait statistics
# ---------------------------------------------------------------------------


def normalized_task_return(episode_returns: Sequence[float], max_episode_length: int, max_step_reward: float = 1.0) -> float:
  """Mean episode task return divided by the largest possible return.

  The task reward (Eq. 11) is at most 1 per step, so an episode that tracks
  perfectly for the full length scores 1 and early termination scores low.
  """
  r = np.asarray(episode_returns, dtype=float)
  return float(r.mean() / (max_episode_length * max_step_reward)) if r.size else float("nan")


def _runs(x: np.ndarray) -> list[tuple[bool, int, int]]:
  """(value, start, length) runs of a 1-D boolean array."""
  out, start = [], 0
  for i in range(1, len(x) + 1):
    if i == len(x) or x[i] != x[start]:
      out.append((bool(x[start]), start, i - start))
      start = i
  return out


def debounce_contact(contact: np.ndarray, min_steps: int = 3) -> np.ndarray:
  """Remove contact chatter: fill air gaps shorter than ``min_steps`` inside contact,
  then drop contact blips shorter than ``min_steps``. contact: (T, F) bool.

  The simulator's ground-contact flag flickers for single control steps while a foot
  slides or rocks; at 50 Hz, ``min_steps = 3`` (60 ms) is far shorter than any real
  stance or flight phase.
  """
  c = np.asarray(contact, dtype=bool).copy()
  if min_steps <= 1 or c.shape[0] == 0:
    return c
  for f in range(c.shape[1]):
    x = c[:, f]
    for val, st, n in _runs(x):  # closing: fill short air gaps between contacts
      if not val and n < min_steps and st > 0 and st + n < len(x):
        x[st : st + n] = True
    for val, st, n in _runs(x):  # opening: remove short contact blips
      if val and n < min_steps:
        x[st : st + n] = False
    c[:, f] = x
  return c


def touchdowns(contact: np.ndarray) -> np.ndarray:
  """Number of contact onsets (False -> True transitions) per foot. contact: (T, F) bool."""
  c = np.asarray(contact, dtype=bool)
  if c.shape[0] < 2:
    return np.zeros(c.shape[1], dtype=int)
  return (~c[:-1] & c[1:]).sum(0)


def stride_frequency(contact: np.ndarray, dt: float, debounce_steps: int = 3) -> float:
  """Strides per second: touchdowns of one foot per second, averaged over the feet.

  One stride = one full gait cycle of a foot (two steps for a biped). Contacts are
  debounced first (see ``debounce_contact``).
  """
  c = debounce_contact(contact, debounce_steps)
  duration = c.shape[0] * dt
  return float(touchdowns(c).mean() / duration) if duration > 0 else float("nan")


def flight_fraction(contact: np.ndarray, debounce_steps: int = 3) -> float:
  """Fraction of control steps with no foot on the ground (running flight phase),
  after debouncing contact chatter."""
  c = debounce_contact(contact, debounce_steps)
  return float((~c.any(axis=1)).mean()) if c.size else float("nan")


def bin_by_speed(
  target_speeds: Sequence[float],
  values: Sequence[float],
  edges: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
) -> dict[str, float]:
  """Mean of ``values`` per target-speed bin [edges[i], edges[i+1]) (last bin closed)."""
  s, v = np.asarray(target_speeds, float), np.asarray(values, float)
  out = {}
  for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    last = i == len(edges) - 2
    m = (s >= lo) & ((s <= hi) if last else (s < hi))
    out[f"{lo:.1f}-{hi:.1f}"] = float(v[m].mean()) if m.any() else float("nan")
  return out


# ---------------------------------------------------------------------------
# E4: tracking error, smoothness, upper-body motion
# ---------------------------------------------------------------------------


def velocity_tracking_error(actual_vel: np.ndarray, command_vel: np.ndarray) -> float:
  """Mean Euclidean error between actual and commanded planar velocity, (T, 2) each."""
  a, c = np.asarray(actual_vel, float), np.asarray(command_vel, float)
  return float(np.linalg.norm(a - c, axis=-1).mean())


def joint_velocity_smoothness(joint_vel: np.ndarray) -> float:
  """Mean |Δq̇| between consecutive control steps over all joints (lower = smoother)."""
  qd = np.asarray(joint_vel, float)
  return float(np.abs(np.diff(qd, axis=0)).mean()) if qd.shape[0] > 1 else float("nan")


def upper_body_joint_ids(joint_names: Sequence[str]) -> list[int]:
  return [i for i, n in enumerate(joint_names) if any(k in n for k in UPPER_BODY_KEYWORDS)]


def upper_body_amplitude(joint_pos: np.ndarray, joint_names: Sequence[str]) -> float:
  """Mean peak-to-peak range (rad) of the waist and arm joints over an episode."""
  ids = upper_body_joint_ids(joint_names)
  q = np.asarray(joint_pos, float)[:, ids]
  return float((q.max(0) - q.min(0)).mean()) if q.shape[0] else float("nan")


def mean_over_episodes(fn, episodes: Sequence, *args, **kwargs) -> float:
  vals = [fn(e, *args, **kwargs) for e in episodes if len(e) > 0]
  vals = [v for v in vals if v == v]
  return float(np.mean(vals)) if vals else float("nan")
