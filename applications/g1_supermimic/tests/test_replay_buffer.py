"""Task 4: per-env ring buffer with k-step windows that never cross a reset (paper §3.1-3.3)."""

import pytest
import torch
from tensordict import TensorDict

from g1_supermimic.runner.replay_buffer import FieldSpec, ReplayBuffer


def _schema(state_dim=2, ctx_dim=3):
  return {
    "state": FieldSpec(state_dim),
    "sim_ctx": FieldSpec(ctx_dim),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
  }


def _td(num_envs, stamp, done=None, ctx=None):
  """``state[..., 0]`` = global step stamp, ``state[..., 1]`` = env id."""
  done = torch.zeros(num_envs, dtype=torch.bool) if done is None else done
  ctx = torch.zeros(num_envs, 3) if ctx is None else ctx
  return TensorDict({
    "state": torch.stack([torch.full((num_envs,), float(stamp)), torch.arange(num_envs).float()], -1),
    "sim_ctx": ctx,
    "terminated": done,
    "truncated": torch.zeros(num_envs, dtype=torch.bool),
  }, batch_size=[num_envs])


def test_insert_counts_and_caps():
  buf = ReplayBuffer(_schema(), buffer_size=10, num_envs=4)
  for i in range(5):
    buf.insert(_td(4, i))
  assert buf.num_transitions == 5
  for i in range(5, 25):
    buf.insert(_td(4, i))
  assert buf.num_transitions == 10


def test_oldest_entries_are_overwritten():
  torch.manual_seed(0)
  buf = ReplayBuffer(_schema(), buffer_size=10, num_envs=4)
  for i in range(23):
    buf.insert(_td(4, i))
  stamps = buf.sample(1, 500)["state"][:, 0, 0]
  assert stamps.min() == 13 and stamps.max() == 22


@pytest.mark.parametrize("n_insert", [7, 10, 23])  # before, at, after the first wrap
def test_windows_are_consecutive_and_within_one_env(n_insert):
  torch.manual_seed(0)
  buf = ReplayBuffer(_schema(), buffer_size=10, num_envs=3)
  for i in range(n_insert):
    buf.insert(_td(3, i))
  w = buf.sample(4, 500)["state"]
  assert ((w[:, 1:, 0] - w[:, :-1, 0]) == 1).all()  # never straddles the write pointer
  assert (w[:, :, 1] == w[:, :1, 1]).all()  # one env per window


def test_windows_never_cross_a_reset_but_may_end_on_one():
  torch.manual_seed(0)
  e, L = 2, 3
  buf = ReplayBuffer(_schema(), buffer_size=20, num_envs=e)
  for i in range(20):
    buf.insert(_td(e, i, done=torch.tensor([i % 5 == 4, False])))  # env 0 resets after stamps 4, 9, 14, 19
  w = buf.sample(L, 2000)
  s = w["state"]
  env0 = s[:, 0, 1] == 0
  done_interior = w["terminated"][:, :-1].any(-1)
  assert not done_interior.any()
  # A window of env 0 lies inside one episode {5m, ..., 5m+4}.
  start = s[env0, 0, 0]
  assert ((start % 5) <= 5 - L).all()
  # Windows that end exactly on the terminal transition are allowed.
  assert w["terminated"][env0, -1].any()
  # Env 1 never resets, so every start in [0, 20 - L] is possible.
  assert set(s[~env0, 0, 0].long().tolist()) == set(range(20 - L + 1))


def test_envs_without_valid_windows_are_skipped():
  torch.manual_seed(0)
  buf = ReplayBuffer(_schema(), buffer_size=6, num_envs=2)
  for i in range(6):
    buf.insert(_td(2, i, done=torch.tensor([True, False])))  # env 0: every step is a reset
  w = buf.sample(3, 300)["state"]
  assert (w[:, 0, 1] == 1).all()


def test_start_states_carry_their_own_sim_context():
  torch.manual_seed(0)
  e = 4
  ctx = torch.arange(e).float()[:, None].expand(e, 3).clone()
  buf = ReplayBuffer(_schema(), buffer_size=8, num_envs=e)
  for i in range(8):
    buf.insert(_td(e, i, ctx=ctx))
  td = buf.sample_start(200)
  assert td.batch_size == torch.Size([200])
  torch.testing.assert_close(td["sim_ctx"][:, 0], td["state"][:, 1])


def test_sample_causal_pads_before_episode_start():
  torch.manual_seed(0)
  buf = ReplayBuffer(_schema(), buffer_size=12, num_envs=1)
  for i in range(12):
    buf.insert(_td(1, i, done=torch.tensor([i == 5])))  # new episode starts at stamp 6
  window, padded = buf.sample_causal(4, 3000)
  s = window["state"][..., 0]
  newest = s[:, -1]
  # Newest frame is uniform over all filled frames.
  assert set(newest.long().tolist()) == set(range(12))
  for row, pad, cur in zip(s, padded, newest):
    first = 6.0 if cur >= 6 else 0.0
    expected = torch.clamp(cur + torch.arange(-3, 1).float(), min=first)
    assert torch.equal(row, expected)
    assert torch.equal(pad, cur + torch.arange(-3, 1) < first)


def test_input_validation():
  buf = ReplayBuffer(_schema(), buffer_size=4, num_envs=2)
  with pytest.raises(ValueError):
    buf.insert(_td(3, 0))
  with pytest.raises(ValueError):
    ReplayBuffer({"state": FieldSpec(2)}, buffer_size=4, num_envs=2)
  buf.insert(_td(2, 0))
  with pytest.raises(ValueError):
    buf.sample(5, 1)


def test_mark_episode_break_stops_windows_at_the_gap():
  torch.manual_seed(0)
  buf = ReplayBuffer(_schema(), buffer_size=20, num_envs=1)
  for i in range(10):
    buf.insert(_td(1, i))
  buf.mark_episode_break()  # the sim then skips ahead without storing rows
  for i in range(100, 110):
    buf.insert(_td(1, i))
  w = buf.sample(3, 2000)["state"][..., 0]
  assert ((w[:, 1:] - w[:, :-1]) == 1).all()  # no window jumps from stamp 9 to 100
