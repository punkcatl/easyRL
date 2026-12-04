"""Milestone 3, Task 7: return-based reset sampling (paper Appendix D.1)."""

import pytest
import torch

from g1_supermimic.runner.reset_sampler import ReturnSampler, ReturnSamplerCfg

STARTS = torch.tensor([0, 40, 95])
ENDS = torch.tensor([40, 95, 125])  # clip lengths 40, 55, 30 frames
DT = 0.02  # 50 frames per 1 s bin


def _sampler(num_envs=2, horizon=4, **kw):
  return ReturnSampler(ReturnSamplerCfg(horizon=horizon, **kw), STARTS, ENDS, DT, max_step_reward=0.1,
                       num_envs=num_envs)


def test_one_second_bins_on_each_clips_own_timeline():
  s = _sampler()
  assert s.frames_per_bin == 50
  assert s.bin_count == 1 + 2 + 1  # ceil(40/50) + ceil(55/50) + ceil(30/50)
  assert s.bin_start.tolist() == [0, 40, 90, 95]
  assert s.bin_end.tolist() == [40, 90, 95, 125]
  frames = torch.arange(125)
  b = s.bin_of(frames)
  # A bin never spans two clips.
  for k in range(s.bin_count):
    assert s.clip_of(frames[b == k]).unique().numel() == 1
  assert b[39].item() == 0 and b[40].item() == 1 and b[89].item() == 1 and b[90].item() == 2 and b[95].item() == 3


def test_unmeasured_bins_read_g_max_and_sampling_starts_uniform():
  s = _sampler()
  assert s.g_max == pytest.approx(0.1 / 0.01)
  torch.testing.assert_close(s.value, torch.full((4,), s.g_max))
  torch.testing.assert_close(s.distribution(), torch.full((4,), 0.25))


def test_mixture_proportions():
  s = _sampler()
  s.value = torch.tensor([10.0, 0.0, 10.0, 10.0])  # bin 1 is hard
  s.past_focus = torch.tensor([0.0, 0.0, 3.0, 1.0], dtype=torch.float64)
  focus = torch.softmax(-25.0 * s.value / s.g_max, 0)
  expected = 0.5 / 4 + 0.4 * focus + 0.1 * torch.tensor([0.0, 0.0, 0.75, 0.25])
  torch.testing.assert_close(s.distribution(), expected)
  assert s.distribution().sum().item() == pytest.approx(1.0)
  assert focus[1] > 0.99  # the softmax concentrates on low return


def test_sampled_frames_follow_the_distribution_in_expectation():
  torch.manual_seed(0)
  s = _sampler()
  s.probs = torch.tensor([0.1, 0.6, 0.1, 0.2])
  frames = s.sample_frames(40000)
  freq = torch.bincount(s.bin_of(frames), minlength=4).float() / len(frames)
  torch.testing.assert_close(freq, s.probs, atol=0.01, rtol=0)
  last = ENDS - 1
  assert not torch.isin(frames, last).any()  # never a clip's last frame
  # Frames inside a bin are spread uniformly (bin 1 spans frames 40..89).
  inside = frames[s.bin_of(frames) == 1]
  assert inside.min() == 40 and inside.max() == 89


def test_fall_stops_return_and_clip_end_bootstraps_from_mean():
  s = _sampler(num_envs=2, horizon=2)
  r = torch.tensor([1.0, 1.0])
  no = torch.zeros(2, dtype=torch.bool)
  # env 0 falls on step 0; env 1 reaches its clip's last frame on step 0.
  s.record(torch.tensor([10, 38]), r, torch.tensor([True, False]), torch.tensor([False, True]), no)
  s._step = 1
  s._frames[:, 1] = torch.tensor([5, 41])
  s._rewards[:, 1] = 0.0
  ret = s._returns()
  assert ret[0, 0].item() == pytest.approx(1.0)  # no bootstrap after a fall
  assert ret[1, 0].item() == pytest.approx(1.0 + 0.99 * s.value.mean().item())


def test_values_update_toward_observed_returns_and_shift_focus():
  s = _sampler(num_envs=4, horizon=3)
  no = torch.zeros(4, dtype=torch.bool)
  # Envs in bin 1 keep falling with zero reward; others earn the max reward.
  for _ in range(3 * 20):
    frames = torch.tensor([10, 60, 100, 60])
    rewards = torch.tensor([0.1, 0.0, 0.1, 0.0])
    fall = torch.tensor([False, True, False, True])
    s.record(frames, rewards, fall, no, no)
  assert s.value[1] < 0.01 and s.value[0] > 1.0
  assert s.probs.argmax().item() == 1
  assert s.probs[1] > 0.5 / 4 + 0.39  # uniform share + almost all of the focus share
