"""Return-based reset sampling (paper Appendix D.1).

"The motion timeline is divided into 1 s bins, and each bin b keeps a running
estimate G_b of the discounted return from it, updated on the policy's own rollouts.
Resets mix three distributions: 50% uniform over bins, 40% from
softmax_b(−25 G_b / G_max), where G_max is the largest attainable discounted return,
and 10% in proportion to each bin's past softmax weight."

Bins are cut on each clip's own timeline (a bin never spans two clips; a clip's
last bin may be shorter). ``G_max = max_step_reward / (1 − γ)``.

How ``G_b`` is estimated follows the official ``reset_sampling.py``: every
``horizon`` env steps, each recorded step gets its discounted return computed
backwards over the buffered steps; at an episode end or the buffer end the return
bootstraps from the value of the state after the step (0 after a fall, the mean
``G`` after a clip's last frame, ``G`` of the next frame's bin otherwise). Each env's
visits to one bin within one episode form one sample (their mean); ``G_b`` is the
exact mean of its first ``memory`` samples and afterwards weighs its history as
``memory`` samples. Unmeasured bins read ``G_max``, so sampling starts uniform.

Two differences from the official sampler, following the paper: 1 s bins on each
clip (official: 0.2 s bins on the concatenated timeline), and the 10% "keep" share in
proportion to the accumulated softmax weight (official: accumulated *squared* weight).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ReturnSamplerCfg:
  bin_seconds: float = 1.0
  gamma: float = 0.99
  horizon: int = 20  # env steps buffered per G update (official)
  memory: int = 256  # official
  steepness: float = 25.0
  uniform: float = 0.5
  focus: float = 0.4
  keep: float = 0.1


class ReturnSampler:
  def __init__(self, cfg: ReturnSamplerCfg, motion_starts: torch.Tensor, motion_ends: torch.Tensor,
               step_dt: float, max_step_reward: float, num_envs: int, device: str = "cpu") -> None:
    if not math.isclose(cfg.uniform + cfg.focus + cfg.keep, 1.0):
      raise ValueError("mixture weights must sum to 1")
    self.cfg = cfg
    self.device = device
    self.frames_per_bin = max(1, round(cfg.bin_seconds / step_dt))
    self.motion_starts = motion_starts.to(device)
    self.motion_ends = motion_ends.to(device)
    lengths = self.motion_ends - self.motion_starts
    bins_per_clip = (lengths + self.frames_per_bin - 1) // self.frames_per_bin
    self.bin_offset = torch.cat([bins_per_clip.new_zeros(1), bins_per_clip.cumsum(0)[:-1]])
    self.bin_count = int(bins_per_clip.sum())
    clip_of_bin = torch.repeat_interleave(torch.arange(len(lengths), device=device), bins_per_clip)
    local = torch.arange(self.bin_count, device=device) - self.bin_offset[clip_of_bin]
    self.bin_start = self.motion_starts[clip_of_bin] + local * self.frames_per_bin
    self.bin_end = torch.minimum(self.bin_start + self.frames_per_bin, self.motion_ends[clip_of_bin])
    self.frame_count = int(self.motion_ends[-1])

    self.g_max = max_step_reward / (1.0 - cfg.gamma)
    self.value = torch.full((self.bin_count,), self.g_max, device=device)
    self.count = torch.zeros(self.bin_count, device=device)
    self.past_focus = torch.zeros(self.bin_count, dtype=torch.float64, device=device)
    self.probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=device)
    shape = (num_envs, cfg.horizon)
    self._frames = torch.zeros(shape, dtype=torch.long, device=device)
    self._rewards = torch.zeros(shape, device=device)
    self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
    self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
    self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
    self._step = 0

  # --- bins -------------------------------------------------------------------------------------

  def clip_of(self, frames: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(self.motion_ends, frames.contiguous(), right=True).clamp(max=len(self.motion_ends) - 1)

  def bin_of(self, frames: torch.Tensor) -> torch.Tensor:
    clip = self.clip_of(frames)
    return self.bin_offset[clip] + (frames - self.motion_starts[clip]) // self.frames_per_bin

  # --- G_b estimation -----------------------------------------------------------------------------

  def record(self, frames, rewards, terminated, clip_end, timed_out) -> bool:
    """Buffer one env step (frame before the step, its reward, how the episode ended).

    Every ``horizon`` steps, update ``G`` and the reset distribution; returns True then.
    """
    c = self._step
    self._frames[:, c], self._rewards[:, c] = frames, rewards
    self._terminated[:, c], self._clip_end[:, c], self._timed_out[:, c] = terminated, clip_end, timed_out
    self._step += 1
    if self._step < self.cfg.horizon:
      return False
    self._step = 0
    self._update_values()
    self.probs = self.distribution(accumulate=True)
    return True

  def _returns(self) -> torch.Tensor:
    gamma = self.cfg.gamma
    clip = self.clip_of(self._frames)
    next_frames = torch.minimum(self._frames + 1, self.motion_ends[clip] - 1)
    next_value = torch.where(self._terminated, torch.zeros_like(self._rewards),
                             torch.where(self._clip_end, self.value.mean(), self.value[self.bin_of(next_frames)]))
    dones = self._terminated | self._clip_end | self._timed_out
    returns = torch.empty_like(self._rewards)
    nxt = next_value[:, -1]
    for t in reversed(range(self.cfg.horizon)):
      nxt = torch.where(dones[:, t], next_value[:, t], nxt)
      returns[:, t] = self._rewards[:, t] + gamma * nxt
      nxt = returns[:, t]
    return returns

  def _update_values(self) -> None:
    returns = self._returns()
    dones = (self._terminated | self._clip_end | self._timed_out).long()
    e, h = dones.shape
    episode = dones.cumsum(1) - dones
    envs = torch.arange(e, device=self.device)[:, None]
    key = (envs * h + episode) * self.bin_count + self.bin_of(self._frames)
    keys, inverse, visits = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
    samples = torch.zeros(keys.numel(), device=self.device).scatter_add_(0, inverse, returns.reshape(-1)) / visits
    bins = keys % self.bin_count
    new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
    total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
    self.count = self.count.clamp(max=self.cfg.memory) + new
    self.value = torch.where(new > 0, self.value + (total - new * self.value) / self.count.clamp(min=1), self.value)

  # --- reset distribution ---------------------------------------------------------------------------

  def focus_distribution(self) -> torch.Tensor:
    return torch.softmax(-self.cfg.steepness * self.value / self.g_max, dim=0)

  def distribution(self, accumulate: bool = False) -> torch.Tensor:
    cfg = self.cfg
    focus = self.focus_distribution()
    if accumulate:
      self.past_focus += focus.double()
    total = self.past_focus.sum()
    keep = (self.past_focus / total).float() if total > 0 else torch.full_like(focus, 1.0 / self.bin_count)
    return cfg.uniform / self.bin_count + cfg.focus * focus + cfg.keep * keep

  def sample_frames(self, n: int) -> torch.Tensor:
    """Reset frames: a bin from the mixture, then a uniform frame in it (never a clip's last frame)."""
    bins = torch.multinomial(self.probs, n, replacement=True)
    lo, hi = self.bin_start[bins], self.bin_end[bins]
    clip_last = self.motion_ends[self.clip_of(lo)] - 1
    hi = torch.where(hi - 1 == clip_last, hi - 1, hi)  # exclude the clip's last frame
    hi = torch.maximum(hi, lo + 1)
    return lo + (torch.rand(n, device=self.device) * (hi - lo)).long().clamp(max=(hi - lo - 1))

  # --- checkpointing -------------------------------------------------------------------------

  def state_dict(self) -> dict[str, torch.Tensor]:
    return {"value": self.value, "count": self.count, "past_focus": self.past_focus, "probs": self.probs}

  def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
    for k, v in state.items():
      getattr(self, k).copy_(v)
