"""FIFO replay buffer of policy transitions for the discriminator (AMP §6.3).

The discriminator is trained on policy transitions drawn from a buffer of past
iterations (size 1e5 in Table 4), not only from the latest rollout, which keeps
it from overfitting to the current policy.
"""

from __future__ import annotations

import torch


class TransitionReplayBuffer:
  def __init__(self, capacity: int, dim: int, device: str | torch.device = "cpu") -> None:
    assert capacity > 0
    self.capacity = capacity
    self.device = torch.device(device)
    self._data = torch.zeros(capacity, dim, device=self.device)
    self._head = 0  # next write position
    self._size = 0

  def __len__(self) -> int:
    return self._size

  @property
  def data(self) -> torch.Tensor:
    """Stored rows (unordered once the buffer has wrapped)."""
    return self._data[: self._size]

  @torch.no_grad()
  def push(self, x: torch.Tensor) -> None:
    """Append rows, overwriting the oldest ones when full."""
    x = x.reshape(-1, self._data.shape[1]).to(self.device)
    if x.shape[0] >= self.capacity:
      x = x[-self.capacity :]
    n = x.shape[0]
    idx = (torch.arange(n, device=self.device) + self._head) % self.capacity
    self._data[idx] = x
    self._head = (self._head + n) % self.capacity
    self._size = min(self._size + n, self.capacity)

  def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """n rows drawn uniformly (with replacement) from the stored data."""
    assert self._size > 0, "cannot sample from an empty buffer"
    idx = torch.randint(0, self._size, (n,), generator=generator).to(self.device)
    return self._data[idx]
