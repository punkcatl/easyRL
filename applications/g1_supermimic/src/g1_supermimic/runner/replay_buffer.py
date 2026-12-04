"""Per-env replay buffer (paper §3.1 and Table A.5: 1000 steps per environment).

Row ``t`` of an env holds one simulator transition: the state ``s_t``, the executed
noisy action ``a_t``, the sim context ``ξ``, the reference index, the reward
``r_{t+1}`` and the done flags of the transition ``t → t+1``. A ``terminated`` or
``truncated`` flag on row ``t`` means row ``t+1`` starts a new episode.

Sampling (ported from the official ``replay_buffer.py``):

- ``sample(L, B)``: windows of ``L`` consecutive rows from one env with no done flag
  on rows ``0..L-2``. The last row may be terminal, so a k-step world-model window
  (``L = k + 1`` states, Eq. 1) never mixes two episodes but can end at a fall.
  An env is drawn uniformly among envs that have a valid window, then a start
  uniformly within it (env-stratified, as in the official code).
- ``sample_causal(L, B)``: the ``L`` rows *ending* at a uniformly drawn row, with
  rows before that row's episode start clamp-padded (for observation histories).
- ``sample_start(B)``: single rows, the seeds of imagined rollouts (Dyna style),
  each carrying its own ``ξ``.

Indices are handled in "age" space: age 0 is the oldest filled row, age ``n-1`` the
newest, and ``slot = (base + age) % T``. Windows are contiguous in age, so the
write pointer and the warm-up phase need no special cases.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class FieldSpec:
  dim: int = 0  # 0: scalar per row; > 0: vector of this size
  dtype: torch.dtype = torch.float32

  def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
    return (num_envs, buffer_size, self.dim) if self.dim else (num_envs, buffer_size)


class ReplayBuffer:
  def __init__(self, schema: dict[str, FieldSpec], buffer_size: int, num_envs: int, device: str = "cpu") -> None:
    if not {"terminated", "truncated"} <= schema.keys():
      raise ValueError("schema needs 'terminated' and 'truncated'")
    self.buffer_size = buffer_size
    self.num_envs = num_envs
    self.device = device
    self.num_transitions = 0  # filled rows per env
    self._step = 0  # next slot to write
    self._storage = TensorDict(
      {k: torch.zeros(s.shape(num_envs, buffer_size), dtype=s.dtype, device=device) for k, s in schema.items()},
      batch_size=[num_envs, buffer_size],
    )

  def insert(self, td: TensorDict) -> None:
    if td.batch_size != torch.Size([self.num_envs]):
      raise ValueError(f"insert expects batch_size [{self.num_envs}], got {list(td.batch_size)}")
    if set(td.keys()) != set(self._storage.keys()):
      raise ValueError("schema mismatch")
    self._storage[:, self._step] = td
    self._step = (self._step + 1) % self.buffer_size
    self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

  def mark_episode_break(self) -> None:
    """Flag the newest row of every env as truncated, so no window joins it with the next row.

    Used when the simulator advances without storing rows (e.g. the strict gap evaluation).
    """
    if self.num_transitions > 0:
      self._storage["truncated"][:, (self._step - 1) % self.buffer_size] = True

  # -- helpers --------------------------------------------------------------------------------

  def _base(self) -> int:
    return self._step if self.num_transitions == self.buffer_size else 0

  def _done(self) -> torch.Tensor:
    return self._storage["terminated"] | self._storage["truncated"]

  def _check_length(self, length: int) -> None:
    if length > self.buffer_size:
      raise ValueError(f"sequence length {length} exceeds buffer size {self.buffer_size}")
    if self.num_transitions < 1:
      raise RuntimeError("buffer is empty")

  # -- sampling ---------------------------------------------------------------------------

  def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
    """``(B, L)`` windows that do not cross a reset (a done is allowed only on the last row)."""
    self._check_length(sequence_length)
    L, T, n, dev = sequence_length, self.buffer_size, self.num_transitions, self.device
    base = self._base()
    ages = torch.arange(T, device=dev)
    done = self._done()[:, (base + ages) % T].long()  # (E, T) in age order
    # Number of dones on rows [a, a+L-2] is c[a+L-1] - c[a], with c the prefix sum.
    c = torch.cat([done.new_zeros(self.num_envs, 1), done.cumsum(1), done.new_zeros(self.num_envs, L - 1)], dim=1)
    valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)  # (E, T) valid starts
    csum = valid.cumsum(1)
    total = csum[:, -1]
    if not (total > 0).any():
      raise RuntimeError(f"no valid window of length {L}")
    env = torch.multinomial((total > 0).float(), batch_size, replacement=True)
    u = (torch.rand(batch_size, device=dev) * total[env]).long()  # u-th valid start of that env
    start = torch.searchsorted(csum[env], u[:, None], right=True).squeeze(-1)
    slot = (base + start[:, None] + torch.arange(L, device=dev)) % T
    return self._storage[env[:, None], slot]

  def sample_start(self, batch_size: int) -> TensorDict:
    """``(B,)`` single rows: start states for imagined rollouts."""
    return self.sample(1, batch_size)[:, 0]

  def sample_causal(self, sequence_length: int, batch_size: int) -> tuple[TensorDict, torch.Tensor]:
    """``(B, L)`` rows ending at a uniformly drawn row, plus a ``(B, L)`` mask of clamp-padded slots.

    Slots before the current row's episode start (a done on an earlier row) or before the
    oldest filled row repeat the episode's first available row, as a reset history ring does.
    """
    self._check_length(sequence_length)
    L, T, n, dev = sequence_length, self.buffer_size, self.num_transitions, self.device
    base = self._base()
    env = torch.randint(self.num_envs, (batch_size,), device=dev)
    cur = torch.randint(n, (batch_size,), device=dev)
    ages = cur[:, None] + torch.arange(L, device=dev) - (L - 1)  # oldest first
    done = self._done()[env[:, None], (base + ages.clamp(min=0)) % T]
    valid = (ages >= 0) & ~done
    valid[:, -1] = True  # the current row is always part of its own episode
    reachable = torch.cummin(valid.flip(-1).int(), dim=-1).values.flip(-1).bool()
    first = torch.where(reachable, ages, cur[:, None]).amin(dim=-1, keepdim=True)
    slot = (base + torch.where(reachable, ages, first)) % T
    return self._storage[env[:, None], slot], ~reachable
