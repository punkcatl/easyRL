"""经验回放缓冲（numpy 环形数组，不依赖 torch）。

    buf = ReplayBuffer(capacity=50_000, obs_dim=4, act_dim=None)   # act_dim=None：离散动作（int64）
    buf.add(obs, act, rew, next_obs, done)
    batch = buf.sample(64, rng)    # dict: obs, act, rew, next_obs, done（numpy）

done 表示"终止"（terminated），不要把因时间上限截断（truncated）的样本记成 done，
否则会错误地把 bootstrap 目标置零（见 08 课）。优先经验回放（PER）由 09 课自己实现。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: Optional[int] = None,
                 obs_dtype=np.float32):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=obs_dtype)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=obs_dtype)
        if act_dim is None:
            self.act = np.zeros((self.capacity,), dtype=np.int64)
        else:
            self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity,), dtype=np.float32)
        self.done = np.zeros((self.capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, act, rew, next_obs, done) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("回放缓冲为空")
        idx = rng.integers(0, self.size, size=batch_size)
        return self.get(idx)

    def get(self, idx) -> Dict[str, np.ndarray]:
        return {"obs": self.obs[idx], "act": self.act[idx], "rew": self.rew[idx],
                "next_obs": self.next_obs[idx], "done": self.done[idx], "idx": np.asarray(idx)}
