"""多臂赌博机（Sutton & Barto 第 2 章的 10 臂测试平台）。"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class GaussianBandit:
    """k 臂高斯赌博机：真实价值 q*(a) ~ N(q_mean, q_std²)，拉动 a 得到 r ~ N(q*(a), reward_std²)。

    nonstationary_std > 0 时，每拉一次所有 q*(a) 做一步随机游走（非平稳问题，见 01 课常数步长）。
    """

    def __init__(self, k: int = 10, seed: Optional[int] = None, q_mean: float = 0.0, q_std: float = 1.0,
                 reward_std: float = 1.0, nonstationary_std: float = 0.0):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.reward_std = reward_std
        self.nonstationary_std = nonstationary_std
        self.q_true = self.rng.normal(q_mean, q_std, size=k)

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.q_true))

    def pull(self, a: int) -> float:
        r = float(self.rng.normal(self.q_true[a], self.reward_std))
        if self.nonstationary_std > 0:
            self.q_true += self.rng.normal(0.0, self.nonstationary_std, size=self.k)
        return r


class BernoulliBandit:
    """伯努利赌博机：拉动 a 以概率 p[a] 得 1，否则 0（例如"哪条路线不堵车"）。"""

    def __init__(self, probs: Sequence[float], seed: Optional[int] = None):
        self.q_true = np.asarray(probs, dtype=float)
        self.k = len(self.q_true)
        self.rng = np.random.default_rng(seed)

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.q_true))

    def pull(self, a: int) -> float:
        return float(self.rng.random() < self.q_true[a])
