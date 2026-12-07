"""超参数日程：ε-greedy 的 ε、学习率等随步数变化。"""
from __future__ import annotations

import math


def linear_schedule(start: float, end: float, duration: int):
    """t 从 0 到 duration 线性从 start 变到 end，之后保持 end。返回函数 f(t)。"""

    def f(t: int) -> float:
        if duration <= 0:
            return end
        frac = min(max(t / duration, 0.0), 1.0)
        return start + frac * (end - start)

    return f


def exponential_schedule(start: float, end: float, decay: float):
    """f(t) = end + (start - end) * exp(-t / decay)。"""

    def f(t: int) -> float:
        return end + (start - end) * math.exp(-t / max(decay, 1e-12))

    return f
