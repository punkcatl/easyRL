"""训练曲线统计：多 seed 聚合、平滑、episode 轴 -> 环境步数轴。"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def aggregate(runs, lo_pct: float = 0.0, hi_pct: float = 100.0) -> Dict[str, np.ndarray]:
    """runs: (n_seeds, T) -> {"mean", "lo", "hi", "std"}。默认 lo/hi 为最小/最大（"范围"）。

    长度不一的 runs（列表的列表）会截到最短长度。
    """
    if isinstance(runs, np.ndarray):
        r = runs.astype(float)
    else:
        n = min(len(x) for x in runs)
        r = np.array([np.asarray(x, dtype=float)[:n] for x in runs])
    if r.ndim == 1:
        r = r[None, :]
    return {"mean": r.mean(0), "lo": np.percentile(r, lo_pct, 0),
            "hi": np.percentile(r, hi_pct, 0), "std": r.std(0)}


def moving_average(x, window: int) -> np.ndarray:
    """尾部对齐的滑动平均（前 window-1 个点用已有数据的平均，长度不变）。"""
    x = np.asarray(x, dtype=float)
    if window <= 1 or x.size == 0:
        return x.copy()
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(min(window - 1, x.size)):
        out[i] = c[i + 1] / (i + 1)
    if x.size >= window:
        out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def ema(x, alpha: float = 0.1) -> np.ndarray:
    """指数滑动平均（同 TensorBoard 的 smoothing = 1 - alpha）。"""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    acc = None
    for i, v in enumerate(x):
        acc = v if acc is None else (1 - alpha) * acc + alpha * v
        out[i] = acc
    return out


def episode_to_step_curve(episode_returns: Sequence[float], episode_lengths: Sequence[int],
                          grid: Sequence[float]) -> np.ndarray:
    """把"每个 episode 的回报"换算到统一的环境步数网格上（阶梯插值：取已结束的最近 episode）。

    不同 seed 的 episode 长度不同，按 episode 对齐会误导；按环境步数对齐后才能做多 seed 平均。
    grid 之前还没有结束的 episode 时取第一个 episode 的回报。
    """
    ends = np.cumsum(np.asarray(episode_lengths))
    rets = np.asarray(episode_returns, dtype=float)
    idx = np.searchsorted(ends, np.asarray(grid), side="right") - 1
    return rets[np.clip(idx, 0, len(rets) - 1)]
