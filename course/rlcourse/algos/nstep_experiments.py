"""第 06 课的多 seed 实验（不画图，返回 numpy 数组；页面在 lessons/06_nstep_eligibility/figures.py 里缓存并作图）。"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from rlcourse.algos.nstep import (WindyGridWorld, episodes_vs_steps, greedy_path, nstep_return_moments,
                                  nstep_sarsa, random_walk_episodes, random_walk_true_values,
                                  run_prediction, sample_lambda_return_stats, sarsa_lambda)
from rlcourse.common import spawn_seeds


def random_walk_sweep(method: str, param: float, alphas: Sequence[float], n_runs: int,
                      n_episodes: int, base_seed: int = 606, n_states: int = 19) -> np.ndarray:
    """返回形状 (len(alphas), n_runs, n_episodes) 的 RMS 误差。

    第 r 次重复用 spawn_seeds(base_seed, n_runs)[r] 生成轨迹；所有方法、所有 (参数, α)
    共用同一批轨迹（公共随机数）。"""
    out = np.zeros((len(alphas), n_runs, n_episodes))
    for r, seed in enumerate(spawn_seeds(base_seed, n_runs)):
        eps = random_walk_episodes(seed, n_episodes, n_states)
        for i, a in enumerate(alphas):
            out[i, r] = run_prediction(method, eps, param, a, n_states)
    return out


def windy_runs(method: str, param: float, alpha: float, seeds: Sequence[int], max_steps: int,
               step_grid: np.ndarray, trace: str = "replacing") -> dict:
    """有风网格世界多 seed：episodes-vs-steps 曲线、每 episode 步数、首个 seed 的 Q 与贪心路径。"""
    env = WindyGridWorld()
    curves, last20, reached, lengths = [], [], [], []
    q0 = path0 = None
    for k, seed in enumerate(seeds):
        if method == "sarsa_lambda":
            Q, ends, lens = sarsa_lambda(env, param, alpha, max_steps, int(seed), trace=trace)
        elif method == "nstep_sarsa":
            Q, ends, lens = nstep_sarsa(env, int(param), alpha, max_steps, int(seed))
        else:
            raise ValueError(method)
        curves.append(episodes_vs_steps(ends, step_grid))
        last20.append(lens[-20:].mean() if len(lens) >= 20 else np.nan)
        path = greedy_path(env, Q)
        reached.append(path[-1] == env.goal)
        lengths.append(lens)
        if k == 0:
            q0, path0 = Q, np.array(path)
    return {"curves": np.array(curves), "last20": np.array(last20), "reached": np.array(reached),
            "Q0": q0, "path0": path0, "lengths": lengths}


def bias_variance_table(scales: Sequence[float], ns: Sequence[int], lams: Sequence[float], start: int,
                        n_samples: int, seed: int = 0, n_states: int = 19) -> dict:
    """V = (1 - c)·v_π（c 越大估计越差）时，n 步回报（精确）与 λ-回报（抽样）的偏差²、方差。"""
    v_true = random_walk_true_values(n_states)
    out = {}
    for c in scales:
        V = (1.0 - c) * v_true
        nb, nv = [], []
        for n in ns:
            m, var = nstep_return_moments(V, start, int(n), n_states)
            nb.append((m - v_true[start]) ** 2)
            nv.append(var)
        lm, lv = sample_lambda_return_stats(V, start, lams, n_samples, seed, n_states)
        out[c] = {"n_bias2": np.array(nb), "n_var": np.array(nv),
                  "l_bias2": (lm - v_true[start]) ** 2, "l_var": lv}
    return out
