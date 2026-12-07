"""09 课：最大化偏差（maximization bias）的两个小实验（纯 numpy，不需要 torch）。

1. max_estimator_bias：K 个动作的真实价值都是 0，每个动作只有 n 个带噪声的样本。
   "单估计器" max_a Q̂(a) 的期望 > 0（过估计）；"双估计器"用一半样本选动作、另一半样本评价，期望 = 0。
2. maximization_bias_mdp：Sutton & Barto 例 6.7 的小 MDP，Q-learning vs Double Q-learning。
"""
from __future__ import annotations

from typing import Dict

import numpy as np


# snippet-begin: max-bias
def max_estimator_bias(K: int, sigma: float, n: int, trials: int, rng: np.random.Generator):
    """返回 (single, double) 两个长度为 trials 的数组：每次试验的估计值。真实答案 max_a q(a) = 0。"""
    X = rng.normal(0.0, sigma, size=(trials, K, n))          # 每个动作 n 个样本，真实均值都是 0
    single = X.mean(axis=2).max(axis=1)                      # 单估计器：先平均再取 max
    h = n // 2
    mean_a, mean_b = X[:, :, :h].mean(axis=2), X[:, :, h:].mean(axis=2)
    pick = mean_a.argmax(axis=1)                             # 用 A 组样本"选"动作
    double = mean_b[np.arange(trials), pick]                 # 用 B 组样本"评"这个动作
    return single, double
# snippet-end: max-bias


def expected_max_std_normal(K: int, n_grid: int = 20001) -> float:
    """E[max(Z_1..Z_K)]，Z_i 独立标准正态。数值积分 ∫ x · K φ(x) Φ(x)^{K-1} dx。"""
    from math import erf, sqrt

    x = np.linspace(-10, 10, n_grid)
    phi = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    Phi = 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
    pdf = K * phi * Phi ** (K - 1)
    return float(np.trapz(x * pdf, x))


# ---------------------------------------------------------------------------
# Sutton & Barto 例 6.7：最大化偏差 MDP
# ---------------------------------------------------------------------------
def _eps_greedy(Q: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """对每一行（每个独立的 run）做 ε-greedy，平局随机打破。Q: (R, nA)。"""
    R, nA = Q.shape
    noise = rng.random((R, nA)) * 1e-9                      # 极小扰动 = 平局随机
    greedy = (Q + noise).argmax(axis=1)
    rand = rng.integers(0, nA, size=R)
    return np.where(rng.random(R) < eps, rand, greedy)


# snippet-begin: bias-mdp
def maximization_bias_mdp(n_b_actions: int = 10, episodes: int = 300, runs: int = 2000,
                          alpha: float = 0.1, eps: float = 0.1, mu: float = -0.1,
                          double: bool = False, seed: int = 0) -> Dict[str, np.ndarray]:
    """A 有两个动作：右 → 终止（奖励 0）；左 → B（奖励 0）。B 有 n 个动作，都 → 终止，奖励 ~ N(mu, 1)。
    γ = 1。真实价值：Q(A,左) = mu = −0.1 < Q(A,右) = 0，所以最优是一直向右；ε-greedy 下最优的"左"比例 = ε/2。

    runs 个独立实验向量化同时跑。返回每个 episode 的"在 A 选左"的比例，以及 Q(A,左) 的平均估计。
    """
    rng = np.random.default_rng(seed)
    LEFT = 0
    n_tab = 2 if double else 1
    QA = np.zeros((n_tab, runs, 2))
    QB = np.zeros((n_tab, runs, n_b_actions))
    left_frac = np.zeros(episodes)
    qa_left = np.zeros(episodes)
    rows = np.arange(runs)
    for ep in range(episodes):
        a = _eps_greedy(QA.sum(axis=0), eps, rng)            # 行为策略用两张表之和（单表时就是它本身）
        go_left = a == LEFT
        left_frac[ep] = go_left.mean()
        # 第 1 步：A 的更新（两种动作的奖励都是 0）
        k = rng.integers(0, n_tab, size=runs)                # Double：随机挑一张表来更新
        other = (k + 1) % n_tab
        if double:
            b_star = QB[k, rows].argmax(axis=1)              # 用"被更新的表"选 B 中最好的动作
            boot = QB[other, rows, b_star]                   # 用"另一张表"评价它
        else:
            boot = QB[0].max(axis=1)                         # 普通 Q-learning：同一张表又选又评
        target = np.where(go_left, boot, 0.0)                # 向右直接终止，目标 = 0
        QA[k, rows, a] += alpha * (target - QA[k, rows, a])
        # 第 2 步：去了 B 的那些 run，在 B 里选动作、拿奖励、终止
        b = _eps_greedy(QB.sum(axis=0), eps, rng)
        r = rng.normal(mu, 1.0, size=runs)
        k2 = rng.integers(0, n_tab, size=runs)
        upd = go_left
        QB[k2[upd], rows[upd], b[upd]] += alpha * (r[upd] - QB[k2[upd], rows[upd], b[upd]])
        qa_left[ep] = QA[:, :, LEFT].mean(axis=0).mean() if double else QA[0, :, LEFT].mean()
    return {"left_frac": left_frac, "qa_left": qa_left}
# snippet-end: bias-mdp
