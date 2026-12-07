"""第 13 课：几个可以精确计算的小例子（纯 numpy，不需要训练）。

1. 确定性策略梯度定理的验证：标量线性-二次问题（离散 LQR 的最简版），
   用"沿轨迹累加 ∂μ/∂k · ∂Q/∂a"算出的梯度 = J(k) 的解析导数 = 有限差分。
2. 过估计玩具：演员对一个带噪声的评论家 Q̂(a) 求 argmax，挑出来的动作的 Q̂ 平均偏高；
   用第二个独立评论家打分、或两个取小（TD3），偏差怎样变化。
3. 目标策略平滑玩具：评论家在某个动作附近有一个很窄的"假尖峰"，对动作加截断高斯噪声再取平均，
   尖峰被抹平（代价：真正的峰也被压低一点）。
4. 软更新让价值传播变慢：Q_target 的递推 Q' ← Q' + τ(r − (1−γ)Q') 的时间常数 1/(τ(1−γ))。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


# ---------------------------------------------------------------------------
# 1. 确定性策略梯度：标量 LQ 问题
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScalarLQ:
    """s' = A s + B a，奖励 r = -(q s² + ρ a²)，线性策略 μ_k(s) = -k s，折扣 γ。"""
    A: float = 1.0
    B: float = 1.0
    q: float = 1.0
    rho: float = 1.0
    gamma: float = 0.9

    def closed_loop(self, k: float) -> float:
        return self.A - self.B * k

    def stable(self, k: float) -> bool:
        return self.gamma * self.closed_loop(k) ** 2 < 1.0

    def P(self, k: float) -> float:
        """V^μ(s) = -P s²：P = (q + ρk²) / (1 - γ c²)，c = A - Bk（等比级数求和）。"""
        c = self.closed_loop(k)
        return (self.q + self.rho * k ** 2) / (1.0 - self.gamma * c ** 2)

    def J(self, k: float, s0: float = 1.0) -> float:
        return -self.P(k) * s0 ** 2

    def Q(self, s, a, k: float):
        """Q^μ(s, a) = r(s, a) + γ V^μ(A s + B a)。"""
        return -(self.q * s ** 2 + self.rho * a ** 2) - self.gamma * self.P(k) * (self.A * s + self.B * a) ** 2

    def dQ_da(self, s, a, k: float):
        return -2.0 * self.rho * a - 2.0 * self.gamma * self.P(k) * self.B * (self.A * s + self.B * a)

    def dJ_analytic(self, k: float, s0: float = 1.0) -> float:
        """直接对 J(k) = -P(k) s0² 求导：dJ/dk = -2 (ρk - γ P B c) s0² / (1 - γc²)。"""
        c = self.closed_loop(k)
        return -2.0 * (self.rho * k - self.gamma * self.P(k) * self.B * c) * s0 ** 2 / (1.0 - self.gamma * c ** 2)

    def dJ_finite_diff(self, k: float, s0: float = 1.0, h: float = 1e-5) -> float:
        return (self.J(k + h, s0) - self.J(k - h, s0)) / (2 * h)

    # snippet-begin: dpg-check
    def dJ_dpg(self, k: float, s0: float = 1.0, T: int = 2000) -> float:
        """确定性策略梯度定理：∇_k J = Σ_t γ^t ∂μ/∂k(s_t) · ∂Q^μ/∂a(s_t, μ(s_t))。

        沿策略自己的轨迹 s_{t+1} = A s_t + B μ(s_t) 累加（T 步截断，γ^T 可忽略）。
        注意：只用到 Q 对"动作"的导数，不需要对状态分布 ρ^μ 求导。
        """
        s, g, disc = s0, 0.0, 1.0
        for _ in range(T):
            a = -k * s
            dmu_dk = -s                               # μ_k(s) = -k s 对参数 k 的导数
            g += disc * dmu_dk * self.dQ_da(s, a, k)  # 链式法则：∂Q(s, μ_k(s))/∂k
            s = self.A * s + self.B * a
            disc *= self.gamma
        return g
    # snippet-end: dpg-check

    def optimal_k(self, iters: int = 10_000) -> float:
        """折扣 LQR 的标量 Riccati 迭代：P ← q + γA²P - (γABP)² / (ρ + γB²P)，k* = γABP / (ρ + γB²P)。"""
        P = self.q
        for _ in range(iters):
            P_new = self.q + self.gamma * self.A ** 2 * P - (self.gamma * self.A * self.B * P) ** 2 / (
                self.rho + self.gamma * self.B ** 2 * P)
            if abs(P_new - P) < 1e-14:
                P = P_new
                break
            P = P_new
        return self.gamma * self.A * self.B * P / (self.rho + self.gamma * self.B ** 2 * P)


# ---------------------------------------------------------------------------
# 2. 过估计玩具：演员 argmax 一个带噪声的评论家
# ---------------------------------------------------------------------------
A_GRID = np.linspace(-1.0, 1.0, 401)


def true_q(a):
    """真实 Q(s, a)（固定一个状态）：最优动作 a* = 0.3，最优值 0。"""
    return -2.0 * (np.asarray(a) - 0.3) ** 2


def smooth_noise(rng: np.random.Generator, sigma: float, n: int, a=A_GRID, n_feat: int = 16, freq: float = 6.0):
    """n 条光滑的随机误差函数 e(a)（随机傅里叶特征），每个 a 处 E[e]=0、Var[e]=σ²。形状 (n, len(a))。"""
    f = rng.uniform(0.0, freq, size=(n, n_feat, 1))
    phi = rng.uniform(0.0, 2 * np.pi, size=(n, n_feat, 1))
    return sigma * np.sqrt(2.0 / n_feat) * np.cos(f * a[None, None, :] + phi).sum(axis=1)


# snippet-begin: overestimation-toy
def overestimation_toy(sigma: float, n_trials: int = 4000, seed: int = 0) -> Dict[str, float]:
    """两个独立的带噪声评论家 Q̂1 = Q + e1、Q̂2 = Q + e2；演员选 â = argmax_a Q̂1(a)。

    返回三种"给 â 打分"方式相对真实 Q(â) 的平均偏差，以及演员因误差损失的真实价值：
      single  Q̂1(â) - Q(â)            DDPG：同一个评论家既挑又评  → 偏高
      double  Q̂2(â) - Q(â)            另一个独立评论家来评       → 无偏
      clipped min(Q̂1, Q̂2)(â) - Q(â)   TD3：两者取小             → 偏低一点
      regret  Q(a*) - Q(â)             挑错动作的代价
    """
    rng = np.random.default_rng(seed)
    q = true_q(A_GRID)
    e1 = smooth_noise(rng, sigma, n_trials)
    e2 = smooth_noise(rng, sigma, n_trials)
    idx = np.argmax(q[None, :] + e1, axis=1)          # 演员：在 Q̂1 上找最大
    rows = np.arange(n_trials)
    b1, b2 = e1[rows, idx], e2[rows, idx]
    return {
        "single": float(b1.mean()),
        "double": float(b2.mean()),
        "clipped": float(np.minimum(b1, b2).mean()),
        "regret": float((q.max() - q[idx]).mean()),
        "single_se": float(b1.std() / np.sqrt(n_trials)),
        "double_se": float(b2.std() / np.sqrt(n_trials)),
    }
# snippet-end: overestimation-toy


# ---------------------------------------------------------------------------
# 3. 目标策略平滑玩具
# ---------------------------------------------------------------------------
SPIKE = dict(center=-0.6, width=0.03, height=2.0)


def spiky_critic(a):
    """真实 Q 加上一个很窄的假尖峰（评论家在没见过的动作上"幻想"出来的高值）。"""
    a = np.asarray(a)
    return true_q(a) + SPIKE["height"] * np.exp(-0.5 * ((a - SPIKE["center"]) / SPIKE["width"]) ** 2)


# snippet-begin: smoothing-toy
def smoothed(f, a, sigma: float, clip: float, max_action: float = 1.0, n: int = 801):
    """Q̃(a) = E_ε[ f( clip(a + clip(ε, -c, c), -a_max, a_max) ) ]，ε ~ N(0, σ²)，用数值积分算期望。"""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    if sigma <= 0:
        return f(a)
    eps = np.linspace(-4 * sigma, 4 * sigma, n)
    w = np.exp(-0.5 * (eps / sigma) ** 2)
    w /= w.sum()
    eps_c = np.clip(eps, -clip, clip)                 # 截断噪声：截到 ±c 的概率质量堆在边界上
    pts = np.clip(a[:, None] + eps_c[None, :], -max_action, max_action)
    return (f(pts) * w[None, :]).sum(axis=1)
# snippet-end: smoothing-toy


# ---------------------------------------------------------------------------
# 4. 软更新与价值传播
# ---------------------------------------------------------------------------
def soft_target_value(r: float, gamma: float, tau: float, n_updates: int, period: int = 1) -> np.ndarray:
    """理想化：评论家每次更新都完美拟合目标 y = r + γ Q'，目标网络每 period 次更新软更新一次：
    Q' ← (1-τ)Q' + τ(r + γQ')。返回每次更新后的 Q'（长度 n_updates+1，从 0 开始）。"""
    q = np.zeros(n_updates + 1)
    for t in range(1, n_updates + 1):
        q[t] = q[t - 1] + (tau * (r - (1 - gamma) * q[t - 1]) if t % period == 0 else 0.0)
    return q


def propagation_time_constant(gamma: float, tau: float, period: int = 1) -> float:
    """上面递推的时间常数（单位：梯度更新次数）≈ period / (τ (1-γ))。"""
    return period / (tau * (1.0 - gamma))
