"""第 07 课：函数逼近与致命三角。

内容：
1. 1000 状态随机游走（Sutton & Barto 例 9.1）：真值、同策略状态分布、四种特征
   （状态聚合、多项式、RBF、瓦片编码）、梯度 MC 与半梯度 TD(0)、均方价值误差 VE、
   最小 VE 解与 TD 不动点；
2. 山地车（与 gymnasium MountainCar-v0 动力学逐位一致的纯 Python 版）+ 二维瓦片编码 +
   半梯度 SARSA；
3. Baird 反例：期望更新（矩阵形式）与采样更新，半梯度 TD 与 TDC（梯度 TD）。

snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取。
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from rlcourse.common import make_rng


# =============================================================================
# 1. 1000 状态随机游走
# =============================================================================
class RandomWalk:
    """状态 1..n（代码里用 0..n-1），从中间出发，每步等概率向左或向右跳 1..max_jump 格。
    跳出左边界：终止，奖励 −1；跳出右边界：终止，奖励 +1；其余奖励 0。γ = 1。"""

    def __init__(self, n: int = 1000, max_jump: int = 100):
        self.n = n
        self.max_jump = max_jump
        self.start = n // 2 - 1 if n % 2 == 0 else n // 2   # n=1000 时是第 500 个状态（下标 499）

    def matrices(self):
        """返回 (P, r)：P[s, s'] 为非终止状态之间的转移概率（每行和 < 1，差额是终止概率），
        r[s] 为从 s 出发一步的期望奖励。"""
        n, J = self.n, self.max_jump
        P = np.zeros((n, n))
        r = np.zeros(n)
        p = 1.0 / (2 * J)
        for s in range(n):
            for k in range(1, J + 1):
                for s2 in (s - k, s + k):
                    if s2 < 0:
                        r[s] += -p
                    elif s2 >= n:
                        r[s] += p
                    else:
                        P[s, s2] += p
        return P, r

    def true_values(self) -> np.ndarray:
        """解贝尔曼方程 v = r + P v（γ = 1，终止状态价值为 0）。"""
        P, r = self.matrices()
        return np.linalg.solve(np.eye(self.n) - P, r)

    def on_policy_distribution(self) -> np.ndarray:
        """同策略分布 μ：每个 episode 在各状态的期望停留次数 η = h + Pᵀη，再归一化。"""
        P, _ = self.matrices()
        h = np.zeros(self.n)
        h[self.start] = 1.0
        eta = np.linalg.solve(np.eye(self.n) - P.T, h)
        return eta / eta.sum()

    def episode(self, rng: np.random.Generator):
        """采样一个 episode：返回 (状态序列 states, 终止奖励 r_T)。中间奖励全为 0。"""
        s = self.start
        states = [s]
        J = self.max_jump
        while True:
            k = int(rng.integers(1, J + 1))
            s = s + k if rng.random() < 0.5 else s - k
            if s < 0:
                return np.array(states), -1.0
            if s >= self.n:
                return np.array(states), 1.0
            states.append(s)


# -----------------------------------------------------------------------------
# 一维特征：输入状态下标数组，输出特征矩阵 X（每行一个状态的特征向量 x(s)）
# -----------------------------------------------------------------------------
# snippet-begin: features
def aggregation_features(n: int, k: int) -> np.ndarray:
    """状态聚合：把 n 个状态均分成 k 组，x(s) 是"属于第几组"的独热向量。"""
    group = (np.arange(n) * k) // n
    X = np.zeros((n, k))
    X[np.arange(n), group] = 1.0
    return X


def polynomial_features(n: int, k: int) -> np.ndarray:
    """多项式：先把状态缩放到 u ∈ [−1, 1]，x(s) = [1, u, u², …, u^(k−1)]。"""
    u = 2.0 * np.arange(n) / (n - 1) - 1.0
    return np.stack([u ** i for i in range(k)], axis=1)


def rbf_features(n: int, k: int) -> np.ndarray:
    """径向基函数：k 个高斯"小山包"均匀摆开，宽度 σ = 相邻中心间距。"""
    centers = np.linspace(0, n - 1, k)
    sigma = (n - 1) / (k - 1)
    s = np.arange(n)[:, None]
    return np.exp(-((s - centers[None, :]) ** 2) / (2 * sigma ** 2))


def tile_features_1d(n: int, k: int, n_tilings: int = 8) -> np.ndarray:
    """瓦片编码：n_tilings 层"瓦片"（每层 k 块、块宽 n/k），层与层错开 1/n_tilings 块宽。
    每层恰好有 1 块被状态"踩中"，所以 x(s) 里恰好有 n_tilings 个 1。"""
    width = n / k
    X = np.zeros((n, n_tilings * (k + 1)))
    s = np.arange(n)
    for i in range(n_tilings):
        offset = i * width / n_tilings                 # 第 i 层整体向左平移 offset
        idx = ((s + offset) // width).astype(int)      # 落在这一层的第几块（0..k）
        X[s, i * (k + 1) + idx] = 1.0
    return X
# snippet-end: features


FEATURES_1D: Dict[str, Callable[[int, int], np.ndarray]] = {
    "aggregation": aggregation_features,
    "polynomial": polynomial_features,
    "rbf": rbf_features,
    "tile": tile_features_1d,
}


def make_features(kind: str, n: int, k: int) -> np.ndarray:
    return FEATURES_1D[kind](n, k)


# -----------------------------------------------------------------------------
# 价值误差、最小 VE 解、TD 不动点
# -----------------------------------------------------------------------------
# snippet-begin: ve
def value_error(X: np.ndarray, w: np.ndarray, v_true: np.ndarray, mu: np.ndarray) -> float:
    """均方价值误差 VE(w) = Σ_s μ(s) [v_π(s) − v̂(s, w)]²。"""
    err = v_true - X @ w
    return float(np.sum(mu * err ** 2))


def _mu_orthonormal(X, mu, tol: float = 1e-14):
    """数值工具：用 SVD 把特征按 μ 加权正交化。返回 (Z, T)：Z = X T 与 X 张成同一空间，
    且 Zᵀ D Z = I（D = diag(μ)）。高阶多项式特征的列几乎线性相关，直接解 XᵀDX、A 会被病态矩阵坑。"""
    sq = np.sqrt(mu)[:, None]
    U, S, Vt = np.linalg.svd(sq * X, full_matrices=False)
    keep = S > S[0] * tol                          # 丢掉数值上为 0 的方向
    return U[:, keep] / sq, Vt[keep].T / S[keep]


def best_weights(X, v_true, mu) -> np.ndarray:
    """VE 的全局最小点：加权最小二乘 min_w Σ μ (v − Xw)²（梯度 MC 收敛到这里）。
    数学上等于 w* = (XᵀDX)⁻¹ XᵀD v；在正交化的特征 Z 下就是 c = ZᵀD v。"""
    Z, T = _mu_orthonormal(X, mu)
    return T @ (Z.T @ (mu * v_true))


def td_fixed_point(X, P, r, mu, gamma: float = 1.0) -> np.ndarray:
    """线性半梯度 TD(0) 的不动点 w_TD：解 A w = b，
    A = Xᵀ D (I − γP) X，b = Xᵀ D r，D = diag(μ)。
    为了数值稳定，在正交化的特征 Z（与 X 张成同一空间）下解同一个方程，再换回 w。"""
    Z, T = _mu_orthonormal(X, mu)
    A = Z.T @ (mu[:, None] * (Z - gamma * P @ Z))
    b = Z.T @ (mu * r)
    return T @ np.linalg.solve(A, b)
# snippet-end: ve


# -----------------------------------------------------------------------------
# 梯度 MC 与半梯度 TD(0)（线性，带归一化步长）
# -----------------------------------------------------------------------------
# snippet-begin: prediction
def run_prediction(env: RandomWalk, X: np.ndarray, method: str, alpha: float, n_episodes: int,
                   seed: int, v_true: np.ndarray, mu: np.ndarray, eval_every: int = 10,
                   normalize: bool = True):
    """用线性函数 v̂(s, w) = wᵀx(s) 估计随机策略的 v_π。

    method = "td"：半梯度 TD(0)，目标 U = R + v̂(S', w)（γ = 1）；
    method = "mc"：梯度蒙特卡洛，目标 U = G_t（本环境里就是终止奖励）。
    normalize=True 时实际步长 = alpha / E_μ[xᵀx]，让不同特征的 alpha 可比。
    返回 dict：episodes、ve（每 eval_every 个 episode 记一次）、w、diverged。
    """
    rng = make_rng(seed)
    d = X.shape[1]
    w = np.zeros(d)
    step = alpha / float(np.sum(mu * np.sum(X * X, axis=1))) if normalize else alpha
    eps_axis, ves = [0], [value_error(X, w, v_true, mu)]
    diverged = False
    for ep in range(1, n_episodes + 1):
        states, r_T = env.episode(rng)
        T = len(states)
        for t in range(T):
            x = X[states[t]]
            v = x @ w
            if method == "mc":
                target = r_T                                   # G_t：中间奖励全 0，γ = 1
            else:
                last = t == T - 1
                target = r_T if last else X[states[t + 1]] @ w  # R + v̂(S')（终止时 v̂ = 0）
            w += step * (target - v) * x                       # w ← w + α [U − v̂(S)] ∇v̂(S)
        if not np.all(np.isfinite(w)) or np.abs(X @ w).max() > 100.0:
            diverged = True                                    # 真值在 [−1, 1]，估计到 100 以上就算发散
            eps_axis.append(ep)
            ves.append(np.inf)
            break
        if ep % eval_every == 0 or ep == n_episodes:
            eps_axis.append(ep)
            ves.append(value_error(X, w, v_true, mu))
    return {"episodes": np.array(eps_axis), "ve": np.array(ves), "w": w, "diverged": diverged}
# snippet-end: prediction


# =============================================================================
# 2. 山地车 + 二维瓦片编码 + 半梯度 SARSA
# =============================================================================
class MountainCar:
    """与 gymnasium MountainCar-v0 相同的动力学（位置 [−1.2, 0.6]，速度 [−0.07, 0.07]，
    动作 0 向左推 / 1 不推 / 2 向右推，每步奖励 −1，位置 ≥ 0.5 终止）。纯 Python，速度快约 20 倍。
    与 gymnasium 不同的是不做 200 步截断（教材 S&B 10.1 的设定），由调用方决定上限。"""

    min_pos, max_pos = -1.2, 0.6
    max_speed = 0.07
    goal_pos = 0.5
    force = 0.001
    gravity = 0.0025

    def reset(self, rng: np.random.Generator):
        self.pos = float(rng.uniform(-0.6, -0.4))
        self.vel = 0.0
        return self.pos, self.vel

    def set_state(self, pos: float, vel: float):
        self.pos, self.vel = float(pos), float(vel)

    def step(self, a: int):
        vel = self.vel + (a - 1) * self.force + math.cos(3 * self.pos) * (-self.gravity)
        vel = min(max(vel, -self.max_speed), self.max_speed)
        pos = self.pos + vel
        pos = min(max(pos, self.min_pos), self.max_pos)
        if pos == self.min_pos and vel < 0:
            vel = 0.0                                  # 撞到左边的墙，速度清零
        self.pos, self.vel = pos, vel
        return (pos, vel), -1.0, pos >= self.goal_pos


# snippet-begin: tilecoder
class TileCoder2D:
    """二维瓦片编码：n_tilings 层网格，每层 n_tiles × n_tiles 块（多留一圈防止越界）。
    第 i 层沿 (1, 3) 方向错开 i/n_tilings 块宽（S&B 推荐的非对称偏移，避免各层沿对角线重合）。"""

    def __init__(self, n_tilings: int, n_tiles: int, lows: Sequence[float], highs: Sequence[float]):
        self.n_tilings, self.n_tiles = n_tilings, n_tiles
        self.lows = np.asarray(lows, dtype=float)
        self.scale = n_tiles / (np.asarray(highs, dtype=float) - self.lows)   # 1 / 块宽
        side = n_tiles + 1
        self.n_features = n_tilings * side * side
        i = np.arange(n_tilings)
        self.off_x = (i * 1 % n_tilings) / n_tilings     # 以"块"为单位的偏移
        self.off_y = (i * 3 % n_tilings) / n_tilings
        self.base = i * side * side
        self.side = side
        self._layers = list(zip(self.base.tolist(), self.off_x.tolist(), self.off_y.tolist()))

    def indices(self, x: float, y: float) -> List[int]:
        """返回 n_tilings 个被激活瓦片的编号（特征向量里为 1 的位置）。"""
        fx = (x - self.lows[0]) * self.scale[0]                  # 以"块"为单位的坐标
        fy = (y - self.lows[1]) * self.scale[1]
        side = self.side
        return [b + int(fx + ox) * side + int(fy + oy)          # 第 i 层：层起点 + 行 × 每行块数 + 列
                for b, ox, oy in self._layers]
# snippet-end: tilecoder


# snippet-begin: sarsa
def sarsa_mountain_car(n_tilings: int, n_tiles: int, alpha: float, n_episodes: int, seed: int,
                       max_steps: int = 2000, eps: float = 0.0, snapshot_episodes: Sequence[int] = (),
                       grid_n: int = 32, w_init: float = 0.0):
    """半梯度 SARSA(0) + 瓦片编码，q̂(s, a, w) = Σ_{被激活的瓦片 i} w[i][a]。

    alpha 是"总步长"，每个瓦片的权重实际走 alpha / n_tilings（S&B 10.1 的约定）。
    权重初值 w_init 默认 0；每步奖励 −1，所以 0 是"乐观初值"，ε = 0 也会主动探索。
    每个 episode 最多 max_steps 步，到了就截断（截断不是终止，不改变更新目标）。
    返回 dict：steps（每 episode 步数）、w（形状 [瓦片数, 3]）、snapshots（cost-to-go 网格）。
    （为了速度，权重用 Python 列表存：每个瓦片一个 [w_左, w_不推, w_右]。）
    """
    rng = make_rng(seed)
    env = MountainCar()
    tc = make_mc_tilecoder(n_tilings, n_tiles)
    w = [[w_init] * 3 for _ in range(tc.n_features)]   # 每个瓦片对 3 个动作各有一个权重
    step = alpha / n_tilings
    gamma = 1.0

    def q_values(idx):
        """q̂(s, a) = 被激活瓦片的权重之和（线性函数 wᵀx，x 是 0/1 向量）。"""
        q0 = q1 = q2 = 0.0
        for i in idx:
            wi = w[i]
            q0 += wi[0]
            q1 += wi[1]
            q2 += wi[2]
        return [q0, q1, q2]

    def act(q):
        """ε-greedy（默认 ε = 0 即贪心），平局随机。"""
        if eps > 0 and rng.random() < eps:
            return int(rng.integers(3))
        m = max(q)
        best = [i for i in range(3) if q[i] == m]
        return best[0] if len(best) == 1 else best[int(rng.integers(len(best)))]

    snaps = {}
    steps = np.zeros(n_episodes, dtype=np.int64)
    snap_set = set(snapshot_episodes)
    for ep in range(n_episodes):
        pos, vel = env.reset(rng)
        idx = tc.indices(pos, vel)
        a = act(q_values(idx))
        t = 0
        while True:
            (pos2, vel2), r, term = env.step(a)
            t += 1
            q_sa = sum(w[i][a] for i in idx)                        # q̂(S, A, w)
            if term:
                target = r                                          # 终止：目标就是 R
            else:
                idx2 = tc.indices(pos2, vel2)
                q2 = q_values(idx2)
                a2 = act(q2)
                target = r + gamma * q2[a2]                         # SARSA 目标 R + γ q̂(S', A')
            d = step * (target - q_sa)
            for i in idx:                                           # ∇q̂ 只在被激活的瓦片上为 1
                w[i][a] += d
            if term:
                break
            idx, a = idx2, a2
            if t >= max_steps:                                      # 截断（不是终止！）
                break
        steps[ep] = t
        if (ep + 1) in snap_set:
            snaps[ep + 1] = cost_to_go_grid(np.array(w), tc, grid_n)
    return {"steps": steps, "w": np.array(w), "snapshots": snaps, "n_features": tc.n_features}
# snippet-end: sarsa


def make_mc_tilecoder(n_tilings: int, n_tiles: int) -> TileCoder2D:
    env = MountainCar
    return TileCoder2D(n_tilings, n_tiles, (env.min_pos, -env.max_speed), (env.max_pos, env.max_speed))


def cost_to_go_grid(w: np.ndarray, tc: TileCoder2D, grid_n: int = 32) -> np.ndarray:
    """在 (位置, 速度) 网格上算 −max_a q̂(s, a)（"还要多少步才能到终点"的估计）。
    返回形状 (grid_n[速度], grid_n[位置])。"""
    ps = np.linspace(MountainCar.min_pos, MountainCar.max_pos, grid_n)
    vs = np.linspace(-MountainCar.max_speed, MountainCar.max_speed, grid_n)
    out = np.zeros((grid_n, grid_n))
    for j, v in enumerate(vs):
        for i, p in enumerate(ps):
            idx = tc.indices(p, v)
            out[j, i] = -w[idx].sum(axis=0).max()
    return out


def greedy_rollout(w: np.ndarray, n_tilings: int, n_tiles: int, pos0: float = -0.5, vel0: float = 0.0,
                   max_steps: int = 1000):
    """贪心策略从 (pos0, vel0) 出发开一遍，返回 positions、velocities、actions。"""
    env = MountainCar()
    env.set_state(pos0, vel0)
    tc = make_mc_tilecoder(n_tilings, n_tiles)
    ps, vs, acts = [pos0], [vel0], []
    for _ in range(max_steps):
        idx = tc.indices(env.pos, env.vel)
        a = int(np.argmax(w[idx].sum(axis=0)))
        (p, v), _, term = env.step(a)
        ps.append(p)
        vs.append(v)
        acts.append(a)
        if term:
            break
    return {"pos": np.array(ps), "vel": np.array(vs), "act": np.array(acts), "reached": bool(term)}


# =============================================================================
# 3. Baird 反例
# =============================================================================
# snippet-begin: baird
def baird_features(kind: str = "linear") -> np.ndarray:
    """7 个状态。linear：S&B 图 11.1 的 8 维特征
    上方 6 个状态 v̂ = 2 w_i + w_8，下方状态 v̂ = w_7 + 2 w_8；
    tabular：7 维独热（每个状态一个独立权重）。"""
    if kind == "tabular":
        return np.eye(7)
    X = np.zeros((7, 8))
    for i in range(6):
        X[i, i] = 2.0
        X[i, 7] = 1.0
    X[6, 6] = 1.0
    X[6, 7] = 2.0
    return X


def baird_w0(kind: str = "linear") -> np.ndarray:
    """初始权重：linear 用 S&B 的 (1,1,1,1,1,1,10,1)；tabular 取相同的初始价值。"""
    w = np.array([1, 1, 1, 1, 1, 1, 10, 1], dtype=float)
    return w if kind == "linear" else baird_features("linear") @ w


# 目标策略 π：永远走实线（到下方状态 6）；行为策略 b：6/7 走虚线（均匀到上方 6 个状态之一），1/7 走实线
P_TARGET = np.zeros((7, 7))
P_TARGET[:, 6] = 1.0
MU_BEHAVIOR = np.full(7, 1.0 / 7)          # 行为策略下每一步下一状态都是均匀的 → 平稳分布均匀
MU_TARGET = np.eye(7)[6]                   # 目标策略下最终一直停在下方状态


def baird_A(X, mu, gamma):
    """期望 TD 更新 w ← w + α (b − A w) 的矩阵 A = Xᵀ D_μ (I − γ P_π) X（奖励全 0，b = 0）。"""
    return X.T @ (mu[:, None] * (X - gamma * P_TARGET @ X))


def baird_expected(kind: str, dist: str, gamma: float, algo: str, n_steps: int = 1000,
                   alpha: float = 0.01, beta: float = 0.05):
    """期望更新（相当于"半梯度 DP"：每轮对所有状态按分布 μ 加权平均地更新一次）。

    algo = "td"：w ← w + α Xᵀ D (γ P X w − X w)；
    algo = "tdc"：梯度 TD（TDC），多一个辅助权重 v。
    dist = "off"：按行为策略的均匀分布 μ_b 更新；"on"：按目标策略自己的分布 μ_π 更新。
    返回 dict：W（每一步的权重，形状 (n_steps+1, d)）、ve（VE 曲线）、A（期望更新的矩阵）。
    """
    X = baird_features(kind)
    mu = MU_BEHAVIOR if dist == "off" else MU_TARGET
    D = mu[:, None]
    PX = P_TARGET @ X
    C = X.T @ (D * X)                       # E[x xᵀ]
    w = baird_w0(kind).copy()
    v = np.zeros_like(w)
    W = [w.copy()]
    for _ in range(n_steps):
        delta = gamma * PX @ w - X @ w      # 每个状态的期望 TD 误差 E_π[R + γ v̂(S')] − v̂(s)
        g = X.T @ (mu * delta)              # E[ρ δ x] = b − A w
        if algo == "td":
            w = w + alpha * g
        else:                               # TDC：w ← w + α (E[ρδx] − γ E[ρ x' xᵀ] v)
            w_new = w + alpha * (g - gamma * PX.T @ (mu * (X @ v)))
            v = v + beta * (g - C @ v)      # v ← v + β (E[ρδx] − E[x xᵀ] v)
            w = w_new
        W.append(w.copy())
        if not np.all(np.isfinite(w)):
            break
    W = np.array(W)
    return {"W": W, "ve": baird_ve(X, W), "A": baird_A(X, mu, gamma)}


def baird_sampled(kind: str, dist: str, gamma: float, algo: str, seed: int, n_steps: int = 1000,
                  alpha: float = 0.01, beta: float = 0.05):
    """采样更新：沿行为策略（dist="off"）或目标策略（dist="on"）的轨迹一步步更新，
    离策略时乘重要性采样比 ρ = π(a|s) / b(a|s)（实线 ρ = 7，虚线 ρ = 0）。"""
    rng = make_rng(seed)
    X = baird_features(kind)
    w = baird_w0(kind).copy()
    v = np.zeros_like(w)
    s = int(rng.integers(7))
    W = [w.copy()]
    for _ in range(n_steps):
        if dist == "off":
            solid = rng.random() < 1.0 / 7
            rho = 7.0 if solid else 0.0
        else:
            solid, rho = True, 1.0
        s2 = 6 if solid else int(rng.integers(6))
        x, x2 = X[s], X[s2]
        delta = 0.0 + gamma * x2 @ w - x @ w          # 奖励全为 0
        if algo == "td":
            w = w + alpha * rho * delta * x            # 离策略半梯度 TD(0)
        else:
            w_new = w + alpha * rho * (delta * x - gamma * x2 * (x @ v))
            v = v + beta * rho * (delta - x @ v) * x
            w = w_new
        W.append(w.copy())
        s = s2
        if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e12:
            break
    return np.array(W)
# snippet-end: baird


def baird_ve(X, W):
    """真值全为 0，VE = Σ μ_b(s) v̂(s)²（按行为策略的均匀分布加权）。"""
    V = W @ X.T
    return np.mean(V ** 2, axis=1)


def two_state_example(w0: float, alpha: float, gamma: float, n_steps: int) -> np.ndarray:
    """S&B 11.2 的"w → 2w"小例子：只反复更新第一个状态（特征 1）的转移，下一状态特征 2。
    每步 w ← w + α (γ·2w − w)。"""
    w = [w0]
    for _ in range(n_steps):
        w.append(w[-1] + alpha * (2 * gamma - 1) * w[-1])
    return np.array(w)
