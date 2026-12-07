"""第 12 课：简化的车道保持（横向控制）环境 + LQR 基线。

车以恒定车速 v 沿一条弯道行驶，智能体每 dt 秒给一次前轮转角。状态用相对车道中心线的误差描述
（与 classic-pnc 第 14 课的误差动力学一致）：

    e_y   横向误差（m，车在中心线左侧为正）
    e_psi 航向误差（rad，车头相对道路切线的夹角）
    kappa 道路曲率（1/m，左弯为正）

运动学自行车模型（Frenet 坐标，欧拉离散）：

    e_y'   = v sin(e_psi)
    e_psi' = v tan(delta) / L  -  v kappa cos(e_psi) / (1 - kappa e_y)

动作 a ∈ [-1, 1]（归一化转角），实际前轮转角 delta = a · delta_max。
奖励 r = 1 - (w_y e_y² + w_psi e_psi² + w_a a² + w_da (a - a_prev)²)，|e_y| > half_width 视为出车道：终止并额外 -5。
观测 [e_y / 1 m, e_psi / 0.2 rad, kappa / kappa_max, a_prev]（都缩放到 1 左右）。

为了让 PPO 训练快，环境本身是向量化的（numpy 一次推进 n 个独立环境，episode 结束自动重置）；
LaneKeepingEnv 是单个环境的 gymnasium 包装，便于读者自己试。

建议提升到 rlcourse/envs（集成阶段）：LaneKeepingVec / LaneKeepingEnv / lqr_lane_keeping。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

OBS_DIM = 4


@dataclass
class LaneKeepingParams:
    v: float = 10.0               # 车速 m/s
    wheelbase: float = 2.7        # 轴距 L, m
    dt: float = 0.1               # 决策周期 s
    horizon: int = 200            # 每个 episode 最多 200 步 = 20 s（到时间是"截断"，不是终止）
    delta_max: float = 0.3        # 最大前轮转角 rad（约 17°）
    half_width: float = 1.5       # |e_y| 超过它算出车道
    kappa_max: float = 0.02       # 最大曲率 1/m（转弯半径 ≥ 50 m）
    seg_len: tuple = (40, 90)     # 一段等曲率弯道的长度（步）
    ramp: int = 10                # 曲率在相邻两段之间线性过渡的步数（近似缓和曲线）
    init_ey: float = 0.8          # 初始横向误差 ~ U(-0.8, 0.8) m
    init_epsi: float = 0.1        # 初始航向误差 ~ U(-0.1, 0.1) rad
    w_y: float = 0.5
    w_psi: float = 5.0
    w_a: float = 0.1
    w_da: float = 0.2
    offroad_penalty: float = 5.0
    observe_kappa: bool = True    # False：观测里的曲率置 0（智能体"看不见"弯道，只能靠误差反馈）


def make_road(rng: np.random.Generator, p: LaneKeepingParams, length: Optional[int] = None) -> np.ndarray:
    """随机生成一条道路的曲率序列 kappa[0..length]：分段等曲率 + 段间线性过渡。"""
    n = (length or p.horizon) + 1
    kappa = np.empty(n)
    i, k_prev = 0, 0.0
    while i < n:
        seg = int(rng.integers(p.seg_len[0], p.seg_len[1] + 1))
        k_new = float(rng.uniform(-p.kappa_max, p.kappa_max))
        r = min(p.ramp, seg)
        ramp = k_prev + (k_new - k_prev) * (np.arange(1, r + 1) / r)
        block = np.concatenate([ramp, np.full(seg - r, k_new)])
        kappa[i:i + seg] = block[: n - i]
        i += seg
        k_prev = k_new
    return kappa


# snippet-begin: dynamics
def lane_step(ey, epsi, delta, kappa, p: LaneKeepingParams):
    """运动学自行车模型在 Frenet 坐标下推进一步（对数组逐元素）。"""
    dey = p.v * np.sin(epsi)
    depsi = p.v * np.tan(delta) / p.wheelbase - p.v * kappa * np.cos(epsi) / (1.0 - kappa * ey)
    return ey + p.dt * dey, epsi + p.dt * depsi


def lane_reward(ey, epsi, a, a_prev, p: LaneKeepingParams):
    cost = p.w_y * ey ** 2 + p.w_psi * epsi ** 2 + p.w_a * a ** 2 + p.w_da * (a - a_prev) ** 2
    return 1.0 - cost
# snippet-end: dynamics


def make_obs(ey, epsi, kappa, a_prev, p: LaneKeepingParams) -> np.ndarray:
    """观测 [e_y / 1 m, e_psi / 0.2 rad, kappa / kappa_max, a_prev]，形状 (n, 4)。"""
    k = kappa / p.kappa_max if p.observe_kappa else np.zeros_like(kappa)
    return np.stack([ey / 1.0, epsi / 0.2, k, a_prev], axis=1).astype(np.float32)


class LaneKeepingVec:
    """n 个独立的车道保持环境（numpy 向量化，episode 结束自动重置）。

    step(a) 返回 (obs, reward, terminated, truncated, final_obs)；
    terminated/truncated 为 True 的环境，obs 已经是新 episode 的初始观测，final_obs 是旧 episode 的最后观测
    （截断时用它自举 V，见第 11 课）。
    """

    def __init__(self, n_envs: int = 8, seed: int = 0, params: Optional[LaneKeepingParams] = None,
                 roads: Optional[np.ndarray] = None):
        self.p = params or LaneKeepingParams()
        self.n = n_envs
        self.rng = np.random.default_rng(seed)
        self.fixed_roads = roads                     # 评估用：给定道路与初始状态，不随机
        self.ey = np.zeros(n_envs)
        self.epsi = np.zeros(n_envs)
        self.a_prev = np.zeros(n_envs)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.kappa = np.zeros((n_envs, self.p.horizon + 1))
        self.ep_return = np.zeros(n_envs)
        self.completed_returns: list = []            # 训练中结束的 episode 回报（用于"训练回报"曲线）

    def _reset_idx(self, idx):
        p = self.p
        for i in np.atleast_1d(idx):
            self.kappa[i] = make_road(self.rng, p)
        m = len(np.atleast_1d(idx))
        self.ey[idx] = self.rng.uniform(-p.init_ey, p.init_ey, m)
        self.epsi[idx] = self.rng.uniform(-p.init_epsi, p.init_epsi, m)
        self.a_prev[idx] = 0.0
        self.t[idx] = 0
        self.ep_return[idx] = 0.0

    def obs(self):
        k = self.kappa[np.arange(self.n), self.t]
        return make_obs(self.ey, self.epsi, k, self.a_prev, self.p)

    def reset(self):
        self._reset_idx(np.arange(self.n))
        return self.obs()

    def step(self, action):
        p = self.p
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.n), -1.0, 1.0)
        k = self.kappa[np.arange(self.n), self.t]
        ey, epsi = lane_step(self.ey, self.epsi, a * p.delta_max, k, p)
        r = lane_reward(ey, epsi, a, self.a_prev, p)
        off = np.abs(ey) > p.half_width
        r = np.where(off, r - p.offroad_penalty, r)
        self.ey, self.epsi, self.a_prev = ey, epsi, a
        self.t += 1
        self.ep_return += r
        terminated = off
        truncated = (self.t >= p.horizon) & ~terminated
        final_obs = self.obs()
        done = terminated | truncated
        if done.any():
            idx = np.flatnonzero(done)
            self.completed_returns.extend(self.ep_return[idx].tolist())
            self._reset_idx(idx)
        return self.obs(), r, terminated, truncated, final_obs


def eval_roads(n: int = 8, seed: int = 12345, params: Optional[LaneKeepingParams] = None):
    """固定的评估道路与初始状态（所有方法、所有 seed 都在同一组路上评估）。"""
    p = params or LaneKeepingParams()
    rng = np.random.default_rng(seed)
    roads = np.stack([make_road(rng, p) for _ in range(n)])
    ey0 = rng.uniform(-p.init_ey, p.init_ey, n)
    epsi0 = rng.uniform(-p.init_epsi, p.init_epsi, n)
    return roads, ey0, epsi0


def rollout(policy, roads, ey0, epsi0, params: Optional[LaneKeepingParams] = None, record: bool = False):
    """在给定道路上跑确定性策略 policy(obs (n,4)) -> a (n,)，返回每条路的回报（出车道后不再计分）。

    record=True 时还返回逐步轨迹 dict（e_y, e_psi, a, kappa，形状 (n, T)，出车道后为 nan）。
    """
    p = params or LaneKeepingParams()
    n = len(roads)
    ey, epsi = np.array(ey0, dtype=float), np.array(epsi0, dtype=float)
    a_prev = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    ret = np.zeros(n)
    traj = {k: np.full((n, p.horizon + 1), np.nan) for k in ("e_y", "e_psi", "a", "kappa")}
    for t in range(p.horizon):
        k = roads[:, t]
        if record:
            traj["e_y"][alive, t] = ey[alive]
            traj["e_psi"][alive, t] = epsi[alive]
            traj["kappa"][:, t] = k
        obs = make_obs(ey, epsi, k, a_prev, p)
        a = np.clip(np.asarray(policy(obs), dtype=float).reshape(n), -1.0, 1.0)
        if record:
            traj["a"][alive, t] = a[alive]
        ey2, epsi2 = lane_step(ey, epsi, a * p.delta_max, k, p)
        r = lane_reward(ey2, epsi2, a, a_prev, p)
        off = np.abs(ey2) > p.half_width
        r = np.where(off, r - p.offroad_penalty, r)
        ret += np.where(alive, r, 0.0)
        alive = alive & ~off
        ey, epsi, a_prev = ey2, epsi2, a
        if not alive.any():
            break
    if record:
        traj["e_y"][alive, p.horizon] = ey[alive]
        traj["e_psi"][alive, p.horizon] = epsi[alive]
        traj["kappa"][:, p.horizon] = roads[:, p.horizon]
        return ret, traj
    return ret


# snippet-begin: lqr
def lqr_lane_keeping(params: Optional[LaneKeepingParams] = None, q_y: Optional[float] = None,
                     q_psi: Optional[float] = None, r: Optional[float] = None, iters: int = 2000,
                     feedforward: bool = True):
    """离散 LQR 基线（classic-pnc 第 14 课的做法）：线性化误差模型 + 曲率前馈。

    x = [e_y, e_psi]，x_{k+1} = A x_k + B δ_k + 扰动(κ)；δ = atan(L κ) − K x。
    权重默认取与奖励相同：Q = diag(w_y, w_psi)，R = w_a / δ_max²（奖励里的 a = δ/δ_max）。
    feedforward=False 时去掉曲率前馈 atan(Lκ)，只剩误差反馈（对照"看不见弯道"的情形）。
    返回 policy(obs) -> a（归一化转角），以及增益 K。
    """
    p = params or LaneKeepingParams()
    q_y = p.w_y if q_y is None else q_y
    q_psi = p.w_psi if q_psi is None else q_psi
    r = p.w_a / p.delta_max ** 2 if r is None else r
    A = np.array([[1.0, p.v * p.dt], [0.0, 1.0]])
    B = np.array([[0.0], [p.v * p.dt / p.wheelbase]])
    Q = np.diag([q_y, q_psi])
    P = Q.copy()
    for _ in range(iters):                       # 迭代求解离散黎卡提方程
        K = np.linalg.solve(r + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
    K = np.linalg.solve(r + B.T @ P @ B, B.T @ P @ A).ravel()

    def policy(obs):
        ey, epsi = obs[:, 0] * 1.0, obs[:, 1] * 0.2
        kappa = obs[:, 2] * p.kappa_max
        ff = np.arctan(p.wheelbase * kappa) if feedforward else 0.0
        delta = ff - (K[0] * ey + K[1] * epsi)
        return np.clip(delta / p.delta_max, -1.0, 1.0)

    return policy, K
# snippet-end: lqr


class LaneKeepingEnv:
    """单个车道保持环境的 gymnasium 接口（reset(seed) / step(a) -> obs, r, terminated, truncated, info）。"""

    def __init__(self, params: Optional[LaneKeepingParams] = None):
        import gymnasium as gym

        self.p = params or LaneKeepingParams()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self._vec = LaneKeepingVec(1, 0, self.p)

    def reset(self, seed: Optional[int] = None, options=None):
        if seed is not None:
            self._vec.rng = np.random.default_rng(seed)
        return self._vec.reset()[0], {}

    def step(self, action):
        obs, r, term, trunc, final = self._vec.step(np.asarray(action).reshape(1))
        if term[0] or trunc[0]:
            obs = final                       # gymnasium 约定：返回最后观测，由使用者调用 reset
        info = {"e_y": float(obs[0, 0] * 1.0), "e_psi": float(obs[0, 1] * 0.2)}
        return obs[0], float(r[0]), bool(term[0]), bool(trunc[0]), info
