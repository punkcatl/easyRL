"""第 13 课：车道保持（横向控制）连续动作环境 + LQR 基线。

车以恒定车速 v 沿一条随机弯道行驶，智能体每 dt 秒给一次前轮转角。状态用相对车道中心线的误差描述
（与 classic-pnc 第 14 课 LQR 横向控制的误差动力学一致）：

    e_y   横向误差（m，车在中心线左侧为正）
    e_psi 航向误差（rad，车头相对道路切线的夹角）
    kappa 道路曲率（1/m，左弯为正）

运动学自行车模型（Frenet 坐标，欧拉离散）：

    e_y'   = v sin(e_psi)
    e_psi' = v tan(delta) / L - v kappa

动作 a ∈ [-1, 1]（归一化转角），前轮转角 delta = a · delta_max。
代价 c = (e_y/0.3)^2 + 0.3 (e_psi/0.05)^2 + 0.3 (Δa/0.1)^2，奖励 r = 1/(1+c) ∈ (0, 1]：
一直待在车道里每步至少拿到一点正奖励，离开车道（|e_y| > 1.5 m）就终止、以后再也拿不到，
所以"故意出车道"永远不划算（没有奖励黑客的空子）。
观测 [e_y/1, e_psi/0.1, a_prev, kappa/kappa_max, kappa_1s_ahead/kappa_max]（都缩放到 1 左右）。

第 12 课另有一个向量化的车道保持环境（rlcourse/algos/ppo_lane_keeping.py）：那里的 e_psi' 保留了
cos(e_psi)/(1 - kappa e_y) 项，这里取小误差近似把它去掉；奖励与观测也不同。建议集成阶段合并到 rlcourse/envs。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # gymnasium 只用来声明空间，便于读者用 gym 工具链；没有也能跑
    import gymnasium as gym
    from gymnasium import spaces
    _BASE = gym.Env
except Exception:  # pragma: no cover
    gym, spaces, _BASE = None, None, object

OBS_DIM = 5
ACT_DIM = 1


@dataclass(frozen=True)
class LaneKeepParams:
    v: float = 15.0               # 车速 m/s（54 km/h）
    wheelbase: float = 2.7        # 轴距 L, m
    dt: float = 0.1               # 决策周期 s
    horizon: int = 200            # 每个 episode 200 步 = 20 s（到时间是"截断"，不是终止）
    delta_max: float = 0.1        # 最大前轮转角 rad（约 5.7°）
    half_width: float = 1.5       # |e_y| 超过它算出车道（终止）
    kappa_max: float = 0.012      # 最大曲率 1/m（转弯半径 ≥ 83 m，稳态横向加速度 ≤ 2.7 m/s²）
    seg_len: tuple = (30, 70)     # 一段等曲率弯道的长度（步）
    ramp: int = 10                # 相邻两段之间曲率线性过渡的步数（近似缓和曲线）
    preview: int = 10             # 观测里给出 preview 步（1 s）之后的曲率
    init_ey: float = 0.5          # 初始横向误差 ~ U(-0.5, 0.5) m
    init_epsi: float = 0.05       # 初始航向误差 ~ U(-0.05, 0.05) rad
    s_y: float = 0.3              # 代价的尺度：e_y = 0.3 m 时这一项等于 1
    s_psi: float = 0.05
    s_da: float = 0.1
    w_psi: float = 0.3
    w_da: float = 0.3


def make_road(rng: np.random.Generator, p: LaneKeepParams, length: int) -> np.ndarray:
    """随机道路曲率序列 kappa[0..length-1]：分段等曲率 + 段间线性过渡。"""
    kappa = np.empty(length)
    i, k_prev = 0, 0.0
    while i < length:
        seg = int(rng.integers(p.seg_len[0], p.seg_len[1] + 1))
        k_new = float(rng.uniform(-p.kappa_max, p.kappa_max))
        r = min(p.ramp, seg)
        ramp = k_prev + (k_new - k_prev) * (np.arange(1, r + 1) / r)
        block = np.concatenate([ramp, np.full(seg - r, k_new)])
        kappa[i:i + seg] = block[: length - i]
        i += seg
        k_prev = k_new
    return kappa


# snippet-begin: lane-dynamics
def lane_step(ey: float, epsi: float, a: float, kappa: float, p: LaneKeepParams):
    """运动学自行车模型在 Frenet 坐标下推进一步。a ∈ [-1, 1] 是归一化转角。"""
    delta = a * p.delta_max
    ey2 = ey + p.dt * p.v * np.sin(epsi)
    epsi2 = epsi + p.dt * (p.v * np.tan(delta) / p.wheelbase - p.v * kappa)
    return ey2, epsi2


def lane_reward(ey: float, epsi: float, a: float, a_prev: float, p: LaneKeepParams) -> float:
    c = (ey / p.s_y) ** 2 + p.w_psi * (epsi / p.s_psi) ** 2 + p.w_da * ((a - a_prev) / p.s_da) ** 2
    return 1.0 / (1.0 + c)
# snippet-end: lane-dynamics


class LaneKeepEnv(_BASE):
    """gymnasium 风格的车道保持环境。reset(seed) / step(a) -> (obs, r, terminated, truncated, info)。

    horizon_override：评估时可以把单个 episode 拉长（例如测"实际折扣回报"时用 2 倍长度）。
    """

    metadata = {"render_modes": []}

    def __init__(self, params: Optional[LaneKeepParams] = None, horizon_override: Optional[int] = None):
        self.p = params or LaneKeepParams()
        self.horizon = int(horizon_override or self.p.horizon)
        if spaces is not None:
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self._rng = np.random.default_rng(0)
        self.road = np.zeros(self.horizon + self.p.preview + 1)
        self.t = 0
        self.ey = self.epsi = self.a_prev = 0.0

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        p = self.p
        k0 = self.road[self.t]
        k1 = self.road[self.t + p.preview]
        return np.array([self.ey, self.epsi / 0.1, self.a_prev, k0 / p.kappa_max, k1 / p.kappa_max],
                        dtype=np.float32)

    def reset(self, seed: Optional[int] = None, options=None, road: Optional[np.ndarray] = None,
              init: Optional[tuple] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        p = self.p
        n = self.horizon + p.preview + 1
        self.road = make_road(self._rng, p, n) if road is None else np.asarray(road, dtype=float)[:n]
        if init is None:
            self.ey = float(self._rng.uniform(-p.init_ey, p.init_ey))
            self.epsi = float(self._rng.uniform(-p.init_epsi, p.init_epsi))
        else:
            self.ey, self.epsi = float(init[0]), float(init[1])
        self.a_prev = 0.0
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        p = self.p
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        kappa = self.road[self.t]
        self.ey, self.epsi = lane_step(self.ey, self.epsi, a, kappa, p)
        r = lane_reward(self.ey, self.epsi, a, self.a_prev, p)
        self.a_prev = a
        self.t += 1
        terminated = abs(self.ey) > p.half_width
        if terminated:
            r = 0.0
        truncated = (not terminated) and self.t >= self.horizon
        info = {"ey": self.ey, "epsi": self.epsi, "kappa": kappa, "delta": a * p.delta_max,
                "offroad": terminated}
        return self._obs(), float(r), bool(terminated), bool(truncated), info


# ----------------------------------------------------------------------
# LQR 基线（classic-pnc 第 14 课）：线性化误差模型 + 曲率前馈
# ----------------------------------------------------------------------
def solve_dare(A, B, Q, R, iters: int = 5000, tol: float = 1e-12):
    """离散代数 Riccati 方程的迭代解 P，以及反馈增益 K（u = -K x）。"""
    P = Q.copy()
    for _ in range(iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P_new = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(P_new - P)) < tol:
            P = P_new
            break
        P = P_new
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return P, K


# snippet-begin: lqr
def lqr_policy(p: Optional[LaneKeepParams] = None, r_weight: float = 3.0):
    """返回 policy(obs) -> a。状态 x = [e_y, e_psi]，输入 u = 转角 delta（rad）。

    线性化：e_y' = v e_psi，e_psi' = (v/L) delta - v kappa。状态权重 Q 取自奖励里 e_y、e_psi 的二次项；
    奖励罚的是转角变化 Δa，标准 LQR 罚不了它，所以改罚转角本身，R = r_weight/delta_max² 是手调的
    （在 20 条评估道路上 r_weight 取 1~10 回报几乎不变，3 左右最高）。
    曲率用前馈 delta_ff = arctan(L kappa) 抵消（稳态时 e_psi' = 0）。
    """
    p = p or LaneKeepParams()
    A = np.array([[1.0, p.v * p.dt], [0.0, 1.0]])
    B = np.array([[0.0], [p.v * p.dt / p.wheelbase]])
    Q = np.diag([1.0 / p.s_y ** 2, p.w_psi / p.s_psi ** 2])
    R = np.array([[r_weight / p.delta_max ** 2]])
    _, K = solve_dare(A, B, Q, R)

    def policy(obs):
        ey, epsi = float(obs[0]), float(obs[1]) * 0.1
        kappa = float(obs[3]) * p.kappa_max
        delta = float(-(K @ np.array([ey, epsi]))[0]) + np.arctan(p.wheelbase * kappa)
        return np.array([np.clip(delta / p.delta_max, -1.0, 1.0)])

    policy.K = K
    return policy
# snippet-end: lqr


def eval_roads(n: int, seed: int, p: Optional[LaneKeepParams] = None, length: Optional[int] = None):
    """固定的评估道路 + 初始误差（所有算法用同一组，公平比较）。"""
    p = p or LaneKeepParams()
    rng = np.random.default_rng(seed)
    L = (length or p.horizon) + p.preview + 1
    out = []
    for _ in range(n):
        road = make_road(rng, p, L)
        init = (float(rng.uniform(-p.init_ey, p.init_ey)), float(rng.uniform(-p.init_epsi, p.init_epsi)))
        out.append((road, init))
    return out


def rollout(policy, road, init, p: Optional[LaneKeepParams] = None, horizon: Optional[int] = None):
    """在给定道路上跑一个 episode，返回逐步记录（字典，numpy 数组）。"""
    p = p or LaneKeepParams()
    env = LaneKeepEnv(p, horizon_override=horizon)
    obs, _ = env.reset(road=road, init=init)
    rec = {"t": [0.0], "ey": [env.ey], "epsi": [env.epsi], "delta": [0.0], "kappa": [road[0]], "r": []}
    done = False
    while not done:
        a = policy(obs)
        obs, r, term, trunc, info = env.step(a)
        rec["t"].append(env.t * p.dt)
        rec["ey"].append(info["ey"])
        rec["epsi"].append(info["epsi"])
        rec["delta"].append(info["delta"])
        rec["kappa"].append(road[min(env.t, len(road) - 1)])
        rec["r"].append(r)
        done = term or trunc
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["offroad"] = bool(term)
    out["return"] = float(out["r"].sum())
    return out
