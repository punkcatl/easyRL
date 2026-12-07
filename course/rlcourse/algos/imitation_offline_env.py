"""第 16 课：车道保持小环境 + LQR 专家（模仿学习与离线 RL 的"数据来源"）。

车以恒定车速 v 沿一条随机弯道行驶，每 dt 秒给一次前轮转角。状态是相对车道中心线的误差
（与 classic-pnc 第 14 课 LQR 横向控制的误差模型相同）：

    e_y    横向误差（m，车在中心线左侧为正）
    e_psi  航向误差（rad，车头相对道路切线的夹角）
    kappa  道路曲率（1/m，左弯为正）

运动学自行车模型（Frenet 坐标，欧拉离散）：

    e_y'   = v sin(e_psi)
    e_psi' = v tan(delta) / L - v kappa

动作 a ∈ [-1, 1]（归一化转角），前轮转角 delta = a · delta_max。
奖励 r = 1 - (w_y e_y² + w_psi e_psi² + w_a a²)；|e_y| > half_width 视为驶出车道：终止，奖励 -offroad_penalty。
所以每步奖励 ≤ 1，折扣回报 ≤ 1/(1-γ)——离线 RL 一节用这个上限判断 Q 值是否"过估计"。

专家 = 曲率前馈 + LQR 反馈（离散 Riccati 方程求增益），再限幅到 [-1, 1]，就是 classic-pnc 风格的经典控制器。
专家看的是真实状态（e_y, e_psi, kappa）；模仿学习的学生看的是"摄像头"：车前方车道线的鸟瞰栅格图
（lane_raster），就像端到端驾驶网络看到的图像，学生必须自己从图里读出"偏了多少"。
环境是向量化的（numpy 一次推进 n 条道路），模仿学习和离线 RL 都直接用这里的函数。

建议提升到 rlcourse/envs（集成阶段）：与第 12 课的 ppo_lane_keeping 合并成一个通用的车道保持环境。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

OBS_DIM = 3


@dataclass(frozen=True)
class LaneParams:
    v: float = 10.0            # 车速 m/s
    wheelbase: float = 2.7     # 轴距 L, m
    dt: float = 0.1            # 控制周期 s
    horizon: int = 150         # 每个 episode 最多 150 步 = 15 s（到时间是截断，不是终止）
    delta_max: float = 0.3     # 最大前轮转角 rad
    half_width: float = 1.2    # |e_y| 超过它算驶出车道（车道半宽 1.75 m 减去半个车宽）
    lane_half: float = 1.75    # 车道线到中心线的距离 m（画"摄像头"图用）
    kappa_max: float = 0.025   # 最大曲率 1/m（转弯半径 ≥ 40 m）
    seg_len: tuple = (25, 60)  # 一段等曲率弯道的长度（步）
    ramp: int = 5              # 相邻两段之间曲率线性过渡的步数（近似缓和曲线）
    init_ey: float = 0.1       # 初始横向误差 ~ U(-0.1, 0.1) m
    init_epsi: float = 0.02    # 初始航向误差 ~ U(-0.02, 0.02) rad
    w_y: float = 0.5
    w_psi: float = 2.0
    w_a: float = 0.1
    offroad_penalty: float = 5.0
    # LQR 专家的权重（状态 [e_y, e_psi]，输入 = 反馈转角 rad）
    q_y: float = 1.0
    q_psi: float = 1.0
    r_u: float = 4.0


def make_roads(rng: np.random.Generator, n: int, p: LaneParams = LaneParams()) -> np.ndarray:
    """随机生成 n 条道路的曲率序列，形状 (n, horizon+1)：分段等曲率，段与段之间线性过渡。"""
    T = p.horizon + 1
    out = np.empty((n, T))
    for k in range(n):
        i, k_prev = 0, float(rng.uniform(-p.kappa_max, p.kappa_max))
        while i < T:
            seg = int(rng.integers(p.seg_len[0], p.seg_len[1] + 1))
            k_new = float(rng.uniform(-p.kappa_max, p.kappa_max))
            ramp = np.minimum(np.arange(1, seg + 1) / max(p.ramp, 1), 1.0)
            block = k_prev + (k_new - k_prev) * ramp
            out[k, i:i + seg] = block[: T - i]
            i += seg
            k_prev = k_new
    return out


def init_states(rng: np.random.Generator, n: int, p: LaneParams = LaneParams()):
    ey = rng.uniform(-p.init_ey, p.init_ey, n)
    epsi = rng.uniform(-p.init_epsi, p.init_epsi, n)
    return ey, epsi


def observe(ey, epsi, kappa, p: LaneParams = LaneParams()) -> np.ndarray:
    """低维观测 = [e_y / 1 m, e_psi / 0.1 rad, kappa / kappa_max]，都缩放到 1 左右。"""
    return np.stack([ey, epsi / 0.1, kappa / p.kappa_max], axis=-1).astype(np.float32)


def obs_to_state(obs: np.ndarray, p: LaneParams = LaneParams()):
    obs = np.asarray(obs, dtype=np.float64)
    return obs[..., 0], obs[..., 1] * 0.1, obs[..., 2] * p.kappa_max


# snippet-begin: raster
RASTER_X = np.arange(2.0, 26.0, 2.0)          # 前方 2, 4, …, 24 m：12 行
RASTER_Y = np.arange(-3.0, 3.0001, 0.25)      # 横向 -3 … 3 m，每格 0.25 m：25 列
RASTER_DIM = len(RASTER_X) * len(RASTER_Y)    # 300 维


def lane_raster(obs: np.ndarray, p: LaneParams = LaneParams(), blur: float = 0.15) -> np.ndarray:
    """"摄像头"：车辆坐标系下前方两条车道线的鸟瞰栅格图，形状 (n, 12×25)。

    车道线在车辆坐标系里的横向位置（小角度近似，前方按当前曲率外推）：
        y_line(x) = ±lane_half - e_y - x·tan(e_psi) + κ x² / 2
    每个格子的亮度 = exp(-½ ((格子横坐标 - y_line) / blur)²)，两条线相加。
    """
    ey, epsi, kappa = obs_to_state(np.atleast_2d(obs), p)
    x = RASTER_X[None, :, None]
    base = -ey[:, None, None] - x * np.tan(epsi)[:, None, None] + 0.5 * kappa[:, None, None] * x ** 2
    img = np.zeros((len(ey), len(RASTER_X), len(RASTER_Y)))
    for side in (-1.0, 1.0):
        yl = side * p.lane_half + base
        img += np.exp(-0.5 * ((RASTER_Y[None, None, :] - yl) / blur) ** 2)
    return img.reshape(len(ey), -1).astype(np.float32)
# snippet-end: raster


# snippet-begin: dynamics
def lane_step(ey, epsi, a, kappa, p: LaneParams = LaneParams()):
    """运动学自行车模型在 Frenet 坐标下推进一步，返回 (ey', epsi', r, offroad)。对数组逐元素。"""
    a = np.clip(a, -1.0, 1.0)
    delta = a * p.delta_max
    r = 1.0 - (p.w_y * ey ** 2 + p.w_psi * epsi ** 2 + p.w_a * a ** 2)
    ey2 = ey + p.dt * p.v * np.sin(epsi)
    epsi2 = epsi + p.dt * (p.v * np.tan(delta) / p.wheelbase - p.v * kappa)
    off = np.abs(ey2) > p.half_width
    r = np.where(off, -p.offroad_penalty, r)
    return ey2, epsi2, r, off
# snippet-end: dynamics


# snippet-begin: expert
def lqr_gain(p: LaneParams = LaneParams()) -> np.ndarray:
    """线性化误差模型 x=[e_y, e_psi]，u = 反馈转角：x' = A x + B u，离散 LQR 求 K（u = -K x）。"""
    from scipy.linalg import solve_discrete_are

    A = np.array([[1.0, p.dt * p.v], [0.0, 1.0]])
    B = np.array([[0.0], [p.dt * p.v / p.wheelbase]])
    Q = np.diag([p.q_y, p.q_psi])
    R = np.array([[p.r_u]])
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).ravel()      # (2,)


class LQRExpert:
    """专家：曲率前馈 atan(L κ) + LQR 反馈 -K x，限幅到 [-1, 1]（归一化转角）。

    输入低维观测（可以是一批），输出归一化转角 a。这就是 classic-pnc 第 14 课的 LQR 横向控制器。
    """

    def __init__(self, p: LaneParams = LaneParams()):
        self.p = p
        self.K = lqr_gain(p)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        ey, epsi, kappa = obs_to_state(obs, self.p)
        delta = np.arctan(self.p.wheelbase * kappa) - (self.K[0] * ey + self.K[1] * epsi)
        return np.clip(delta / self.p.delta_max, -1.0, 1.0)
# snippet-end: expert


def rollout(policy: Callable[[np.ndarray], np.ndarray], roads: np.ndarray, ey0, epsi0,
            p: LaneParams = LaneParams(), noise: float = 0.0, rng: Optional[np.random.Generator] = None,
            label_fn: Optional[Callable] = None, gamma: float = 0.95) -> dict:
    """在 n 条道路上并行跑完一个 episode。

    policy(obs_batch) -> a_batch；noise > 0 时实际执行 a + N(0, noise²)（"带扰动的示范"）。
    label_fn 给出时，同时记录 label_fn(obs)（例如专家在学生走到的状态上给的标签：DAgger）。
    返回：
      ey (n, T+1)       横向误差轨迹；驶出车道那一刻记为边界值 ±half_width，之后一直停在边界
      alive (n, T+1)    该时刻是否还在路上
      obs/act/rew/obs2/term/label/t：所有"在路上"的步拼成的扁平数组（用于训练）
      ret (n,)          每条道路的折扣回报；ret_sum (n,) 未折扣回报；offroad (n,) 是否驶出
    """
    n, T = roads.shape[0], p.horizon
    ey, epsi = np.array(ey0, dtype=float).copy(), np.array(epsi0, dtype=float).copy()
    alive = np.ones(n, dtype=bool)
    ey_tr = np.zeros((n, T + 1))
    alive_tr = np.zeros((n, T + 1), dtype=bool)
    ey_tr[:, 0] = ey
    alive_tr[:, 0] = True
    ret = np.zeros(n)
    ret_sum = np.zeros(n)
    rec = {k: [] for k in ("obs", "act", "rew", "obs2", "term", "label", "t")}
    for t in range(T):
        obs = observe(ey, epsi, roads[:, t], p)
        a = np.asarray(policy(obs), dtype=float).reshape(n)
        if noise > 0:
            a = a + noise * rng.standard_normal(n)
        a = np.clip(a, -1.0, 1.0)
        ey2, epsi2, r, off = lane_step(ey, epsi, a, roads[:, t], p)
        obs2 = observe(ey2, epsi2, roads[:, t + 1], p)
        idx = np.flatnonzero(alive)
        rec["obs"].append(obs[idx])
        rec["act"].append(a[idx])
        rec["rew"].append(r[idx])
        rec["obs2"].append(obs2[idx])
        rec["term"].append(off[idx])
        rec["t"].append(np.full(len(idx), t))
        if label_fn is not None:
            rec["label"].append(np.asarray(label_fn(obs[idx]), dtype=float).reshape(-1))
        ret[idx] += (gamma ** t) * r[idx]
        ret_sum[idx] += r[idx]
        newly_off = alive & off
        alive = alive & ~off
        ey_tr[:, t + 1] = np.where(alive, ey2, np.where(newly_off, np.sign(ey2) * p.half_width, ey_tr[:, t]))
        ey, epsi = np.where(alive, ey2, ey), np.where(alive, epsi2, epsi)
        alive_tr[:, t + 1] = alive
        if not alive.any():
            ey_tr[:, t + 2:] = ey_tr[:, t + 1:t + 2]
            break
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rec.items()}
    out.update(ey=ey_tr, alive=alive_tr, ret=ret, ret_sum=ret_sum, offroad=~alive)
    return out


def eval_set(n: int = 24, seed: int = 777, p: LaneParams = LaneParams()):
    """固定的评估道路与初始状态（所有方法用同一组，公平比较）。"""
    rng = np.random.default_rng(seed)
    roads = make_roads(rng, n, p)
    ey0, epsi0 = init_states(rng, n, p)
    return roads, ey0, epsi0
