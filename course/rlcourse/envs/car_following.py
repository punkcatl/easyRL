"""跟车环境（纵向 ACC）：自车跟随一辆随机加减速的前车。与 classic-pnc 的 PID / MPC 跟车课是同一个问题。

状态（观测，均已归一化，float32，shape=(4,)）：
    [gap / 50,  v_ego / 30,  (v_lead - v_ego) / 10,  a_prev / 3]
动作：自车加速度 a ∈ [a_min, a_max]（m/s²）。
    连续版：Box(shape=(1,))，取值直接是 m/s²（15、17 课）；
    离散版：discrete_actions=[-3, -1, 0, 1, 2] 等，Discrete(n)（00、08 课）。
期望车距：gap_des = d0 + T_h * v_ego（恒定时距策略）。
每步奖励（越接近 0 越好）：
    r = -( w_gap * ((gap - gap_des)/gap_scale)²  +  w_dv * (Δv/5)²  +  w_acc * (a/3)²  +  w_jerk * (Δa/3)² )
碰撞（gap ≤ 0）：奖励 collision_penalty 并终止（terminated）；到达 horizon 步：截断（truncated）。

前车速度剖面：每隔 2~5 s 换一个目标加速度 ∈ [-2, 1.5]，以 hard_brake_prob 的概率改为 -5 急刹。
"""
from __future__ import annotations

from typing import Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def acc_baseline(gap: float, v_ego: float, v_lead: float, d0: float = 5.0, t_h: float = 1.5,
                 kp: float = 0.25, kv: float = 0.6, a_min: float = -5.0, a_max: float = 2.0) -> float:
    """经典 ACC 线性反馈：a = kp (gap - gap_des) + kv (v_lead - v_ego)，限幅。用作 RL 的对照基线。"""
    a = kp * (gap - (d0 + t_h * v_ego)) + kv * (v_lead - v_ego)
    return float(np.clip(a, a_min, a_max))


class CarFollowingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dt: float = 0.1, horizon: int = 300, a_min: float = -5.0, a_max: float = 2.0,
                 d0: float = 5.0, t_headway: float = 1.5, v_max: float = 30.0,
                 w_gap: float = 1.0, w_dv: float = 0.5, w_acc: float = 0.1, w_jerk: float = 0.1,
                 gap_scale: float = 10.0, collision_penalty: float = -100.0,
                 hard_brake_prob: float = 0.1, discrete_actions: Optional[Sequence[float]] = None):
        super().__init__()
        self.dt, self.horizon = dt, horizon
        self.a_min, self.a_max = a_min, a_max
        self.d0, self.t_headway, self.v_max = d0, t_headway, v_max
        self.w_gap, self.w_dv, self.w_acc, self.w_jerk = w_gap, w_dv, w_acc, w_jerk
        self.gap_scale, self.collision_penalty = gap_scale, collision_penalty
        self.hard_brake_prob = hard_brake_prob
        self.discrete_actions = None if discrete_actions is None else np.asarray(discrete_actions, dtype=float)
        if self.discrete_actions is None:
            self.action_space = spaces.Box(np.float32(a_min), np.float32(a_max), shape=(1,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(len(self.discrete_actions))
        high = np.array([10.0, 2.0, 5.0, 2.0], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self._reset_state(np.random.default_rng(0))

    # -- 内部 -------------------------------------------------------------
    def _reset_state(self, rng):
        self.v_lead = float(rng.uniform(10.0, 20.0))
        self.v_ego = float(np.clip(self.v_lead + rng.uniform(-2.0, 2.0), 0.0, self.v_max))
        self.gap = float(self.d0 + self.t_headway * self.v_ego + rng.uniform(-5.0, 5.0))
        self.a_prev = 0.0
        self.a_lead = 0.0
        self.t = 0
        self._next_switch = 0

    def _lead_accel(self):
        if self.t >= self._next_switch:
            if self.np_random.random() < self.hard_brake_prob:
                self.a_lead = -5.0
                self._next_switch = self.t + int(round(self.np_random.uniform(1.0, 2.0) / self.dt))
            else:
                self.a_lead = float(self.np_random.uniform(-2.0, 1.5))
                self._next_switch = self.t + int(round(self.np_random.uniform(2.0, 5.0) / self.dt))
        return self.a_lead

    def gap_desired(self, v_ego: Optional[float] = None) -> float:
        return self.d0 + self.t_headway * (self.v_ego if v_ego is None else v_ego)

    def _obs(self):
        return np.array([self.gap / 50.0, self.v_ego / 30.0, (self.v_lead - self.v_ego) / 10.0,
                         self.a_prev / 3.0], dtype=np.float32)

    def _info(self):
        return {"gap": self.gap, "v_ego": self.v_ego, "v_lead": self.v_lead, "a_prev": self.a_prev,
                "gap_des": self.gap_desired(), "t": self.t * self.dt}

    def to_accel(self, action) -> float:
        if self.discrete_actions is not None:
            return float(self.discrete_actions[int(action)])
        return float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], self.a_min, self.a_max))

    # -- gymnasium API ----------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._reset_state(self.np_random)
        return self._obs(), self._info()

    def step(self, action):
        a = self.to_accel(action)
        a_lead = self._lead_accel()
        dt = self.dt
        # 前车：速度非负
        v_lead_new = float(np.clip(self.v_lead + a_lead * dt, 0.0, self.v_max))
        # 自车：速度非负（不会倒车）
        v_ego_new = float(np.clip(self.v_ego + a * dt, 0.0, self.v_max))
        self.gap += 0.5 * ((v_lead_new + self.v_lead) - (v_ego_new + self.v_ego)) * dt
        self.v_lead, self.v_ego = v_lead_new, v_ego_new
        jerk = a - self.a_prev
        self.a_prev = a
        self.t += 1

        dv = self.v_lead - self.v_ego
        e_gap = (self.gap - self.gap_desired()) / self.gap_scale
        cost = (self.w_gap * e_gap ** 2 + self.w_dv * (dv / 5.0) ** 2
                + self.w_acc * (a / 3.0) ** 2 + self.w_jerk * (jerk / 3.0) ** 2)
        reward = -float(cost)
        terminated = self.gap <= 0.0
        if terminated:
            reward += self.collision_penalty
        truncated = (not terminated) and self.t >= self.horizon
        info = self._info()
        info["cost_terms"] = {"gap": self.w_gap * e_gap ** 2, "dv": self.w_dv * (dv / 5.0) ** 2,
                              "acc": self.w_acc * (a / 3.0) ** 2, "jerk": self.w_jerk * (jerk / 3.0) ** 2}
        info["collision"] = bool(terminated)
        return self._obs(), reward, bool(terminated), bool(truncated), info
