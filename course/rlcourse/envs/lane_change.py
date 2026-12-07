"""三车道换道决策环境（轻量版 highway-env，离散元动作）。

自车坐标系：自车 x = 0，其他车用相对纵向位置 dx 表示；每个决策步 dt = 0.5 s。
动作（与 highway-env 的 DiscreteMetaAction 是同一组元动作，但编号顺序不同；highway-env 是 0 左换道 1 保持 2 右换道 3 加速 4 减速，
    换算见 rlcourse/algos/driving.py 的 TO_HIGHWAY_ACTION）：0 保持  1 左换道  2 右换道  3 加速  4 减速
    车道编号 0（最左）~ n_lanes-1（最右）；越界的换道动作视为"保持"。
    加速 / 减速：目标速度 ±speed_step，速度限制在 [v_min, v_max]。
观测（float32，shape=(4*n_lanes + n_lanes + 1,)）：
    对每条车道：[前车距离/100, 前车相对速度/10, 后车距离/100, 后车相对速度/10]（没有车时距离取 1、相对速度取 0）
    自车车道 one-hot，自车速度 (v - v_min)/(v_max - v_min)
奖励：
    r = w_speed * (v - v_min)/(v_max - v_min)  -  w_lane * [本步换道]  ;  碰撞：collision_reward 并终止
    碰撞判定：同车道 |dx| < car_length。其他车做简单跟驰（离前车太近就降到前车速度，自车也算前车）。
"""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

KEEP, LEFT, RIGHT, FASTER, SLOWER = range(5)
ACTION_NAMES = ["保持", "左换道", "右换道", "加速", "减速"]


class LaneChangeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_lanes: int = 3, n_cars: int = 12, dt: float = 0.5, horizon: int = 80,
                 v_min: float = 20.0, v_max: float = 30.0, speed_step: float = 2.5,
                 traffic_speed=(18.0, 26.0), car_length: float = 5.0,
                 w_speed: float = 0.4, w_lane: float = 0.05, collision_reward: float = -5.0):
        super().__init__()
        self.n_lanes, self.n_cars, self.dt, self.horizon = n_lanes, n_cars, dt, horizon
        self.v_min, self.v_max, self.speed_step = v_min, v_max, speed_step
        self.traffic_speed, self.car_length = traffic_speed, car_length
        self.w_speed, self.w_lane, self.collision_reward = w_speed, w_lane, collision_reward
        self.action_space = spaces.Discrete(5)
        dim = 4 * n_lanes + n_lanes + 1
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(dim,), dtype=np.float32)
        self.cars = np.zeros((0, 3))

    # -- 交通 -------------------------------------------------------------
    def _spawn(self, rng, n):
        cars = []
        tries = 0
        while len(cars) < n and tries < 1000:
            tries += 1
            lane = int(rng.integers(self.n_lanes))
            dx = float(rng.uniform(-60.0, 160.0))
            if lane == self.lane and abs(dx) < 25.0:
                continue
            if any(c[0] == lane and abs(c[1] - dx) < 15.0 for c in cars):
                continue
            cars.append([lane, dx, float(rng.uniform(*self.traffic_speed))])
        return np.array(cars, dtype=float).reshape(-1, 3)

    def _neighbors(self, lane):
        """返回 (前车 dx, 前车 v, 后车 dx, 后车 v)；没有时为 None。"""
        m = self.cars[:, 0] == lane
        dxs, vs = self.cars[m, 1], self.cars[m, 2]
        front = [(d, v) for d, v in zip(dxs, vs) if d >= 0]
        rear = [(d, v) for d, v in zip(dxs, vs) if d < 0]
        f = min(front, key=lambda x: x[0]) if front else None
        r = max(rear, key=lambda x: x[0]) if rear else None
        return f, r

    def _obs(self):
        feats = []
        for lane in range(self.n_lanes):
            f, r = self._neighbors(lane)
            feats += [min(f[0], 100.0) / 100.0, (f[1] - self.v) / 10.0] if f else [1.0, 0.0]
            feats += [min(-r[0], 100.0) / 100.0, (r[1] - self.v) / 10.0] if r else [1.0, 0.0]
        onehot = [1.0 if i == self.lane else 0.0 for i in range(self.n_lanes)]
        speed = [(self.v - self.v_min) / (self.v_max - self.v_min)]
        return np.array(feats + onehot + speed, dtype=np.float32)

    # -- gymnasium API ----------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.lane = int(self.np_random.integers(self.n_lanes))
        self.v = float(self.np_random.uniform(self.v_min, self.v_min + 5.0))
        self.target_v = self.v
        self.cars = self._spawn(self.np_random, self.n_cars)
        self.t = 0
        return self._obs(), {"lane": self.lane, "v": self.v}

    def step(self, action):
        action = int(action)
        changed = False
        if action == LEFT and self.lane > 0:
            self.lane -= 1
            changed = True
        elif action == RIGHT and self.lane < self.n_lanes - 1:
            self.lane += 1
            changed = True
        elif action == FASTER:
            self.target_v = min(self.v_max, self.target_v + self.speed_step)
        elif action == SLOWER:
            self.target_v = max(self.v_min, self.target_v - self.speed_step)
        # 自车速度一阶跟踪目标速度（加速度上限 3 m/s²）
        dv = np.clip(self.target_v - self.v, -3.0 * self.dt, 3.0 * self.dt)
        v_old = self.v
        self.v = float(self.v + dv)
        ego_move = 0.5 * (v_old + self.v) * self.dt

        # 其他车：跟驰（太近就降到前车速度），然后相对自车移动
        order = np.argsort(-self.cars[:, 1])
        for i in order:
            lane, dx, v = self.cars[i]
            ahead = [(c[1], c[2]) for c in self.cars if c[0] == lane and c[1] > dx]
            if lane == self.lane and dx < 0:
                ahead.append((0.0, self.v))
            if ahead:
                d_lead, v_lead = min(ahead, key=lambda x: x[0])
                if d_lead - dx < 20.0:
                    v = min(v, v_lead)
            self.cars[i, 2] = v
            self.cars[i, 1] = dx + v * self.dt - ego_move
        # 太远的车回收到另一端（保持交通密度）
        for i in range(len(self.cars)):
            if self.cars[i, 1] < -80.0 or self.cars[i, 1] > 200.0:
                lane = int(self.np_random.integers(self.n_lanes))
                ahead = self.cars[i, 1] < -80.0
                dx = float(self.np_random.uniform(140.0, 190.0)) if ahead else float(self.np_random.uniform(-70.0, -50.0))
                if all(not (c[0] == lane and abs(c[1] - dx) < 15.0) for c in self.cars):
                    self.cars[i] = [lane, dx, float(self.np_random.uniform(*self.traffic_speed))]

        self.t += 1
        same = self.cars[:, 0] == self.lane
        collision = bool(np.any(np.abs(self.cars[same, 1]) < self.car_length))
        reward = self.w_speed * (self.v - self.v_min) / (self.v_max - self.v_min) - self.w_lane * float(changed)
        if collision:
            reward = self.collision_reward
        truncated = (not collision) and self.t >= self.horizon
        info = {"lane": self.lane, "v": self.v, "collision": collision, "lane_changed": changed}
        return self._obs(), float(reward), collision, bool(truncated), info
