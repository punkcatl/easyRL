"""17 课：自动驾驶中的 RL（综合项目）——奖励设计、安全层、RL + MPC 混合。

本模块分三部分（snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取）：

A. 换道决策（离散元动作，DQN）
    DrivingLaneEnv   在 rlcourse.envs.LaneChangeEnv 上换成可配置的多目标奖励（速度/碰撞/换道/舒适/每步偏置），
                     info 里给出加速度、jerk、各奖励分量；可选域随机化（每个 episode 随机交通参数）
    RewardWeights    奖励权重
    rule_lane_policy 规则司机（IDM/MOBIL 风格的"前车慢、旁边空就超车"）
    shield_action    安全层：基于 TTC 与最小间距的动作后校验（不安全就换成次优的安全动作）
    train_lane_dqn   在 DrivingLaneEnv 上训练 DQN（复用第 08 课的 DQNAgent），返回学习曲线与网络参数
    evaluate_lane    在固定场景上评估任一策略（可叠加安全层）：碰撞率、平均速度、jerk、换道频率

B. 跟车的 RL + MPC 混合（连续加速度，SAC）
    LinearMPC        跟车线性 MPC（误差模型 + 二次代价，无约束解析解 + 限幅；见 classic-pnc 第 17 课）
    HybridCarEnv     把 CarFollowingEnv 包成三种"RL 动作接口"：pure（直接出加速度）、residual（叠加在 MPC 上）、
                     weights（RL 输出 MPC 的代价权重）；并支持执行器滞后/增益失配等"实车差异"与域随机化
    train_hybrid_sac 用第 14 课的 SACAgent 在 HybridCarEnv 上训练

C. highway-env 对照
    HighwayFeatures  把 highway-env（highway-fast-v0）的场景转换成与 DrivingLaneEnv 相同的 16 维观测，
                     这样在轻量环境里训练好的策略可以"零样本"放进 highway-env 评估（一个小型的 sim-to-sim 鸿沟实验）
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from rlcourse.common import make_rng, set_global_seed
from rlcourse.common.replay import ReplayBuffer
from rlcourse.envs import CarFollowingEnv, LaneChangeEnv, acc_baseline
from rlcourse.envs.lane_change import FASTER, KEEP, LEFT, RIGHT, SLOWER

ACTION_NAMES = ["保持", "左换道", "右换道", "加速", "减速"]
CAR_LEN = 5.0

# =============================================================================
# A. 换道决策
# =============================================================================


# snippet-begin: reward
@dataclass(frozen=True)
class RewardWeights:
    """多目标奖励的权重。每步奖励

        r = w_speed · v̂  +  offset  −  w_lane · [本步换道]  −  w_comfort · (jerk / 10)²
        碰撞那一步：r = −w_collision，并终止 episode

    其中 v̂ = (v − v_min)/(v_max − v_min) ∈ [0, 1] 是归一化车速。
    offset = −w_speed 时，速度项变成"没开到最高速的惩罚" ∈ [−w_speed, 0]（负向奖励，见奖励黑客实验）。
    """
    speed: float = 1.0          # 速度（效率）
    collision: float = 5.0      # 碰撞惩罚
    lane_change: float = 0.1    # 换道惩罚（负数 = 奖励换道）
    comfort: float = 0.0        # 纵向 jerk 惩罚
    offset: float = 0.0         # 每步常数偏置（存活奖励 > 0，负向奖励 < 0）


def lane_reward(w: RewardWeights, v_hat: float, changed: bool, jerk: float, collision: bool):
    """返回 (总奖励, 各分量 dict)。各分量之和 = 总奖励（碰撞步只有碰撞分量）。"""
    if collision:
        return -w.collision, {"speed": 0.0, "offset": 0.0, "lane": 0.0, "comfort": 0.0,
                              "collision": -w.collision}
    parts = {"speed": w.speed * v_hat, "offset": w.offset,
             "lane": -w.lane_change * float(changed),
             "comfort": -w.comfort * (jerk / 10.0) ** 2, "collision": 0.0}
    return float(sum(parts.values())), parts
# snippet-end: reward


# snippet-begin: theory
def survival_value(r_bar: float, gamma: float, T: int) -> float:
    """以后 T 步每步都拿 r_bar（不撞车开到底）的折扣回报：r̄ (1 − γ^T) / (1 − γ)。"""
    return float(r_bar * (1.0 - gamma ** T) / (1.0 - gamma))


def crash_is_better(r_bar: float, w_collision: float, gamma: float, T: int) -> bool:
    """"现在撞车"（拿 −w_collision 后终止）是否比"一直安全开到底"回报更高。"""
    return -w_collision > survival_value(r_bar, gamma, T)


def min_safe_ttc(closing: float, a_brake: float, t_react: float) -> float:
    """追近速度 closing 下，反应 t_react 秒后以 a_brake 制动刚好不撞所需的 TTC：t_react + closing / (2 a_brake)。"""
    return float(t_react + closing / (2.0 * a_brake))
# snippet-end: theory


@dataclass(frozen=True)
class LaneEnvParams:
    """换道环境参数（自车最低速 15 m/s，能跟在慢车后面；交通车 18~26 m/s）。"""
    n_lanes: int = 3
    n_cars: int = 12
    horizon: int = 80                     # 决策步，dt = 0.5 s → 40 s
    v_min: float = 15.0
    v_max: float = 30.0
    traffic_speed: Tuple[float, float] = (18.0, 26.0)
    a_acc: float = 2.0                    # 加速动作的加速度 m/s²
    a_brake: float = 6.0                  # 减速动作的减速度 m/s²
    randomize: bool = False               # 域随机化：每个 episode 随机车流密度与速度


class DrivingLaneEnv(LaneChangeEnv):
    """换道环境 + 可配置奖励 + 舒适度量（加速度、jerk）。

    观测、动作编号、交通流与 LaneChangeEnv 相同；纵向元动作改成"以当前车速为基准"（见 step），
    使观测成为马尔可夫的（LaneChangeEnv 的目标车速不在观测里）。
    """

    def __init__(self, weights: RewardWeights = RewardWeights(), params: LaneEnvParams = LaneEnvParams()):
        super().__init__(n_lanes=params.n_lanes, n_cars=params.n_cars, horizon=params.horizon,
                         v_min=params.v_min, v_max=params.v_max, traffic_speed=params.traffic_speed)
        self.weights, self.params = weights, params
        self.a_long = 0.0
        self._dr_rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        if self.params.randomize:
            if seed is not None:
                self._dr_rng = np.random.default_rng(seed + 7_777)
            r = self._dr_rng
            lo = float(r.uniform(14.0, 22.0))
            self.traffic_speed = (lo, lo + float(r.uniform(4.0, 12.0)))
            self.n_cars = int(r.integers(8, 19))
        obs, info = super().reset(seed=seed, options=options)
        self.a_long = 0.0
        info.update(a=0.0, jerk=0.0)
        return obs, info

    # snippet-begin: env-step
    def step(self, action):
        action = int(action)
        p, dt = self.params, self.dt
        changed = False
        if action == LEFT and self.lane > 0:
            self.lane, changed = self.lane - 1, True
        elif action == RIGHT and self.lane < self.n_lanes - 1:
            self.lane, changed = self.lane + 1, True
        # 纵向元动作（都以当前车速为基准，观测里有车速，所以是马尔可夫的）：
        #   加速：+a_acc（2 m/s²）；减速：−a_brake（6 m/s²，较强的制动）；其余动作：保持车速
        if action == FASTER:
            v_new = min(self.v + p.a_acc * dt, self.v_max)
        elif action == SLOWER:
            v_new = max(self.v - p.a_brake * dt, self.v_min)
        else:
            v_new = self.v
        a = (v_new - self.v) / dt
        ego_move = 0.5 * (self.v + v_new) * dt
        self.v = v_new
        self._move_traffic(ego_move)
        self.t += 1
        same = self.cars[:, 0] == self.lane
        collision = bool(np.any(np.abs(self.cars[same, 1]) < self.car_length))
        jerk = (a - self.a_long) / dt
        self.a_long = a
        v_hat = (self.v - self.v_min) / (self.v_max - self.v_min)
        r, parts = lane_reward(self.weights, v_hat, changed, jerk, collision)
        truncated = (not collision) and self.t >= self.horizon
        info = {"lane": self.lane, "v": self.v, "collision": collision, "lane_changed": changed,
                "a": a, "jerk": jerk, "parts": parts}
        return self._obs(), r, collision, bool(truncated), info
    # snippet-end: env-step

    def _move_traffic(self, ego_move: float):
        """其他车：与 LaneChangeEnv 相同的简单跟驰（离前车 < 20 m 就降到前车速度），再相对自车移动。"""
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
        for i in range(len(self.cars)):                     # 太远的车回收到另一端（保持交通密度）
            if self.cars[i, 1] < -80.0 or self.cars[i, 1] > 200.0:
                lane = int(self.np_random.integers(self.n_lanes))
                ahead = self.cars[i, 1] < -80.0
                dx = float(self.np_random.uniform(140.0, 190.0)) if ahead else float(self.np_random.uniform(-70.0, -50.0))
                if all(not (c[0] == lane and abs(c[1] - dx) < 15.0) for c in self.cars):
                    self.cars[i] = [lane, dx, float(self.np_random.uniform(*self.traffic_speed))]


def decode_obs(obs: np.ndarray, n_lanes: int = 3, v_min: float = 15.0, v_max: float = 30.0) -> dict:
    """把 16 维观测还原成物理量：每条车道前/后车的中心距离（m）与车速（m/s）、自车车道与车速。"""
    obs = np.asarray(obs, dtype=float)
    v = v_min + obs[4 * n_lanes + n_lanes] * (v_max - v_min)
    lane = int(np.argmax(obs[4 * n_lanes: 5 * n_lanes]))
    front, rear = [], []
    for l in range(n_lanes):
        fd, fdv, rd, rdv = obs[4 * l: 4 * l + 4]
        front.append((fd * 100.0, v + fdv * 10.0) if fd < 0.999 else (np.inf, v))
        rear.append((rd * 100.0, v + rdv * 10.0) if rd < 0.999 else (np.inf, v))
    return {"v": v, "lane": lane, "front": front, "rear": rear}


def _target(lane: int, action: int, n_lanes: int):
    if action == LEFT and lane > 0:
        return lane - 1
    if action == RIGHT and lane < n_lanes - 1:
        return lane + 1
    return lane


# snippet-begin: rule
def rule_lane_policy(obs: np.ndarray, n_lanes: int = 3, v_min: float = 15.0, v_max: float = 30.0,
                     t_gap: float = 1.2, ttc_keep: float = 4.0) -> int:
    """规则司机（IDM/MOBIL 风格，见 classic-pnc 第 39 课）：
    1. 前方空旷 → 加速到最高速；
    2. 前车慢且近 → 看旁边车道：前方更空、后车不会撞上来就换道（优先向左超车）；
    3. 换不了 → 跟车：间距小于"安全间距 = 5 m + 1.2 s × 车速"或 TTC < 4 s 时减速。
    """
    d = decode_obs(obs, n_lanes, v_min, v_max)
    v, lane = d["v"], d["lane"]
    f_dist, f_v = d["front"][lane]
    gap = f_dist - CAR_LEN
    safe_gap = 5.0 + t_gap * v
    closing = v - f_v
    ttc = gap / closing if closing > 1e-6 else np.inf
    if gap > 2.5 * safe_gap or (f_v >= v_max - 0.5 and ttc > 8.0):
        return FASTER if v < v_max - 0.1 else KEEP
    # 前方受阻：评估左右车道（MOBIL 的"激励 + 安全"两条准则的简化版）
    best, best_gain = None, 15.0
    for act in (LEFT, RIGHT):
        tl = _target(lane, act, n_lanes)
        if tl == lane:
            continue
        fd, fv = d["front"][tl]
        rd, rv = d["rear"][tl]
        rear_gap, front_gap = rd - CAR_LEN, fd - CAR_LEN
        rear_ttc = rear_gap / (rv - v) if rv - v > 1e-6 else np.inf
        safe = rear_gap > 8.0 and rear_ttc > 3.0 and front_gap > 0.6 * safe_gap
        gain = min(front_gap, 150.0) - min(gap, 150.0)
        if safe and gain > best_gain:
            best, best_gain = act, gain
    if best is not None:
        return best
    if gap < safe_gap or ttc < ttc_keep:
        return SLOWER
    return KEEP if gap < 1.5 * safe_gap else FASTER
# snippet-end: rule


# snippet-begin: shield
def action_risk(obs: np.ndarray, action: int, n_lanes: int = 3, v_min: float = 15.0, v_max: float = 30.0,
                dt: float = 0.5, a_acc: float = 2.0, a_brake: float = 6.0) -> Tuple[float, float]:
    """动作 action 执行后的风险：(最小 TTC [s], 最小间距 [m])。

    假设其他车匀速、自车速度按动作变化（加速 +2 m/s² × 0.5 s = +1 m/s，减速 −6 m/s² × 0.5 s = −3 m/s），
    检查目标车道的前车；如果换道，再检查目标车道的后车（后车撞上来也算）。
    """
    d = decode_obs(obs, n_lanes, v_min, v_max)
    v, lane = d["v"], d["lane"]
    dv = {FASTER: a_acc * dt, SLOWER: -a_brake * dt}.get(action, 0.0)
    v_new = float(np.clip(v + dv, v_min, v_max))
    tl = _target(lane, action, n_lanes)
    ttcs, gaps = [], []
    f_dist, f_v = d["front"][tl]
    gap = f_dist - CAR_LEN
    closing = v_new - f_v                                  # >0 表示自车在追前车
    gaps.append(gap)
    ttcs.append(gap / closing if closing > 1e-6 else np.inf)
    if tl != lane:
        r_dist, r_v = d["rear"][tl]
        gap_r = r_dist - CAR_LEN
        closing_r = r_v - v_new                            # >0 表示后车在追自车
        gaps.append(gap_r)
        ttcs.append(gap_r / closing_r if closing_r > 1e-6 else np.inf)
    return float(min(ttcs)), float(min(gaps))


def shield_action(obs: np.ndarray, ranked: Sequence[int], ttc_min: float, gap_min: float = 2.0,
                  **kw) -> Tuple[int, bool]:
    """安全层（动作后校验）：按策略的偏好顺序 ranked 逐个检查，返回第一个"TTC ≥ ttc_min 且间距 ≥ gap_min"的动作。

    全都不安全时，退而求其次：先排除"立刻重叠"（间距 < 0）的动作，再选 TTC 最大的。返回 (动作, 是否改写了策略的首选)。
    """
    risks = {a: action_risk(obs, a, **kw) for a in range(5)}
    for a in ranked:
        ttc, gap = risks[a]
        if ttc >= ttc_min and gap >= gap_min:
            return int(a), int(a) != int(ranked[0])
    best = max(range(5), key=lambda a: (risks[a][1] >= 0.0, min(risks[a][0], 1e6), risks[a][1]))
    return int(best), int(best) != int(ranked[0])
# snippet-end: shield


def rule_ranked(obs: np.ndarray, **kw) -> list:
    """规则司机的偏好顺序：首选 = rule_lane_policy，其余按"保持、减速、加速、左、右"。"""
    first = rule_lane_policy(obs, **kw)
    return [first] + [a for a in (KEEP, SLOWER, FASTER, LEFT, RIGHT) if a != first]


# -----------------------------------------------------------------------------
# DQN 训练（复用第 08 课的 DQNAgent）
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class LaneDQNConfig:
    total_steps: int = 15_000
    hidden: Tuple[int, ...] = (64, 64)
    lr: float = 1e-3
    gamma: float = 0.95
    batch_size: int = 64
    buffer_size: int = 20_000
    learning_starts: int = 1_000
    train_freq: int = 2
    target_period: int = 250
    eps_decay_steps: int = 8_000
    eps_end: float = 0.05
    eval_every: int = 1_500
    eval_episodes: int = 10
    loss: str = "mse"                 # 均方误差：碰撞的大惩罚要能产生大梯度（Huber 会把它截成 ±1）

    def dqn_config(self):
        from rlcourse.algos.dqn import DQNConfig
        return DQNConfig(hidden=self.hidden, lr=self.lr, gamma=self.gamma, batch_size=self.batch_size,
                         buffer_size=self.buffer_size, learning_starts=self.learning_starts,
                         train_freq=self.train_freq, target_period=self.target_period,
                         eps_decay_steps=self.eps_decay_steps, eps_end=self.eps_end, loss=self.loss,
                         total_steps=self.total_steps)


EVAL_SEED = 50_000          # 评估场景种子：EVAL_SEED, EVAL_SEED+1, …（所有策略共用同一组场景）


def q_policy_ranked(q_net) -> Callable[[np.ndarray], list]:
    """Q 网络 → 偏好顺序（Q 值从大到小）。"""
    import torch

    def ranked(obs):
        with torch.no_grad():
            q = q_net(torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0))[0].numpy()
        return list(np.argsort(-q))
    return ranked


# snippet-begin: evaluate
def evaluate_lane(ranked_fn: Callable[[np.ndarray], list], n_episodes: int = 30, seed0: int = EVAL_SEED,
                  shield_ttc: Optional[float] = None, params: LaneEnvParams = LaneEnvParams(),
                  weights: RewardWeights = RewardWeights(), record: int = 0) -> dict:
    """在 n_episodes 个固定场景上跑策略，统计评估指标。

    ranked_fn(obs) 返回动作的偏好顺序（首个 = 策略的选择）；shield_ttc 不为 None 时叠加安全层。
    指标：碰撞率、平均车速 [m/s]、纵向 jerk 的均方根 [m/s³]、每分钟换道次数、安全层改写比例、回报。
    record > 0 时记录前 record 个 episode 的轨迹（画鸟瞰回放）。
    """
    env = DrivingLaneEnv(weights, params)
    col, speed, jerk2, lanes, overrides, steps, rets, trajs = [], [], [], [], 0, 0, [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed0 + ep)
        done, ret, n_lane, ep_v, ep_j = False, 0.0, 0, [], []
        tr = {"t": [], "lane": [], "v": [], "cars": [], "act": [], "override": []} if ep < record else None
        x_ego = 0.0
        while not done:
            ranked = ranked_fn(obs)
            if shield_ttc is None:
                a, ov = int(ranked[0]), False
            else:
                a, ov = shield_action(obs, ranked, shield_ttc, n_lanes=params.n_lanes,
                                      v_min=params.v_min, v_max=params.v_max)
            if tr is not None:
                tr["t"].append(env.t * env.dt)
                tr["lane"].append(env.lane)
                tr["v"].append(env.v)
                tr["cars"].append(env.cars.copy())
                tr["act"].append(a)
                tr["override"].append(ov)
            obs, r, term, trunc, info = env.step(a)
            overrides += int(ov)
            steps += 1
            ret += r
            n_lane += int(info["lane_changed"])
            ep_v.append(info["v"])
            ep_j.append(info["jerk"])
            done = term or trunc
        if tr is not None:
            tr["t"].append(env.t * env.dt)
            tr["lane"].append(env.lane)
            tr["v"].append(env.v)
            tr["cars"].append(env.cars.copy())
            tr["collision"] = bool(info["collision"])
            trajs.append(tr)
        col.append(float(info["collision"]))
        speed.append(float(np.mean(ep_v)))
        jerk2.append(float(np.mean(np.square(ep_j[1:]))) if len(ep_j) > 1 else 0.0)
        lanes.append(n_lane / (len(ep_v) * env.dt / 60.0))
        rets.append(ret)
    out = {"collision": float(np.mean(col)), "speed": float(np.mean(speed)),
           "jerk_rms": float(np.sqrt(np.mean(jerk2))), "lane_per_min": float(np.mean(lanes)),
           "override": overrides / max(steps, 1), "return": float(np.mean(rets)),
           "collisions": np.asarray(col)}
    if record:
        out["trajs"] = trajs
    return out
# snippet-end: evaluate


def train_lane_dqn(weights: RewardWeights, seed: int, cfg: LaneDQNConfig = LaneDQNConfig(),
                   params: LaneEnvParams = LaneEnvParams()) -> dict:
    """在 DrivingLaneEnv（奖励 = weights）上训练 DQN。

    学习曲线每 eval_every 步记录一次：贪心策略在 eval_episodes 个固定场景上的回报、碰撞率、平均车速。
    返回值可 pickle：曲线 + Q 网络参数（numpy）+ 训练中碰撞次数。
    """
    import torch

    from rlcourse.algos.dqn import DQNAgent, make_eps_fn

    set_global_seed(seed)
    rng = make_rng(seed)
    dcfg = cfg.dqn_config()
    env = DrivingLaneEnv(weights, params)
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, 5, dcfg, rng)
    eps_fn = make_eps_fn(dcfg)
    buf = ReplayBuffer(cfg.buffer_size, obs_dim)
    log = {k: [] for k in ("step", "return", "collision", "speed")}
    obs, _ = env.reset(seed=seed)
    train_collisions, episodes = 0, 0
    t0 = time.time()
    for t in range(1, cfg.total_steps + 1):
        a = agent.act(obs, eps_fn(t))
        obs2, r, term, trunc, info = env.step(a)
        buf.add(obs, a, r, obs2, term)
        obs = obs2
        if term or trunc:
            train_collisions += int(info["collision"])
            episodes += 1
            obs, _ = env.reset()
        if t >= cfg.learning_starts and t % cfg.train_freq == 0:
            agent.update(buf.sample(cfg.batch_size, rng))
        if t % cfg.eval_every == 0:
            ev = evaluate_lane(q_policy_ranked(agent.q), cfg.eval_episodes, seed0=EVAL_SEED + 5_000,
                               params=params, weights=weights)
            log["step"].append(t)
            for k in ("return", "collision", "speed"):
                log[k].append(ev[k])
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["state"] = {k: v.detach().numpy().copy() for k, v in agent.q.state_dict().items()}
    out["train_collisions"] = train_collisions
    out["train_episodes"] = episodes
    out["seconds"] = time.time() - t0
    return out


def load_q_net(state: dict, hidden=(64, 64), obs_dim: int = 16):
    import torch

    from rlcourse.algos.dqn import make_q_net
    net = make_q_net(obs_dim, 5, hidden)
    net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    net.eval()
    return net


# =============================================================================
# B. 跟车：RL + MPC 混合（连续加速度）
# =============================================================================
CAR_DT = 0.2                 # 跟车决策周期 [s]（与第 08 课相同；环境默认 0.1 s（第 00、15 课），粗一点训练更快）
CAR_HORIZON = 150            # 30 s 一个 episode


# snippet-begin: mpc
class LinearMPC:
    """跟车线性 MPC（见 classic-pnc 第 17 课），状态 x = [e, Δv]：
        e  = gap − (d0 + h·v)          间距误差 [m]
        Δv = v_lead − v                相对速度 [m/s]
    预测模型（假设前车匀速、自车加速度 a 在一个周期内不变）：
        e⁺ = e + dt·Δv − (dt²/2 + h·dt)·a ，  Δv⁺ = Δv − dt·a
    代价（与环境奖励同一套权重，scale 相同）：
        J = Σ_{k=1..N} [ q_e (e_k/10)² + q_v (Δv_k/5)² ] + Σ_{k=0..N-1} [ r_a (a_k/3)² + r_j ((a_k − a_{k−1})/3)² ]
    无约束时 J 是 U = [a_0 … a_{N−1}] 的二次函数，最优解 U* = −H⁻¹ g 是 (e, Δv, a_prev) 的线性函数；
    只执行第一个 a_0，再限幅到 [a_min, a_max]（简化版：不显式处理约束）。
    """

    def __init__(self, dt: float = CAR_DT, N: int = 15, h: float = 1.5, d0: float = 5.0,
                 q_e: float = 1.0, q_v: float = 0.5, r_a: float = 0.1, r_j: float = 0.1,
                 a_min: float = -5.0, a_max: float = 2.0):
        self.dt, self.N, self.h, self.d0 = dt, N, h, d0
        self.a_min, self.a_max = a_min, a_max
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([-(0.5 * dt * dt + h * dt), -dt])
        # 堆叠预测：X = Sx x0 + Su U，X = [x_1; …; x_N]（2N 维）
        Sx = np.zeros((2 * N, 2))
        Su = np.zeros((2 * N, N))
        Ak = np.eye(2)
        for k in range(N):
            Ak = A @ Ak                                     # A^{k+1}
            Sx[2 * k:2 * k + 2] = Ak
            for j in range(k + 1):
                Su[2 * k:2 * k + 2, j] = np.linalg.matrix_power(A, k - j) @ B
        self.Sx, self.Su = Sx, Su
        D = np.eye(N) - np.eye(N, k=-1)                     # 差分矩阵：(D U)_k = a_k − a_{k−1}
        self.D = D
        self.set_weights(q_e, q_v, r_a, r_j)

    def set_weights(self, q_e: float, q_v: float, r_a: float, r_j: float):
        N = self.N
        self.weights = (q_e, q_v, r_a, r_j)
        Qbar = np.diag(np.tile([q_e / 100.0, q_v / 25.0], N))
        H = self.Su.T @ Qbar @ self.Su + (r_a / 9.0) * np.eye(N) + (r_j / 9.0) * self.D.T @ self.D
        e1 = np.zeros(N)
        e1[0] = 1.0
        Hinv = np.linalg.inv(H)
        # U* = −H⁻¹ (Suᵀ Q̄ Sx x0 − (r_j/9) Dᵀ e1 a_prev)；只要第一行
        self.Kx = -(Hinv @ self.Su.T @ Qbar @ self.Sx)[0]           # 对 [e, Δv] 的增益
        self.Ka = (Hinv @ ((r_j / 9.0) * self.D.T @ e1))[0]         # 对 a_prev 的增益
        return self

    def solve_unclipped(self, gap: float, v: float, v_lead: float, a_prev: float) -> float:
        e = gap - (self.d0 + self.h * v)
        return float(self.Kx @ np.array([e, v_lead - v]) + self.Ka * a_prev)

    def __call__(self, gap: float, v: float, v_lead: float, a_prev: float) -> float:
        return float(np.clip(self.solve_unclipped(gap, v, v_lead, a_prev), self.a_min, self.a_max))
# snippet-end: mpc


#: 基础 MPC 的两套权重 (q_e, q_v, r_a, r_j)
MPC_COMFORT = (0.3, 0.1, 0.5, 2.0)    # "舒适型"：工程师调得偏平顺（重罚加速度与 jerk）——RL 混合实验的底座
MPC_MATCHED = (1.0, 0.5, 0.1, 0.1)    # 与环境奖励同一套权重（"按真实目标调好的 MPC"，作参照）


def make_mpc(weights=MPC_COMFORT) -> "LinearMPC":
    q_e, q_v, r_a, r_j = weights
    return LinearMPC(q_e=q_e, q_v=q_v, r_a=r_a, r_j=r_j)


@dataclass(frozen=True)
class Plant:
    """"实车"与仿真的差异（sim-to-real 实验用）。名义模型：无滞后、制动效能 100%、前车急刹概率 0.1。"""
    lag: float = 0.0             # 执行器一阶滞后时间常数 [s]
    brake_gain: float = 1.0      # 实际减速度 = brake_gain × 指令减速度
    hard_brake_prob: float = 0.1
    randomize: bool = False      # 域随机化：每个 episode 在 lag∈[0,0.4]、brake_gain∈[0.6,1]、p∈[0.05,0.3] 里随机


PLANTS = {
    "名义（与训练相同）": Plant(),
    "执行器滞后 0.3 s": Plant(lag=0.3),
    "制动效能只有 70%": Plant(brake_gain=0.7),
    "前车急刹更频繁": Plant(hard_brake_prob=0.3),
}


# snippet-begin: hybrid-env
class HybridCarEnv:
    """把跟车环境包成三种 RL 动作接口（动作都在 [−1, 1]，观测都是跟车环境的 4 维观测）：

    mode="pure"     a = −1.5 + 3.5·u                    （u=±1 ↔ a=2 / −5 m/s²：RL 直接出加速度）
    mode="residual" a = a_MPC + 1.0·u                   （RL 只学 ±1 m/s² 的修正量）
    mode="weights"  q_e ← q_e·10^{u₀}，r_a,r_j ← ·10^{u₁}，a = MPC(新权重)（RL 每步调 MPC 的代价权重）

    指令加速度再经过"执行器"（Plant：一阶滞后 + 制动效能）才作用到车上。
    """

    MODES = ("pure", "residual", "weights")

    def __init__(self, mode: str = "pure", plant: Plant = Plant(), residual_scale: float = 1.0,
                 mpc_weights=MPC_COMFORT):
        assert mode in self.MODES
        self.mode, self.plant, self.residual_scale = mode, plant, residual_scale
        self.env = CarFollowingEnv(dt=CAR_DT, horizon=CAR_HORIZON, hard_brake_prob=plant.hard_brake_prob)
        self.mpc = make_mpc(mpc_weights)
        self.base_weights = self.mpc.weights
        self.act_dim = 2 if mode == "weights" else 1
        self.obs_dim = 4
        self._rng = np.random.default_rng(0)
        self.lag, self.brake_gain = plant.lag, plant.brake_gain

    def reset(self, seed: Optional[int] = None):
        if self.plant.randomize:
            if seed is not None:
                self._rng = np.random.default_rng(seed + 31_337)
            self.lag = float(self._rng.uniform(0.0, 0.4))
            self.brake_gain = float(self._rng.uniform(0.6, 1.0))
            self.env.hard_brake_prob = float(self._rng.uniform(0.05, 0.3))
        obs, info = self.env.reset(seed=seed)
        self.a_act = 0.0
        return obs, info

    def command(self, u) -> float:
        """RL 动作 u → 指令加速度 a_cmd。"""
        e = self.env
        u = np.clip(np.asarray(u, dtype=float).reshape(-1), -1.0, 1.0)
        if self.mode == "pure":
            return float(-1.5 + 3.5 * u[0])
        if self.mode == "residual":
            return float(np.clip(self.mpc(e.gap, e.v_ego, e.v_lead, e.a_prev) + self.residual_scale * u[0],
                                 e.a_min, e.a_max))
        q_e, q_v, r_a, r_j = self.base_weights
        self.mpc.set_weights(q_e * 10.0 ** u[0], q_v, r_a * 10.0 ** u[1], r_j * 10.0 ** u[1])
        a = self.mpc(e.gap, e.v_ego, e.v_lead, e.a_prev)
        self.mpc.set_weights(*self.base_weights)
        return a

    def actuate(self, a_cmd: float) -> float:
        """执行器：制动效能打折，再经过一阶滞后 τ ȧ = a_cmd − a。"""
        a_tgt = a_cmd * (self.brake_gain if a_cmd < 0 else 1.0)
        if self.lag > 1e-9:
            self.a_act += (CAR_DT / (self.lag + CAR_DT)) * (a_tgt - self.a_act)
        else:
            self.a_act = a_tgt
        return self.a_act

    def step(self, u):
        a_cmd = self.command(u)
        obs, r, term, trunc, info = self.env.step(np.array([self.actuate(a_cmd)], dtype=np.float32))
        info["a_cmd"] = a_cmd
        return obs, r, term, trunc, info
# snippet-end: hybrid-env


def mpc_policy_u(mode: str):
    """"不学习"的基线在 HybridCarEnv 里的动作：residual 模式下 u=0 就是纯 MPC。"""
    return lambda obs: np.zeros(2 if mode == "weights" else 1)


def evaluate_car(policy: Callable[[np.ndarray], np.ndarray], mode: str, plant: Plant = Plant(),
                 n_episodes: int = 20, seed0: int = EVAL_SEED, record: int = 0,
                 residual_scale: float = 1.0, mpc_weights=MPC_COMFORT) -> dict:
    """在固定的 n_episodes 个前车剖面上评估：回报、碰撞率、jerk 均方根、间距误差均方根、最小间距。"""
    env = HybridCarEnv(mode, plant, residual_scale=residual_scale, mpc_weights=mpc_weights)
    rets, cols, jerks, gap_err, min_gap, trajs = [], [], [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed0 + ep)
        done, ret, a_prev = False, 0.0, 0.0
        rec = {k: [] for k in ("t", "gap", "gap_des", "v_ego", "v_lead", "a")}
        js, es, gmin = [], [], np.inf
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            a = info["a_prev"]
            js.append((a - a_prev) / CAR_DT)
            a_prev = a
            es.append(info["gap"] - info["gap_des"])
            gmin = min(gmin, info["gap"])
            if ep < record:
                for k in ("gap", "gap_des", "v_ego", "v_lead"):
                    rec[k].append(info[k])
                rec["t"].append(info["t"])
                rec["a"].append(a)
            done = term or trunc
        rets.append(ret)
        cols.append(float(term))
        jerks.append(float(np.mean(np.square(js))))
        gap_err.append(float(np.mean(np.square(es))))
        min_gap.append(gmin)
        if ep < record:
            trajs.append({k: np.asarray(v, dtype=float) for k, v in rec.items()})
    out = {"return": float(np.mean(rets)), "collision": float(np.mean(cols)),
           "jerk_rms": float(np.sqrt(np.mean(jerks))), "gap_rmse": float(np.sqrt(np.mean(gap_err))),
           "min_gap": float(np.min(min_gap)), "returns": np.asarray(rets)}
    if record:
        out["trajs"] = trajs
    return out


def acc_rule_u(mode: str = "pure"):
    """经典 ACC 线性反馈（rlcourse.envs.acc_baseline）换算成 pure 模式下的动作 u。"""
    def pol(obs):
        gap, v, dv = float(obs[0]) * 50.0, float(obs[1]) * 30.0, float(obs[2]) * 10.0
        a = acc_baseline(gap, v, v + dv)
        return np.array([(a + 1.5) / 3.5])
    return pol


@dataclass(frozen=True)
class HybridSACConfig:
    total_steps: int = 15_000
    start_steps: int = 1_000
    batch_size: int = 128
    hidden: Tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    gamma: float = 0.98
    tau: float = 0.005
    eval_every: int = 1_000
    eval_episodes: int = 5
    reward_scale: float = 10.0     # 存进回放前把奖励 ×10：跟车每步奖励只有 −0.05 量级，不放大的话熵奖励 α·H 会压过它
    alpha: float = 0.05            # 初始温度
    residual_scale: float = 1.0    # 残差 RL 的修正幅度 [m/s²]
    cost_clip: float = 5.0         # 训练用奖励：每步代价截断到 ≤ 5（纯 RL 早期间距误差上百米时代价会爆炸）；碰撞惩罚不截断


def train_hybrid_sac(mode: str, seed: int, cfg: HybridSACConfig = HybridSACConfig(),
                     plant: Plant = Plant()) -> dict:
    """用第 14 课的 SACAgent 在 HybridCarEnv(mode) 上训练。

    记录：评估回报曲线（名义环境、确定性策略）、训练过程中的碰撞次数（"在路上学"的代价）、演员参数。
    """
    from rlcourse.algos.sac import SACAgent, SACConfig

    set_global_seed(seed)
    rng = make_rng(seed)
    env = HybridCarEnv(mode, plant, residual_scale=cfg.residual_scale)
    scfg = SACConfig(total_steps=cfg.total_steps, start_steps=cfg.start_steps, batch_size=cfg.batch_size,
                     hidden=tuple(cfg.hidden), lr=cfg.lr, gamma=cfg.gamma, tau=cfg.tau, alpha=cfg.alpha)
    agent = SACAgent(env.obs_dim, env.act_dim, 1.0, scfg)
    buf = ReplayBuffer(100_000, env.obs_dim, env.act_dim)
    log = {"step": [], "return": [], "collision": []}
    obs, _ = env.reset(seed=seed)
    train_col, episodes, t0 = 0, 0, time.time()
    col_steps = []
    for t in range(1, cfg.total_steps + 1):
        a = rng.uniform(-1, 1, size=env.act_dim) if t <= cfg.start_steps else agent.act(obs)
        obs2, r, term, trunc, info = env.step(a)
        pen = env.env.collision_penalty if term else 0.0
        r_train = max(r - pen, -cfg.cost_clip) + pen                 # 只截断代价部分
        buf.add(obs, a, r_train * cfg.reward_scale, obs2, term)
        obs = obs2
        if term or trunc:
            train_col += int(term)
            if term:
                col_steps.append(t)
            episodes += 1
            obs, _ = env.reset()
        if t > cfg.start_steps:
            agent.update(buf.sample(cfg.batch_size, rng))
        if t % cfg.eval_every == 0:
            ev = evaluate_car(lambda o: agent.act(o, deterministic=True), mode, Plant(),
                              cfg.eval_episodes, seed0=EVAL_SEED + 5_000, residual_scale=cfg.residual_scale)
            log["step"].append(t)
            log["return"].append(ev["return"])
            log["collision"].append(ev["collision"])
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["actor"] = agent.actor_state()
    out["train_collisions"] = train_col
    out["collision_steps"] = np.asarray(col_steps, dtype=int)
    out["train_episodes"] = episodes
    out["seconds"] = time.time() - t0
    return out


def load_car_policy(actor_state: dict, mode: str, hidden=(64, 64)):
    from rlcourse.algos.sac import load_actor
    return load_actor(actor_state, 4, 2 if mode == "weights" else 1, 1.0, hidden)


# =============================================================================
# C. highway-env 对照：同一套 16 维观测
# =============================================================================
HIGHWAY_CONFIG = {
    "lanes_count": 3, "vehicles_count": 15, "duration": 40, "policy_frequency": 2,
    "simulation_frequency": 10, "vehicles_density": 1.0,
    "action": {"type": "DiscreteMetaAction", "target_speeds": [15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0]},
}
TO_HIGHWAY_ACTION = {KEEP: 1, LEFT: 0, RIGHT: 2, FASTER: 3, SLOWER: 4}   # highway-env：0 左 1 保持 2 右 3 加速 4 减速


def highway_features(env, n_lanes: int = 3, v_min: float = 15.0, v_max: float = 30.0) -> np.ndarray:
    """从 highway-env 的道路状态算出与 LaneChangeEnv 完全相同格式的 16 维观测。"""
    road = env.unwrapped.road
    ego = env.unwrapped.vehicle
    lane = int(ego.lane_index[2])
    v = float(ego.speed)
    feats = []
    others = [(int(o.lane_index[2]), float(o.position[0] - ego.position[0]), float(o.speed))
              for o in road.vehicles if o is not ego]
    for l in range(n_lanes):
        front = [(dx, s) for (ll, dx, s) in others if ll == l and dx >= 0]
        rear = [(dx, s) for (ll, dx, s) in others if ll == l and dx < 0]
        f = min(front, key=lambda x: x[0]) if front else None
        r = max(rear, key=lambda x: x[0]) if rear else None
        feats += [min(f[0], 100.0) / 100.0, (f[1] - v) / 10.0] if f else [1.0, 0.0]
        feats += [min(-r[0], 100.0) / 100.0, (r[1] - v) / 10.0] if r else [1.0, 0.0]
    onehot = [1.0 if i == lane else 0.0 for i in range(n_lanes)]
    return np.array(feats + onehot + [(v - v_min) / (v_max - v_min)], dtype=np.float32)


def make_highway(config: Optional[dict] = None):
    import gymnasium as gym
    import highway_env  # noqa: F401  （注册环境）

    env = gym.make("highway-fast-v0")
    env.unwrapped.configure({**HIGHWAY_CONFIG, **(config or {})})
    return env


def evaluate_highway(ranked_fn: Callable[[np.ndarray], list], n_episodes: int = 8, seed0: int = EVAL_SEED,
                     shield_ttc: Optional[float] = None, config: Optional[dict] = None) -> dict:
    """在 highway-env 上评估（策略只看 16 维观测）。指标与 evaluate_lane 相同。"""
    env = make_highway(config)
    dt = 1.0 / env.unwrapped.config["policy_frequency"]
    col, speed, jerk2, lanes, overrides, steps = [], [], [], [], 0, 0
    for ep in range(n_episodes):
        env.reset(seed=seed0 + ep)
        obs = highway_features(env)
        done, n_lane, vs = False, 0, [float(env.unwrapped.vehicle.speed)]
        lane_prev = int(env.unwrapped.vehicle.target_lane_index[2])
        crashed = False
        while not done:
            ranked = ranked_fn(obs)
            if shield_ttc is None:
                a, ov = int(ranked[0]), False
            else:
                a, ov = shield_action(obs, ranked, shield_ttc)
            _, _, term, trunc, info = env.step(TO_HIGHWAY_ACTION[a])
            obs = highway_features(env)
            overrides += int(ov)
            steps += 1
            lane_now = int(env.unwrapped.vehicle.target_lane_index[2])
            n_lane += int(lane_now != lane_prev)
            lane_prev = lane_now
            vs.append(float(env.unwrapped.vehicle.speed))
            crashed = bool(info.get("crashed", False))
            done = term or trunc
        acc = np.diff(vs) / dt
        jerk = np.diff(acc) / dt
        col.append(float(crashed))
        speed.append(float(np.mean(vs)))
        jerk2.append(float(np.mean(jerk ** 2)) if len(jerk) else 0.0)
        lanes.append(n_lane / ((len(vs) - 1) * dt / 60.0))
    env.close()
    return {"collision": float(np.mean(col)), "speed": float(np.mean(speed)),
            "jerk_rms": float(np.sqrt(np.mean(jerk2))), "lane_per_min": float(np.mean(lanes)),
            "override": overrides / max(steps, 1), "collisions": np.asarray(col)}
