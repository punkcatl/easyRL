"""00 课程导览：在一个简化跟车任务上比较三种"司机"——随机策略、表格 Q-learning 学到的策略、手写规则（经典 ACC）。

简化跟车任务 = CarFollowingEnv（与 08/15/17 课是同一个环境）+ 两处简化：
  - 动作只有 5 档加速度 ACTIONS（m/s²）；
  - 智能体只看两个量：间距误差 e = gap - gap_des（m）和相对速度 Δv = v_lead - v_ego（m/s），
    各分成 9 个区间，一共 81 个"格子"状态，所以 Q 可以存成一张 81 × 5 的表。
每步奖励 r = -（间距误差² + 相对速度² + 加速度² + 冲击度² 的加权和），碰撞再加 -100，见 CarFollowingEnv。

本模块不依赖绘图，页面（lessons/00_tour/figures.py）只调用这里的函数。
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from rlcourse.envs import CarFollowingEnv, acc_baseline

# ---------------------------------------------------------------------------
# 任务设定
# ---------------------------------------------------------------------------
ACTIONS = np.array([-3.0, -1.5, 0.0, 1.0, 2.0])          # 5 档加速度（m/s²）
E_EDGES = np.array([-8.0, -4.0, -2.0, -0.7, 0.7, 2.0, 4.0, 8.0])   # 间距误差 e 的区间边界（m）
DV_EDGES = np.array([-4.0, -2.0, -1.0, -0.3, 0.3, 1.0, 2.0, 4.0])  # 相对速度 Δv 的区间边界（m/s）
N_E, N_DV = len(E_EDGES) + 1, len(DV_EDGES) + 1
N_STATES, N_ACTIONS = N_E * N_DV, len(ACTIONS)
HORIZON = 150            # 每个 episode 15 s（dt = 0.1 s）
GAMMA = 0.98             # 折扣因子
TEST_SEEDS = tuple(range(1_000_000, 1_000_050))   # 评估用的 50 个场景（训练时不会抽到）


def make_env(horizon: int = HORIZON, discrete: bool = True) -> CarFollowingEnv:
    """简化跟车环境：discrete=True 时动作是 ACTIONS 的下标。"""
    return CarFollowingEnv(horizon=horizon, discrete_actions=ACTIONS if discrete else None)


# snippet-begin: discretize
def discretize(info: dict) -> int:
    """连续状态 -> 格子编号 s ∈ {0, …, 80}：先算 e、Δv，再查它们各落在第几个区间。"""
    e = info["gap"] - info["gap_des"]          # 间距误差（m），正 = 离前车太远
    dv = info["v_lead"] - info["v_ego"]        # 相对速度（m/s），正 = 前车更快、间距在变大
    i = int(np.searchsorted(E_EDGES, e))       # 0 … 8
    j = int(np.searchsorted(DV_EDGES, dv))     # 0 … 8
    return i * N_DV + j
# snippet-end: discretize


# snippet-begin: cost
def stage_cost(e: float, dv: float, a: float, jerk: float, env: Optional[CarFollowingEnv] = None) -> float:
    """每步代价 c（最优控制的写法）；环境给的奖励就是 r = -c（没撞车时）。权重取自 env。"""
    env = env or make_env()
    return (env.w_gap * (e / env.gap_scale) ** 2 + env.w_dv * (dv / 5.0) ** 2
            + env.w_acc * (a / 3.0) ** 2 + env.w_jerk * (jerk / 3.0) ** 2)
# snippet-end: cost


def bin_labels(edges: Sequence[float]) -> list:
    """区间的文字标签，如 '<-8'、'-8~-4'、'>8'。"""
    out = [f"<{edges[0]:g}"]
    out += [f"{a:g}~{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    out.append(f">{edges[-1]:g}")
    return out


def bin_centers(edges: Sequence[float]) -> np.ndarray:
    """每个区间的代表值（两端的开区间取"边界再往外半个区间"）。"""
    e = np.asarray(edges, dtype=float)
    inner = 0.5 * (e[:-1] + e[1:])
    return np.concatenate([[e[0] - 0.5 * (e[1] - e[0])], inner, [e[-1] + 0.5 * (e[-1] - e[-2])]])


# ---------------------------------------------------------------------------
# 三种"司机"（策略）：输入 info，输出动作下标
# ---------------------------------------------------------------------------
# snippet-begin: policies
def random_policy(rng: np.random.Generator) -> Callable[[dict], int]:
    """随机策略：每一步从 5 档里等概率乱选——什么都没学过的新手。"""
    return lambda info: int(rng.integers(N_ACTIONS))


def rule_policy(info: dict) -> int:
    """手写规则：经典 ACC 反馈 a = kp·e + kv·Δv（见 classic-pnc 第 8 课），再取最接近的一档。"""
    a = acc_baseline(info["gap"], info["v_ego"], info["v_lead"])
    return int(np.argmin(np.abs(ACTIONS - a)))


def greedy_policy(Q: np.ndarray) -> Callable[[dict], int]:
    """查表策略：看自己在哪个格子，选 Q 值最大的那一档。"""
    return lambda info: int(np.argmax(Q[discretize(info)]))
# snippet-end: policies


def rule_action_table() -> np.ndarray:
    """规则控制器在每个格子代表点上选的档位（81 个）。acc_baseline 只依赖 e 和 Δv。"""
    ce, cd = bin_centers(E_EDGES), bin_centers(DV_EDGES)
    out = np.zeros(N_STATES, dtype=int)
    v = 15.0                                                   # 任取一个车速：结果与它无关
    gap_des = 5.0 + 1.5 * v
    for i, e in enumerate(ce):
        for j, dv in enumerate(cd):
            a = acc_baseline(gap_des + e, v, v + dv)
            out[i * N_DV + j] = int(np.argmin(np.abs(ACTIONS - a)))
    return out


# ---------------------------------------------------------------------------
# 回放与评估
# ---------------------------------------------------------------------------
def rollout(policy: Callable[[dict], int], seed: int, horizon: int = HORIZON) -> Dict[str, np.ndarray]:
    """在场景 seed 上开一个 episode，记录轨迹。返回各量的数组和回报 G（不打折）。"""
    env = make_env(horizon)
    _, info = env.reset(seed=int(seed))
    rec = {k: [info[k]] for k in ("gap", "gap_des", "v_ego", "v_lead")}
    rec["a"], rec["r"], rec["a_lead"] = [], [], []
    collided, done = False, False
    while not done:
        act = policy(info)
        _, r, term, trunc, info = env.step(act)
        for k in ("gap", "gap_des", "v_ego", "v_lead"):
            rec[k].append(info[k])
        rec["a"].append(float(ACTIONS[act]))
        rec["a_lead"].append(env.a_lead)
        rec["r"].append(r)
        collided, done = bool(term), term or trunc
    out = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
    out["t"] = np.arange(len(out["gap"])) * env.dt
    out["G"] = float(np.sum(out["r"]))
    out["collision"] = collided
    return out


def evaluate(policy: Callable[[dict], int], seeds: Sequence[int] = TEST_SEEDS) -> Dict[str, np.ndarray]:
    """在一组场景上各开一次（不记录轨迹，比 rollout 快），返回每个场景的回报和是否碰撞。"""
    env = make_env()
    G, col = [], []
    for sd in seeds:
        _, info = env.reset(seed=int(sd))
        g, term, done = 0.0, False, False
        while not done:
            _, r, term, trunc, info = env.step(policy(info))
            g += r
            done = term or trunc
        G.append(g)
        col.append(bool(term))
    return {"G": np.asarray(G), "collision": np.asarray(col, dtype=bool)}


# snippet-begin: returns
def discounted_return(rewards: Sequence[float], gamma: float) -> float:
    """G_0 = r_1 + γ r_2 + γ² r_3 + …（按定义直接求和）。"""
    r = np.asarray(rewards, dtype=float)
    return float(np.sum(r * gamma ** np.arange(len(r))))


def returns_backward(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """所有时刻的回报 G_t，用递推 G_t = r_{t+1} + γ G_{t+1} 从最后一步往前算（G_T = 0）。"""
    r = np.asarray(rewards, dtype=float)
    G = np.zeros(len(r) + 1)
    for t in range(len(r) - 1, -1, -1):
        G[t] = r[t] + gamma * G[t + 1]
    return G[:-1]
# snippet-end: returns


# ---------------------------------------------------------------------------
# 表格 Q-learning
# ---------------------------------------------------------------------------
# snippet-begin: q-update
def q_update(Q: np.ndarray, s: int, a: int, r: float, s2: int, terminated: bool,
             alpha: float, gamma: float) -> float:
    """一次 Q-learning 更新：Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]。返回 TD 误差。"""
    target = r if terminated else r + gamma * Q[s2].max()    # 撞车 = 真正结束，后面没有回报了
    td_error = target - Q[s, a]
    Q[s, a] += alpha * td_error
    return float(td_error)
# snippet-end: q-update


# snippet-begin: q-learning
def q_learning(seed: int, total_steps: int, eps: float = 0.1, alpha: float = 0.1,
               gamma: float = GAMMA, eval_every: Optional[int] = None,
               eval_seeds: Sequence[int] = TEST_SEEDS[:20],
               snapshot_steps: Sequence[int] = ()) -> dict:
    """在简化跟车任务上做表格 Q-learning，和环境交互至少 total_steps 步（最后一个 episode 会开完，多出不到 150 步）。

    eval_every：每隔多少环境步用贪心策略在 eval_seeds 上评估一次（评估不参与学习）；
    snapshot_steps：在这些步数时把 Q 表（和访问次数）拷贝一份（页面用来回放"练了多少步的司机"）。
    """
    rng = np.random.default_rng(seed)
    env = make_env()
    Q = np.zeros((N_STATES, N_ACTIONS))           # Q 表，初值 0
    visits = np.zeros((N_STATES, N_ACTIONS), dtype=int)
    snaps = {int(k): Q.copy() for k in snapshot_steps if k == 0}
    vsnaps = {int(k): visits.copy() for k in snapshot_steps if k == 0}
    pending = sorted(int(k) for k in snapshot_steps if k > 0)
    ep_returns, ep_lengths, eval_x, eval_G = [], [], [], []
    next_eval = 0 if eval_every else None
    steps = 0
    while steps < total_steps:
        _, info = env.reset(seed=int(rng.integers(2**31 - 1)))   # 每个 episode 一个新场景
        s, G, n, done = discretize(info), 0.0, 0, False
        while not done:
            if next_eval is not None and steps >= next_eval:      # 贪心评估（不探索、不学习）
                eval_x.append(next_eval)
                eval_G.append(float(evaluate(greedy_policy(Q.copy()), eval_seeds)["G"].mean()))
                next_eval += eval_every
            if rng.random() < eps:                                  # ε-greedy：小概率乱试
                a = int(rng.integers(N_ACTIONS))
            else:                                                   # 否则选当前最好的（平局随机）
                best = np.flatnonzero(Q[s] == Q[s].max())
                a = int(best[0]) if len(best) == 1 else int(rng.choice(best))
            _, r, term, trunc, info = env.step(a)
            s2 = discretize(info)
            q_update(Q, s, a, r, s2, term, alpha, gamma)            # 截断（到 15 s）时照常自举
            visits[s, a] += 1
            s, G, n, steps = s2, G + r, n + 1, steps + 1
            done = term or trunc
            while pending and steps >= pending[0]:
                k = pending.pop(0)
                snaps[k], vsnaps[k] = Q.copy(), visits.copy()
        ep_returns.append(G)
        ep_lengths.append(n)
    if next_eval is not None and next_eval <= total_steps:
        eval_x.append(next_eval)
        eval_G.append(float(evaluate(greedy_policy(Q.copy()), eval_seeds)["G"].mean()))
    for k in pending:
        snaps[k], vsnaps[k] = Q.copy(), visits.copy()
    return {"Q": Q, "visits": visits, "snapshots": snaps, "visit_snapshots": vsnaps,
            "ep_returns": np.asarray(ep_returns), "ep_lengths": np.asarray(ep_lengths),
            "eval_x": np.asarray(eval_x), "eval_G": np.asarray(eval_G)}
# snippet-end: q-learning


def q_star_two_state(gamma: float) -> np.ndarray:
    """测试用的小 MDP 的解析最优 Q*：状态 0、1，动作 0（留下）/1（换到另一个状态）。

    奖励：在状态 1 留下得 +1，其他都得 0；转移确定。最优是"去状态 1 然后一直留下"：
    Q*(1,0) = 1/(1-γ)，Q*(1,1) = γ Q*(0,1)，Q*(0,1) = γ/(1-γ)，Q*(0,0) = γ Q*(0,1)。
    """
    v1 = 1.0 / (1.0 - gamma)
    q01 = gamma * v1
    return np.array([[gamma * q01, q01], [v1, gamma * q01]])
