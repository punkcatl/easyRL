"""第 02 课：MDP 与贝尔曼方程。

本模块只做"已知模型"的计算（不学习）：
  - 把策略 π 和环境模型合成 P^π、R^π（矩阵形式）；
  - 用线性方程组 (I - γ P^π) V = R^π 精确求 V^π；
  - 用贝尔曼期望方程反复迭代求 V^π（与精确解对照）；
  - 由 V 求 Q、计算贝尔曼残差；
  - 用值迭代解贝尔曼最优方程得到 V*、π*（详细讲解在第 03 课）；
  - 采样回报 G，验证 V^π(s) = E[G | s]；
  - 一个三状态的"跟车 MDP"，讲折扣因子与"提前刹车"的长期好处。

核心函数都接受 (T, R) 两个数组，与 GridWorld.matrices() 的格式相同：
  T[a, s, s'] 转移概率；R[a, s] 期望即时奖励；策略 pi[s, a] = π(a|s)（每行和为 1）。
snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from rlcourse.envs import GridWorld

ARROWS = "↑→↓←"
_ACTION_CHARS = {"U": 0, "R": 1, "D": 2, "L": 3}


# ---------------------------------------------------------------------------
# 网格世界 -> 矩阵；几种策略
# ---------------------------------------------------------------------------
def grid_mdp(env: GridWorld):
    """返回 (T, R, active)。active[s] = 该格是非终止、非墙的"真正要算价值"的状态。"""
    T, R = env.matrices()
    active = ~(env.terminal | env.wall)
    return T, R, active


def policy_random(n_states: int, n_actions: int = 4) -> np.ndarray:
    """等概率随机策略：π(a|s) = 1/|A|。"""
    return np.full((n_states, n_actions), 1.0 / n_actions)


def policy_deterministic(actions: Sequence[int], n_actions: int = 4) -> np.ndarray:
    """确定性策略 → one-hot 矩阵 pi[s, a]。"""
    actions = np.asarray(actions, dtype=int)
    pi = np.zeros((len(actions), n_actions))
    pi[np.arange(len(actions)), actions] = 1.0
    return pi


def policy_from_text(env: GridWorld, rows: Sequence[str]) -> np.ndarray:
    """用字符画写一个确定性策略：U 上、R 右、D 下、L 左；其余字符（墙、终点）记为"上"（不影响价值）。"""
    acts = np.zeros(env.n_states, dtype=int)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            acts[env.to_s(r, c)] = _ACTION_CHARS.get(ch, 0)
    return policy_deterministic(acts)


#: 停车场地图上的"手写策略"：沿最短路线开（下→右→上→右→下），没考虑打滑
HAND_POLICY_PARKING = [
    "DLLD#RRD",
    "D##D#U#D",
    "RRRD#U#D",
    "U#RRRU#D",
    "U#U##XRD",
    "ULU#RRRG",
]


# ---------------------------------------------------------------------------
# 矩阵形式
# ---------------------------------------------------------------------------
# snippet-begin: policy-matrices
def policy_matrices(T: np.ndarray, R: np.ndarray, pi: np.ndarray):
    """把策略"揉进"模型：P^π[s, s'] = Σ_a π(a|s) T[a, s, s']，R^π[s] = Σ_a π(a|s) R[a, s]。"""
    P_pi = np.einsum("sa,ast->st", pi, T)
    R_pi = np.einsum("sa,as->s", pi, R)
    return P_pi, R_pi
# snippet-end: policy-matrices


# snippet-begin: evaluate-exact
def evaluate_exact(T: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float,
                   active: Optional[np.ndarray] = None) -> np.ndarray:
    """解线性方程组 (I - γ P^π) V = R^π，得到 V^π 的精确解。

    active=None 表示所有状态都要算（连续任务）；否则只在 active 状态上解，
    终止状态的价值固定为 0（从它们出发以后不会再有奖励）。
    """
    P_pi, R_pi = policy_matrices(T, R, pi)
    n = len(R_pi)
    idx = np.arange(n) if active is None else np.flatnonzero(active)
    A = np.eye(len(idx)) - gamma * P_pi[np.ix_(idx, idx)]   # I - γ P^π（只保留要算的状态）
    V = np.zeros(n)
    V[idx] = np.linalg.solve(A, R_pi[idx])                    # 不显式求逆，直接解方程组
    return V
# snippet-end: evaluate-exact


# snippet-begin: evaluate-iterative
def evaluate_iterative(T: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float,
                       tol: float = 1e-10, max_iter: int = 100_000,
                       V_exact: Optional[np.ndarray] = None):
    """迭代策略评估：V_{k+1} = R^π + γ P^π V_k，直到相邻两轮最大变化 < tol。

    返回 (V, 迭代轮数, 每轮的 max|V_{k+1}-V_k|, 每轮的 max|V_k - V_exact|（给了 V_exact 时）)。
    """
    P_pi, R_pi = policy_matrices(T, R, pi)
    V = np.zeros(len(R_pi))                       # V_0 = 0
    deltas, errors = [], []
    for k in range(max_iter):
        V_new = R_pi + gamma * P_pi @ V           # 所有状态同时做一次贝尔曼期望"备份"
        deltas.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if V_exact is not None:
            errors.append(float(np.max(np.abs(V - V_exact))))
        if deltas[-1] < tol:
            break
    return V, len(deltas), np.array(deltas), np.array(errors)
# snippet-end: evaluate-iterative


# snippet-begin: q-from-v
def q_from_v(T: np.ndarray, R: np.ndarray, V: np.ndarray, gamma: float) -> np.ndarray:
    """Q(s, a) = R[a, s] + γ Σ_{s'} T[a, s, s'] V(s')：先走一步动作 a，之后的价值交给 V。"""
    return R.T + gamma * np.einsum("ast,t->sa", T, V)
# snippet-end: q-from-v


def expectation_residual(T, R, pi, V, gamma, active=None) -> float:
    """贝尔曼期望方程的残差 max_s |R^π + γ P^π V - V|（只看 active 状态）。"""
    P_pi, R_pi = policy_matrices(T, R, pi)
    res = np.abs(R_pi + gamma * P_pi @ V - V)
    return float(res[active].max() if active is not None else res.max())


def optimality_residual(T, R, V, gamma, active=None) -> float:
    """贝尔曼最优方程的残差 max_s |max_a Q(s,a) - V(s)|。"""
    res = np.abs(q_from_v(T, R, V, gamma).max(axis=1) - V)
    return float(res[active].max() if active is not None else res.max())


def greedy_actions(Q: np.ndarray, atol: float = 1e-9) -> np.ndarray:
    """对 Q 取贪心动作；并列（差 < atol）时取编号最小的，保证结果稳定可复现。"""
    best = Q.max(axis=1, keepdims=True)
    return np.argmax(Q >= best - atol, axis=1)


# snippet-begin: value-iteration
def value_iteration(T: np.ndarray, R: np.ndarray, gamma: float, tol: float = 1e-10,
                    max_iter: int = 100_000):
    """反复套用贝尔曼最优方程 V(s) ← max_a [R(s,a) + γ Σ p V(s')]（第 03 课详细讲）。

    返回 (V*, 贪心策略的动作编号, 迭代轮数)。
    """
    V = np.zeros(R.shape[1])
    for k in range(max_iter):
        V_new = q_from_v(T, R, V, gamma).max(axis=1)   # 期望方程里的 Σ_a π(a|s)… 换成 max_a
        done = np.max(np.abs(V_new - V)) < tol
        V = V_new
        if done:
            break
    return V, greedy_actions(q_from_v(T, R, V, gamma)), k + 1
# snippet-end: value-iteration


# ---------------------------------------------------------------------------
# 采样：回报 G 与 V 的定义
# ---------------------------------------------------------------------------
# snippet-begin: discounted-return
def discounted_return(rewards: Sequence[float], gamma: float) -> float:
    """G_0 = r_1 + γ r_2 + γ² r_3 + …，从后往前用 G_t = r_{t+1} + γ G_{t+1} 累加。"""
    G = 0.0
    for r in reversed(list(rewards)):
        G = r + gamma * G
    return G
# snippet-end: discounted-return


# snippet-begin: sample-returns
def sample_returns(env: GridWorld, pi: np.ndarray, gamma: float, n_episodes: int, seed: int,
                   start: Optional[int] = None, max_steps: int = 400) -> np.ndarray:
    """从 start 出发按策略 π 跑 n_episodes 个 episode，返回每个 episode 的折扣回报 G。

    V^π(start) 的定义就是这些 G 的期望；样本平均会随 episode 数增加收敛到精确解。
    这里直接按模型 env.P 抽样（和 env.step 的规则完全相同，只是更快）。
    max_steps 截断只是防止跑太久：γ ≤ 0.95 时 γ^400 < 1e-8，可以忽略。
    """
    rng = np.random.default_rng(seed)
    cum_pi = np.cumsum(pi, axis=1)                         # 按累积概率抽样：比 rng.choice 快得多
    s0 = env.start if start is None else start
    out = np.zeros(n_episodes)
    for ep in range(n_episodes):
        s, rewards = s0, []
        for _ in range(max_steps):
            a = min(int(np.searchsorted(cum_pi[s], rng.random(), side="right")), pi.shape[1] - 1)
            outs = env.P[s][a]                              # [(p, s', r, terminated), ...]
            k, u, acc = 0, rng.random(), outs[0][0]
            while u > acc and k < len(outs) - 1:            # 按 p(s'|s,a) 抽下一状态
                k += 1
                acc += outs[k][0]
            _, s, r, terminated = outs[k]
            rewards.append(r)
            if terminated:
                break
        out[ep] = discounted_return(rewards, gamma)
    return out
# snippet-end: sample-returns


# ---------------------------------------------------------------------------
# 三状态跟车 MDP：折扣因子与"提前刹车"
# ---------------------------------------------------------------------------
FOLLOW_STATES = ["安全", "偏近", "危险"]
FOLLOW_ACTIONS = ["保持车速", "提前轻刹"]


def make_following_mdp(p_close: float = 0.2, p_danger: float = 0.2, brake_cost: float = 2.0,
                       emergency_cost: float = 10.0):
    """一个极简的跟车 MDP（连续任务，没有终止状态）。

    状态：0 安全、1 偏近、2 危险；动作：0 保持车速、1 提前轻刹。
    - 安全 + 保持：前车偶尔减速，以 p_close 的概率变成"偏近"，奖励 0。
    - 安全/偏近 + 轻刹：车距拉开回到"安全"，但损失一点舒适和效率，奖励 -brake_cost。
    - 偏近 + 保持：以 p_danger 的概率变"危险"，否则保持"偏近"，奖励 0。
    - 危险：不管做什么都只能急刹，奖励 -emergency_cost，回到"偏近"。
    返回 (T[a, s, s'], R[a, s])。
    """
    T = np.zeros((2, 3, 3))
    R = np.zeros((2, 3))
    T[0, 0] = [1 - p_close, p_close, 0.0]
    T[1, 0] = [1.0, 0.0, 0.0]
    R[1, 0] = -brake_cost
    T[0, 1] = [0.0, 1 - p_danger, p_danger]
    T[1, 1] = [1.0, 0.0, 0.0]
    R[1, 1] = -brake_cost
    T[:, 2] = [0.0, 1.0, 0.0]
    R[:, 2] = -emergency_cost
    return T, R


#: 两个策略：一直保持车速 / 车距偏近就提前轻刹（安全时保持）
FOLLOW_POLICIES = {
    "一直保持车速": policy_deterministic([0, 0, 0], 2),
    "偏近就提前轻刹": policy_deterministic([0, 1, 0], 2),
}


def following_values(gammas: Sequence[float], **kw):
    """对每个 γ 精确求两个策略的 V（形状 (len(gammas), 3)），并找出"偏近"状态下两条曲线的交点 γ。"""
    T, R = make_following_mdp(**kw)
    out = {name: np.array([evaluate_exact(T, R, pi, g) for g in gammas])
           for name, pi in FOLLOW_POLICIES.items()}
    # 二分法找交点：V_keep(偏近) = V_brake(偏近)
    def diff(g):
        return (evaluate_exact(T, R, FOLLOW_POLICIES["一直保持车速"], g)[1]
                - evaluate_exact(T, R, FOLLOW_POLICIES["偏近就提前轻刹"], g)[1])
    lo, hi = 1e-6, 0.999
    cross = None
    if diff(lo) * diff(hi) < 0:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if diff(lo) * diff(mid) <= 0:
                hi = mid
            else:
                lo = mid
        cross = 0.5 * (lo + hi)
    return out, cross
