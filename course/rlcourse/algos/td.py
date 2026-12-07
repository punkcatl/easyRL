"""第 05 课：时序差分（TD）学习。

内容：
- 随机游走（Sutton & Barto 例 6.2）上的 TD(0) 预测与常数步长 MC 预测；
- 悬崖行走上的四种 TD 控制：SARSA、Q-learning、Expected SARSA、Double Q-learning；
- 最大化偏差（例 6.7）：Q-learning vs Double Q-learning。

所有函数都接收显式 seed / rng，结果可复现。snippet 标记供页面 pp.CodeFile(..., snippet=...) 截取。
控制算法只用环境的 reset() / step() 交互（不读转移模型 P），与 GridWorld / make_cliff 兼容。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rlcourse.common import make_rng


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
# snippet-begin: td-error
def td_target(r: float, v_next: float, gamma: float, terminated: bool) -> float:
    """TD 目标 r + γ·V(s')；s' 是终止状态时没有"以后"，目标就是 r。"""
    return r if terminated else r + gamma * v_next


def td_error(v_s: float, r: float, v_next: float, gamma: float, terminated: bool) -> float:
    """TD 误差 δ = [r + γ·V(s')] − V(s)：新的一步估计比旧估计"多出来"多少。"""
    return td_target(r, v_next, gamma, terminated) - v_s
# snippet-end: td-error


# snippet-begin: epsilon-greedy
def greedy_action(q_row: np.ndarray, rng: np.random.Generator) -> int:
    """argmax，平局随机挑（初始 Q 全 0 时，总选第 0 个动作会让智能体只往一个方向走）。"""
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[0]) if len(best) == 1 else int(best[rng.integers(len(best))])


def epsilon_greedy(q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    """以概率 ε 随机选动作（探索），否则选当前 Q 最大的动作（利用）。"""
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    return greedy_action(q_row, rng)


def epsilon_greedy_probs(q_row: np.ndarray, eps: float) -> np.ndarray:
    """ε-贪心策略下每个动作的概率 π(a|s)：每个动作先分到 ε/|A|，贪心动作再平分 1−ε。"""
    n = len(q_row)
    probs = np.full(n, eps / n)
    best = np.flatnonzero(q_row == q_row.max())
    probs[best] += (1.0 - eps) / len(best)
    return probs
# snippet-end: epsilon-greedy


# ---------------------------------------------------------------------------
# 1. 随机游走上的预测：TD(0) vs 常数步长 MC
# ---------------------------------------------------------------------------
RW_N = 5                                       # 非终止状态 A..E，编号 1..5；0 和 6 是两端的终止状态
RW_TRUE = np.arange(1, RW_N + 1) / (RW_N + 1)  # 真值：1/6, 2/6, ..., 5/6


def random_walk_true_values(n: int = RW_N) -> np.ndarray:
    """n 个状态随机游走的真值 V(i) = i/(n+1)（从状态 i 出发最终走到右端的概率）。"""
    return np.arange(1, n + 1) / (n + 1)


def random_walk_episode(rng: np.random.Generator, n: int = RW_N) -> List[Tuple[int, float, int, bool]]:
    """从中间出发，每步等概率左/右；走到右端奖励 +1，其余奖励 0。返回 [(s, r, s', terminated)]。"""
    s = (n + 1) // 2
    traj = []
    while True:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        done = s2 == 0 or s2 == n + 1
        r = 1.0 if s2 == n + 1 else 0.0
        traj.append((s, r, s2, done))
        if done:
            return traj
        s = s2


# snippet-begin: td0
def td0_prediction(n_episodes: int, alpha: float, seed: int, n: int = RW_N, v0: float = 0.5,
                   gamma: float = 1.0, snapshot_at: Sequence[int] = ()):
    """TD(0) 预测：每走一步就用 r + γV(s') 更新 V(s)。

    返回 (rms[k] = 第 k 个 episode 之后的 RMS 误差（k=0 为初值）, {episode: V 的快照})。
    """
    rng = make_rng(seed)
    V = np.full(n + 2, v0)
    V[0] = V[n + 1] = 0.0                       # 终止状态的价值定义为 0
    true = random_walk_true_values(n)
    rms = [np.sqrt(np.mean((V[1:-1] - true) ** 2))]
    snaps = {0: V[1:-1].copy()} if 0 in snapshot_at else {}
    for ep in range(1, n_episodes + 1):
        for s, r, s2, done in random_walk_episode(rng, n):
            target = r + (0.0 if done else gamma * V[s2])   # TD 目标：只看一步
            V[s] += alpha * (target - V[s])                  # 边走边改
        rms.append(np.sqrt(np.mean((V[1:-1] - true) ** 2)))
        if ep in snapshot_at:
            snaps[ep] = V[1:-1].copy()
    return np.array(rms), snaps
# snippet-end: td0


# snippet-begin: mc
def mc_prediction(n_episodes: int, alpha: float, seed: int, n: int = RW_N, v0: float = 0.5,
                  gamma: float = 1.0, snapshot_at: Sequence[int] = ()):
    """常数步长（每次访问）MC 预测：等整个 episode 结束，用真实回报 G_t 更新 V(s_t)。"""
    rng = make_rng(seed)
    V = np.full(n + 2, v0)
    V[0] = V[n + 1] = 0.0
    true = random_walk_true_values(n)
    rms = [np.sqrt(np.mean((V[1:-1] - true) ** 2))]
    snaps = {0: V[1:-1].copy()} if 0 in snapshot_at else {}
    for ep in range(1, n_episodes + 1):
        traj = random_walk_episode(rng, n)
        G = 0.0
        for s, r, _, _ in reversed(traj):       # 从后往前累加回报 G_t = r_{t+1} + γ G_{t+1}
            G = r + gamma * G
            V[s] += alpha * (G - V[s])           # 目标是真实回报，要等到终点才知道
        rms.append(np.sqrt(np.mean((V[1:-1] - true) ** 2)))
        if ep in snapshot_at:
            snaps[ep] = V[1:-1].copy()
    return np.array(rms), snaps
# snippet-end: mc


def batch_prediction(episodes: List[List[Tuple[int, float, int, bool]]], method: str,
                     n: int = RW_N, alpha: float = 0.001, tol: float = 1e-10, max_sweeps: int = 100_000):
    """批量更新：把已有的全部 episode 反复扫，直到 V 不再变化（Sutton 6.3 节）。

    method="td" 收敛到"确定性等价"估计（按经验转移频率建模后的精确解），
    method="mc" 收敛到各状态回报的样本平均。
    """
    V = np.full(n + 2, 0.5)
    V[0] = V[n + 1] = 0.0
    for _ in range(max_sweeps):
        inc = np.zeros_like(V)
        for traj in episodes:
            if method == "td":
                for s, r, s2, done in traj:
                    inc[s] += r + (0.0 if done else V[s2]) - V[s]
            else:
                G = 0.0
                for s, r, _, _ in reversed(traj):
                    G = r + G
                    inc[s] += G - V[s]
        V += alpha * inc
        if np.max(np.abs(alpha * inc)) < tol:
            break
    return V[1:-1]


# ---------------------------------------------------------------------------
# 2. TD 控制：SARSA / Q-learning / Expected SARSA / Double Q
# ---------------------------------------------------------------------------
@dataclass
class TDResult:
    Q: np.ndarray            # 学到的 Q 表 (n_states, n_actions)
    returns: np.ndarray      # 每个 episode 的回报（训练时的 ε-贪心行为，不打折）
    lengths: np.ndarray      # 每个 episode 的步数


# snippet-begin: sarsa
def sarsa(env, n_episodes: int, alpha: float, eps: float, gamma: float, seed: int,
          max_steps: int = 10_000) -> TDResult:
    """SARSA（同策略）：目标用"下一步真的要执行的动作" a'，即 r + γ Q(s', a')。"""
    rng = make_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for ep in range(n_episodes):
        s = env.reset(seed=seed if ep == 0 else None)                 # 环境自己的随机数（打滑）也由 seed 固定
        a = epsilon_greedy(Q[s], eps, rng)
        for t in range(max_steps):
            s2, r, terminated, truncated, _ = env.step(a)
            a2 = epsilon_greedy(Q[s2], eps, rng)                  # 先选好下一步动作 a'
            target = r if terminated else r + gamma * Q[s2, a2]    # 用 a' 的 Q 值（含探索）
            Q[s, a] += alpha * (target - Q[s, a])
            returns[ep] += r
            s, a = s2, a2                                          # a' 就是下一步真正执行的动作
            if terminated or truncated:
                break
        lengths[ep] = t + 1
    return TDResult(Q, returns, lengths)
# snippet-end: sarsa


# snippet-begin: q-learning
def q_learning(env, n_episodes: int, alpha: float, eps: float, gamma: float, seed: int,
               max_steps: int = 10_000) -> TDResult:
    """Q-learning（离策略）：行为用 ε-贪心，目标用贪心 r + γ max_a' Q(s', a')。"""
    rng = make_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for ep in range(n_episodes):
        s = env.reset(seed=seed if ep == 0 else None)                 # 环境自己的随机数（打滑）也由 seed 固定
        for t in range(max_steps):
            a = epsilon_greedy(Q[s], eps, rng)                     # 行为策略：带探索
            s2, r, terminated, truncated, _ = env.step(a)
            target = r if terminated else r + gamma * Q[s2].max()  # 目标策略：贪心（假设以后不再犯错）
            Q[s, a] += alpha * (target - Q[s, a])
            returns[ep] += r
            s = s2
            if terminated or truncated:
                break
        lengths[ep] = t + 1
    return TDResult(Q, returns, lengths)
# snippet-end: q-learning


# snippet-begin: expected-sarsa
def expected_sarsa(env, n_episodes: int, alpha: float, eps: float, gamma: float, seed: int,
                   max_steps: int = 10_000) -> TDResult:
    """Expected SARSA：目标用 ε-贪心策略下 Q(s', ·) 的期望 Σ π(a'|s') Q(s', a')。"""
    rng = make_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for ep in range(n_episodes):
        s = env.reset(seed=seed if ep == 0 else None)                 # 环境自己的随机数（打滑）也由 seed 固定
        for t in range(max_steps):
            a = epsilon_greedy(Q[s], eps, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            v_next = epsilon_greedy_probs(Q[s2], eps) @ Q[s2]      # 对 a' 求期望，不再抽样
            target = r if terminated else r + gamma * v_next
            Q[s, a] += alpha * (target - Q[s, a])
            returns[ep] += r
            s = s2
            if terminated or truncated:
                break
        lengths[ep] = t + 1
    return TDResult(Q, returns, lengths)
# snippet-end: expected-sarsa


# snippet-begin: double-q
def double_q_learning(env, n_episodes: int, alpha: float, eps: float, gamma: float, seed: int,
                      max_steps: int = 10_000) -> TDResult:
    """Double Q-learning：两张表，一张选动作（argmax），另一张给这个动作打分，消除最大化偏差。"""
    rng = make_rng(seed)
    Q1 = np.zeros((env.n_states, env.n_actions))
    Q2 = np.zeros((env.n_states, env.n_actions))
    returns, lengths = np.zeros(n_episodes), np.zeros(n_episodes, dtype=int)
    for ep in range(n_episodes):
        s = env.reset(seed=seed if ep == 0 else None)                 # 环境自己的随机数（打滑）也由 seed 固定
        for t in range(max_steps):
            a = epsilon_greedy(Q1[s] + Q2[s], eps, rng)            # 行为：两张表相加后 ε-贪心
            s2, r, terminated, truncated, _ = env.step(a)
            if rng.random() < 0.5:
                QA, QB = Q1, Q2                                    # 抛硬币决定这次更新哪张表
            else:
                QA, QB = Q2, Q1
            a_star = greedy_action(QA[s2], rng)                    # QA 负责"选"
            target = r if terminated else r + gamma * QB[s2, a_star]  # QB 负责"评"
            QA[s, a] += alpha * (target - QA[s, a])
            returns[ep] += r
            s = s2
            if terminated or truncated:
                break
        lengths[ep] = t + 1
    return TDResult((Q1 + Q2) / 2, returns, lengths)
# snippet-end: double-q


METHODS = {
    "sarsa": sarsa,
    "q_learning": q_learning,
    "expected_sarsa": expected_sarsa,
    "double_q": double_q_learning,
}
METHOD_NAMES = {
    "sarsa": "SARSA",
    "q_learning": "Q-learning",
    "expected_sarsa": "Expected SARSA",
    "double_q": "Double Q-learning",
}


def run_control(method: str, env, n_episodes: int, alpha: float, eps: float, gamma: float,
                seed: int, max_steps: int = 10_000) -> TDResult:
    return METHODS[method](env, n_episodes, alpha, eps, gamma, seed, max_steps=max_steps)


def greedy_path(env, Q: np.ndarray, max_len: int = 100) -> List[int]:
    """从起点按 argmax Q 走（确定性环境；平局取编号最小的动作），返回经过的状态序列。

    超过 max_len 步还没到终点（例如原地打转）就停下，调用方可据此判断"贪心策略没学会"。
    """
    s, path = env.start, [env.start]
    for _ in range(max_len):
        if env.terminal[s]:
            break
        outs = env.P[s][int(np.argmax(Q[s]))]
        s = max(outs, key=lambda o: o[0])[1]
        path.append(s)
    return path


def path_return(env, path: List[int]) -> float:
    """贪心路径的回报（不打折）：掉下悬崖的那一步会把路径送回起点，这里按模型累加真实奖励。"""
    total = 0.0
    s = path[0]
    for s2 in path[1:]:
        # 在模型里找能从 s 到 s2 的动作对应的奖励
        rewards = [r for a in range(env.n_actions) for p, ss, r, _ in env.P[s][a] if ss == s2 and p > 0]
        total += max(rewards) if rewards else 0.0
        s = s2
    return total


def q_value_iteration(env, gamma: float, tol: float = 1e-10, max_iter: int = 100_000) -> np.ndarray:
    """有模型时的 Q* 值迭代（只用来给测试和页面提供"标准答案"）。"""
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(max_iter):
        V = Q.max(axis=1)
        Q_new = np.zeros_like(Q)
        for s in range(env.n_states):
            for a in range(env.n_actions):
                Q_new[s, a] = sum(p * (r + (0.0 if d else gamma * V[s2])) for p, s2, r, d in env.P[s][a])
        if np.max(np.abs(Q_new - Q)) < tol:
            return Q_new
        Q = Q_new
    return Q


def q_policy_evaluation(env, policy_probs: np.ndarray, gamma: float, tol: float = 1e-10,
                        max_iter: int = 100_000) -> np.ndarray:
    """有模型时计算给定（随机）策略的 Q^π：Q(s,a) = Σ p [r + γ Σ_a' π(a'|s') Q(s',a')]。"""
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(max_iter):
        V = (policy_probs * Q).sum(axis=1)
        Q_new = np.zeros_like(Q)
        for s in range(env.n_states):
            for a in range(env.n_actions):
                Q_new[s, a] = sum(p * (r + (0.0 if d else gamma * V[s2])) for p, s2, r, d in env.P[s][a])
        if np.max(np.abs(Q_new - Q)) < tol:
            return Q_new
        Q = Q_new
    return Q


def cliff_adjacent_steps(env, path: List[int]) -> int:
    """路径上有几步走在"紧挨悬崖"的那一行（悬崖正上方一行，不含起点列和终点列）。

    Q-learning 的最短路 = 10 步全贴着悬崖；SARSA 的安全路一般是 0。
    """
    cliff = [s for s in range(env.n_states) if env.cell(s) == "X"]
    if not cliff:
        return 0
    edge_row = env.to_rc(cliff[0])[0] - 1
    count = 0
    for s in path:
        r, c = env.to_rc(s)
        if r == edge_row and 0 < c < env.ncols - 1:
            count += 1
    return count


def falls_per_episode(returns: np.ndarray, lengths: np.ndarray, step_reward: float = -1.0,
                      pit_reward: float = -100.0) -> np.ndarray:
    """由回报和步数反推每个 episode 掉崖的次数：R = step·(L − f) + pit·f。"""
    return (returns - step_reward * lengths) / (pit_reward - step_reward)


# ---------------------------------------------------------------------------
# 3. 最大化偏差（Sutton & Barto 例 6.7）
# ---------------------------------------------------------------------------
# snippet-begin: max-bias
def maximization_bias_run(double: bool, n_episodes: int, seed: int, n_b_actions: int = 10,
                          alpha: float = 0.1, eps: float = 0.1, gamma: float = 1.0,
                          b_mean: float = -0.1, b_std: float = 1.0) -> np.ndarray:
    """状态 A 有"左/右"两个动作：右 → 立即结束（奖励 0）；左 → 状态 B（奖励 0）。
    B 有 n_b_actions 个动作，每个都立即结束，奖励 ~ N(b_mean, b_std²)。b_mean < 0，所以"向右"才是最优。

    返回 left[ep] ∈ {0, 1}：第 ep 个 episode 在 A 是否选了"左"。
    """
    rng = make_rng(seed)
    QA = [np.zeros(2), np.zeros(2)]                 # 状态 A：动作 0 = 左，1 = 右
    QB = [np.zeros(n_b_actions), np.zeros(n_b_actions)]
    left = np.zeros(n_episodes)
    for ep in range(n_episodes):
        qa = QA[0] + QA[1] if double else QA[0]
        a = epsilon_greedy(qa, eps, rng)
        left[ep] = float(a == 0)
        if a == 1:                                   # 向右：结束，奖励 0
            k = int(rng.random() < 0.5) if double else 0
            QA[k][1] += alpha * (0.0 - QA[k][1])
            continue
        # 向左：到 B，奖励 0。先更新 Q(A, 左)
        k = int(rng.random() < 0.5) if double else 0
        if double:
            b_star = greedy_action(QB[k], rng)                 # 用表 k 选 B 里最好的动作
            v_b = QB[1 - k][b_star]                            # 用另一张表打分
        else:
            v_b = QB[0].max()                                  # max 一堆有噪声的估计 → 偏高
        QA[k][0] += alpha * (0.0 + gamma * v_b - QA[k][0])
        # 在 B 里选动作、拿奖励、结束
        qb = QB[0] + QB[1] if double else QB[0]
        b = epsilon_greedy(qb, eps, rng)
        r = rng.normal(b_mean, b_std)
        k = int(rng.random() < 0.5) if double else 0
        QB[k][b] += alpha * (r - QB[k][b])
    return left
# snippet-end: max-bias


def max_of_noisy_estimates(n_actions: int, n_samples: int, seed: int, mean: float = -0.1,
                           std: float = 1.0, n_trials: int = 2000) -> Tuple[float, float]:
    """直观演示最大化偏差：每个动作的真值都是 mean，用 n_samples 个样本的平均当估计。

    返回 (E[max_a Q̂(a)], E[Q̂_2(argmax_a Q̂_1(a))])：前者偏高，后者（双估计）无偏。
    """
    rng = make_rng(seed)
    s1 = rng.normal(mean, std, size=(n_trials, n_actions, n_samples)).mean(axis=2)
    s2 = rng.normal(mean, std, size=(n_trials, n_actions, n_samples)).mean(axis=2)
    single = s1.max(axis=1).mean()
    double = s2[np.arange(n_trials), s1.argmax(axis=1)].mean()
    return float(single), float(double)


# ---------------------------------------------------------------------------
# 4. "开车回家"（Sutton & Barto 例 6.1）：MC 与 TD 的更新量对比
# ---------------------------------------------------------------------------
DRIVE_HOME = [
    # (状态, 已用时间 min, 预计还要 min)
    ("离开办公室", 0, 30),
    ("走到车旁，下雨了", 5, 35),
    ("下高速", 20, 15),
    ("辅路上跟在卡车后面", 30, 10),
    ("拐进家门口的街", 40, 3),
    ("到家", 43, 0),
]


def drive_home_updates(alpha: float = 1.0) -> Dict[str, np.ndarray]:
    """每个状态"预计总时长"的 MC 更新量与 TD(0) 更新量（γ = 1，奖励 = 每段实际用时）。"""
    elapsed = np.array([e for _, e, _ in DRIVE_HOME], dtype=float)
    remain = np.array([r for _, _, r in DRIVE_HOME], dtype=float)
    pred_total = elapsed + remain
    actual_total = elapsed[-1]
    n = len(DRIVE_HOME) - 1
    mc = alpha * (actual_total - pred_total[:n])      # MC：一律朝最终结果 43 分钟改
    td = alpha * (pred_total[1:] - pred_total[:n])    # TD：朝"下一站的预测"改
    return {"elapsed": elapsed, "remain": remain, "pred_total": pred_total, "mc": mc, "td": td}
