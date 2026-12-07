"""第 04 课：蒙特卡洛（Monte Carlo, MC）方法。

不需要环境模型 p(s'|s,a)：只要能"把一个回合完整跑完"，就用回报 G_t 的样本平均来估计价值。

本模块包含：
- discounted_returns         从后往前算每一步的回报 G_t
- EpisodeSampler             在 GridWorld 上按给定（随机）策略快速采样回合（只用 P 来"掷骰子"，算法看不到 P）
- mc_prediction              首次访问 / 每次访问 MC 预测（估计 V^π）
- mc_control_es              MC 控制：探索性起点（exploring starts）
- mc_control_eps_soft        MC 控制：同策略 ε-soft（ε-greedy）
- mc_control_off_policy      MC 控制：离策略 + 加权重要性采样
- ordinary_is / weighted_is  普通 / 加权重要性采样估计（逐回合的运行估计）
- exact_v_pi, value_iteration_q  小网格上的"标准答案"（用模型精确求解，只用来对照）

约定：一个回合记作 states=[S_0..S_{T-1}]、actions=[A_0..A_{T-1}]、rewards=[R_1..R_T]，
rewards[t] 是在 S_t 做 A_t 之后拿到的奖励。

控制算法用的"任务"接口（Blackjack 见 monte_carlo_blackjack.py）：
    task.n_states, task.n_actions
    task.episode(rng, act, start=None) -> (states, actions, rewards)
        act(s) -> a；start=(s0, a0) 时从指定状态、指定第一个动作开始（探索性起点）
    task.random_start(rng) -> (s0, a0)
    task.decision_states  需要做决策的状态编号（用于提取贪心策略）
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from rlcourse.envs import GridWorld

Episode = Tuple[List[int], List[int], List[float]]


# ---------------------------------------------------------------------------
# 回报
# ---------------------------------------------------------------------------
# snippet-begin: returns
def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """G_t = R_{t+1} + γ G_{t+1}，从最后一步往前算（G_T = 0）。"""
    G = np.zeros(len(rewards))
    g = 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        G[t] = g
    return G
# snippet-end: returns


# ---------------------------------------------------------------------------
# 网格世界上的回合采样（比 env.step 快约 10 倍：预先抽好均匀随机数）
# ---------------------------------------------------------------------------
class EpisodeSampler:
    """按随机策略 policy[s, a] = π(a|s) 在 GridWorld 上采样完整回合。

    只用 env.P 来"模拟环境掷骰子"，MC 算法本身拿到的只有 (状态, 动作, 奖励) 序列。
    """

    def __init__(self, env: GridWorld, policy: np.ndarray, max_steps: int = 1000):
        self.env = env
        self.max_steps = max_steps
        self.pi_cum = np.cumsum(policy, axis=1).tolist()
        self.out_cum, self.out_s, self.out_r, self.out_d = [], [], [], []
        for s in range(env.n_states):
            cs, ss, rs, ds = [], [], [], []
            for a in range(env.n_actions):
                outs = env.P[s][a]
                cs.append(np.cumsum([o[0] for o in outs]).tolist())
                ss.append([o[1] for o in outs])
                rs.append([o[2] for o in outs])
                ds.append([o[3] for o in outs])
            self.out_cum.append(cs)
            self.out_s.append(ss)
            self.out_r.append(rs)
            self.out_d.append(ds)

    @staticmethod
    def _pick(cum, u):
        for i, c in enumerate(cum):
            if u < c:
                return i
        return len(cum) - 1

    def sample(self, rng: np.random.Generator) -> Episode:
        u = rng.random(2 * self.max_steps).tolist()
        s = self.env.start
        states, actions, rewards = [], [], []
        for t in range(self.max_steps):
            a = self._pick(self.pi_cum[s], u[2 * t])
            k = self._pick(self.out_cum[s][a], u[2 * t + 1])
            states.append(s)
            actions.append(a)
            rewards.append(self.out_r[s][a][k])
            done = self.out_d[s][a][k]
            s = self.out_s[s][a][k]
            if done:
                break
        return states, actions, rewards


# ---------------------------------------------------------------------------
# MC 预测
# ---------------------------------------------------------------------------
# snippet-begin: mc-prediction
def mc_prediction(episodes: Sequence[Episode], n_states: int, gamma: float = 1.0,
                  first_visit: bool = True, checkpoints: Sequence[int] = ()):
    """MC 预测：用回报的样本平均估计 V^π(s)。

    first_visit=True：每个回合里只用状态 s 第一次出现时的回报；False：每次出现都用。
    返回 (V, N, history)：N[s] 是参与平均的回报个数；history[i] 是看完 checkpoints[i] 个回合时的 V。
    """
    V = np.zeros(n_states)          # V(s)：回报的平均值
    N = np.zeros(n_states)          # N(s)：已经平均了多少个回报
    marks = set(checkpoints)
    history = []
    for k, (states, _, rewards) in enumerate(episodes, start=1):
        first_t = {}
        for t, s in enumerate(states):
            first_t.setdefault(s, t)                 # 记下每个状态第一次出现的时刻
        G = 0.0
        for t in reversed(range(len(states))):       # 从回合末尾往前，顺手算出 G_t
            G = rewards[t] + gamma * G
            s = states[t]
            if first_visit and first_t[s] != t:
                continue                             # 首次访问：只认第一次出现
            N[s] += 1
            V[s] += (G - V[s]) / N[s]                # 增量式平均：V ← V + (G − V)/N
        if k in marks:
            history.append(V.copy())
    return V, N, np.array(history)
# snippet-end: mc-prediction


# ---------------------------------------------------------------------------
# MC 控制
# ---------------------------------------------------------------------------
def _greedy(Qs: np.ndarray) -> int:
    """argmax，平局取编号小的动作（Blackjack 里 0 = 停牌）。"""
    return int(np.argmax(Qs))


def greedy_policy(Q: np.ndarray) -> np.ndarray:
    return np.argmax(Q, axis=1).astype(np.int8)


# snippet-begin: mc-es
def mc_control_es(task, n_episodes: int, rng: np.random.Generator,
                  checkpoints: Sequence[int] = ()):
    """MC 控制 + 探索性起点（ES）：每个回合从随机 (s, a) 出发，之后按当前贪心策略走。"""
    Q = np.zeros((task.n_states, task.n_actions))
    N = np.zeros((task.n_states, task.n_actions))
    marks, snaps = set(checkpoints), []
    act = lambda s: _greedy(Q[s])                         # 当前策略：对 Q 贪心
    for k in range(1, n_episodes + 1):
        states, actions, rewards = task.episode(rng, act, start=task.random_start(rng))
        G = 0.0
        seen = {(s, a): t for t, (s, a) in reversed(list(enumerate(zip(states, actions))))}
        for t in reversed(range(len(states))):
            G = rewards[t] + G                            # γ = 1（回合制任务）
            s, a = states[t], actions[t]
            if seen[(s, a)] != t:
                continue                                  # 首次访问 (s, a)
            N[s, a] += 1
            Q[s, a] += (G - Q[s, a]) / N[s, a]            # 策略评估：Q 取回报平均
            # 策略改进不用单独写：act() 每次都对最新的 Q 取 argmax
        if k in marks:
            snaps.append(Q.copy())
    return Q, snaps
# snippet-end: mc-es


# snippet-begin: mc-eps-soft
def mc_control_eps_soft(task, n_episodes: int, eps: float, rng: np.random.Generator,
                        checkpoints: Sequence[int] = ()):
    """同策略 MC 控制：用 ε-greedy（一种 ε-soft 策略）既产生数据、又被改进。"""
    nA = task.n_actions
    Q = np.zeros((task.n_states, nA))
    N = np.zeros((task.n_states, nA))
    marks, snaps = set(checkpoints), []

    def act(s):
        if rng.random() < eps:
            return int(rng.integers(nA))                  # 以 ε 的概率随机探索
        return _greedy(Q[s])                              # 否则选当前最好的动作

    for k in range(1, n_episodes + 1):
        states, actions, rewards = task.episode(rng, act)
        G = 0.0
        seen = {(s, a): t for t, (s, a) in reversed(list(enumerate(zip(states, actions))))}
        for t in reversed(range(len(states))):
            G = rewards[t] + G
            s, a = states[t], actions[t]
            if seen[(s, a)] != t:
                continue
            N[s, a] += 1
            Q[s, a] += (G - Q[s, a]) / N[s, a]
        if k in marks:
            snaps.append(Q.copy())
    return Q, snaps
# snippet-end: mc-eps-soft


# snippet-begin: mc-off-policy
def mc_control_off_policy(task, n_episodes: int, rng: np.random.Generator,
                          checkpoints: Sequence[int] = ()):
    """离策略 MC 控制（Sutton & Barto 5.7 节）：行为策略 b 均匀随机，目标策略 π 对 Q 贪心，
    用加权重要性采样 C(s,a) 累计权重。"""
    nA = task.n_actions
    Q = np.zeros((task.n_states, nA))
    C = np.zeros((task.n_states, nA))                     # 累计重要性权重（加权 IS 的分母）
    marks, snaps = set(checkpoints), []
    act_b = lambda s: int(rng.integers(nA))               # 行为策略 b(a|s) = 1/|A|
    for k in range(1, n_episodes + 1):
        states, actions, rewards = task.episode(rng, act_b)
        G, W = 0.0, 1.0
        for t in reversed(range(len(states))):
            G = rewards[t] + G
            s, a = states[t], actions[t]
            C[s, a] += W
            Q[s, a] += W / C[s, a] * (G - Q[s, a])        # 加权平均的增量形式
            if a != _greedy(Q[s]):
                break                                     # π(a|s)=0，更早的步骤权重都为 0
            W *= nA                                       # W ← W · π(a|s)/b(a|s) = W · 1/(1/|A|)
        if k in marks:
            snaps.append(Q.copy())
    return Q, snaps
# snippet-end: mc-off-policy


# ---------------------------------------------------------------------------
# 重要性采样估计
# ---------------------------------------------------------------------------
# snippet-begin: importance-sampling
def ordinary_is(rho: np.ndarray, G: np.ndarray) -> np.ndarray:
    """普通重要性采样：前 n 个回合的估计 = Σ ρ_i G_i / n（无偏，方差可能很大）。"""
    n = np.arange(1, len(G) + 1)
    return np.cumsum(rho * G) / n


def weighted_is(rho: np.ndarray, G: np.ndarray) -> np.ndarray:
    """加权重要性采样：Σ ρ_i G_i / Σ ρ_i（有偏但一致，方差小得多）。分母为 0 时记 0。"""
    num, den = np.cumsum(rho * G), np.cumsum(rho)
    out = np.zeros(len(G))
    np.divide(num, den, out=out, where=den > 0)
    return out
# snippet-end: importance-sampling


def one_state_loop_is(n_episodes: int, rng: np.random.Generator, p_left_b: float = 0.5,
                      p_continue: float = 0.9):
    """Sutton & Barto 例 5.5"无限方差"：只有一个状态 s。
    动作"左"：以 p_continue 回到 s（奖励 0），否则结束（奖励 +1）；动作"右"：直接结束（奖励 0）。
    目标策略 π 总是"左"（真值 v_π(s) = 1），行为策略 b 以 p_left_b 选"左"。
    返回每个回合的 (ρ, G)。用解析抽样一次生成全部回合（每步结束概率固定 → 回合长度服从几何分布）。
    """
    p_end_left = p_left_b * (1 - p_continue)          # 这一步选左且结束
    p_end = p_end_left + (1 - p_left_b)               # 这一步结束（选右，或选左后结束）
    L = rng.geometric(p_end, size=n_episodes)         # 回合长度（步数）
    ended_left = rng.random(n_episodes) < p_end_left / p_end
    # ended_left：L 步全选"左"，ρ = (1/p_left_b)^L，G = 1；否则最后一步选了"右"，π(右)=0 → ρ = 0
    rho = np.where(ended_left, (1.0 / p_left_b) ** L.astype(float), 0.0)
    G = ended_left.astype(float)
    return rho, G


# ---------------------------------------------------------------------------
# 标准答案（用模型精确求解，仅用于对照与测试）
# ---------------------------------------------------------------------------
def exact_v_pi(env: GridWorld, policy: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """解线性方程 (I − γ P_π) V = r_π（只在非终止、非墙状态上），终止状态 V = 0。"""
    T, R = env.matrices()
    P_pi = np.einsum("sa,ast->st", policy, T)
    r_pi = np.einsum("sa,as->s", policy, R)
    live = np.flatnonzero(~env.terminal & ~env.wall)
    A = np.eye(len(live)) - gamma * P_pi[np.ix_(live, live)]
    V = np.zeros(env.n_states)
    V[live] = np.linalg.solve(A, r_pi[live])
    return V


def expected_visits(env: GridWorld, policy: np.ndarray) -> np.ndarray:
    """每个回合里各状态的期望访问次数 η(s)：η = e_起点 + η P_π（只在活状态之间转移）。
    归一化后 μ = η / Σ η 就是"同策略状态分布"，用来给估计误差加权。"""
    T, _ = env.matrices()
    P_pi = np.einsum("sa,ast->st", policy, T)
    live = np.flatnonzero(~env.terminal & ~env.wall)
    e = (live == env.start).astype(float)
    eta = np.zeros(env.n_states)
    eta[live] = np.linalg.solve(np.eye(len(live)) - P_pi[np.ix_(live, live)].T, e)
    return eta


def weighted_rms(V_hat: np.ndarray, V_true: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """按状态分布 μ 加权的均方根误差 sqrt(Σ μ(s) (V̂(s) − V(s))²)。V_hat 可以是 (..., n_states)。"""
    return np.sqrt(np.sum(mu * (np.asarray(V_hat) - V_true) ** 2, axis=-1))


def value_iteration_q(env: GridWorld, gamma: float = 1.0, tol: float = 1e-10, max_iter: int = 10_000):
    """值迭代求 Q*（第 03 课的方法），返回 (Q*, 贪心策略)。"""
    T, R = env.matrices()
    live = ~env.terminal & ~env.wall
    V = np.zeros(env.n_states)
    for _ in range(max_iter):
        Q = R + gamma * np.einsum("ast,t->as", T, V)
        V_new = np.where(live, Q.max(axis=0), 0.0)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = (R + gamma * np.einsum("ast,t->as", T, V)).T
    return Q, Q.argmax(axis=1)


def eps_greedy_probs(greedy: np.ndarray, n_actions: int, eps: float) -> np.ndarray:
    """确定性策略 → ε-greedy 概率表 π(a|s)。"""
    pi = np.full((len(greedy), n_actions), eps / n_actions)
    pi[np.arange(len(greedy)), greedy] += 1.0 - eps
    return pi


# ---------------------------------------------------------------------------
# 本课用的停车场预测实验
# ---------------------------------------------------------------------------
PARKING_KW = dict(step_reward=-1.0, goal_reward=0.0, pit_reward=-20.0, pit_terminal=True, slip=0.1)


def parking_setup(eps: float = 0.3):
    """停车场网格（打滑 0.1，禁停区 −20 并结束），被评估的策略 = 最优策略加 ε 随机。
    返回 (env, policy[s,a], 真值 V_pi)。γ = 1，误入禁停区那一步记 −20（代替 −1），所以 V(s) = −(期望步数) − 19·P(误入禁停区)。"""
    env = GridWorld("parking", **PARKING_KW)
    _, greedy = value_iteration_q(env, 1.0)
    policy = eps_greedy_probs(greedy, env.n_actions, eps)
    return env, policy, exact_v_pi(env, policy, 1.0)


def run_prediction(seed: int, n_episodes: int, checkpoints: Sequence[int], eps: float = 0.3):
    """一个 seed：采样 n_episodes 个回合，同一批回合分别做首次访问 / 每次访问 MC。

    返回 dict：hist_first/hist_every (n_ckpt, n_states)、N_first/N_every、start_returns（每个回合的 G_0）。
    """
    env, policy, _ = parking_setup(eps)
    sampler = EpisodeSampler(env, policy)
    rng = np.random.default_rng(seed)
    episodes = [sampler.sample(rng) for _ in range(n_episodes)]
    _, Nf, hf = mc_prediction(episodes, env.n_states, 1.0, True, checkpoints)
    _, Ne, he = mc_prediction(episodes, env.n_states, 1.0, False, checkpoints)
    G0 = np.array([sum(r) for _, _, r in episodes])
    lengths = np.array([len(r) for _, _, r in episodes])
    return {"hist_first": hf.astype(np.float32), "hist_every": he.astype(np.float32),
            "N_first": Nf, "N_every": Ne, "start_returns": G0, "lengths": lengths}
