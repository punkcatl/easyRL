"""第 06 课：n 步回报与资格迹 TD(λ)。

内容（snippet 标记供页面 pp.CodeFile(..., snippet=...) 截取）：
- 19 状态随机游走（Sutton & Barto 例 7.1）：轨迹生成、真值；
- 预测：n 步 TD、离线 λ-回报（前向视角）、TD(λ)（后向视角，累积迹 / 替换迹，在线或离线）；
- n 步回报 / λ-回报作为 v_π(s) 估计量的偏差与方差（精确计算 + 抽样）；
- 有风网格世界（例 6.5）：n 步 SARSA、SARSA(λ)（累积迹 / 替换迹）。

约定：预测实验里随机游走的轨迹与价值估计无关（策略固定），所以同一个 seed 的轨迹
可以先生成好，再喂给不同的 (n, λ, α)——"公共随机数"，让不同参数之间的比较更公平。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 19 状态随机游走
# ---------------------------------------------------------------------------
# 状态 0 和 N+1 是终止状态；1..N 是非终止状态，从中间 (N+1)//2 出发，每步等概率左/右。
# 走出左端奖励 -1，走出右端奖励 +1，其余 0；γ = 1。真值 v(i) = 2i/(N+1) - 1。

Episode = Tuple[np.ndarray, np.ndarray]  # (states[0..T], rewards[1..T])，rewards[k] 是 R_{k+1}


def random_walk_true_values(n_states: int = 19) -> np.ndarray:
    """长度 n_states+2 的真值数组（两端终止状态为 0）。"""
    v = np.zeros(n_states + 2)
    i = np.arange(1, n_states + 1)
    v[1:-1] = 2.0 * i / (n_states + 1) - 1.0
    return v


def random_walk_episode(rng: np.random.Generator, n_states: int = 19,
                        start: Optional[int] = None) -> Episode:
    """生成一条随机游走轨迹：states = [S_0, ..., S_T]，rewards = [R_1, ..., R_T]。"""
    s = (n_states + 1) // 2 if start is None else start
    states = [s]
    while 0 < s < n_states + 1:
        s += 1 if rng.random() < 0.5 else -1
        states.append(s)
    states = np.array(states)
    rewards = np.zeros(len(states) - 1)
    rewards[-1] = 1.0 if states[-1] == n_states + 1 else -1.0
    return states, rewards


def random_walk_episodes(seed: int, n_episodes: int, n_states: int = 19) -> List[Episode]:
    rng = np.random.default_rng(seed)
    return [random_walk_episode(rng, n_states) for _ in range(n_episodes)]


def rms_error(V: np.ndarray, v_true: np.ndarray) -> float:
    """非终止状态上的均方根误差。"""
    return float(np.sqrt(np.mean((V[1:-1] - v_true[1:-1]) ** 2)))


# ---------------------------------------------------------------------------
# n 步 TD 预测（Sutton & Barto 7.1 节伪代码）
# ---------------------------------------------------------------------------
# snippet-begin: nstep-td
def nstep_td_episode(V: np.ndarray, states, rewards, n: int, alpha: float, gamma: float = 1.0):
    """在一条轨迹上做 n 步 TD 更新（原地修改 V）。

    时刻 τ 的目标是 n 步回报
        G_{τ:τ+n} = R_{τ+1} + γR_{τ+2} + … + γ^{n-1}R_{τ+n} + γ^n V(S_{τ+n})，
    若 τ+n ≥ T（轨迹先结束了），就只把奖励加到底，不再自举（等于 MC 回报）。
    """
    T = len(rewards)
    for t in range(T + n - 1):          # t：当前时刻；τ = t-n+1：被更新的时刻
        tau = t - n + 1
        if tau < 0:
            continue                    # 还没攒够 n 步奖励，先往前走
        if tau >= T:
            break
        end = min(tau + n, T)
        G = 0.0
        for i in range(tau, end):       # rewards[i] 就是 R_{i+1}
            G += gamma ** (i - tau) * rewards[i]
        if tau + n < T:
            G += gamma ** n * V[states[tau + n]]  # 自举：用 n 步之后的估计补上"剩下的部分"
        s = states[tau]
        V[s] += alpha * (G - V[s])      # 与 TD(0)、MC 完全同一个形状
    return V
# snippet-end: nstep-td


# ---------------------------------------------------------------------------
# λ-回报（前向视角）
# ---------------------------------------------------------------------------
# snippet-begin: lambda-return
def lambda_returns(V: np.ndarray, states, rewards, lam: float, gamma: float = 1.0) -> np.ndarray:
    """整条轨迹每个时刻的 λ-回报 G_t^λ（V 在这条轨迹上固定不变）。

    用递推式 G_t^λ = R_{t+1} + γ[(1-λ) V(S_{t+1}) + λ G_{t+1}^λ]，从后往前算，
    终止时刻 G_T^λ = 0 且 V(终止) = 0。
    """
    T = len(rewards)
    G = np.zeros(T)
    g_next = 0.0                                  # G_T^λ = 0
    for t in range(T - 1, -1, -1):
        v_next = 0.0 if t + 1 == T else V[states[t + 1]]
        g_next = rewards[t] + gamma * ((1 - lam) * v_next + lam * g_next)
        G[t] = g_next
    return G


def offline_lambda_return_episode(V: np.ndarray, states, rewards, lam: float, alpha: float,
                                  gamma: float = 1.0, sequential: bool = True):
    """离线 λ-回报算法：轨迹结束后，用本轨迹开始时的 V 算出所有目标 G_t^λ，再逐个更新
        V(S_t) ← V(S_t) + α[G_t^λ - V(S_t)]，t = 0, 1, …, T-1。
    sequential=False 时括号里的 V(S_t) 也用轨迹开始时的值、增量全部攒起来再加——
    这个版本与"离线 TD(λ) + 累积迹"逐位相等（前向视角 = 后向视角）。"""
    G = lambda_returns(V, states, rewards, lam, gamma)
    V0 = V.copy()
    dV = np.zeros_like(V)
    for t in range(len(rewards)):
        s = states[t]
        if sequential:
            V[s] += alpha * (G[t] - V[s])
        else:
            dV[s] += alpha * (G[t] - V0[s])
    if not sequential:
        V += dV
    return V
# snippet-end: lambda-return


def nstep_return(V: np.ndarray, states, rewards, t: int, n: int, gamma: float = 1.0) -> float:
    """单个 n 步回报 G_{t:t+n}（n ≥ T-t 时就是 MC 回报 G_t）。"""
    T = len(rewards)
    end = min(t + n, T)
    G = sum(gamma ** (i - t) * rewards[i] for i in range(t, end))
    if t + n < T:
        G += gamma ** n * V[states[t + n]]
    return float(G)


def lambda_weights(lam: float, remaining: int) -> np.ndarray:
    """λ-回报对 G_{t:t+1}, …, G_{t:t+remaining-1}, G_t（MC）的权重，和为 1。"""
    k = np.arange(1, remaining)
    w = (1 - lam) * lam ** (k - 1)
    return np.append(w, lam ** (remaining - 1))


# ---------------------------------------------------------------------------
# TD(λ)：后向视角，资格迹
# ---------------------------------------------------------------------------
# snippet-begin: td-lambda
def td_lambda_episode(V: np.ndarray, states, rewards, lam: float, alpha: float,
                      gamma: float = 1.0, trace: str = "accumulating", online: bool = True):
    """表格 TD(λ)。每一步：
        δ_t = R_{t+1} + γ V(S_{t+1}) - V(S_t)       （TD 误差，和 TD(0) 一样）
        e  ← γλ e；  e(S_t) ← e(S_t) + 1（累积迹）或 = 1（替换迹）
        V  ← V + α δ_t e                            （所有状态按"资格"分摊 δ_t）
    online=False 时把增量攒到轨迹结束再加（离线 TD(λ)，与离线 λ-回报完全等价）。
    """
    e = np.zeros_like(V)                  # 资格迹：每个状态"对现在的误差负多少责"
    dV = np.zeros_like(V)
    T = len(rewards)
    for t in range(T):
        s, s2 = states[t], states[t + 1]
        v_next = 0.0 if t + 1 == T else V[s2]       # 终止状态价值为 0
        delta = rewards[t] + gamma * v_next - V[s]
        e *= gamma * lam                            # 所有迹按 γλ 衰减
        if trace == "accumulating":
            e[s] += 1.0
        elif trace == "replacing":
            e[s] = 1.0
        else:
            raise ValueError(trace)
        if online:
            V += alpha * delta * e
        else:
            dV += alpha * delta * e
    if not online:
        V += dV
    return V
# snippet-end: td-lambda


def run_prediction(method: str, episodes: Sequence[Episode], param: float, alpha: float,
                   n_states: int = 19, gamma: float = 1.0) -> np.ndarray:
    """在一组轨迹上依次学习，返回每条轨迹结束后的 RMS 误差（长度 = 轨迹数）。

    method："nstep"（param = n）、"lambda_return"（离线 λ-回报，param = λ）、
    "td_acc" / "td_rep"（在线 TD(λ)，累积/替换迹，param = λ）。
    """
    v_true = random_walk_true_values(n_states)
    V = np.zeros(n_states + 2)
    errs = np.zeros(len(episodes))
    with np.errstate(over="ignore", invalid="ignore"):   # 大 α 下可能发散，下面统一记为 inf
        return _run_prediction(method, episodes, param, alpha, gamma, V, v_true, errs)


def _run_prediction(method, episodes, param, alpha, gamma, V, v_true, errs):
    for k, (states, rewards) in enumerate(episodes):
        if method == "nstep":
            nstep_td_episode(V, states, rewards, int(param), alpha, gamma)
        elif method == "lambda_return":
            offline_lambda_return_episode(V, states, rewards, param, alpha, gamma)
        elif method == "td_acc":
            td_lambda_episode(V, states, rewards, param, alpha, gamma, "accumulating")
        elif method == "td_rep":
            td_lambda_episode(V, states, rewards, param, alpha, gamma, "replacing")
        else:
            raise ValueError(method)
        if not np.all(np.isfinite(V)):
            errs[k:] = np.inf
            break
        errs[k] = rms_error(V, v_true)
    return errs


# ---------------------------------------------------------------------------
# 偏差与方差：n 步回报、λ-回报作为 v_π(s) 的估计量
# ---------------------------------------------------------------------------
# snippet-begin: bias-variance
def nstep_return_moments(V: np.ndarray, start: int, n: int, n_states: int = 19):
    """随机游走上 n 步回报 G_{0:n}（从 start 出发、γ=1）的精确均值与方差。

    n 步之内走出右端得 +1、左端得 -1（不再自举）；否则 G = V(S_n)。
    用"走了 k 步后位置的概率分布"逐步推进，不需要抽样。
    """
    p = np.zeros(n_states + 2)
    p[start] = 1.0
    p_left = p_right = 0.0
    for _ in range(n):
        q = np.zeros_like(p)
        q[2:] += 0.5 * p[1:-1]            # 向右
        q[:-2] += 0.5 * p[1:-1]           # 向左
        p_left += q[0]
        p_right += q[-1]
        q[0] = q[-1] = 0.0
        p = q
    mean = p_right - p_left + float(p @ V)
    second = p_right + p_left + float(p @ V ** 2)
    return mean, second - mean ** 2
# snippet-end: bias-variance


def sample_lambda_return_stats(V: np.ndarray, start: int, lams: Sequence[float], n_samples: int,
                               seed: int, n_states: int = 19):
    """抽样估计 λ-回报 G_0^λ 的均值与方差（每个 λ 用同一批轨迹）。返回 (means, vars)。

    沿一条轨迹（T 步）：G_{0:k} = V(S_k)（k < T），k ≥ T 时为 MC 回报 G = R_T，所以
        G_0^λ = (1-λ) Σ_{k=1}^{T-1} λ^{k-1} V(S_k) + λ^{T-1} G。
    """
    rng = np.random.default_rng(seed)
    lams = np.asarray(lams, dtype=float)
    vals = np.zeros((n_samples, len(lams)))
    for i in range(n_samples):
        states, rewards = random_walk_episode(rng, n_states, start)
        T = len(rewards)
        vk = V[states[1:T]]                               # V(S_1..S_{T-1})
        k = np.arange(1, T)
        with np.errstate(divide="ignore", invalid="ignore"):
            pw = np.where(lams[:, None] == 0.0, (k[None, :] == 1).astype(float),
                          lams[:, None] ** (k[None, :] - 1))
            tail = np.where(lams == 0.0, float(T == 1), lams ** (T - 1))
        vals[i] = (1 - lams) * (pw @ vk) + tail * rewards[-1]
    return vals.mean(axis=0), vals.var(axis=0)


# ---------------------------------------------------------------------------
# 有风网格世界（Sutton & Barto 例 6.5）
# ---------------------------------------------------------------------------
class WindyGridWorld:
    """7×10 网格，每列有向上的风（格数 = WIND[col]），每步奖励 -1，到达 G 结束。

    动作 0 上、1 右、2 下、3 左。风按"出发格所在列"计算，越界就贴边。
    最短路径 15 步。确定性环境：随机性只来自 ε-greedy 探索。
    """

    WIND = (0, 0, 0, 1, 1, 1, 2, 2, 1, 0)

    def __init__(self, nrows: int = 7, ncols: int = 10, start=(3, 0), goal=(3, 7),
                 wind: Sequence[int] = WIND, step_reward: float = -1.0, goal_reward: float = 0.0):
        self.nrows, self.ncols = nrows, ncols
        self.wind = tuple(wind)
        self.n_states, self.n_actions = nrows * ncols, 4
        self.start = start[0] * ncols + start[1]
        self.goal = goal[0] * ncols + goal[1]
        self.step_reward, self.goal_reward = step_reward, goal_reward
        d = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        self.next_state = np.zeros((self.n_states, 4), dtype=np.int64)
        for s in range(self.n_states):
            r, c = divmod(s, ncols)
            for a, (dr, dc) in enumerate(d):
                r2 = min(max(r + dr - self.wind[c], 0), nrows - 1)
                c2 = min(max(c + dc, 0), ncols - 1)
                self.next_state[s, a] = r2 * ncols + c2

    def to_rc(self, s: int):
        return divmod(int(s), self.ncols)

    def step(self, s: int, a: int):
        """返回 (s2, r, terminated)。"""
        s2 = int(self.next_state[s, a])
        if s2 == self.goal:
            return s2, self.step_reward + self.goal_reward, True
        return s2, self.step_reward, False

    def shortest_path_length(self) -> int:
        """广度优先搜索求最短步数（验证用）。"""
        dist = {self.start: 0}
        frontier = [self.start]
        while frontier:
            nxt = []
            for s in frontier:
                for a in range(4):
                    s2 = int(self.next_state[s, a])
                    if s2 not in dist:
                        dist[s2] = dist[s] + 1
                        nxt.append(s2)
            frontier = nxt
        return dist[self.goal]


def eps_greedy(Q: np.ndarray, s: int, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))   # 平局随机


def greedy_path(env: WindyGridWorld, Q: np.ndarray, max_len: int = 100) -> List[int]:
    """从起点按 argmax Q 走（平局取编号最小的动作），返回经过的状态序列。"""
    s, path = env.start, [env.start]
    for _ in range(max_len):
        if s == env.goal:
            break
        s, _, _ = env.step(s, int(np.argmax(Q[s])))
        path.append(s)
    return path


# snippet-begin: sarsa-lambda
def sarsa_lambda(env: WindyGridWorld, lam: float, alpha: float, max_steps: int, seed: int,
                 eps: float = 0.1, gamma: float = 1.0, trace: str = "replacing"):
    """SARSA(λ)：把 TD(λ) 的资格迹搬到 Q(s,a) 上。按总环境步数 max_steps 截止。

        δ = R + γ Q(S',A') - Q(S,A)
        E ← γλ E；  E(S,A) += 1（累积迹）或 = 1（替换迹）
        Q ← Q + α δ E
    返回 (Q, 每个 episode 结束时的累计步数, 每个 episode 的步数)。
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    ends, lengths = [], []
    t_total = 0
    while t_total < max_steps:
        E = np.zeros_like(Q)                   # 每个 episode 开始时清零
        s = env.start
        a = eps_greedy(Q, s, eps, rng)
        n = 0
        while t_total < max_steps:
            s2, r, done = env.step(s, a)
            t_total += 1
            n += 1
            if done:
                delta = r - Q[s, a]            # 终止：没有下一个 Q
            else:
                a2 = eps_greedy(Q, s2, eps, rng)
                delta = r + gamma * Q[s2, a2] - Q[s, a]
            if trace == "accumulating":
                E[s, a] += 1.0
            elif trace == "replacing":
                E[s, a] = 1.0
            else:
                raise ValueError(trace)
            Q += alpha * delta * E             # 所有走过的 (s,a) 一起分摊 δ
            E *= gamma * lam                   # 衰减，为下一步做准备
            if done:
                ends.append(t_total)
                lengths.append(n)
                break
            if not np.isfinite(delta):         # 发散保护（累积迹 + 大 α 时可能出现）
                return Q, np.array(ends), np.array(lengths)
            s, a = s2, a2
    return Q, np.array(ends), np.array(lengths)
# snippet-end: sarsa-lambda


# snippet-begin: nstep-sarsa
def nstep_sarsa(env: WindyGridWorld, n: int, alpha: float, max_steps: int, seed: int,
                eps: float = 0.1, gamma: float = 1.0):
    """n 步 SARSA（Sutton & Barto 7.2 节）：目标 G = R_{τ+1}+…+γ^{n-1}R_{τ+n}+γ^n Q(S_{τ+n},A_{τ+n})。"""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    ends, lengths = [], []
    t_total = 0
    while t_total < max_steps:
        S, A, R = [env.start], [eps_greedy(Q, env.start, eps, rng)], [0.0]  # R[0] 占位
        T = np.inf
        t = 0
        while True:
            if t < T:
                if t_total >= max_steps:
                    return Q, np.array(ends), np.array(lengths)
                s2, r, done = env.step(S[t], A[t])
                t_total += 1
                S.append(s2)
                R.append(r)
                if done:
                    T = t + 1
                    ends.append(t_total)
                    lengths.append(T)
                else:
                    A.append(eps_greedy(Q, s2, eps, rng))
            tau = t - n + 1
            if tau >= 0:
                G = sum(gamma ** (i - tau - 1) * R[i] for i in range(tau + 1, int(min(tau + n, T)) + 1))
                if tau + n < T:
                    G += gamma ** n * Q[S[tau + n], A[tau + n]]
                Q[S[tau], A[tau]] += alpha * (G - Q[S[tau], A[tau]])
            if tau == T - 1:
                break
            t += 1
    return Q, np.array(ends), np.array(lengths)
# snippet-end: nstep-sarsa


def episodes_vs_steps(ends: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """把"每个 episode 结束时的累计步数"变成"到第 x 步为止完成了几个 episode"。"""
    return np.searchsorted(np.asarray(ends), grid, side="right").astype(float)


# ---------------------------------------------------------------------------
# 一次 episode 的"功劳分配"（直觉一节的示意图）
# ---------------------------------------------------------------------------
def first_episode_credit(env: WindyGridWorld, seed: int, n: int, lam: float, alpha: float = 1.0):
    """奖励只在终点 +1 时（其余 0），Q 全 0、随机策略走一条 episode 后，
    n 步 SARSA 与 SARSA(λ)（替换迹，离线）分别更新了哪些 (s,a)。返回 (path, actions, dQ_n, dQ_lam)。

    此时一步 SARSA 只更新到达终点前的最后一个 (s,a)；n 步更新最后 n 个；
    SARSA(λ) 按 λ^k 衰减地更新所有走过的 (s,a)。
    """
    rng = np.random.default_rng(seed)
    s, path, acts = env.start, [env.start], []
    while s != env.goal:
        a = int(rng.integers(4))
        s = int(env.next_state[s, a])
        acts.append(a)
        path.append(s)
    T = len(acts)
    rewards = np.zeros(T)
    rewards[-1] = 1.0
    dq_n = np.zeros((env.n_states, 4))
    for tau in range(T):                       # Q 全 0，所有 n 步回报只看奖励
        if tau + n >= T:
            dq_n[path[tau], acts[tau]] = alpha * 1.0
    dq_l = np.zeros((env.n_states, 4))
    e = np.zeros((env.n_states, 4))
    for t in range(T):
        e *= lam
        e[path[t], acts[t]] = 1.0
        if t == T - 1:
            dq_l += alpha * rewards[t] * e     # 只有最后一步 δ ≠ 0
    return np.array(path), np.array(acts), dq_n, dq_l


def trace_demo(visits: Sequence[int], T: int, lam: float, gamma: float = 1.0):
    """某个状态在 visits 这些时刻被访问时，它的累积迹与替换迹随时间的变化（每步先衰减再加）。"""
    acc = np.zeros(T)
    rep = np.zeros(T)
    ea = er = 0.0
    vs = set(visits)
    for t in range(T):
        ea *= gamma * lam
        er *= gamma * lam
        if t in vs:
            ea += 1.0
            er = 1.0
        acc[t], rep[t] = ea, er
    return acc, rep
