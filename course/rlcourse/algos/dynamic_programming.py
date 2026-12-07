"""第 03 课：动态规划（DP）——策略评估、策略改进、策略迭代、值迭代、广义策略迭代、异步 DP。

DP 需要**完整的环境模型**：每个 (s, a) 之后会以什么概率到哪个 s'、平均拿多少奖励。
本模块把模型统一存成"稀疏表"TabularMDP：

    next_s[s, a, k]  第 k 个可能的下一状态
    prob[s, a, k]    它的概率（不足 K 个结果时用概率 0 补齐）
    reward[s, a]     期望即时奖励 Σ_k p·r
    terminal[s]      终止状态（价值恒为 0）

网格世界（rlcourse.envs.GridWorld）用 from_gridworld 转换；第二个例子"停止线停车"
（make_stop_line_mdp）把 classic-pnc 第 15 课的双积分器停车问题离散成一张 (位置, 速度) 网格，
用来和 LQR 对照：已知模型的最优控制就是 DP。

记号与 Sutton & Barto 第 2 版第 4 章一致：V 状态价值、Q 动作价值、π 策略、γ 折扣、θ 收敛阈值。
策略可以是确定性的整数数组 pi[s]，也可以是随机策略矩阵 pi[s, a]（每行和为 1）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 模型：稀疏表形式的有限 MDP
# ---------------------------------------------------------------------------
@dataclass
class TabularMDP:
    next_s: np.ndarray                 # (S, A, K) int
    prob: np.ndarray                   # (S, A, K) float
    reward: np.ndarray                 # (S, A) float，期望即时奖励
    terminal: np.ndarray               # (S,) bool
    valid: Optional[np.ndarray] = None  # (S,) bool：真实存在的状态（网格世界的墙格为 False）
    info: Dict = field(default_factory=dict)

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(self.n_states, dtype=bool)

    @property
    def n_states(self) -> int:
        return self.reward.shape[0]

    @property
    def n_actions(self) -> int:
        return self.reward.shape[1]

    def transition_matrix(self, pi) -> np.ndarray:
        """策略 π 下的状态转移矩阵 P_π[s, s']（稠密，只用于小问题和测试）。"""
        pm = policy_matrix(pi, self.n_actions)
        S = self.n_states
        P = np.zeros((S, S))
        w = pm[:, :, None] * self.prob                    # (S, A, K)
        np.add.at(P, (np.repeat(np.arange(S), w.shape[1] * w.shape[2]), self.next_s.ravel()), w.ravel())
        return P


def from_gridworld(env) -> TabularMDP:
    """把 GridWorld 的 P[s][a] = [(p, s2, r, done)] 转成 TabularMDP。

    GridWorld 里"done=True"的转移恰好都是进入终止格（终点 G，或 pit_terminal 时的坑），
    所以只要让终止格的价值恒为 0，就和"终止后不再累计奖励"等价。
    """
    S, A = env.n_states, env.n_actions
    K = max(len(env.P[s][a]) for s in range(S) for a in range(A))
    next_s = np.tile(np.arange(S)[:, None, None], (1, A, K))
    prob = np.zeros((S, A, K))
    reward = np.zeros((S, A))
    for s in range(S):
        for a in range(A):
            for k, (p, s2, r, _done) in enumerate(env.P[s][a]):
                next_s[s, a, k] = s2
                prob[s, a, k] = p
                reward[s, a] += p * r
    return TabularMDP(next_s, prob, reward, env.terminal.copy() | env.wall, ~env.wall,
                      info={"kind": "grid", "nrows": env.nrows, "ncols": env.ncols})


def policy_matrix(pi, n_actions: int) -> np.ndarray:
    """确定性策略 pi[s] 或随机策略 pi[s, a] → 概率矩阵 (S, A)。"""
    pi = np.asarray(pi)
    if pi.ndim == 2:
        return pi.astype(float)
    pm = np.zeros((len(pi), n_actions))
    pm[np.arange(len(pi)), pi.astype(int)] = 1.0
    return pm


def uniform_policy(mdp: TabularMDP) -> np.ndarray:
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


# ---------------------------------------------------------------------------
# 一次"备份"：Q(s,a) = Σ_s' p(s'|s,a) [ r + γ V(s') ]
# ---------------------------------------------------------------------------
# snippet-begin: backup
def q_from_v(mdp: TabularMDP, V: np.ndarray, gamma: float) -> np.ndarray:
    """用模型往前看一步：Q(s,a) = r(s,a) + γ Σ_s' p(s'|s,a) V(s')。返回 (S, A)。"""
    V = np.where(mdp.terminal, 0.0, V)                     # 终止状态之后没有奖励了
    return mdp.reward + gamma * (mdp.prob * V[mdp.next_s]).sum(axis=-1)


def bellman_expectation(mdp, V, pi, gamma):
    """贝尔曼期望算子 (T^π V)(s) = Σ_a π(a|s) Q(s,a)。"""
    return (policy_matrix(pi, mdp.n_actions) * q_from_v(mdp, V, gamma)).sum(axis=1)


def bellman_optimality(mdp, V, gamma):
    """贝尔曼最优算子 (T V)(s) = max_a Q(s,a)。"""
    return q_from_v(mdp, V, gamma).max(axis=1)
# snippet-end: backup


# ---------------------------------------------------------------------------
# 策略评估
# ---------------------------------------------------------------------------
# snippet-begin: policy-evaluation
def policy_evaluation(mdp: TabularMDP, pi, gamma: float, theta: float = 1e-8,
                      max_sweeps: int = 100_000, V0: Optional[np.ndarray] = None,
                      record: bool = False):
    """迭代策略评估（同步版）：V_{k+1} = T^π V_k，直到 max|V_{k+1} − V_k| < θ。

    返回 (V, 扫描次数, 每次扫描的最大变化量[, 每次扫描后的 V 列表])。
    """
    V = np.zeros(mdp.n_states) if V0 is None else np.array(V0, dtype=float)
    deltas, hist = [], [V.copy()]
    for _ in range(max_sweeps):
        V_new = bellman_expectation(mdp, V, pi, gamma)     # 所有状态同时用"旧"的 V 更新
        V_new[mdp.terminal] = 0.0
        deltas.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if record:
            hist.append(V.copy())
        if deltas[-1] < theta:
            break
    out = (V, len(deltas), np.array(deltas))
    return out + (hist,) if record else out
# snippet-end: policy-evaluation


def evaluate_exact(mdp: TabularMDP, pi, gamma: float) -> np.ndarray:
    """直接解线性方程 (I − γ P_π) V = r_π（贝尔曼期望方程的矩阵形式），用作"标准答案"。

    γ = 1 时要求策略最终一定会到达终止状态（否则方程无唯一解）。
    """
    pm = policy_matrix(pi, mdp.n_actions)
    S = mdp.n_states
    r_pi = (pm * mdp.reward).sum(axis=1)
    P = mdp.transition_matrix(pm)
    M = np.eye(S) - gamma * P
    fixed = mdp.terminal | ~mdp.valid
    M[fixed] = 0.0
    M[fixed, fixed] = 1.0
    r_pi = np.where(fixed, 0.0, r_pi)               # 终止/墙格：方程就是 V(s) = 0
    return np.linalg.solve(M, r_pi)


def evaluate_sparse(mdp: TabularMDP, pi, gamma: float) -> np.ndarray:
    """大一点的 MDP（几千个状态）用稀疏矩阵解贝尔曼期望方程。要求 γ < 1 或策略必然终止。"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    pm = policy_matrix(pi, mdp.n_actions)
    S = mdp.n_states
    w = pm[:, :, None] * mdp.prob
    keep = ~mdp.terminal[mdp.next_s]                      # 进入终止状态的项价值为 0
    rows = np.repeat(np.arange(S), w.shape[1] * w.shape[2])
    P = sp.csr_matrix(((w * keep).ravel(), (rows, mdp.next_s.ravel())), shape=(S, S))
    r_pi = (pm * mdp.reward).sum(axis=1)
    r_pi[mdp.terminal] = 0.0
    P = sp.diags((~mdp.terminal).astype(float)) @ P
    return spla.spsolve((sp.identity(S, format="csc") - gamma * P).tocsc(), r_pi)


# ---------------------------------------------------------------------------
# 策略改进与策略迭代
# ---------------------------------------------------------------------------
# snippet-begin: greedy
def greedy_policy(mdp: TabularMDP, V: np.ndarray, gamma: float,
                  old: Optional[np.ndarray] = None, tol: float = 1e-9) -> np.ndarray:
    """策略改进：π'(s) = argmax_a Q(s,a)。

    若给出旧策略 old，并且旧动作和最优动作一样好（差距 < tol），就保留旧动作——
    否则几个同样好的动作来回切换，策略迭代会"停不下来"。
    """
    Q = q_from_v(mdp, V, gamma)
    best = Q.argmax(axis=1)
    if old is not None:
        old = np.asarray(old, dtype=int)
        keep = Q[np.arange(len(old)), old] >= Q.max(axis=1) - tol
        best = np.where(keep, old, best)
    return best
# snippet-end: greedy


# snippet-begin: policy-iteration
def policy_iteration(mdp: TabularMDP, gamma: float, theta: float = 1e-10, pi0=None,
                     max_iter: int = 1000, exact: bool = False):
    """策略迭代：评估 → 改进 → 评估 → 改进 …… 直到策略不再变化。

    pi0 缺省为均匀随机策略。评估默认用迭代法，并从上一轮的 V 热启动（统计扫描次数用）；
    exact=True 时直接解线性方程。
    返回 (V*, π*, history)，history[k] = {"pi": π_k, "V": V^{π_k}, "sweeps": 评估 π_k 用的扫描次数}。
    """
    pi = uniform_policy(mdp) if pi0 is None else np.asarray(pi0)
    V = np.zeros(mdp.n_states)
    history = []
    for _ in range(max_iter):
        if exact:                                          # 第 1 步：策略评估
            V, sweeps = evaluate_exact(mdp, pi, gamma), 0
        else:
            V, sweeps, _ = policy_evaluation(mdp, pi, gamma, theta, V0=V)
        history.append({"pi": np.array(pi), "V": V.copy(), "sweeps": sweeps})
        old = pi if np.ndim(pi) == 1 else None
        new_pi = greedy_policy(mdp, V, gamma, old=old)     # 第 2 步：策略改进
        if old is not None and np.array_equal(new_pi, old):
            break                                          # 策略稳定 → 已经最优
        pi = new_pi
    return V, np.asarray(pi), history
# snippet-end: policy-iteration


# ---------------------------------------------------------------------------
# 值迭代（同步 / 原地）
# ---------------------------------------------------------------------------
# snippet-begin: value-iteration
def value_iteration(mdp: TabularMDP, gamma: float, theta: float = 1e-8, max_iter: int = 100_000,
                    V0: Optional[np.ndarray] = None, record: bool = False):
    """值迭代：V_{k+1}(s) = max_a Σ_s' p(s'|s,a)[r + γ V_k(s')]，直到 max|ΔV| < θ。

    返回 (V, 贪心策略, 每轮最大变化量[, 每轮之后的 V 列表（含 V_0）])。
    """
    V = np.zeros(mdp.n_states) if V0 is None else np.array(V0, dtype=float)
    V[mdp.terminal] = 0.0
    deltas, hist = [], [V.copy()]
    for _ in range(max_iter):
        V_new = bellman_optimality(mdp, V, gamma)          # 评估一步 + 立刻取 max（改进）
        V_new[mdp.terminal] = 0.0
        deltas.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if record:
            hist.append(V.copy())
        if deltas[-1] < theta:
            break
    pi = greedy_policy(mdp, V, gamma)
    out = (V, pi, np.array(deltas))
    return out + (hist,) if record else out
# snippet-end: value-iteration


# snippet-begin: in-place
def value_iteration_inplace(mdp: TabularMDP, gamma: float, order: Sequence[int] | str = "forward",
                            theta: float = 1e-8, max_sweeps: int = 100_000,
                            rng: Optional[np.random.Generator] = None, record: bool = False,
                            V0: Optional[np.ndarray] = None):
    """原地（异步、Gauss-Seidel 式）值迭代：一个状态算完立刻写回，后面的状态马上用上新值。

    order："forward" 按编号 0,1,2…；"backward" 倒序；"random" 每次扫描随机打乱（需 rng）；
    或直接给一个状态顺序。V0 为初值（缺省全 0）。返回 (V, 每次扫描的最大变化量[, 每次扫描后的 V 列表])。
    """
    S = mdp.n_states
    V = np.zeros(S) if V0 is None else np.array(V0, dtype=float)
    V[mdp.terminal] = 0.0
    states = [s for s in range(S) if mdp.valid[s] and not mdp.terminal[s]]
    deltas, hist = [], []
    for _ in range(max_sweeps):
        if isinstance(order, str):
            seq = {"forward": states, "backward": states[::-1]}.get(order)
            if seq is None:
                seq = list(rng.permutation(states))
        else:
            seq = list(order)
        delta = 0.0
        for s in seq:
            q = mdp.reward[s] + gamma * (mdp.prob[s] * np.where(mdp.terminal, 0.0, V)[mdp.next_s[s]]).sum(-1)
            v_new = q.max()
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new                                   # 立刻写回（与同步版的区别就在这一行）
        deltas.append(delta)
        if record:
            hist.append(V.copy())
        if delta < theta:
            break
    return (V, np.array(deltas), hist) if record else (V, np.array(deltas))
# snippet-end: in-place


# ---------------------------------------------------------------------------
# 广义策略迭代：每次改进之间做 m 次评估扫描（m=1 就是值迭代，m→∞ 就是策略迭代）
# ---------------------------------------------------------------------------
# snippet-begin: gpi
def modified_policy_iteration(mdp: TabularMDP, gamma: float, m: int, theta: float = 1e-8,
                              max_iter: int = 100_000):
    """修正策略迭代（广义策略迭代 GPI 的一种）：改进一次，评估 m 次扫描。

    返回 (V, π, 改进次数, 扫描总次数)。扫描次数把"贪心 + 第一次评估"算作 1 次
    （它们是同一次 Q 的计算），所以 m=1 时与值迭代逐轮完全相同。
    """
    V = np.zeros(mdp.n_states)
    sweeps = 0
    for it in range(1, max_iter + 1):
        Q = q_from_v(mdp, V, gamma)
        pi = Q.argmax(axis=1)                              # 改进：对当前 V 贪心
        V_new = Q.max(axis=1)                              # = T^π V，第 1 次评估扫描
        V_new[mdp.terminal] = 0.0
        sweeps += 1
        residual = float(np.max(np.abs(V_new - V)))       # 贝尔曼最优残差 ‖TV − V‖
        if residual < theta:
            return V_new, pi, it, sweeps
        V = V_new
        for _ in range(m - 1):                             # 再做至多 m−1 次评估扫描（策略固定）
            V_eval = bellman_expectation(mdp, V, pi, gamma)
            V_eval[mdp.terminal] = 0.0
            sweeps += 1
            change = float(np.max(np.abs(V_eval - V)))
            V = V_eval
            if change < theta:                             # 这个策略已经评估准了，提前结束
                break
    return V, pi, max_iter, sweeps
# snippet-end: gpi


def count_policy_iteration(mdp, gamma, theta=1e-8):
    """策略迭代的统计：(改进轮数, 评估扫描总次数)。"""
    _, _, hist = policy_iteration(mdp, gamma, theta=theta)
    return len(hist), int(sum(h["sweeps"] for h in hist))


def bellman_residual(mdp, V, gamma) -> float:
    """‖T V − V‖∞：V 离"满足贝尔曼最优方程"还差多少。"""
    r = bellman_optimality(mdp, V, gamma) - V
    r[mdp.terminal | ~mdp.valid] = 0.0
    return float(np.max(np.abs(r)))


# ---------------------------------------------------------------------------
# 网格世界：策略的结局分析（到终点 / 掉坑的概率、平均步数）
# ---------------------------------------------------------------------------
def grid_policy_outcomes(env, pi) -> Dict[str, float]:
    """从起点出发、按确定性策略 pi 走，用吸收马尔可夫链精确算出：
    到达终点的概率、掉进坑（pit_terminal=True）的概率、到结束为止的平均步数。"""
    S = env.n_states
    trans = [s for s in range(S) if not env.terminal[s] and not env.wall[s]]
    idx = {s: i for i, s in enumerate(trans)}
    n = len(trans)
    Qm = np.zeros((n, n))
    to_goal = np.zeros(n)
    to_pit = np.zeros(n)
    for s in trans:
        for p, s2, _r, done in env.P[s][int(pi[s])]:
            if done:
                if env.cell(s2) == "G":
                    to_goal[idx[s]] += p
                else:
                    to_pit[idx[s]] += p
            else:
                Qm[idx[s], idx[s2]] += p
    I = np.eye(n)
    try:
        N = np.linalg.solve(I - Qm, np.column_stack([to_goal, to_pit, np.ones(n)]))
    except np.linalg.LinAlgError:
        return {"p_goal": 0.0, "p_pit": 0.0, "steps": float("inf")}
    i0 = idx[env.start]
    return {"p_goal": float(N[i0, 0]), "p_pit": float(N[i0, 1]), "steps": float(N[i0, 2])}


def most_likely_path(env, pi, max_len: int = 80) -> List[int]:
    """从起点按策略走、每步取最可能的结果，得到"典型路径"（只用于画图）。"""
    s, path = env.start, [env.start]
    for _ in range(max_len):
        if env.terminal[s]:
            break
        s = max(env.P[s][int(pi[s])], key=lambda o: o[0])[1]
        path.append(s)
        if len(path) > 3 and path[-1] == path[-3]:
            break
    return path


# ---------------------------------------------------------------------------
# 例 2：停止线停车（classic-pnc 第 15 课的双积分器）离散成 (位置, 速度) 网格
# ---------------------------------------------------------------------------
@dataclass
class StopLineConfig:
    dt: float = 0.5            # 决策周期 s
    s_min: float = -70.0       # 位置 s：相对停止线，线前为负，m
    s_max: float = 10.0
    ds: float = 1.0
    v_min: float = 0.0         # 速度 m/s：车不会倒着开，速度减到 0 就停住
    v_max: float = 14.0
    dv: float = 0.5
    a_min: float = -6.0        # 可选加速度 m/s²
    a_max: float = 3.0
    da: float = 0.25
    q_s: float = 0.01          # 每步代价 q_s s² + q_v v² + r a²（与 classic-pnc 第 15 课相同）
    q_v: float = 0.1
    r: float = 1.0
    line_weight: float = 0.0   # 越线重罚：再加 line_weight · max(s, 0)²（0 = 和 LQR 完全相同的价格表）
    noise: float = 0.0         # 以概率 noise 实际加速度偏 ±noise_acc（各一半）：坡度、执行误差
    noise_acc: float = 1.0
    gamma: float = 0.98

    @property
    def s_grid(self):
        return np.round(np.arange(self.s_min, self.s_max + 1e-9, self.ds), 6)

    @property
    def v_grid(self):
        return np.round(np.arange(self.v_min, self.v_max + 1e-9, self.dv), 6)

    @property
    def actions(self):
        return np.round(np.arange(self.a_min, self.a_max + 1e-9, self.da), 6)


def double_integrator(dt: float):
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt * dt], [dt]])
    return A, B


# snippet-begin: stop-line
def _interp_weights(x, grid):
    """一维线性插值：x 落在 grid[i] 与 grid[i+1] 之间 → (i, i+1, 权重)。超出范围就夹到边界。"""
    x = np.clip(x, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    t = (x - grid[i]) / (grid[i + 1] - grid[i])
    return i, i + 1, t


def stop_line_step(cfg: StopLineConfig, s, v, a):
    """双积分器一步（零阶保持）：v' = v + a·dt，s' = s + (v + v')/2·dt（速度没减到 0 时就是 s + v·dt + a·dt²/2）。
    速度减到 0 就停住（v' 不小于 0）。注意：一步之内速度就减到 0 时，这里仍按 (v + 0)/2·dt 算位移，
    比真实的零阶保持位移 v²/(2|a|) 略大（低速最后一步多算一点）；DP 与 LQR 的仿真用的是同一个模型，对比结论不受影响。"""
    v2 = np.maximum(v + a * cfg.dt, 0.0)
    return s + 0.5 * (v + v2) * cfg.dt, v2


def stop_line_cost(cfg: StopLineConfig, s, v, a):
    """每步代价（奖励取负号）：q_s s² + q_v v² + r a² + line_weight · max(s,0)²。"""
    return cfg.q_s * s ** 2 + cfg.q_v * v ** 2 + cfg.r * a ** 2 + cfg.line_weight * np.maximum(s, 0.0) ** 2


def make_stop_line_mdp(cfg: StopLineConfig) -> TabularMDP:
    """把连续的 (s, v) 离散成网格：下一状态落在格点之间时，按双线性插值的权重
    "分摊"到周围 4 个格点上——权重就是转移概率。每步奖励 = −每步代价（stop_line_cost）。"""
    sg, vg, acts = cfg.s_grid, cfg.v_grid, cfg.actions
    ns, nv, A = len(sg), len(vg), len(acts)
    S_, V_ = np.meshgrid(sg, vg, indexing="ij")            # 状态编号 = i_s * nv + i_v
    s, v = S_.ravel(), V_.ravel()
    outcomes = [(1.0, 0.0)]
    if cfg.noise > 0:
        outcomes = [(1 - cfg.noise, 0.0), (cfg.noise / 2, cfg.noise_acc), (cfg.noise / 2, -cfg.noise_acc)]
    K = 4 * len(outcomes)
    next_s = np.zeros((ns * nv, A, K), dtype=np.int64)
    prob = np.zeros((ns * nv, A, K))
    reward = np.zeros((ns * nv, A))
    for j, a in enumerate(acts):
        reward[:, j] = -stop_line_cost(cfg, s, v, a)
        for o, (po, w) in enumerate(outcomes):
            s2, v2 = stop_line_step(cfg, s, v, a + w)
            i0, i1, ts = _interp_weights(s2, sg)
            k0, k1, tv = _interp_weights(v2, vg)
            corners = [(i0, k0, (1 - ts) * (1 - tv)), (i0, k1, (1 - ts) * tv),
                       (i1, k0, ts * (1 - tv)), (i1, k1, ts * tv)]
            for c, (ii, kk, wt) in enumerate(corners):
                next_s[:, j, 4 * o + c] = ii * nv + kk
                prob[:, j, 4 * o + c] = po * wt
    return TabularMDP(next_s, prob, reward, np.zeros(ns * nv, dtype=bool),
                      info={"kind": "stop_line", "cfg": cfg, "shape": (ns, nv)})
# snippet-end: stop-line


def interp_value(cfg: StopLineConfig, V: np.ndarray, s, v):
    """在网格上双线性插值 V(s, v)（s, v 可以是数组）。"""
    sg, vg = cfg.s_grid, cfg.v_grid
    Vg = V.reshape(len(sg), len(vg))
    i0, i1, ts = _interp_weights(np.asarray(s, float), sg)
    k0, k1, tv = _interp_weights(np.asarray(v, float), vg)
    return ((1 - ts) * (1 - tv) * Vg[i0, k0] + (1 - ts) * tv * Vg[i0, k1]
            + ts * (1 - tv) * Vg[i1, k0] + ts * tv * Vg[i1, k1])


def dp_action(cfg: StopLineConfig, V: np.ndarray, s: float, v: float) -> float:
    """连续状态下用 DP 的价值表选动作：往前看一步，argmax_a [ r(s,a) + γ E V(s') ]。"""
    acts = cfg.actions
    outcomes = [(1.0, 0.0)]
    if cfg.noise > 0:
        outcomes = [(1 - cfg.noise, 0.0), (cfg.noise / 2, cfg.noise_acc), (cfg.noise / 2, -cfg.noise_acc)]
    q = -stop_line_cost(cfg, s, v, acts)
    for po, w in outcomes:
        s2, v2 = stop_line_step(cfg, s, v, acts + w)
        q = q + cfg.gamma * po * interp_value(cfg, V, s2, v2)
    return float(acts[int(np.argmax(q))])


def solve_stop_line(cfg: StopLineConfig):
    """用策略迭代（稀疏线性方程做精确评估）解停车 MDP。返回 (V, π[下标], 改进轮数)。"""
    mdp = make_stop_line_mdp(cfg)
    pi = np.full(mdp.n_states, int(np.argmin(np.abs(cfg.actions))))   # π_0：一直 a = 0
    for it in range(1, 200):
        V = evaluate_sparse(mdp, pi, cfg.gamma)
        new = greedy_policy(mdp, V, cfg.gamma, old=pi, tol=1e-9)
        if np.array_equal(new, pi):
            return V, pi, it
        pi = new
    return V, pi, it


# snippet-begin: lqr
def discounted_lqr(cfg: StopLineConfig, iters: int = 5000):
    """带折扣的离散 LQR：min Σ γ^k (x'Qx + u'Ru)。黎卡提递推（classic-pnc 第 15 课）里
    把 A、B 换成 √γA、√γB 即可。返回 (K, P)，最优控制 u = −Kx，最优代价 x'Px。"""
    A, B = double_integrator(cfg.dt)
    Q = np.diag([cfg.q_s, cfg.q_v])
    R = np.array([[cfg.r]])
    g = cfg.gamma
    P = Q.copy()
    for _ in range(iters):
        K = np.linalg.solve(R + g * B.T @ P @ B, g * B.T @ P @ A)
        P_new = Q + g * A.T @ P @ A - g * A.T @ P @ B @ K
        if np.max(np.abs(P_new - P)) < 1e-12:
            P = P_new
            break
        P = P_new
    K = np.linalg.solve(R + g * B.T @ P @ B, g * B.T @ P @ A)
    return K, P
# snippet-end: lqr


def rollout_stop_line(cfg: StopLineConfig, controller, s0: float, v0: float, steps: int = 40):
    """从 (s0, v0) 出发按 controller(s, v) → a 开 steps 步（无噪声，真实连续动力学）。
    返回 dict：t、s、v、a（a 比 s、v 少一个点）、二次代价 J = Σ(q_s s² + q_v v² + r a²)
    （LQR 的价格表，不含越线项，便于两种控制器比较）、折扣代价、最远越线距离。"""
    s, v = s0, v0
    S, Vv, Aa = [s], [v], []
    cost = dcost = 0.0
    for k in range(steps):
        a = float(controller(s, v))
        c = cfg.q_s * s ** 2 + cfg.q_v * v ** 2 + cfg.r * a ** 2
        cost += c
        dcost += cfg.gamma ** k * c
        s, v = stop_line_step(cfg, s, v, a)
        S.append(s)
        Vv.append(v)
        Aa.append(a)
    return {"t": np.arange(steps + 1) * cfg.dt, "s": np.array(S), "v": np.array(Vv),
            "a": np.array(Aa), "cost": cost, "dcost": dcost, "overshoot": float(max(0.0, max(S)))}
