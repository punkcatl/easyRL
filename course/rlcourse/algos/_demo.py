"""示例课（lessons/_demo_template）用的两个小算法：ε-greedy 赌博机、值迭代。

正式课程会在自己的模块里实现完整版本（01 课 bandits.py、03 课 dynamic_programming.py）。
snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取。
"""
from __future__ import annotations

import numpy as np

from rlcourse.envs import GaussianBandit, GridWorld


# snippet-begin: eps-greedy
def run_eps_greedy(bandit: GaussianBandit, eps: float, alpha: float | None, steps: int,
                   rng: np.random.Generator):
    """ε-greedy + 增量式价值估计。alpha=None 用样本平均 1/N，否则用常数步长。"""
    k = bandit.k
    Q = np.zeros(k)          # 每个臂的价值估计 Q(a)
    N = np.zeros(k)          # 每个臂被拉的次数
    rewards = np.zeros(steps)
    optimal = np.zeros(steps)
    for t in range(steps):
        if rng.random() < eps:
            a = int(rng.integers(k))                              # 探索：随机拉一个
        else:
            a = int(rng.choice(np.flatnonzero(Q == Q.max())))      # 利用：拉当前最好的（平局随机）
        r = bandit.pull(a)
        N[a] += 1
        step = 1.0 / N[a] if alpha is None else alpha
        Q[a] += step * (r - Q[a])                                  # 新估计 = 旧估计 + 步长 × 误差
        rewards[t] = r
        optimal[t] = float(a == bandit.optimal_action)
    return rewards, optimal
# snippet-end: eps-greedy


# snippet-begin: value-iteration
def value_iteration(env: GridWorld, gamma: float, tol: float = 1e-8, max_iter: int = 10_000):
    """值迭代：V(s) ← max_a Σ p (r + γ V(s'))，直到最大变化量 < tol。返回 (V, 贪心策略, 每轮变化量)。"""
    V = np.zeros(env.n_states)
    deltas = []
    for _ in range(max_iter):
        Q = np.zeros((env.n_states, env.n_actions))
        for s in range(env.n_states):
            for a in range(env.n_actions):
                Q[s, a] = sum(p * (r + (0.0 if done else gamma * V[s2]))
                              for p, s2, r, done in env.P[s][a])
        V_new = Q.max(axis=1)
        deltas.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if deltas[-1] < tol:
            break
    return V, Q.argmax(axis=1), np.array(deltas)
# snippet-end: value-iteration


def greedy_path(env: GridWorld, policy, max_len: int = 60):
    """从起点按贪心策略走（确定性地取最可能的转移），返回经过的状态序列。"""
    s, path = env.start, [env.start]
    for _ in range(max_len):
        if env.terminal[s]:
            break
        outs = env.P[s][int(policy[s])]
        s = max(outs, key=lambda o: o[0])[1]
        path.append(s)
    return path
