"""第 15 课（上）：表格 Dyna —— Dyna-Q 与 Dyna-Q+，迷宫实验（Sutton & Barto 例 8.1–8.3）。

Dyna 的三件事（每走一步真实环境都做一遍）：
  1. 直接 RL：用真实的一步经验做 Q-learning 更新；
  2. 模型学习：把 (s, a) → (r, s', 终止) 记进表格模型（确定性环境，记最后一次看到的结果）；
  3. 规划：从"见过的 (s, a)"里随机抽 n 次，用模型生成假想经验，再做 n 次 Q-learning 更新。
n = 0 就是普通的 Q-learning（第 05 课）。

Dyna-Q+：规划时给"很久没在真实环境里试过"的 (s, a) 加探索奖励 κ√τ（τ = 距上次真实尝试的步数），
并允许规划考虑从未试过的动作（模型假设它"原地不动、奖励 0"），用来应对环境变化。

迷宫用 rlcourse.envs.GridWorld 的地图格式描述（'#' 墙、'S' 起点、'G' 终点），
到达终点奖励 +1、其余 0，到终点后回到起点开始下一个 episode。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rlcourse.envs import GridWorld

# Sutton & Barto 图 8.2 的 Dyna 迷宫（6×9），最短路径 14 步
DYNA_MAZE = [
    ".......#G",
    "..#....#.",
    "S.#....#.",
    "..#......",
    ".....#...",
    ".........",
]
# 例 8.2 阻塞迷宫：一开始右侧有缺口；1000 步后缺口挪到左侧（原来的路被堵）
BLOCKING_BEFORE = [
    "........G",
    ".........",
    ".........",
    "########.",
    ".........",
    "...S.....",
]
BLOCKING_AFTER = [
    "........G",
    ".........",
    ".........",
    ".########",
    ".........",
    "...S.....",
]
# 例 8.3 捷径迷宫：一开始只有左侧缺口；3000 步后右侧再开一个更近的缺口
SHORTCUT_BEFORE = BLOCKING_AFTER
SHORTCUT_AFTER = [
    "........G",
    ".........",
    ".........",
    ".#######.",
    ".........",
    "...S.....",
]

MAZES = {
    "blocking": (BLOCKING_BEFORE, BLOCKING_AFTER, 1000, 3000),   # (变化前, 变化后, 变化时刻, 总步数)
    "shortcut": (SHORTCUT_BEFORE, SHORTCUT_AFTER, 3000, 6000),
}


class TabularMaze:
    """确定性迷宫的快速版本：next_s[s, a]、reward[s, a]、done[s, a] 三张表（由 GridWorld.P 生成）。"""

    def __init__(self, layout: Sequence[str]):
        g = GridWorld(layout, step_reward=0.0, goal_reward=1.0)
        self.grid = g
        self.n_states, self.n_actions = g.n_states, g.n_actions
        self.start = g.start
        self.nrows, self.ncols = g.nrows, g.ncols
        self.next_s = np.zeros((self.n_states, 4), dtype=np.int64)
        self.reward = np.zeros((self.n_states, 4))
        self.done = np.zeros((self.n_states, 4), dtype=bool)
        for s in range(self.n_states):
            for a in range(4):
                (p, s2, r, d), = g.P[s][a]
                self.next_s[s, a], self.reward[s, a], self.done[s, a] = s2, r, d

    def step(self, s: int, a: int) -> Tuple[int, float, bool]:
        return int(self.next_s[s, a]), float(self.reward[s, a]), bool(self.done[s, a])

    def shortest_path(self) -> int:
        """BFS 求起点到终点的最短步数（检查地图、作参考线）。"""
        dist = {self.start: 0}
        frontier = [self.start]
        while frontier:
            nxt = []
            for s in frontier:
                for a in range(4):
                    s2, _, d = self.step(s, a)
                    if s2 not in dist:
                        dist[s2] = dist[s] + 1
                        if d:
                            return dist[s2]
                        nxt.append(s2)
            frontier = nxt
        return -1


def _argmax_random(q_row, rng) -> int:
    """argmax，平局随机打破（Q 全为 0 时随机走，而不是总往"上"走）。"""
    m = max(q_row)
    best = [i for i, v in enumerate(q_row) if v == m]
    return best[0] if len(best) == 1 else best[rng.randrange(len(best))]


# snippet-begin: dyna-q
class DynaQ:
    """表格 Dyna-Q / Dyna-Q+。Q 和模型都用 Python 列表存（比 numpy 标量索引快）。"""

    def __init__(self, n_states: int, n_actions: int = 4, alpha: float = 0.1, gamma: float = 0.95,
                 eps: float = 0.1, n_planning: int = 5, kappa: float = 0.0, seed: int = 0):
        self.nA = n_actions
        self.alpha, self.gamma, self.eps = alpha, gamma, eps
        self.n_planning, self.kappa = n_planning, kappa      # kappa > 0 即 Dyna-Q+
        self.rng = random.Random(seed)                       # 标准库随机数：标量抽样比 numpy 快约 10 倍
        self.Q = [[0.0] * n_actions for _ in range(n_states)]
        self.model: Dict[Tuple[int, int], Tuple[float, int, bool]] = {}   # (s,a) -> (r, s', 终止)
        self.seen: List[Tuple[int, int]] = []                # 见过的 (s,a)，规划时均匀抽样
        self.seen_states: List[int] = []
        self.last_tried: Dict[Tuple[int, int], int] = {}     # Dyna-Q+：上次真实尝试的时刻
        self.t = 0                                           # 真实环境步数
        self.n_updates = 0                                   # Q 更新总次数（真实 + 规划）

    def act(self, s: int) -> int:
        """ε-greedy 行为策略。"""
        if self.rng.random() < self.eps:
            return self.rng.randrange(self.nA)
        return _argmax_random(self.Q[s], self.rng)

    def q_update(self, s, a, r, s2, done):
        """一步 Q-learning：Q(s,a) += α [r + γ max Q(s',·) − Q(s,a)]。真实经验和假想经验用同一个公式。"""
        target = r if done else r + self.gamma * max(self.Q[s2])
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])
        self.n_updates += 1

    def observe(self, s, a, r, s2, done):
        """真实环境走了一步之后：① 直接 RL  ② 更新模型  ③ 规划 n 步。"""
        self.t += 1
        self.q_update(s, a, r, s2, done)                     # ① 直接 RL
        if (s, a) not in self.model:                          # ② 模型学习（确定性：记住结果）
            self.seen.append((s, a))
            if all((s, b) not in self.model for b in range(self.nA)):
                self.seen_states.append(s)
        self.model[(s, a)] = (r, s2, done)
        self.last_tried[(s, a)] = self.t
        self.plan()                                           # ③ 规划

    def plan(self):
        rng, model = self.rng, self.model
        for _ in range(self.n_planning):
            if self.kappa > 0:
                # Dyna-Q+：从见过的状态里抽 s，动作 a 可以是从未试过的（模型假设"原地不动、奖励 0"）
                s = self.seen_states[rng.randrange(len(self.seen_states))]
                a = rng.randrange(self.nA)
                r, s2, done = model.get((s, a), (0.0, s, False))
                tau = self.t - self.last_tried.get((s, a), 0)
                r = r + self.kappa * math.sqrt(tau)            # 探索奖励 κ√τ
            else:
                s, a = self.seen[rng.randrange(len(self.seen))]
                r, s2, done = model[(s, a)]
            self.q_update(s, a, r, s2, done)
# snippet-end: dyna-q

    def greedy_policy(self) -> np.ndarray:
        return np.array([int(np.argmax(q)) for q in self.Q])

    def q_array(self) -> np.ndarray:
        return np.array(self.Q)


# snippet-begin: run-maze
def run_dyna_maze(n_planning: int, seed: int, n_episodes: int = 50, layout: Sequence[str] = DYNA_MAZE,
                  alpha: float = 0.1, gamma: float = 0.95, eps: float = 0.1, kappa: float = 0.0,
                  snapshot_episode: Optional[int] = 2, max_steps_per_episode: int = 100_000) -> dict:
    """例 8.1：在迷宫里跑 n_episodes 个 episode，返回每个 episode 的步数。

    snapshot_episode：在这个 episode 的第 SNAP_AT 步保存一份 Q 表快照（对应 Sutton 图 8.3
    "第二个 episode 走到一半时"的策略对比）。
    """
    env = TabularMaze(layout)
    agent = DynaQ(env.n_states, alpha=alpha, gamma=gamma, eps=eps, n_planning=n_planning,
                  kappa=kappa, seed=seed)
    steps, snapshot = [], None
    for ep in range(1, n_episodes + 1):
        s, k = env.start, 0
        while True:
            a = agent.act(s)
            s2, r, done = env.step(s, a)
            agent.observe(s, a, r, s2, done)
            s, k = s2, k + 1
            if snapshot_episode == ep and k == SNAP_AT:
                snapshot = agent.q_array()
            if done or k >= max_steps_per_episode:
                break
        if snapshot_episode == ep and snapshot is None:
            snapshot = agent.q_array()
        steps.append(k)
    return {"steps": np.array(steps), "Q": agent.q_array(), "Q_snap": snapshot,
            "n_updates": agent.n_updates, "n_real": agent.t}
# snippet-end: run-maze


#: 快照时刻：第 2 个 episode 的第 SNAP_AT 步（Sutton 图 8.3 的"第二个 episode 走到一半"）
SNAP_AT = 20


# snippet-begin: run-changing
def run_changing_maze(maze: str, n_planning: int, kappa: float, seed: int, alpha: float = 0.1,
                      gamma: float = 0.95, eps: float = 0.1) -> np.ndarray:
    """例 8.2 / 8.3：迷宫在某一时刻改变，返回每个真实时间步的累计奖励（长度 = 总步数）。

    阻塞迷宫变化时，智能体可能正站在新砌的墙里（原缺口那一格）：这时把它送回起点，
    否则墙格在 GridWorld 里是"自环 + 终止"，会产生一条假的终止经验并被记进模型。
    """
    before, after, t_change, total = MAZES[maze]
    env_a, env_b = TabularMaze(before), TabularMaze(after)
    agent = DynaQ(env_a.n_states, alpha=alpha, gamma=gamma, eps=eps, n_planning=n_planning,
                  kappa=kappa, seed=seed)
    cum = np.zeros(total)
    s, total_r = env_a.start, 0.0
    for t in range(total):
        env = env_a if t < t_change else env_b
        if t == t_change and env_b.grid.wall[s]:
            s = env_b.start
        a = agent.act(s)
        s2, r, done = env.step(s, a)
        agent.observe(s, a, r, s2, done)
        total_r += r
        cum[t] = total_r
        s = env.start if done else s2
    return cum
# snippet-end: run-changing


def q_learning_value_iteration(layout: Sequence[str] = DYNA_MAZE, gamma: float = 0.95,
                               tol: float = 1e-12) -> np.ndarray:
    """用模型做 Q 值迭代求 Q*（测试与参考线用）。"""
    env = TabularMaze(layout)
    Q = np.zeros((env.n_states, 4))
    while True:
        V = Q.max(axis=1)
        Qn = env.reward + gamma * np.where(env.done, 0.0, V[env.next_s])
        if np.abs(Qn - Q).max() < tol:
            return Qn
        Q = Qn
