"""网格世界：带显式转移模型 P 的表格 MDP（DP 需要模型，MC/TD 只用 step 采样）。

地图用字符串列表描述：
  '.' 空地   'S' 起点   'G' 终点（终止）   '#' 墙（撞墙原地不动）
  'X' 坑 / 悬崖：奖励 pit_reward；pit_terminal=False 时送回起点（Sutton 悬崖行走的规则），True 时终止

状态编号 s = row * ncols + col（墙格也占编号，但永远到不了）。动作 0 上、1 右、2 下、3 左。
P[s][a] = [(prob, s_next, reward, terminated), ...]，与 gymnasium 的 FrozenLake/CliffWalking 格式一致。
slip > 0 时以概率 slip 滑向两侧（各一半），像结冰路面上方向盘不太听话。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ACTIONS = ["上", "右", "下", "左"]
_DELTA = [(-1, 0), (0, 1), (1, 0), (0, -1)]

LAYOUTS: Dict[str, List[str]] = {
    # Sutton & Barto 例 4.1 风格的 4x4：右下角终点
    "basic4x4": [
        "S...",
        "....",
        "....",
        "...G",
    ],
    # 悬崖行走 4x12（例 6.6）
    "cliff": [
        "............",
        "............",
        "............",
        "SXXXXXXXXXXG",
    ],
    # 停车场：绕开障碍物开到车位 G，旁边有一个"禁停区"坑
    "parking": [
        "S...#...",
        ".##.#.#.",
        "....#.#.",
        ".#....#.",
        ".#.##X..",
        "...#...G",
    ],
}


class GridWorld:
    def __init__(self, layout: Sequence[str] = LAYOUTS["basic4x4"], step_reward: float = -1.0,
                 goal_reward: float = 0.0, pit_reward: float = -100.0, pit_terminal: bool = False,
                 slip: float = 0.0, max_steps: Optional[int] = None, seed: Optional[int] = None):
        if isinstance(layout, str):
            layout = LAYOUTS[layout]
        self.layout = [str(r) for r in layout]
        self.nrows, self.ncols = len(self.layout), len(self.layout[0])
        if any(len(r) != self.ncols for r in self.layout):
            raise ValueError("地图每行长度必须相同")
        self.step_reward, self.goal_reward = step_reward, goal_reward
        self.pit_reward, self.pit_terminal = pit_reward, pit_terminal
        self.slip = slip
        self.max_steps = max_steps
        self.n_states = self.nrows * self.ncols
        self.n_actions = 4
        starts = [self.to_s(r, c) for r in range(self.nrows) for c in range(self.ncols) if self.layout[r][c] == "S"]
        if len(starts) != 1:
            raise ValueError("地图需要恰好一个起点 S")
        self.start = starts[0]
        self.terminal = np.array([self.cell(s) == "G" or (self.cell(s) == "X" and pit_terminal)
                                  for s in range(self.n_states)])
        self.wall = np.array([self.cell(s) == "#" for s in range(self.n_states)])
        self.P = self._build_model()
        self.rng = np.random.default_rng(seed)
        self.s = self.start
        self.t = 0

    # -- 坐标 -----------------------------------------------------------------
    def to_s(self, r: int, c: int) -> int:
        return r * self.ncols + c

    def to_rc(self, s: int) -> Tuple[int, int]:
        return divmod(int(s), self.ncols)

    def cell(self, s: int) -> str:
        r, c = self.to_rc(s)
        return self.layout[r][c]

    # -- 模型 -----------------------------------------------------------------
    def _move(self, s: int, a: int) -> int:
        r, c = self.to_rc(s)
        dr, dc = _DELTA[a]
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < self.nrows and 0 <= c2 < self.ncols) or self.layout[r2][c2] == "#":
            return s
        return self.to_s(r2, c2)

    def _outcome(self, s2: int) -> Tuple[int, float, bool]:
        ch = self.cell(s2)
        if ch == "G":
            return s2, self.step_reward + self.goal_reward, True
        if ch == "X":
            if self.pit_terminal:
                return s2, self.pit_reward, True
            return self.start, self.pit_reward, False
        return s2, self.step_reward, False

    def _build_model(self):
        P = []
        for s in range(self.n_states):
            row = []
            for a in range(self.n_actions):
                if self.terminal[s] or self.wall[s]:
                    row.append([(1.0, s, 0.0, True)])
                    continue
                outs: Dict[Tuple[int, float, bool], float] = {}
                cand = [(1.0 - self.slip, a)]
                if self.slip > 0:
                    cand += [(self.slip / 2, (a + 1) % 4), (self.slip / 2, (a + 3) % 4)]
                for p, aa in cand:
                    key = self._outcome(self._move(s, aa))
                    outs[key] = outs.get(key, 0.0) + p
                row.append([(p, s2, r, d) for (s2, r, d), p in outs.items()])
            P.append(row)
        return P

    def matrices(self):
        """返回 (T, R)：T[a, s, s'] 转移概率，R[a, s] 期望即时奖励。终止/墙格是自环、奖励 0。"""
        T = np.zeros((self.n_actions, self.n_states, self.n_states))
        R = np.zeros((self.n_actions, self.n_states))
        for s in range(self.n_states):
            for a in range(self.n_actions):
                for p, s2, r, _ in self.P[s][a]:
                    T[a, s, s2] += p
                    R[a, s] += p * r
        return T, R

    # -- 交互（gymnasium 风格）-------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> int:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a: int):
        """返回 (s_next, reward, terminated, truncated, info)。"""
        outs = self.P[self.s][int(a)]
        k = 0 if len(outs) == 1 else self.rng.choice(len(outs), p=[o[0] for o in outs])
        _, s2, r, done = outs[k]
        self.s = s2
        self.t += 1
        truncated = self.max_steps is not None and self.t >= self.max_steps and not done
        return s2, float(r), bool(done), bool(truncated), {}

    def render_text(self, policy: Optional[Sequence[int]] = None) -> str:
        """文本渲染：给出策略时在空地上画箭头。"""
        arrows = "↑→↓←"
        lines = []
        for r in range(self.nrows):
            row = ""
            for c in range(self.ncols):
                ch = self.layout[r][c]
                s = self.to_s(r, c)
                if policy is not None and ch in ".S":
                    ch = arrows[int(policy[s])]
                row += ch
            lines.append(row)
        return "\n".join(lines)


def make_cliff(**kw) -> GridWorld:
    """悬崖行走（Sutton & Barto 例 6.6）：每步 -1，掉崖 -100 并回到起点。"""
    kw.setdefault("step_reward", -1.0)
    kw.setdefault("pit_reward", -100.0)
    kw.setdefault("pit_terminal", False)
    return GridWorld(LAYOUTS["cliff"], **kw)
