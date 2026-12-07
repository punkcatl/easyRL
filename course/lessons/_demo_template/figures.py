"""示例课的交互图。每个函数返回一个 bokeh layout，build_page.py 只负责排版文字。

约定（见 docs/DEVELOPING.md）：
- 计算（训练）放 rlcourse/algos/，这里只调用 + 画图；
- 训练结果用 rlcourse.common.cached 缓存到 course/.cache/<slug>/；
- 多 seed 曲线用 pp.band_data + pp.add_band 画"均值 ± 范围"。
"""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, LabelSet

import rl_page as pp
from rlcourse.algos._demo import greedy_path, run_eps_greedy, value_iteration
from rlcourse.common import cached, make_rng, moving_average, spawn_seeds
from rlcourse.envs import GaussianBandit, GridWorld, LAYOUTS

SLUG = "_demo_template"
N_SEEDS = 8
STEPS = 1000


# ---------------------------------------------------------------------------
# 图 1：ε × 步长 参数网格，多 seed 均值 ± 范围
# ---------------------------------------------------------------------------
def _bandit_runs(eps, alpha):
    def compute():
        rew, opt = [], []
        for seed in spawn_seeds(2024, N_SEEDS):
            bandit = GaussianBandit(k=10, seed=seed)
            r, o = run_eps_greedy(bandit, eps, alpha, STEPS, make_rng(seed + 1))
            rew.append(r)
            opt.append(o)
        return np.array(rew), np.array(opt)

    return cached(SLUG, "bandit", compute, version=1, eps=eps, alpha=alpha, n=N_SEEDS, steps=STEPS)


def fig_bandit_grid():
    steps = np.arange(1, STEPS + 1)
    sub = slice(None, None, 5)  # 降采样：页面体积 ÷ 5

    def compute(eps, alpha):
        rew, opt = _bandit_runs(eps, None if alpha == "1/N（样本平均）" else float(alpha))
        rew_s = np.array([moving_average(r, 50) for r in rew])
        opt_s = np.array([moving_average(o, 50) for o in opt]) * 100
        return {
            "reward": pp.band_data(steps[sub], rew_s[:, sub]),
            "optimal": pp.band_data(steps[sub], opt_s[:, sub]),
            "metrics": {
                "最后 200 步平均奖励": rew[:, -200:].mean(),
                "最后 200 步选中最优臂": f"{opt[:, -200:].mean() * 100:.0f}%",
                "seed 数": f"{N_SEEDS}",
            },
        }

    grid = pp.ParamGrid(
        [pp.Param("eps", [0.0, 0.01, 0.05, 0.1, 0.3], "探索率 ε", default=0.1),
         pp.Param("alpha", ["1/N（样本平均）", "0.05", "0.1", "0.5"], "步长", widget="select")],
        compute,
    )
    f1 = pp.make_figure("平均奖励（50 步滑动平均）", "环境步数（拉杆次数）", "奖励", height=260)
    pp.add_band(f1, grid.source("reward"), legend_label="均值（带：8 个 seed 的范围）")
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("选中最优臂的比例", "环境步数（拉杆次数）", "%", height=260, y_range=(0, 100))
    pp.add_band(f2, grid.source("optimal"), color=pp.COLORS["accent"])
    # 并排两张图：row(...) 会在渲染时自动换成 gridplot（消除并排残影）
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 2：网格世界值迭代：γ × 打滑概率，热力图 + 贪心路径回放
# ---------------------------------------------------------------------------
def _hex_scale(v, lo, hi):
    """价值 -> 颜色（低：浅灰，高：主色青）。"""
    t = 0.0 if hi - lo < 1e-12 else (v - lo) / (hi - lo)
    a = np.array([0xEE, 0xF1, 0xF4])
    b = np.array([0x0F, 0x6E, 0x7A])
    c = (a + (b - a) * t).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def fig_gridworld():
    layout = LAYOUTS["parking"]
    arrows = "↑→↓←"

    def compute(gamma, slip):
        env = GridWorld(layout, step_reward=-1.0, goal_reward=0.0, pit_reward=-20.0,
                        pit_terminal=True, slip=slip)
        V, pi, deltas = value_iteration(env, gamma)
        free = [s for s in range(env.n_states) if not env.wall[s]]
        lo, hi = min(V[free]), max(V[free])
        xs, ys, colors, labels, texts = [], [], [], [], []
        for s in range(env.n_states):
            r, c = env.to_rc(s)
            ch = env.cell(s)
            xs.append(c)
            ys.append(env.nrows - 1 - r)
            if ch == "#":
                colors.append("#2B323B")
                labels.append("")
                texts.append("")
            else:
                colors.append(_hex_scale(V[s], lo, hi) if ch != "X" else "#E7B4AE")
                labels.append({"G": "终点", "X": "禁停"}.get(ch, f"{V[s]:.1f}"))
                texts.append("" if env.terminal[s] else arrows[pi[s]])
        path = greedy_path(env, pi)
        px = [env.to_rc(s)[1] for s in path]
        py = [env.nrows - 1 - env.to_rc(s)[0] for s in path]
        return {
            "cells": {"x": xs, "y": ys, "color": colors, "label": labels, "arrow": texts},
            "path": {"x": px, "y": py},
            "conv": {"k": np.arange(1, len(deltas) + 1), "delta": np.maximum(deltas, 1e-12)},
            "metrics": {"起点价值 V(S)": V[env.start], "迭代轮数": f"{len(deltas)}",
                        "贪心路径步数": f"{len(path) - 1}"},
        }

    grid = pp.ParamGrid(
        [pp.Param("gamma", [0.5, 0.8, 0.9, 0.95, 0.99], "折扣因子 γ", default=0.95),
         pp.Param("slip", [0.0, 0.1, 0.2, 0.3], "打滑概率", default=0.1)],
        compute,
    )
    cells = grid.source("cells")
    path = grid.source("path")
    nrows, ncols = len(layout), len(layout[0])
    f = pp.make_figure("状态价值 V(s) 与贪心策略", "", "", height=420, equal_aspect=True,
                       x_range=(-0.6, ncols - 0.4), y_range=(-0.6, nrows - 0.4), tools="save")
    f.rect("x", "y", width=0.96, height=0.96, source=cells, fill_color="color", line_color=None)
    f.add_layout(LabelSet(x="x", y="y", text="label", source=cells, text_font_size="10px",
                          text_align="center", y_offset=-15, text_color="#3A4554"))
    f.add_layout(LabelSet(x="x", y="y", text="arrow", source=cells, text_font_size="15px",
                          text_align="center", text_baseline="middle", y_offset=7, text_color="#17202B"))
    f.line("x", "y", source=path, color=pp.COLORS["accent"], line_width=3, line_alpha=0.8)
    marker = ColumnDataSource(data={"x": [0], "y": [nrows - 1]})
    f.scatter("x", "y", source=marker, size=18, marker="square", fill_color=pp.COLORS["accent"],
              line_color="#17202B", line_width=1.5)
    f.axis.visible = False
    f.grid.visible = False
    player = pp.playback(path, marker, columns=("x", "y"), interval_ms=250, label="沿贪心策略走的步数")

    fc = pp.make_figure("值迭代收敛：每轮最大变化量", "迭代轮数", "max |ΔV|", height=420, y_axis_type="log")
    fc.line("k", "delta", source=grid.source("conv"), color=pp.COLORS["primary"], line_width=2)
    return column(grid.controls(ncols=2), row(f, fc, sizing_mode="stretch_width"), player,
                  sizing_mode="stretch_width")
