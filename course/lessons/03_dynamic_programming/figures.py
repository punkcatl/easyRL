"""第 03 课的交互图与页面数字。每个 fig_* 返回一个 bokeh layout；NUM 里是正文要引用的数字。

全部数字都由 rlcourse/algos/dynamic_programming.py 实际计算；较慢的部分（停车 MDP、
迭代次数统计、网格分辨率计时）经 rlcourse.common.cached 缓存到 course/.cache/03_dynamic_programming/。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (ColumnDataSource, ColorBar, Label, LabelSet, LinearColorMapper, Span)
from bokeh.palettes import RdBu11

import rl_page as pp
from rlcourse.algos import dynamic_programming as dp
from rlcourse.common import cached, make_rng, spawn_seeds
from rlcourse.envs import GridWorld, LAYOUTS, make_cliff

SLUG = "03_dynamic_programming"
ARROWS = "↑→↓←"

# ---------------------------------------------------------------------------
# 本课用到的几张地图
# ---------------------------------------------------------------------------
# Sutton & Barto 例 4.1：左上、右下两个终点，每步 −1（S 只是 GridWorld 要求的起点标记，本身是普通格）
LAYOUT_41 = ["GS..", "....", "....", "...G"]
# 结冰窄路：中间一排是捷径（下方是沟），上方绕行多走 4 步
LAYOUT_ICY = ["........",
              ".######.",
              "S......G",
              "XXXXXXXX"]


def env_41():
    return GridWorld(LAYOUT_41, step_reward=-1.0)


def env_parking(slip=0.1):
    return GridWorld(LAYOUTS["parking"], step_reward=-1.0, pit_reward=-20.0, pit_terminal=True, slip=slip)


def env_icy(slip=0.2):
    """只有到达车位有奖励（+10）；掉进沟里本次就结束、0 分；走路本身不扣分——只有 γ 在催你快点。"""
    return GridWorld(LAYOUT_ICY, step_reward=0.0, goal_reward=10.0, pit_reward=0.0, pit_terminal=True, slip=slip)


def env_by_name(name, slip):
    if name == "4×4（例 4.1）":
        return GridWorld(LAYOUT_41, step_reward=-1.0, slip=slip)
    if name == "停车场 6×8":
        return env_parking(slip)
    if name == "悬崖 4×12":
        return make_cliff(slip=slip)
    if name == "结冰窄路 4×8":
        return env_icy(slip)
    raise KeyError(name)


MAP_NAMES = ["4×4（例 4.1）", "停车场 6×8", "悬崖 4×12", "结冰窄路 4×8"]


# ---------------------------------------------------------------------------
# 画网格热力图的小工具
# ---------------------------------------------------------------------------
def _mix(t):
    """0..1 → 浅灰到主色青。"""
    t = float(np.clip(t, 0, 1))
    a = np.array([0xF3, 0xF5, 0xF7])
    b = np.array([0x0F, 0x6E, 0x7A])
    c = (a + (b - a) * t).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def optimal_action_sets(mdp, V_star, gamma, tol=1e-6):
    Q = dp.q_from_v(mdp, V_star, gamma)
    return Q >= Q.max(axis=1, keepdims=True) - tol


def grid_cells(env, V, arrows, lo=None, hi=None, fmt="{:.1f}", highlight=None):
    """一张网格的绘图数据：每格颜色（按 V）、数值标签、箭头。arrows[s] 是字符串。"""
    free = [s for s in range(env.n_states) if not env.wall[s] and env.cell(s) not in "GX"]
    lo = min(V[free]) if lo is None else lo
    hi = max(V[free]) if hi is None else hi
    xs, ys, colors, labels, texts, lc = [], [], [], [], [], []
    for s in range(env.n_states):
        r, c = env.to_rc(s)
        ch = env.cell(s)
        xs.append(c)
        ys.append(env.nrows - 1 - r)
        if ch == "#":
            colors.append("#2B323B")
            labels.append("")
            texts.append("")
        elif ch == "G":
            colors.append("#F4D35E")
            labels.append("终点")
            texts.append("")
        elif ch == "X":
            colors.append("#E7B4AE")
            labels.append("坑" if env.pit_terminal else "悬崖")
            texts.append("")
        else:
            t = 0.0 if hi - lo < 1e-12 else (V[s] - lo) / (hi - lo)
            colors.append(_mix(t))
            labels.append(fmt.format(V[s]).replace("-0.0", "0.0"))
            texts.append(arrows[s])
        lc.append("#F7F7F7" if (ch in ".S" and (hi - lo > 1e-12) and (V[s] - lo) / (hi - lo) > 0.62) else "#17202B")
    return {"x": xs, "y": ys, "color": colors, "label": labels, "arrow": texts, "tc": lc}


def grid_figure(cells_src, nrows, ncols, title, height=330, value_size="10px", arrow_size="15px"):
    f = pp.make_figure(title, "", "", height=height, equal_aspect=True,
                       x_range=(-0.6, ncols - 0.4), y_range=(-0.6, nrows - 0.4), tools="save")
    f.rect("x", "y", width=0.96, height=0.96, source=cells_src, fill_color="color", line_color=None)
    f.add_layout(LabelSet(x="x", y="y", text="label", source=cells_src, text_font_size=value_size,
                          text_align="center", y_offset=-16, text_color="tc"))
    f.add_layout(LabelSet(x="x", y="y", text="arrow", source=cells_src, text_font_size=arrow_size,
                          text_align="center", text_baseline="middle", y_offset=6, text_color="tc"))
    f.axis.visible = False
    f.grid.visible = False
    return f


def single_arrows(env, pi):
    return ["" if env.terminal[s] or env.wall[s] else ARROWS[int(pi[s])] for s in range(env.n_states)]


def tie_arrows(env, mdp, V, gamma, tol=1e-6):
    Q = dp.q_from_v(mdp, V, gamma)
    best = Q >= Q.max(axis=1, keepdims=True) - tol
    return ["" if env.terminal[s] or env.wall[s] else "".join(ARROWS[a] for a in range(4) if best[s, a])
            for s in range(env.n_states)]


# ---------------------------------------------------------------------------
# 原理图 1：例 4.1 随机策略的迭代策略评估（Sutton & Barto 图 4.1）
# ---------------------------------------------------------------------------
EVAL_KS = ["0", "1", "2", "3", "10", "∞"]


def eval41_data():
    env = env_41()
    mdp = dp.from_gridworld(env)
    pi = dp.uniform_policy(mdp)
    _, sweeps, _, hist = dp.policy_evaluation(mdp, pi, 1.0, theta=1e-10, record=True)
    V_true = dp.evaluate_exact(mdp, pi, 1.0)
    V_star, _, _ = dp.value_iteration(mdp, 1.0, theta=1e-12)
    opt = optimal_action_sets(mdp, V_star, 1.0)
    return env, mdp, hist, sweeps, V_true, opt


def fig_eval41():
    env, mdp, hist, sweeps, V_true, opt = eval41_data()

    def compute(k):
        kk = len(hist) - 1 if k == "∞" else int(k)
        V = hist[kk]
        Q = dp.q_from_v(mdp, V, 1.0)
        best = Q >= Q.max(axis=1, keepdims=True) - 1e-9
        valid = [s for s in range(env.n_states) if not env.terminal[s]]
        good = sum(1 for s in valid if np.all(opt[s][best[s]]))   # 贪心选中的动作都是最优动作
        return {
            "cells": grid_cells(env, V, tie_arrows(env, mdp, V, 1.0, 1e-9), lo=-22, hi=0),
            "metrics": {"扫描次数 k": "收敛（%d 次）" % (len(hist) - 1) if k == "∞" else k,
                        "max |V_k − V^π|": float(np.max(np.abs(V - V_true))),
                        "贪心策略已最优的格子": f"{good}/{len(valid)}"},
        }

    grid = pp.ParamGrid([pp.Param("k", EVAL_KS, "扫描次数 k", widget="slider", default="1")], compute,
                        metric_formats={"max |V_k − V^π|": "{:.2f}"})
    f = grid_figure(grid.source("cells"), 4, 4, "随机策略的 V_k(s)，箭头：对 V_k 贪心的动作（并列都画）",
                    height=380, value_size="12px", arrow_size="14px")
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 原理图 2：压缩映射——从不同的初值出发，误差每轮至少缩小到 γ 倍
# ---------------------------------------------------------------------------
CONTRACTION_SEEDS, CONTRACTION_K = 10, 60


def contraction_runs(gamma):
    """停车场（打滑 0.1）上从 10 个随机初值出发跑值迭代，返回每轮误差 (n_seeds, K+1) 与各初值的初始误差。"""
    env = env_parking(0.1)
    mdp = dp.from_gridworld(env)
    valid = mdp.valid & ~mdp.terminal
    V_star, _, _ = dp.value_iteration(mdp, gamma, theta=1e-13)
    runs, e0s = [], []
    for seed in spawn_seeds(3, CONTRACTION_SEEDS):
        V0 = make_rng(seed).uniform(-60, 60, mdp.n_states)
        _, _, _, hist = dp.value_iteration(mdp, gamma, theta=0.0, max_iter=CONTRACTION_K, V0=V0, record=True)
        err = np.array([np.max(np.abs(h - V_star)[valid]) for h in hist])
        runs.append(np.maximum(err, 1e-12))
        e0s.append(err[0])
    runs = np.array(runs)
    ratio = float(np.median(runs[:, 1:11] / runs[:, :10]))           # 前 10 轮
    late = runs[:, 41:51] / runs[:, 40:50]
    late = late[runs[:, 41:51] > 1e-11]                              # 已经到浮点精度的不算
    ratio_late = float(np.median(late)) if late.size else float("nan")
    return runs, np.array(e0s), (ratio, ratio_late)


def fig_contraction():
    K = CONTRACTION_K

    def compute(gamma):
        runs, e0s, (ratio, ratio_late) = contraction_runs(gamma)
        ks = np.arange(K + 1)
        return {
            "err": pp.band_data(ks, runs),
            "bound": {"x": ks, "y": np.maximum(max(e0s) * gamma ** ks, 1e-12)},
            "metrics": {"γ": f"{gamma:g}", "每轮误差比：第 1–10 轮": ratio,
                        "每轮误差比：第 41–50 轮": "已到浮点精度" if np.isnan(ratio_late) else f"{ratio_late:.3f}",
                        f"{K} 轮后误差（最差 seed）": float(runs[:, -1].max())},
        }

    grid = pp.ParamGrid([pp.Param("gamma", [0.5, 0.8, 0.9, 0.95, 0.99], "折扣因子 γ", default=0.9)], compute,
                        metric_formats={"每轮误差比：第 1–10 轮": "{:.3f}", f"{K} 轮后误差（最差 seed）": "{:.2e}"})
    f = pp.make_figure("值迭代：‖V_k − V*‖∞（停车场，10 个随机初值）", "迭代轮数 k（扫描次数）", "最大误差（对数）",
                       height=320, y_axis_type="log", y_range=(1e-9, 300))
    pp.add_band(f, grid.source("err"), legend_label="10 个随机初值：均值（带：最小~最大）")
    f.line("x", "y", source=grid.source("bound"), color=pp.COLORS["danger"], line_dash="dashed", line_width=2,
           legend_label="理论上界 γ^k · ‖V_0 − V*‖")
    f.legend.location = "top_right"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 原理图 3：策略改进定理——策略迭代每一轮，每个状态的价值都不下降
# ---------------------------------------------------------------------------
def pi_monotone_data():
    env = env_parking(0.2)
    mdp = dp.from_gridworld(env)
    # exact=True：每一轮都解线性方程，精确算出 V^{π_k}（正文说的"精确"），最小变化量只剩浮点舍入
    _, _, hist = dp.policy_iteration(mdp, 0.95, pi0=np.zeros(mdp.n_states, dtype=int), exact=True)
    Vs = np.array([h["V"] for h in hist])
    states = [s for s in range(env.n_states) if mdp.valid[s] and not mdp.terminal[s]]
    min_gain = float(np.min(np.diff(Vs[:, states], axis=0)))
    return env, mdp, hist, Vs, states, min_gain


def fig_pi_monotone():
    env, mdp, hist, Vs, states, _ = pi_monotone_data()
    ks = list(range(len(hist)))
    f = pp.make_figure("策略迭代：每个格子在策略 π_k 下的价值（停车场，打滑 0.2，γ = 0.95）",
                       "策略改进轮数 k（π_0 = 全部向上）", "状态价值 V^π(s)", height=320)
    xs = [ks for _ in states]
    ys = [list(Vs[:, s]) for s in states]
    f.multi_line(xs, ys, color=pp.COLORS["muted"], line_alpha=0.45, line_width=1.2, legend_label="每条线 = 一个格子")
    f.line(ks, Vs[:, env.start], color=pp.COLORS["primary"], line_width=3, legend_label="起点 S")
    f.scatter(ks, Vs[:, env.start], color=pp.COLORS["primary"], size=7)
    f.xaxis.ticker = ks
    f.legend.location = "bottom_right"
    return f


# ---------------------------------------------------------------------------
# 算法图：同步 vs 原地（异步）值迭代，不同的扫描顺序
# ---------------------------------------------------------------------------
INITS = ["全 0（比真实价值高：乐观）", "全 −100（比真实价值低：悲观）"]


def fig_async():
    n_rand = 10

    def compute(name, slip, init):
        env = env_by_name(name, slip)
        mdp = dp.from_gridworld(env)
        gamma = 0.95
        V_star, _, _ = dp.value_iteration(mdp, gamma, theta=1e-13)
        V0 = np.zeros(mdp.n_states) if init == INITS[0] else np.full(mdp.n_states, -100.0)
        valid = mdp.valid & ~mdp.terminal

        def err_curve(hist):
            return np.array([max(np.max(np.abs(h - V_star)[valid]), 1e-12) for h in hist])

        _, _, _, h_sync = dp.value_iteration(mdp, gamma, theta=1e-10, record=True, V0=V0)
        e_sync = err_curve(h_sync)
        curves, counts = {}, {}
        for order in ("forward", "backward"):
            _, _, h = dp.value_iteration_inplace(mdp, gamma, order, theta=1e-10, record=True, V0=V0)
            curves[order] = np.concatenate([[e_sync[0]], err_curve(h)])
        rnd = []
        for seed in spawn_seeds(11, n_rand):
            _, _, h = dp.value_iteration_inplace(mdp, gamma, "random", theta=1e-10, rng=make_rng(seed), record=True,
                                                 V0=V0)
            rnd.append(np.concatenate([[e_sync[0]], err_curve(h)]))
        L = max(len(c) for c in rnd)
        rnd = np.array([np.concatenate([c, np.full(L - len(c), c[-1])]) for c in rnd])

        def first_below(c, thr=1e-6):
            idx = np.flatnonzero(c < thr)
            return int(idx[0]) if len(idx) else len(c)

        counts = {"同步": first_below(e_sync), "原地·正序": first_below(curves["forward"]),
                  "原地·倒序": first_below(curves["backward"]),
                  "原地·随机": float(np.mean([first_below(c) for c in rnd]))}
        return {
            "sync": {"x": np.arange(len(e_sync)), "y": e_sync},
            "fwd": {"x": np.arange(len(curves["forward"])), "y": curves["forward"]},
            "bwd": {"x": np.arange(len(curves["backward"])), "y": curves["backward"]},
            "rnd": pp.band_data(np.arange(L), rnd),
            "metrics": {f"误差 < 1e-6 所需扫描：{k}": (f"{v:.1f}" if isinstance(v, float) else str(v))
                        for k, v in counts.items()},
        }

    grid = pp.ParamGrid([pp.Param("name", ["停车场 6×8", "悬崖 4×12"], "地图", widget="select", default="停车场 6×8"),
                         pp.Param("slip", [0.0, 0.1, 0.2], "打滑概率", default=0.0),
                         pp.Param("init", INITS, "初值 V_0", widget="select", default=INITS[1])], compute)
    f = pp.make_figure("值迭代的四种扫描方式（γ = 0.95）", "扫描次数（每次 = 所有状态各更新一次）",
                       "‖V − V*‖∞（对数）", height=320, y_axis_type="log", y_range=(1e-10, 300))
    f.line("x", "y", source=grid.source("sync"), color="#17202B", line_width=2.5, line_dash="dashed",
           legend_label="同步（两份数组）")
    f.line("x", "y", source=grid.source("fwd"), color=pp.PALETTE[3], line_width=2, legend_label="原地·按编号正序")
    f.line("x", "y", source=grid.source("bwd"), color=pp.COLORS["accent"], line_width=2, legend_label="原地·倒序（从终点那头扫起）")
    pp.add_band(f, grid.source("rnd"), color=pp.COLORS["primary"], legend_label="原地·随机顺序（10 个 seed 均值，带：范围）")
    f.legend.location = "bottom_left"
    return grid.layout(f, ncols=3)


# ---------------------------------------------------------------------------
# 交互图 1：迭代轮数滑块——值迭代 / 策略迭代逐步收敛
# ---------------------------------------------------------------------------
PROG_K = list(range(0, 26))


def progress_data():
    env = env_parking(0.1)
    mdp = dp.from_gridworld(env)
    gamma = 0.95
    V_star, pi_star, _ = dp.value_iteration(mdp, gamma, theta=1e-13)
    opt = optimal_action_sets(mdp, V_star, gamma)
    _, _, d_vi, h_vi = dp.value_iteration(mdp, gamma, theta=1e-10, record=True)
    # π_0 = "全部向上"：一个很差但确定的起点，方便看清策略迭代一轮一轮地把"路"从终点往回修
    _, _, h_pi = dp.policy_iteration(mdp, gamma, theta=1e-10, pi0=np.zeros(mdp.n_states, dtype=int))
    return env, mdp, gamma, V_star, opt, h_vi, d_vi, h_pi


def fig_progress():
    env, mdp, gamma, V_star, opt, h_vi, d_vi, h_pi = progress_data()
    valid = [s for s in range(env.n_states) if mdp.valid[s] and not mdp.terminal[s]]
    lo, hi = float(V_star[valid].min()) - 2, 0.0

    def err(V):
        return float(max(np.max(np.abs(V - V_star)[valid]), 1e-12))

    vi_err = [err(V) for V in h_vi]
    pi_err = [err(h["V"]) for h in h_pi]
    pi_cum = np.cumsum([h["sweeps"] for h in h_pi])

    def compute(algo, k):
        if algo == "值迭代":
            kk = min(k, len(h_vi) - 1)
            V = h_vi[kk]
            pi = dp.greedy_policy(mdp, V, gamma)
            arrows = single_arrows(env, pi)
            cum = kk
            e = vi_err[kk]
            now = {"x": [kk], "y": [e], "cx": [cum]}
        else:
            kk = min(k, len(h_pi) - 1)
            V = h_pi[kk]["V"]
            pi = h_pi[kk]["pi"]
            arrows = single_arrows(env, pi)
            cum = int(pi_cum[kk])
            e = pi_err[kk]
            now = {"x": [kk], "y": [e], "cx": [cum]}
        good = sum(1 for s in valid if opt[s, int(pi[s])])
        return {
            "cells": grid_cells(env, V, arrows, lo=lo, hi=hi),
            "now": now,
            "metrics": {"本轮" if algo == "值迭代" else "改进轮数": f"k = {kk}" + ("（已收敛）" if (algo == "策略迭代" and kk == len(h_pi) - 1) else ""),
                        "‖V − V*‖∞": e, "动作已最优的格子": f"{good}/{len(valid)}",
                        "累计扫描次数": f"{cum}"},
        }

    grid = pp.ParamGrid([pp.Param("algo", ["值迭代", "策略迭代"], "算法", widget="select", default="值迭代"),
                         pp.Param("k", PROG_K, "迭代轮数 k（值迭代：第 k 次扫描；策略迭代：第 k 次改进）", default=3)],
                        compute, metric_formats={"‖V − V*‖∞": "{:.3g}"})
    f = grid_figure(grid.source("cells"), env.nrows, env.ncols, "停车场（打滑 0.1，γ = 0.95）：颜色 = 价值，箭头 = 策略",
                    height=380)
    vi_src = ColumnDataSource({"x": np.arange(len(vi_err)), "y": vi_err})
    pi_src = ColumnDataSource({"x": np.arange(len(pi_err)), "y": pi_err, "cx": pi_cum})
    vi_cx = ColumnDataSource({"x": np.arange(len(vi_err)), "y": vi_err})
    f1 = pp.make_figure("误差 vs 迭代轮数", "迭代轮数 k", "‖V − V*‖∞（对数）", height=300, y_axis_type="log",
                        x_range=(-0.5, 25.5))
    f1.line("x", "y", source=vi_src, color=pp.COLORS["primary"], line_width=2.2, legend_label="值迭代")
    f1.line("x", "y", source=pi_src, color=pp.COLORS["accent"], line_width=2.2, legend_label="策略迭代")
    f1.scatter("x", "y", source=pi_src, color=pp.COLORS["accent"], size=7)
    f1.scatter("x", "y", source=grid.source("now"), size=13, fill_color="#FFFFFF", line_color="#17202B", line_width=2)
    f2 = pp.make_figure("误差 vs 累计扫描次数（真实计算量）", "累计扫描次数", "‖V − V*‖∞（对数）", height=300,
                        y_axis_type="log")
    f2.line("x", "y", source=vi_cx, color=pp.COLORS["primary"], line_width=2.2, legend_label="值迭代")
    f2.line("cx", "y", source=pi_src, color=pp.COLORS["accent"], line_width=2.2, legend_label="策略迭代")
    f2.scatter("cx", "y", source=pi_src, color=pp.COLORS["accent"], size=7)
    f2.scatter("cx", "y", source=grid.source("now"), size=13, fill_color="#FFFFFF", line_color="#17202B", line_width=2)
    for g in (f1, f2):
        g.legend.location = "top_right"
    return column(grid.controls(ncols=2), f, row(f1, f2, sizing_mode="stretch_width"), sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 交互图 2：γ 与打滑概率对最优策略的影响（结冰窄路）
# ---------------------------------------------------------------------------
GAMMAS_ICY = [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
SLIPS = [0.0, 0.1, 0.2, 0.3]


def icy_solve(gamma, slip):
    env = env_icy(slip)
    mdp = dp.from_gridworld(env)
    V, pi, _ = dp.value_iteration(mdp, gamma, theta=1e-12)
    out = dp.grid_policy_outcomes(env, pi)
    path = dp.most_likely_path(env, pi)
    return env, mdp, V, pi, out, path


def fig_gamma_slip():
    def compute(gamma, slip):
        env, mdp, V, pi, out, path = icy_solve(gamma, slip)
        px = [env.to_rc(s)[1] for s in path]
        py = [env.nrows - 1 - env.to_rc(s)[0] for s in path]
        route = "走捷径（贴着沟）" if len(path) - 1 <= 7 else "绕行（上方）"
        return {
            "cells": grid_cells(env, V, single_arrows(env, pi), lo=0.0, hi=10.0, fmt="{:.2f}"),
            "path": {"x": px, "y": py},
            "metrics": {"起点价值 V*(S)": float(V[env.start]), "路线": route,
                        "到达车位的概率": f"{out['p_goal'] * 100:.0f}%", "掉进沟的概率": f"{out['p_pit'] * 100:.0f}%",
                        "平均步数": f"{out['steps']:.1f}"},
        }

    grid = pp.ParamGrid([pp.Param("gamma", GAMMAS_ICY, "折扣因子 γ", default=0.9),
                         pp.Param("slip", SLIPS, "打滑概率（每步滑向左右两侧的总概率）", default=0.2)], compute,
                        metric_formats={"起点价值 V*(S)": "{:.2f}"})
    env = env_icy(0.2)
    f = grid_figure(grid.source("cells"), env.nrows, env.ncols, "结冰窄路：V*(s)（到达车位 +10，其余 0）与最优策略",
                    height=330)
    path = grid.source("path")
    f.line("x", "y", source=path, color=pp.COLORS["accent"], line_width=4, line_alpha=0.75)
    marker = ColumnDataSource(data={"x": [0], "y": [1]})
    f.scatter("x", "y", source=marker, size=20, marker="square", fill_color=pp.COLORS["accent"],
              line_color="#17202B", line_width=1.5)
    player = pp.playback(path, marker, columns=("x", "y"), interval_ms=300, label="沿最可能路径走的步数")
    return column(grid.controls(ncols=2), f, player, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 交互图 3：值迭代 vs 策略迭代的迭代次数（随 γ 变化）+ 广义策略迭代（评估 m 次）
# ---------------------------------------------------------------------------
GAMMAS_CNT = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]
MS = [1, 2, 3, 5, 10, 20, 50, 100, 1000]


def _counts(name, slip):
    def run():
        env = env_by_name(name, slip)
        mdp = dp.from_gridworld(env)
        vi, pi_rounds, pi_sweeps = [], [], []
        for g in GAMMAS_CNT:
            _, _, d = dp.value_iteration(mdp, g, theta=1e-8)
            vi.append(len(d))
            r, s = dp.count_policy_iteration(mdp, g, theta=1e-8)
            pi_rounds.append(r)
            pi_sweeps.append(s)
        mpi_it, mpi_sw = [], []
        for m in MS:
            _, _, it, sw = dp.modified_policy_iteration(mdp, 0.95, m, theta=1e-8)
            mpi_it.append(it)
            mpi_sw.append(sw)
        return {"vi": vi, "pi_rounds": pi_rounds, "pi_sweeps": pi_sweeps, "mpi_it": mpi_it, "mpi_sw": mpi_sw,
                "n_states": int((mdp.valid & ~mdp.terminal).sum())}

    return cached(SLUG, "counts", run, version=2, map_name=name, slip=slip, gammas=GAMMAS_CNT, ms=MS)


def fig_counts():
    horizon = 1.0 / (1.0 - np.array(GAMMAS_CNT))

    def compute(name, slip):
        c = _counts(name, slip)
        return {
            "g": {"x": horizon, "vi": c["vi"], "pr": c["pi_rounds"], "ps": c["pi_sweeps"]},
            "m": {"x": MS, "it": c["mpi_it"], "sw": c["mpi_sw"]},
            "metrics": {"非终止状态数": f"{c['n_states']}",
                        "γ=0.99 值迭代扫描": f"{c['vi'][-1]}",
                        "γ=0.99 策略迭代改进轮数": f"{c['pi_rounds'][-1]}",
                        "γ=0.99 策略迭代评估扫描": f"{c['pi_sweeps'][-1]}"},
        }

    grid = pp.ParamGrid([pp.Param("name", MAP_NAMES, "地图", widget="select", default="停车场 6×8"),
                         pp.Param("slip", SLIPS, "打滑概率", default=0.1)], compute)
    f1 = pp.make_figure("收敛所需次数 vs 折扣（θ = 1e-8）", "1/(1−γ)：γ = 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99",
                        "次数（对数）", height=390, x_axis_type="log", y_axis_type="log")
    src = grid.source("g")
    for col, color, lab in (("vi", pp.COLORS["primary"], "值迭代：扫描次数"),
                            ("ps", pp.PALETTE[3], "策略迭代：评估扫描总数"),
                            ("pr", pp.COLORS["accent"], "策略迭代：改进轮数")):
        f1.line("x", col, source=src, color=color, line_width=2.2, legend_label=lab)
        f1.scatter("x", col, source=src, color=color, size=6)
    f2 = pp.make_figure("广义策略迭代：每次改进前评估 m 次（γ = 0.95）", "评估扫描次数上限 m（m=1 即值迭代）",
                        "次数（对数）", height=390, x_axis_type="log", y_axis_type="log")
    ms = grid.source("m")
    f2.line("x", "sw", source=ms, color=pp.PALETTE[3], line_width=2.2, legend_label="扫描总数（计算量）")
    f2.scatter("x", "sw", source=ms, color=pp.PALETTE[3], size=6)
    f2.line("x", "it", source=ms, color=pp.COLORS["accent"], line_width=2.2, legend_label="改进次数")
    f2.scatter("x", "it", source=ms, color=pp.COLORS["accent"], size=6)
    from bokeh.models import FixedTicker
    f1.xaxis.ticker = FixedTicker(ticks=[float(h) for h in horizon])
    f1.xaxis.major_label_overrides = {float(h): f"{g:g}" for h, g in zip(horizon, GAMMAS_CNT)}
    f1.xaxis.axis_label = "折扣 γ（横轴按 1/(1−γ) 对数刻度，表示\"要看多远\"）"
    for g in (f1, f2):                                   # 图例放到图下方，不挡曲线（数据范围随地图变化）
        lg = g.legend[0]
        g.center.remove(lg)
        g.add_layout(lg, "below")
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 交互图 4：离散化的停止线停车 —— DP vs LQR
# ---------------------------------------------------------------------------
COST_MODES = ["二次型（与 LQR 相同）", "二次型 + 越线重罚"]
A_MINS = [-6.0, -3.0, -2.5]
S0S = [-60.0, -40.0, -30.0]
V0 = 12.0
STEPS = 40


def stop_cfg(mode, a_min, **kw):
    return dp.StopLineConfig(a_min=a_min, line_weight=0.0 if mode == COST_MODES[0] else 10.0, **kw)


def stop_solution(mode, a_min):
    cfg = stop_cfg(mode, a_min)

    def run():
        t0 = time.time()
        V, pi, it = dp.solve_stop_line(cfg)
        return {"V": V, "pi": pi, "it": it, "sec": time.time() - t0}

    return cfg, cached(SLUG, "stopline", run, version=2, cfg=repr(cfg))


def stop_rollouts(mode, a_min, s0):
    cfg, sol = stop_solution(mode, a_min)
    K, P = dp.discounted_lqr(cfg)
    rd = dp.rollout_stop_line(cfg, lambda s, v: dp.dp_action(cfg, sol["V"], s, v), s0, V0, STEPS)
    rl = dp.rollout_stop_line(cfg, lambda s, v: float(np.clip(-(K @ np.array([s, v]))[0], cfg.a_min, cfg.a_max)),
                              s0, V0, STEPS)
    return cfg, sol, K, P, rd, rl


def fig_stop_line():
    def compute(mode, a_min, s0):
        cfg, sol, K, P, rd, rl = stop_rollouts(mode, a_min, s0)
        sg, vg = cfg.s_grid, cfg.v_grid
        Sm, Vm = np.meshgrid(sg, vg, indexing="ij")
        a_pol = cfg.actions[sol["pi"]]
        # LQR 在哪条线上恰好要求"刹车上限"：−(k1 s + k2 v) = a_min → v = (−a_min − k1 s)/k2
        ls = np.array([sg[0], sg[-1]])
        lv = (-a_min - K[0, 0] * ls) / K[0, 1]
        return {
            "heat": {"s": Sm.ravel(), "v": Vm.ravel(), "a": a_pol},
            "dp": {"s": rd["s"], "v": rd["v"], "t": rd["t"], "a": np.append(rd["a"], np.nan)},
            "lqr": {"s": rl["s"], "v": rl["v"], "t": rl["t"], "a": np.append(rl["a"], np.nan)},
            "sat": {"s": ls, "v": lv},
            "lim": {"t": [0, STEPS * cfg.dt], "a": [a_min, a_min]},
            "metrics": {"DP：二次代价 J": rd["cost"], "LQR+截断：二次代价 J": rl["cost"],
                        "DP：越过停止线": f"{rd['overshoot']:.2f} m", "LQR：越过停止线": f"{rl['overshoot']:.2f} m",
                        "DP 最大减速度": f"{-rd['a'].min():.2f} m/s²", "LQR 最大减速度": f"{-rl['a'].min():.2f} m/s²"},
        }

    grid = pp.ParamGrid([pp.Param("mode", COST_MODES, "DP 用的代价函数", widget="select", default=COST_MODES[0]),
                         pp.Param("a_min", A_MINS, "刹车上限（最小加速度）", unit="m/s²", default=-3.0),
                         pp.Param("s0", S0S, "起点：离停止线", unit="m", default=-40.0)], compute,
                        metric_formats={"DP：二次代价 J": "{:.1f}", "LQR+截断：二次代价 J": "{:.1f}"})
    mapper = LinearColorMapper(palette=list(reversed(RdBu11)), low=-4, high=4)   # bokeh 的 RdBu11 是蓝→红，反过来让刹车（负）为红
    cfg0 = stop_cfg(COST_MODES[0], -3.0)
    f = pp.make_figure("DP 的最优策略 a*(s, v)（颜色）与两条轨迹（相平面）", "位置 s（m，停止线在 0，线前为负）",
                       "速度 v（m/s）", height=360, x_range=(cfg0.s_min - 0.5, cfg0.s_max + 0.5),
                       y_range=(-0.3, cfg0.v_max + 0.3))
    f.rect("s", "v", width=cfg0.ds, height=cfg0.dv, source=grid.source("heat"),
           fill_color={"field": "a", "transform": mapper}, line_color=None, fill_alpha=0.85)
    f.add_layout(ColorBar(color_mapper=mapper, title="a*（m/s²）", width=10, location=(0, 0)), "right")
    f.add_layout(Span(location=0, dimension="height", line_color="#17202B", line_width=2))
    f.line("s", "v", source=grid.source("sat"), color="#17202B", line_dash="dotted", line_width=1.5,
           legend_label="LQR 恰好要求刹车上限的线")
    f.line("s", "v", source=grid.source("dp"), color="#0B3C43", line_width=3, legend_label="DP（策略迭代）")
    f.scatter("s", "v", source=grid.source("dp"), color="#0B3C43", size=4)
    f.line("s", "v", source=grid.source("lqr"), color=pp.COLORS["accent"], line_width=3, line_dash="dashed",
           legend_label="LQR u = −Kx（超出范围时截断）")
    f.legend.location = "top_left"
    f.add_layout(Label(x=0.3, y=13.0, text="停止线", text_font_size="11px", text_color="#17202B"))

    fv = pp.make_figure("速度", "时间 t（s）", "v（m/s）", height=250)
    fv.line("t", "v", source=grid.source("dp"), color="#0B3C43", line_width=2.5, legend_label="DP")
    fv.line("t", "v", source=grid.source("lqr"), color=pp.COLORS["accent"], line_width=2.5, line_dash="dashed",
            legend_label="LQR")
    fa = pp.make_figure("加速度指令", "时间 t（s）", "a（m/s²）", height=250)
    fa.step("t", "a", source=grid.source("dp"), color="#0B3C43", line_width=2.5, mode="after", legend_label="DP")
    fa.step("t", "a", source=grid.source("lqr"), color=pp.COLORS["accent"], line_width=2.5, line_dash="dashed",
            mode="after", legend_label="LQR")
    fa.line("t", "a", source=grid.source("lim"), color=pp.COLORS["danger"], line_dash="dotted", line_width=2,
            legend_label="刹车上限")
    fs = pp.make_figure("位置", "时间 t（s）", "s（m）", height=250)
    fs.line("t", "s", source=grid.source("dp"), color="#0B3C43", line_width=2.5, legend_label="DP")
    fs.line("t", "s", source=grid.source("lqr"), color=pp.COLORS["accent"], line_width=2.5, line_dash="dashed",
            legend_label="LQR")
    fs.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["danger"], line_dash="dotted", line_width=2))
    for g in (fv, fa, fs):
        g.legend.location = "top_right"
    fs.legend.location = "bottom_right"
    return column(grid.controls(ncols=3), f, row(fs, fv, fa, sizing_mode="stretch_width"), sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 失效模式图：γ = 1 + 永远到不了终点的策略 → 策略评估发散
# ---------------------------------------------------------------------------
def always_up_data(sweeps=200):
    env = GridWorld(LAYOUTS["basic4x4"], step_reward=-1.0)
    mdp = dp.from_gridworld(env)
    pi = np.zeros(mdp.n_states, dtype=int)              # 一直向上
    out = {}
    for g in (1.0, 0.99, 0.9):
        _, _, _, hist = dp.policy_evaluation(mdp, pi, g, theta=0.0, max_sweeps=sweeps, record=True)
        out[g] = np.array([h[env.start] for h in hist])
    return out


def fig_always_up():
    data = always_up_data()
    k = np.arange(len(data[1.0]))
    f = pp.make_figure("策略\"一直向上\"的评估：V_k(S)（4×4，每步 −1）", "扫描次数 k", "V_k(起点)", height=280)
    for g, color in ((1.0, pp.COLORS["danger"]), (0.99, pp.PALETTE[3]), (0.9, pp.COLORS["primary"])):
        f.line(k, data[g], color=color, line_width=2.4, legend_label=f"γ = {g:g}")
    f.legend.location = "bottom_left"
    return f


# ---------------------------------------------------------------------------
# 表格数据：模型错配、网格分辨率（维数灾难）
# ---------------------------------------------------------------------------
def mismatch_table(gamma=0.9, slips=(0.0, 0.1, 0.2, 0.3)):
    """用"假设的打滑概率"规划，在"真实的打滑概率"下评估：起点价值与掉沟概率。"""
    rows = {}
    for sa in slips:
        _, _, _, pi, _, _ = icy_solve(gamma, sa)
        for st in slips:
            env = env_icy(st)
            mdp = dp.from_gridworld(env)
            V = dp.evaluate_exact(mdp, pi, gamma)
            out = dp.grid_policy_outcomes(env, pi)
            rows[(sa, st)] = (float(V[env.start]), out["p_pit"])
    return rows


RES = [(4.0, 2.0), (2.0, 1.0), (1.0, 0.5), (0.5, 0.25)]


def resolution_table():
    def run():
        out = []
        for ds, dv in RES:
            cfg = dp.StopLineConfig(ds=ds, dv=dv, a_min=-6.0)
            t0 = time.time()
            V, pi, it = dp.solve_stop_line(cfg)
            sec = time.time() - t0
            K, P = dp.discounted_lqr(cfg)
            rd = dp.rollout_stop_line(cfg, lambda s, v: dp.dp_action(cfg, V, s, v), -40.0, V0, STEPS)
            rl = dp.rollout_stop_line(cfg, lambda s, v: float(-(K @ np.array([s, v]))[0]), -40.0, V0, STEPS)
            x = np.array([-40.0, V0])
            out.append({"ds": ds, "dv": dv, "S": len(cfg.s_grid) * len(cfg.v_grid), "A": len(cfg.actions),
                        "sec": sec, "it": it, "J_dp": rd["cost"], "J_lqr": rl["cost"],
                        "V_dp": float(-dp.interp_value(cfg, V, -40.0, V0)), "V_lqr": float(x @ P @ x)})
        return out

    return cached(SLUG, "resolution", run, version=2, res=RES)


# ---------------------------------------------------------------------------
# 正文里引用的数字
# ---------------------------------------------------------------------------
def compute_numbers():
    N = {}
    env, mdp, hist, sweeps, V_true, opt = eval41_data()
    s01, s11 = env.to_s(0, 1), env.to_s(1, 1)
    N["e41_v2_01"] = hist[2][s01]
    N["e41_v2_11"] = hist[2][s11]
    N["e41_v3_01"] = hist[3][s01]
    N["e41_sweeps"] = sweeps
    N["e41_true"] = V_true.reshape(4, 4)
    N["e41_start"] = V_true[env.start]

    # 一次值迭代备份的手算例子：停车场 γ=0.95，打滑 0.1
    env_p, mdp_p, gamma, V_star, opt_p, h_vi, d_vi, h_pi = progress_data()
    N["park_vi_sweeps"] = len(d_vi)
    N["park_pi_rounds"] = len(h_pi)
    N["park_pi_sweeps"] = [h["sweeps"] for h in h_pi]
    N["park_pi_total"] = int(sum(N["park_pi_sweeps"]))
    N["park_Vstar_start"] = float(V_star[env_p.start])
    valid = [s for s in range(env_p.n_states) if mdp_p.valid[s] and not mdp_p.terminal[s]]
    N["park_n_valid"] = len(valid)
    # 值迭代：策略第一次全部最优是第几轮
    first_opt = None
    for k, V in enumerate(h_vi):
        pi = dp.greedy_policy(mdp_p, V, gamma)
        if all(opt_p[s, int(pi[s])] for s in valid):
            first_opt = k
            break
    N["park_vi_first_opt"] = first_opt
    N["park_vi_err_at_opt"] = float(np.max(np.abs(h_vi[first_opt] - V_star)[valid]))

    _, _, _, Vs, states, min_gain = pi_monotone_data()
    N["mono_rounds"] = len(Vs)
    N["mono_min_gain"] = min_gain
    N["mono_start"] = [float(v) for v in Vs[:, env_parking(0.2).start]]

    # 结冰窄路的几组典型结果
    for g, sl in ((0.9, 0.0), (0.9, 0.1), (0.9, 0.2), (0.8, 0.2), (0.99, 0.2), (0.95, 0.2), (0.5, 0.3)):
        _, _, V, pi, out, path = icy_solve(g, sl)
        N[f"icy_{g}_{sl}"] = {"V": float(V[env_icy(sl).start]), "steps": len(path) - 1, **out}
    # 手算捷径 vs 绕行（γ=0.9、打滑 0.2）：确定性部分
    # 第 n 步拿到的奖励折扣 γ^(n−1)：7 步捷径 → 10·γ^6，11 步绕行 → 10·γ^10
    N["icy_short"] = 10 * 0.9 ** 6
    N["icy_long"] = 10 * 0.9 ** 10

    # 迭代次数统计（默认：停车场、打滑 0.1）
    c = _counts("停车场 6×8", 0.1)
    N["cnt"] = c
    N["cnt_cliff"] = _counts("悬崖 4×12", 0.1)

    # 停车 MDP
    for mode in COST_MODES:
        for a_min in A_MINS:
            for s0 in S0S:
                cfg, sol, K, P, rd, rl = stop_rollouts(mode, a_min, s0)
                N[("stop", mode, a_min, s0)] = {"J_dp": rd["cost"], "J_lqr": rl["cost"], "os_dp": rd["overshoot"],
                                               "os_lqr": rl["overshoot"], "it": sol["it"], "sec": sol["sec"],
                                               "amax_dp": -rd["a"].min(), "amax_lqr": -rl["a"].min()}
    cfg = stop_cfg(COST_MODES[0], -6.0)
    K, P = dp.discounted_lqr(cfg)
    N["lqr_K"] = K.ravel()
    N["lqr_P"] = P
    N["stop_S"] = len(cfg.s_grid) * len(cfg.v_grid)
    N["stop_A"] = len(cfg.actions)
    _, sol = stop_solution(COST_MODES[0], -6.0)
    for (s, v) in [(-20.0, 5.0), (-30.0, 8.0)]:
        N[("pol", s, v)] = (dp.dp_action(cfg, sol["V"], s, v), float(-(K @ np.array([s, v]))[0]))
    N["res"] = resolution_table()
    N["mismatch"] = mismatch_table()
    N["always_up"] = {g: float(v[-1]) for g, v in always_up_data().items()}
    N["ratio"] = {g: contraction_runs(g)[2] for g in (0.5, 0.9, 0.95, 0.99)}
    # 例 4.1 上的值迭代（γ = 1）：前两轮
    env41 = env_41()
    m41 = dp.from_gridworld(env41)
    _, _, d41, h41 = dp.value_iteration(m41, 1.0, theta=1e-12, record=True)
    N["vi41"] = {"v1": h41[1][1], "v2_1": h41[2][1], "v2_5": h41[2][5], "sweeps": len(d41)}
    return N
