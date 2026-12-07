"""第 02 课的图与正文数字。所有数值都由 rlcourse/algos/mdp.py 实际计算得到。

- fig_discount()        折扣权重 γ^t 与"提前轻刹 vs 拖到急刹"两段奖励的回报（ParamGrid：γ）
- backup_svg(kind)      回溯图（静态 SVG）
- fig_following()       三状态跟车 MDP：两种策略在"偏近"状态的 V 随 γ 变化（精确解）
- fig_parking()         主交互：停车场 V^π 热力图 + 箭头（ParamGrid：γ × 打滑 × 奖励 × 策略）
- fig_mc()              采样验证 V^π(S) = E[G]（5 个 seed，均值 ± 范围）
- fig_gamma_one()       失效：γ = 1 + 永远到不了终点的策略，迭代值发散
- fig_reward_hack()     失效：每步给正奖励，最优策略不去停车
- *_numbers() 等         正文里用到的数字
"""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import BoxAnnotation, ColumnDataSource, HoverTool, Label, LabelSet, Span

import rl_page as pp
from rlcourse.algos.mdp import (ARROWS, FOLLOW_POLICIES, HAND_POLICY_PARKING, discounted_return,
                                evaluate_exact, evaluate_iterative, expectation_residual,
                                following_values, grid_mdp, make_following_mdp,
                                optimality_residual, policy_deterministic, policy_from_text,
                                policy_matrices, policy_random, q_from_v, sample_returns,
                                value_iteration)
from rlcourse.common import cached, pmap, spawn_seeds
from rlcourse.envs import GridWorld, LAYOUTS

SLUG = "02_mdp"
LAYOUT = LAYOUTS["parking"]
NROWS, NCOLS = len(LAYOUT), len(LAYOUT[0])

#: 奖励设置（下拉框）：名字 -> GridWorld 关键字
REWARDS = {
    "每步 −1，禁停 −20": dict(step_reward=-1.0, goal_reward=0.0, pit_reward=-20.0),
    "每步 −1，禁停 −100": dict(step_reward=-1.0, goal_reward=0.0, pit_reward=-100.0),
    "每步 0，停好 +10，禁停 −10": dict(step_reward=0.0, goal_reward=10.0, pit_reward=-10.0),
    "设计失误：每步 +1，停好 +10，禁停 −20": dict(step_reward=1.0, goal_reward=10.0, pit_reward=-20.0),
}
REWARD_NAMES = list(REWARDS)
POLICIES = ["随机策略（四个方向各 1/4）", "手写策略（沿最短路线）", "最优策略 π*"]
GAMMAS = [0.5, 0.8, 0.9, 0.95, 0.99]
SLIPS = [0.0, 0.1, 0.2, 0.3]


def parking_env(slip=0.0, reward=REWARD_NAMES[0]):
    return GridWorld(LAYOUT, pit_terminal=True, slip=slip, **REWARDS[reward])


def _policy(env, T, R, gamma, name):
    if name.startswith("随机"):
        return policy_random(env.n_states)
    if name.startswith("手写"):
        return policy_from_text(env, HAND_POLICY_PARKING)
    _, acts, _ = value_iteration(T, R, gamma)
    return policy_deterministic(acts)


def _crossover(f, lo, hi, iters=80):
    """二分法求 f(γ)=0 的根（f(lo)、f(hi) 异号）。"""
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 图 1：折扣权重与两段奖励序列
# ---------------------------------------------------------------------------
EARLY = [-1.0, -1.0, -1.0]                 # 提前轻刹：连续 3 步，每步 -1
LATE = [0.0] * 6 + [-10.0]                 # 不刹车，第 7 步不得不急刹：-10
DISCOUNT_GAMMAS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]


def discount_numbers():
    cross = _crossover(lambda g: discounted_return(EARLY, g) - discounted_return(LATE, g), 0.01, 0.99)
    return {"cross": cross,
            "early_09": discounted_return(EARLY, 0.9), "late_09": discounted_return(LATE, 0.9),
            "early_05": discounted_return(EARLY, 0.5), "late_05": discounted_return(LATE, 0.5)}


def fig_discount():
    t = np.arange(0, 41)
    gfine = np.linspace(0, 0.995, 200)
    g_early = np.array([discounted_return(EARLY, g) for g in gfine])
    g_late = np.array([discounted_return(LATE, g) for g in gfine])
    cross = discount_numbers()["cross"]

    def compute(gamma):
        ge, gl = discounted_return(EARLY, gamma), discounted_return(LATE, gamma)
        better = "提前轻刹" if ge > gl + 1e-12 else ("一样" if abs(ge - gl) < 1e-12 else "拖到急刹")
        return {
            "w": {"t": t, "w": gamma ** t},
            "now": {"x": [gamma, gamma], "y": [ge, gl]},
            "metrics": {"提前轻刹的回报": f"{ge:.2f}", "拖到急刹的回报": f"{gl:.2f}",
                        "更好的选择": better,
                        "有效视野 1/(1−γ)": "∞" if gamma >= 1 else f"{1 / (1 - gamma):.0f} 步"},
        }

    grid = pp.ParamGrid([pp.Param("gamma", DISCOUNT_GAMMAS, "折扣因子 γ", default=0.9)], compute)
    f1 = pp.make_figure("折扣权重：t 步之后的奖励打几折", "距现在的步数 t", "权重 γ^t", height=280,
                        y_range=(0, 1.05))
    f1.vbar(x="t", top="w", width=0.75, source=grid.source("w"), color=pp.COLORS["primary"], alpha=0.8)
    f1.add_layout(BoxAnnotation(left=-0.5, right=2.5, fill_color=pp.COLORS["primary"], fill_alpha=0.12))
    f1.add_layout(Label(x=2.6, y=0.97, text="轻刹", text_font_size="11px",
                        text_color=pp.COLORS["primary"], x_offset=3))
    f1.add_layout(Span(location=6, dimension="height", line_color=pp.COLORS["danger"], line_dash="dashed",
                       line_width=1.5))
    f1.add_layout(Label(x=6, y=0.78, text="急刹", text_font_size="11px", text_color=pp.COLORS["danger"],
                        x_offset=4))
    f2 = pp.make_figure("两种开法的回报 G 随 γ 变化", "折扣因子 γ", "回报 G（越大越好）", height=280)
    f2.line(gfine, g_early, color=pp.COLORS["primary"], line_width=2.4, legend_label="提前轻刹：−1, −1, −1")
    f2.line(gfine, g_late, color=pp.COLORS["danger"], line_width=2.4, legend_label="拖到第 7 步急刹：−10")
    f2.add_layout(Span(location=cross, dimension="height", line_color=pp.COLORS["muted"], line_dash="dotted"))
    f2.scatter("x", "y", source=grid.source("now"), size=11, color=pp.COLORS["accent"], line_color="#17202B")
    f2.legend.location = "bottom_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 2：回溯图（SVG）
# ---------------------------------------------------------------------------
def backup_svg(kind: str) -> str:
    """kind ∈ {"v", "q", "vstar", "qstar"}。空心圆 = 状态，实心点 = 动作。"""
    W, H = 330, 215
    stroke = "#2B323B"
    acc = "#D18B00"
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px;background:#fff;'
           f'border-radius:8px;border:1px solid #E1E6EB" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="Inter, Noto Sans CJK SC, sans-serif">']

    def state(x, y, label=None, lx=14):
        out.append(f'<circle cx="{x}" cy="{y}" r="11" fill="#fff" stroke="{stroke}" stroke-width="2"/>')
        if label:
            out.append(f'<text x="{x + lx}" y="{y + 5}" font-size="14" fill="{stroke}" font-style="italic">{label}</text>')

    def action(x, y, label=None):
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{stroke}"/>')
        if label:
            out.append(f'<text x="{x + 10}" y="{y + 5}" font-size="14" fill="{stroke}" font-style="italic">{label}</text>')

    def line(x1, y1, x2, y2, col=stroke):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.6"/>')

    def arc(cx, cy, r, a1, a2):
        import math
        x1, y1 = cx + r * math.cos(math.radians(a1)), cy + r * math.sin(math.radians(a1))
        x2, y2 = cx + r * math.cos(math.radians(a2)), cy + r * math.sin(math.radians(a2))
        out.append(f'<path d="M{x1:.1f},{y1:.1f} A{r},{r} 0 0,1 {x2:.1f},{y2:.1f}" fill="none" '
                   f'stroke="{acc}" stroke-width="2.5"/>')
        out.append(f'<text x="{cx + r + 6}" y="{cy + r * 0.55 + 4}" font-size="13" fill="{acc}" font-weight="700">max</text>')

    sup = '<tspan baseline-shift="super" font-size="10">{}</tspan>'   # 与正文记号一致：V^π、Q^π、V*、Q*
    title = {"v": "V" + sup.format("π") + "(s)", "q": "Q" + sup.format("π") + "(s,a)",
             "vstar": "V" + sup.format("*") + "(s)", "qstar": "Q" + sup.format("*") + "(s,a)"}[kind]
    out.append(f'<text x="10" y="20" font-size="14" fill="{stroke}" font-weight="700">{title}</text>')
    cx = 130
    if kind in ("v", "vstar"):
        top = (cx, 34)
        acts = [(cx - 70, 100), (cx, 100), (cx + 70, 100)]
        for ax, ay in acts:
            line(top[0], top[1] + 11, ax, ay - 6)
        for ax, ay in acts:
            for dx in (-22, 22):
                line(ax, ay + 6, ax + dx, 170 - 11)
        state(*top, "s")
        if kind == "vstar":
            arc(top[0], top[1], 40, 55, 125)
        for i, (ax, ay) in enumerate(acts):
            action(ax, ay, "a" if i == 2 else None)
            for dx in (-22, 22):
                state(ax + dx, 170, "s′" if (i == 2 and dx > 0) else None, lx=13)
        out.append(f'<text x="{cx + 92}" y="70" font-size="12" fill="#687382">π(a|s)</text>' if kind == "v" else "")
        out.append(f'<text x="{cx + 112}" y="136" font-size="12" fill="#687382">p(s′|s,a)</text>')
        out.append(f'<text x="{cx + 112}" y="152" font-size="12" fill="#687382">奖励 r</text>')
    else:
        top = (cx, 34)
        sps = [(cx - 60, 104), (cx + 60, 104)]
        for sx, sy in sps:
            line(top[0], top[1] + 6, sx, sy - 11)
        for sx, sy in sps:
            for dx in (-26, 0, 26):
                line(sx, sy + 11, sx + dx, 170 - 6)
        action(*top, "s, a")
        for i, (sx, sy) in enumerate(sps):
            state(sx, sy, "s′" if i == 1 else None)
            if kind == "qstar":
                arc(sx, sy, 34, 60, 120)
            for dx in (-26, 0, 26):
                action(sx + dx, 170, "a′" if (i == 1 and dx == 26) else None)
        out.append(f'<text x="{cx + 74}" y="66" font-size="12" fill="#687382">p(s′|s,a), r</text>')
        if kind == "q":
            out.append(f'<text x="{cx + 112}" y="140" font-size="12" fill="#687382">π(a′|s′)</text>')
    out.append(f'<text x="10" y="{H - 8}" font-size="11" fill="#687382">'
               + ("○ 状态　● 动作　先选动作，再由环境决定去哪" if kind in ("v", "vstar")
                  else "○ 状态　● 动作　环境先转移，再选下一个动作")
               + "</text>")
    out.append("</svg>")
    return "".join(out)


def backup_row(kinds, captions):
    cells = "".join(f'<div style="flex:1 1 280px;min-width:240px;text-align:center">{backup_svg(k)}'
                    f'<div style="font-size:13px;color:var(--muted);margin-top:6px">{c}</div></div>'
                    for k, c in zip(kinds, captions))
    return f'<div style="display:flex;flex-wrap:wrap;gap:16px;justify-content:center;margin:1.2em 0">{cells}</div>'


# ---------------------------------------------------------------------------
# 图 3：三状态跟车 MDP
# ---------------------------------------------------------------------------
def following_numbers():
    T, R = make_following_mdp()
    gamma = 0.9
    res = {"T": T, "R": R}
    for name, pi in FOLLOW_POLICIES.items():
        P, Rp = policy_matrices(T, R, pi)
        V = evaluate_exact(T, R, pi, gamma)
        Vi, n, _, _ = evaluate_iterative(T, R, pi, gamma, tol=1e-10)
        res[name] = {"P": P, "R": Rp, "V": V, "V_iter": Vi, "iters": n}
    _, cross = following_values([0.9])
    res["cross"] = cross
    vals, _ = following_values([0.5])
    res["v05"] = {k: v[0] for k, v in vals.items()}
    return res


def fig_following():
    gammas = np.linspace(0.0, 0.9, 91)      # 到 0.9 为止：再往上“一直保持”掉得太快，会把交点附近压扁
    vals, cross = following_values(gammas)
    f = pp.make_figure("三状态跟车 MDP：处在“偏近”时的状态价值 V^π(偏近)", "折扣因子 γ",
                       "V^π(偏近)（越大越好）", height=320, y_range=(-16, 0.5))
    f.line(gammas, vals["一直保持车速"][:, 1], color=pp.COLORS["danger"], line_width=2.4,
           legend_label="一直保持车速")
    f.line(gammas, vals["偏近就提前轻刹"][:, 1], color=pp.COLORS["primary"], line_width=2.4,
           legend_label="偏近就提前轻刹")
    f.add_layout(Span(location=cross, dimension="height", line_color=pp.COLORS["muted"], line_dash="dotted"))
    f.add_layout(Label(x=cross, y=-0.8, text=f"交点 γ ≈ {cross:.3f}", x_offset=6, text_font_size="12px",
                       text_color="#3A4554"))
    f.legend.location = "bottom_left"
    return f


# ---------------------------------------------------------------------------
# 图 4：主交互：停车场 V^π
# ---------------------------------------------------------------------------
def _hex_scale(t):
    a = np.array([0xF4, 0xF1, 0xEA])
    b = np.array([0x0F, 0x6E, 0x7A])
    c = (a + (b - a) * float(np.clip(t, 0, 1))).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def heatmap_data(env, V, pi, Q=None):
    """每个格子：位置、颜色、价值文字、箭头、悬停时显示的 V 与四个 Q（数值列，页面体积小）。"""
    free = [s for s in range(env.n_states) if not env.wall[s] and not env.terminal[s]]
    lo, hi = min(V[free]), max(V[free])
    d = {k: [] for k in ("x", "y", "color", "label", "arrow", "v", "q0", "q1", "q2", "q3")}
    for s in range(env.n_states):
        r, c = env.to_rc(s)
        ch = env.cell(s)
        d["x"].append(c)
        d["y"].append(NROWS - 1 - r)
        q = [np.nan] * 4 if (Q is None or env.wall[s]) else [0.0] * 4 if env.terminal[s] else list(Q[s])
        for a in range(4):
            d[f"q{a}"].append(q[a])
        d["v"].append(np.nan if env.wall[s] else V[s])
        if ch == "#":
            d["color"].append("#2B323B")
            d["label"].append("")
            d["arrow"].append("")
            continue
        if env.terminal[s]:
            d["color"].append("#BFE3C9" if ch == "G" else "#E7B4AE")
            d["label"].append("")             # "车位"/"禁停" 由 heatmap_figure 里的静态标签显示
            d["arrow"].append("")
            continue
        t = 0.5 if hi - lo < 1e-12 else (V[s] - lo) / (hi - lo)
        d["color"].append(_hex_scale(t))
        d["label"].append(f"{V[s]:.1f}")
        if np.allclose(pi[s], pi[s].max()):          # 四个方向等概率
            d["arrow"].append("✢")
        else:
            d["arrow"].append(ARROWS[int(np.argmax(pi[s]))])
    d["text_color"] = ["#FFFFFF" if int(col[1:3], 16) < 0x80 else "#17202B" for col in d["color"]]
    return d


def heatmap_figure(source, title, height=380):
    f = pp.make_figure(title, "", "", height=height, equal_aspect=True,
                       x_range=(-0.55, NCOLS - 0.45), y_range=(-0.55, NROWS - 0.45), tools="save")
    r = f.rect("x", "y", width=0.95, height=0.95, source=source, fill_color="color", line_color=None)
    sr, sc = next((i, l.index("S")) for i, l in enumerate(LAYOUT) if "S" in l)
    f.rect([sc], [NROWS - 1 - sr], width=0.95, height=0.95, fill_color=None, line_color="#D18B00", line_width=3)
    f.add_layout(LabelSet(x="x", y="y", text="arrow", source=source, text_font_size="17px",
                          text_align="center", text_baseline="middle", y_offset=8, text_color="text_color"))
    f.add_layout(LabelSet(x="x", y="y", text="label", source=source, text_font_size="11px",
                          text_align="center", text_baseline="middle", y_offset=-13, text_color="text_color"))
    fixed = {"x": [], "y": [], "t": []}
    for r_, line in enumerate(LAYOUT):
        for c_, ch in enumerate(line):
            if ch in "GX":
                fixed["x"].append(c_)
                fixed["y"].append(NROWS - 1 - r_)
                fixed["t"].append("车位" if ch == "G" else "禁停")
    f.add_layout(LabelSet(x="x", y="y", text="t", source=ColumnDataSource(fixed), text_font_size="12px",
                          text_align="center", text_baseline="middle", text_color="#17202B"))
    f.add_tools(HoverTool(renderers=[r], tooltips=[("V", "@v{0.00}"), ("Q(上)", "@q0{0.00}"),
                                                   ("Q(右)", "@q1{0.00}"), ("Q(下)", "@q2{0.00}"),
                                                   ("Q(左)", "@q3{0.00}")]))
    f.axis.visible = False
    f.grid.visible = False
    return f


def _thin(n, max_pts=150):
    """迭代曲线的下标：前 50 个全取，后面等间隔，总数 ≤ max_pts。"""
    if n <= max_pts:
        return np.arange(n)
    head = np.arange(50)
    tail = np.unique(np.linspace(50, n - 1, max_pts - 50).astype(int))
    return np.concatenate([head, tail])


def parking_case(gamma, slip, reward, policy):
    """一个组合的全部计算结果（精确解、迭代解、Q、残差）。"""
    env = parking_env(slip, reward)
    T, R, act = grid_mdp(env)
    pi = _policy(env, T, R, gamma, policy)
    V = evaluate_exact(T, R, pi, gamma, act)
    Vi, n, deltas, errors = evaluate_iterative(T, R, pi, gamma, tol=1e-10, V_exact=V)
    Q = q_from_v(T, R, V, gamma)
    return {"env": env, "T": T, "R": R, "act": act, "pi": pi, "V": V, "V_iter": Vi, "iters": n,
            "errors": errors, "Q": Q, "res": expectation_residual(T, R, pi, V, gamma, act)}


def fig_parking():
    def compute(gamma, slip, reward, policy):
        c = parking_case(gamma, slip, reward, policy)
        env, V = c["env"], c["V"]
        idx = _thin(len(c["errors"]))
        k = idx + 1
        e0 = max(np.max(np.abs(V)), 1e-12)
        return {
            "cells": heatmap_data(env, V, c["pi"], c["Q"]),
            "conv": {"k": k, "err": np.maximum(c["errors"][idx], 1e-13),
                     "bound": np.maximum(e0 * gamma ** k, 1e-13)},
            "metrics": {
                "V(起点) 精确解": f"{V[env.start]:.4f}",
                "V(起点) 迭代解": f"{c['V_iter'][env.start]:.4f}",
                "迭代轮数": f"{c['iters']}",
                "期望方程残差": f"{c['res']:.1e}",
                "有效视野 1/(1−γ)": f"{1 / (1 - gamma):.0f} 步",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("gamma", GAMMAS, "折扣因子 γ", default=0.9),
        pp.Param("slip", SLIPS, "打滑概率", default=0.1),
        pp.Param("reward", REWARD_NAMES, "奖励设置", widget="select", default=REWARD_NAMES[0]),
        pp.Param("policy", POLICIES, "被评估的策略 π", widget="select", default=POLICIES[0]),
    ], compute)
    f = heatmap_figure(grid.source("cells"), "状态价值 V^π(s)（精确解）与策略 π 的箭头", height=400)
    fc = pp.make_figure("迭代解逼近精确解：max_s |V_k(s) − V^π(s)|", "迭代轮数 k", "误差（对数轴）",
                        height=400, y_axis_type="log")
    src = grid.source("conv")
    fc.line("k", "err", source=src, color=pp.COLORS["primary"], line_width=2.4, legend_label="实际误差")
    fc.line("k", "bound", source=src, color=pp.COLORS["accent"], line_width=2, line_dash="dashed",
            legend_label="理论上界 γ^k · max|V^π|")
    fc.legend.location = "top_right"
    return column(grid.controls(ncols=2), row(f, fc, sizing_mode="stretch_width"), sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 5：采样验证 V^π(S) = E[G]
# ---------------------------------------------------------------------------
MC_SEEDS = 5
MC_EPISODES = 2000
MC_GAMMA = 0.9
MC_SLIPS = [0.0, 0.1, 0.2, 0.3]
MC_POLICIES = POLICIES[:2]


def _mc_runs(slip, policy):
    env = parking_env(slip)
    T, R, act = grid_mdp(env)
    pi = _policy(env, T, R, MC_GAMMA, policy)
    seeds = spawn_seeds(202, MC_SEEDS)

    def run(seed):
        return sample_returns(env, pi, MC_GAMMA, MC_EPISODES, int(seed))

    def compute():
        return np.array(pmap(run, seeds, workers=4))

    G = cached(SLUG, "mc", compute, version=1, slip=slip, policy=policy, gamma=MC_GAMMA,
               n=MC_EPISODES, seeds=MC_SEEDS)
    return G, evaluate_exact(T, R, pi, MC_GAMMA, act)[env.start]


def fig_mc():
    ep = np.unique(np.geomspace(1, MC_EPISODES, 160).astype(int))

    def compute(slip, policy):
        G, v = _mc_runs(slip, policy)
        run_mean = np.cumsum(G, axis=1) / np.arange(1, MC_EPISODES + 1)
        finals = run_mean[:, -1]
        return {
            "mc": pp.band_data(ep, run_mean[:, ep - 1]),
            "exact": {"x": [1, MC_EPISODES], "y": [v, v]},
            "metrics": {"精确解 V^π(起点)": f"{v:.3f}",
                        f"{MC_EPISODES} 个 episode 的样本平均": f"{finals.mean():.3f}",
                        f"{MC_SEEDS} 个 seed 的范围": f"{finals.min():.3f} ~ {finals.max():.3f}",
                        "单个 G 的标准差": f"{G.std():.2f}"},
        }

    grid = pp.ParamGrid([pp.Param("slip", MC_SLIPS, "打滑概率", default=0.2),
                         pp.Param("policy", MC_POLICIES, "策略", widget="select")], compute)
    f = pp.make_figure(f"从起点出发的回报 G 的样本平均（γ = {MC_GAMMA}）", "episode 数（对数轴）",
                       "前 n 个 episode 的平均回报", height=320, x_axis_type="log")
    pp.add_band(f, grid.source("mc"), legend_label=f"样本平均（带：{MC_SEEDS} 个 seed 的最小~最大）")
    for col in ("lo", "hi"):                      # Band 不参与自动定范围：加两条透明线，让纵轴容纳整条色带
        f.line("x", col, source=grid.source("mc"), line_alpha=0.0)
    f.line("x", "y", source=grid.source("exact"), color=pp.COLORS["accent"], line_width=2.2,
           line_dash="dashed", legend_label="线性方程组的精确解 V^π(起点)")
    f.legend.location = "bottom_right"
    return grid.layout(f, ncols=2)


def mc_numbers():
    G, v = _mc_runs(0.2, MC_POLICIES[1])
    G0, v0 = _mc_runs(0.0, MC_POLICIES[1])
    Gr, vr = _mc_runs(0.2, MC_POLICIES[0])
    return {"hand_v": v, "hand_mean": G.mean(axis=1), "hand_std": G.std(),
            "hand0_std": G0.std(), "hand0_v": v0, "rand_v": vr, "rand_std": Gr.std(),
            "rand_mean": Gr.mean(axis=1)}


# ---------------------------------------------------------------------------
# 图 6：γ = 1 + 永远到不了终点
# ---------------------------------------------------------------------------
def gamma_one_numbers():
    env = parking_env(0.0)
    T, R, act = grid_mdp(env)
    up = policy_deterministic(np.zeros(env.n_states, dtype=int))
    out = {}
    for g in [0.9, 0.99, 1.0]:
        traj, V = [0.0], np.zeros(env.n_states)
        P, Rp = policy_matrices(T, R, up)
        for _ in range(300):
            V = Rp + g * P @ V
            traj.append(V[env.start])
        try:
            exact = evaluate_exact(T, R, up, g, act)[env.start]
        except np.linalg.LinAlgError:
            exact = None
        A = np.eye(int(act.sum())) - g * P[np.ix_(act, act)]
        out[g] = {"traj": np.array(traj), "exact": exact, "cond": float(np.linalg.cond(A))}
    return out


def fig_gamma_one():
    d = gamma_one_numbers()
    f = pp.make_figure("“一直向上”的策略：起点价值 V_k(起点) 随迭代轮数", "迭代轮数 k", "V_k(起点)", height=300)
    k = np.arange(301)
    for (g, col) in zip([0.9, 0.99, 1.0], [pp.PALETTE[0], pp.PALETTE[3], pp.COLORS["danger"]]):
        lab = f"γ = {g:g}" + (f"（精确解 {d[g]['exact']:.0f}）" if d[g]["exact"] is not None else "（无解，发散）")
        f.line(k, d[g]["traj"], color=col, line_width=2.4, legend_label=lab)
        if d[g]["exact"] is not None:
            f.add_layout(Span(location=d[g]["exact"], dimension="width", line_color=col, line_dash="dashed"))
    f.legend.location = "bottom_left"
    return f


# ---------------------------------------------------------------------------
# 图 7：奖励设计失误
# ---------------------------------------------------------------------------
def fig_reward_hack(gamma=0.95, slip=0.1):
    figs = []
    for rname, title in [(REWARD_NAMES[0], "每步 −1：最优策略开去车位"),
                         (REWARD_NAMES[3], "每步 +1：最优策略“不想停车”")]:
        c = parking_case(gamma, slip, rname, POLICIES[2])
        figs.append(heatmap_figure(ColumnDataSource(heatmap_data(c["env"], c["V"], c["pi"], c["Q"])),
                                   f"{title}（V*，γ = {gamma}）", height=330))
    return row(*figs, sizing_mode="stretch_width")


def reward_hack_numbers(gamma=0.95, slip=0.1):
    out = {}
    for rname in [REWARD_NAMES[0], REWARD_NAMES[3]]:
        c = parking_case(gamma, slip, rname, POLICIES[2])
        env = c["env"]
        # 从起点按最优策略走（取最可能的转移），看能不能到车位
        s, steps = env.start, 0
        while not env.terminal[s] and steps < 100:
            outs = env.P[s][int(np.argmax(c["pi"][s]))]
            s = max(outs, key=lambda o: o[0])[1]
            steps += 1
        out[rname] = {"V_start": c["V"][env.start], "reaches": bool(env.terminal[s] and env.cell(s) == "G"),
                      "steps": steps}
    out["forever"] = 1.0 / (1 - gamma)
    return out


# ---------------------------------------------------------------------------
# 正文数字
# ---------------------------------------------------------------------------
def worked_example():
    """格子 (3,5)（禁停区正上方）：随机策略、γ=0.9、无打滑、标准奖励下的贝尔曼期望方程逐项代入。"""
    gamma = 0.9
    c = parking_case(gamma, 0.0, REWARD_NAMES[0], POLICIES[0])
    env, V = c["env"], c["V"]
    s = env.to_s(3, 5)
    up, left = env.to_s(2, 5), env.to_s(3, 4)
    terms = {"up": -1 + gamma * V[up], "right": -1 + gamma * V[s], "down": -20.0, "left": -1 + gamma * V[left]}
    cs = parking_case(gamma, 0.0, REWARD_NAMES[0], POLICIES[2])
    Vs = cs["V"]
    star_terms = {"up": -1 + gamma * Vs[up], "right": -1 + gamma * Vs[s], "down": -20.0,
                  "left": -1 + gamma * Vs[left]}
    return {"V_s": V[s], "V_up": V[up], "V_left": V[left], "terms": terms,
            "rhs": 0.25 * sum(terms.values()),
            "Vs_s": Vs[s], "Vs_up": Vs[up], "Vs_left": Vs[left], "star_terms": star_terms,
            "Vs_start": Vs[env.start], "V_start": V[env.start],
            "opt_res": optimality_residual(cs["T"], cs["R"], Vs, gamma, cs["act"]),
            "rand_opt_res": optimality_residual(c["T"], c["R"], V, gamma, c["act"]),
            "vi_iters": value_iteration(cs["T"], cs["R"], gamma)[2]}


def slip_numbers():
    out = {}
    for slip in SLIPS:
        c = parking_case(0.9, slip, REWARD_NAMES[0], POLICIES[2])
        h = parking_case(0.9, slip, REWARD_NAMES[0], POLICIES[1])
        out[slip] = {"opt": c["V"][c["env"].start], "hand": h["V"][h["env"].start]}
    return out


def gamma_numbers():
    out = {}
    for g in GAMMAS:
        c = parking_case(g, 0.1, REWARD_NAMES[0], POLICIES[0])
        o = parking_case(g, 0.1, REWARD_NAMES[0], POLICIES[2])
        out[g] = {"rand_iters": c["iters"], "rand_v": c["V"][c["env"].start], "opt_v": o["V"][o["env"].start]}
    return out


def horizon_table():
    rows = []
    for dt in [0.1, 0.5]:
        for g in [0.9, 0.99, 0.999]:
            rows.append((dt, g, 1 / (1 - g), dt / (1 - g), np.log(0.5) / np.log(g) * dt))
    return rows


def q_linear_check(gamma=0.9, slip=0.1):
    """练习 7：直接解 |S||A| 维线性方程组 Q = R + γ (TΠ) Q，与 q_from_v(evaluate_exact) 对照。"""
    env = parking_env(slip)
    T, R, act = grid_mdp(env)
    pi = policy_random(env.n_states)
    S, A = env.n_states, env.n_actions
    idx = [(s, a) for s in np.flatnonzero(act) for a in range(A)]
    pos = {sa: i for i, sa in enumerate(idx)}
    M = np.eye(len(idx))
    b = np.zeros(len(idx))
    for i, (s, a) in enumerate(idx):
        b[i] = R[a, s]
        for s2 in np.flatnonzero(T[a, s] > 0):
            if not act[s2]:
                continue                       # 终止状态：Q = 0
            for a2 in range(A):
                M[i, pos[(s2, a2)]] -= gamma * T[a, s, s2] * pi[s2, a2]
    q = np.linalg.solve(M, b)
    Q_ref = q_from_v(T, R, evaluate_exact(T, R, pi, gamma, act), gamma)
    err = max(abs(q[i] - Q_ref[s, a]) for i, (s, a) in enumerate(idx))
    return {"n": len(idx), "err": float(err)}


def reward_hack_scan(slip=0.1):
    """“设计失误”奖励下，各 γ 的最优策略从起点出发能否开进车位。"""
    out = {}
    for g in GAMMAS:
        c = parking_case(g, slip, REWARD_NAMES[3], POLICIES[2])
        env = c["env"]
        s, steps = env.start, 0
        while not env.terminal[s] and steps < 100:
            outs = env.P[s][int(np.argmax(c["pi"][s]))]
            s = max(outs, key=lambda o: o[0])[1]
            steps += 1
        out[g] = bool(env.terminal[s] and env.cell(s) == "G")
    return out


def exercise_numbers():
    """练习 8、11 的参考答案。"""
    _, c20 = following_values([0.9], emergency_cost=20.0)
    _, c05 = following_values([0.9], p_danger=0.5)
    late_risky = [0.0] * 6 + [0.9 * -10.0 + 0.1 * -100.0]
    c11 = _crossover(lambda g: discounted_return(EARLY, g) - discounted_return(late_risky, g), 0.01, 0.99)
    return {"cross_e20": c20, "cross_p05": c05, "cross_risky": c11}


def contraction_rate(gamma, slip=0.1, policy=POLICIES[0]):
    """主交互图默认奖励下，迭代误差后半段的实际每轮缩小倍数（几何平均）。"""
    e = parking_case(gamma, slip, REWARD_NAMES[0], policy)["errors"]
    n = len(e)
    i, j = n // 4, n // 2
    return float((e[j] / e[i]) ** (1.0 / (j - i)))
