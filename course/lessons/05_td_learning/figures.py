"""第 05 课的交互图。计算全部在 rlcourse/algos/td.py，这里只负责调用、缓存和画图。

页面正文里引用的数字放在 NUMS 字典里（由各作图函数填入），build_page.py 先作图再写正文。
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Arrow, ColumnDataSource, CustomJS, LabelSet, NormalHead, Span

import rl_page as pp
from rlcourse.algos import td
from rlcourse.common import cached, moving_average, pmap, spawn_seeds
from rlcourse.envs import make_cliff

SLUG = "05_td_learning"
VERSION = 1

N_SEEDS = 10            # 悬崖实验的 seed 数（表格方法便宜，可以多一点）
N_EP = 500              # 每个 seed 训练的 episode 数
SEEDS = spawn_seeds(2025, N_SEEDS)

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
EPSS = [0.0, 0.05, 0.1, 0.2, 0.3]
GAMMAS = [0.9, 0.95, 1.0]
SWEEP_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
METHODS = ["sarsa", "q_learning", "expected_sarsa", "double_q"]
GRID_METHODS = ["sarsa", "q_learning", "expected_sarsa"]   # 主交互图（α×ε×γ）里的算法
MAX_STEPS = 1000        # 单个 episode 的步数上限（截断，不是终止；目标仍然自举）
MCOLOR = {"sarsa": pp.PALETTE[0], "q_learning": pp.PALETTE[2], "expected_sarsa": pp.PALETTE[3],
          "double_q": pp.PALETTE[5]}

NUMS: dict = {}
_ENV = make_cliff()


def _fmt(x, nd=1):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# 训练 + 缓存
# ---------------------------------------------------------------------------
def cliff_runs(method, alpha, eps, gamma):
    """某个算法、某组超参数下 N_SEEDS 个 seed 的训练结果（带磁盘缓存）。"""
    def compute():
        env = make_cliff()
        R, L, Q = [], [], []
        for seed in SEEDS:
            res = td.run_control(method, env, N_EP, alpha, eps, gamma, seed, max_steps=MAX_STEPS)
            R.append(res.returns)
            L.append(res.lengths)
            Q.append(res.Q)
        return {"returns": np.array(R, dtype=np.float32), "lengths": np.array(L, dtype=np.int32),
                "Q": np.array(Q, dtype=np.float32)}

    return cached(SLUG, "cliff", compute, version=VERSION, method=method, alpha=alpha, eps=eps,
                  gamma=gamma, n_ep=N_EP, seeds=SEEDS, max_steps=MAX_STEPS)


def precompute(workers=4):
    """在父进程做任何其他计算之前，用 pmap 并行把所有悬崖训练跑完并写入缓存。"""
    t0 = time.time()
    tasks = set(itertools.product(GRID_METHODS, ALPHAS, EPSS, GAMMAS))
    tasks |= set(itertools.product(METHODS, SWEEP_ALPHAS, [0.1], [1.0]))
    tasks = sorted(tasks)
    pmap(lambda t: (cliff_runs(*t), None)[1], tasks, workers=workers)
    rw = [("td", a) for a in RW_TD_ALPHAS] + [("mc", a) for a in RW_MC_ALPHAS]
    pmap(lambda t: (_rw_runs(*t), None)[1], rw, workers=workers)
    pmap(lambda n: (_maxbias_runs(n), None)[1], MB_NB, workers=workers)
    print(f"[05] 预计算完成：{len(tasks)} 组悬崖训练 × {N_SEEDS} seed，用时 {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# 图 0：开车回家（例 6.1）：MC 与 TD 的更新方向
# ---------------------------------------------------------------------------
def fig_drive_home():
    d = td.drive_home_updates()
    names = [n for n, _, _ in td.DRIVE_HOME]
    x = d["elapsed"]
    pred = d["pred_total"]
    NUMS["drive_pred"] = pred
    NUMS["drive_mc"] = d["mc"]
    NUMS["drive_td"] = d["td"]
    figs = []
    short = ["办公室", "停车场（下雨）", "下高速", "卡车后面", "家门口", "到家"]
    xoff = [8, 8, 8, -8, -12, 6]
    yoff = [-4, 6, -14, 8, 8, -16]
    align = ["left", "left", "left", "right", "right", "left"]
    for kind, title in (("mc", "MC：到家后才改，都指向 43 分钟"),
                        ("td", "TD：每到一站就改，指向下一站的预测")):
        f = pp.make_figure(title, "已经开了多少分钟", "预计全程用时（分钟）", height=300,
                           x_range=(-3, 50), y_range=(27, 47), tools="save")
        f.line(x, pred, color=pp.COLORS["muted"], line_width=2)
        f.scatter(x, pred, size=9, color=pp.COLORS["primary"])
        src = ColumnDataSource(dict(x=x, y=pred, name=short, xo=xoff, yo=yoff, al=align))
        f.add_layout(LabelSet(x="x", y="y", text="name", source=src, text_font_size="10px",
                              x_offset="xo", y_offset="yo", text_align="al", text_color="#3A4554"))
        n = len(names) - 1
        for i in range(n):
            target = d["pred_total"][-1] if kind == "mc" else pred[i + 1]
            if abs(target - pred[i]) < 1e-9:
                continue
            f.add_layout(Arrow(end=NormalHead(size=9, fill_color=pp.COLORS["danger"],
                                              line_color=pp.COLORS["danger"]),
                               x_start=x[i], y_start=pred[i], x_end=x[i], y_end=target,
                               line_color=pp.COLORS["danger"], line_width=2))
        if kind == "mc":
            f.add_layout(Span(location=43, dimension="width", line_dash="dashed",
                              line_color=pp.COLORS["accent"], line_width=1.5))
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 回溯图（backup diagram）：手写 SVG
# ---------------------------------------------------------------------------
def _svg_state(x, y, term=False):
    if term:
        return f'<rect x="{x - 9}" y="{y - 9}" width="18" height="18" fill="#9AA3AF" stroke="#3A4554"/>'
    return f'<circle cx="{x}" cy="{y}" r="10" fill="#fff" stroke="#3A4554" stroke-width="1.8"/>'


def _svg_action(x, y, hl=False):
    color = "#C2453C" if hl else "#3A4554"
    return f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}"/>'


def _svg_line(x1, y1, x2, y2, hl=False):
    color = "#C2453C" if hl else "#6C7787"
    w = 2.4 if hl else 1.4
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>'


def _svg_text(x, y, text, size=13, weight="normal", color="#17202B"):
    return (f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" font-family="Inter, Noto Sans CJK SC, sans-serif">{text}</text>')


def _svg_arc(cx, y, half):
    return (f'<path d="M {cx - half} {y} Q {cx} {y + 12} {cx + half} {y}" fill="none" '
            f'stroke="#C2453C" stroke-width="2"/>')


def backup_svg_prediction():
    """MC / TD(0) / DP 三种预测方法的回溯图。"""
    parts = []
    # MC：一条链一直到终点
    cx = 110
    parts.append(_svg_text(cx, 20, "蒙特卡洛 MC", 14, "bold"))
    parts.append(_svg_line(cx, 40, cx, 225, True))
    parts.append(_svg_line(cx, 258, cx, 272, True))
    for k in range(3):
        parts.append(_svg_state(cx, 40 + 64 * k))
        parts.append(_svg_action(cx, 72 + 64 * k, True))
    parts.append(_svg_text(cx, 247, "⋮", 16))
    parts.append(_svg_state(cx, 280, term=True))
    parts.append(_svg_text(cx, 312, "一直采样到终点", 12, color="#3A4554"))
    parts.append(_svg_text(cx, 329, "目标：Gₜ", 12, color="#3A4554"))
    # TD(0)：只看一步
    cx = 330
    parts.append(_svg_text(cx, 20, "时序差分 TD(0)", 14, "bold"))
    parts.append(_svg_line(cx, 40, cx, 80, True))
    parts.append(_svg_line(cx, 80, cx, 120, True))
    parts.append(_svg_state(cx, 40))
    parts.append(_svg_action(cx, 80, True))
    parts.append(_svg_state(cx, 120))
    parts.append(_svg_text(cx + 28, 125, "V(s′)", 12, color="#C2453C"))
    parts.append(_svg_text(cx, 160, "只采样一步", 12, color="#3A4554"))
    parts.append(_svg_text(cx, 177, "再用 V(s′) 顶替后面的全部", 12, color="#3A4554"))
    parts.append(_svg_text(cx, 194, "目标：r + γV(s′)", 12, color="#3A4554"))
    # DP：一步，但展开所有分支
    cx = 560
    parts.append(_svg_text(cx, 20, "动态规划 DP", 14, "bold"))
    for dx in (-50, 50):
        parts.append(_svg_line(cx, 40, cx + dx, 80))
        for ddx in (-20, 20):
            parts.append(_svg_line(cx + dx, 80, cx + dx + ddx, 120))
    for dx in (-50, 50):
        parts.append(_svg_action(cx + dx, 80))
        for ddx in (-20, 20):
            parts.append(_svg_state(cx + dx + ddx, 120))
    parts.append(_svg_state(cx, 40))
    parts.append(_svg_text(cx, 160, "不采样：用模型 p(s′,r|s,a)", 12, color="#3A4554"))
    parts.append(_svg_text(cx, 177, "把所有分支加权求和", 12, color="#3A4554"))
    parts.append(_svg_text(cx, 194, "目标：E[r + γV(s′)]", 12, color="#3A4554"))
    legend = (_svg_state(40, 355) + _svg_text(100, 360, "状态 s", 12)
              + _svg_action(170, 355) + _svg_text(220, 360, "动作 a", 12)
              + _svg_line(270, 355, 300, 355, True) + _svg_text(370, 360, "实际采样的一条路", 12))
    body = "".join(parts) + legend
    return (f'<div class="rl-svg" style="max-width:680px;margin:0.5em 0;background:var(--plot-bg);border-radius:8px;padding:8px 4px;">'
            f'<svg viewBox="0 0 680 375" width="100%" role="img" aria-label="MC、TD、DP 的回溯图">{body}</svg></div>')


def backup_svg_control():
    """SARSA / Q-learning / Expected SARSA 的回溯图（从 (s,a) 出发）。"""
    parts = []
    titles = [(110, "SARSA"), (330, "Q-learning"), (560, "Expected SARSA")]
    for cx, t in titles:
        parts.append(_svg_text(cx, 20, t, 14, "bold"))
        parts.append(_svg_line(cx, 40, cx, 80, True))
        parts.append(_svg_action(cx, 40, True))
    # SARSA：只沿实际选的 a'
    cx = 110
    parts.append(_svg_line(cx, 80, cx, 125, True))
    parts.append(_svg_action(cx, 125, True))
    parts.append(f'<text x="{cx + 12}" y="130" font-size="12" fill="#C2453C" '
                 f'font-family="Inter, Noto Sans CJK SC, sans-serif">a′（真选的）</text>')
    parts.append(_svg_text(cx, 170, "r + γ Q(s′, a′)", 13, color="#3A4554"))
    # Q-learning：所有 a'，取 max
    cx = 330
    for dx in (-54, -18, 18, 54):                          # 4 个动作（上右下左）
        parts.append(_svg_line(cx, 80, cx + dx, 125))
        parts.append(_svg_action(cx + dx, 125))
    parts.append(_svg_arc(cx, 112, 40))
    parts.append(_svg_text(cx, 150, "max", 12, "bold", "#C2453C"))
    parts.append(_svg_text(cx, 170, "r + γ max_a′ Q(s′, a′)", 13, color="#3A4554"))
    # Expected SARSA：所有 a'，按 π 加权
    cx = 560
    for dx, p in ((-54, "ε/4"), (-18, "1−¾ε"), (18, "ε/4"), (54, "ε/4")):   # 第 2 个是贪心动作
        parts.append(_svg_line(cx, 80, cx + dx, 125))
        parts.append(_svg_action(cx + dx, 125))
        parts.append(_svg_text(cx + dx, 145, p, 10, color="#687382"))
    parts.append(_svg_text(cx, 170, "r + γ Σ π(a′|s′) Q(s′, a′)", 13, color="#3A4554"))
    for cx, _ in titles:                                   # 状态圆最后画，盖住穿过它的连线
        parts.append(_svg_state(cx, 80))
    body = "".join(parts)
    return (f'<div class="rl-svg" style="max-width:680px;margin:0.5em 0;background:var(--plot-bg);border-radius:8px;padding:8px 4px;">'
            f'<svg viewBox="0 0 680 185" width="100%" role="img" aria-label="SARSA、Q-learning、Expected SARSA 的回溯图">'
            f'{body}</svg></div>')


# ---------------------------------------------------------------------------
# 图 1：随机游走 TD vs MC
# ---------------------------------------------------------------------------
RW_TD_ALPHAS = [0.05, 0.1, 0.15]
RW_MC_ALPHAS = [0.01, 0.02, 0.03, 0.04]
RW_RUNS = 100
RW_EP = 100
RW_SNAPS = (0, 1, 10, 100)
RW_SEEDS = spawn_seeds(605, RW_RUNS)


def _rw_runs(method, alpha):
    fn = td.td0_prediction if method == "td" else td.mc_prediction

    def compute():
        rms, snaps = [], None
        for i, seed in enumerate(RW_SEEDS):
            r, sn = fn(RW_EP, alpha, seed, snapshot_at=RW_SNAPS if i == 0 else ())
            rms.append(r)
            if i == 0:
                snaps = sn
        return {"rms": np.array(rms), "snaps": snaps}

    return cached(SLUG, "randomwalk", compute, version=VERSION, method=method, alpha=alpha,
                  n_ep=RW_EP, seeds=RW_SEEDS)


def fig_random_walk():
    ep = np.arange(RW_EP + 1)
    true = td.random_walk_true_values()
    # 正文用的数字：各 α 的最终 RMS
    for a in RW_TD_ALPHAS:
        NUMS[f"rw_td_{a}"] = _rw_runs("td", a)["rms"][:, -1].mean()
    for a in RW_MC_ALPHAS:
        NUMS[f"rw_mc_{a}"] = _rw_runs("mc", a)["rms"][:, -1].mean()
    r15 = _rw_runs("td", 0.15)["rms"].mean(0)
    NUMS["rw_td15_min"], NUMS["rw_td15_argmin"], NUMS["rw_td15_end"] = r15.min(), int(r15.argmin()), r15[-1]
    NUMS["rw_td_best"] = min(NUMS[f"rw_td_{a}"] for a in RW_TD_ALPHAS)
    NUMS["rw_mc_best"] = min(NUMS[f"rw_mc_{a}"] for a in RW_MC_ALPHAS)

    def compute(a_td, a_mc):
        rt, rm = _rw_runs("td", a_td), _rw_runs("mc", a_mc)
        snap_cols = {"x": np.arange(1, 6)}
        for k in RW_SNAPS:
            snap_cols[f"td{k}"] = rt["snaps"][k]
            snap_cols[f"mc{k}"] = rm["snaps"][k]
        return {
            "td": pp.band_data(ep, rt["rms"], 25, 75),
            "mc": pp.band_data(ep, rm["rms"], 25, 75),
            "snap": snap_cols,
            "metrics": {
                "TD 第 100 回合 RMS": rt["rms"][:, -1].mean(),
                "MC 第 100 回合 RMS": rm["rms"][:, -1].mean(),
                "TD 第 10 回合 RMS": rt["rms"][:, 10].mean(),
                "MC 第 10 回合 RMS": rm["rms"][:, 10].mean(),
                "重复次数": f"{RW_RUNS}",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("a_td", RW_TD_ALPHAS, "TD(0) 步长 α", default=0.1),
        pp.Param("a_mc", RW_MC_ALPHAS, "MC 步长 α", default=0.02),
    ], compute, metric_formats={k: "{:.3f}" for k in ["TD 第 100 回合 RMS", "MC 第 100 回合 RMS",
                                                       "TD 第 10 回合 RMS", "MC 第 10 回合 RMS"]})
    snap = grid.source("snap")
    f1 = pp.make_figure("TD(0) 的估计逐渐靠近真值（第 1 次重复）", "状态", "估计价值 V(s)", height=300,
                        y_range=(-0.02, 1.0), tools="save")
    f1.line(np.arange(1, 6), true, color="#17202B", line_width=2.5, legend_label="真值 1/6 … 5/6")
    for k, c in zip(RW_SNAPS, ["#B7BEC8", "#9AA3AF", pp.PALETTE[1], pp.COLORS["primary"]]):
        f1.line("x", f"td{k}", source=snap, color=c, line_width=2, legend_label=f"第 {k} 回合后")
        f1.scatter("x", f"td{k}", source=snap, color=c, size=6)
    f1.xaxis.ticker = [1, 2, 3, 4, 5]
    f1.xaxis.major_label_overrides = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}
    f1.legend.location = "bottom_right"
    f1.legend.label_text_font_size = "10px"
    f2 = pp.make_figure("RMS 误差（5 个状态平均）", "episode", "RMS 误差", height=300, y_range=(0, 0.26))
    pp.add_band(f2, grid.source("td"), color=pp.COLORS["primary"], legend_label="TD(0)")
    pp.add_band(f2, grid.source("mc"), color=pp.COLORS["danger"], legend_label="常数步长 MC")
    f2.legend.location = "top_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def batch_numbers():
    """选读：批量更新下 TD 与 MC 的不动点（用少量 episode 演示二者不同）。"""
    def compute():
        from rlcourse.common import make_rng
        rng = make_rng(7)
        eps = [td.random_walk_episode(rng) for _ in range(10)]
        v_td = td.batch_prediction(eps, "td")
        v_mc = td.batch_prediction(eps, "mc")
        return v_td, v_mc
    v_td, v_mc = cached(SLUG, "batch", compute, version=VERSION)
    true = td.random_walk_true_values()
    NUMS["batch_td_rms"] = float(np.sqrt(np.mean((v_td - true) ** 2)))
    NUMS["batch_mc_rms"] = float(np.sqrt(np.mean((v_mc - true) ** 2)))
    return v_td, v_mc


# ---------------------------------------------------------------------------
# 图 2：悬崖行走主实验：α × ε × γ
# ---------------------------------------------------------------------------
def _cells_source(env):
    xs, ys, colors, labels = [], [], [], []
    for s in range(env.n_states):
        r, c = env.to_rc(s)
        ch = env.cell(s)
        xs.append(c)
        ys.append(env.nrows - 1 - r)
        colors.append({"X": "#E7B4AE", "S": "#DCE9EC", "G": "#F6E3B4"}.get(ch, "#F2F5F7"))
        labels.append({"X": "悬崖", "S": "起点", "G": "终点"}.get(ch, ""))
    return ColumnDataSource(dict(x=xs, y=ys, color=colors, label=labels))


def _path_xy(env, path, offset):
    xs = [env.to_rc(s)[1] for s in path]
    ys = [env.nrows - 1 - env.to_rc(s)[0] + offset for s in path]
    return xs, ys


def _summarize(method, alpha, eps, gamma):
    d = cliff_runs(method, alpha, eps, gamma)
    R, L, Q = d["returns"].astype(float), d["lengths"].astype(float), d["Q"]
    paths = [td.greedy_path(_ENV, q) for q in Q]
    reached = [_ENV.terminal[p[-1]] for p in paths]
    plen = [len(p) - 1 for p, ok in zip(paths, reached) if ok]
    hug = [td.cliff_adjacent_steps(_ENV, p) >= 8 for p, ok in zip(paths, reached) if ok]
    falls = td.falls_per_episode(R, L)
    return {"R": R, "L": L, "paths": paths, "reached": reached, "plen": plen, "hug": hug, "falls": falls}


def _first_reached(s):
    return next((i for i, ok in enumerate(s["reached"]) if ok), 0)


def _smooth_curve(R, w=10, step=5):
    ep = np.arange(1, R.shape[1] + 1)
    sm = np.array([moving_average(r, w) for r in R])
    idx = np.r_[np.arange(step - 1, R.shape[1], step)]
    return ep[idx], sm[:, idx]


def fig_cliff():
    env = _ENV
    # 正文用的默认数字（α=0.5, ε=0.1, γ=1）
    for m in METHODS:
        s = _summarize(m, 0.5, 0.1, 1.0)
        NUMS[f"cl_{m}_last100"] = s["R"][:, -100:].mean()
        NUMS[f"cl_{m}_falls"] = s["falls"][:, -100:].mean()
        NUMS[f"cl_{m}_plen"] = np.median(s["plen"]) if s["plen"] else float("nan")
        NUMS[f"cl_{m}_hug"] = int(np.sum(s["hug"]))
        NUMS[f"cl_{m}_reached"] = int(np.sum(s["reached"]))
    s0 = _summarize("sarsa", 0.5, 0.0, 1.0)
    q0 = _summarize("q_learning", 0.5, 0.0, 1.0)
    NUMS["cl_eps0_sarsa_plen"] = np.median(s0["plen"])
    NUMS["cl_eps0_q_plen"] = np.median(q0["plen"])
    for e in (0.05, 0.3):
        q = _summarize("q_learning", 0.5, e, 1.0)
        NUMS[f"cl_q_last_eps{e}"] = q["R"][:, -100:].mean()
    s9 = _summarize("sarsa", 0.5, 0.1, 0.9)
    q9 = _summarize("q_learning", 0.5, 0.1, 0.9)
    NUMS["cl_g09_s_last"], NUMS["cl_g09_q_last"] = s9["R"][:, -100:].mean(), q9["R"][:, -100:].mean()
    NUMS["cl_g09_s_reached"] = int(np.sum(s9["reached"]))
    NUMS["cl_g09_s_reached_eps03"] = int(np.sum(_summarize("sarsa", 0.5, 0.3, 0.9)["reached"]))
    NUMS["cl_g1_s_reached_eps03"] = int(np.sum(_summarize("sarsa", 0.5, 0.3, 1.0)["reached"]))
    NUMS["cl_g1_s_last_eps03"] = _summarize("sarsa", 0.5, 0.3, 1.0)["R"][:, -100:].mean()
    NUMS["cl_g09_s_last_eps03"] = _summarize("sarsa", 0.5, 0.3, 0.9)["R"][:, -100:].mean()
    for a in ALPHAS:
        NUMS[f"cl_s_reached_a{a}"] = int(np.sum(_summarize("sarsa", a, 0.1, 1.0)["reached"]))
        NUMS[f"cl_e_reached_a{a}"] = int(np.sum(_summarize("expected_sarsa", a, 0.1, 1.0)["reached"]))
    NUMS["cl_q_reached_min"] = min(int(np.sum(_summarize("q_learning", a, 0.1, 1.0)["reached"])) for a in ALPHAS)
    NUMS["cl_eps005_sarsa_plen"] = np.median(_summarize("sarsa", 0.5, 0.05, 1.0)["plen"])
    NUMS["cl_q_plen_all_eps"] = sorted({float(np.median(_summarize("q_learning", 0.5, e, 1.0)["plen"])) for e in EPSS})
    s3 = _summarize("sarsa", 0.5, 0.3, 1.0)
    NUMS["cl_eps03_sarsa_plen"] = np.median(s3["plen"]) if s3["plen"] else float("nan")

    def compute(alpha, eps, gamma):
        out, metrics = {}, {}
        for m in GRID_METHODS:
            s = _summarize(m, alpha, eps, gamma)
            x, runs = _smooth_curve(s["R"])
            out[m] = pp.band_data(x, runs)
        ss = _summarize("sarsa", alpha, eps, gamma)
        sq = _summarize("q_learning", alpha, eps, gamma)
        # 代表 seed：各取第一个贪心路径能走到终点的 seed（都走不到就取第 1 个）；两条线上下错开一点
        ks, kq = _first_reached(ss), _first_reached(sq)
        sx, sy = _path_xy(env, ss["paths"][ks], 0.09)
        qx, qy = _path_xy(env, sq["paths"][kq], -0.09)
        n = max(len(sx), len(qx))
        pad = lambda a: list(a) + [a[-1]] * (n - len(a))
        out["path_s"] = {"x": sx, "y": sy}
        out["path_q"] = {"x": qx, "y": qy}
        out["play"] = {"xs": pad(sx), "ys": pad(sy), "xq": pad(qx), "yq": pad(qy)}

        def plen_text(s):
            if not s["plen"]:
                return "未到终点"
            txt = f"{np.median(s['plen']):.0f} 步"
            miss = N_SEEDS - len(s["plen"])
            return txt + (f"（{miss} 个 seed 未到）" if miss else "")

        metrics["SARSA 后 100 回合平均回报"] = ss["R"][:, -100:].mean()
        metrics["Q-learning 后 100 回合平均回报"] = sq["R"][:, -100:].mean()
        metrics["SARSA 后 100 回合每回合掉崖"] = f"{ss['falls'][:, -100:].mean():.2f} 次"
        metrics["Q-learning 后 100 回合每回合掉崖"] = f"{sq['falls'][:, -100:].mean():.2f} 次"
        metrics["SARSA 贪心路径（中位数）"] = plen_text(ss)
        metrics["Q-learning 贪心路径（中位数）"] = plen_text(sq)
        seed_txt = lambda s, k: f"第 {k + 1} 个" + ("" if any(s["reached"]) else "（都没到终点）")
        metrics["路径图所用 seed：SARSA / Q"] = f"{seed_txt(ss, ks)} / {seed_txt(sq, kq)}"
        metrics["贴崖走的 seed：SARSA / Q"] = f"{sum(ss['hug'])} / {sum(sq['hug'])}（共 {N_SEEDS}）"
        out["metrics"] = metrics
        return out

    grid = pp.ParamGrid([
        pp.Param("alpha", ALPHAS, "步长 α", default=0.5),
        pp.Param("eps", EPSS, "探索率 ε", default=0.1),
        pp.Param("gamma", GAMMAS, "折扣 γ", default=1.0),
    ], compute, metric_formats={"SARSA 后 100 回合平均回报": "{:.1f}", "Q-learning 后 100 回合平均回报": "{:.1f}"})

    f1 = pp.make_figure("训练中每个 episode 的回报（10 回合滑动平均）", "episode",
                        "每 episode 回报（含探索）", height=330, y_range=(-250, 0))
    for m in GRID_METHODS:
        line, band = pp.add_band(f1, grid.source(m), color=MCOLOR[m], legend_label=td.METHOD_NAMES[m])
        line.js_on_change("visible", CustomJS(args=dict(b=band), code="b.visible = cb_obj.visible;"))
        if m == "expected_sarsa":
            line.visible = False
            band.visible = False
    f1.legend.location = "bottom_right"
    f1.legend.click_policy = "hide"
    f1.legend.label_text_font_size = "11px"
    f1.line([1, N_EP], [-13, -13], line_dash="dashed", color=pp.COLORS["accent"], line_width=1.5,
            legend_label="最短路回报 −13")

    f2 = pp.make_figure("学到的贪心路径（各取第一个能走到终点的 seed）", "", "", height=260, equal_aspect=True,
                        x_range=(-0.6, env.ncols - 0.4), y_range=(-0.6, env.nrows - 0.4), tools="save")
    cells = _cells_source(env)
    f2.rect("x", "y", width=0.95, height=0.95, source=cells, fill_color="color", line_color=None)
    f2.add_layout(LabelSet(x="x", y="y", text="label", source=cells, text_font_size="10px",
                           text_align="center", text_baseline="middle", text_color="#3A4554"))
    f2.line("x", "y", source=grid.source("path_s"), color=MCOLOR["sarsa"], line_width=4, line_alpha=0.85,
            legend_label="SARSA")
    f2.line("x", "y", source=grid.source("path_q"), color=MCOLOR["q_learning"], line_width=4, line_alpha=0.85,
            legend_label="Q-learning")
    marker = ColumnDataSource(dict(xs=[0], ys=[0.09], xq=[0], yq=[-0.09]))
    f2.scatter("xs", "ys", source=marker, size=14, marker="square", fill_color=MCOLOR["sarsa"],
               line_color="#17202B")
    f2.scatter("xq", "yq", source=marker, size=14, marker="square", fill_color=MCOLOR["q_learning"],
               line_color="#17202B")
    f2.axis.visible = False
    f2.grid.visible = False
    f2.legend.location = "top_right"
    f2.legend.orientation = "horizontal"
    f2.legend.label_text_font_size = "10px"
    player = pp.playback(grid.source("play"), marker, columns=("xs", "ys", "xq", "yq"), interval_ms=220,
                         label="沿贪心策略走的步数")
    return column(grid.controls(ncols=3), f1, f2, player, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 3：调参：α 扫描（Sutton 图 6.3 风格）
# ---------------------------------------------------------------------------
def fig_alpha_sweep():
    figs = []
    for which, title in (("interim", "前 100 个 episode 的平均回报"), ("asym", "第 401–500 个 episode 的平均回报")):
        f = pp.make_figure(title, "步长 α", "平均每 episode 回报", height=300, y_range=(-190, 0))
        for m in METHODS:
            runs = []
            for a in SWEEP_ALPHAS:
                R = cliff_runs(m, a, 0.1, 1.0)["returns"].astype(float)
                runs.append(R[:, :100].mean(1) if which == "interim" else R[:, -100:].mean(1))
            runs = np.array(runs).T  # (seeds, alphas)
            pp.add_band(f, pp.band_data(SWEEP_ALPHAS, runs), color=MCOLOR[m], legend_label=td.METHOD_NAMES[m])
            f.scatter(SWEEP_ALPHAS, runs.mean(0), color=MCOLOR[m], size=5)
            NUMS[f"sw_{which}_{m}"] = dict(zip(SWEEP_ALPHAS, runs.mean(0)))
        f.legend.location = "top_left" if which == "interim" else "bottom_left"
        f.legend.label_text_font_size = "10px"
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 4：最大化偏差
# ---------------------------------------------------------------------------
MB_NB = [1, 2, 5, 10, 50]
MB_GROUPS = 5
MB_PER_GROUP = 200
MB_EP = 300
MB_SEEDS = spawn_seeds(67, MB_GROUPS * MB_PER_GROUP)


def _maxbias_runs(n_b):
    def compute():
        out = {}
        for double in (False, True):
            left = np.array([td.maximization_bias_run(double, MB_EP, s, n_b_actions=n_b) for s in MB_SEEDS])
            out["double" if double else "single"] = left.reshape(MB_GROUPS, MB_PER_GROUP, MB_EP).mean(1) * 100
        return out

    return cached(SLUG, "maxbias", compute, version=VERSION, n_b=n_b, n_ep=MB_EP, seeds=MB_SEEDS)


def fig_max_bias():
    ep = np.arange(1, MB_EP + 1)
    for n in MB_NB:
        d = _maxbias_runs(n)
        NUMS[f"mb_{n}_q_peak"] = d["single"].mean(0).max()
        NUMS[f"mb_{n}_q_last"] = d["single"].mean(0)[-50:].mean()
        NUMS[f"mb_{n}_d_last"] = d["double"].mean(0)[-50:].mean()

    def compute(n_b):
        d = _maxbias_runs(n_b)
        sm = lambda a: np.array([moving_average(x, 5) for x in a])
        return {
            "q": pp.band_data(ep, sm(d["single"])),
            "d": pp.band_data(ep, sm(d["double"])),
            "metrics": {
                "Q-learning 选\"左\"的峰值": f"{d['single'].mean(0).max():.0f}%",
                "Q-learning 后 50 回合": f"{d['single'].mean(0)[-50:].mean():.1f}%",
                "Double Q 后 50 回合": f"{d['double'].mean(0)[-50:].mean():.1f}%",
                "最优（ε-贪心下）": "5%",
            },
        }

    grid = pp.ParamGrid([pp.Param("n_b", MB_NB, "状态 B 的动作数", default=10)], compute)
    f = pp.make_figure("在状态 A 选择\"向左\"的比例", "episode", "选\"左\"的比例（%）", height=320, y_range=(0, 100))
    pp.add_band(f, grid.source("q"), color=MCOLOR["q_learning"], legend_label="Q-learning")
    pp.add_band(f, grid.source("d"), color=MCOLOR["double_q"], legend_label="Double Q-learning")
    f.line([0, MB_EP], [5, 5], line_dash="dashed", color=pp.COLORS["accent"], line_width=1.5,
           legend_label="最优：5%（只在探索时向左）")
    f.legend.location = "top_right"
    return grid.layout(f, ncols=1)


def fig_max_noise():
    ns = np.array([1, 2, 3, 5, 8, 10, 15, 20, 30, 50])
    single, double = [], []
    for i, n in enumerate(ns):
        a, b = cached(SLUG, "maxnoise", lambda n=n: td.max_of_noisy_estimates(int(n), 1, 11),
                      version=VERSION, n=int(n))
        single.append(a)
        double.append(b)
    NUMS["mn_single_10"] = single[list(ns).index(10)]
    NUMS["mn_double_10"] = double[list(ns).index(10)]
    f = pp.make_figure("每个动作真值都是 −0.1：估计值的最大值偏多少", "动作个数", "估计值（2000 次平均）",
                       height=280)
    f.line(ns, single, color=MCOLOR["q_learning"], line_width=2.2, legend_label="max_a Q̂(a)（单表）")
    f.scatter(ns, single, color=MCOLOR["q_learning"], size=6)
    f.line(ns, double, color=MCOLOR["double_q"], line_width=2.2, legend_label="Q̂₂(argmax Q̂₁)（双表）")
    f.scatter(ns, double, color=MCOLOR["double_q"], size=6)
    f.add_layout(Span(location=-0.1, dimension="width", line_dash="dashed", line_color=pp.COLORS["accent"]))
    f.legend.location = "top_left"
    return f
