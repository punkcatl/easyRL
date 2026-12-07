"""第 06 课的交互图。每个 fig_* 返回一个 bokeh layout；build_page.py 只写正文。

计算全部来自 rlcourse/algos/nstep.py 与 nstep_experiments.py，结果经 cached() 存到 .cache/06_nstep_eligibility/。
precompute() 先用 pmap（≤4 进程）把所有实验并行算完并写缓存，之后各 fig_* 只读缓存。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, CustomJS, LabelSet, Legend

import rl_page as pp
from rlcourse.algos.nstep import (WindyGridWorld, first_episode_credit, lambda_weights, nstep_return_moments,
                                  random_walk_true_values, trace_demo)
from rlcourse.algos.nstep_experiments import bias_variance_table, random_walk_sweep, windy_runs
from rlcourse.common import cached, pmap, spawn_seeds

SLUG = "06_nstep_eligibility"
VERSION = 1

# ---- 随机游走（预测）----
RW_STATES = 19
RW_RUNS = 100                 # 重复次数（每次一批新轨迹）
RW_EPISODES = 20              # 每次学习 20 条轨迹
RW_U_EPISODES = 10            # U 形曲线：前 10 条轨迹的平均 RMS（同 Sutton & Barto 图 7.2、12.3）
RW_NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
RW_LAMS = [0.0, 0.4, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0]
RW_ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RW_ALPHA_SLIDER = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
RW_METHODS = {"lambda_return": "离线 λ-回报（前向视角）",
              "td_acc": "TD(λ) 累积迹（后向视角）",
              "td_rep": "TD(λ) 替换迹（后向视角）"}

# ---- 有风网格世界（控制）----
WINDY_SEEDS = spawn_seeds(66, 10)
WINDY_STEPS = 8000
WINDY_GRID = np.arange(0, WINDY_STEPS + 1, 100)
WINDY_LAMS = [0.0, 0.5, 0.8, 0.9, 0.95]
WINDY_NS = [1, 2, 4, 8, 16]
WINDY_ALPHAS = [0.1, 0.2, 0.3, 0.5, 0.8]
TRACES = {"replacing": "替换迹", "accumulating": "累积迹"}

# ---- 偏差-方差 ----
BV_START = 15                 # 从状态 15 出发，真值 v = 0.5
BV_SCALES = [0.0, 0.25, 0.5, 0.75, 1.0]
BV_NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
BV_LAMS = list(np.round(np.linspace(0, 1, 21), 3))
BV_SAMPLES = 20000
BV_KS = [1, 3, 10, 30, 100]

PAL = pp.PALETTE + ["#2A9D8F", "#B5651D", "#1D3557"]


# ---------------------------------------------------------------------------
# 缓存的实验
# ---------------------------------------------------------------------------
def rw_sweep(method, param):
    return cached(SLUG, "rw", lambda: random_walk_sweep(method, param, RW_ALPHAS, RW_RUNS, RW_EPISODES,
                                                        n_states=RW_STATES),
                  version=VERSION, method=method, param=float(param), alphas=tuple(RW_ALPHAS),
                  runs=RW_RUNS, episodes=RW_EPISODES)


def windy(method, param, alpha, trace="replacing"):
    def run():
        out = windy_runs(method, param, alpha, WINDY_SEEDS, WINDY_STEPS, WINDY_GRID, trace)
        out.pop("lengths")
        return out
    return cached(SLUG, "windy", run, version=VERSION, method=method, param=float(param), alpha=alpha,
                  trace=trace if method == "sarsa_lambda" else "-", seeds=tuple(WINDY_SEEDS),
                  steps=WINDY_STEPS)


def bias_var():
    return cached(SLUG, "biasvar", lambda: bias_variance_table(BV_SCALES, BV_NS, BV_LAMS, BV_START,
                                                               BV_SAMPLES, seed=0, n_states=RW_STATES),
                  version=VERSION, scales=tuple(BV_SCALES), ns=tuple(BV_NS), lams=tuple(BV_LAMS),
                  start=BV_START, samples=BV_SAMPLES)


def precompute(workers=4):
    """并行写缓存（每个任务在子进程里调用 cached，返回 None）。"""
    jobs = [("rw", ("nstep", n)) for n in reversed(RW_NS)]
    jobs += [("rw", (m, l)) for m in RW_METHODS for l in RW_LAMS]
    jobs += [("windy", ("sarsa_lambda", l, a, t)) for t in TRACES for l in WINDY_LAMS for a in WINDY_ALPHAS]
    jobs += [("windy", ("nstep_sarsa", n, a)) for n in WINDY_NS for a in WINDY_ALPHAS]
    jobs.append(("bv", ()))
    funcs = {"rw": rw_sweep, "windy": windy, "bv": bias_var}
    t0 = time.time()
    pmap(lambda job: (funcs[job[0]](*job[1]), None)[1], jobs, workers=workers)
    print(f"[06] 实验缓存就绪：{len(jobs)} 个任务，{time.time() - t0:.1f} s")


def _finite(x, cap=5.0):
    return np.minimum(np.nan_to_num(np.asarray(x, dtype=float), nan=cap, posinf=cap), cap)


# ---------------------------------------------------------------------------
# 直觉：λ-回报的权重
# ---------------------------------------------------------------------------
def fig_lambda_weights():
    remaining = 15

    def compute(lam):
        w = lambda_weights(lam, remaining)
        n = np.arange(1, remaining + 1)
        colors = [pp.COLORS["primary"]] * (remaining - 1) + [pp.COLORS["accent"]]
        return {
            "bars": {"x": n, "w": w, "color": colors},
            "metrics": {"1 步回报的权重": f"{w[0]:.2f}", "MC 回报（第 15 根）的权重": f"{w[-1]:.2f}",
                        "平均向前看的步数": f"{float(np.dot(n, w)):.1f}"},
        }

    grid = pp.ParamGrid([pp.Param("lam", [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0], "λ", default=0.8)],
                        compute)
    f = pp.make_figure("λ-回报 = 各个 n 步回报的加权平均（离终止还有 15 步）", "n（n 步回报的步数；第 15 根是 MC 回报）",
                       "权重", height=280, y_range=(0, 1.02), tools="save")
    f.vbar(x="x", top="w", width=0.75, source=grid.source("bars"), color="color")
    f.xaxis.ticker = list(range(1, remaining + 1))
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 直觉：一条 episode 之后谁得到了功劳
# ---------------------------------------------------------------------------
def _credit_seed(env):
    for seed in range(1000):
        path, _, _, _ = first_episode_credit(env, seed, 1, 0.0)
        if 45 <= len(path) - 1 <= 90:
            return seed
    raise RuntimeError("找不到合适长度的 episode")


def _blend(t, a=(0xF4, 0xF6, 0xF8), b=(0x0F, 0x6E, 0x7A)):
    t = float(np.clip(t, 0, 1))
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _grid_frame(title, env, height=300):
    f = pp.make_figure(title, "", "", height=height, x_range=(-0.6, env.ncols - 0.4),
                       y_range=(-1.2, env.nrows - 0.4), tools="save", match_aspect=True)
    f.axis.visible = False
    f.grid.visible = False
    wind = ColumnDataSource({"x": list(range(env.ncols)), "y": [-0.95] * env.ncols,
                             "t": [("↑" * w) if w else "·" for w in env.wind]})
    f.add_layout(LabelSet(x="x", y="y", text="t", source=wind, text_align="center",
                          text_font_size="13px", text_color="#4A63C9"))
    return f


def _cells(env, values, lo, hi, labels=None, blank=None):
    """格子数据：颜色按 values 在 [lo, hi] 里的位置插值；blank[s]=True 的格子画成浅灰（例如从没访问过）。"""
    xs, ys, cols, tcols = [], [], [], []
    for s in range(env.n_states):
        r, c = env.to_rc(s)
        xs.append(c)
        ys.append(env.nrows - 1 - r)
        t = 0.0 if hi - lo < 1e-12 else (values[s] - lo) / (hi - lo)
        if blank is not None and blank[s]:
            cols.append("#E4E7EB")
            tcols.append("#9AA3AF")
        else:
            cols.append(_blend(t))
            tcols.append("#FFFFFF" if t > 0.55 else "#3A4554")
    d = {"x": xs, "y": ys, "color": cols, "tcolor": tcols}
    d["label"] = labels if labels is not None else [""] * env.n_states
    return d


def _mark_start_goal(f, env):
    sr, sc = env.to_rc(env.start)
    gr, gc = env.to_rc(env.goal)
    # 标在格子左上角，避免和格子中央的 Q 值数字重叠
    src = ColumnDataSource({"x": [sc - 0.44, gc - 0.44], "y": [env.nrows - 1 - sr + 0.44, env.nrows - 1 - gr + 0.44],
                            "t": ["S", "G"]})
    f.add_layout(LabelSet(x="x", y="y", text="t", source=src, text_align="left", text_baseline="top",
                          text_font_size="11px", text_font_style="bold", text_color=pp.COLORS["danger"]))


def fig_credit():
    env = WindyGridWorld()
    seed = _credit_seed(env)

    def compute(n, lam):
        path, acts, dq_n, dq_l = first_episode_credit(env, seed, n, lam)
        vn = dq_n.max(axis=1)
        vl = dq_l.max(axis=1)
        px = [env.to_rc(s)[1] for s in path]
        py = [env.nrows - 1 - env.to_rc(s)[0] for s in path]
        return {
            "cn": _cells(env, vn, 0, 1),
            "cl": _cells(env, vl, 0, 1),
            "path": {"x": px, "y": py},
            "metrics": {"这条 episode 的步数": f"{len(acts)}",
                        f"n 步 SARSA 更新的 (s,a) 数": f"{np.count_nonzero(dq_n)}",
                        "SARSA(λ) 更新量 > 0.05 的 (s,a) 数": f"{int(np.sum(dq_l > 0.05))}"},
        }

    grid = pp.ParamGrid([pp.Param("n", [1, 2, 4, 8, 16, 32], "n 步 SARSA 的 n", default=8),
                         pp.Param("lam", [0.0, 0.5, 0.8, 0.9, 0.95, 0.99], "SARSA(λ) 的 λ", default=0.9)],
                        compute)
    figs = []
    for key, title in [("cn", "n 步 SARSA：只有最后 n 步得到功劳"), ("cl", "SARSA(λ)：功劳按 λ^k 逐步变淡")]:
        f = _grid_frame(title, env)
        f.rect("x", "y", width=0.94, height=0.94, source=grid.source(key), fill_color="color",
               line_color="#DDE2E7")
        f.line("x", "y", source=grid.source("path"), color=pp.COLORS["accent"], line_width=1.6, line_alpha=0.7)
        _mark_start_goal(f, env)
        figs.append(f)
    return grid.layout(row(*figs, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 直觉 / 算法：资格迹随时间的变化
# ---------------------------------------------------------------------------
def fig_trace_demo():
    visits = [2, 3, 4, 5, 12, 20, 21]
    T = 30

    def compute(lam):
        acc, rep = trace_demo(visits, T, lam)
        return {"acc": {"x": np.arange(T), "y": acc}, "rep": {"x": np.arange(T), "y": rep},
                "metrics": {"累积迹最大值": f"{acc.max():.2f}", "替换迹最大值": f"{rep.max():.2f}",
                            "访问一次后 5 步剩下": f"{lam ** 5:.2f}"}}

    grid = pp.ParamGrid([pp.Param("lam", [0.0, 0.5, 0.7, 0.8, 0.9, 0.95], "γλ（这里 γ = 1）", default=0.8)],
                        compute)
    f = pp.make_figure("某个状态 s 的资格迹 e(s)：▲ 是它被访问的时刻", "时间步 t", "e(s)", height=280,
                       y_range=(-0.25, 4.6))
    f.line("x", "y", source=grid.source("acc"), color=pp.COLORS["primary"], line_width=2.4, legend_label="累积迹")
    f.scatter("x", "y", source=grid.source("acc"), color=pp.COLORS["primary"], size=4)
    f.line("x", "y", source=grid.source("rep"), color=pp.COLORS["accent"], line_width=2.4, line_dash="dashed",
           legend_label="替换迹")
    f.scatter(x=visits, y=[-0.12] * len(visits), marker="triangle", size=10, color=pp.COLORS["danger"])
    f.legend.location = "top_right"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 交互仿真 1：随机游走上的 n 步 TD（U 形曲线）
# ---------------------------------------------------------------------------
def _u_and_runs(arr):
    """arr (n_alpha, runs, episodes) -> U 曲线（均值）与每次重复的前 10 episode 平均。"""
    per_run = arr[:, :, :RW_U_EPISODES].mean(axis=2)        # (n_alpha, runs)
    return per_run.mean(axis=1), per_run


def _best_alpha(u):
    """最佳 α 的下标（不含 α=0 这个"不学习"的参照点）；没有任何 α>0 比不学更好时返回 None。"""
    uu = _finite(u, cap=1e9)
    i = 1 + int(np.argmin(uu[1:]))
    return i if uu[i] < uu[0] else None


def _best_metrics(u, alphas):
    i = _best_alpha(u)
    if i is None:
        return {"这个设置的最佳 α": "无（α>0 都比不学更差）", "最佳 α 下的 RMS": "—"}
    return {"这个设置的最佳 α": f"{alphas[i]:g}", "最佳 α 下的 RMS": f"{u[i]:.3f}"}


def _rw_curve_x():
    return np.arange(0, RW_EPISODES + 1)


def _with_init(runs):
    init = np.sqrt(np.mean(random_walk_true_values(RW_STATES)[1:-1] ** 2))
    return np.hstack([np.full((runs.shape[0], 1), init), runs])


def fig_rw_nstep():
    data = {n: rw_sweep("nstep", n) for n in RW_NS}
    U = {n: _u_and_runs(data[n]) for n in RW_NS}
    alphas = np.array(RW_ALPHAS)
    ex = _rw_curve_x()

    def compute(n, alpha):
        ia = RW_ALPHAS.index(alpha)
        u, per_run = U[n]
        return {
            "sel": pp.band_data(alphas, _finite(per_run.T), 10, 90),
            "pt": {"x": [alpha], "y": [float(u[ia])]},
            "curve": pp.band_data(ex, _finite(_with_init(data[n][ia])), 10, 90),
            "ref": {"x": ex, "t0": _finite(_with_init(data[1][ia]).mean(axis=0)),
                    "mc": _finite(_with_init(data[512][ia]).mean(axis=0))},
            "metrics": {f"前 {RW_U_EPISODES} 个 episode 平均 RMS": f"{u[ia]:.3f}",
                        **_best_metrics(u, alphas),
                        f"第 {RW_EPISODES} 个 episode 后 RMS": f"{data[n][ia][:, -1].mean():.3f}"},
        }

    grid = pp.ParamGrid([pp.Param("n", RW_NS, "n（向前看几步再自举）", default=4),
                         pp.Param("alpha", RW_ALPHA_SLIDER, "步长 α", default=0.4)], compute)
    fu = pp.make_figure("n 步 TD：误差 vs 步长（每条线一个 n）", "步长 α",
                        f"前 {RW_U_EPISODES} 个 episode 的平均 RMS 误差", height=380, x_range=(0, 1),
                        y_range=(0.2, 0.6))
    items = []
    for k, n in enumerate(RW_NS):
        r = fu.line(alphas, _finite(U[n][0]), color=PAL[k % len(PAL)], line_width=1.3, line_alpha=0.75)
        items.append((f"n={n}", [r]))
    pp.add_band(fu, grid.source("sel"), color="#17202B", alpha=0.12, line_width=3.2)
    fu.scatter("x", "y", source=grid.source("pt"), size=12, color=pp.COLORS["danger"], line_color="white")
    fu.add_layout(Legend(items=items, ncols=5, location="top_left", label_text_font_size="10px",
                         spacing=0, padding=4, margin=4), "above")
    fc = pp.make_figure("所选 (n, α) 的学习曲线", "episode（已学习的轨迹条数）", "RMS 误差（19 个状态）",
                        height=380, y_range=(0, 0.85))
    pp.add_band(fc, grid.source("curve"), legend_label="所选 n（带：100 次重复的 10%~90%）")
    fc.line("x", "t0", source=grid.source("ref"), color=pp.COLORS["muted"], line_dash="dashed", line_width=2,
            legend_label="n=1（TD(0)），同一 α")
    fc.line("x", "mc", source=grid.source("ref"), color=pp.COLORS["accent"], line_dash="dotted", line_width=2.2,
            legend_label="n=512（≈MC），同一 α")
    fc.legend.location = "bottom_left"
    fc.legend.label_text_font_size = "11px"
    return grid.layout(row(fu, fc, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 交互仿真 2：随机游走上的 λ-回报 / TD(λ)
# ---------------------------------------------------------------------------
def fig_rw_lambda():
    data = {(m, l): rw_sweep(m, l) for m in RW_METHODS for l in RW_LAMS}
    U = {k: _u_and_runs(v) for k, v in data.items()}
    alphas = np.array(RW_ALPHAS)
    ex = _rw_curve_x()
    labels = list(RW_METHODS.values())
    keys = list(RW_METHODS)

    def compute(method, lam, alpha):
        m = keys[labels.index(method)]
        ia = RW_ALPHAS.index(alpha)
        u, per_run = U[(m, lam)]
        out = {}
        out.update({
            "sel": pp.band_data(alphas, _finite(per_run.T), 10, 90),
            "pt": {"x": [alpha], "y": [float(min(u[ia], 5.0))]},
            "curve": pp.band_data(ex, _finite(_with_init(data[(m, lam)][ia])), 10, 90),
            "ref": {"x": ex, "t0": _finite(_with_init(data[(m, 0.0)][ia]).mean(axis=0)),
                    "mc": _finite(_with_init(data[(m, 1.0)][ia]).mean(axis=0))},
            "metrics": {f"前 {RW_U_EPISODES} 个 episode 平均 RMS": "发散" if not np.isfinite(u[ia]) or u[ia] > 5
                        else f"{u[ia]:.3f}",
                        **_best_metrics(u, alphas)},
        })
        return out

    grid = pp.ParamGrid([pp.Param("method", labels, "算法", default=labels[1]),
                         pp.Param("lam", RW_LAMS, "λ", default=0.8),
                         pp.Param("alpha", RW_ALPHA_SLIDER, "步长 α", default=0.4)], compute)
    fu = pp.make_figure("误差 vs 步长（每条线一个 λ）", "步长 α", f"前 {RW_U_EPISODES} 个 episode 的平均 RMS 误差",
                        height=380, x_range=(0, 1), y_range=(0.2, 0.6))
    items, by_method = [], {m: [] for m in keys}
    default_m = keys[labels.index(grid.params[0].values[grid.params[0].default_index])]
    for k, l in enumerate(RW_LAMS):
        rs = []
        for m in keys:     # 三种算法各画一组细线，切换"算法"时只改可见性（比把细线放进网格省很多体积）
            r = fu.line(alphas, _finite(U[(m, l)][0]), color=PAL[k % len(PAL)], line_width=1.3,
                        line_alpha=0.75, visible=(m == default_m))
            rs.append(r)
            by_method[m].append(r)
        items.append((f"λ={l:g}", rs))
    sel = grid.widgets[0]
    sel.js_on_change("value", CustomJS(args=dict(sel=sel, labels=labels,
                                                 groups=[by_method[m] for m in keys]), code="""
const i = labels.indexOf(sel.value);
groups.forEach((g, j) => g.forEach(r => { r.visible = (j === i); }));
"""))
    pp.add_band(fu, grid.source("sel"), color="#17202B", alpha=0.12, line_width=3.2)
    fu.scatter("x", "y", source=grid.source("pt"), size=12, color=pp.COLORS["danger"], line_color="white")
    fu.add_layout(Legend(items=items, ncols=4, location="top_left", label_text_font_size="10px",
                         spacing=0, padding=4, margin=4), "above")
    fc = pp.make_figure("所选 (λ, α) 的学习曲线", "episode（已学习的轨迹条数）", "RMS 误差（19 个状态）",
                        height=380, y_range=(0, 0.85))
    pp.add_band(fc, grid.source("curve"), legend_label="所选 λ（带：100 次重复的 10%~90%）")
    fc.line("x", "t0", source=grid.source("ref"), color=pp.COLORS["muted"], line_dash="dashed", line_width=2,
            legend_label="λ=0（TD(0)），同一 α")
    fc.line("x", "mc", source=grid.source("ref"), color=pp.COLORS["accent"], line_dash="dotted", line_width=2.2,
            legend_label="λ=1（≈MC），同一 α")
    fc.legend.location = "bottom_left"
    fc.legend.label_text_font_size = "11px"
    return grid.layout(row(fu, fc, sizing_mode="stretch_width"), ncols=3)


# ---------------------------------------------------------------------------
# 原理：偏差-方差
# ---------------------------------------------------------------------------
def fig_bias_variance():
    """偏差² + 方差/K：把 K 个（理想化为独立的）目标平均之后的均方误差。K 大约相当于 1/α。"""
    table = bias_var()
    ns = np.array(BV_NS, dtype=float)
    lams = np.array(BV_LAMS)
    floor = 1e-4
    v_true = random_walk_true_values(RW_STATES)

    def compute(c, K):
        d = table[c]
        # 真正的 MC 回报（n 足够大，几乎必然走到终点）：无偏，方差 = 1 − v² = 0.75；BV_NS 最大的 n=256 还差约 5%
        m_mc, var_mc = nstep_return_moments((1.0 - c) * v_true, BV_START, 20_000, RW_STATES)
        mc_mse = (m_mc - v_true[BV_START]) ** 2 + var_mc / K
        n_mse = d["n_bias2"] + d["n_var"] / K
        l_mse = d["l_bias2"] + d["l_var"] / K
        bn, bl = int(np.argmin(n_mse)), int(np.argmin(l_mse))
        clip = lambda x: np.maximum(x, floor)  # noqa: E731  对数坐标不能画 0
        return {
            "n": {"x": ns, "b": clip(d["n_bias2"]), "v": clip(d["n_var"] / K), "m": clip(n_mse)},
            "l": {"x": lams, "b": clip(d["l_bias2"]), "v": clip(d["l_var"] / K), "m": clip(l_mse)},
            "nb": {"x": [ns[bn]], "y": [max(n_mse[bn], floor)]},
            "lb": {"x": [lams[bl]], "y": [max(l_mse[bl], floor)]},
            "metrics": {"起点处 V 的误差": f"{c * 0.5:.3f}", "均方误差最小的 n": f"{int(ns[bn])}",
                        "均方误差最小的 λ": f"{lams[bl]:g}",
                        "n=1 的均方误差": f"{n_mse[0]:.4f}", "MC 的均方误差": f"{mc_mse:.4f}"},
        }

    grid = pp.ParamGrid([pp.Param("c", BV_SCALES, "当前估计有多差：V = (1 − c)·v_π，c", default=0.5),
                         pp.Param("K", BV_KS, "平均多少个目标 K（≈ 1/α）", default=10)], compute)
    figs = []
    for key, best, title, xl, kw in [
        ("n", "nb", "n 步回报（精确计算）", "n（对数刻度）", {"x_axis_type": "log"}),
        ("l", "lb", "λ-回报（20000 条轨迹抽样）", "λ", {}),
    ]:
        f = pp.make_figure(title, xl, "误差（对数刻度）", height=320, y_axis_type="log",
                           y_range=(floor, 1.0), **kw)
        src = grid.source(key)
        f.line("x", "b", source=src, color=pp.COLORS["danger"], line_width=2.2, line_dash="dashed",
               legend_label="偏差²")
        f.line("x", "v", source=src, color=pp.COLORS["accent"], line_width=2.2, line_dash="dotted",
               legend_label="方差 / K")
        f.line("x", "m", source=src, color=pp.COLORS["primary"], line_width=3, legend_label="均方误差")
        f.scatter("x", "y", source=grid.source(best), size=11, color=pp.COLORS["primary"], line_color="white")
        f.legend.location = "bottom_left"
        f.legend.label_text_font_size = "11px"
        figs.append(f)
    return grid.layout(row(*figs, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 交互仿真 3：有风网格世界上的 SARSA(λ)
# ---------------------------------------------------------------------------
def fig_windy():
    env = WindyGridWorld()
    trace_labels = list(TRACES.values())
    trace_keys = list(TRACES)
    gx = WINDY_GRID

    def compute(trace, lam, alpha):
        t = trace_keys[trace_labels.index(trace)]
        d = windy("sarsa_lambda", lam, alpha, t)
        ref = windy("sarsa_lambda", 0.0, alpha, t)
        Q0 = np.nan_to_num(d["Q0"], nan=-999, posinf=-999, neginf=-999)
        V0 = Q0.max(axis=1)
        diverged = not np.all(np.isfinite(d["Q0"])) or np.abs(d["Q0"]).max() > 1e3
        lo = float(np.percentile(V0, 2)) if not diverged else -1.0
        V0c = np.clip(V0, lo, 0)
        unvisited = np.all(d["Q0"] == 0.0, axis=1)
        unvisited[env.goal] = False
        def fmt(v):                       # (-1, 0) 之间保留一位小数，避免显示成 "-0"
            return f"{v:.1f}" if -1.0 < v < 0.0 else f"{v:.0f}"
        labels = ["" if s == env.goal else ("·" if unvisited[s] else (fmt(V0[s]) if not diverged else ""))
                  for s in range(env.n_states)]
        if not diverged:
            lo = float(np.min(V0[~unvisited])) if np.any(~unvisited) else -1.0
            V0c = np.clip(V0, lo, 0)
        path = d["path0"]
        px = [env.to_rc(s)[1] for s in path]
        py = [env.nrows - 1 - env.to_rc(s)[0] for s in path]
        c = d["curves"]
        i2k = int(np.searchsorted(gx, 2000))
        return {
            "curve": pp.band_data(gx, c),
            "ref": {"x": gx, "y": ref["curves"].mean(axis=0)},
            "cells": _cells(env, V0c, lo, 0, labels, blank=unvisited),
            "path": {"x": px, "y": py},
            "metrics": {f"{WINDY_STEPS} 步内完成 episode": f"{c[:, -1].mean():.0f}",
                        "前 2000 步完成 episode": f"{c[:, i2k].mean():.1f}",
                        "最后 20 个 episode 平均步数": "—" if np.isnan(d["last20"]).all()
                        else f"{np.nanmean(d['last20']):.1f}",
                        "贪心策略到达终点": f"{int(d['reached'].sum())}/{len(WINDY_SEEDS)} 个 seed"},
        }

    grid = pp.ParamGrid([pp.Param("trace", trace_labels, "资格迹类型", default="替换迹"),
                         pp.Param("lam", WINDY_LAMS, "λ", default=0.8),
                         pp.Param("alpha", WINDY_ALPHAS, "步长 α", default=0.5)], compute)
    fc = pp.make_figure("学习速度：累计完成的 episode 数", "环境步数", "完成的 episode 数", height=360,
                        x_range=(0, WINDY_STEPS), y_range=(0, 320))
    pp.add_band(fc, grid.source("curve"), legend_label="所选 SARSA(λ)（带：10 个 seed 最小~最大）")
    fc.line("x", "y", source=grid.source("ref"), color=pp.COLORS["muted"], line_dash="dashed", line_width=2,
            legend_label="λ=0（一步 SARSA），同一 α")
    fc.legend.location = "top_left"
    fc.legend.label_text_font_size = "11px"
    fg = _grid_frame("第 1 个 seed 学到的 max_a Q(s,a)（· 为从未访问）与贪心路径", env, height=360)
    fg.rect("x", "y", width=0.94, height=0.94, source=grid.source("cells"), fill_color="color", line_color="#DDE2E7")
    fg.add_layout(LabelSet(x="x", y="y", text="label", source=grid.source("cells"), text_align="center",
                           text_baseline="middle", text_font_size="9px", text_color="tcolor"))
    fg.line("x", "y", source=grid.source("path"), color=pp.COLORS["accent"], line_width=3, line_alpha=0.9)
    _mark_start_goal(fg, env)
    return grid.layout(row(fc, fg, sizing_mode="stretch_width"), ncols=3)


# ---------------------------------------------------------------------------
# 调参与失效模式：总览
# ---------------------------------------------------------------------------
def fig_windy_summary():
    figs = []
    panels = [("SARSA(λ) 替换迹", "sarsa_lambda", WINDY_LAMS, "replacing", "λ"),
              ("SARSA(λ) 累积迹", "sarsa_lambda", WINDY_LAMS, "accumulating", "λ"),
              ("n 步 SARSA", "nstep_sarsa", WINDY_NS, "replacing", "n")]
    for title, method, params, trace, sym in panels:
        f = pp.make_figure(title, "步长 α", f"{WINDY_STEPS} 步内完成的 episode", height=300,
                           x_range=(0, 0.85), y_range=(0, 390))
        for k, p in enumerate(params):
            runs = np.array([windy(method, p, a, trace)["curves"][:, -1] for a in WINDY_ALPHAS]).T
            pp.add_band(f, pp.band_data(WINDY_ALPHAS, runs), color=PAL[k], legend_label=f"{sym}={p:g}",
                        line_width=2, alpha=0.1)
            f.scatter(WINDY_ALPHAS, runs.mean(axis=0), color=PAL[k], size=5)
        f.legend.location = "top_center"
        f.legend.orientation = "horizontal"
        f.legend.label_text_font_size = "10px"
        figs.append(f)
    return column(row(figs[0], figs[1], sizing_mode="stretch_width"),
                  row(figs[2], _fig_rw_best(), sizing_mode="stretch_width"), sizing_mode="stretch_width")


def _fig_rw_best():
    """随机游走：每个 n / λ 在各自最佳 α 下的误差（把 U 形曲线压成一条线）。"""
    f = pp.make_figure("随机游走：每个设置在最佳 α 下的误差", "相当于向前看的步数（n，或 1/(1−λ)）",
                       f"前 {RW_U_EPISODES} 个 episode 平均 RMS", height=300, x_axis_type="log",
                       y_range=(0.2, 0.66))
    # 只在 α>0 里取最小（α=0 是"不学习"的参照点，不算一个设置）
    best_n = [np.nanmin(_finite(_u_and_runs(rw_sweep("nstep", n))[0])[1:]) for n in RW_NS]
    f.line(RW_NS, best_n, color=PAL[0], line_width=2.4, legend_label="n 步 TD")
    f.scatter(RW_NS, best_n, color=PAL[0], size=6)
    eff = [1.0 / (1.0 - l) if l < 1 else 512.0 for l in RW_LAMS]
    for k, (m, lab) in enumerate([("lambda_return", "离线 λ-回报"), ("td_acc", "TD(λ) 累积迹"),
                                  ("td_rep", "TD(λ) 替换迹")]):
        best = [np.nanmin(_finite(_u_and_runs(rw_sweep(m, l))[0])[1:]) for l in RW_LAMS]
        f.line(eff, best, color=PAL[k + 1], line_width=2, legend_label=lab, line_dash=["dashed", "dotted", "dotdash"][k])
        f.scatter(eff, best, color=PAL[k + 1], size=5)
    f.legend.location = "top_left"
    f.legend.label_text_font_size = "10px"
    return f


# ---------------------------------------------------------------------------
# 正文里引用的数字（全部来自缓存的实验结果）
# ---------------------------------------------------------------------------
def key_numbers():
    A = np.array(RW_ALPHAS)
    k = {}
    # 随机游走 n 步 TD：每个 n 的最佳 α 与误差
    best = {}
    for n in RW_NS:
        u = _u_and_runs(rw_sweep("nstep", n))[0]
        i = _best_alpha(u)
        best[n] = (A[i], u[i])
    nb = min(best, key=lambda n: best[n][1])
    k["rw_best_n"], k["rw_best_n_alpha"], k["rw_best_n_rms"] = nb, best[nb][0], best[nb][1]
    k["rw_n1_rms"], k["rw_n1_alpha"] = best[1][1], best[1][0]
    k["rw_n512_rms"], k["rw_n512_alpha"] = best[512][1], best[512][0]
    k["rw_n64_at04"] = _u_and_runs(rw_sweep("nstep", 64))[0][RW_ALPHAS.index(0.4)]
    k["rw_n4_at04"] = _u_and_runs(rw_sweep("nstep", 4))[0][RW_ALPHAS.index(0.4)]
    # λ
    for m in RW_METHODS:
        bl = {}
        for l in RW_LAMS:
            u = _finite(_u_and_runs(rw_sweep(m, l))[0])
            i = _best_alpha(u)
            bl[l] = (A[i], u[i]) if i is not None else (np.nan, np.inf)
        lb = min(bl, key=lambda l: bl[l][1])
        k[f"{m}_best_lam"], k[f"{m}_best_alpha"], k[f"{m}_best_rms"] = lb, bl[lb][0], bl[lb][1]
    u = _u_and_runs(rw_sweep("td_acc", 0.9))[0]
    k["acc09_at1"] = u[-1]
    k["rep09_at1"] = _u_and_runs(rw_sweep("td_rep", 0.9))[0][-1]
    # 有风网格世界
    def ep(method, p, a, t="replacing", col=-1):
        return float(windy(method, p, a, t)["curves"][:, col].mean())
    i2k = int(np.searchsorted(WINDY_GRID, 2000))
    k["w_l0_a05"] = ep("sarsa_lambda", 0.0, 0.5)
    k["w_l8_a05"] = ep("sarsa_lambda", 0.8, 0.5)
    k["w_l0_a05_2k"] = ep("sarsa_lambda", 0.0, 0.5, col=i2k)
    k["w_l8_a05_2k"] = ep("sarsa_lambda", 0.8, 0.5, col=i2k)
    k["w_l9_a01"] = ep("sarsa_lambda", 0.9, 0.1)
    k["w_l0_a01"] = ep("sarsa_lambda", 0.0, 0.1)
    k["w_acc95_a05"] = ep("sarsa_lambda", 0.95, 0.5, "accumulating")
    k["w_rep95_a05"] = ep("sarsa_lambda", 0.95, 0.5, "replacing")
    k["w_acc9_a08"] = ep("sarsa_lambda", 0.9, 0.8, "accumulating")
    k["w_rep9_a08"] = ep("sarsa_lambda", 0.9, 0.8, "replacing")
    k["w_l8_a05_reached"] = int(windy("sarsa_lambda", 0.8, 0.5, "replacing")["reached"].sum())
    k["w_l9_a02_reached"] = int(windy("sarsa_lambda", 0.9, 0.2, "replacing")["reached"].sum())
    k["w_n4_best"] = max(ep("nstep_sarsa", 4, a) for a in WINDY_ALPHAS)
    k["w_n16_best"] = max(ep("nstep_sarsa", 16, a) for a in WINDY_ALPHAS)
    k["w_best_lam"] = max(((l, a, ep("sarsa_lambda", l, a, t), TRACES[t]) for t in TRACES for l in WINDY_LAMS
                           for a in WINDY_ALPHAS), key=lambda x: x[2])
    # n 步 SARSA 第一条 episode 的长度（延迟更新导致的"原地打转"）
    from rlcourse.algos.nstep import nstep_sarsa
    env = WindyGridWorld()
    k["first_ep"] = cached(SLUG, "first_ep", lambda: {
        n: int(np.median([nstep_sarsa(env, n, 0.3, 12000, int(s))[2][0] for s in WINDY_SEEDS[:5]]))
        for n in (1, 4, 16)}, version=VERSION, seeds=tuple(WINDY_SEEDS[:5]))
    return k
