"""10 课的实验与交互图。每个 fig_* 返回一个 bokeh layout；build_page.py 只负责文字。

实验（全部缓存到 course/.cache/10_reinforce/）：
- 短走廊（S&B 例 13.1）：解析 J(p)、REINFORCE 有/无基线（30 seed，numpy）
- 一维高斯策略：单样本梯度估计的分布随基线 b 的变化；高斯策略 REINFORCE（20 seed，numpy）
- CartPole：学习率 × 基线 × 每次更新的 episode 数，5 seed（PyTorch，fork 并行）
- 梯度方差的直接测量：一条训练曲线上 4 个策略快照，四种估计量
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, Span, Whisker

import rl_page as pp
from rlcourse.algos import reinforce as R
from rlcourse.common import cached, make_rng, moving_average, pmap

SLUG = "10_reinforce"
VERSION = 1

# ---------------------------------------------------------------------------
# CartPole 实验设置
# ---------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
TOTAL = 80_000
LRS = [1e-3, 3e-3, 1e-2]
BATCHES = [1, 4, 16]
BASE_LABELS = {"none": "无基线（Ψ = G_t）", "normalize": "回报标准化", "value": "价值基线 G_t − V(s)"}
BASE_KEYS = {v: k for k, v in BASE_LABELS.items()}
DEFAULT = dict(lr=3e-3, baseline="value", batch_episodes=4)
GRID = np.linspace(0, TOTAL, 81)
SNAP_STEPS = (0, 10_000, 20_000, 40_000)
SNAP_LABELS = {0: "训练开始（0 步）", 10_000: "训练 1 万步", 20_000: "训练 2 万步", 40_000: "训练 4 万步"}
EST_COLORS = {"full": pp.COLORS["danger"], "rtg": pp.COLORS["accent"], "const": pp.PALETTE[3],
              "value": pp.COLORS["primary"]}
BASE_COLORS = {"none": pp.COLORS["danger"], "normalize": pp.COLORS["accent"], "value": pp.COLORS["primary"]}


def cfg_of(lr, baseline, batch_episodes, **kw):
    return R.ReinforceConfig(lr=lr, baseline=baseline, batch_episodes=batch_episodes, total_steps=TOTAL, **kw)


def _train_job(job):
    lr, baseline, batch, seed = job
    cfg = cfg_of(lr, baseline, batch)

    def fn():
        log = R.train_reinforce(cfg, seed)
        log.pop("snapshots")
        return log
    return cached(SLUG, "cartpole", fn, version=VERSION, seed=seed, **cfg.key())


def _snapshot_run():
    cfg = cfg_of(**DEFAULT, snapshot_steps=SNAP_STEPS)
    # version + 1：修复了"第 0 步快照被第一次更新覆盖"的问题
    return cached(SLUG, "snapshots", lambda: R.train_reinforce(cfg, 0), version=VERSION + 1, **cfg.key())


def _variance_job(step):
    params = _snapshot_run()["snapshots"][step]
    return cached(SLUG, "gradvar", lambda: R.measure_gradient_variance(params, seed=100 + step // 1000),
                  version=VERSION + 2, step=step, base=str(DEFAULT))


def run_all(workers=4):
    """先用进程池跑完所有 PyTorch 训练（父进程不做 torch 计算，fork 才安全）。"""
    t = time.time()
    jobs = [(lr, b, bs, s) for lr in LRS for b in BASE_LABELS for bs in BATCHES for s in SEEDS]
    pmap(lambda j: _snapshot_run() if j == "snap" else _train_job(j), ["snap"] + jobs, workers=workers)
    print(f"  CartPole 训练 {len(jobs) + 1} 个：{time.time() - t:.0f} s")
    t = time.time()
    pmap(_variance_job, list(SNAP_STEPS), workers=min(workers, len(SNAP_STEPS)))
    print(f"  梯度方差测量 {len(SNAP_STEPS)} 个快照：{time.time() - t:.0f} s")


def runs_of(lr, baseline, batch):
    return [_train_job((lr, baseline, batch, s)) for s in SEEDS]


def last_k(log, k=20):
    return float(np.mean(log["ep_returns"][-k:]))


def first_reach(log, thr=195.0, window=20):
    """滑动平均（window 个 episode）首次达到 thr 时的环境步数；没达到返回 nan。"""
    ma = moving_average(log["ep_returns"], window)
    idx = np.nonzero(ma >= thr)[0]
    return float(np.cumsum(log["ep_lengths"])[idx[0]]) if len(idx) else float("nan")


def summary(lr, baseline, batch):
    logs = runs_of(lr, baseline, batch)
    fin = np.array([last_k(lg) for lg in logs])
    reach = np.array([first_reach(lg) for lg in logs])
    return {"final": fin, "mean": fin.mean(), "min": fin.min(), "max": fin.max(),
            "n475": int((fin >= 475).sum()), "reach": reach,
            "auc": float(np.mean([R.step_curve(lg, GRID).mean() for lg in logs]))}


# ---------------------------------------------------------------------------
# 图 1：短走廊的 J(p)
# ---------------------------------------------------------------------------
def corridor_numbers(eps=0.1):
    p_star, j_star = R.corridor_optimal()
    eg = R.corridor_eps_greedy_values(eps)
    return {"p_star": p_star, "j_star": j_star, "eps": eps, "eg_right": eg["right"], "eg_left": eg["left"],
            "j_half": R.corridor_value(0.5), "j_005": R.corridor_value(0.05)}


def fig_corridor_value():
    ps = np.linspace(0.02, 0.98, 193)
    J = np.array([R.corridor_value(p) for p in ps])
    n = corridor_numbers()
    f = pp.make_figure("短走廊：起点价值 J(p) 与\"按右\"概率 p", "π(右) = p", "J(p) = v(起点)（越大越好）",
                       height=320, y_range=(-100, 0))
    f.line(ps, J, color=pp.COLORS["primary"], line_width=2.5, legend_label="随机策略 J(p)（解析解）")
    f.scatter([n["p_star"]], [n["j_star"]], size=11, color=pp.COLORS["primary"],
              legend_label=f"最优随机策略 p* = {n['p_star']:.2f}，J = {n['j_star']:.1f}")
    f.scatter([1 - n["eps"] / 2, n["eps"] / 2], [n["eg_right"], n["eg_left"]], size=11, marker="square",
              color=pp.COLORS["danger"], legend_label=f"ε-greedy（ε = {n['eps']}）：{n['eg_right']:.0f} / {n['eg_left']:.0f}")
    f.legend.location = "bottom_center"
    return f


# ---------------------------------------------------------------------------
# 图 2：短走廊上的 REINFORCE，有/无基线
# ---------------------------------------------------------------------------
COR_SEEDS = list(range(30))
COR_EPISODES = 1000
COR_ALPHA_EXP = [-14, -13, -12, -11, -10, -9]
COR_ALPHA_W = 2.0 ** -6
COR_BASE = ["无基线", "有基线（α_w = 2⁻⁶）"]


def corridor_runs(alpha_exp, with_baseline):
    def fn():
        out = [R.corridor_reinforce(2.0 ** alpha_exp, COR_EPISODES, s, COR_ALPHA_W if with_baseline else None)
               for s in COR_SEEDS]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])
    return cached(SLUG, "corridor", fn, version=VERSION, a=alpha_exp, b=with_baseline, n=len(COR_SEEDS),
                  ep=COR_EPISODES)


def fig_corridor_learning():
    ep = np.arange(1, COR_EPISODES + 1)
    sub = slice(None, None, 5)
    p_star, j_star = R.corridor_optimal()

    def compute(alpha_exp, base):
        rets, probs = corridor_runs(alpha_exp, base == COR_BASE[1])
        sm = np.array([moving_average(r, 10) for r in rets])
        return {
            "ret": pp.band_data(ep[sub], sm[:, sub], 25, 75),
            "prob": pp.band_data(ep[sub], probs[:, sub], 25, 75),
            "metrics": {"前 100 个 episode 平均回报": rets[:, :100].mean(),
                        "最后 100 个 episode 平均回报": rets[:, -100:].mean(),
                        "最终 π(右)（30 seed 平均）": probs[:, -1].mean(),
                        "理论最优 J*": j_star},
        }

    grid = pp.ParamGrid([pp.Param("alpha_exp", COR_ALPHA_EXP, "策略步长 α = 2^k，k", fmt="{:d}", default=-13),
                         pp.Param("base", COR_BASE, "基线", default=COR_BASE[0])], compute,
                        metric_formats={"最终 π(右)（30 seed 平均）": "{:.2f}", "理论最优 J*": "{:.1f}",
                                        "前 100 个 episode 平均回报": "{:.1f}", "最后 100 个 episode 平均回报": "{:.1f}"})
    f1 = pp.make_figure("每 episode 回报（10 个 episode 滑动平均）", "episode", "回报（= −步数）", height=280,
                        y_range=(-205, 0))
    f1.add_layout(Span(location=j_star, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    pp.add_band(f1, grid.source("ret"), legend_label="30 seed 均值（带：25%~75% 分位）")
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("策略：π(右)", "episode", "π(右)", height=280, y_range=(0, 1))
    f2.add_layout(Span(location=p_star, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    pp.add_band(f2, grid.source("prob"), color=pp.PALETTE[3])
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def corridor_table():
    """每个 (α, 基线) 的最后 100 个 episode 平均回报。"""
    out = {}
    for k in COR_ALPHA_EXP:
        for b in (False, True):
            rets, probs = corridor_runs(k, b)
            out[(k, b)] = (rets[:, -100:].mean(), rets[:, :100].mean(), probs[:, -1].mean())
    return out


# ---------------------------------------------------------------------------
# 图 3：一维高斯策略，单样本梯度估计的分布随 b 变化
# ---------------------------------------------------------------------------
TOY = R.GaussToy(mu=0.0, log_std=0.0, a_star=1.0, R0=10.0)
TOY_B = [-10.0, 0.0, 3.0, 6.0, 9.0, 12.0, 20.0]
TOY_N = 4000
TOY_YMAX = 0.6      # 直方图纵轴上限：b 接近 b* 时分布很窄，峰值约 0.58（b = 9），不能截掉


def toy_samples(b):
    return cached(SLUG, "toy_est", lambda: TOY.score_estimates(TOY_N, b, make_rng(7)), version=VERSION,
                  b=b, n=TOY_N, toy=str(TOY))


def toy_numbers():
    b_star = TOY.optimal_baseline()
    out = {"b_star": b_star, "true": TOY.true_grad_mu(), "var_b0": TOY.variance_of_estimate(0.0),
           "var_bstar": TOY.variance_of_estimate(b_star), "var_bm": TOY.variance_of_estimate(TOY.J()),
           "J": TOY.J(), "emp": {}}
    for b in TOY_B:
        g = toy_samples(b)
        out["emp"][b] = (g.mean(), g.std(ddof=1) / np.sqrt(len(g)), g.var(ddof=1), TOY.variance_of_estimate(b))
    return out


def fig_toy_baseline():
    edges = np.linspace(-50, 50, 81)
    centers = 0.5 * (edges[1:] + edges[:-1])
    bs = np.linspace(-15, 25, 161)
    var_curve = np.array([TOY.variance_of_estimate(b) for b in bs])
    true = TOY.true_grad_mu()

    def compute(b):
        g = toy_samples(b)
        h, _ = np.histogram(np.clip(g, edges[0] + 1e-9, edges[-1] - 1e-9), bins=edges)
        return {
            "hist": {"x": centers, "top": h / len(g) / (edges[1] - edges[0])},
            "mean": {"x": [g.mean(), g.mean()], "y": [0, TOY_YMAX]},
            "cur": {"b": [b], "v": [TOY.variance_of_estimate(b)]},
            "metrics": {"样本均值（4000 个）": f"{g.mean():.2f} ± {1.96 * g.std(ddof=1) / np.sqrt(len(g)):.2f}",
                        "真梯度 ∂J/∂μ": f"{true:.2f}",
                        "样本方差": f"{g.var(ddof=1):.1f}",
                        "解析方差": f"{TOY.variance_of_estimate(b):.1f}"},
        }

    grid = pp.ParamGrid([pp.Param("b", TOY_B, "基线 b", fmt="{:g}", default=0.0)], compute)
    f1 = pp.make_figure("单样本估计 ĝ = (r − b)·∂log π/∂μ 的分布", "ĝ", "概率密度", height=300,
                        x_range=(-50, 50), y_range=(0, TOY_YMAX))
    f1.vbar(x="x", top="top", width=edges[1] - edges[0], source=grid.source("hist"),
            fill_color=pp.COLORS["primary"], fill_alpha=0.55, line_color=None)
    f1.line([true, true], [0, TOY_YMAX], color=pp.COLORS["accent"], line_dash="dashed", line_width=2.5,
            legend_label=f"真梯度 = {true:g}")
    f1.line("x", "y", source=grid.source("mean"), color=pp.COLORS["danger"], line_width=2,
            legend_label="样本均值")
    f2 = pp.make_figure("估计量方差随 b 的变化（解析式）", "基线 b", "Var[ĝ]", height=300)
    f2.line(bs, var_curve, color=pp.COLORS["primary"], line_width=2.5)
    f2.add_layout(Span(location=TOY.optimal_baseline(), dimension="height", line_color=pp.COLORS["accent"],
                       line_dash="dashed", line_width=2))
    f2.scatter("b", "v", source=grid.source("cur"), size=13, color=pp.COLORS["danger"])
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 4：高斯策略对数概率及其梯度
# ---------------------------------------------------------------------------
def fig_gauss_logprob():
    a = np.linspace(-4, 4, 161)

    def compute(sigma):
        ls = np.log(sigma)
        pdf = np.exp(R.gaussian_logprob(a, 0.0, ls))
        gmu, gls = R.gaussian_logprob_grad(a, 0.0, ls)
        return {"c": {"a": a, "pdf": pdf, "gmu": gmu, "gls": gls}}

    grid = pp.ParamGrid([pp.Param("sigma", [0.5, 1.0, 2.0], "标准差 σ", default=1.0)], compute)
    src = grid.source("c")
    f1 = pp.make_figure("策略 π(a) = N(0, σ²)", "动作 a（例如加速度 m/s²）", "概率密度", height=270,
                        y_range=(0, 0.85))
    f1.line("a", "pdf", source=src, color=pp.COLORS["primary"], line_width=2.5)
    f2 = pp.make_figure("对数概率的梯度", "动作 a", "梯度", height=270, y_range=(-4, 8))
    f2.line("a", "gmu", source=src, color=pp.COLORS["danger"], line_width=2.5, legend_label="∂log π/∂μ = (a−μ)/σ²")
    f2.line("a", "gls", source=src, color=pp.PALETTE[3], line_width=2.5,
            legend_label="∂log π/∂log σ = (a−μ)²/σ² − 1")
    f2.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"], line_width=1))
    f2.add_layout(f2.legend[0], "below")                 # 图例放到图下方，避免挡住抛物线
    f1.min_border_bottom = 60
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 5：高斯策略 REINFORCE（μ 学到 a*），α × 基线 × 奖励偏移 R0
# ---------------------------------------------------------------------------
GT_SEEDS = list(range(20))
GT_UPDATES = 300
GT_ALPHAS = [0.001, 0.003, 0.01, 0.03]
GT_R0 = [0.0, 10.0, 30.0]
GT_BASE = ["无基线", "有基线（奖励滑动平均）"]


def gauss_runs(alpha, R0, with_baseline):
    toy = R.GaussToy(mu=-1.0, log_std=0.0, a_star=1.0, R0=R0)

    def fn():
        out = [R.gauss_toy_reinforce(toy, alpha, GT_UPDATES, s, baseline=with_baseline) for s in GT_SEEDS]
        return tuple(np.array([o[i] for o in out]) for i in range(3))
    return cached(SLUG, "gauss_pg", fn, version=VERSION, alpha=alpha, R0=R0, b=with_baseline, n=len(GT_SEEDS),
                  T=GT_UPDATES)


def fig_gauss_reinforce():
    k = np.arange(1, GT_UPDATES + 1)

    def compute(alpha, R0, base):
        mus, stds, Js = gauss_runs(alpha, R0, base == GT_BASE[1])
        ok = np.abs(mus[:, -1] - 1.0) < 0.1
        return {"mu": pp.band_data(k, mus), "std": pp.band_data(k, stds),
                "metrics": {"最终 μ（20 seed 平均）": f"{mus[:, -1].mean():.2f}",
                            "最终 σ": f"{stds[:, -1].mean():.2f}",
                            "|μ − a*| < 0.1 的 seed": f"{ok.sum()} / {len(ok)}",
                            "最终 J − R0（最大 0）": f"{(Js[:, -1] - R0).mean():.2f}"}}

    grid = pp.ParamGrid([pp.Param("alpha", GT_ALPHAS, "步长 α", default=0.01),
                         pp.Param("R0", GT_R0, "奖励整体偏移 R0", default=10.0),
                         pp.Param("base", GT_BASE, "基线", default=GT_BASE[0])], compute)
    f1 = pp.make_figure("均值 μ（目标 a* = 1）", "梯度更新次数（每次 4 个动作）", "μ", height=270, y_range=(-5.2, 5.2))
    f1.add_layout(Span(location=1.0, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    pp.add_band(f1, grid.source("mu"), legend_label="20 seed 均值（带：最小~最大）")
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("标准差 σ（探索的大小）", "梯度更新次数（每次 4 个动作）", "σ", height=270, y_range=(0, 2.8))
    pp.add_band(f2, grid.source("std"), color=pp.PALETTE[3])
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=3)


# ---------------------------------------------------------------------------
# 图 6：CartPole 参数网格
# ---------------------------------------------------------------------------
def fig_cartpole_grid():
    def compute(lr, baseline, batch):
        b = BASE_KEYS[baseline]
        logs = runs_of(lr, b, batch)
        curves = np.array([R.step_curve(lg, GRID) for lg in logs])
        ent = np.array([np.interp(GRID, lg["update_steps"], lg["entropy"]) for lg in logs])
        s = summary(lr, b, batch)
        reach = s["reach"]
        n_reach = int(np.isfinite(reach).sum())
        return {
            "curve": pp.band_data(GRID, curves),
            "ent": pp.band_data(GRID, ent),
            "metrics": {"最后 20 个 episode 平均回报": f"{s['mean']:.0f}",
                        "最差 / 最好 seed": f"{s['min']:.0f} / {s['max']:.0f}",
                        "最终 ≥ 475 的 seed": f"{s['n475']} / {len(SEEDS)}",
                        "滑动平均首次到 195（中位数）": (f"{np.median(reach[np.isfinite(reach)]) / 1000:.0f}k 步"
                                                   f"（{n_reach}/{len(SEEDS)}）" if n_reach else "未达到")},
        }

    grid = pp.ParamGrid([pp.Param("lr", LRS, "学习率", fmt="{:.0e}", default=DEFAULT["lr"]),
                         pp.Param("baseline", list(BASE_LABELS.values()), "基线",
                                  default=BASE_LABELS[DEFAULT["baseline"]]),
                         pp.Param("batch", BATCHES, "每次更新的 episode 数", default=DEFAULT["batch_episodes"])],
                        compute)
    f1 = pp.make_figure("每 episode 回报（20 个 episode 滑动平均）", "环境步数", "回报（最大 500）", height=300,
                        y_range=(0, 520))
    f1.add_layout(Span(location=500, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=1.5))
    pp.add_band(f1, grid.source("curve"), legend_label="5 seed 均值（带：最小~最大）")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("策略熵（一批数据上的平均）", "环境步数", "熵（nat），上限 ln 2 ≈ 0.69", height=300,
                        y_range=(0, 0.72))
    pp.add_band(f2, grid.source("ent"), color=pp.PALETTE[3])
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=3)


def fig_baseline_compare(lr=None, batch=None):
    """默认学习率与 batch 下三种做法的逐 seed 曲线。"""
    lr = lr or DEFAULT["lr"]
    batch = batch or DEFAULT["batch_episodes"]
    figs = []
    for b, label in BASE_LABELS.items():
        logs = runs_of(lr, b, batch)
        curves = np.array([R.step_curve(lg, GRID) for lg in logs])
        f = pp.make_figure(label, "环境步数", "回报（20 episode 滑动平均）", height=260, y_range=(0, 520))
        for c in curves:
            f.line(GRID, c, color=BASE_COLORS[b], line_alpha=0.35, line_width=1.2)
        f.line(GRID, curves.mean(0), color=BASE_COLORS[b], line_width=3)
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


def grid_table():
    return {(lr, b, bs): summary(lr, b, bs) for lr in LRS for b in BASE_LABELS for bs in BATCHES}


# ---------------------------------------------------------------------------
# 图 7：梯度方差的直接测量
# ---------------------------------------------------------------------------
def variance_results():
    return {s: _variance_job(s) for s in SNAP_STEPS}


def bias_data(r, names, colors):
    """(估计量均值 − 参考梯度) 沿参考方向的分量，误差棒 = ±2 × 合成标准误（两批数据都有抽样误差）。"""
    d, se = [], []
    for k in R.ESTIMATORS:
        e = r["est"][k]
        d.append((e["proj1_mean"] - r["ref_norm"]) / r["ref_norm"])
        se.append(np.hypot(e["proj1_se"], r["ref_se"]) / r["ref_norm"])
    d, se = np.array(d), np.array(se)
    return {"name": names, "m": d, "lo": d - 2 * se, "hi": d + 2 * se, "color": colors, "z": d / se}


def fig_gradient_variance():
    res = variance_results()
    names = ["整条回报 G₀", "G_t", "G_t − 常数 b", "G_t − V(S_t)"]
    colors = [EST_COLORS[k] for k in R.ESTIMATORS]

    def compute(snap):
        step = {v: k for k, v in SNAP_LABELS.items()}[snap]
        r = res[step]
        est = r["est"]
        var_full = est["full"]["tr_var"]
        pts = {"x": [], "y": [], "c": []}
        for k in R.ESTIMATORS:
            P = est[k]["proj"]
            pts["x"] += list(P[:, 0])
            pts["y"] += list(P[:, 1])
            pts["c"] += [EST_COLORS[k]] * len(P)
        out = {
            "bar": {"name": names, "ratio": [est[k]["tr_var"] / var_full for k in R.ESTIMATORS], "color": colors},
            "bias": bias_data(r, names, colors),
            "pts": pts,
            "ref": {"x": [0, r["ref_norm"]], "y": [0, 0]},
            "metrics": {"快照策略平均回报": f"{r['mean_return']:.0f}",
                        "V(s) 拟合 R²": f"{r['value_r2']:.2f}",
                        "方差：整条回报 / V 基线": f"{var_full / est['value']['tr_var']:.1f} 倍",
                        "参考梯度长度 ‖∇J‖": f"{r['ref_norm']:.3g}"},
        }
        for k in R.ESTIMATORS:
            out[f"cos_{k}"] = {"B": r["batch_sizes"], "cos": est[k]["cos_mean"]}
        return out

    grid = pp.ParamGrid([pp.Param("snap", list(SNAP_LABELS.values()), "策略快照",
                                  default=SNAP_LABELS[20_000])], compute)
    fb = pp.make_figure("(a) 单个 episode 估计的方差（相对\"整条回报\"）", "", "tr Cov[ĝ] / 整条回报的值",
                        height=290, x_range=FactorRange(*names), y_range=(0, 1.15))
    fb.vbar(x="name", top="ratio", width=0.6, source=grid.source("bar"), fill_color="color", line_color=None)
    fb.xaxis.major_label_text_font_size = "11px"
    fc = pp.make_figure("(b) B 个 episode 平均后与真梯度方向的夹角余弦", "每次更新的 episode 数 B",
                        "cos（1 = 方向完全正确）", height=290, x_axis_type="log", y_range=(-0.1, 1.02))
    from bokeh.models import FixedTicker
    fc.xaxis.ticker = FixedTicker(ticks=list(res[SNAP_STEPS[0]]["batch_sizes"]))
    for k in R.ESTIMATORS:
        src = grid.source(f"cos_{k}")
        fc.line("B", "cos", source=src, color=EST_COLORS[k], line_width=2.2, legend_label=R.ESTIMATOR_NAMES[k])
        fc.scatter("B", "cos", source=src, color=EST_COLORS[k], size=6)
    fc.legend.location = "bottom_right"
    fc.legend.label_text_font_size = "11px"
    fs = pp.make_figure("(c) 每个 episode 的估计投影到二维", "沿真梯度方向的分量", "垂直方向上波动最大的分量",
                        height=320)
    fs.scatter("x", "y", source=grid.source("pts"), color="c", size=4, alpha=0.35)
    fs.line("x", "y", source=grid.source("ref"), color="#17202B", line_width=3)
    fs.scatter("x", "y", source=grid.source("ref"), color="#17202B", size=14, marker="star")
    fd = pp.make_figure("(d) 无偏检验：相对偏差（误差棒 ±2 标准误）", "",
                        "(均值 − 参考) / ‖参考梯度‖", height=320, x_range=FactorRange(*names), y_range=(-2.0, 2.0))
    bias = grid.source("bias")
    fd.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    fd.add_layout(Whisker(base="name", lower="lo", upper="hi", source=bias, line_width=2,
                          line_color=pp.COLORS["muted"]))
    fd.scatter("name", "m", source=bias, color="color", size=12)
    fd.xaxis.major_label_text_font_size = "11px"
    return column(grid.controls(ncols=1), row(fb, fc, sizing_mode="stretch_width"),
                  row(fs, fd, sizing_mode="stretch_width"), sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 8：失效模式——学会又忘掉、熵坍塌（从网格里挑出来的真实 seed）
# ---------------------------------------------------------------------------
FAIL_CASES = [((1e-2, "none", 4), 4), ((1e-2, "none", 1), 3), ((1e-2, "value", 1), 2), ((3e-3, "normalize", 1), 0)]


def fail_case_label(case):
    (lr, b, bs), seed = case
    return f"学习率 {lr:g}、{BASE_LABELS[b].split('（')[0]}、N = {bs}，seed {seed}"


def fail_stats():
    out = []
    for case in FAIL_CASES:
        (lr, b, bs), seed = case
        lg = _train_job((lr, b, bs, seed))
        c = R.step_curve(lg, GRID)
        out.append({"label": fail_case_label(case), "peak": c.max(), "peak_at": GRID[c.argmax()], "final": c[-1],
                    "ent_end": lg["entropy"][-1], "n_upd": len(lg["update_steps"])})
    return out


def fig_failure():
    f1 = pp.make_figure("回报（20 个 episode 滑动平均）", "环境步数", "回报", height=400, y_range=(0, 520))
    f2 = pp.make_figure("策略熵", "环境步数", "熵（nat）", height=400, y_range=(0, 0.72))
    for i, case in enumerate(FAIL_CASES):
        (lr, b, bs), seed = case
        lg = _train_job((lr, b, bs, seed))
        col = pp.PALETTE[[2, 1, 3, 4][i]]
        f1.line(GRID, R.step_curve(lg, GRID), color=col, line_width=2.2, legend_label=fail_case_label(case))
        f2.line(GRID, np.interp(GRID, lg["update_steps"], lg["entropy"]), color=col, line_width=2.2,
                legend_label=f"seed {seed}")
    f1.legend.label_text_font_size = "10.5px"
    f1.add_layout(f1.legend[0], "below")
    f2.add_layout(f2.legend[0], "below") if f2.legend else None
    return row(f1, f2, sizing_mode="stretch_width")
