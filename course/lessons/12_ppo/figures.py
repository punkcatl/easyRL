"""第 12 课的交互图。训练全部在 experiments.py（带缓存），这里只取结果作图。"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, HoverTool, Label, Span, Whisker

import rl_page as pp
import experiments as E
from rlcourse.algos.ppo import clip_objective, toy_climb, toy_surrogates, toy_true_J, TOY_A_STAR, TOY_SIGMA
from rlcourse.common import cached
from rlcourse.algos.ppo_lane_keeping import LaneKeepingParams, eval_roads, lqr_lane_keeping, rollout

C = pp.COLORS
P = LaneKeepingParams()
N_SEEDS = len(E.SEEDS)
BAND_NOTE = f"{N_SEEDS} 个随机种子：实线为均值，色带为最小~最大范围"


def _stack(runs, key, start=0):
    return np.array([o[key][start:] for o in runs])


def _steps():
    return np.arange(E.BASE.total_steps // (E.BASE.n_steps * E.BASE.n_envs) + 1) * E.BASE.n_steps * E.BASE.n_envs


# ---------------------------------------------------------------------------
# 图 1（直觉）：方向盘一次打太多
# ---------------------------------------------------------------------------
def teaser_cfgs():
    return [("PPO-Clip（ε=0.2，K=30，学习率 3e-3）", E.grid_cfg("0.2", 30, 3e-3), C["primary"]),
            ("不裁剪（K=30，学习率 3e-3）", E.grid_cfg(E.NO_CLIP, 30, 3e-3), C["danger"])]


def fig_teaser():
    x = _steps()
    f1 = pp.make_figure("评估回报（确定性策略，8 条固定道路平均）", "环境步数", "每 episode 回报（满分 200）",
                        height=280, y_range=(-20, 210))
    f2 = pp.make_figure("每轮更新前后策略的 KL 散度", "环境步数", "KL(π_old ‖ π_new)", height=280,
                        y_axis_type="log")
    for name, cfg, color in teaser_cfgs():
        runs = E.seeds_runs(cfg)
        pp.add_band(f1, pp.band_data(x, _stack(runs, "eval_return")), color=color, legend_label=name)
        pp.add_band(f2, pp.band_data(x[1:], np.maximum(_stack(runs, "kl", 1), 1e-5)), color=color)
    f1.legend.location = "bottom_right"
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 2（原理）：一维转角——旧数据能可靠地评估多远的新策略
# ---------------------------------------------------------------------------
TOY_MU = np.linspace(-1.0, 2.5, 141)
TOY_N = [30, 100, 1000]
TOY_EPS = [0.1, 0.2, 0.3]
TOY_SETS = 30


def toy_data(n, eps):
    return toy_surrogates(TOY_MU, 0.0, int(n), float(eps), TOY_SETS, seed=7)


def fig_toy():
    def compute(n, eps):
        d = toy_data(n, eps)
        true = d["true"][0]
        is_ = d["is"]
        i1, i25 = np.argmin(abs(TOY_MU - 1.0)), np.argmin(abs(TOY_MU - 2.5))
        return {
            "true": {"x": TOY_MU, "y": true},
            "is": pp.band_data(TOY_MU, is_, 10, 90),
            "clip": pp.band_data(TOY_MU, d["clip"], 10, 90),
            "kl": {"x": TOY_MU, "y": d["kl"]},
            "metrics": {
                "μ=1 处 IS 估计的标准差": f"{is_[:, i1].std():.3f}",
                "μ=2.5 处的真实提升": f"{true[i25]:.3f}",
                "μ=2.5 处 IS 估计（中位数）": f"{np.median(is_[:, i25]):.3f}",
                "μ=2.5 处裁剪估计（中位数）": f"{np.median(d['clip'][:, i25]):.3f}",
            },
        }

    grid = pp.ParamGrid([pp.Param("n", TOY_N, "旧策略的样本数 N", default=100),
                         pp.Param("eps", TOY_EPS, "裁剪系数 ε", default=0.2)], compute)
    f = pp.make_figure("用旧数据估计\"换成 N(μ, 0.5²) 能提高多少\"", "新策略的均值 μ（旧策略 μ_old = 0）",
                       "期望奖励的提升", height=330, y_range=(-0.6, 0.9))
    pp.add_band(f, grid.source("is"), color=C["danger"], legend_label="重要性采样估计 mean(ρÂ)")
    pp.add_band(f, grid.source("clip"), color=C["primary"], legend_label="裁剪估计 mean(min(ρÂ, clip(ρ)Â))")
    f.line("x", "y", source=grid.source("true"), color=C["accent"], line_width=3, line_dash="dashed",
           legend_label="真实提升 J(μ) − J(0)")
    f.add_layout(Span(location=0, dimension="height", line_color=C["muted"], line_dash="dotted"))
    f.legend.location = "top_left"
    fk = pp.make_figure("新旧策略的距离", "新策略的均值 μ", "KL(π_old ‖ π_new)", height=180)
    fk.line("x", "y", source=grid.source("kl"), color=C["muted"], line_width=2)
    fk.x_range = f.x_range
    return grid.layout(f, fk, ncols=2)


CLIMB_EPS = ["0.1", "0.2", "0.3", E.NO_CLIP]
CLIMB_N = 100
CLIMB_SEEDS = list(range(10))
CLIMB_STEPS = 300


def climb_runs(eps_label):
    eps = E.eps_value(eps_label)
    return cached(E.SLUG, "climb", lambda: [toy_climb(CLIMB_N, eps, CLIMB_STEPS, seed=s) for s in CLIMB_SEEDS],
                  version=1, eps=str(eps_label), n=CLIMB_N, steps=CLIMB_STEPS, seeds=len(CLIMB_SEEDS))


def climb_summary(eps_label):
    runs = climb_runs(eps_label)
    return {k: np.array([r[k][-1] for r in runs]) for k in runs[0]} | \
        {"surrogate_max": np.array([r["surrogate"].max() for r in runs]),
         "true_max": np.array([r["true"].max() for r in runs])}


def fig_toy_climb():
    k = np.arange(CLIMB_STEPS + 1)
    sub = np.unique(np.concatenate([np.arange(0, 60), np.arange(60, CLIMB_STEPS + 1, 3)]))

    def compute(eps):
        runs = climb_runs(eps)
        st = lambda key: np.array([r[key][sub] for r in runs])
        sm = climb_summary(eps)
        return {
            "sur": pp.band_data(k[sub], st("surrogate")),
            "true": pp.band_data(k[sub], st("true")),
            "sigma": pp.band_data(k[sub], np.maximum(st("sigma"), 1e-4)),
            "metrics": {"300 步后的真实提升": f"{sm['true'].mean():.3f}",
                        "300 步后的 σ（旧策略 0.5）": f"{np.median(sm['sigma']):.2g}",
                        "300 步后的 KL（中位数）": f"{np.median(sm['kl']):.3g}",
                        "替代目标的最大值（均值）": f"{sm['surrogate_max'].mean():.3f}"},
        }

    grid = pp.ParamGrid([pp.Param("eps", CLIMB_EPS, "裁剪系数 ε", widget="slider", default="0.2")], compute)
    f1 = pp.make_figure("在同一批 100 个样本上反复做梯度上升", "梯度上升步数（同一批数据）", "提升", height=290,
                        y_range=(-0.2, 1.6))
    pp.add_band(f1, grid.source("sur"), color=C["danger"], legend_label="替代目标的值（优化器看到的）")
    pp.add_band(f1, grid.source("true"), color=C["accent"], legend_label="真实提升 J − J_old")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("策略的标准差 σ", "梯度上升步数（同一批数据）", "σ（对数轴）", height=290,
                        y_axis_type="log", y_range=(1e-4, 2))
    pp.add_band(f2, grid.source("sigma"), color=C["primary"])
    f2.x_range = f1.x_range
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 3（原理）：裁剪目标的形状
# ---------------------------------------------------------------------------
CLIP_EPS = [0.1, 0.2, 0.3, 0.5]


def fig_clip():
    r = np.linspace(0.0, 2.0, 401)

    def compute(eps):
        out = {}
        for name, a in (("pos", 1.0), ("neg", -1.0)):
            out[name] = {"x": r, "clip": clip_objective(r, a, eps), "raw": r * a}
        out["box"] = {"l": [1 - eps], "r": [1 + eps], "b": [-2.2], "t": [2.2]}
        # 被裁掉（梯度为 0）的区段
        out["flat_pos"] = {"x": r[r > 1 + eps], "y": np.full((r > 1 + eps).sum(), 1 + eps)}
        out["flat_neg"] = {"x": r[r < 1 - eps], "y": np.full((r < 1 - eps).sum(), -(1 - eps))}
        out["metrics"] = {"可信区间 [1−ε, 1+ε]": f"[{1 - eps:.1f}, {1 + eps:.1f}]",
                          "Â=+1 时目标的上限": f"{1 + eps:.1f}",
                          "Â=−1 时目标的上限": f"{-(1 - eps):.1f}"}
        return out

    grid = pp.ParamGrid([pp.Param("eps", CLIP_EPS, "裁剪系数 ε", default=0.2)], compute)
    figs = []
    for name, title, flat in (("pos", "Â > 0（这个动作比平均好）", "flat_pos"),
                              ("neg", "Â < 0（这个动作比平均差）", "flat_neg")):
        f = pp.make_figure(title, "概率比 ρ = π_θ(a|s) / π_θold(a|s)", "单个样本的目标（Â = ±1）", height=300,
                           x_range=(0, 2), y_range=(-2.1, 2.1))
        f.quad(left="l", right="r", bottom="b", top="t", source=grid.source("box"), fill_color=C["accent"],
               fill_alpha=0.10, line_color=None, legend_label="信赖区间 [1−ε, 1+ε]")
        src = grid.source(name)
        f.line("x", "raw", source=src, color=C["muted"], line_dash="dashed", line_width=2,
               legend_label="未裁剪 ρÂ")
        f.line("x", "clip", source=src, color=C["primary"], line_width=3, legend_label="L^CLIP")
        f.line("x", "y", source=grid.source(flat), color=C["danger"], line_width=6, line_alpha=0.55,
               legend_label="梯度为 0 的区段")
        f.add_layout(Span(location=1, dimension="height", line_color=C["muted"], line_dash="dotted"))
        f.legend.location = "top_left" if name == "pos" else "top_right"
        figs.append(f)
    return grid.layout(row(*figs, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 4（交互仿真）：ε × K × 学习率
# ---------------------------------------------------------------------------
def fig_grid():
    x = _steps()

    def compute(eps, epochs, lr):
        cfg = E.grid_cfg(eps, epochs, lr)
        runs = E.seeds_runs(cfg)
        m = E.seeds_metrics(cfg)
        worst = m["worst_after"]
        return {
            "eval": pp.band_data(x, _stack(runs, "eval_return")),
            "kl": pp.band_data(x[1:], np.maximum(_stack(runs, "kl", 1), 1e-5)),
            "clipfrac": pp.band_data(x[1:], _stack(runs, "clipfrac", 1) * 100),
            "metrics": {
                "最后 5 轮评估回报": f"{m['final'].mean():.1f}",
                "首次 ≥190 的步数": ("未达到" if np.isnan(m["first"]).any() and np.isnan(m["first"]).all()
                                 else f"{np.nanmean(m['first']):,.0f}" + ("" if not np.isnan(m["first"]).any()
                                                                           else "（部分 seed 未达到）")),
                "学会后最低回报（最差 seed）": ("—" if np.isnan(worst).all() else f"{np.nanmin(worst):.0f}"),
                "平均 KL / 轮": f"{m['kl'].mean():.3g}",
                "平均裁剪比例": f"{m['clipfrac'].mean() * 100:.0f}%",
                "单次训练用时": f"{m['seconds'].mean():.0f} s",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("eps", E.GRID_EPS, "裁剪系数 ε", widget="slider", default="0.2"),
        pp.Param("epochs", E.GRID_EPOCHS, "每批数据的更新轮数 K", default=10),
        pp.Param("lr", E.GRID_LR, "学习率", fmt="{:.0e}", default=3e-4),
    ], compute)
    f1 = pp.make_figure("评估回报（确定性策略，8 条固定道路平均）", "环境步数", "每 episode 回报（满分 200）",
                        height=290, y_range=(-20, 210))
    pp.add_band(f1, grid.source("eval"), legend_label=f"PPO（{N_SEEDS} 个 seed 的均值与范围）")
    lqr = lqr_return()
    f1.add_layout(Span(location=lqr, dimension="width", line_color=C["accent"], line_dash="dashed", line_width=2))
    f1.add_layout(Label(x=_steps()[-1], y=lqr, text=f"LQR 基线 {lqr:.1f}", text_align="right", y_offset=-18,
                        text_font_size="11px", text_color=C["accent"]))
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("每轮更新的 KL(π_old ‖ π_new)", "环境步数", "KL（对数轴）", height=240,
                        y_axis_type="log", y_range=(1e-5, 100))
    pp.add_band(f2, grid.source("kl"), color=C["primary"])
    f2.add_layout(Span(location=E.TARGET_KL, dimension="width", line_color=C["muted"], line_dash="dotted"))
    f3 = pp.make_figure("裁剪比例：|ρ−1| > ε 的样本占比", "环境步数", "%（不裁剪时按 ε=0.2 统计）", height=240,
                        y_range=(0, 100))
    pp.add_band(f3, grid.source("clipfrac"), color=C["danger"])
    return grid.layout(f1, row(f2, f3, sizing_mode="stretch_width"), ncols=3)


def grid_table():
    """{(eps, epochs, lr): seeds_metrics}"""
    return {(e, k, lr): E.seeds_metrics(E.grid_cfg(e, k, lr))
            for e in E.GRID_EPS for k in E.GRID_EPOCHS for lr in E.GRID_LR}


# ---------------------------------------------------------------------------
# 基线与轨迹
# ---------------------------------------------------------------------------
def lqr_return(params=P, feedforward=True):
    pol, _ = lqr_lane_keeping(params, feedforward=feedforward)
    roads, ey0, epsi0 = eval_roads(E.BASE.n_eval, params=params)
    return float(rollout(pol, roads, ey0, epsi0, params).mean())


def lqr_traj(feedforward=True):
    pol, _ = lqr_lane_keeping(P, feedforward=feedforward)
    roads, ey0, epsi0 = eval_roads(E.BASE.n_eval, params=P)
    _, tr = rollout(pol, roads[:1], ey0[:1], epsi0[:1], P, record=True)
    return {k: v[0] for k, v in tr.items()}


def _traj_figs(series, title_suffix=""):
    t = np.arange(P.horizon + 1) * P.dt
    f1 = pp.make_figure("横向误差 e_y（纵轴 ±12 cm）" + title_suffix, "时间 (s)", "e_y (cm)", height=240,
                        y_range=(-12, 12))
    f2 = pp.make_figure("前轮转角 δ", "时间 (s)", "δ (°)", height=240)
    f3 = pp.make_figure("道路曲率 κ", "时间 (s)", "κ (1/m)", height=150)
    for name, tr, color, dash in series:
        f1.line(t, tr["e_y"] * 100, color=color, line_width=2.2, line_dash=dash, legend_label=name)
        f2.line(t, tr["a"] * P.delta_max * 180 / np.pi, color=color, line_width=2.2, line_dash=dash)
    first = series[0][1]
    f3.line(t, first["kappa"], color=C["muted"], line_width=2)
    for f in (f2, f3):
        f.x_range = f1.x_range
    f1.legend.location = "bottom_right"
    f1.legend.background_fill_alpha = 0.7
    return f1, f2, f3


def fig_traj():
    ppo = E.run(E.BASE, E.SEEDS[0])["traj"]
    f1, f2, f3 = _traj_figs([("PPO（默认配置，seed 0）", ppo, C["primary"], "solid"),
                             ("LQR + 曲率前馈", lqr_traj(), C["accent"], "dashed")])
    return column(row(f1, f2, sizing_mode="stretch_width"), f3, sizing_mode="stretch_width")


STEADY = 30     # 第 30 步（3 s）以后算"稳态"


def traj_stats():
    out = {}
    ppo = E.run(E.BASE, E.SEEDS[0])["traj"]
    for name, tr in (("ppo", ppo), ("lqr", lqr_traj()), ("lqr_nf", lqr_traj(False)),
                     ("ppo_nk", E.run(E.BASE, E.SEEDS[0], E.NO_KAPPA)["traj"])):
        w = slice(STEADY, None)                       # 去掉开头 3 s 的初始误差收敛段
        out[name] = {"ey_rms": float(np.sqrt(np.nanmean(tr["e_y"][w] ** 2))),
                     "ey_max": float(np.nanmax(np.abs(tr["e_y"][w]))),
                     "da_rms": float(np.sqrt(np.nanmean(np.diff(tr["a"][w]) ** 2)) * P.delta_max * 180 / np.pi)}
    return out


# ---------------------------------------------------------------------------
# 图 5（调参）：实现细节消融
# ---------------------------------------------------------------------------
def ablation_table():
    return [(name, E.seeds_metrics(replace(E.BASE, **kw))) for name, kw in E.ABLATIONS]


def fig_ablation():
    tab = ablation_table()
    names = [n for n, _ in tab][::-1]
    figs = []
    for key, title, xr in (("auc", "全程平均评估回报", (184, 198)),
                           ("final", "最后 5 轮评估回报", (192, 200))):
        mean = [m[key].mean() for _, m in tab][::-1]
        lo = [m[key].min() for _, m in tab][::-1]
        hi = [m[key].max() for _, m in tab][::-1]
        colors = [C["danger"] if n.startswith("bug") else (C["accent"] if n.startswith("完整") else C["primary"])
                  for n in names]
        src = ColumnDataSource(dict(name=names, mean=mean, lo=lo, hi=hi, color=colors))
        f = pp.make_figure(title, "回报", "", height=380, y_range=FactorRange(*names), x_range=xr,
                           tools="save")
        f.xaxis.ticker.desired_num_ticks = 5
        f.hbar(y="name", right="mean", left=xr[0], height=0.6, source=src, fill_color="color", fill_alpha=0.75,
               line_color=None)
        f.add_layout(Whisker(source=src, base="name", lower="lo", upper="hi", dimension="width",
                             line_color="#17202B", line_width=1.2))
        dots_y, dots_x = [], []
        for n, m in tab:
            for v in m[key]:
                dots_y.append(n)
                dots_x.append(v)
        f.scatter(dots_x, dots_y, size=6, color="#17202B", alpha=0.7)
        f.add_tools(HoverTool(tooltips=[("", "@name"), ("均值", "@mean{0.0}"), ("范围", "@lo{0.0} ~ @hi{0.0}")]))
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


def fig_ablation_curves():
    x = _steps()
    f = pp.make_figure("消融：评估回报曲线", "环境步数", "每 episode 回报（满分 200）", height=300,
                       y_range=(-20, 210))
    picks = ["完整 PPO（本课默认）", "去掉优势归一化", "奖励不缩放（×1）", "bug：用截断后的动作算 log π"]
    colors = [C["accent"], C["primary"], pp.PALETTE[3 % len(pp.PALETTE)], C["danger"]]
    for name, color in zip(picks, colors):
        kw = dict(E.ABLATIONS)[name]
        runs = E.seeds_runs(replace(E.BASE, **kw))
        pp.add_band(f, pp.band_data(x, _stack(runs, "eval_return")), color=color, legend_label=name)
    f.legend.location = "bottom_right"
    return f


# ---------------------------------------------------------------------------
# 图 6（调参）：KL 早停
# ---------------------------------------------------------------------------
def kl_stop_cfgs():
    d = E.DANGER
    return [
        ("不裁剪", replace(E.BASE, clip_eps=math.inf, **d), C["danger"], "solid"),
        (f"不裁剪 + KL 早停（{E.TARGET_KL}）", replace(E.BASE, clip_eps=math.inf, target_kl=E.TARGET_KL, **d),
         C["primary"], "solid"),
        ("ε=0.2", replace(E.BASE, clip_eps=0.2, **d), C["accent"], "solid"),
        (f"ε=0.2 + KL 早停（{E.TARGET_KL}）", replace(E.BASE, clip_eps=0.2, target_kl=E.TARGET_KL, **d),
         pp.PALETTE[4 % len(pp.PALETTE)], "dashed"),
    ]


def fig_kl_stop():
    x = _steps()
    f1 = pp.make_figure("评估回报（K=30、学习率 3e-3）", "环境步数", "每 episode 回报", height=280, y_range=(-20, 210))
    f2 = pp.make_figure("每轮实际跑完的更新轮数", "环境步数", "轮数（上限 30）", height=280, y_range=(0, 31))
    for name, cfg, color, dash in kl_stop_cfgs():
        runs = E.seeds_runs(cfg)
        pp.add_band(f1, pp.band_data(x, _stack(runs, "eval_return")), color=color, legend_label=name,
                    line_dash=dash)
        pp.add_band(f2, pp.band_data(x[1:], _stack(runs, "epochs_done", 1)), color=color, line_dash=dash)
    f1.legend.location = "bottom_right"
    return row(f1, f2, sizing_mode="stretch_width")


def kl_stop_table():
    return [(name, E.seeds_metrics(cfg), np.nanmean(_stack(E.seeds_runs(cfg), "epochs_done", 1)))
            for name, cfg, _, _ in kl_stop_cfgs()]


# ---------------------------------------------------------------------------
# 图 7（工程实践）：看不看得见弯道
# ---------------------------------------------------------------------------
def fig_kappa():
    x = _steps()
    f = pp.make_figure("观测里有没有道路曲率（纵轴放大）", "环境步数", "评估回报", height=290, y_range=(170, 202))
    for name, env, color in (("PPO：观测含曲率 κ", None, C["primary"]),
                             ("PPO：观测不含曲率（只看误差）", E.NO_KAPPA, C["danger"])):
        runs = E.seeds_runs(E.BASE, env)
        pp.add_band(f, pp.band_data(x, _stack(runs, "eval_return")), color=color, legend_label=name)
    for val, name, dash, off in ((lqr_return(), "LQR + 前馈", "dashed", 4),
                                 (lqr_return(feedforward=False), "LQR 无前馈", "dotted", -16)):
        f.add_layout(Span(location=val, dimension="width", line_color=C["accent"], line_dash=dash, line_width=2))
        f.add_layout(Label(x=x[-1], y=val, text=f"{name} {val:.1f}", text_align="right", y_offset=off,
                           text_font_size="11px", text_color=C["accent"]))
    f.legend.location = "bottom_right"
    nk = E.run(E.BASE, E.SEEDS[0], E.NO_KAPPA)["traj"]
    ppo = E.run(E.BASE, E.SEEDS[0])["traj"]
    g1, g2, g3 = _traj_figs([("PPO 含 κ", ppo, C["primary"], "solid"),
                             ("PPO 不含 κ", nk, C["danger"], "solid"),
                             ("LQR 无前馈", lqr_traj(False), C["accent"], "dotted")])
    return column(f, row(g1, g2, sizing_mode="stretch_width"), g3, sizing_mode="stretch_width")


def kappa_table():
    return {"ppo": E.seeds_metrics(E.BASE), "ppo_nk": E.seeds_metrics(E.BASE, E.NO_KAPPA),
            "lqr": lqr_return(), "lqr_nf": lqr_return(feedforward=False)}
