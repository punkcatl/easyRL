"""13 课的交互图。算法在 rlcourse/algos/ddpg_td3*.py，训练任务清单在 experiments.py；这里只读结果 + 画图。"""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, Span, Whisker

import experiments as X
import rl_page as pp
from rlcourse.algos.ddpg_td3 import load_actor, make_env
from rlcourse.algos.ddpg_td3_env import LaneKeepParams, eval_roads, lqr_policy, rollout
from rlcourse.algos.ddpg_td3_theory import (A_GRID, SPIKE, ScalarLQ, overestimation_toy, smooth_noise,
                                            smoothed, soft_target_value, spiky_critic, true_q)
from rlcourse.common import cached

SLUG = X.SLUG
N_SEEDS = len(X.SEEDS)
ONOFF = ["关", "开"]
C_DDPG = pp.PALETTE[2]       # DDPG：红
C_TD3 = pp.COLORS["primary"]  # TD3：青
C_LQR = pp.COLORS["accent"]   # 经典基线：黄

#: Q − G 图的纵轴范围（前期价值还没学好时差值很大，截掉以便看清后期）
QG_RANGE = {"Pendulum-v1": (-20, 25), "LaneKeep": (-8, 2)}
RET_RANGE = {"Pendulum-v1": (-1700, 50), "LaneKeep": (0, 205)}


# ---------------------------------------------------------------------------
# 读训练结果的小工具
# ---------------------------------------------------------------------------
def runs(cfg):
    rs = X.results(cfg)
    steps = rs[0]["step"]
    ret = np.array([r["return"] for r in rs])
    gap = np.array([r["q_est"] - r["g_true"] for r in rs])
    return steps, ret, gap, rs


#: “学会了”的门槛：评估回报超过它的评估点才拿来算过估计（之前评论家还在追赶价值，Q − G 主要反映滞后）
LEARNED = {"Pendulum-v1": -200.0, "LaneKeep": 150.0}


def learned_gap(ret, gap, env_id):
    """每个 seed 在“已学会”的评估点上的平均 Q − G（一次都没学会则为 NaN）。"""
    out = []
    for r, g in zip(ret, gap):
        m = r >= LEARNED[env_id]
        out.append(float(g[m].mean()) if m.any() else np.nan)
    return np.array(out)


def gap_band(steps, ret, gap, env_id) -> dict:
    """只在“已学会”的评估点上画 Q − G：没学会的点记为 NaN，均值/范围在剩下的 seed 上算（全部没学会则断开）。"""
    g = np.where(ret >= LEARNED[env_id], gap, np.nan)
    ok = ~np.all(np.isnan(g), axis=0)
    mean, lo, hi = (np.full(len(steps), np.nan) for _ in range(3))
    mean[ok] = np.nanmean(g[:, ok], axis=0)
    lo[ok] = np.nanmin(g[:, ok], axis=0)
    hi[ok] = np.nanmax(g[:, ok], axis=0)
    return {"x": np.asarray(steps, float), "mean": mean, "lo": lo, "hi": hi}


def summary(cfg) -> dict:
    """每个 seed：后 1/4 训练期的平均评估回报、全程平均（≈学习曲线下面积）、学会后的平均 Q−G、学会后的最大回落。"""
    steps, ret, gap, rs = runs(cfg)
    n = ret.shape[1]
    return {"final": ret[:, -n // 4:].mean(axis=1), "auc": ret.mean(axis=1),
            "gap": learned_gap(ret, gap, cfg.env_id), "worst_drop": _worst_drop(ret), "gap_end": gap[:, -1]}


def _worst_drop(ret):
    """每个 seed 在"已经学会"之后（回报曾达到最终水平的 90% 以后）最大的一次回落。"""
    out = []
    for r in ret:
        lo, hi = r.min(), r[-4:].mean()
        thr = lo + 0.9 * (hi - lo)
        idx = np.argmax(r >= thr) if (r >= thr).any() else len(r) - 1
        peak = np.maximum.accumulate(r[idx:])
        out.append(float((peak - r[idx:]).max()))
    return np.array(out)


def fmt_pm(x, f="{:.0f}"):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return "—（没学会）"
    return f"{f.format(np.nanmean(x))}（{f.format(np.nanmin(x))} ~ {f.format(np.nanmax(x))}）"


def _ret_label(env_id):
    return "评估回报（贪心策略，4 条固定 episode 平均）"


# ---------------------------------------------------------------------------
# 理论小图 1：确定性策略梯度 = 真梯度（标量 LQ）
# ---------------------------------------------------------------------------
def fig_dpg_lq():
    ks_curve = np.linspace(0.0, 1.9, 191)

    def compute(k, gamma):
        m = ScalarLQ(gamma=gamma)
        ks = ks_curve[[m.stable(x) for x in ks_curve]]
        J = np.array([m.J(x) for x in ks])
        g = m.dJ_dpg(k)
        w = 0.25
        tx = np.array([k - w, k + w])
        k_star = m.optimal_k()
        return {
            "curve": {"k": ks, "J": J},
            "tan": {"k": tx, "J": m.J(k) + g * (tx - k)},
            "pt": {"k": [k], "J": [m.J(k)]},
            "opt": {"k": [k_star], "J": [m.J(k_star)]},
            "metrics": {"J(k)": f"{m.J(k):.3f}", "DPG 梯度（沿轨迹累加）": f"{g:+.4f}",
                        "有限差分 dJ/dk": f"{m.dJ_finite_diff(k):+.4f}", "最优增益 k*（Riccati）": f"{k_star:.3f}"},
        }

    grid = pp.ParamGrid([pp.Param("k", [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], "策略增益 k（a = −k s）", default=1.0),
                         pp.Param("gamma", [0.5, 0.9, 0.99], "折扣 γ", default=0.9)], compute)
    f = pp.make_figure("目标 J(k) 与 DPG 算出的切线", "策略增益 k", "J(k) = −P(k)·s0²（s0 = 1）", height=300,
                       x_range=(0, 1.9), y_range=(-8, 0))
    f.line("k", "J", source=grid.source("curve"), color=pp.COLORS["muted"], line_width=2.5, legend_label="J(k)")
    f.line("k", "J", source=grid.source("tan"), color=pp.COLORS["primary"], line_width=3,
           legend_label="DPG 梯度给出的切线")
    f.scatter("k", "J", source=grid.source("pt"), size=10, color=pp.COLORS["primary"])
    f.scatter("k", "J", source=grid.source("opt"), size=12, marker="star", color=C_LQR, legend_label="最优 k*")
    f.legend.location = "bottom_center"
    return grid.layout(f, ncols=2)


# ---------------------------------------------------------------------------
# 理论小图 2：演员 argmax 带噪声的评论家 → 过估计
# ---------------------------------------------------------------------------
SIGMAS = [0.05, 0.1, 0.2, 0.4, 0.8]


def toy_bias_table():
    return cached(SLUG, "toy_bias", lambda: {s: overestimation_toy(s, 4000, seed=7) for s in SIGMAS}, version=1)


def fig_overestimation_toy():
    tab = toy_bias_table()
    # 同一组误差形状，按 σ 缩放。seed 45 这一次抽样里 Q̂₂ 在 â 处恰好偏低，便于对照“独立评论家的误差与挑选无关”
    rng = np.random.default_rng(45)
    shape1, shape2 = smooth_noise(rng, 1.0, 1)[0], smooth_noise(rng, 1.0, 1)[0]
    q = true_q(A_GRID)

    def compute(sigma):
        q1, q2 = q + sigma * shape1, q + sigma * shape2
        i = int(np.argmax(q1))
        a_hat = A_GRID[i]
        r = tab[sigma]
        return {
            "curves": {"a": A_GRID, "q": q, "q1": q1, "q2": q2},
            "pick": {"a": [a_hat, a_hat, a_hat], "v": [q1[i], q2[i], q[i]],
                     "c": [C_DDPG, pp.PALETTE[3], C_LQR]},
            "vline": {"a": [a_hat, a_hat], "v": [-3, 1.5]},
            "now": {"s": [sigma] * 3, "b": [r["single"], r["double"], r["clipped"]],
                    "c": [C_DDPG, pp.PALETTE[3], C_TD3]},
            "metrics": {"同一个评论家打分 Q̂₁(â)−Q(â)": f"{r['single']:+.3f}",
                        "另一个评论家打分 Q̂₂(â)−Q(â)": f"{r['double']:+.3f}",
                        "两者取小 min−Q": f"{r['clipped']:+.3f}",
                        "挑错动作的损失 Q(a*)−Q(â)": f"{r['regret']:.3f}"},
        }

    grid = pp.ParamGrid([pp.Param("sigma", SIGMAS, "评论家误差标准差 σ", default=0.2)], compute)
    f = pp.make_figure("一次抽样：真实 Q 与两个带误差的评论家（固定一个状态 s）", "动作 a", "Q(s, a)", height=300,
                       x_range=(-1, 1), y_range=(-3.5, 1.6))
    src = grid.source("curves")
    f.line("a", "q", source=src, color=pp.COLORS["ref"], line_width=3, legend_label="真实 Q（最优 a* = 0.3）")
    f.line("a", "q1", source=src, color=C_DDPG, line_width=2, legend_label="评论家 Q̂₁（演员在它上面找最大）")
    f.line("a", "q2", source=src, color=pp.PALETTE[3], line_width=2, line_dash="dashed", legend_label="独立评论家 Q̂₂")
    f.line("a", "v", source=grid.source("vline"), color=pp.COLORS["muted"], line_dash="dotted", line_width=1.5)
    f.scatter("a", "v", source=grid.source("pick"), size=10, color="c")
    f.legend.location = "bottom_center"
    f.legend.label_text_font_size = "11px"

    s = np.array(SIGMAS)
    fb = pp.make_figure("4000 次抽样的平均偏差（给演员挑中的 â 打分）", "评论家误差标准差 σ", "平均偏差", height=300,
                        x_axis_type="log")
    for key, color, lab in (("single", C_DDPG, "同一个评论家（DDPG）"), ("double", pp.PALETTE[3], "独立评论家"),
                            ("clipped", C_TD3, "两者取小（TD3）")):
        y = [tab[x][key] for x in SIGMAS]
        fb.line(s, y, color=color, line_width=2.5, legend_label=lab)
        fb.scatter(s, y, color=color, size=6)
    fb.scatter("s", "b", source=grid.source("now"), size=13, color="c", line_color="#17202B")
    fb.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"], line_dash="dashed"))
    fb.legend.location = "top_left"
    from bokeh.models import FixedTicker
    fb.xaxis.ticker = FixedTicker(ticks=SIGMAS)
    fb.xaxis.minor_tick_line_color = None
    return grid.layout(row(f, fb, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 理论小图 3：目标策略平滑抹平假尖峰
# ---------------------------------------------------------------------------
def fig_smoothing_toy():
    raw = spiky_critic(A_GRID)

    def compute(sigma):
        clip = 2.5 * sigma
        sm = smoothed(spiky_critic, A_GRID, sigma, clip)
        tq = smoothed(true_q, A_GRID, sigma, clip)
        i = int(np.argmax(sm))
        return {
            "c": {"a": A_GRID, "raw": raw, "sm": sm, "tq": tq},
            "best": {"a": [A_GRID[i]], "v": [sm[i]]},
            "metrics": {"平滑后评论家的最优动作": f"{A_GRID[i]:+.2f}",
                        "真实最优动作": "+0.30",
                        "真实峰值被压低了": f"{abs(float(tq.max() - true_q(0.3))):.3f}"},
        }

    grid = pp.ParamGrid([pp.Param("sigma", [0.0, 0.02, 0.05, 0.1, 0.2, 0.3], "目标平滑噪声 σ（截断 c = 2.5σ）",
                                  default=0.1)], compute)
    f = pp.make_figure("评论家在 a = −0.6 附近有一个很窄的“假尖峰”", "动作 a", "Q(s, a)", height=300,
                       x_range=(-1, 1), y_range=(-3.5, 2.2))
    src = grid.source("c")
    f.line(A_GRID, true_q(A_GRID), color=pp.COLORS["ref"], line_width=2, line_dash="dashed", legend_label="真实 Q")
    f.line("a", "raw", source=src, color=C_DDPG, line_width=1.6, line_alpha=0.6, legend_label="评论家 Q̂（带尖峰）")
    f.line("a", "sm", source=src, color=C_TD3, line_width=3, legend_label="平滑后 E_ε[Q̂(a+ε)]")
    f.scatter("a", "v", source=grid.source("best"), size=13, marker="star", color=C_LQR, legend_label="平滑后的最优动作")
    f.legend.location = "bottom_center"
    return grid.layout(f, ncols=1)


def _link_ranges(select, names, fr, fg, env_ids):
    """切换环境下拉框时，回报图与 Q−G 图的纵轴范围跟着换。"""
    from bokeh.models import CustomJS

    select.js_on_change("value", CustomJS(
        args=dict(fg=fg, fr=fr, names=names, qg=[list(QG_RANGE[e]) for e in env_ids],
                  rr=[list(RET_RANGE[e]) for e in env_ids]),
        code="""
const i = names.indexOf(cb_obj.value);
fg.y_range.start = qg[i][0]; fg.y_range.end = qg[i][1];
fr.y_range.start = rr[i][0]; fr.y_range.end = rr[i][1];
"""))


# ---------------------------------------------------------------------------
# 实验 1：DDPG vs TD3（两个环境）
# ---------------------------------------------------------------------------
def lane_eval_table():
    """车道保持：最终策略在 20 条固定评估道路上的表现（每个 seed 一个策略）+ LQR 基线。"""
    def compute():
        p = LaneKeepParams()
        roads = eval_roads(20, seed=2024, p=p)
        out = {}
        methods = [("DDPG", X.ddpg("LaneKeep")), ("TD3（σ=0.2）", X.td3("LaneKeep")),
                   ("TD3（σ=0.05）", X.td3("LaneKeep", **X.SMALL_SMOOTH))]
        for name, cfg in methods:
            per_seed = []
            for r in X.results(cfg):
                pol = load_actor(r["actor"], 5, 1, 1.0, cfg.hidden)
                per_seed.append([_lane_metrics(rollout(pol, rd, ini, p), p) for rd, ini in roads])
            out[name] = np.array(per_seed)                    # (seed, road, 4)
        out["LQR"] = np.array([[_lane_metrics(rollout(lqr_policy(p), rd, ini, p), p) for rd, ini in roads]])
        return out

    return cached(SLUG, "lane_eval", compute, version=X.VERSION, n=N_SEEDS, seeds=X.SEEDS)


def _lane_metrics(out, p):
    """回报、是否出车道、|e_y| 均方根（cm）、转角变化率均方根（°/s）。"""
    rate = np.diff(out["delta"][1:]) / p.dt
    return [out["return"], float(out["offroad"]), 100 * np.sqrt(np.mean(out["ey"] ** 2)),
            np.degrees(np.sqrt(np.mean(rate ** 2))) if len(rate) else 0.0]


def fig_main():
    env_ids = list(X.BASE)

    def compute(env):
        env_id = env_ids[[X.ENV_NAMES[e] for e in env_ids].index(env)]
        out, met = {}, {}
        for name, cfg in (("ddpg", X.ddpg(env_id)), ("td3", X.td3(env_id))):
            steps, ret, gap, _ = runs(cfg)
            out[f"r_{name}"] = pp.band_data(steps, ret)
            out[f"g_{name}"] = gap_band(steps, ret, gap, env_id)
            s = summary(cfg)
            lab = "DDPG" if name == "ddpg" else "TD3"
            met[f"{lab} 后期回报"] = fmt_pm(s["final"])
            met[f"{lab} 学会后 Q−G"] = fmt_pm(s["gap"], "{:+.1f}")
        if env_id == "LaneKeep":
            lqr = lane_eval_table()["LQR"][0, :, 0].mean()
            out["base"] = {"x": [0, X.BASE[env_id].total_steps], "y": [lqr, lqr]}
            met["LQR 基线回报"] = f"{lqr:.0f}"
        else:
            out["base"] = {"x": [0.0], "y": [np.nan]}
        out["metrics"] = met
        return out

    names = [X.ENV_NAMES[e] for e in env_ids]
    grid = pp.ParamGrid([pp.Param("env", names, "环境", default=names[0])], compute)
    fr = pp.make_figure("学习曲线", "环境步数", _ret_label(None), height=300, y_range=RET_RANGE[env_ids[0]])
    pp.add_band(fr, grid.source("r_ddpg"), color=C_DDPG, legend_label="DDPG")
    pp.add_band(fr, grid.source("r_td3"), color=C_TD3, legend_label="TD3")
    fr.line("x", "y", source=grid.source("base"), color=C_LQR, line_width=2, line_dash="dashed",
            legend_label="LQR（车道保持）")
    fr.legend.location = "bottom_right"
    fg = pp.make_figure("过估计：学会后评论家的 Q 减去实际折扣回报 G", "环境步数", "Q(s, μ(s)) − G（越接近 0 越准）",
                        height=300, y_range=QG_RANGE[env_ids[0]])
    pp.add_band(fg, grid.source("g_ddpg"), color=C_DDPG, legend_label="DDPG")
    pp.add_band(fg, grid.source("g_td3"), color=C_TD3, legend_label="TD3")
    fg.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"], line_dash="dashed"))
    fg.legend.location = "top_right"
    _link_ranges(grid.widgets[0], names, fr, fg, env_ids)
    return grid.layout(row(fr, fg, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 实验 2：三个技巧的消融（开关）
# ---------------------------------------------------------------------------
def combo_label(t, d, s):
    on = [n for n, f in (("双Q", t), ("延迟", d), ("平滑", s)) if f]
    return "TD3" if len(on) == 3 else ("DDPG" if not on else "+".join(on))


def fig_ablation():
    env_ids = list(X.BASE)
    names = [X.ENV_NAMES[e] for e in env_ids]

    def compute(env, twin, delay, smooth):
        env_id = env_ids[names.index(env)]
        t, d, s = twin == "开", delay == "开", smooth == "开"
        cfg = X.cfg_of(env_id, t, d, s)
        steps, ret, gap, _ = runs(cfg)
        _, r_dd, g_dd, _ = runs(X.ddpg(env_id))
        _, r_td, g_td, _ = runs(X.td3(env_id))
        sm = summary(cfg)
        lo_q, hi_q = QG_RANGE[env_id]
        return {
            "r": pp.band_data(steps, ret), "g": gap_band(steps, ret, gap, env_id),
            "ref": {"x": steps, "dd": r_dd.mean(0), "td": r_td.mean(0),
                    "gdd": gap_band(steps, r_dd, g_dd, env_id)["mean"], "gtd": gap_band(steps, r_td, g_td, env_id)["mean"]},
            "metrics": {"组合": combo_label(t, d, s), "后期回报": fmt_pm(sm["final"]),
                        "全程平均回报": fmt_pm(sm["auc"]), "学会后 Q−G": fmt_pm(sm["gap"], "{:+.1f}")},
        }

    grid = pp.ParamGrid([pp.Param("env", names, "环境", default=names[0]),
                         pp.Param("twin", ONOFF, "技巧 1：双 Q 取小", default="关"),
                         pp.Param("delay", ONOFF, "技巧 2：延迟策略更新（d = 2）", default="关"),
                         pp.Param("smooth", ONOFF, "技巧 3：目标策略平滑", default="关")], compute)
    fr = pp.make_figure("学习曲线（细虚线：DDPG 与 TD3 的均值，作参照）", "环境步数", _ret_label(None), height=300,
                        y_range=RET_RANGE["Pendulum-v1"])
    ref = grid.source("ref")
    fr.line("x", "dd", source=ref, color=C_DDPG, line_dash="dashed", line_width=1.3, legend_label="DDPG")
    fr.line("x", "td", source=ref, color=C_TD3, line_dash="dashed", line_width=1.3, legend_label="TD3")
    pp.add_band(fr, grid.source("r"), color=pp.PALETTE[3], legend_label="当前组合")
    fr.legend.location = "bottom_right"
    fg = pp.make_figure("学会后的 Q − G（过估计）", "环境步数", "Q(s, μ(s)) − G", height=300, y_range=QG_RANGE["Pendulum-v1"])
    fg.line("x", "gdd", source=ref, color=C_DDPG, line_dash="dashed", line_width=1.3)
    fg.line("x", "gtd", source=ref, color=C_TD3, line_dash="dashed", line_width=1.3)
    pp.add_band(fg, grid.source("g"), color=pp.PALETTE[3])
    fg.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"], line_dash="dashed"))
    _link_ranges(grid.widgets[0], names, fr, fg, env_ids)
    return grid.layout(row(fr, fg, sizing_mode="stretch_width"), ncols=4)


def ablation_table(env_id):
    """8 种组合的摘要（每项 = 各 seed 的数组）。"""
    return {combo_label(*c): summary(X.cfg_of(env_id, *c)) for c in X.COMBOS}


def fig_ablation_bars():
    figs = []
    order = [(False, False, False), (True, False, False), (False, True, False), (False, False, True),
             (True, True, False), (True, False, True), (False, True, True), (True, True, True)]
    labels = [combo_label(*c) for c in order]
    for env_id, field, title, xl in (("Pendulum-v1", "gap", "倒立摆：学会后的 Q − G", "Q − G"),
                                     ("Pendulum-v1", "auc", "倒立摆：全程平均回报（学得快不快）", "回报"),
                                     ("LaneKeep", "final", "车道保持：后期回报", "回报")):
        tab = ablation_table(env_id)
        m = [np.nanmean(tab[l][field]) for l in labels]
        lo = [np.nanmin(tab[l][field]) for l in labels]
        hi = [np.nanmax(tab[l][field]) for l in labels]
        colors = [C_DDPG if l == "DDPG" else C_TD3 if l == "TD3" else pp.PALETTE[3] for l in labels]
        src = ColumnDataSource(data=dict(y=labels[::-1], m=m[::-1], lo=lo[::-1], hi=hi[::-1], c=colors[::-1]))
        f = pp.make_figure(title, xl, "", height=290, y_range=FactorRange(*labels[::-1]), tools="save")
        f.hbar(y="y", right="m", height=0.6, source=src, color="c", alpha=0.85)
        f.add_layout(Whisker(source=src, base="y", lower="lo", upper="hi", dimension="width",
                             line_color="#3A4554"))
        if field == "gap":
            f.add_layout(Span(location=0, dimension="height", line_color=pp.COLORS["muted"]))
        if env_id == "LaneKeep":
            f.x_range.start = 100
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 实验 3：探索噪声 × 软更新 τ（倒立摆）
# ---------------------------------------------------------------------------
def fig_noise_tau():
    def compute(algo, noise, tau):
        mk = X.ddpg if algo == "DDPG" else X.td3
        cfg = mk("Pendulum-v1", expl_noise=noise, tau=tau)
        steps, ret, gap, _ = runs(cfg)
        sm = summary(cfg)
        return {"r": pp.band_data(steps, ret), "g": gap_band(steps, ret, gap, "Pendulum-v1"),
                "metrics": {"后期回报": fmt_pm(sm["final"]), "全程平均回报": fmt_pm(sm["auc"]),
                            "学会后 Q−G": fmt_pm(sm["gap"], "{:+.1f}"),
                            "学会后最大回落": fmt_pm(sm["worst_drop"])}}

    grid = pp.ParamGrid([pp.Param("algo", ["DDPG", "TD3"], "算法", default="DDPG"),
                         pp.Param("noise", X.NOISES, "探索噪声 σ（相对最大动作）", default=0.1),
                         pp.Param("tau", X.TAUS, "软更新系数 τ", default=0.005)], compute)
    fr = pp.make_figure("倒立摆学习曲线", "环境步数", _ret_label(None), height=300, y_range=(-1700, 50))
    # 曲线代表"当前所选算法"，用中性的蓝色（同实验 2 的"当前组合"）；本课红 = DDPG、青 = TD3，固定用其中一种会误导
    pp.add_band(fr, grid.source("r"), color=pp.PALETTE[3])
    # 纵轴自动缩放：各组合的 Q − G 从 ±10 到 −300 以上都有（如 DDPG τ = 0.05 升到 +97、σ = 0.5 τ = 1 约 −300），
    # 固定范围会把曲线整段画到图外；加一个透明点让 0 线始终在图内
    fg = pp.make_figure("学会后的 Q − G（只画评估回报 ≥ −200 的点）", "环境步数", "Q(s, μ(s)) − G", height=300,
                        x_range=(0, 10_000))
    pp.add_band(fg, grid.source("g"), color=pp.PALETTE[3])
    fg.scatter([5000], [0], alpha=0)
    fg.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"], line_dash="dashed"))
    return grid.layout(row(fr, fg, sizing_mode="stretch_width"), ncols=3)


# ---------------------------------------------------------------------------
# 实验 4：车道保持回放（DDPG / TD3 / LQR）
# ---------------------------------------------------------------------------
def fig_lane_rollout():
    p = LaneKeepParams()
    roads = eval_roads(3, seed=77, p=p)
    methods = {"DDPG": X.ddpg("LaneKeep"), "TD3（σ=0.2）": X.td3("LaneKeep"),
               "TD3（σ=0.05）": X.td3("LaneKeep", **X.SMALL_SMOOTH), "LQR": None}
    lqr = lqr_policy(p)

    def compute(method, road):
        rd, ini = roads[int(road[-1]) - 1]
        cfg = methods[method]
        if cfg is None:
            pol = lqr
        else:
            pol = load_actor(X.results(cfg)[0]["actor"], 5, 1, 1.0, cfg.hidden)
        o = rollout(pol, rd, ini, p)
        o_lqr = rollout(lqr, rd, ini, p)
        m = _lane_metrics(o, p)
        return {"tr": {"t": o["t"], "ey": 100 * o["ey"], "d": np.degrees(o["delta"]),
                       "k": 1000 * o["kappa"]},
                "lqr": {"t": o_lqr["t"], "ey": 100 * o_lqr["ey"], "d": np.degrees(o_lqr["delta"])},
                "metrics": {"回报（满分 200）": f"{m[0]:.1f}", "横向误差 RMS": f"{m[2]:.1f} cm",
                            "转角变化率 RMS": f"{m[3]:.2f} °/s", "出车道": "是" if m[1] else "否"}}

    grid = pp.ParamGrid([pp.Param("method", list(methods), "控制器", widget="select"),
                         pp.Param("road", ["道路 1", "道路 2", "道路 3"], "评估道路", default="道路 1")], compute)
    fe = pp.make_figure("横向误差 e_y", "时间 (s)", "e_y (cm)", height=240)
    fe.line("t", "ey", source=grid.source("lqr"), color=C_LQR, line_dash="dashed", line_width=1.6, legend_label="LQR")
    fe.line("t", "ey", source=grid.source("tr"), color=C_TD3, line_width=2.2, legend_label="所选控制器")
    fe.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["muted"]))
    fe.legend.location = "top_right"
    fd = pp.make_figure("前轮转角 δ 与道路曲率", "时间 (s)", "δ (°)；κ (×10⁻³ /m)", height=240)
    fd.line("t", "k", source=grid.source("tr"), color=pp.COLORS["muted"], line_width=1.5, legend_label="曲率 κ ×1000")
    fd.line("t", "d", source=grid.source("lqr"), color=C_LQR, line_dash="dashed", line_width=1.6, legend_label="LQR 转角")
    fd.line("t", "d", source=grid.source("tr"), color=C_TD3, line_width=2.2, legend_label="所选控制器转角")
    fd.legend.location = "top_right"
    return grid.layout(row(fe, fd, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 调参：软更新让价值传播变慢（车道保持 γ = 0.99）
# ---------------------------------------------------------------------------
def fig_tau_propagation():
    f = pp.make_figure("车道保持 γ = 0.99：评论家的 Q 涨得多快", "环境步数", "Q(s, μ(s)) 或 G", height=300)
    out = {}
    for name, cfg, color, period in (("DDPG", X.ddpg("LaneKeep", gamma=0.99), C_DDPG, 1),
                                     ("TD3", X.td3("LaneKeep", gamma=0.99), C_TD3, 2)):
        steps, _, _, rs = runs(cfg)
        q = np.array([r["q_est"] for r in rs])
        g = np.array([r["g_true"] for r in rs])
        pp.add_band(f, pp.band_data(steps, q), color=color, legend_label=f"{name}：评论家 Q")
        f.line(steps, g.mean(0), color=color, line_dash="dotted", line_width=1.6, legend_label=f"{name}：实际 G")
        out[name] = (steps, q, g)
    n = X.BASE["LaneKeep"].total_steps - X.BASE["LaneKeep"].start_steps
    rbar = 0.97
    th = soft_target_value(rbar, 0.99, 0.005, n)
    xs = np.arange(n + 1) + X.BASE["LaneKeep"].start_steps
    f.line(xs[::50], th[::50], color=pp.COLORS["ref"], line_width=2.5, line_dash="dashed",
           legend_label="理论：Q' 每步只追 τ(1−γ)（r ≈ 0.97）")
    f.legend.location = "top_left"
    f.legend.label_text_font_size = "11px"
    return f, out


def fig_lane_smoothing():
    f = pp.make_figure("车道保持：目标平滑噪声的大小", "环境步数", _ret_label(None), height=300, y_range=(0, 205))
    for name, cfg, color in (("DDPG", X.ddpg("LaneKeep"), C_DDPG),
                             ("DDPG + 平滑（σ=0.2）", X.cfg_of("LaneKeep", False, False, True), pp.PALETTE[5]),
                             ("TD3（σ=0.2，默认）", X.td3("LaneKeep"), pp.PALETTE[3]),
                             ("TD3（σ=0.05）", X.td3("LaneKeep", **X.SMALL_SMOOTH), C_TD3)):
        steps, ret, _, _ = runs(cfg)
        pp.add_band(f, pp.band_data(steps, ret), color=color, legend_label=name)
    lqr = lane_eval_table()["LQR"][0, :, 0].mean()
    f.add_layout(Span(location=lqr, dimension="width", line_color=C_LQR, line_dash="dashed", line_width=2))
    f.legend.location = "bottom_right"
    return f


# ---------------------------------------------------------------------------
# 正文里引用的数字
# ---------------------------------------------------------------------------
def key_numbers() -> dict:
    N = {}
    for env_id, tag in (("Pendulum-v1", "p"), ("LaneKeep", "l")):
        for c in X.COMBOS:
            N[(tag, combo_label(*c))] = summary(X.cfg_of(env_id, *c))
    N[("l", "TD3s")] = summary(X.td3("LaneKeep", **X.SMALL_SMOOTH))
    for noise in X.NOISES:
        for tau in X.TAUS:
            N[("grid", "DDPG", noise, tau)] = summary(X.ddpg("Pendulum-v1", expl_noise=noise, tau=tau))
            N[("grid", "TD3", noise, tau)] = summary(X.td3("Pendulum-v1", expl_noise=noise, tau=tau))
    tab = lane_eval_table()
    N["lane_eval"] = {k: v.reshape(-1, 4).mean(axis=0) for k, v in tab.items()}
    N["lane_eval_seed"] = {k: v[:, :, 0].mean(axis=1) for k, v in tab.items()}
    N["toy"] = toy_bias_table()
    return N
