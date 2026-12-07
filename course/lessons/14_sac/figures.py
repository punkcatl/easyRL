"""第 14 课的交互图与页面数字。训练全部在 experiments.py（带缓存），这里只读结果 + 画图。"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Legend, Span

import experiments as E
import rl_page as pp
from rlcourse.algos.sac import (EVAL_SEED, boltzmann_policy, load_actor, make_env, soft_value_iteration,
                                squashed_gaussian_logp_np)
from rlcourse.algos.sac_baselines import load_td3_actor
from rlcourse.common import cached
from rlcourse.envs import GridWorld

SLUG = E.SLUG
C = pp.COLORS
ALGO_COLOR = {"SAC": C["primary"], "TD3": pp.PALETTE[5], "PPO": pp.PALETTE[3]}
THRESH = {"Pendulum-v1": -200.0, "LaneKeep": 180.0}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _stack(runs, key):
    n = min(len(r[key]) for r in runs)
    return np.array([r[key][:n] for r in runs])


def add_band(fig, source, **kw):
    """pp.add_band + 两条透明的 lo / hi 线：bokeh 的自动坐标范围不看 Band 注释层，
    不加这两条线时 seed 范围带会被坐标轴截掉（只按均值线定范围）。"""
    if isinstance(source, dict):
        source = ColumnDataSource(data=source)
    out = pp.add_band(fig, source, **kw)
    for col in ("lo", "hi"):
        fig.line("x", col, source=source, line_alpha=0.0)
    return out


def first_reach(steps, curve, thr):
    """评估回报第一次达到阈值 thr 的环境步数（没达到返回 nan）。"""
    idx = np.flatnonzero(np.asarray(curve) >= thr)
    return float(steps[idx[0]]) if len(idx) else float("nan")


def reach_text(steps, runs, thr):
    vals = [first_reach(steps, r, thr) for r in runs]
    ok = [v for v in vals if not math.isnan(v)]
    if not ok:
        return "未达到", vals
    s = f"{np.mean(ok):,.0f}"
    if len(ok) < len(vals):
        s += f"（{len(ok)}/{len(vals)} 个 seed）"
    return s, vals


# ---------------------------------------------------------------------------
# 图 1：一维"绕障"玩具——玻尔兹曼策略 π ∝ exp(Q/α)
# ---------------------------------------------------------------------------
TOY_A = np.linspace(-1, 1, 401)
TOY_DA = TOY_A[1] - TOY_A[0]
TOY_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def toy_q(a):
    """方向盘归一化转角 a：向左绕（a≈−0.5）略好，向右绕（a≈+0.5）也行，正中间撞上障碍。"""
    return 1.0 * np.exp(-((a + 0.5) / 0.18) ** 2) + 0.8 * np.exp(-((a - 0.5) / 0.18) ** 2)


def toy_stats(alpha):
    q = toy_q(TOY_A)
    pi, v, h = boltzmann_policy(q, alpha, TOY_DA)
    return {"pi": pi, "V": v, "H": h, "EQ": float(np.sum(pi * q) * TOY_DA),
            "p_left": float(np.sum(pi[TOY_A < 0]) * TOY_DA)}


def fig_boltzmann():
    q = toy_q(TOY_A)

    def compute(alpha):
        st = toy_stats(alpha)
        return {"pi": {"x": TOY_A, "y": st["pi"]},
                "v": {"x": [-1, 1], "y": [st["V"], st["V"]]},
                "metrics": {"向左绕的概率": f"{st['p_left'] * 100:.0f}%", "策略熵 H": f"{st['H']:.2f}",
                            "平均 Q：E_π[Q]": f"{st['EQ']:.3f}", "E_π[Q] + αH": f"{st['EQ'] + alpha * st['H']:.3f}",
                            "软价值 V = α log∫exp(Q/α)": f"{st['V']:.3f}"}}

    grid = pp.ParamGrid([pp.Param("alpha", TOY_ALPHAS, "温度 α", default=0.1)], compute)
    f1 = pp.make_figure("动作价值 Q(a)（障碍在正前方）", "归一化转角 a（负 = 向左）", "Q(a)", height=270,
                        y_range=(-0.05, 2.5))
    f1.line(TOY_A, q, color=C["accent"], line_width=2.5, legend_label="Q(a)")
    f1.line("x", "y", source=grid.source("v"), color=C["primary"], line_dash="dashed", line_width=2,
            legend_label="软价值 V")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("最大熵策略 π(a) = exp((Q(a) − V)/α)", "归一化转角 a（负 = 向左）", "概率密度",
                        height=270)
    f2.varea(x="x", y1=0, y2="y", source=grid.source("pi"), fill_color=C["primary"], fill_alpha=0.25)
    f2.line("x", "y", source=grid.source("pi"), color=C["primary"], line_width=2)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 2：tanh 压缩与对数概率修正
# ---------------------------------------------------------------------------
TANH_MU = [-1.0, 0.0, 0.5, 1.0, 2.0]
TANH_STD = [0.3, 0.6, 1.0, 1.5, 2.5]


def tanh_stats(mu, std, n=200_000, seed=0):
    a = np.tanh(np.linspace(-3.5, 3.5, 281))      # 在 u 上均匀取点：端点附近更密，正好是密度变化最快的地方
    good = np.exp(squashed_gaussian_logp_np(a, mu, std))
    naive = np.exp(-0.5 * ((np.arctanh(a) - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    rng = np.random.default_rng(seed)
    s = np.tanh(mu + std * rng.normal(size=n))
    return a, good, naive, s


def tanh_integrals(mu, std):
    """两种"密度"在 (−1, 1) 上的积分。换元 a = tanh(u)、da = (1 − tanh²u) du 后在 u 上积分（避开端点奇异）。"""
    u = np.linspace(mu - 10 * std, mu + 10 * std, 40_001)
    n_u = np.exp(-0.5 * ((u - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    jac = 1 - np.tanh(u) ** 2
    good = np.trapz(n_u, u)                 # 修正后的密度 × da = N(u) du
    naive = np.trapz(n_u * jac, u)          # 不修正：N(u) × da = N(u)(1 − tanh²u) du
    return float(good), float(naive)


def fig_tanh():
    edges = np.linspace(-1, 1, 41)

    def compute(mu, std):
        a, good, naive, s = tanh_stats(mu, std)
        i_good, i_naive = tanh_integrals(mu, std)
        hist, _ = np.histogram(s, bins=edges, density=True)
        return {"hist": {"left": edges[:-1], "right": edges[1:], "top": hist},
                "good": {"x": a, "y": np.minimum(good, 50)},
                "naive": {"x": a, "y": np.minimum(naive, 50)},
                "metrics": {"修正后密度的积分": f"{i_good:.3f}",
                            "不修正的积分": f"{i_naive:.3f}",
                            "|a| > 0.99 的样本比例": f"{np.mean(np.abs(s) > 0.99) * 100:.1f}%"}}

    grid = pp.ParamGrid([pp.Param("mu", TANH_MU, "高斯均值 μ（压缩前）", default=0.5),
                         pp.Param("std", TANH_STD, "高斯标准差 σ（压缩前）", default=1.0)], compute)
    f = pp.make_figure("a = tanh(u)，u ~ N(μ, σ²)：样本直方图 vs 两种密度公式", "压缩后的动作 a",
                       "概率密度", height=320, y_range=(0, 4))
    f.quad(left="left", right="right", top="top", bottom=0, source=grid.source("hist"),
           fill_color=C["muted"], fill_alpha=0.35, line_color="white", legend_label="20 万个样本的直方图")
    f.line("x", "y", source=grid.source("good"), color=C["primary"], line_width=2.5,
           legend_label="修正后：N(u) / (1 − tanh²u)")
    f.line("x", "y", source=grid.source("naive"), color=C["danger"], line_width=2, line_dash="dashed",
           legend_label="不修正：直接用 N(u)")
    f.legend.location = "top_center"
    return grid.layout(f, ncols=2)


# ---------------------------------------------------------------------------
# 图 3：表格软值迭代——α → 0 退化成普通值迭代
# ---------------------------------------------------------------------------
SOFT_VI_ALPHAS = np.geomspace(0.01, 1.0, 31)


def soft_vi_data(gamma=0.9, slip=0.1):
    env = GridWorld("basic4x4", slip=slip)
    T, R = env.matrices()
    term = env.terminal | env.wall
    V_hard, Q_hard, _, it_hard = soft_value_iteration(T, R, gamma, 0.0, term)
    vs, hs, its = [], [], []
    for al in SOFT_VI_ALPHAS:
        V, Q, pi, it = soft_value_iteration(T, R, gamma, al, term)
        p = pi[env.start]
        vs.append(V[env.start])
        hs.append(float(-(p * np.log(p)).sum()))
        its.append(it)
    return {"alphas": SOFT_VI_ALPHAS, "V": np.array(vs), "H": np.array(hs), "V_hard": float(V_hard[env.start]),
            "iters": np.array(its), "it_hard": it_hard, "Q_hard_start": Q_hard[env.start]}


def fig_soft_vi():
    d = soft_vi_data()
    f1 = pp.make_figure("起点的软价值 V_soft(S) 随温度 α", "温度 α（对数轴）", "V(S)", height=280,
                        x_axis_type="log")
    f1.line(d["alphas"], d["V"], color=C["primary"], line_width=2.5, legend_label="软值迭代")
    f1.scatter(d["alphas"], d["V"], color=C["primary"], size=4)
    f1.line(d["alphas"], np.full(len(d["alphas"]), d["V_hard"]), color=C["accent"], line_dash="dashed",
            line_width=2, legend_label="普通值迭代 V*(S)")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("起点处软最优策略的熵", "温度 α（对数轴）", "H(π(·|S))（nat）", height=280,
                        x_axis_type="log", y_range=(0, 1.5))
    f2.line(d["alphas"], d["H"], color=C["primary"], line_width=2.5)
    f2.add_layout(Span(location=math.log(4), dimension="width", line_color=C["muted"], line_dash="dotted",
                       line_width=2))
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 4（主实验）：温度设置 × 学习率（Pendulum，3 seed）
# ---------------------------------------------------------------------------
def grid_runs(alpha_label, lr):
    return [E.run_sac(E.grid_cfg(alpha_label, lr), s) for s in E.SEEDS]


def grid_summary(alpha_label, lr):
    runs = grid_runs(alpha_label, lr)
    ret = _stack(runs, "return")
    steps = runs[0]["step"]
    reach, _ = reach_text(steps, ret, THRESH["Pendulum-v1"])
    return {"final": float(ret[:, -2:].mean()), "reach": reach, "alpha": float(_stack(runs, "alpha")[:, -1].mean()),
            "entropy": float(_stack(runs, "entropy")[:, -1].mean()), "ret": ret, "steps": steps, "runs": runs}


def fig_alpha_grid():
    def compute(alpha_setting, lr):
        sm = grid_summary(alpha_setting, lr)
        runs = sm["runs"]
        dstep = runs[0]["diag_step"]
        _, mode, _, h = next(o for o in E.ALPHA_OPTS if o[0] == alpha_setting)
        h_line = {"x": [dstep[0], dstep[-1]], "y": [h, h]} if mode == "auto" else {"x": [], "y": []}
        return {
            "ret": pp.band_data(sm["steps"], sm["ret"]),
            "alpha": pp.band_data(dstep, _stack(runs, "alpha")),
            "ent": pp.band_data(dstep, _stack(runs, "entropy")),
            "h": h_line,
            "metrics": {"最后 1000 步评估回报": f"{sm['final']:.0f}", "首次达到 −200 的步数": sm["reach"],
                        "最终 α": f"{sm['alpha']:.3g}", "最终策略熵": f"{sm['entropy']:.2f}"},
        }

    grid = pp.ParamGrid([
        pp.Param("alpha_setting", [o[0] for o in E.ALPHA_OPTS], "温度设置", default=E.DEFAULT_ALPHA),
        pp.Param("lr", E.LRS, "学习率（演员、评论家、α 共用）", fmt="{:.0e}", default=E.DEFAULT_LR),
    ], compute)
    f1 = pp.make_figure("评估回报（确定性策略，5 个固定 episode 的平均）", "环境步数", "每 episode 回报",
                        height=300, y_range=(-1800, 50))
    f1.add_layout(Span(location=-200, dimension="width", line_color=C["accent"], line_dash="dashed", line_width=1.5))
    add_band(f1, grid.source("ret"), legend_label="SAC（带：3 个 seed 的最小~最大）")
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("温度 α（对数轴）", "环境步数", "α", height=260, y_axis_type="log",
                        y_range=(0.003, 3))
    add_band(f2, grid.source("alpha"), color=pp.PALETTE[1])
    f3 = pp.make_figure("策略熵 −E[log π]（归一化动作空间）", "环境步数", "熵（nat）", height=260,
                        y_range=(-3.5, 1.0))
    add_band(f3, grid.source("ent"), color=pp.PALETTE[4], legend_label="策略熵")
    f3.line("x", "y", source=grid.source("h"), color=C["accent"], line_dash="dashed", line_width=2,
            legend_label="目标熵 H̄")
    f3.legend.location = "bottom_right"
    return grid.layout(f1, row(f2, f3, sizing_mode="stretch_width"), ncols=2)


def grid_table():
    """{(温度设置, lr): summary}，给正文引用。"""
    return {(o[0], lr): grid_summary(o[0], lr) for o in E.ALPHA_OPTS for lr in E.LRS}


# ---------------------------------------------------------------------------
# 图 5：SAC vs TD3 vs PPO 的样本效率
# ---------------------------------------------------------------------------
def compare_runs(env_id):
    sac = [E.run_sac(E.cmp_sac_cfg(env_id), s, True) for s in E.SEEDS]
    td3 = [E.run_td3(E.cmp_td3_cfg(env_id), s, True) for s in E.SEEDS]
    ppo = [E.run_ppo(E.cmp_ppo_cfg(env_id), s) for s in E.SEEDS]
    return {"SAC": sac, "TD3": td3, "PPO": ppo}


def lqr_return(n_episodes=5):
    from rlcourse.algos.ddpg_td3_env import lqr_policy

    def compute():
        from rlcourse.algos.sac import evaluate_policy
        return evaluate_policy(lqr_policy(), "LaneKeep", n_episodes)

    return cached(SLUG, "lqr", compute, version=E.VERSION, n=n_episodes, env=E.env_signature("LaneKeep"))


def compare_summary():
    out = {}
    for env_id in E.ENVS:
        runs = compare_runs(env_id)
        d = {}
        for algo, rs in runs.items():
            ret = _stack(rs, "return")
            steps = rs[0]["step"][:ret.shape[1]]
            reach, vals = reach_text(steps, ret, THRESH[env_id])
            d[algo] = {"steps": steps, "ret": ret, "reach": reach, "reach_vals": vals,
                       "final": float(ret[:, -2:].mean()),
                       "secs": float(np.mean([r["seconds"] for r in rs]))}
        out[env_id] = d
    return out


def fig_compare():
    summ = compare_summary()
    lqr = lqr_return()

    def compute(env):
        env_id = next(k for k, v in E.ENVS.items() if v == env)
        d = summ[env_id]
        res = {a: pp.band_data(d[a]["steps"], d[a]["ret"]) for a in ("SAC", "TD3", "PPO")}
        x0 = min(d[a]["steps"][0] for a in ("SAC", "TD3", "PPO"))   # 对数轴：起点不能取 0（log 0 画不出来）
        res["thr"] = {"x": [x0, d["PPO"]["steps"][-1]], "y": [THRESH[env_id]] * 2}
        res["lqr"] = ({"x": [x0, d["PPO"]["steps"][-1]], "y": [lqr, lqr]} if env_id == "LaneKeep"
                      else {"x": [], "y": []})
        res["metrics"] = {f"{a} 首次达到 {THRESH[env_id]:g} 的步数": d[a]["reach"] for a in ("SAC", "TD3", "PPO")}
        return res

    grid = pp.ParamGrid([pp.Param("env", list(E.ENVS.values()), "环境", default=E.ENVS["Pendulum-v1"])], compute)
    f = pp.make_figure("评估回报 vs 环境步数（3 个 seed，线 = 均值，带 = 最小~最大）", "环境步数（对数轴）",
                       "评估回报（确定性策略）", height=360, x_axis_type="log")
    items = []
    for a in ("SAC", "TD3", "PPO"):
        line, _ = add_band(f, grid.source(a), color=ALGO_COLOR[a])
        items.append((a, [line]))
    r_thr = f.line("x", "y", source=grid.source("thr"), color=C["muted"], line_dash="dashed", line_width=1.5)
    r_lqr = f.line("x", "y", source=grid.source("lqr"), color=C["accent"], line_dash="dotdash", line_width=2.5)
    items += [("阈值", [r_thr]), ("LQR + 曲率前馈（仅车道保持）", [r_lqr])]
    f.add_layout(Legend(items=items, location="top_left"))
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 6：反面教材（忘了 tanh 修正的 SAC；噪声太大的 PPO）
# ---------------------------------------------------------------------------
def failure_data():
    good = [E.run_sac(E.cmp_sac_cfg("LaneKeep"), s, True) for s in E.SEEDS]
    bad = [E.run_sac(E.NOCORR_CFG, s) for s in E.SEEDS]
    ppo_ok = [E.run_ppo(E.cmp_ppo_cfg("LaneKeep"), s) for s in E.SEEDS]
    ppo_bad = [E.run_ppo(E.PPOFAIL_CFG, s) for s in E.SEEDS]
    return good, bad, ppo_ok, ppo_bad


def failure_summary():
    good, bad, ppo_ok, ppo_bad = failure_data()
    return {
        "good_ret": float(_stack(good, "return")[:, -2:].mean()), "bad_ret": float(_stack(bad, "return")[:, -2:].mean()),
        "good_sat": float(_stack(good, "sat")[:, -4:].mean()), "bad_sat": float(_stack(bad, "sat")[:, -4:].mean()),
        "good_ent": float(_stack(good, "entropy")[:, -1].mean()), "bad_ent": float(_stack(bad, "entropy")[:, -1].mean()),
        # 与对比表一致：最终回报 = 最后两次评估的平均
        "ppo_ok": float(_stack(ppo_ok, "return")[:, -2:].mean()), "ppo_bad": float(_stack(ppo_bad, "return")[:, -2:].mean()),
        "ppo_bad_peak": float(_stack(ppo_bad, "return").mean(axis=0).max()),
        "ppo_bad_peak_step": _peak_step(ppo_bad),
        # 截断诊断：|μ(s)| > 1 的状态比例（回报峰值那一轮 / 最后两轮），以及采样动作被截断的比例
        "ppo_bad_mclip_peak": float(_ppo_diag_at(ppo_bad, "mclip", _peak_step(ppo_bad))),
        "ppo_bad_mclip_end": float(_stack(ppo_bad, "mclip")[:, -2:].mean()),
        "ppo_bad_clip0": float(_stack(ppo_bad, "clip")[:, 0].mean()),
        "ppo_bad_clip_end": float(_stack(ppo_bad, "clip")[:, -2:].mean()),
        "ppo_ok_mclip_end": float(_stack(ppo_ok, "mclip")[:, -2:].mean()),
        "ppo_ok_clip_end": float(_stack(ppo_ok, "clip")[:, -2:].mean()),
    }


def _peak_step(runs):
    """3 个 seed 平均评估回报最高的那次评估的环境步数。"""
    ret = _stack(runs, "return").mean(axis=0)
    return float(runs[0]["step"][int(np.argmax(ret))])


def _ppo_diag_at(runs, key, step):
    """在 step 之前最近的一轮采样里，诊断量 key 的 3 个 seed 平均。"""
    ds = runs[0]["diag_step"]
    i = max(int(np.searchsorted(ds, step, side="right")) - 1, 0)
    return _stack(runs, key)[:, i].mean()


def fig_failures():
    good, bad, ppo_ok, ppo_bad = failure_data()
    f1 = pp.make_figure("SAC 在车道保持上：有无 tanh 修正（评估回报）", "环境步数", "评估回报", height=280,
                        y_range=(-5, 210))
    add_band(f1, pp.band_data(good[0]["step"], _stack(good, "return")), legend_label="正确的 log π")
    add_band(f1, pp.band_data(bad[0]["step"], _stack(bad, "return")), color=C["danger"],
                legend_label="忘了修正项")
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("演员采样动作 |a| > 0.99 的比例（贴边 = bang-bang）", "环境步数", "比例", height=280,
                        y_range=(-0.02, 1.02))
    add_band(f2, pp.band_data(good[0]["diag_step"], _stack(good, "sat")))
    add_band(f2, pp.band_data(bad[0]["diag_step"], _stack(bad, "sat")), color=C["danger"])
    f3 = pp.make_figure("PPO 在车道保持上：初始探索噪声 σ", "环境步数", "评估回报", height=280, y_range=(-5, 210))
    add_band(f3, pp.band_data(ppo_ok[0]["step"], _stack(ppo_ok, "return")), color=ALGO_COLOR["PPO"],
                legend_label="初始 σ = e⁻² ≈ 0.14")
    add_band(f3, pp.band_data(ppo_bad[0]["step"], _stack(ppo_bad, "return")), color=C["danger"],
                legend_label="初始 σ = 1")
    f3.legend.location = "bottom_right"
    f4 = pp.make_figure("PPO：均值 |μ(s)| > 1 的状态比例（确定性动作被截成 ±1）", "环境步数", "比例", height=280,
                        y_range=(-0.02, 1.02))
    add_band(f4, pp.band_data(ppo_ok[0]["diag_step"], _stack(ppo_ok, "mclip")), color=ALGO_COLOR["PPO"])
    add_band(f4, pp.band_data(ppo_bad[0]["diag_step"], _stack(ppo_bad, "mclip")), color=C["danger"])
    return column(row(f1, f2, sizing_mode="stretch_width"), row(f3, f4, sizing_mode="stretch_width"),
                  sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 7：鲁棒性——训练好的策略放到"没见过"的参数下
# ---------------------------------------------------------------------------
PEND_MASS = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
LANE_SPEED = [10.0, 15.0, 20.0, 25.0, 30.0]
ROBUST_EPISODES = 10


def _eval_perturbed(policy, env_id, value, n=ROBUST_EPISODES):
    if env_id == "Pendulum-v1":
        env, *_ = make_env(env_id)
        env.unwrapped.m = value
    else:
        from rlcourse.algos.ddpg_td3_env import LaneKeepEnv, LaneKeepParams
        env = LaneKeepEnv(LaneKeepParams(v=value))
    rets = []
    for ep in range(n):
        obs, _ = env.reset(seed=EVAL_SEED + 500 + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, te, tr, _ = env.step(policy(obs))
            ret += r
            done = te or tr
        rets.append(ret)
    return float(np.mean(rets))


def robustness_data():
    def compute():
        out = {}
        for env_id, values in (("Pendulum-v1", PEND_MASS), ("LaneKeep", LANE_SPEED)):
            _, od, ad, ma = make_env(env_id)
            runs = compare_runs(env_id)
            res = {}
            for algo, loader in (("SAC", load_actor), ("TD3", load_td3_actor)):
                res[algo] = np.array([[_eval_perturbed(loader(r["actor"], od, ad, ma), env_id, v) for v in values]
                                      for r in runs[algo]])
            if env_id == "LaneKeep":
                from rlcourse.algos.ddpg_td3_env import lqr_policy
                res["LQR"] = np.array([[_eval_perturbed(lqr_policy(), env_id, v) for v in values]])
            out[env_id] = res
        return out

    keys = {e: [E.cmp_sac_cfg(e).key(), E.cmp_td3_cfg(e).key()] for e in E.ENVS}
    return cached(SLUG, "robust", compute, version=E.VERSION, keys=keys, seeds=E.SEEDS, m=PEND_MASS,
                  v=LANE_SPEED, n=ROBUST_EPISODES, env=E.env_signature("LaneKeep"))


def fig_robust():
    d = robustness_data()
    f1 = pp.make_figure("倒立摆：改变摆的质量（训练时 m = 1）", "摆质量 m（kg）", "评估回报（10 个 episode）",
                        height=290)
    f2 = pp.make_figure("车道保持：改变车速（训练时 v = 15 m/s）", "车速 v（m/s）", "评估回报（10 条路）",
                        height=290)
    for f, env_id, xs in ((f1, "Pendulum-v1", PEND_MASS), (f2, "LaneKeep", LANE_SPEED)):
        for algo in ("SAC", "TD3"):
            add_band(f, pp.band_data(xs, d[env_id][algo]), color=ALGO_COLOR[algo], legend_label=algo)
            f.scatter(xs, d[env_id][algo].mean(axis=0), color=ALGO_COLOR[algo], size=6)
        if "LQR" in d[env_id]:
            f.line(xs, d[env_id]["LQR"][0], color=C["accent"], line_dash="dotdash", line_width=2.5,
                   legend_label="LQR")
        f.legend.location = "bottom_left"
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 8：奖励尺度与温度——车道保持上的固定 α
# ---------------------------------------------------------------------------
def scale_data():
    auto = [E.run_sac(E.cmp_sac_cfg("LaneKeep"), s, True) for s in E.SEEDS]
    fixed = {al: [E.run_sac(E.scale_cfg(al), s) for s in E.SEEDS] for al in E.SCALE_ALPHAS}
    return auto, fixed


def scale_summary():
    auto, fixed = scale_data()
    out = {"auto": float(_stack(auto, "return")[:, -2:].mean()),
           "auto_ent": float(_stack(auto, "entropy")[:, -1].mean())}
    for al, rs in fixed.items():
        out[al] = float(_stack(rs, "return")[:, -2:].mean())
        out[f"{al}_ent"] = float(_stack(rs, "entropy")[:, -1].mean())
    return out


def fig_scale():
    auto, fixed = scale_data()
    f1 = pp.make_figure("车道保持：自动 α vs 固定 α（评估回报）", "环境步数", "评估回报", height=280,
                        y_range=(-5, 210))
    f2 = pp.make_figure("车道保持：策略熵", "环境步数", "熵（nat）", height=280)
    add_band(f1, pp.band_data(auto[0]["step"], _stack(auto, "return")), legend_label="自动 α（H̄ = −1）")
    add_band(f2, pp.band_data(auto[0]["diag_step"], _stack(auto, "entropy")))
    for (al, rs), col in zip(fixed.items(), (pp.PALETTE[1], C["danger"])):
        add_band(f1, pp.band_data(rs[0]["step"], _stack(rs, "return")), color=col, legend_label=f"固定 α = {al:g}")
        add_band(f2, pp.band_data(rs[0]["diag_step"], _stack(rs, "entropy")), color=col)
    f1.legend.location = "bottom_right"
    return row(f1, f2, sizing_mode="stretch_width")
