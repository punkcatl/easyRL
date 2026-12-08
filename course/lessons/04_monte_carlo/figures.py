"""第 04 课的交互图。计算在 rlcourse/algos/monte_carlo*.py，这里只调用 + 缓存 + 画图。

所有结果经 rlcourse.common.cached 缓存到 course/.cache/04_monte_carlo/。
build_page.py 先调用 precompute()（并行跑训练），再调用各 fig_* 函数。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, CustomJS, LabelSet, Span

import rl_page as pp
from rlcourse.algos import monte_carlo as mc
from rlcourse.algos import monte_carlo_blackjack as bj
from rlcourse.common import cached, pmap, spawn_seeds

SLUG = "04_monte_carlo"
WORKERS = 4

# ---- 停车场预测实验 ----
PRED_EPS = 0.3
PRED_SEEDS = 20
PRED_EPISODES = 3000
PRED_SHOW = [1, 3, 10, 30, 100, 300, 1000, 3000]
PRED_CKPTS = sorted(set(np.round(np.logspace(0, np.log10(PRED_EPISODES), 36)).astype(int).tolist()) | set(PRED_SHOW))

# ---- 21 点控制实验 ----
CTRL_SEEDS = 5
CTRL_EPISODES = 500_000
CTRL_CKPTS = [100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000]
CTRL_SHOW = [1000, 10_000, 100_000, 500_000]

# ---- 重要性采样实验 ----
IS_RUNS = 100
IS_EPISODES = 10_000
IS_BEHAVIOURS = [0.3, 0.5, 0.7, 0.9]
IS_SHOW = [1, 10, 100, 1000, 10_000]


def _log(msg, t0):
    print(f"[04_monte_carlo] {msg}: {time.time() - t0:.1f} s", flush=True)


# ---------------------------------------------------------------------------
# 计算（带缓存）
# ---------------------------------------------------------------------------
def _pred_run(seed):
    return cached(SLUG, "pred", lambda: mc.run_prediction(seed, PRED_EPISODES, PRED_CKPTS, PRED_EPS),
                  version=1, seed=seed, n=PRED_EPISODES, ckpts=PRED_CKPTS, eps=PRED_EPS)


def _ctrl_run(method, seed):
    return cached(SLUG, "ctrl", lambda: bj.run_control(method, seed, CTRL_EPISODES, CTRL_CKPTS),
                  version=1, method=method, seed=seed, n=CTRL_EPISODES, ckpts=CTRL_CKPTS)


def _is_run(b):
    return cached(SLUG, "is", lambda: bj.is_experiment(b, IS_RUNS, IS_EPISODES, seed=4040 + int(b * 100)),
                  version=2, b=b, runs=IS_RUNS, n=IS_EPISODES)


PRED_SEED_LIST = spawn_seeds(404, PRED_SEEDS)
CTRL_SEED_LIST = spawn_seeds(4004, CTRL_SEEDS)


def precompute():
    """并行跑完全部训练（结果进缓存）。在父进程做任何其他计算之前调用。"""
    t0 = time.time()
    jobs = [("pred", s) for s in PRED_SEED_LIST]
    jobs += [("ctrl", (m, s)) for m in bj.CONTROL_METHODS for s in CTRL_SEED_LIST]
    jobs += [("is", b) for b in IS_BEHAVIOURS]
    # 慢的任务（21 点控制）排在前面，进程池负载更均匀
    jobs.sort(key=lambda j: j[0] != "ctrl")

    def work(job):
        kind, arg = job
        if kind == "pred":
            _pred_run(arg)
        elif kind == "ctrl":
            _ctrl_run(*arg)
        else:
            _is_run(arg)
        return kind

    pmap(work, jobs, workers=WORKERS)
    _log("全部训练（或读缓存）", t0)


# ---------------------------------------------------------------------------
# 共用：颜色
# ---------------------------------------------------------------------------
def _hex_mix(t, a=(0xEE, 0xF1, 0xF4), b=(0x0F, 0x6E, 0x7A)):
    t = float(np.clip(t, 0, 1))
    c = [int(round(x + (y - x) * t)) for x, y in zip(a, b)]
    return "#%02x%02x%02x" % tuple(c)


# ---------------------------------------------------------------------------
# 停车场：真值与汇总
# ---------------------------------------------------------------------------
_PRED = {}


def pred_data():
    if _PRED:
        return _PRED
    env, policy, V = mc.parking_setup(PRED_EPS)
    eta = mc.expected_visits(env, policy)
    mu = eta / eta.sum()
    runs = [_pred_run(s) for s in PRED_SEED_LIST]
    hf = np.array([r["hist_first"] for r in runs], dtype=float)     # (seeds, ckpts, states)
    he = np.array([r["hist_every"] for r in runs], dtype=float)
    G0 = np.array([r["start_returns"] for r in runs])
    _PRED.update(env=env, policy=policy, V=V, eta=eta, mu=mu, hf=hf, he=he, G0=G0,
                 rms_first=mc.weighted_rms(hf, V, mu), rms_every=mc.weighted_rms(he, V, mu),
                 sigma_G=float(G0.std()), runs=runs)
    return _PRED


def pred_numbers():
    d = pred_data()
    env = d["env"]
    s0 = env.start
    i100 = PRED_CKPTS.index(100)
    return {
        "V_start": d["V"][s0],
        "sigma_G": d["sigma_G"],
        "mean_len": float(np.mean([r["lengths"].mean() for r in d["runs"]])),
        "exp_len": float(d["eta"].sum()),
        "se100": d["sigma_G"] / 10.0,
        "std100": float(d["hf"][:, i100, s0].std()),
        "rms_first_final": float(d["rms_first"][:, -1].mean()),
        "rms_every_final": float(d["rms_every"][:, -1].mean()),
        "rms_first_30": float(d["rms_first"][:, PRED_CKPTS.index(30)].mean()),
        "first_ep": [float(x) for x in d["G0"][0, :5]],
        "best300": float(d["G0"][0, :300].max()),          # 图 1 画的是 seed 0 的前 300 趟
        "worst300": float(d["G0"][0, :300].min()),
    }


# ---------------------------------------------------------------------------
# 图 1（直觉）：单个回合的回报 vs 回报的平均
# ---------------------------------------------------------------------------
def fig_running_average(n_show=300):
    d = pred_data()
    G0 = d["G0"][:, :n_show]
    k = np.arange(1, n_show + 1)
    run_mean = np.cumsum(G0, axis=1) / k
    f = pmake("从入口出发：每个回合的回报，和它们的平均", "回合数（episode）", "回报 G（每步 −1，误入禁停区那步 −20）",
              height=330)
    f.scatter(k, G0[0], size=4, color=pp.COLORS["muted"], alpha=0.6, legend_label="单个回合的回报（seed 0）")
    pp.add_band(f, pp.band_data(k, run_mean), legend_label=f"回报的平均（{PRED_SEEDS} 个 seed：均值线 + 最小~最大带）")
    f.line(k, np.full(n_show, d["V"][d["env"].start]), color=pp.COLORS["accent"], line_width=2, line_dash="dashed",
           legend_label="真值 V^π(入口)（用模型精确求解）")
    f.legend.location = "bottom_right"
    f.y_range.start = max(-90, float(G0.min()) - 2)
    return f


def pmake(*a, **kw):
    return pp.make_figure(*a, **kw)


# ---------------------------------------------------------------------------
# 图 2（交互）：MC 预测——回合数 × 首次/每次访问
# ---------------------------------------------------------------------------
def fig_prediction():
    d = pred_data()
    env, V, mu = d["env"], d["V"], d["mu"]
    s0 = env.start
    live = ~env.terminal & ~env.wall
    vlo, vhi = float(V[live].min()), float(V[live].max())
    ck = np.array(PRED_CKPTS)

    def compute(n_ep, method):
        hist = d["hf"] if method == "首次访问" else d["he"]
        rms = d["rms_first"] if method == "首次访问" else d["rms_every"]
        i = PRED_CKPTS.index(n_ep)
        Vh = hist[0, i]
        # 访问次数（seed 0）：在前 n_ep 个回合里用到的回报个数——重新数一遍
        r0 = d["runs"][0]
        xs, ys, colors, lab_v, lab_n, lab_t = [], [], [], [], [], []
        visits = _visits_upto(env, d["policy"], r0, n_ep, method == "首次访问")
        for s in range(env.n_states):
            rr, cc = env.to_rc(s)
            xs.append(cc)
            ys.append(env.nrows - 1 - rr)
            ch = env.cell(s)
            if ch == "#":
                colors.append("#2B323B"); lab_v.append(""); lab_t.append(""); lab_n.append("")
            elif ch == "G":
                colors.append("#F4D58D"); lab_v.append("车位 G"); lab_t.append(""); lab_n.append("")
            elif ch == "X":
                colors.append("#E7B4AE"); lab_v.append("禁停区"); lab_t.append(""); lab_n.append("")
            elif visits[s] == 0:
                colors.append("#FFFFFF"); lab_v.append("未访问"); lab_t.append(f"真值 {V[s]:.1f}"); lab_n.append("n=0")
            else:
                colors.append(_hex_mix((Vh[s] - vlo) / (vhi - vlo + 1e-9)))
                lab_v.append(("S " if s == s0 else "") + f"{Vh[s]:.1f}")
                lab_t.append(f"真值 {V[s]:.1f}")
                lab_n.append(f"n={visits[s]}")
        text_color = ["#FFFFFF" if (c not in ("#FFFFFF", "#2B323B", "#F4D58D", "#E7B4AE")
                                    and (Vh[s] - vlo) / (vhi - vlo + 1e-9) > 0.55) else "#17202B"
                      for s, c in enumerate(colors)]
        ests = hist[:, :, s0]                                   # (seeds, ckpts)
        fx = np.repeat(ck[None, :], PRED_SEEDS, axis=0).ravel()
        cur = hist[:, i, s0]
        return {
            "cells": {"x": xs, "y": ys, "color": colors, "v": lab_v, "t": lab_t, "n": lab_n, "tc": text_color},
            "funnel": {"x": fx.astype(float), "y": ests.ravel()},
            "now": {"x": np.full(PRED_SEEDS, float(n_ep)), "y": cur},
            "metrics": {
                "V̂(入口) 的均值（20 seed）": f"{cur.mean():.2f}",
                "真值 V(入口)": f"{V[s0]:.2f}",
                "20 个 seed 的标准差": f"{cur.std():.2f}",
                "理论 σ_G/√N": f"{d['sigma_G'] / np.sqrt(n_ep):.2f}",
                "加权 RMS 误差（全图）": f"{rms[:, i].mean():.2f}",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("n_ep", PRED_SHOW, "回合数 N", fmt="{:d}", default=30),
        pp.Param("method", ["首次访问", "每次访问"], "MC 预测方式", default="首次访问"),
    ], compute)
    cells = grid.source("cells")
    nrows, ncols = env.nrows, env.ncols
    f = pp.make_figure("停车场：只用前 N 趟数据的 MC 估计 V̂(s)（seed 0）", "", "", height=450,
                       x_range=(-0.52, ncols - 0.48), y_range=(-0.52, nrows - 0.48), tools="save")
    f.rect("x", "y", width=0.97, height=0.95, source=cells, fill_color="color", line_color="#C9D1DA")
    lab_v = LabelSet(x="x", y="y", text="v", source=cells, text_font_size="14px", text_font_style="bold",
                     text_align="center", text_baseline="middle", y_offset=13, text_color="tc")
    lab_t = LabelSet(x="x", y="y", text="t", source=cells, text_font_size="10px",
                     text_align="center", text_baseline="middle", y_offset=-6, text_color="tc")
    lab_n = LabelSet(x="x", y="y", text="n", source=cells, text_font_size="10px",
                     text_align="center", text_baseline="middle", y_offset=-20, text_color="tc")
    for lab in (lab_v, lab_t, lab_n):
        f.add_layout(lab)
    # 文字是固定像素大小、格子随页面变窄：手机宽度下每格只有 40 px 左右，三行字会挤出格子、互相压住。
    # 格子太窄时只留估计值一行（字号随格宽缩小），“真值 / n”两行隐藏（宽屏下照常显示）
    f.js_on_change("inner_width", CustomJS(args=dict(f=f, v=lab_v, t=lab_t, n=lab_n, ncols=ncols), code="""
const cell = f.inner_width / ncols;
const full = cell >= 62;
t.visible = full; n.visible = full;
v.y_offset = full ? 13 : 0;
v.text_font_size = (full ? 14 : Math.max(9, Math.min(14, cell * 0.27))).toFixed(1) + 'px';
"""))
    f.axis.visible = False
    f.grid.visible = False

    g = pp.make_figure(f"入口的估计 V̂(S)：{PRED_SEEDS} 个 seed", "回合数 N（对数坐标）", "V̂(入口)",
                       height=340, x_axis_type="log")
    g.scatter("x", "y", source=grid.source("funnel"), size=3, color=pp.COLORS["muted"], alpha=0.45,
              legend_label="每个 seed 在各个 N 的估计")
    nn = np.logspace(0, np.log10(PRED_EPISODES), 80)
    v0, sg = V[s0], d["sigma_G"]
    g.line(nn, np.full_like(nn, v0), color=pp.COLORS["accent"], line_width=2, legend_label="真值")
    g.line(nn, v0 + 2 * sg / np.sqrt(nn), color=pp.COLORS["accent"], line_dash="dashed", legend_label="真值 ± 2σ_G/√N")
    g.line(nn, v0 - 2 * sg / np.sqrt(nn), color=pp.COLORS["accent"], line_dash="dashed")
    g.scatter("x", "y", source=grid.source("now"), size=7, color=pp.COLORS["primary"], legend_label="当前 N")
    g.y_range.start, g.y_range.end = v0 - 16, v0 + 16
    g.legend.location = "bottom_right"
    return column(grid.controls(ncols=2), f, g, sizing_mode="stretch_width")


def _visits_upto(env, policy, run, n_ep, first):
    """seed 0 的前 n_ep 个回合里，每个状态参与平均的回报个数（重放同一批回合）。"""
    key = (n_ep, first)
    cache = _PRED.setdefault("_visits", {})
    if key not in cache:
        sampler = mc.EpisodeSampler(env, policy)
        rng = np.random.default_rng(PRED_SEED_LIST[0])
        eps_ = [sampler.sample(rng) for _ in range(n_ep)]
        _, N, _ = mc.mc_prediction(eps_, env.n_states, 1.0, first)
        m = min(n_ep, 5)
        assert np.allclose([sum(r) for _, _, r in eps_[:m]], run["start_returns"][:m])
        cache[key] = N.astype(int)
    return cache[key]


# ---------------------------------------------------------------------------
# 图 3：首次访问 vs 每次访问的误差曲线（静态，多 seed）
# ---------------------------------------------------------------------------
def fig_first_vs_every():
    d = pred_data()
    ck = np.array(PRED_CKPTS, dtype=float)
    f = pp.make_figure("估计误差随回合数下降", "回合数 N（对数坐标）", "按访问频率加权的 RMS 误差",
                       height=320, x_axis_type="log", y_axis_type="log")
    pp.add_band(f, pp.band_data(ck, d["rms_first"]), color=pp.PALETTE[0], legend_label="首次访问 MC")
    pp.add_band(f, pp.band_data(ck, d["rms_every"]), color=pp.PALETTE[1], legend_label="每次访问 MC",
                line_dash="dashed")
    ref = d["rms_first"][:, PRED_CKPTS.index(10)].mean() * np.sqrt(10 / ck)
    f.line(ck, ref, color=pp.COLORS["muted"], line_dash="dotted", legend_label="参考斜率 ∝ 1/√N")
    f.legend.location = "bottom_left"
    return f


# ---------------------------------------------------------------------------
# 21 点：控制
# ---------------------------------------------------------------------------
_CTRL = {}


def ctrl_data():
    if _CTRL:
        return _CTRL
    hit_opt, J_opt, Q_opt = bj.optimal_policy()
    res = {m: [_ctrl_run(m, s) for s in CTRL_SEED_LIST] for m in bj.CONTROL_METHODS}
    _CTRL.update(hit_opt=hit_opt, J_opt=J_opt, Q_opt=Q_opt, res=res)
    return _CTRL


def ctrl_numbers():
    d = ctrl_data()
    out = {"J_opt": d["J_opt"]}
    for m, runs in d["res"].items():
        out[m + "_final"] = float(np.mean([r["greedy_J"][-1] for r in runs]))
        out[m + "_beh"] = float(np.nanmean([r["behaviour_J"][-1] for r in runs])) if m != "es" else float("nan")
        out[m + "_10k"] = float(np.mean([r["greedy_J"][CTRL_CKPTS.index(10_000)] for r in runs]))
    random_J, _, _ = bj.policy_values(np.full(bj.N_STATES, 0.5))
    stick17 = np.array([float(bj.index_obs(s)[0] < 17) for s in range(bj.N_STATES)])
    out["random_J"] = random_J
    out["dealer_rule_J"] = bj.policy_values(stick17)[0]
    out["stick20_J"] = bj.policy_values(bj.target_hit_prob())[0]
    return out


def _policy_cells(hit, hit_opt, usable):
    xs, ys, colors, lines, txt = [], [], [], [], []
    for sc in range(12, 22):
        for dd in range(1, 11):
            s = bj.obs_index(sc, dd, usable)
            h = int(hit[s])
            wrong = h != int(hit_opt[s])
            xs.append(dd)
            ys.append(sc)
            colors.append("#7FB3BA" if h else "#F2F5F7")
            lines.append(pp.COLORS["danger"] if wrong else "#D5DBE1")
            txt.append(("要" if h else "停") + ("✗" if wrong else ""))
    return {"x": xs, "y": ys, "color": colors, "line": lines, "t": txt}


def _policy_fig(src, title):
    f = pp.make_figure(title, "庄家明牌（1 = A）", "玩家点数", height=330, tools="save",
                       x_range=(0.5, 10.5), y_range=(11.5, 21.5))
    f.rect("x", "y", width=0.94, height=0.9, source=src, fill_color="color", line_color="line", line_width=2)
    f.add_layout(LabelSet(x="x", y="y", text="t", source=src, text_font_size="10.5px", text_align="center",
                          text_baseline="middle", text_color="#17202B"))
    f.xaxis.ticker = list(range(1, 11))
    f.xaxis.major_label_overrides = {1: "A"}
    f.yaxis.ticker = list(range(12, 22))
    f.grid.visible = False
    return f


def fig_control():
    d = ctrl_data()
    ck = np.array(CTRL_CKPTS, dtype=float)
    names = list(bj.CONTROL_METHODS.values())
    keys = list(bj.CONTROL_METHODS.keys())

    def compute(n_ep, method):
        m = keys[names.index(method)]
        runs = d["res"][m]
        i = CTRL_CKPTS.index(n_ep)
        gJ = np.array([r["greedy_J"] for r in runs])
        bJ = np.array([r["behaviour_J"] for r in runs])
        hit0 = runs[0]["greedy"][i]
        n_wrong = [int(np.sum(r["greedy"][i][_DEC] != d["hit_opt"][_DEC])) for r in runs]
        has_beh = not np.all(np.isnan(bJ))
        return {
            "greedy": pp.band_data(ck, gJ),
            "beh": pp.band_data(ck, bJ) if has_beh else {"x": [], "mean": [], "lo": [], "hi": []},
            "now": {"x": [float(n_ep)], "y": [float(gJ[:, i].mean())]},
            "hard": _policy_cells(hit0, d["hit_opt"], 0),
            "soft": _policy_cells(hit0, d["hit_opt"], 1),
            "metrics": {
                "贪心策略期望回报（评估）": f"{gJ[:, i].mean():+.4f}",
                "产生数据的策略（训练）": (f"{np.nanmean(bJ[:, i]):+.4f}" if has_beh else "—（ES 不固定）"),
                "最优策略": f"{d['J_opt']:+.4f}",
                f"与最优策略不同的格子（{CTRL_SEEDS} seed 平均）": f"{np.mean(n_wrong):.0f} / {len(_DEC)}",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("n_ep", CTRL_SHOW, "训练回合数", fmt="{:,d}", default=100_000),
        pp.Param("method", names, "MC 控制方法", default=names[3]),
    ], compute)
    f1 = _policy_fig(grid.source("hard"), "没有可用 A：贪心策略（seed 0）")
    f2 = _policy_fig(grid.source("soft"), "有可用 A：贪心策略（seed 0）")
    lc = pp.make_figure("学习曲线：策略的精确期望回报", "训练回合数（对数坐标）", "每局期望回报（精确计算）",
                        height=300, x_axis_type="log", y_range=(-0.45, 0.0))
    pp.add_band(lc, grid.source("greedy"), legend_label=f"贪心策略（评估）：{CTRL_SEEDS} 个 seed 均值 + 范围")
    pp.add_band(lc, grid.source("beh"), color=pp.PALETTE[3], line_dash="dashed",
                legend_label="产生数据的 ε-soft / 随机策略（训练）")
    lc.line(ck, np.full_like(ck, d["J_opt"]), color=pp.COLORS["accent"], line_width=2, legend_label="最优策略（精确）")
    lc.scatter("x", "y", source=grid.source("now"), size=10, color=pp.COLORS["primary"], line_color="#17202B")
    lc.legend.location = "bottom_right"
    return column(grid.controls(ncols=2), row(f1, f2, sizing_mode="stretch_width"), lc, sizing_mode="stretch_width")


def _decision_rows():
    return np.array([bj.obs_index(sc, dd, u) for u in (0, 1) for sc in range(12, 22) for dd in range(1, 11)])


_DEC = _decision_rows()


def fig_train_vs_eval():
    """调参：ε 对评估表现（贪心）与训练表现（ε-soft 自己）的影响。"""
    d = ctrl_data()
    eps_list = [0.0, 0.05, 0.1, 0.2, 0.4]
    keys = ["eps0", "eps0.05", "eps0.1", "eps0.2", "eps0.4"]
    g = np.array([[r["greedy_J"][-1] for r in d["res"][k]] for k in keys])
    b = np.array([[r["behaviour_J"][-1] for r in d["res"][k]] for k in keys])
    f = pp.make_figure(f"训练 {CTRL_EPISODES:,} 回合后：ε 的影响（{CTRL_SEEDS} 个 seed）", "探索率 ε",
                       "每局期望回报（精确计算）", height=330, y_range=(-0.33, -0.03))
    pp.add_band(f, pp.band_data(eps_list, g.T), legend_label="贪心策略（评估表现）")
    pp.add_band(f, pp.band_data(eps_list, b.T), color=pp.PALETTE[3], line_dash="dashed",
                legend_label="ε-soft 策略本身（训练表现）")
    f.scatter(eps_list, g.mean(1), color=pp.PALETTE[0], size=7)
    f.scatter(eps_list, b.mean(1), color=pp.PALETTE[3], size=7)
    f.line([0, 0.4], [d["J_opt"]] * 2, color=pp.COLORS["accent"], line_width=2, legend_label="最优策略")
    es = np.mean([r["greedy_J"][-1] for r in d["res"]["es"]])
    f.line([0, 0.4], [es] * 2, color=pp.COLORS["muted"], line_dash="dotted", legend_label="探索性起点 ES（贪心）")
    f.legend.location = "bottom_right"
    return f


# ---------------------------------------------------------------------------
# 重要性采样：普通 vs 加权
# ---------------------------------------------------------------------------
_IS = {}


def is_data():
    if _IS:
        return _IS
    v_true = bj.is_true_value()
    res = {b: _is_run(b) for b in IS_BEHAVIOURS}
    _IS.update(v_true=v_true, res=res)
    return _IS


def is_numbers():
    d = is_data()
    ois, wis, nval = d["res"][0.5]
    v = d["v_true"]
    out = {"v_true": v}
    for n in (10, 100, 1000, 10000):
        out[f"ois_mse_{n}"] = float(np.mean((ois[:, n - 1] - v) ** 2))
        out[f"wis_mse_{n}"] = float(np.mean((wis[:, n - 1] - v) ** 2))
    # 单回合（n = 1）时加权 IS 的取值：要么 G，要么 0（ρ=0）
    out["wis_n1_unique"] = sorted(set(np.round(wis[:, 0], 6).tolist()))
    out["zero10"] = int(np.sum(nval[:, 9] == 0))
    out["zero1"] = int(np.sum(nval[:, 0] == 0))
    for b in IS_BEHAVIOURS:                                   # 不同行为策略在 N = 10 时的 MSE
        o_b, w_b, _ = d["res"][b]
        out[f"ois_mse_10_b{b}"] = float(np.mean((o_b[:, 9] - v) ** 2))
        out[f"wis_mse_10_b{b}"] = float(np.mean((w_b[:, 9] - v) ** 2))
    return out


def fig_importance_sampling():
    d = is_data()
    v = d["v_true"]
    # 网格必须包含滑块上的每个 N，否则"当前 N"的黑点会取到相邻 N 的 MSE
    grid_n = np.unique(np.concatenate([np.round(np.logspace(0, np.log10(IS_EPISODES), 60)).astype(int), IS_SHOW]))
    bins = np.linspace(-2.0, 1.5, 36)

    def compute(n_ep, b):
        ois, wis, nval = d["res"][b]
        mo = np.mean((ois[:, grid_n - 1] - v) ** 2, axis=0)
        mw = np.mean((wis[:, grid_n - 1] - v) ** 2, axis=0)
        eo, ew = ois[:, n_ep - 1], wis[:, n_ep - 1]
        ho, _ = np.histogram(np.clip(eo, bins[0], bins[-1] - 1e-9), bins)
        hw, _ = np.histogram(np.clip(ew, bins[0], bins[-1] - 1e-9), bins)
        ctr = 0.5 * (bins[1:] + bins[:-1])
        i_n = int(np.searchsorted(grid_n, n_ep))
        assert grid_n[i_n] == n_ep
        return {
            "mse": {"x": grid_n.astype(float), "o": mo, "w": mw},
            "now": {"x": [float(n_ep), float(n_ep)], "y": [mo[i_n], mw[i_n]]},
            "hist": {"x": ctr, "o": ho, "w": hw},
            "metrics": {
                "真值 v_π": f"{v:.4f}",
                "普通 IS：均值 / 标准差": f"{eo.mean():+.3f} / {eo.std():.3f}",
                "加权 IS：均值 / 标准差": f"{ew.mean():+.3f} / {ew.std():.3f}",
                "普通 IS 的 MSE": f"{np.mean((eo - v) ** 2):.4f}",
                "加权 IS 的 MSE": f"{np.mean((ew - v) ** 2):.4f}",
                "N 趟全部 ρ=0 的实验": f"{int(np.sum(nval[:, n_ep - 1] == 0))} / {IS_RUNS}",
            },
        }

    grid = pp.ParamGrid([
        pp.Param("n_ep", IS_SHOW, "回合数 N", fmt="{:,d}", default=10),
        pp.Param("b", IS_BEHAVIOURS, "行为策略 b 的要牌概率", default=0.5),
    ], compute)
    f = pp.make_figure(f"均方误差（{IS_RUNS} 次独立实验平均）", "回合数 N（对数坐标）", "MSE（对数坐标）",
                       height=330, x_axis_type="log", y_axis_type="log")
    src = grid.source("mse")
    f.line("x", "o", source=src, color=pp.COLORS["danger"], line_width=2.2, legend_label="普通重要性采样")
    f.line("x", "w", source=src, color=pp.COLORS["primary"], line_width=2.2, legend_label="加权重要性采样")
    f.scatter("x", "y", source=grid.source("now"), size=9, color="#17202B")
    f.legend.location = "bottom_left"
    h = pp.make_figure(f"N 个回合后的估计值分布（{IS_RUNS} 次实验）", "估计值（两端截断显示）", "实验次数",
                       height=330, x_range=(bins[0], bins[-1]))
    hs = grid.source("hist")
    w = (bins[1] - bins[0]) * 0.9
    h.vbar(x="x", top="o", width=w, source=hs, color=pp.COLORS["danger"], alpha=0.45, legend_label="普通 IS")
    h.vbar(x="x", top="w", width=w, source=hs, color=pp.COLORS["primary"], alpha=0.55, legend_label="加权 IS")
    h.add_layout(Span(location=v, dimension="height", line_color=pp.COLORS["accent"], line_width=2,
                      line_dash="dashed"))
    h.legend.location = "top_left"
    return grid.layout(row(f, h, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 失效模式：普通 IS 的无限方差（Sutton 例 5.5）
# ---------------------------------------------------------------------------
def fig_infinite_variance(n_runs=10, n_ep=1_000_000):
    def compute():
        rng = np.random.default_rng(55)
        grid_n = np.unique(np.round(np.logspace(0, np.log10(n_ep), 300)).astype(int))
        o, w = [], []
        for _ in range(n_runs):
            rho, G = mc.one_state_loop_is(n_ep, rng)
            o.append(mc.ordinary_is(rho, G)[grid_n - 1])
            w.append(mc.weighted_is(rho, G)[grid_n - 1])
        return grid_n, np.array(o), np.array(w)

    grid_n, o, w = cached(SLUG, "infvar", compute, version=1, runs=n_runs, n=n_ep)
    f = pp.make_figure(f"单状态循环：{n_runs} 次独立实验的普通 IS 估计", "回合数（对数坐标）", "v_π(s) 的估计",
                       height=320, x_axis_type="log", y_range=(0, 3))
    for i in range(n_runs):
        kw = {"legend_label": "普通 IS（每条线一次实验）"} if i == 0 else {}
        f.line(grid_n.astype(float), o[i], color=pp.PALETTE[i % len(pp.PALETTE)], line_width=1.4, alpha=0.8, **kw)
    f.line(grid_n.astype(float), w[0], color="#17202B", line_width=2, line_dash="dashed",
           legend_label="加权 IS（10 次实验全部重合在 1）")
    f.line([1, n_ep], [1, 1], color=pp.COLORS["accent"], line_width=2, alpha=0.6, legend_label="真值 1")
    f.legend.location = "top_right"
    return f, float(np.mean(np.abs(o[:, -1] - 1)))


# ---------------------------------------------------------------------------
# 回溯图（DP vs MC）
# ---------------------------------------------------------------------------
def backup_svg():
    """DP 的一步全宽回溯 vs MC 的一整条采样轨迹（白板风格 SVG）。"""
    def state(x, y, fill="#FFFFFF", stroke="#17202B"):
        return f'<circle cx="{x}" cy="{y}" r="9" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'

    def action(x, y):
        return f'<circle cx="{x}" cy="{y}" r="4.5" fill="#17202B"/>'

    def line(x1, y1, x2, y2, c="#6C7787", w=1.4):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'

    parts = []
    # DP：根 → 3 个动作 → 每个动作 2 个后继状态
    rx, ry = 150, 40
    parts.append('<text x="150" y="18" text-anchor="middle" font-size="14" font-weight="700" fill="#17202B">'
                 '动态规划（第 03 课）</text>')
    for i, ax in enumerate([90, 150, 210]):
        parts.append(line(rx, ry, ax, 95))
        for dx in (-18, 18):
            parts.append(line(ax, 95, ax + dx, 150))
            parts.append(state(ax + dx, 150, fill="#DDEBED"))
        parts.append(action(ax, 95))
    parts.append(state(rx, ry))
    parts.append('<text x="150" y="190" text-anchor="middle" font-size="12" fill="#3A4554">'
                 '只看一步，但要把所有动作、所有后继状态</text>')
    parts.append('<text x="150" y="207" text-anchor="middle" font-size="12" fill="#3A4554">'
                 '都按概率 p(s′|s,a) 加权 → 需要模型</text>')
    parts.append('<text x="150" y="232" text-anchor="middle" font-size="12" fill="#0F6E7A">'
                 '目标：r + γ V(s′)（用别的估计）</text>')
    # MC：一条直线链到终点
    ox = 420
    parts.append(f'<text x="{ox}" y="18" text-anchor="middle" font-size="14" font-weight="700" fill="#17202B">'
                 '蒙特卡洛（本课）</text>')
    ys = [40, 62, 84, 106, 128, 150, 172]
    for k in range(len(ys) - 1):
        parts.append(line(ox, ys[k], ox, ys[k + 1], c="#0F6E7A", w=2))
    for k, y in enumerate(ys):
        if k == len(ys) - 1:
            parts.append(f'<rect x="{ox - 9}" y="{y - 9}" width="18" height="18" fill="#F4D58D" stroke="#17202B" '
                         f'stroke-width="1.6"/>')
        elif k % 2 == 0:
            parts.append(state(ox, y, fill="#FFFFFF" if k else "#FFFFFF"))
        else:
            parts.append(action(ox, y))
    parts.append(f'<text x="{ox + 18}" y="44" font-size="12" fill="#3A4554">S_t</text>')
    parts.append(f'<text x="{ox + 18}" y="176" font-size="12" fill="#3A4554">终点（回合结束）</text>')
    parts.append(f'<text x="{ox}" y="207" text-anchor="middle" font-size="12" fill="#3A4554">'
                 '只走实际发生的一条路，一直走到底 → 不需要模型</text>')
    parts.append(f'<text x="{ox}" y="232" text-anchor="middle" font-size="12" fill="#0F6E7A">'
                 '目标：整条路的回报 G_t（真实结果）</text>')
    svg = ('<svg viewBox="0 0 580 245" width="100%" style="max-width:640px;display:block;margin:0 auto" '
           'xmlns="http://www.w3.org/2000/svg" font-family="Inter, \'Noto Sans CJK SC\', sans-serif">'
           + '<rect x="0" y="0" width="580" height="245" rx="10" fill="#FFFFFF"/>'
           + "".join(parts) + "</svg>")
    return svg
