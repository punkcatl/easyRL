"""09 课的交互图。计算在 rlcourse/algos/dqn_ext*.py，训练任务清单在 experiments.py；这里只读结果 + 画图。"""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, HoverTool, Span, Whisker

import experiments as X
import rl_page as pp
from rlcourse.algos.dqn_ext import DQNConfig, combo_name, load_model
from rlcourse.algos.dqn_ext_bias import expected_max_std_normal, max_estimator_bias, maximization_bias_mdp
from rlcourse.common import cached

SLUG = X.SLUG
N_SEEDS = len(X.SEEDS)
ONOFF = ["关", "开"]


# ---------------------------------------------------------------------------
# 读训练结果的小工具
# ---------------------------------------------------------------------------
def _stack(env_id, kw, key):
    rs = X.results(env_id, kw)
    return rs[0]["eval_steps"], np.array([r[key] for r in rs])


def _summary(env_id, kw):
    """一个配置的摘要：每个 seed 的"全程平均评估回报"、最后 3 次评估、后半程过估计 Q − G。"""
    rs = X.results(env_id, kw)
    ret = np.array([r["eval_return"] for r in rs])
    over = np.array([r["q_est"] - r["g_true"] for r in rs])
    half = ret.shape[1] // 2
    return {"auc": ret[:, 1:].mean(axis=1), "final": ret[:, -3:].mean(axis=1),
            "over": over[:, half:].mean(axis=1)}


def _kw_name(kw):
    return combo_name(kw.get("double", False), kw.get("dueling", False), kw.get("per", False),
                      kw.get("n_step", 1))


def _seed_note():
    return f"{N_SEEDS} 个 seed"


# 用于正文引用的数字（build_page 里 f-string 用）
def key_numbers():
    def s(env, kw):
        return _summary(env, kw)

    full = dict(double=True, dueling=True, per=True, n_step=3)
    base = dict(double=False, dueling=False, per=False, n_step=1)
    out = {
        "cp_dqn": s("CartPole-v1", base),
        "cp_full": s("CartPole-v1", full),
        "cp_double": s("CartPole-v1", dict(base, double=True)),
        "cp_nstep": s("CartPole-v1", dict(base, n_step=3)),
        "cp_per": s("CartPole-v1", dict(base, per=True)),
        "cp_duel": s("CartPole-v1", dict(base, dueling=True)),
        "ac_dqn": s("Acrobot-v1", {}),
        "ac_full": s("Acrobot-v1", full),
        "ac_double": s("Acrobot-v1", dict(double=True)),
        "ac_nstep": s("Acrobot-v1", dict(n_step=3)),
        "ac_duel": s("Acrobot-v1", dict(dueling=True)),
        "noise_dqn": s("CartPole-v1", dict(reward_noise=1.0)),
        "noise_double": s("CartPole-v1", dict(double=True, reward_noise=1.0)),
    }
    for n in X.NSTEP_VALUES:
        out[f"n{n}"] = s("CartPole-v1", dict(n_step=n))
    # 16 种组合按全程平均回报排序
    rank = sorted(((float(_summary("CartPole-v1", kw)["auc"].mean()), _kw_name(kw)) for kw in X.CARTPOLE_COMBOS),
                  reverse=True)
    out["cp_rank"] = rank
    return out


# ---------------------------------------------------------------------------
# 图 1：最大化偏差——K 个带噪声估计取 max
# ---------------------------------------------------------------------------
K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100]
N_VALUES = [2, 4, 10, 40]


def fig_max_bias():
    bins = np.linspace(-2.0, 3.0, 51)
    centers = 0.5 * (bins[1:] + bins[:-1])

    def mc(K, n):
        def f():
            single, double = max_estimator_bias(K, 1.0, n, 20000, np.random.default_rng(1000 + K * 7 + n))
            return single, double
        return cached(SLUG, "maxbias", f, version=1, K=K, n=n, trials=20000)

    def compute(K, n):
        single, double = mc(K, n)
        hs = np.histogram(single, bins)[0] / len(single) / (bins[1] - bins[0])
        hd = np.histogram(double, bins)[0] / len(double) / (bins[1] - bins[0])
        curve_s, curve_d, curve_t = [], [], []
        for k in K_VALUES:
            s_, d_ = mc(k, n)
            curve_s.append(s_.mean())
            curve_d.append(d_.mean())
            curve_t.append(expected_max_std_normal(k) / np.sqrt(n))
        theory = expected_max_std_normal(K) / np.sqrt(n)
        return {
            "hist": {"x": centers, "single": hs, "double": hd},
            "means": {"x": [single.mean(), double.mean()], "y0": [0, 0],
                      "y1": [1.05 * max(hs.max(), hd.max())] * 2},
            "curve": {"K": K_VALUES, "single": curve_s, "double": curve_d, "theory": curve_t},
            "cur": {"K": [K], "single": [single.mean()], "double": [double.mean()]},
            "metrics": {"理论 E[max]": theory, "单估计器（先平均再取 max）": single.mean(),
                        "双估计器（A 组选、B 组评）": double.mean()},
        }

    grid = pp.ParamGrid(
        [pp.Param("K", K_VALUES, "动作个数 K", fmt="{:d}", default=10),
         pp.Param("n", N_VALUES, "每个动作的样本数 n", fmt="{:d}", default=10)],
        compute, metric_formats={k: "{:+.3f}" for k in ["理论 E[max]", "单估计器（先平均再取 max）",
                                                        "双估计器（A 组选、B 组评）"]})
    hist = grid.source("hist")
    f1 = pp.make_figure("两种估计量的分布（20000 次试验）", "估计值（真实答案 = 0）", "概率密度",
                        height=300, x_range=(-2, 3))
    f1.y_range.start = 0                  # 上限随数据自动变化（n = 40、K 大时峰值可到 5 以上）
    f1.vbar(x="x", top="single", width=0.1, source=hist, color=pp.COLORS["danger"], alpha=0.45,
            legend_label="单估计器 max_a Q̂(a)")
    f1.vbar(x="x", top="double", width=0.1, source=hist, color=pp.COLORS["primary"], alpha=0.45,
            legend_label="双估计器")
    f1.add_layout(Span(location=0, dimension="height", line_color=pp.COLORS["accent"], line_width=2,
                       line_dash="dashed"))
    f1.segment(x0="x", x1="x", y0="y0", y1="y1", source=grid.source("means"), color="#17202B",
               line_width=1.5, line_dash="dotted")
    f1.legend.location = "top_right"
    f2 = pp.make_figure("偏差随动作个数增长", "动作个数 K", "估计值的平均（= 偏差）", height=300,
                        x_axis_type="log")
    cs = grid.source("curve")
    f2.line("K", "theory", source=cs, color=pp.COLORS["muted"], line_width=6, alpha=0.5,
            legend_label="理论 E[max]")
    f2.line("K", "single", source=cs, color=pp.COLORS["danger"], line_width=2, legend_label="单估计器")
    f2.scatter("K", "single", source=cs, color=pp.COLORS["danger"], size=6)
    f2.line("K", "double", source=cs, color=pp.COLORS["primary"], line_width=2, legend_label="双估计器")
    f2.scatter("K", "double", source=cs, color=pp.COLORS["primary"], size=6)
    cur = grid.source("cur")
    f2.scatter("K", "single", source=cur, size=14, fill_color=None, line_color="#17202B", line_width=2)
    f2.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed"))
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 2：Sutton & Barto 例 6.7 最大化偏差 MDP
# ---------------------------------------------------------------------------
NB_VALUES = [1, 2, 5, 10, 100]
MDP_RUNS = 2000
MDP_EPISODES = 300


def fig_bias_mdp():
    ep = np.arange(1, MDP_EPISODES + 1)

    def run(nb, double):
        return cached(SLUG, "biasmdp", lambda: maximization_bias_mdp(nb, MDP_EPISODES, MDP_RUNS, double=double,
                                                                     seed=7), version=1,
                      nb=nb, double=double, runs=MDP_RUNS, episodes=MDP_EPISODES)

    def compute(nb):
        q, d = run(nb, False), run(nb, True)
        return {
            "left": {"x": ep, "q": q["left_frac"] * 100, "d": d["left_frac"] * 100},
            "qa": {"x": ep, "q": q["qa_left"], "d": d["qa_left"]},
            "metrics": {"Q-learning 前 50 回合选左": f"{q['left_frac'][:50].mean() * 100:.0f}%",
                        "Double Q 前 50 回合选左": f"{d['left_frac'][:50].mean() * 100:.0f}%",
                        "Q-learning 的 Q(A,左) 峰值": float(q["qa_left"].max()),
                        "真实 Q(A,左)": "−0.10"},
        }

    grid = pp.ParamGrid([pp.Param("nb", NB_VALUES, "B 状态里的动作个数", fmt="{:d}", default=10)],
                        compute, metric_formats={"Q-learning 的 Q(A,左) 峰值": "{:+.3f}"})
    f1 = pp.make_figure(f"在 A 选\"左\"的比例（{MDP_RUNS} 次独立实验平均）", "episode", "选左的比例 (%)",
                        height=290, y_range=(0, 100))
    s = grid.source("left")
    f1.line("x", "q", source=s, color=pp.COLORS["danger"], line_width=2, legend_label="Q-learning")
    f1.line("x", "d", source=s, color=pp.COLORS["primary"], line_width=2, legend_label="Double Q-learning")
    f1.add_layout(Span(location=5, dimension="width", line_color=pp.COLORS["accent"], line_width=2,
                       line_dash="dashed"))
    f1.legend.location = "top_right"
    f2 = pp.make_figure("Q(A, 左) 的估计", "episode", "Q(A, 左)", height=290)
    f2.y_range.start = -0.16              # 让 −0.1 的真实值参考线和 1 个动作时略低于它的曲线末端都在图内（上限随数据自动变化）
    s2 = grid.source("qa")
    f2.line("x", "q", source=s2, color=pp.COLORS["danger"], line_width=2, legend_label="Q-learning")
    f2.line("x", "d", source=s2, color=pp.COLORS["primary"], line_width=2, legend_label="Double Q-learning")
    f2.add_layout(Span(location=-0.1, dimension="width", line_color=pp.COLORS["accent"], line_width=2,
                       line_dash="dashed"))
    f2.legend.location = "top_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"))


# ---------------------------------------------------------------------------
# 图 3：PER 的采样概率与重要性权重
# ---------------------------------------------------------------------------
PER_TD = np.array([0.05, 0.1, 0.1, 0.2, 0.3, 0.3, 0.5, 0.8, 1.2, 2.0, 3.5, 6.0])


def per_probs(alpha, beta, td=PER_TD, eps=1e-3):
    p = (np.abs(td) + eps) ** alpha
    P = p / p.sum()
    N = len(td)
    w = (N * P) ** (-beta)
    return P, w / w.max()


def fig_per():
    idx = np.arange(1, len(PER_TD) + 1)

    def compute(alpha, beta):
        P, w = per_probs(alpha, beta)
        return {"bars": {"i": idx, "P": P * 100, "w": w, "td": PER_TD},
                "metrics": {"最大 / 最小采样概率": f"{P.max() / P.min():.1f} 倍",
                            "|δ| 最大那条被抽中的概率": f"{P.max() * 100:.1f}%",
                            "最小的权重 w": w.min()}}

    grid = pp.ParamGrid([pp.Param("alpha", [0.0, 0.3, 0.6, 1.0], "优先程度 α", default=0.6),
                         pp.Param("beta", [0.0, 0.4, 0.7, 1.0], "修正程度 β", default=0.4)],
                        compute, metric_formats={"最小的权重 w": "{:.3f}"})
    s = grid.source("bars")
    f1 = pp.make_figure("采样概率 P(i)（12 条经验，按 |δ| 从小到大排）", "经验编号 i", "P(i) (%)", height=280,
                        y_range=(0, 60))
    f1.vbar(x="i", top="P", width=0.7, source=s, color=pp.COLORS["primary"])
    f1.add_layout(Span(location=100 / len(PER_TD), dimension="width", line_color=pp.COLORS["accent"],
                       line_dash="dashed", line_width=2))
    f1.add_tools(HoverTool(tooltips=[("|δ|", "@td"), ("P", "@P{0.0}%")]))
    f2 = pp.make_figure("重要性采样权重 w_i（除以最大值后）", "经验编号 i", "w_i", height=280, y_range=(0, 1.05))
    f2.vbar(x="i", top="w", width=0.7, source=s, color=pp.COLORS["accent"])
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"))


# ---------------------------------------------------------------------------
# 图 4：CartPole 消融：四个开关，16 种组合
# ---------------------------------------------------------------------------
def fig_ablation():
    steps, base = _stack("CartPole-v1", dict(), "eval_return")
    base_band = pp.band_data(steps, base)

    def compute(double, dueling, per, nstep):
        kw = dict(double=double == "开", dueling=dueling == "开", per=per == "开", n_step=int(nstep))
        _, ret = _stack("CartPole-v1", kw, "eval_return")
        _, qe = _stack("CartPole-v1", kw, "q_est")
        _, gt = _stack("CartPole-v1", kw, "g_true")
        sm = _summary("CartPole-v1", kw)
        return {
            "ret": pp.band_data(steps, ret),
            "q": pp.band_data(steps, qe),
            "g": pp.band_data(steps, gt),
            "metrics": {"组合": _kw_name(kw), "全程平均评估回报": sm["auc"].mean(),
                        "最后 3 次评估": sm["final"].mean(),
                        "后半程过估计 Q − G": sm["over"].mean()},
        }

    grid = pp.ParamGrid(
        [pp.Param("double", ONOFF, "Double DQN", default="关"),
         pp.Param("dueling", ONOFF, "Dueling 结构", default="关"),
         pp.Param("per", ONOFF, "优先经验回放 PER", default="关"),
         pp.Param("nstep", ["1", "3"], "n 步回报 n", default="1")],
        compute, metric_formats={"全程平均评估回报": "{:.0f}", "最后 3 次评估": "{:.0f}",
                                 "后半程过估计 Q − G": "{:+.1f}"})
    f1 = pp.make_figure("CartPole：评估回报（贪心策略，3 回合平均）", "环境步数", "评估回报（上限 500）",
                        height=300, y_range=(0, 520))
    pp.add_band(f1, base_band, color=pp.COLORS["muted"], legend_label="DQN（对照）", line_dash="dashed",
                alpha=0.12)
    pp.add_band(f1, grid.source("ret"), legend_label="当前组合")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("过估计：网络的 Q 估计 vs 实际折扣回报", "环境步数", "折扣价值（γ = 0.99）", height=300)
    pp.add_band(f2, grid.source("q"), color=pp.COLORS["danger"], legend_label="Q 估计 Q(s_t, a_t)")
    pp.add_band(f2, grid.source("g"), color=pp.COLORS["accent"], legend_label="实际回报 G_t", line_dash="dashed")
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=4)


def _hbar(names, vals, title, x_label, color, height=None, zero=False):
    """横向条形图：均值 + seed 范围须线。vals: (n_cfg, n_seeds)。"""
    vals = np.asarray(vals)
    mean = vals.mean(axis=1)
    src = ColumnDataSource(data={"name": names, "mean": mean, "lo": vals.min(axis=1), "hi": vals.max(axis=1)})
    lo, hi = min(0.0, vals.min()), max(0.0, vals.max())
    pad = 0.05 * (hi - lo)
    f = pp.make_figure(title, x_label, "", height=height or (60 + 26 * len(names)),
                       y_range=FactorRange(*names), x_range=(lo - (pad if lo < 0 else 0), hi + pad), tools="save")
    f.hbar(y="name", right="mean", height=0.6, source=src, color=color, alpha=0.75)
    f.add_layout(Whisker(source=src, base="name", lower="lo", upper="hi", dimension="width",
                         line_color="#3A4554"))
    f.add_tools(HoverTool(tooltips=[("组合", "@name"), ("均值", "@mean{0.0}"), ("范围", "@lo{0.0} ~ @hi{0.0}")]))
    if zero:
        f.add_layout(Span(location=0, dimension="height", line_color="#3A4554", line_width=1))
    return f


def fig_ablation_bars():
    rows = []
    for kw in X.CARTPOLE_COMBOS:
        sm = _summary("CartPole-v1", kw)
        rows.append((sm["auc"].mean(), _kw_name(kw), sm))
    rows.sort(key=lambda r: r[0])
    names = [r[1] for r in rows]
    f1 = _hbar(names, [r[2]["auc"] for r in rows], "全程平均评估回报（越大越好）", "评估回报", pp.COLORS["primary"])
    f2 = _hbar(names, [r[2]["over"] for r in rows], "后半程过估计 Q − G（越接近 0 越好）", "Q − G",
               pp.COLORS["danger"], zero=True)
    f2.y_range = f1.y_range
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 5：Acrobot
# ---------------------------------------------------------------------------
def fig_acrobot():
    f = pp.make_figure("Acrobot：评估回报（贪心策略，3 回合平均）", "环境步数",
                       "评估回报（−500 = 一直没甩上去）", height=360, y_range=(-520, 90))
    names, aucs = [], []
    for kw, color in zip(X.ACROBOT_COMBOS, pp.PALETTE):
        steps, ret = _stack("Acrobot-v1", kw, "eval_return")
        name = _kw_name(kw)
        if name == "Double+Dueling+PER+3-step":
            name = "全部打开"
        width = 3.2 if name in ("DQN", "全部打开") else 1.8
        dash = "dashed" if name == "DQN" else "solid"
        line, band = pp.add_band(f, pp.band_data(steps, ret), color=color if name != "DQN" else "#3A4554",
                                 legend_label=name, line_width=width, line_dash=dash,
                                 alpha=0.10 if name in ("DQN", "全部打开") else 0.0)
        names.append(name)
        aucs.append(_summary("Acrobot-v1", kw)["auc"])
    f.legend.location = "top_left"
    f.legend.orientation = "horizontal"
    f.legend.label_text_font_size = "10px"
    f.legend.spacing = 2
    f.legend.glyph_width = 14
    f.legend.click_policy = "hide"
    order = np.argsort([a.mean() for a in aucs])
    fb = _hbar([names[i] for i in order], [aucs[i] for i in order], "全程平均评估回报（越大越好）", "评估回报",
               pp.COLORS["primary"], height=300)
    return row(f, fb, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 6：过估计专题：DQN vs Double DQN，奖励噪声开关
# ---------------------------------------------------------------------------
def fig_overestimation():
    def compute(noise):
        nz = 1.0 if noise == "σ = 1（期望不变）" else 0.0
        out = {"metrics": {}}
        for tag, dbl in (("dqn", False), ("ddqn", True)):
            kw = dict(double=dbl, reward_noise=nz)
            steps, qe = _stack("CartPole-v1", kw, "q_est")
            _, gt = _stack("CartPole-v1", kw, "g_true")
            out[f"q_{tag}"] = pp.band_data(steps, qe)
            out[f"g_{tag}"] = pp.band_data(steps, gt)
            out[f"o_{tag}"] = pp.band_data(steps, qe - gt)
            name = "DQN" if not dbl else "Double DQN"
            out["metrics"][f"{name} 后半程 Q − G"] = _summary("CartPole-v1", kw)["over"].mean()
            out["metrics"][f"{name} 全程平均回报"] = _summary("CartPole-v1", kw)["auc"].mean()
        return out

    grid = pp.ParamGrid([pp.Param("noise", ["无噪声", "σ = 1（期望不变）"], "训练奖励的噪声", default="无噪声")], compute,
                        metric_formats={"DQN 后半程 Q − G": "{:+.1f}", "Double DQN 后半程 Q − G": "{:+.1f}",
                                        "DQN 全程平均回报": "{:.0f}", "Double DQN 全程平均回报": "{:.0f}"})
    f1 = pp.make_figure("Q 估计（实线）与实际回报（虚线）", "环境步数", "折扣价值（γ = 0.99）", height=300)
    pp.add_band(f1, grid.source("q_dqn"), color=pp.COLORS["danger"], legend_label="DQN 的 Q")
    pp.add_band(f1, grid.source("g_dqn"), color=pp.COLORS["danger"], legend_label="DQN 的 G",
                line_dash="dashed", alpha=0.0)
    pp.add_band(f1, grid.source("q_ddqn"), color=pp.COLORS["primary"], legend_label="Double 的 Q")
    pp.add_band(f1, grid.source("g_ddqn"), color=pp.COLORS["primary"], legend_label="Double 的 G",
                line_dash="dashed", alpha=0.0)
    f1.legend.location = "top_left"
    f2 = pp.make_figure("过估计量 Q − G", "环境步数", "Q − G", height=300)
    pp.add_band(f2, grid.source("o_dqn"), color=pp.COLORS["danger"], legend_label="DQN")
    pp.add_band(f2, grid.source("o_ddqn"), color=pp.COLORS["primary"], legend_label="Double DQN")
    f2.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"))


# ---------------------------------------------------------------------------
# 图 7：Dueling 网络学到的 V 与 A
# ---------------------------------------------------------------------------
DUELING_KW = dict(double=True, dueling=True, n_step=3)


def dueling_rollout(steps=500, seed_idx=0, kw=None):
    import gymnasium as gym
    import torch

    kw = kw or DUELING_KW
    out = X.results("CartPole-v1", kw)[seed_idx]
    cfg = DQNConfig.for_env("CartPole-v1", **kw)
    net = load_model(cfg, out["model"], 4, 2)
    env = gym.make("CartPole-v1", disable_env_checker=True)
    obs, _ = env.reset(seed=4242)
    rec = {k: [] for k in ("t", "v", "a0", "a1", "theta", "x")}
    for t in range(steps):
        with torch.no_grad():
            q, v, a = net(torch.as_tensor(obs, dtype=torch.float32)[None], return_parts=True)
        rec["t"].append(t)
        rec["v"].append(float(v))
        a = a - a.mean()
        rec["a0"].append(float(a[0, 0]))
        rec["a1"].append(float(a[0, 1]))
        rec["theta"].append(float(np.degrees(obs[2])))
        rec["x"].append(float(obs[0]))
        obs, r, term, trunc, _ = env.step(int(q.argmax()))
        if term or trunc:
            break
    env.close()
    return {k: np.asarray(v) for k, v in rec.items()}


def fig_dueling():
    d = dueling_rollout()
    src = ColumnDataSource(data=d)
    f1 = pp.make_figure("V(s_t)：这个状态本身有多好", "时间步 t", "V", height=250)
    f1.line("t", "v", source=src, color=pp.COLORS["primary"], line_width=2)
    f2 = pp.make_figure("A(s_t, 向右推)（向左推的 A 是它的相反数）", "时间步 t", "A", height=250,
                        y_range=(-1.5, 1.5))
    f2.scatter("t", "a1", source=src, color=pp.COLORS["accent"], size=3)
    f2.add_layout(Span(location=0, dimension="width", line_color="#3A4554"))
    f2.x_range = f1.x_range
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 8：n 步回报的敏感性
# ---------------------------------------------------------------------------
def fig_nstep():
    def compute(n):
        kw = dict(n_step=n)
        steps, ret = _stack("CartPole-v1", kw, "eval_return")
        _, qe = _stack("CartPole-v1", kw, "q_est")
        _, gt = _stack("CartPole-v1", kw, "g_true")
        sm = _summary("CartPole-v1", kw)
        return {"ret": pp.band_data(steps, ret), "over": pp.band_data(steps, qe - gt),
                "metrics": {"全程平均评估回报": sm["auc"].mean(), "最后 3 次评估": sm["final"].mean(),
                            "后半程过估计 Q − G": sm["over"].mean()}}

    grid = pp.ParamGrid([pp.Param("n", X.NSTEP_VALUES, "n 步回报的 n", fmt="{:d}", default=3)], compute,
                        metric_formats={"全程平均评估回报": "{:.0f}", "最后 3 次评估": "{:.0f}",
                                        "后半程过估计 Q − G": "{:+.1f}"})
    f1 = pp.make_figure("评估回报（DQN + n 步）", "环境步数", "评估回报", height=280, y_range=(0, 520))
    pp.add_band(f1, grid.source("ret"))
    f2 = pp.make_figure("Q − G", "环境步数", "Q − G", height=280)
    pp.add_band(f2, grid.source("over"), color=pp.COLORS["danger"])
    f2.add_layout(Span(location=0, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                       line_width=2))
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"))
