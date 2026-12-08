"""第 01 课的交互图。每个 fig_* 返回一个 bokeh layout；正文里引用的数字放在 NUM 字典里。

计算全部调用 rlcourse/algos/bandits.py；10 臂测试台的结果经 rlcourse.common.cached 缓存到
course/.cache/01_bandits/（缓存键含算法名、超参数、环境设置、seed 列表）。
"""
from __future__ import annotations

import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FixedTicker, LabelSet, Legend, Span

import rl_page as pp
from rlcourse.algos.bandits import (BatchBernoulliBandit, BatchGaussianBandit, BetaThompson,
                                    EpsilonGreedy, UCB, beta_pdf, constant_step_weights,
                                    expected_eps_regret_slope, make_agent, multi_seed, run_bandit,
                                    track_drifting_arm)
from rlcourse.common import cached, pmap, spawn_seeds

SLUG = "01_bandits"
VERSION = 2            # 2：梯度赌博机第 1 步基线改为 R_1
N_SEEDS = 5            # 5 个 seed
N_TASKS = 400          # 每个 seed 随机生成 400 个 10 臂任务（合计 2000 个，与 Sutton & Barto 相同）
SEEDS = spawn_seeds(101, N_SEEDS)
C = pp.COLORS
P = pp.PALETTE

#: 环境设置。nonstat：所有 q* 从 0 出发做随机游走（步长标准差 0.01）
ENVS = {
    "stat": dict(steps=1000),
    "nonstat": dict(steps=3000, nonstationary_std=0.01),
    "stat_q4": dict(steps=1000, q_mean=4.0),
}
BIN = {"stat": 5, "nonstat": 15, "stat_q4": 5}   # 曲线按 BIN 步分箱平均后画（页面体积 ÷ BIN）
ENV_LABEL = {"平稳（1000 步）": "stat", "非平稳（3000 步）": "nonstat"}

NUM: dict = {}         # 正文里要引用的数字（由下面的计算填入）


def _key(params: dict):
    return tuple(sorted(params.items()))


# ---------------------------------------------------------------------------
# 10 臂测试台：统一入口（带缓存）+ 预计算（并行）
# ---------------------------------------------------------------------------
def testbed(agent: str, params: dict, env: str):
    """(算法, 超参数, 环境) -> dict(reward/optimal/regret: (5, T), tail_optimal: (5, 400))，带磁盘缓存。"""
    return cached(SLUG, "testbed", lambda: multi_seed(agent, dict(params), SEEDS, n_tasks=N_TASKS, **ENVS[env]),
                  version=VERSION, agent=agent, params=dict(params), env=ENVS[env], seeds=SEEDS,
                  n_tasks=N_TASKS)


EPS_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
STEP_LABELS = {"1/N（样本平均）": None, "常数 0.1": 0.1}
Q0_VALUES = [0.0, 1.0, 2.0, 5.0, 10.0]
C_VALUES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
GRAD_ALPHAS = [0.025, 0.05, 0.1, 0.2, 0.4]

#: 参数研究（Sutton & Barto 图 2.6）：横轴 log2 刻度
STUDY = {
    "ε-greedy（ε）": ("eps", "eps", [2.0 ** p for p in range(-7, -1)], {}),
    "梯度赌博机（α）": ("gradient", "alpha", [2.0 ** p for p in range(-5, 2)], {}),
    "UCB（c）": ("ucb", "c", [2.0 ** p for p in range(-4, 3)], {}),
    "乐观初值贪心（Q₁，α=0.1）": ("eps", "q0", [2.0 ** p for p in range(-2, 3)], {"eps": 0.0, "alpha": 0.1}),
}

#: 算法对比（第 5 节）
COMPARE = [
    ("ε-greedy ε=0.1，1/N", "eps", {"eps": 0.1}),
    ("ε-greedy ε=0.1，α=0.1", "eps", {"eps": 0.1, "alpha": 0.1}),
    ("乐观初值 Q₁=5，α=0.1", "eps", {"eps": 0.0, "alpha": 0.1, "q0": 5.0}),
    ("UCB c=2", "ucb", {"c": 2.0}),
    ("梯度赌博机 α=0.1", "gradient", {"alpha": 0.1}),
    ("Thompson 采样（高斯）", "gauss_ts", {}),
]


def all_specs():
    specs = []
    for env in ("stat", "nonstat"):
        for eps in EPS_VALUES:
            for alpha in STEP_LABELS.values():
                specs.append(("eps", _key({"eps": eps, "alpha": alpha}), env))
        for _, name, p in COMPARE:
            specs.append((name, _key(p), env))
        for name, pname, values, extra in STUDY.values():
            for v in values:
                specs.append((name, _key({**extra, pname: v}), env))
    for q0 in Q0_VALUES:
        specs.append(("eps", _key({"eps": 0.0, "alpha": 0.1, "q0": q0}), "stat"))
    specs.append(("eps", _key({"eps": 0.1, "alpha": 0.1, "q0": 0.0}), "stat"))
    for c in C_VALUES:
        specs.append(("ucb", _key({"c": c}), "stat"))
    for a in GRAD_ALPHAS:
        for b in (True, False):
            specs.append(("gradient", _key({"alpha": a, "baseline": b}), "stat_q4"))
    out, seen = [], set()
    for s in specs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def precompute(workers: int = 4):
    """把所有测试台配置并行算一遍（已有缓存的直接读）。在父进程做任何重计算之前调用。"""
    t0 = time.time()
    specs = all_specs()
    pmap(lambda s: (testbed(s[0], dict(s[1]), s[2]), None)[1], specs, workers=workers)
    print(f"[01_bandits] 测试台 {len(specs)} 个配置，用时 {time.time() - t0:.1f} s")


def _binned(env: str, runs: np.ndarray, cumulative: bool = False):
    """(n_seeds, T) -> 横轴（步数）与分箱后的 (n_seeds, T/B)。累计量取每箱末尾的值。"""
    B = BIN[env]
    n, T = runs.shape
    x = np.arange(B, T + 1, B, dtype=float)
    if cumulative:
        return x, runs[:, B - 1::B]
    return x - (B - 1) / 2, runs[:, : T // B * B].reshape(n, T // B, B).mean(axis=2)


def _bands(env: str, res: dict):
    xr, rr = _binned(env, res["reward"])
    xo, oo = _binned(env, res["optimal"] * 100)
    xg, gg = _binned(env, res["regret"], cumulative=True)
    return pp.band_data(xr, rr), pp.band_data(xo, oo), pp.band_data(xg, gg)


def _tail_reward(env: str, res: dict) -> np.ndarray:
    """每个 seed 的平均奖励：平稳取全部步数，非平稳取后一半（看"跟踪能力"）。"""
    r = res["reward"]
    return r.mean(axis=1) if env != "nonstat" else r[:, r.shape[1] // 2:].mean(axis=1)


def _fmt_range(v: np.ndarray, fmt="{:.2f}") -> str:
    return f"{fmt.format(v.mean())}（{fmt.format(v.min())}~{fmt.format(v.max())}）"


def _curve_figs(height=250, x_label="拉杆次数（环境步数）"):
    f1 = pp.make_figure("平均奖励（每 5 步分箱平均）", x_label, "每步奖励", height=height)
    f2 = pp.make_figure("选中最优臂的比例", x_label, "%", height=height, y_range=(0, 100))
    return f1, f2


# ---------------------------------------------------------------------------
# 图 1（直觉）：通勤路线
# ---------------------------------------------------------------------------
ROUTES = [("A 环城高速", 32.0, 9.0), ("B 主干道", 30.0, 4.0), ("C 老城小路", 27.0, 6.0), ("D 地铁+步行", 35.0, 2.0)]
DAYS = 100


def _route_bandit(R, rng):
    return BatchGaussianBandit(k=4, R=R, rng=rng, q_true=[-m for _, m, _ in ROUTES],
                               reward_std=[s for _, _, s in ROUTES])


def fig_routes():
    t = np.linspace(10, 60, 300)
    f = pp.make_figure("四条路线的通勤时间分布（真实情况，你事先不知道）", "通勤时间（分钟）", "概率密度", height=260)
    for i, (name, m, s) in enumerate(ROUTES):
        f.line(t, np.exp(-0.5 * ((t - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=P[i], line_width=2.4,
               legend_label=f"{name}：平均 {m:.0f} 分钟，标准差 {s:.0f}")
    f.legend.location = "top_right"
    f.legend.label_text_font_size = "11px"
    return f


def route_stats(eps: float, n_runs: int = 2000):
    """2000 个"平行世界"的你各自通勤 100 天：最后 20 天主要走的不是最快路线的比例、平均通勤时间。"""
    def compute():
        rng = np.random.default_rng(7)
        bandit = _route_bandit(n_runs, rng)
        agent = EpsilonGreedy(4, n_runs, eps=eps)
        out = run_bandit(agent, bandit, DAYS, rng)
        wrong = (out["optimal"][:, -20:].mean(axis=1) < 0.5).mean()
        return {"wrong": float(wrong), "minutes": float(-out["reward"].mean())}
    return cached(SLUG, "routes", compute, version=VERSION, eps=eps, n=n_runs, days=DAYS, routes=ROUTES)


def fig_route_play():
    names = [r[0] for r in ROUTES]

    def compute(strategy, world):
        eps = 0.0 if strategy.startswith("纯贪心") else 0.1
        rng = np.random.default_rng(1000 + world)
        bandit = _route_bandit(1, rng)
        agent = EpsilonGreedy(4, 1, eps=eps)
        days, choice, minutes, Q = [], [], [], []
        for d in range(DAYS):
            a = agent.act(rng)
            r = bandit.pull(a)
            agent.update(a, r)
            days.append(d + 1)
            choice.append(int(a[0]))
            minutes.append(-r[0])
            Q.append(-agent.Q[0].copy())
        Q = np.array(Q)
        Q[Q == 0] = np.nan                       # 还没走过的路线：没有估计
        ch = np.array(choice)
        res = {
            "pick": {"day": days, "route": ch, "min": minutes, "color": [P[c] for c in ch]},
            "metrics": {"100 天平均通勤": f"{np.mean(minutes):.1f} 分钟",
                        "走最快路线 C 的天数": f"{int((ch == 2).sum())} 天",
                        "最后 20 天主要走": names[np.bincount(ch[-20:], minlength=4).argmax()]},
        }
        for i in range(4):
            res[f"q{i}"] = {"day": days, "q": Q[:, i]}
        return res

    grid = pp.ParamGrid([
        pp.Param("strategy", ["纯贪心（每天走估计最快的）", "ε-greedy（ε = 0.1）"], "策略", default="纯贪心（每天走估计最快的）"),
        pp.Param("world", list(range(1, 9)), "平行世界编号（随机种子）", fmt="{:d}", default=7),
    ], compute)
    f1 = pp.make_figure("每天走了哪条路（点的高度 = 当天实际用时）", "第几天", "当天通勤（分钟）", height=250)
    f1.scatter("day", "min", source=grid.source("pick"), color="color", size=6, alpha=0.85)
    f2 = pp.make_figure("你心里对每条路线的估计 Q（平均用时）", "第几天", "估计的平均用时（分钟）", height=250,
                        y_range=(10, 48))
    items = []
    for i, (name, m, _) in enumerate(ROUTES):
        ln = f2.line("day", "q", source=grid.source(f"q{i}"), color=P[i], line_width=2.2)
        f2.add_layout(Span(location=m, dimension="width", line_color=P[i], line_dash="dashed", line_alpha=0.5))
        items.append((name, [ln]))
    leg = Legend(items=items, orientation="horizontal", label_text_font_size="11px", location="center")
    f2.add_layout(leg, "below")
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 2（原理）：步长 = 每个历史奖励的权重
# ---------------------------------------------------------------------------
def fig_weights():
    n = 20

    def compute(alpha):
        w = constant_step_weights(n, alpha)
        return {"w": {"i": np.arange(1, n + 1), "w": w},
                "metrics": {"最新一次 r₂₀ 的权重": f"{w[-1]:.3f}", "最老一次 r₁ 的权重": f"{w[0]:.4f}",
                            "初值 Q₁ 剩余权重 (1−α)²⁰": f"{(1 - alpha) ** n:.3f}"}}

    grid = pp.ParamGrid([pp.Param("alpha", [0.05, 0.1, 0.2, 0.3, 0.5], "常数步长 α", default=0.1)], compute)
    f = pp.make_figure("Q₂₁ 中每次奖励的权重（第 1 次 … 第 20 次）", "第 i 次拉杆的奖励 rᵢ", "权重", height=250)
    f.vbar(x="i", top="w", width=0.7, source=grid.source("w"), color=C["primary"], alpha=0.85,
           legend_label="常数步长 α：α(1−α)ⁿ⁻ⁱ")
    f.line(np.arange(1, n + 1), np.full(n, 1 / n), color=C["accent"], line_width=2.5, line_dash="dashed",
           legend_label="样本平均 1/n：每次都是 0.05")
    f.legend.location = "top_left"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 3（原理）：非平稳臂的跟踪
# ---------------------------------------------------------------------------
TRACK = dict(steps=600, drift_std=0.08, reward_std=1.0)


def fig_tracking():
    alphas = [0.02, 0.05, 0.1, 0.2, 0.5]
    seeds = list(range(20))

    def err_stats(alpha):
        def compute():
            errs = []
            for s in seeds:
                q, _, est = track_drifting_arm([alpha], seed=s, **TRACK)
                errs.append(np.sqrt(np.mean((est[alpha][300:] - q[300:]) ** 2)))
            return np.array(errs)
        return cached(SLUG, "track", compute, version=VERSION, alpha=alpha, seeds=seeds, **TRACK)

    e_sample = err_stats(None)
    NUM["track_rmse_sample"] = e_sample.mean()

    def compute(alpha):
        q, r, est = track_drifting_arm([None, alpha], seed=3, **TRACK)
        e = err_stats(alpha)
        n = np.arange(1, len(q) + 1)
        NUM.setdefault("track_rmse", {})[alpha] = e.mean()
        return {"q": {"n": n, "q": q, "r": r}, "est": {"n": n, "s": est[None], "a": est[alpha]},
                "metrics": {"常数 α 的跟踪误差 RMSE（20 seed）": _fmt_range(e),
                            "1/n 的跟踪误差 RMSE（20 seed）": _fmt_range(e_sample)}}

    grid = pp.ParamGrid([pp.Param("alpha", alphas, "常数步长 α", default=0.1)], compute)
    f = pp.make_figure("一个“会变”的臂：真实平均奖励 q* 在缓慢漂移", "拉杆次数", "奖励", height=300)
    f.scatter("n", "r", source=grid.source("q"), color=C["ref"], size=2.5, alpha=0.5, legend_label="每次拉到的奖励 r")
    f.line("n", "q", source=grid.source("q"), color="#17202B", line_width=2, legend_label="真实 q*（智能体看不到）")
    f.line("n", "s", source=grid.source("est"), color=C["danger"], line_width=2.2, legend_label="样本平均（步长 1/n）")
    f.line("n", "a", source=grid.source("est"), color=C["primary"], line_width=2.2, legend_label="常数步长 α")
    f.legend.location = "top_left"
    f.legend.label_text_font_size = "11px"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 4（原理）：乐观初值
# ---------------------------------------------------------------------------
def fig_optimistic():
    ref = testbed("eps", {"eps": 0.1, "alpha": 0.1, "q0": 0.0}, "stat")
    ref_r, ref_o, _ = _bands("stat", ref)

    def compute(q0):
        res = testbed("eps", {"eps": 0.0, "alpha": 0.1, "q0": q0}, "stat")
        r, o, _ = _bands("stat", res)
        return {"r": r, "o": o, "metrics": {
            "1000 步平均奖励": _fmt_range(res["reward"].mean(axis=1)),
            "最后 200 步选中最优臂": _fmt_range(res["optimal"][:, -200:].mean(axis=1) * 100, "{:.0f}%"),
            "前 10 步选中最优臂": f"{res['optimal'][:, :10].mean() * 100:.0f}%"}}

    grid = pp.ParamGrid([pp.Param("q0", Q0_VALUES, "初始估计 Q₁（ε = 0，α = 0.1）", default=5.0)], compute)
    f1, f2 = _curve_figs()
    for f, src, refb in ((f1, "r", ref_r), (f2, "o", ref_o)):
        pp.add_band(f, refb, color=C["muted"], legend_label="对照：ε=0.1，Q₁=0", line_dash="dashed", alpha=0.12)
        pp.add_band(f, grid.source(src), color=C["primary"], legend_label="贪心 + 初值 Q₁")
        f.legend.location = "bottom_right"
    o = testbed("eps", {"eps": 0.0, "alpha": 0.1, "q0": 5.0}, "stat")["optimal"].mean(axis=0)
    NUM["opt_spike_step"] = int(np.argmax(o[:30]) + 1)
    NUM["opt_spike_val"] = float(o[:30].max() * 100)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 5（原理）：UCB 置信上界快照
# ---------------------------------------------------------------------------
def fig_ucb_snapshot():
    ts = [10, 30, 100, 300, 1000]
    cs = [0.5, 1.0, 2.0]

    def snapshots(c):
        def compute():
            rng = np.random.default_rng(42)
            bandit = BatchGaussianBandit(10, 1, rng)
            agent = UCB(10, 1, c=c)
            snaps = {}
            for t in range(1, max(ts) + 1):
                a = agent.act(rng)
                agent.update(a, bandit.pull(a))
                if t in ts:
                    agent_t = agent.t
                    snaps[t] = dict(Q=agent.Q[0].copy(), N=agent.N[0].copy(), t=agent_t,
                                    bonus=(c * np.sqrt(np.log(agent_t + 1) / agent.N[0])))
            return bandit.q_true[0].copy(), snaps
        return cached(SLUG, "ucb_snap", compute, version=VERSION, c=c, ts=ts)

    def compute(c, t):
        q, snaps = snapshots(c)
        s = snaps[t]
        x = np.arange(1, 11)
        best = int(np.argmax(s["Q"] + s["bonus"]))
        return {"bars": {"x": x, "Q": s["Q"], "U": s["Q"] + s["bonus"], "N": [f"N={int(n)}" for n in s["N"]],
                         "q": q, "color": [C["accent"] if i == best else C["primary"] for i in range(10)]},
                "metrics": {"下一步要拉的臂（上界最高）": f"第 {best + 1} 号",
                            "真正最好的臂": f"第 {int(np.argmax(q)) + 1} 号",
                            "最好的臂被拉次数占比": f"{s['N'][int(np.argmax(q))] / t * 100:.0f}%"}}

    grid = pp.ParamGrid([pp.Param("c", cs, "探索系数 c", default=2.0),
                         pp.Param("t", ts, "已经拉了 t 次", fmt="{:d}", default=100)], compute)
    src = grid.source("bars")
    f = pp.make_figure("每个臂：估计 Q（方块）、置信上界 Q + c√(ln t / N)（竖线顶端）、真实 q*（菱形）",
                       "臂编号", "价值", height=330, x_range=(0.4, 10.6), y_range=(-5.0, 6.0))
    f.segment(x0="x", y0="Q", x1="x", y1="U", source=src, color="color", line_width=6, alpha=0.45)
    f.scatter("x", "Q", source=src, marker="square", size=12, color="color", legend_label="估计 Q(a)")
    f.scatter("x", "q", source=src, marker="diamond", size=13, fill_color="white", line_color="#17202B",
              line_width=1.8, legend_label="真实 q*(a)")
    f.add_layout(LabelSet(x="x", y="U", text="N", source=src, text_font_size="10px", text_align="center",
                          y_offset=6, text_color="#3A4554"))
    f.xaxis.ticker = FixedTicker(ticks=list(range(1, 11)))
    f.legend.location = "bottom_left"
    return grid.layout(f, ncols=2)


def fig_ucb_grid():
    ref = testbed("eps", {"eps": 0.1, "alpha": None}, "stat")
    ref_r, ref_o, _ = _bands("stat", ref)

    def compute(c):
        res = testbed("ucb", {"c": c}, "stat")
        r, o, _ = _bands("stat", res)
        return {"r": r, "o": o, "metrics": {
            "1000 步平均奖励": _fmt_range(res["reward"].mean(axis=1)),
            "最后 200 步选中最优臂": _fmt_range(res["optimal"][:, -200:].mean(axis=1) * 100, "{:.0f}%"),
            "1000 步累计后悔值": _fmt_range(res["regret"][:, -1], "{:.0f}")}}

    grid = pp.ParamGrid([pp.Param("c", C_VALUES, "UCB 探索系数 c", default=2.0)], compute)
    f1, f2 = _curve_figs()
    for f, src, refb in ((f1, "r", ref_r), (f2, "o", ref_o)):
        pp.add_band(f, refb, color=C["muted"], legend_label="对照：ε-greedy ε=0.1", line_dash="dashed", alpha=0.12)
        pp.add_band(f, grid.source(src), color=C["primary"], legend_label="UCB")
        f.legend.location = "bottom_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 6（原理）：梯度赌博机，有无基线
# ---------------------------------------------------------------------------
def fig_gradient():
    def compute(alpha):
        out = {}
        mets = {}
        for tag, b in (("b", True), ("n", False)):
            res = testbed("gradient", {"alpha": alpha, "baseline": b}, "stat_q4")
            _, o, _ = _bands("stat_q4", res)
            out[tag] = o
            mets[("有基线" if b else "无基线") + "：最后 200 步选中最优臂"] = _fmt_range(
                res["optimal"][:, -200:].mean(axis=1) * 100, "{:.0f}%")
        out["metrics"] = mets
        return out

    grid = pp.ParamGrid([pp.Param("alpha", GRAD_ALPHAS, "梯度赌博机步长 α", default=0.1)], compute)
    f = pp.make_figure("选中最优臂的比例（所有 q* 整体加了 4：q*(a) ~ N(4, 1)）", "拉杆次数（环境步数）", "%",
                       height=280, y_range=(0, 100))
    pp.add_band(f, grid.source("b"), color=C["primary"], legend_label="有基线 b = 平均奖励")
    pp.add_band(f, grid.source("n"), color=C["danger"], legend_label="无基线 b = 0")
    f.legend.location = "bottom_right"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 7（原理）：Beta 分布与 Thompson 采样
# ---------------------------------------------------------------------------
BETA_P = [0.60, 0.75]   # 两条路线的真实准时率


def fig_beta():
    days_values = [0, 1, 2, 3, 5, 10, 20, 50, 100]
    rng = np.random.default_rng(12)
    outcomes = (rng.random((2, max(days_values))) < np.array(BETA_P)[:, None]).astype(int)
    x = np.linspace(0.0, 1.0, 301)
    xf = np.linspace(0.0, 1.0, 20001)      # 算 P(θ_C > θ_B) 用的细网格
    labels = ["路线 B（真实准时率 0.60）", "路线 C（真实准时率 0.75）"]

    def compute(n):
        out, mets = {}, {}
        params = []
        for i in range(2):
            s = int(outcomes[i, :n].sum())
            a, b = 1 + s, 1 + n - s
            params.append((a, b))
            out[f"p{i}"] = {"x": x, "y": beta_pdf(x, a, b)}
            mets[f"{'BC'[i]}：准时 {s} / {n} 次 → Beta({a}, {b})"] = f"均值 {a / (a + b):.2f}"
        # P(θ_C > θ_B) = ∫ p_C(θ) · P(θ_B < θ) dθ（数值积分，精确到 0.1%）
        cdf_b = np.cumsum(beta_pdf(xf, *params[0])) * (xf[1] - xf[0])
        p_c = float(np.trapz(beta_pdf(xf, *params[1]) * cdf_b, xf) * 100)
        mets["Thompson 采样选 C 的概率 P(θ_C > θ_B)"] = f"{p_c:.0f}%"
        NUM[("beta", n)] = (int(outcomes[0, :n].sum()), int(outcomes[1, :n].sum()), p_c)
        out["metrics"] = mets
        return out

    grid = pp.ParamGrid([pp.Param("n", days_values, "每条路线各走了几天", fmt="{:d}", default=5)], compute)
    f = pp.make_figure("对“准时率”的信念：Beta 后验分布", "准时率 θ", "概率密度", height=280, x_range=(0, 1))
    for i in range(2):
        src = grid.source(f"p{i}")
        f.varea(x="x", y1=0, y2="y", source=src, fill_color=P[i + 1], fill_alpha=0.18)
        f.line("x", "y", source=src, color=P[i + 1], line_width=2.4, legend_label=labels[i])
        f.add_layout(Span(location=BETA_P[i], dimension="height", line_color=P[i + 1], line_dash="dashed"))
    f.legend.location = "top_left"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 8（交互仿真）：ε × 步长 × 平稳/非平稳
# ---------------------------------------------------------------------------
def fig_eps_grid():
    def compute(eps, step, env):
        e = ENV_LABEL[env]
        res = testbed("eps", {"eps": eps, "alpha": STEP_LABELS[step]}, e)
        r, o, g = _bands(e, res)
        tail = "后 1500 步" if e == "nonstat" else "全部 1000 步"
        return {"r": r, "o": o, "g": g, "metrics": {
            f"{tail}平均奖励": _fmt_range(_tail_reward(e, res)),
            "最后 200 步选中最优臂": _fmt_range(res["optimal"][:, -200:].mean(axis=1) * 100, "{:.0f}%"),
            "累计后悔值（终点）": _fmt_range(res["regret"][:, -1], "{:.0f}")}}

    grid = pp.ParamGrid([
        pp.Param("eps", EPS_VALUES, "探索率 ε", default=0.1),
        pp.Param("step", list(STEP_LABELS), "步长", widget="select", default="1/N（样本平均）"),
        pp.Param("env", list(ENV_LABEL), "问题类型", widget="select", default="平稳（1000 步）"),
    ], compute)
    f1, f2 = _curve_figs(height=240)
    f1.title.text = "平均奖励（分箱平均）"
    f3 = pp.make_figure("累计后悔值 Σ[q*(a*) − q*(Aₜ)]", "拉杆次数（环境步数）", "累计后悔值", height=240)
    for f, s, col in ((f1, "r", C["primary"]), (f2, "o", C["accent"]), (f3, "g", C["danger"])):
        pp.add_band(f, grid.source(s), color=col)
    return grid.layout(row(f1, f2, f3, sizing_mode="stretch_width"), ncols=3)


# ---------------------------------------------------------------------------
# 图 9（交互仿真）：算法对比
# ---------------------------------------------------------------------------
def fig_compare():
    def compute(env):
        e = ENV_LABEL[env]
        out, mets = {}, {}
        for j, (label, name, p) in enumerate(COMPARE):
            res = testbed(name, p, e)
            r, o, g = _bands(e, res)
            out[f"r{j}"], out[f"o{j}"], out[f"g{j}"] = r, o, g
            mets[label] = f"{_tail_reward(e, res).mean():.2f}"
        out["metrics"] = mets
        return out

    grid = pp.ParamGrid([pp.Param("env", list(ENV_LABEL), "问题类型", widget="select", default="平稳（1000 步）")], compute)
    f1 = pp.make_figure("平均奖励（分箱平均）", "拉杆次数（环境步数）", "每步奖励", height=280)
    f2 = pp.make_figure("选中最优臂的比例", "拉杆次数（环境步数）", "%", height=280, y_range=(0, 100))
    f3 = pp.make_figure("累计后悔值", "拉杆次数（环境步数）", "累计后悔值", height=410)
    items = []
    for j, (label, _, _) in enumerate(COMPARE):
        for f, s in ((f1, "r"), (f2, "o")):
            pp.add_band(f, grid.source(f"{s}{j}"), color=P[j], alpha=0.12, line_width=1.8)
        ln, _ = pp.add_band(f3, grid.source(f"g{j}"), color=P[j], alpha=0.12, line_width=1.8)
        items.append((label, [ln]))
    # 图例放在图下方：放右侧时手机宽度下绘图区只剩几十像素
    f3.add_layout(Legend(items=items, label_text_font_size="11px"), "below")
    return column(grid.controls(ncols=1), row(f1, f2, sizing_mode="stretch_width"), f3,
                  sizing_mode="stretch_width")


def compare_numbers():
    """正文用：ε-greedy 后悔值斜率的理论值与实测值。"""
    q = np.concatenate([BatchGaussianBandit(10, N_TASKS, np.random.default_rng(s)).q_true for s in SEEDS])
    NUM["eps_slope_theory"] = expected_eps_regret_slope(q, 0.1)
    NUM["mean_gap"] = float((q.max(axis=1, keepdims=True) - q).mean())
    NUM["mean_best"] = float(q.max(axis=1).mean())
    res = testbed("eps", {"eps": 0.1, "alpha": None}, "stat")
    g = res["regret"].mean(axis=0)
    NUM["eps_slope_meas"] = float((g[-1] - g[-501]) / 500)
    for j, (label, name, p) in enumerate(COMPARE):
        for e in ("stat", "nonstat"):
            NUM[("cmp", j, e)] = float(_tail_reward(e, testbed(name, p, e)).mean())
            NUM[("cmp_regret", j, e)] = float(testbed(name, p, e)["regret"][:, -1].mean())
    for e in ("stat", "nonstat"):
        for eps in EPS_VALUES:
            for sl, a in STEP_LABELS.items():
                res = testbed("eps", {"eps": eps, "alpha": a}, e)
                NUM[("eps", eps, a, e)] = float(_tail_reward(e, res).mean())
                NUM[("eps_opt", eps, a, e)] = float(res["optimal"][:, -200:].mean() * 100)
    for q0 in Q0_VALUES:
        NUM[("opt", q0)] = float(testbed("eps", {"eps": 0.0, "alpha": 0.1, "q0": q0}, "stat")["reward"].mean())
    for c in C_VALUES:
        NUM[("ucb", c)] = float(testbed("ucb", {"c": c}, "stat")["reward"].mean())
    for a in GRAD_ALPHAS:
        for b in (True, False):
            NUM[("grad", a, b)] = float(
                testbed("gradient", {"alpha": a, "baseline": b}, "stat_q4")["optimal"][:, -200:].mean() * 100)


# ---------------------------------------------------------------------------
# 图 10（调参）：参数研究
# ---------------------------------------------------------------------------
def _pow2_label(v):
    p = int(round(np.log2(v)))
    return str(2 ** p) if p >= 0 else f"1/{2 ** (-p)}"


def fig_param_study():
    def compute(env):
        e = ENV_LABEL[env]
        out, mets = {}, {}
        for j, (label, (name, pname, values, extra)) in enumerate(STUDY.items()):
            runs = np.stack([_tail_reward(e, testbed(name, {**extra, pname: v}, e)) for v in values], axis=1)
            out[f"s{j}"] = pp.band_data(np.log2(values), runs)
            best = int(np.argmax(runs.mean(axis=0)))
            sym = {"eps": "ε", "alpha": "α", "c": "c", "q0": "Q₁"}[pname]
            mets[label.split("（")[0] + " 最佳"] = f"{sym} = {_pow2_label(values[best])}：{runs.mean(axis=0)[best]:.2f}"
            NUM[("study", label, e)] = (values[best], float(runs.mean(axis=0)[best]))
        ts = _tail_reward(e, testbed("gauss_ts", {}, e))
        out["ts"] = {"x": [-7.5, 2.5], "y": [ts.mean()] * 2}
        mets["Thompson（无超参）"] = f"{ts.mean():.2f}"
        out["metrics"] = mets
        return out

    grid = pp.ParamGrid([pp.Param("env", list(ENV_LABEL), "问题类型", widget="select", default="平稳（1000 步）")], compute)
    f = pp.make_figure("参数研究：平均奖励 vs 超参数（平稳：1000 步平均；非平稳：后 1500 步平均）",
                       "超参数取值 ε / α / c / Q₁（对数刻度）", "平均奖励", height=440, x_range=(-7.5, 2.5))
    for j, label in enumerate(STUDY):
        pp.add_band(f, grid.source(f"s{j}"), color=P[[0, 4, 3, 1][j]], legend_label=label, alpha=0.2)
        f.scatter("x", "mean", source=grid.source(f"s{j}"), color=P[[0, 4, 3, 1][j]], size=6)
    f.line("x", "y", source=grid.source("ts"), color=P[5], line_dash="dashed", line_width=2,
           legend_label="Thompson 采样（高斯，无需调参）")
    ticks = list(range(-7, 3))
    f.xaxis.ticker = FixedTicker(ticks=ticks)
    f.xaxis.major_label_overrides = {t: _pow2_label(2.0 ** t) for t in ticks}
    f.legend.label_text_font_size = "11px"
    f.add_layout(f.legend[0], "below")       # 放右侧时手机宽度下绘图区会被挤成一条
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 11（调参）：只看平均值会掩盖什么——每个任务的最终表现分布
# ---------------------------------------------------------------------------
def fig_lockin():
    cases = [("纯贪心 ε=0", "eps", {"eps": 0.0, "alpha": None}, C["danger"]),
             ("ε-greedy ε=0.1", "eps", {"eps": 0.1, "alpha": None}, C["primary"]),
             ("UCB c=2", "ucb", {"c": 2.0}, C["accent"])]
    edges = np.linspace(0, 1, 11)
    f = pp.make_figure("2000 个任务各自“最后 200 步选中最优臂的比例”的分布", "最后 200 步选中最优臂的比例",
                       "任务占比 %", height=280)
    w = 0.1 / 3.4
    for j, (label, name, p, col) in enumerate(cases):
        tail = testbed(name, p, "stat")["tail_optimal"].ravel()
        h, _ = np.histogram(tail, bins=edges)
        h = h / len(tail) * 100
        f.vbar(x=edges[:-1] + 0.05 + (j - 1) * w, top=h, width=w * 0.92, color=col, alpha=0.85, legend_label=label)
        NUM[("lock", label)] = (float((tail < 0.1).mean() * 100), float((tail > 0.9).mean() * 100))
    f.xaxis.ticker = FixedTicker(ticks=list(edges))
    f.legend.location = "top_center"
    return f


# ---------------------------------------------------------------------------
# 图 12（工程实践）：A/B 测试 vs 赌博机——在线选标定参数
# ---------------------------------------------------------------------------
AB_CASES = {
    "差距大：最好 0.90，其余 0.78~0.84": [0.80, 0.84, 0.78, 0.90, 0.82],
    "差距小：最好 0.86，次好 0.85": [0.80, 0.85, 0.78, 0.86, 0.83],
}
AB_STEPS = 5000
AB_POLICIES = [
    ("A/B 测试：每组 100 次后全量", "etc", {"m": 100}),
    ("A/B 测试：每组 400 次后全量", "etc", {"m": 400}),
    ("ε-greedy ε=0.1", "eps", {"eps": 0.1}),
    ("UCB c=0.5", "ucb", {"c": 0.5}),
    ("Thompson（Beta）", "beta_ts", {}),
]


def _ab_run(probs, name, params):
    def compute():
        res = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            bandit = BatchBernoulliBandit(probs, R=N_TASKS, rng=rng)
            agent = make_agent(name, len(probs), N_TASKS, **params)
            out = run_bandit(agent, bandit, AB_STEPS, rng)
            res.append({"regret": np.cumsum(out["regret"], axis=1).mean(axis=0),
                        "optimal": out["optimal"].mean(axis=0),
                        "final_right": out["optimal"][:, -100:].mean()})
        return {k: np.stack([r[k] for r in res]) for k in res[0]}
    return cached(SLUG, "ab", compute, version=VERSION, probs=probs, agent=name, params=params,
                  steps=AB_STEPS, seeds=SEEDS, n=N_TASKS)


def precompute_ab(workers: int = 4):
    jobs = [(p, n, prm) for p in AB_CASES.values() for _, n, prm in AB_POLICIES]
    pmap(lambda j: (_ab_run(*j), None)[1], jobs, workers=workers)


def fig_ab():
    B = 25
    x = np.arange(B, AB_STEPS + 1, B, dtype=float)

    def compute(case):
        probs = AB_CASES[case]
        out, mets = {}, {}
        for j, (label, name, p) in enumerate(AB_POLICIES):
            res = _ab_run(probs, name, p)
            out[f"g{j}"] = pp.band_data(x, res["regret"][:, B - 1::B])
            mets[label] = f"损失 {res['regret'][:, -1].mean():.0f} 次 / 选对 {res['final_right'].mean() * 100:.0f}%"
            NUM[("ab", case, label)] = (float(res["regret"][:, -1].mean()), float(res["final_right"].mean() * 100))
        out["metrics"] = mets
        return out

    grid = pp.ParamGrid([pp.Param("case", list(AB_CASES), "候选参数之间的差距", widget="select", default=list(AB_CASES)[0])], compute)
    f = pp.make_figure("5 组候选标定参数、5000 次行程：累计“多出来的接管次数”（期望后悔值）",
                       "行程数", "累计后悔值（次）", height=320)
    for j, (label, _, _) in enumerate(AB_POLICIES):
        pp.add_band(f, grid.source(f"g{j}"), color=P[j], legend_label=label, alpha=0.15, line_width=2)
    f.legend.location = "top_left"
    f.legend.label_text_font_size = "11px"
    return grid.layout(f, ncols=1)
