"""第 07 课的交互图与页面上用到的数字。每个 fig_* 返回一个 bokeh layout，build_page.py 只排版文字。

全部数字由 rlcourse/algos/function_approx.py 计算；训练结果经 cached() 缓存到 course/.cache/07_function_approx/。
并行部分（pmap）在 prepare() 里一次性跑完，ParamGrid 的 compute 只读缓存。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import FixedTicker, Arrow, ColorBar, ColumnDataSource, CustomJS, LabelSet, LinearColorMapper, VeeHead

import rl_page as pp
from rlcourse.algos import function_approx as fa
from rlcourse.common import cached, moving_average, pmap, spawn_seeds

SLUG = "07_function_approx"
WORKERS = 4
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# =============================================================================
# 随机游走：公共量（父进程算一次，fork 后子进程直接继承）
# =============================================================================
RW = fa.RandomWalk(1000, 100)
RW_P, RW_R = RW.matrices()
RW_V = RW.true_values()
RW_MU = RW.on_policy_distribution()
RW_STATES = np.arange(1, RW.n + 1)

FEAT_NAMES = {"aggregation": "状态聚合", "polynomial": "多项式", "rbf": "RBF（高斯基）", "tile": "瓦片编码（8 层）"}
FEAT_BY_LABEL = {v: k for k, v in FEAT_NAMES.items()}
RW_RES = [5, 10, 20, 50]
RW_ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
RW_METHODS = {"td": "半梯度 TD(0)", "mc": "梯度 MC"}
RW_METHOD_BY_LABEL = {v: k for k, v in RW_METHODS.items()}
RW_EPISODES = 500
RW_EVAL = 10
RW_SEEDS = spawn_seeds(707, 5)

_X_CACHE = {}


def features(kind, k):
    if (kind, k) not in _X_CACHE:
        _X_CACHE[(kind, k)] = fa.make_features(kind, RW.n, k)
    return _X_CACHE[(kind, k)]


def rw_reference(kind, k):
    """该特征下的最小 VE 解与 TD 不动点。"""
    X = features(kind, k)
    wb = fa.best_weights(X, RW_V, RW_MU)
    wt = fa.td_fixed_point(X, RW_P, RW_R, RW_MU)
    return {"w_best": wb, "w_td": wt, "ve_best": fa.value_error(X, wb, RW_V, RW_MU),
            "ve_td": fa.value_error(X, wt, RW_V, RW_MU), "d": X.shape[1]}


def _rw_one(task):
    kind, k, method, alpha, seed = task

    def run():
        out = fa.run_prediction(RW, features(kind, k), method, alpha, RW_EPISODES, seed, RW_V, RW_MU,
                                eval_every=RW_EVAL)
        return {"ve": out["ve"].astype(np.float64), "w": out["w"], "diverged": out["diverged"]}

    return cached(SLUG, "rw", run, version=2, kind=kind, k=k, method=method, alpha=alpha, seed=seed,
                  episodes=RW_EPISODES, eval_every=RW_EVAL)


# =============================================================================
# 山地车
# =============================================================================
MC_TILINGS = [1, 2, 4, 8, 16]
MC_TILES = [4, 8, 16]
MC_ALPHAS = [0.1, 0.2, 0.5, 1.0]
MC_EPISODES = 200
MC_MAX_STEPS = 2000
MC_SEEDS = spawn_seeds(77, 5)
MC_GRID = 30
MC_SNAPS = (1, 12, 50, 200)
MC_DEFAULT = (8, 8, 0.5)


def _mc_one(task):
    nt, ntiles, alpha, seed = task

    def run():
        out = fa.sarsa_mountain_car(nt, ntiles, alpha, MC_EPISODES, seed, max_steps=MC_MAX_STEPS,
                                    snapshot_episodes=MC_SNAPS, grid_n=MC_GRID)
        roll = fa.greedy_rollout(out["w"], nt, ntiles, -0.5, 0.0, max_steps=400)
        return {"steps": out["steps"], "ctg": out["snapshots"][MC_EPISODES],
                "snapshots": out["snapshots"], "roll": roll, "n_features": out["n_features"]}

    return cached(SLUG, "mc", run, version=2, nt=nt, ntiles=ntiles, alpha=alpha, seed=seed,
                  episodes=MC_EPISODES, max_steps=MC_MAX_STEPS, grid=MC_GRID, snaps=MC_SNAPS)


# 练习 10：ε = 0.1、每块瓦片初值 0 与 −100（q̂ 初值 = 8 × −100 = −800）的对比，8 层 8×8，α = 0.5
PESS_INITS = (0.0, -100.0)
PESS_EPS = 0.1
PESS_EPISODES = 100
PESS_SEEDS = spawn_seeds(1010, 3)


def _pess_one(task):
    w_init, seed = task

    def run():
        return fa.sarsa_mountain_car(*MC_DEFAULT, PESS_EPISODES, seed, max_steps=MC_MAX_STEPS, eps=PESS_EPS,
                                     w_init=w_init)["steps"]

    return cached(SLUG, "pess", run, version=1, w_init=w_init, seed=seed, eps=PESS_EPS, episodes=PESS_EPISODES,
                  cfg=MC_DEFAULT, max_steps=MC_MAX_STEPS)


# =============================================================================
# Baird
# =============================================================================
BD_KINDS = {"linear": "线性特征（8 个权重）", "tabular": "表格（7 个权重）"}
BD_DISTS = {"off": "离策略：按行为策略 b 的分布", "on": "同策略：按目标策略 π 的分布"}
BD_GAMMAS = [0.0, 0.5, 0.9, 0.99]
BD_ALGOS = {"td": "半梯度 TD", "tdc": "TDC（梯度 TD）"}
BD_STEPS = 2000
BD_ALPHA = {"td": 0.01, "tdc": 0.005}
BD_BETA = 0.05
BD_SEEDS = spawn_seeds(11, 5)


def _inv(d):
    return {v: k for k, v in d.items()}


def baird_runs(kind, dist, gamma, algo):
    def run():
        ex = fa.baird_expected(kind, dist, gamma, algo, n_steps=BD_STEPS, alpha=BD_ALPHA[algo], beta=BD_BETA)
        sm = [fa.baird_sampled(kind, dist, gamma, algo, s, n_steps=BD_STEPS, alpha=BD_ALPHA[algo], beta=BD_BETA)
              for s in BD_SEEDS]
        return {"W": ex["W"], "A": ex["A"], "sampled_norm": [np.linalg.norm(W, axis=1) for W in sm]}

    return cached(SLUG, "baird", run, version=1, kind=kind, dist=dist, gamma=gamma, algo=algo,
                  steps=BD_STEPS, alpha=BD_ALPHA[algo], beta=BD_BETA, seeds=BD_SEEDS)


# =============================================================================
# 一次性并行预计算
# =============================================================================
def prepare():
    rw_tasks = [(kind, k, m, a, s) for kind in FEAT_NAMES for k in RW_RES for m in RW_METHODS
                for a in RW_ALPHAS for s in RW_SEEDS]
    mc_tasks = [(nt, ti, a, s) for nt in MC_TILINGS for ti in MC_TILES for a in MC_ALPHAS for s in MC_SEEDS]
    # 慢的任务先跑，进程池负载更均衡
    mc_tasks.sort(key=lambda t: (t[0] * t[1] > 8, t[0]))
    log(f"山地车：{len(mc_tasks)} 次训练（{WORKERS} 进程）")
    pmap(_mc_one, mc_tasks, workers=WORKERS)
    log("练习 10：悲观初值对比")
    pmap(_pess_one, [(w0, s) for w0 in PESS_INITS for s in PESS_SEEDS], workers=WORKERS)
    log(f"随机游走：{len(rw_tasks)} 次训练（{WORKERS} 进程）")
    pmap(_rw_one, rw_tasks, workers=WORKERS)
    log("Baird：期望更新 + 采样更新")
    for kind in BD_KINDS:
        for dist in BD_DISTS:
            for g in BD_GAMMAS:
                for algo in BD_ALGOS:
                    baird_runs(kind, dist, g, algo)
    log("预计算完成")


# =============================================================================
# 页面上引用的数字
# =============================================================================
def numbers():
    N = {}
    N["v_start"] = RW_V[RW.start]
    N["v_1"], N["v_1000"] = RW_V[0], RW_V[-1]
    N["v_100"], N["v_900"] = RW_V[99], RW_V[899]
    N["mu_max"], N["mu_start_ratio"] = RW_MU.max(), RW_MU[RW.start] / RW_MU[0]
    rng = np.random.default_rng(0)
    N["ep_len"] = float(np.mean([len(RW.episode(rng)[0]) for _ in range(2000)]))
    ref = {(kind, k): rw_reference(kind, k) for kind in FEAT_NAMES for k in RW_RES}
    N["ref"] = ref
    # 每种设置下（多 seed 平均）最终 VE 最小的 α
    best = {}
    for kind in FEAT_NAMES:
        for k in RW_RES:
            for m in RW_METHODS:
                finals = []
                for a in RW_ALPHAS:
                    runs = [_rw_one((kind, k, m, a, s)) for s in RW_SEEDS]
                    ve = np.array([r["ve"][-1] for r in runs])
                    finals.append((float(np.mean(ve)), a, sum(r["diverged"] for r in runs)))
                best[(kind, k, m)] = finals
    N["rw_finals"] = best
    # 山地车
    N["mc"] = {}
    for nt in MC_TILINGS:
        for ti in MC_TILES:
            for a in MC_ALPHAS:
                runs = [_mc_one((nt, ti, a, s)) for s in MC_SEEDS]
                steps = np.array([r["steps"] for r in runs])
                N["mc"][(nt, ti, a)] = {
                    "last20": float(steps[:, -20:].mean()), "all": float(steps.mean()),
                    "first": float(steps[:, 0].mean()), "trunc": int((steps >= MC_MAX_STEPS).sum()),
                    "reach": sum(r["roll"]["reached"] for r in runs),
                    "roll_len": [len(r["roll"]["act"]) for r in runs],
                    "n_features": runs[0]["n_features"],
                }
    # Baird
    N["baird"] = {}
    for kind in BD_KINDS:
        for dist in BD_DISTS:
            for g in BD_GAMMAS:
                for algo in BD_ALGOS:
                    r = baird_runs(kind, dist, g, algo)
                    ev = np.linalg.eigvals(r["A"])
                    N["baird"][(kind, dist, g, algo)] = {
                        "min_re": float(ev.real.min()), "eig": ev,
                        "norm0": float(np.linalg.norm(r["W"][0])), "norm_end": float(np.linalg.norm(r["W"][-1])),
                        "norm_1000": float(np.linalg.norm(r["W"][1000])),
                        "W_end": r["W"][-1],
                        "s_norm_end": [float(x[-1]) for x in r["sampled_norm"]],
                    }
    N["pess"] = {}
    for w0 in PESS_INITS:
        steps = np.array([_pess_one((w0, s)) for s in PESS_SEEDS])
        N["pess"][w0] = {"last10": float(steps[:, -10:].mean()), "trunc": int((steps >= MC_MAX_STEPS).sum()),
                         "n": steps.size}
    N["two_state"] = fa.two_state_example(10.0, 0.1, 0.9, 10)
    return N


# =============================================================================
# 图 1（直觉）：表格 vs 状态聚合——泛化
# =============================================================================
def fig_table_vs_aggregation():
    n_ep = 30

    def runs(k):
        """样本平均的蒙特卡洛（相当于每个特征步长 1/N 的梯度 MC）：每组状态的估计 = 该组所有访问的回报平均。"""
        def run():
            out = []
            group = (np.arange(RW.n) * k) // RW.n
            for s in RW_SEEDS:
                rng = np.random.default_rng(s)
                tot, cnt = np.zeros(k), np.zeros(k)
                for _ in range(n_ep):
                    states, g = RW.episode(rng)
                    np.add.at(tot, group[states], g)
                    np.add.at(cnt, group[states], 1)
                est = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
                out.append(est[group])
            return np.array(out)

        return cached(SLUG, "intro", run, version=2, k=k, n_ep=n_ep, seeds=RW_SEEDS)

    tab = runs(1000)
    agg = runs(10)
    # 30 个 episode 里没被访问到的状态比例（表格法在这些状态上只能停在初值 0）
    visited = []
    for s in RW_SEEDS:
        rng = np.random.default_rng(s)
        seen = np.zeros(RW.n, bool)
        for _ in range(n_ep):
            seen[RW.episode(rng)[0]] = True
        visited.append(seen.mean())
    f = pp.make_figure(f"只看 {n_ep} 个 episode 之后：表格 vs 状态聚合（10 组）", "状态编号", "价值估计", height=320)
    f.line(RW_STATES, RW_V, color=pp.COLORS["accent"], line_width=2.5, legend_label="真值 v_π(s)")
    pp.add_band(f, pp.band_data(RW_STATES, tab), color=pp.COLORS["danger"], line_width=1.2, alpha=0.12,
                legend_label="表格（每个状态一个数）")
    pp.add_band(f, pp.band_data(RW_STATES, agg), color=pp.COLORS["primary"], legend_label="状态聚合（每 100 个状态共用一个数）")
    f.legend.location = "top_left"
    stats = {"visited": float(np.mean(visited)),
             "ve_tab": float(np.mean([np.sum(RW_MU * (RW_V - t) ** 2) for t in tab])),
             "ve_agg": float(np.mean([np.sum(RW_MU * (RW_V - a) ** 2) for a in agg])),
             "n_ep": n_ep}
    return f, stats


# =============================================================================
# 图 2（原理）：特征长什么样、最好能逼近到什么程度
# =============================================================================
def _basis_lines(kind, k):
    """把若干个基函数拼成一条用 NaN 断开的折线（ParamGrid 的列长可变）。
    0/1 型特征（状态聚合、瓦片编码）只用 4 个点画成方框，省页面体积。"""
    X = features(kind, k)
    xs, ys = [], []
    s = RW_STATES.astype(float)
    if kind in ("tile", "aggregation"):
        cols = range(min(X.shape[1], 2 * (k + 1))) if kind == "tile" else range(X.shape[1])
        for j in cols:
            on = np.flatnonzero(X[:, j] > 0)
            if len(on) == 0:
                continue
            base = (j // (k + 1)) * 1.1 if kind == "tile" else 0.0       # 瓦片：第 2 层抬高一截
            a, b = s[on[0]] - 0.5, s[on[-1]] + 0.5
            h = 0.9 if kind == "tile" else 1.0
            xs += [a, a, b, b, np.nan]
            ys += [base, base + h, base + h, base, np.nan]
    else:
        cols = np.unique(np.round(np.linspace(0, X.shape[1] - 1, min(X.shape[1], 12))).astype(int))   # 最多 12 条
        for j in cols:
            xs += list(s[::10]) + [s[-1], np.nan]
            ys += list(X[::10, j]) + [X[-1, j], np.nan]
    return {"x": np.array(xs), "y": np.array(ys)}


def fig_features():
    sub = slice(None, None, 5)

    def compute(kind_label, k):
        kind = FEAT_BY_LABEL[kind_label]
        ref = rw_reference(kind, k)
        X = features(kind, k)
        return {
            "basis": _basis_lines(kind, k),
            "fit": {"x": RW_STATES[sub], "true": RW_V[sub], "best": (X @ ref["w_best"])[sub],
                    "td": (X @ ref["w_td"])[sub]},
            "metrics": {"特征数 d": f"{ref['d']}", "最小 VE（最好能做到）": f"{ref['ve_best']:.2e}",
                        "TD 不动点的 VE": f"{ref['ve_td']:.2e}",
                        "TD / 最小": f"{ref['ve_td'] / ref['ve_best']:.2f} 倍"},
        }

    grid = pp.ParamGrid([pp.Param("kind_label", list(FEAT_NAMES.values()), "特征类型", default="状态聚合"),
                         pp.Param("k", RW_RES, "分辨率（组数 / 阶数 / 中心数 / 每层瓦片数）", default=10)],
                        compute)
    fb = pp.make_figure("特征（基函数）x_j(s)：每条曲线是一个特征", "状态编号", "特征值", height=230)
    fb.line("x", "y", source=grid.source("basis"), color=pp.COLORS["primary"], line_width=1.6)
    ff = pp.make_figure("用这组特征能拟合出的最好价值函数", "状态编号", "价值", height=300)
    src = grid.source("fit")
    ff.line("x", "true", source=src, color=pp.COLORS["accent"], line_width=3, legend_label="真值 v_π")
    ff.line("x", "best", source=src, color=pp.COLORS["primary"], line_width=2, legend_label="最小 VE 解（梯度 MC 的极限）")
    ff.line("x", "td", source=src, color=pp.COLORS["danger"], line_width=1.8, line_dash="dashed",
            legend_label="TD 不动点（半梯度 TD 的极限）")
    ff.legend.location = "top_left"
    return grid.layout(row(fb, ff, sizing_mode="stretch_width"), ncols=2)


# =============================================================================
# 图 3（仿真 a）：随机游走上的梯度 MC / 半梯度 TD
# =============================================================================
def fig_rw_learning():
    eps_axis = np.arange(0, RW_EPISODES + 1, RW_EVAL)
    sub = np.r_[0:RW.n:20, RW.n - 1]
    VE_FLOOR, VE_CAP = 1e-7, 3.0

    def compute(kind_label, k, alpha, method_label):
        kind = FEAT_BY_LABEL[kind_label]
        m = RW_METHOD_BY_LABEL[method_label]
        runs = [_rw_one((kind, k, m, alpha, s)) for s in RW_SEEDS]
        ve = np.full((len(runs), len(eps_axis)), VE_CAP)
        vh = []
        X = features(kind, k)
        n_div = 0
        for i, r in enumerate(runs):
            v = np.clip(r["ve"], VE_FLOOR, VE_CAP)
            ve[i, :len(v)] = v
            if r["diverged"]:
                n_div += 1
                ve[i, len(v) - 1:] = VE_CAP
                vh.append(np.full(RW.n, np.nan))
            else:
                vh.append(X @ r["w"])
        vh = np.array(vh)
        ref = rw_reference(kind, k)
        ok = ~np.isnan(vh[:, 0])
        vh_band = pp.band_data(RW_STATES[sub], vh[ok][:, sub]) if ok.any() else \
            {"x": RW_STATES[sub], "mean": np.full(len(RW_STATES[sub]), np.nan),
             "lo": np.full(len(RW_STATES[sub]), np.nan), "hi": np.full(len(RW_STATES[sub]), np.nan)}
        final = np.array([r["ve"][-1] for r in runs if not r["diverged"]])
        return {
            "ve": pp.band_data(eps_axis, ve),
            "refs": {"x": [0, RW_EPISODES], "best": [ref["ve_best"]] * 2, "td": [ref["ve_td"]] * 2},
            "vhat": vh_band,
            "metrics": {"最终 VE（未发散 seed 的平均）": "发散" if len(final) == 0 else f"{final.mean():.2e}",
                        "最小 VE": f"{ref['ve_best']:.2e}", "TD 不动点 VE": f"{ref['ve_td']:.2e}",
                        "发散的 seed": f"{n_div} / {len(runs)}"},
        }

    grid = pp.ParamGrid([
        pp.Param("kind_label", list(FEAT_NAMES.values()), "特征类型", default="瓦片编码（8 层）"),
        pp.Param("k", RW_RES, "分辨率", default=10),
        pp.Param("alpha", RW_ALPHAS, "步长 α（已除以 E[xᵀx]）", fmt="{:g}", default=0.03),
        pp.Param("method_label", list(RW_METHODS.values()), "算法", default="半梯度 TD(0)"),
    ], compute)
    f1 = pp.make_figure("均方价值误差 VE（对数坐标）", "episode", "VE", height=300, y_axis_type="log",
                        y_range=(VE_FLOOR * 10, VE_CAP))
    pp.add_band(f1, grid.source("ve"), legend_label="VE（带：5 个 seed 的范围）")
    refs = grid.source("refs")
    f1.line("x", "best", source=refs, color=pp.COLORS["accent"], line_dash="dashed", line_width=2, legend_label="最小 VE")
    f1.line("x", "td", source=refs, color=pp.COLORS["danger"], line_dash="dotted", line_width=2, legend_label="TD 不动点 VE")
    f1.legend.location = "top_right"
    f2 = pp.make_figure(f"{RW_EPISODES} 个 episode 后的价值估计", "状态编号", "价值", height=300, y_range=(-1.3, 1.3))
    f2.line(RW_STATES, RW_V, color=pp.COLORS["accent"], line_width=2.5, legend_label="真值")
    pp.add_band(f2, grid.source("vhat"), legend_label="v̂（5 seed 均值与范围）")
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# =============================================================================
# 图 4（仿真 b）：山地车 + 瓦片编码 + 半梯度 SARSA
# =============================================================================
def _seq_palette(n=64):
    a = np.array([0xF4, 0xF6, 0xF8])
    b = np.array([0x0B, 0x3F, 0x5C])
    mid = np.array([0x0F, 0x6E, 0x7A])
    out = []
    for i in range(n):
        t = i / (n - 1)
        c = a + (mid - a) * (t / 0.6) if t < 0.6 else mid + (b - mid) * ((t - 0.6) / 0.4)
        out.append("#%02x%02x%02x" % tuple(np.clip(c, 0, 255).astype(int)))
    return out


CTG_PAL = _seq_palette()
CTG_HIGH = 140.0


def hill(x):
    return np.sin(3 * np.asarray(x)) * 0.45 + 0.55


def fig_mountain_car():
    ep = np.arange(1, MC_EPISODES + 1)
    ps = np.linspace(fa.MountainCar.min_pos, fa.MountainCar.max_pos, MC_GRID)
    vs = np.linspace(-fa.MountainCar.max_speed, fa.MountainCar.max_speed, MC_GRID)
    PX, VY = np.meshgrid(ps, vs)
    dp, dv = ps[1] - ps[0], vs[1] - vs[0]

    def compute(nt, ntiles, alpha):
        runs = [_mc_one((nt, ntiles, alpha, s)) for s in MC_SEEDS]
        steps = np.array([moving_average(r["steps"], 5) for r in runs])
        raw = np.array([r["steps"] for r in runs])
        r0 = runs[0]
        roll = r0["roll"]
        keep = np.r_[0:len(roll["pos"]):2, len(roll["pos"]) - 1]     # 隔一步取一点（含终点），减小页面体积
        pos, vel = roll["pos"][keep], roll["vel"][keep]
        reached = [r["roll"]["reached"] for r in runs]
        rl = [len(r["roll"]["act"]) for r in runs if r["roll"]["reached"]]
        return {
            "steps": pp.band_data(ep[::2], steps[:, ::2]),
            "ctg": {"z": np.clip(r0["ctg"].ravel(), 0, CTG_HIGH)},          # 坐标不随参数变，单独放
            "traj": {"x": pos, "y": vel * 100},
            "car": {"x": pos, "y": hill(pos)},
            "metrics": {"每个动作的特征数": f"{r0['n_features']}",
                        "最后 20 个 episode 平均步数": f"{raw[:, -20:].mean():.0f}",
                        f"被截断（{MC_MAX_STEPS} 步）的 episode": f"{int((raw >= MC_MAX_STEPS).sum())} / {raw.size}",
                        "贪心策略到达终点": f"{sum(reached)} / {len(runs)} 个 seed"
                        + (f"，平均 {np.mean(rl):.0f} 步" if rl else "")},
        }

    grid = pp.ParamGrid([
        pp.Param("nt", MC_TILINGS, "瓦片层数（tilings）", default=MC_DEFAULT[0]),
        pp.Param("ntiles", MC_TILES, "每层每维的瓦片数（分辨率）", default=MC_DEFAULT[1]),
        pp.Param("alpha", MC_ALPHAS, "总步长 α（每个瓦片 α / 层数）", default=MC_DEFAULT[2]),
    ], compute)
    f1 = pp.make_figure("每个 episode 的步数（越少越好）", "episode", "步数（对数坐标）",
                        height=300, y_axis_type="log", y_range=(90, 2500))
    f1.yaxis.ticker = FixedTicker(ticks=[100, 150, 200, 300, 500, 1000, 2000])
    pp.add_band(f1, grid.source("steps"), legend_label="均值（带：5 个 seed 的范围）")
    f1.legend.location = "top_right"

    f2 = pp.make_figure("训练结束时的 cost-to-go（seed 1）", "位置 x", "速度 ×100",
                        height=300, x_range=(ps[0] - dp / 2, ps[-1] + dp / 2),
                        y_range=((vs[0] - dv / 2) * 100, (vs[-1] + dv / 2) * 100), tools="save")
    mapper = LinearColorMapper(palette=CTG_PAL, low=0, high=CTG_HIGH)
    zsrc = grid.source("ctg")
    cells = ColumnDataSource(data={"x": PX.ravel(), "y": VY.ravel() * 100, "z": list(zsrc.data["z"])})
    # 参数切换时只换 z（cost-to-go），格点坐标固定：页面体积少三分之二
    zsrc.js_on_change("data", CustomJS(args=dict(src=zsrc, cells=cells), code="""
cells.data = {x: cells.data.x, y: cells.data.y, z: Array.from(src.data.z)};
"""))
    f2.rect("x", "y", width=dp, height=dv * 100, source=cells,
            fill_color={"field": "z", "transform": mapper}, line_color=None)
    f2.line("x", "y", source=grid.source("traj"), color=pp.COLORS["accent"], line_width=2.5)
    f2.add_layout(ColorBar(color_mapper=mapper, width=10, title="步"), "right")
    f2.grid.visible = False

    f3 = pp.make_figure("贪心策略从谷底 x = −0.5 出发（seed 1）", "位置 x", "高度", height=260,
                        x_range=(-1.25, 0.65), y_range=(-0.02, 1.15), tools="save")
    xs = np.linspace(-1.2, 0.6, 200)
    f3.line(xs, hill(xs), color=pp.COLORS["muted"], line_width=3)
    f3.scatter([0.5], [hill(0.5) + 0.06], marker="triangle", size=14, color=pp.COLORS["accent"])
    car = grid.source("car")
    f3.line("x", "y", source=car, color=pp.COLORS["primary"], line_alpha=0.35, line_width=2)
    marker = ColumnDataSource(data={"x": [-0.5], "y": [float(hill(-0.5))]})
    f3.scatter("x", "y", source=marker, size=16, marker="circle", fill_color=pp.COLORS["primary"],
               line_color="#17202B", line_width=1.5)
    player = pp.playback(car, marker, columns=("x", "y"), interval_ms=50, label="时间步（每格 2 步）")
    return column(grid.controls(ncols=3), row(f1, f2, sizing_mode="stretch_width"), f3, player,
                  sizing_mode="stretch_width")


def fig_mc_snapshots():
    """默认设置（8 层 × 8×8，α = 0.5）seed 1 在不同 episode 结束时的 cost-to-go。"""
    r = _mc_one((*MC_DEFAULT, MC_SEEDS[0]))
    ps = np.linspace(fa.MountainCar.min_pos, fa.MountainCar.max_pos, MC_GRID)
    vs = np.linspace(-fa.MountainCar.max_speed, fa.MountainCar.max_speed, MC_GRID)
    dp, dv = ps[1] - ps[0], vs[1] - vs[0]
    figs = []
    for e in MC_SNAPS:
        img = np.clip(r["snapshots"][e], 0, CTG_HIGH)
        f = pp.make_figure(f"第 {e} 个 episode 后", "位置 x",
                           "速度 ×100" if e == MC_SNAPS[0] else "", height=230, tools="save",
                           x_range=(ps[0] - dp / 2, ps[-1] + dp / 2),
                           y_range=((vs[0] - dv / 2) * 100, (vs[-1] + dv / 2) * 100))
        f.image(image=[img], x=ps[0] - dp / 2, y=(vs[0] - dv / 2) * 100, dw=ps[-1] - ps[0] + dp,
                dh=(vs[-1] - vs[0] + dv) * 100, color_mapper=LinearColorMapper(palette=CTG_PAL, low=0, high=CTG_HIGH))
        f.grid.visible = False
        figs.append(f)
    return row(*figs, sizing_mode="stretch_width")


def fig_mc_sensitivity():
    """调参：横轴 α，纵轴前 200 个 episode 的平均步数（5 seed 均值与范围），每条线一种瓦片设置。"""
    f = pp.make_figure(f"α 敏感性：{MC_EPISODES} 个 episode 的平均步数（越低越好）", "总步长 α", "平均每 episode 步数",
                       height=340, x_axis_type="log", y_axis_type="log", y_range=(120, 9000))
    combos = [(1, 8), (4, 8), (8, 8), (16, 8), (8, 4), (8, 16)]
    for i, (nt, ti) in enumerate(combos):
        runs = np.array([[np.mean(_mc_one((nt, ti, a, s))["steps"]) for a in MC_ALPHAS] for s in MC_SEEDS])
        pp.add_band(f, pp.band_data(MC_ALPHAS, runs), color=pp.PALETTE[i % len(pp.PALETTE)],
                    legend_label=f"{nt} 层 × {ti}×{ti}", alpha=0.1)
        f.scatter(MC_ALPHAS, runs.mean(0), color=pp.PALETTE[i % len(pp.PALETTE)], size=6)
    f.legend.location = "top_right"
    f.legend.ncols = 2
    f.xaxis.ticker = FixedTicker(ticks=MC_ALPHAS)
    f.yaxis.ticker = FixedTicker(ticks=[100, 150, 200, 300, 500, 1000, 1500, 2000])
    return f


# =============================================================================
# 图 5：Baird 反例
# =============================================================================
def fig_baird_diagram():
    """S&B 图 11.1：上面 6 个状态、下面 1 个状态；虚线动作均匀去上面，实线动作去下面。"""
    f = pp.make_figure("Baird 反例：7 个状态，奖励全为 0，γ = 0.99", "", "", height=300, tools="save",
                       x_range=(-0.8, 6.8), y_range=(-0.9, 2.9))
    up_x = np.arange(6) + 0.0
    up = ColumnDataSource(data={"x": up_x, "y": [2.0] * 6,
                                "label": [f"2w{i + 1}+w8" for i in range(6)]})
    low = ColumnDataSource(data={"x": [2.5], "y": [0.0], "label": ["w7+2w8"]})
    for i in range(6):
        f.add_layout(Arrow(end=VeeHead(size=10, fill_color=pp.COLORS["primary"], line_color=pp.COLORS["primary"]),
                           x_start=up_x[i], y_start=1.72, x_end=2.5 + (up_x[i] - 2.5) * 0.12, y_end=0.3,
                           line_color=pp.COLORS["primary"], line_width=1.6))
    f.add_layout(Arrow(end=VeeHead(size=10, fill_color=pp.COLORS["danger"], line_color=pp.COLORS["danger"]),
                       x_start=2.9, y_start=0.25, x_end=4.6, y_end=1.72,
                       line_color=pp.COLORS["danger"], line_width=1.6, line_dash="dashed"))
    f.add_layout(Arrow(end=VeeHead(size=10, fill_color=pp.COLORS["danger"], line_color=pp.COLORS["danger"]),
                       x_start=2.1, y_start=0.25, x_end=0.4, y_end=1.72,
                       line_color=pp.COLORS["danger"], line_width=1.6, line_dash="dashed"))
    node_labels = []
    for src in (up, low):
        f.ellipse("x", "y", width=0.95, height=0.55, source=src, fill_color="#EEF4F5",
                  line_color=pp.COLORS["primary"], line_width=2)
        node_labels.append(LabelSet(x="x", y="y", text="label", source=src, text_align="center",
                                    text_baseline="middle", text_font_size="11px", text_color="#17202B"))
        f.add_layout(node_labels[-1])
    # 椭圆随图宽缩放、文字不缩：手机宽度下每个椭圆只有 40 px 宽，"2w1+w8" 会压到隔壁；按椭圆宽度缩小字号
    f.js_on_change("inner_width", CustomJS(args=dict(f=f, labs=node_labels), code="""
const w = f.inner_width * 0.95 / 7.6;
const fs = Math.max(7, Math.min(11, w / 4.6)).toFixed(1) + 'px';
for (const l of labs) l.text_font_size = fs;
"""))
    f.add_layout(LabelSet(x="x", y="y", text="t", text_font_size="11.5px", text_color="#3A4554",
                          source=ColumnDataSource(data={
                              # 两句上下排、都靠左：并排时窄屏（手机）下两句会压在一起
                              "x": [-0.6, -0.6], "y": [-0.48, -0.82],
                              "t": ["实线（青）：去下方状态。目标策略 π 永远选它",
                                    "虚线（红）：均匀去上方 6 个之一"]})))
    f.axis.visible = False
    f.grid.visible = False
    return f


def _num(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"


def fig_baird():
    steps = np.arange(BD_STEPS + 1)
    sub = slice(None, None, 20)

    def compute(kind_label, dist_label, gamma, algo_label):
        kind, dist, algo = _inv(BD_KINDS)[kind_label], _inv(BD_DISTS)[dist_label], _inv(BD_ALGOS)[algo_label]
        r = baird_runs(kind, dist, gamma, algo)
        W = r["W"]
        n = len(W)
        pad = lambda a: np.concatenate([a, np.full(BD_STEPS + 1 - len(a), np.nan)])
        w16 = pad(W[:, 0])
        w7 = pad(W[:, 6])
        w8 = pad(W[:, 7]) if kind == "linear" else np.full(BD_STEPS + 1, np.nan)
        norms = np.array([pad(np.log10(np.maximum(x, 1e-12))) for x in r["sampled_norm"]])
        ex_norm = pad(np.log10(np.linalg.norm(W, axis=1)))
        ev = np.linalg.eigvals(r["A"]).real.min()
        ev = 0.0 if abs(ev) < 5e-4 else ev           # 数值上的 0（线性特征 8 维 > 7 个状态，A 总有一个零特征值）
        growth = np.linalg.norm(W[-1]) / np.linalg.norm(W[0])
        return {
            "w": {"t": steps[sub], "w16": w16[sub], "w7": w7[sub], "w8": w8[sub]},
            "norm": pp.band_data(steps[sub], norms[:, sub]),
            "exnorm": {"t": steps[sub], "y": ex_norm[sub]},
            "metrics": {"A 的特征值最小实部": f"{ev:+.3f}",
                        f"{BD_STEPS} 步后 ‖w‖ / 初始": f"{growth:.3g} 倍" if growth < 1000 else f"{growth:.0f} 倍",
                        "采样更新最终 ‖w‖（5 seed 中位数）": _num(np.median([x[-1] for x in r['sampled_norm']])),
                        "判断": "发散" if growth > 5 else "不发散"},
        }

    grid = pp.ParamGrid([
        pp.Param("kind_label", list(BD_KINDS.values()), "函数逼近", default=BD_KINDS["linear"]),
        pp.Param("dist_label", list(BD_DISTS.values()), "更新用的状态分布", default=BD_DISTS["off"]),
        pp.Param("gamma", BD_GAMMAS, "折扣 γ（γ = 0 时不 bootstrap）", default=0.99),
        pp.Param("algo_label", list(BD_ALGOS.values()), "算法", default="半梯度 TD"),
    ], compute)
    f1 = pp.make_figure("期望更新下的权重（w1…w6 始终相等，画成一条）", f"更新次数（扫描轮数）", "权重", height=300)
    s = grid.source("w")
    f1.line("t", "w16", source=s, color=pp.PALETTE[0], line_width=2.2, legend_label="w1 … w6")
    f1.line("t", "w7", source=s, color=pp.PALETTE[1], line_width=2.2, legend_label="w7")
    f1.line("t", "w8", source=s, color=pp.PALETTE[2], line_width=2.2, legend_label="w8")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("权重范数 log₁₀‖w‖", "更新次数（采样：环境步数）", "log₁₀ ‖w‖", height=300)
    pp.add_band(f2, grid.source("norm"), color=pp.COLORS["danger"], legend_label="采样更新（带：5 个 seed 的范围）")
    f2.line("t", "y", source=grid.source("exnorm"), color=pp.COLORS["primary"], line_width=2, line_dash="dashed",
            legend_label="期望更新")
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)
