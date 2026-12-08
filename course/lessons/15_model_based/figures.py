"""第 15 课的实验与交互图。计算在 rlcourse/algos/model_based*.py，这里负责调度、缓存和画图。

所有训练结果缓存到 course/.cache/15_model_based/；run_all() 先用 pmap 并行把全部任务算完（或读缓存），
之后各 fig_* 函数只读缓存。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, LabelSet, Span

import rl_page as pp
from rlcourse.algos import model_based as M
from rlcourse.algos import model_based_mpc as P
from rlcourse.algos import model_based_sac as S
from rlcourse.common import cached, pmap, spawn_seeds
from rlcourse.envs import CarFollowingEnv

SLUG = "15_model_based"
WORKERS = 4

# ---------------------------------------------------------------------------
# 实验设置
# ---------------------------------------------------------------------------
DYNA_NS = [0, 1, 5, 10, 20, 50]
DYNA_SEEDS = spawn_seeds(15, 30)
DYNA_EPISODES = 50

CHANGE_MAZES = {"阻塞迷宫（1000 步时原路被堵）": "blocking", "捷径迷宫（3000 步时出现近路）": "shortcut"}
CHANGE_KAPPAS = [0.0, 1e-4, 1e-3]
CHANGE_NS = [0, 10, 50]
CHANGE_SEEDS = spawn_seeds(1508, 10)
CHANGE_ALPHA = 1.0

MODEL_DATA = [300, 1000, 3000]          # 日志里的转移条数（30 s 一个 episode = 300 条）
MODEL_ENS = [1, 5]
MPC_HS = [2, 5, 10, 20, 40]
MODEL_SEEDS = [0, 1, 2]
SCENARIOS = [200, 204, 213]             # 评估场景（都含前车急刹）；第 i 个模型 seed 用第 i 个场景
EVAL_LEN = 200                          # 交互实验的评估长度（20 s）
OL_K = 30                               # 开环预测步数（3 s）
OL_STARTS = 40

MBRL_CFG = P.MBRLConfig(planner=P.PlannerConfig(horizon=8))
SAC_CFG = S.SACConfig(total_steps=30_000, eval_every=1_500)
CURVE_SEEDS = [0, 1, 2]
TUNE_HS = [5, 20]


# ---------------------------------------------------------------------------
# 任务（每个都带缓存）
# ---------------------------------------------------------------------------
def dyna_job(n):
    def run():
        steps, snaps, upd = [], [], []
        for s in DYNA_SEEDS:
            r = M.run_dyna_maze(n, s, n_episodes=DYNA_EPISODES)
            steps.append(r["steps"])
            snaps.append(r["Q_snap"])
            upd.append(r["n_updates"])
        return {"steps": np.array(steps), "snap": np.array(snaps), "updates": np.array(upd)}
    return cached(SLUG, "dyna_maze", run, version=1, n=n, seeds=DYNA_SEEDS, ep=DYNA_EPISODES, snap=M.SNAP_AT)


def change_job(maze, kappa, n):
    def run():
        return np.array([M.run_changing_maze(maze, n, kappa, s, alpha=CHANGE_ALPHA) for s in CHANGE_SEEDS],
                        dtype=np.float32)
    # version=2：阻塞迷宫变化时站在新墙里的智能体送回起点（之前会产生一条假的终止经验）
    return cached(SLUG, "change", run, version=2, maze=maze, kappa=kappa, n=n, seeds=CHANGE_SEEDS,
                  alpha=CHANGE_ALPHA)


def _test_episodes(n_eps=8, seed0=900):
    env = CarFollowingEnv(horizon=300)
    rng = np.random.default_rng(seed0)
    pol = P.acc_policy(env)
    return [P.run_episode(env, pol, seed0 + i, noise_std=1.5, rng=rng) for i in range(n_eps)]


def _ood_episodes(n_eps=4, seed0=950):
    env = CarFollowingEnv(horizon=300)
    rng = np.random.default_rng(seed0)
    return [P.run_episode(env, P.random_policy(env, rng), seed0 + i) for i in range(n_eps)]


def _open_loop_errors(step, n_models, eps, rng):
    """从测试 episode 里随机取起点，按记录的动作开环推演 OL_K 步，返回 (误差 (n_starts, K+1), 分歧)。"""
    err, spread = [], []
    for _ in range(OL_STARTS):
        ep = eps[int(rng.integers(len(eps)))]
        t0 = int(rng.integers(0, ep["steps"] - OL_K))
        pred = P.open_loop_predictions(step, ep["obs"][t0], ep["act"][t0:t0 + OL_K], n_models)  # (M, K+1, 4)
        true = np.vstack([ep["obs"][t0:t0 + OL_K], ep["next_obs"][t0 + OL_K - 1]])            # (K+1, 4)
        gap_pred = pred[:, :, 0] * 50.0
        err.append(np.abs(gap_pred.mean(0) - true[:, 0] * 50.0))
        spread.append(gap_pred.std(0))
    return np.array(err), np.array(spread)


def model_job(n_data, n_ens, seed_idx):
    """训练一个集成模型，算开环误差，再在评估场景上跑各个时域的 MPC。"""
    seed = MODEL_SEEDS[seed_idx]

    def run():
        t0 = time.time()
        model, logs = P.fit_model_on_logs(n_data, n_ens, seed=seed)
        fit_time = time.time() - t0
        test, ood = _test_episodes(), _ood_episodes()
        rng = np.random.default_rng(seed)
        err, spread = _open_loop_errors(model, n_ens, test, rng)
        cat = lambda eps, k: np.concatenate([e[k] for e in eps])  # noqa: E731
        mse_in = model.one_step_mse(cat(test, "obs"), cat(test, "act"), cat(test, "next_obs")).mean()
        mse_ood = model.one_step_mse(cat(ood, "obs"), cat(ood, "act"), cat(ood, "next_obs")).mean()
        # 一条示例开环预测（测试 episode 0，第 60 步起）
        ep = test[0]
        ex_pred = P.open_loop_predictions(model, ep["obs"][60], ep["act"][60:60 + 40], n_ens)[:, :, 0] * 50
        ex_true = np.concatenate([ep["obs"][60:100, 0], ep["next_obs"][99:100, 0]]) * 50
        mpc = {}
        spec = P.CarSpec()
        for H in MPC_HS:
            ctrl = P.MPCController(model.predict, P.PlannerConfig(horizon=H), spec, n_models=n_ens, seed=seed)
            pol = P.mpc_policy(ctrl)
            env = CarFollowingEnv(horizon=EVAL_LEN)
            t1 = time.time()
            res = P.run_episode(env, pol, SCENARIOS[seed_idx], record=True)
            ms_step = 1e3 * (time.time() - t1) / res["steps"]
            # 闭环里实际走过的状态上，模型的一步预测误差（相对测试日志上的误差）：> 1 说明 MPC 把车开进了模型没见过的地方
            cl_ratio = float(model.one_step_mse(res["obs"], res["act"], res["next_obs"]).mean() / mse_in)
            mpc[H] = {"return": res["return"], "collision": res["collision"], "traj": res["traj"].astype(np.float32),
                      "optimism": P.optimism(pol.preds, res["rewards"], H), "cl_ratio": cl_ratio, "ms": ms_step}
        return {"fit_time": fit_time, "err": err.astype(np.float32), "spread": spread.astype(np.float32),
                "mse_in": float(mse_in), "mse_ood": float(mse_ood), "ex_pred": ex_pred, "ex_true": ex_true,
                "mpc": mpc}
    return cached(SLUG, "model", run, version=2, n_data=n_data, n_ens=n_ens, seed=seed, hs=MPC_HS,
                  scen=SCENARIOS[seed_idx], eval_len=EVAL_LEN, k=OL_K)


def physics_job(H, seed_idx, method="cem", eval_len=EVAL_LEN):
    """已知物理模型（前车匀速假设）的 MPC，作为"经典 MPC"对照。"""
    def run():
        spec = P.CarSpec()
        ctrl = P.MPCController(P.physics_step_fn(spec), P.PlannerConfig(horizon=H, method=method), spec,
                               seed=MODEL_SEEDS[seed_idx])
        pol = P.mpc_policy(ctrl)
        env = CarFollowingEnv(horizon=eval_len)
        t1 = time.time()
        res = P.run_episode(env, pol, SCENARIOS[seed_idx], record=True)
        return {"return": res["return"], "collision": res["collision"], "traj": res["traj"].astype(np.float32),
                "optimism": P.optimism(pol.preds, res["rewards"], H), "ms": 1e3 * (time.time() - t1) / res["steps"]}
    return cached(SLUG, "physics", run, version=1, H=H, scen=SCENARIOS[seed_idx], method=method,
                  seed=MODEL_SEEDS[seed_idx], eval_len=eval_len)


def acc_job(seed_idx, eval_len=EVAL_LEN):
    env = CarFollowingEnv(horizon=eval_len)
    res = P.run_episode(env, P.acc_policy(env), SCENARIOS[seed_idx], record=True)
    return {"return": res["return"], "collision": res["collision"], "traj": res["traj"]}


def mbrl_job(seed):
    return cached(SLUG, "mbrl", lambda: P.train_mbrl(MBRL_CFG, seed), version=1, cfg=repr(MBRL_CFG), seed=seed)


def sac_job(seed):
    # version=2：tanh 修正从 log(1 − a² + 1e-6) 改为数值稳定的 log_one_minus_tanh_sq（饱和时不再被截住）
    return cached(SLUG, "sac", lambda: S.train_sac(SAC_CFG, seed), version=2, cfg=repr(SAC_CFG), seed=seed)


def curve_refs():
    """样本效率图的参考线：ACC 与物理模型 MPC 在同一组评估场景上的平均回报。"""
    def run():
        acc = P.evaluate_policy(P.acc_policy(CarFollowingEnv()), MBRL_CFG.eval_seeds, horizon=MBRL_CFG.episode_len)
        spec = P.CarSpec()
        ctrl = P.MPCController(P.physics_step_fn(spec), MBRL_CFG.planner, spec, seed=0)
        phys = P.evaluate_policy(P.mpc_policy(ctrl), MBRL_CFG.eval_seeds, horizon=MBRL_CFG.episode_len)
        return {"acc": acc["mean"], "phys": phys["mean"]}
    return cached(SLUG, "curve_refs", run, version=1, cfg=repr(MBRL_CFG))


def run_all():
    """并行算完全部任务（已缓存的秒读）。长任务放前面，让进程池尽早开始。"""
    jobs = ([("sac", s) for s in CURVE_SEEDS] + [("mbrl", s) for s in CURVE_SEEDS]
            + [("model", (n, e, i)) for n in MODEL_DATA for e in MODEL_ENS for i in range(len(MODEL_SEEDS))]
            + [("dyna", n) for n in DYNA_NS]
            + [("change", (m, k, n)) for m in CHANGE_MAZES.values() for k in CHANGE_KAPPAS for n in CHANGE_NS]
            + [("physics", (H, i, "cem")) for H in sorted(set(MPC_HS) | set(TUNE_HS)) for i in range(len(SCENARIOS))]
            + [("physics", (H, i, "rs")) for H in TUNE_HS for i in range(len(SCENARIOS))]
            + [("refs", None)])

    def do(job):
        kind, arg = job
        t = time.time()
        if kind == "sac":
            sac_job(arg)
        elif kind == "mbrl":
            mbrl_job(arg)
        elif kind == "model":
            model_job(*arg)
        elif kind == "dyna":
            dyna_job(arg)
        elif kind == "change":
            change_job(*arg)
        elif kind == "physics":
            physics_job(*arg)
        else:
            curve_refs()
        return kind, time.time() - t

    out = pmap(do, jobs, workers=WORKERS)
    tot = {}
    for k, dt in out:
        tot[k] = tot.get(k, 0.0) + dt
    print("各类任务耗时（s，含读缓存）：", {k: round(v, 1) for k, v in tot.items()})


# ---------------------------------------------------------------------------
# 页面上用的数字
# ---------------------------------------------------------------------------
def dyna_stats():
    out = {}
    for n in DYNA_NS:
        r = dyna_job(n)
        st = r["steps"]
        snap_cnt = (r["snap"].max(axis=2) > 0).sum(axis=1)
        # 第一次"整个 episode ≤ 20 步"的 episode 编号 → 对应的真实步数和总更新次数
        cum = st.cumsum(axis=1)
        first = []
        for i in range(len(st)):
            idx = np.where(st[i, 1:] <= 20)[0]
            first.append(idx[0] + 1 if len(idx) else DYNA_EPISODES - 1)
        first = np.array(first)
        real = np.array([cum[i, f] for i, f in enumerate(first)])
        out[n] = {"ep1": st[:, 0].mean(), "ep2": st[:, 1].mean(), "last10": st[:, -10:].mean(),
                  "snap": snap_cnt.mean(), "real_to20": real.mean(), "upd_to20": (real * (n + 1)).mean(),
                  "ep_to20": first.mean() + 1, "total_real": cum[:, -1].mean()}
    return out


def change_stats():
    out = {}
    for label, maze in CHANGE_MAZES.items():
        _, _, t_change, total = M.MAZES[maze]
        for k in CHANGE_KAPPAS:
            for n in CHANGE_NS:
                c = change_job(maze, k, n)
                out[(maze, k, n)] = {"before": c[:, t_change - 1].mean(), "after": (c[:, -1] - c[:, t_change - 1]).mean(),
                                     "total": c[:, -1].mean()}
    return out


def model_stats():
    out = {}
    for n in MODEL_DATA:
        for e in MODEL_ENS:
            rs = [model_job(n, e, i) for i in range(len(MODEL_SEEDS))]
            d = {"mse_in": np.mean([r["mse_in"] for r in rs]), "mse_ood": np.mean([r["mse_ood"] for r in rs]),
                 "err1": np.mean([r["err"][:, 1].mean() for r in rs]),
                 "err10": np.mean([r["err"][:, 10].mean() for r in rs]),
                 "err30": np.mean([r["err"][:, OL_K].mean() for r in rs]),
                 "spread30": np.mean([r["spread"][:, OL_K].mean() for r in rs]),
                 "fit_time": np.mean([r["fit_time"] for r in rs])}
            for H in MPC_HS:
                d[H] = {"return": np.mean([r["mpc"][H]["return"] for r in rs]),
                        "returns": [r["mpc"][H]["return"] for r in rs],
                        "coll": sum(r["mpc"][H]["collision"] for r in rs),
                        "opt": np.mean([r["mpc"][H]["optimism"] for r in rs]),
                        "cl": np.mean([r["mpc"][H]["cl_ratio"] for r in rs]),
                        "cl_max": np.max([r["mpc"][H]["cl_ratio"] for r in rs]),
                        "ms": np.mean([r["mpc"][H]["ms"] for r in rs])}
            out[(n, e)] = d
    return out


def physics_stats():
    out = {}
    for H in sorted(set(MPC_HS) | set(TUNE_HS)):
        rs = [physics_job(H, i) for i in range(len(SCENARIOS))]
        out[H] = {"return": np.mean([r["return"] for r in rs]), "coll": sum(r["collision"] for r in rs),
                  "ms": np.mean([r["ms"] for r in rs]), "opt": np.mean([r["optimism"] for r in rs])}
    for H in TUNE_HS:
        rs = [physics_job(H, i, "rs") for i in range(len(SCENARIOS))]
        out[("rs", H)] = {"return": np.mean([r["return"] for r in rs]), "coll": sum(r["collision"] for r in rs),
                          "ms": np.mean([r["ms"] for r in rs])}
    out["acc"] = np.mean([acc_job(i)["return"] for i in range(len(SCENARIOS))])
    return out


def physics_open_loop():
    """物理模型的开环车距误差（参考线）。"""
    def run():
        err, _ = _open_loop_errors(P.physics_step_fn(), 1, _test_episodes(), np.random.default_rng(0))
        return err.mean(0)
    return cached(SLUG, "physics_ol", run, version=1, k=OL_K, starts=OL_STARTS)


def curve_stats():
    mb = [mbrl_job(s) for s in CURVE_SEEDS]
    sc = [sac_job(s) for s in CURVE_SEEDS]
    refs = curve_refs()
    mb_eval = np.array([r["eval"] for r in mb])
    sc_eval = np.array([r["eval"] for r in sc])
    # 学模型 + MPC 每轮新增 1 个 episode，撞车的 episode 更短，所以各 seed 的累计步数不同：横轴取各 seed 的平均步数
    mb_steps = np.round(np.mean([r["steps"] for r in mb], axis=0)).astype(int)
    sc_steps = sc[0]["steps"]

    def first_reach(steps, ev, level):
        """均值曲线第一次达到 level 的步数（达不到返回 None）。"""
        m = ev.mean(0)
        idx = np.where(m >= level)[0]
        return int(steps[idx[0]]) if len(idx) else None
    return {"mb_steps": mb_steps, "mb_eval": mb_eval, "sc_steps": sc_steps, "sc_eval": sc_eval, **refs,
            "mb_final": mb_eval[:, -1].mean(), "sc_final": sc_eval[:, -1].mean(),
            "sc_best": sc_eval.mean(0).max(), "sc_seed_best": sc_eval.max(axis=1),
            "sc_seed_last": sc_eval[:, -1],
            "mb_ms": np.mean([r["ms_per_step"] for r in mb]), "mb_fit": np.mean([r["fit_time"] for r in mb]),
            "mb_reach_acc": first_reach(mb_steps, mb_eval, refs["acc"] * 1.2),
            "sc_reach_acc": first_reach(sc_steps, sc_eval, refs["acc"] * 1.2)}


# ---------------------------------------------------------------------------
# 画图工具
# ---------------------------------------------------------------------------
ARROWS = "↑→↓←"


def _add_band(fig, source, **kw):
    """pp.add_band + 两条透明线（lo、hi）：Band 是注解，不参与自动量程；不加的话，
    范围带超出所有均值线的部分会被裁掉（例如 SAC 第一次评估时最差 seed 的代价、300 条数据时的开环误差上沿）。"""
    pp.add_band(fig, source, **kw)
    if isinstance(source, dict):
        source = ColumnDataSource(data=source)
    for c in ("lo", "hi"):
        fig.line("x", c, source=source, line_alpha=0.0)


def _maze_cells(layout, values=None, show_arrows=True):
    """迷宫格子 → 列字典（x、y、颜色、文字、箭头）。values：每格 max Q（None 则只画墙/起终点）。"""
    env = M.TabularMaze(layout)
    xs, ys, colors, labels, arrows = [], [], [], [], []
    vmax = max(1e-9, float(np.max(values.max(axis=1)))) if values is not None else 1.0
    for s in range(env.n_states):
        r, c = env.grid.to_rc(s)
        ch = env.grid.cell(s)
        xs.append(c)
        ys.append(env.nrows - 1 - r)
        lab, arr = "", ""
        if ch == "#":
            col = "#2B323B"
        elif ch == "G":
            col, lab = pp.COLORS["accent"], "G"
        else:
            col = "#EEF1F4"
            if values is not None:
                v = values[s].max()
                if v > 0:
                    t = 0.25 + 0.75 * min(1.0, v / vmax)
                    a, b = np.array([0xEE, 0xF1, 0xF4]), np.array([0x0F, 0x6E, 0x7A])
                    col = "#%02x%02x%02x" % tuple((a + (b - a) * t).astype(int))
                    if show_arrows:
                        arr = ARROWS[int(np.argmax(values[s]))]
            if ch == "S":
                lab = "S"
        colors.append(col)
        labels.append(lab)
        arrows.append(arr)
    return {"x": xs, "y": ys, "color": colors, "label": labels, "arrow": arrows}


def _maze_figure(source, nrows, ncols, title, height=260):
    f = pp.make_figure(title, "", "", height=height, equal_aspect=True, x_range=(-0.6, ncols - 0.4),
                       y_range=(-0.6, nrows - 0.4), tools="save")
    f.rect("x", "y", width=0.94, height=0.94, source=source, fill_color="color", line_color=None)
    f.add_layout(LabelSet(x="x", y="y", text="label", source=source, text_font_size="13px", text_align="center",
                          text_baseline="middle", text_color="#17202B", text_font_style="bold"))
    f.add_layout(LabelSet(x="x", y="y", text="arrow", source=source, text_font_size="15px", text_align="center",
                          text_baseline="middle", text_color="#FFFFFF"))
    f.axis.visible = False
    f.grid.visible = False
    return f


# ---------------------------------------------------------------------------
# 图 1：Dyna 迷宫，规划步数 n
# ---------------------------------------------------------------------------
def fig_dyna_maze():
    stats = dyna_stats()
    eps = np.arange(2, DYNA_EPISODES + 1)
    nrows, ncols = len(M.DYNA_MAZE), len(M.DYNA_MAZE[0])

    def compute(n):
        r = dyna_job(n)
        st = r["steps"][:, 1:]
        s = stats[n]
        # 快照：选"有价值格子数"处于中位数的那个 seed，避免挑最好/最差
        cnt = (r["snap"].max(axis=2) > 0).sum(axis=1)
        k = int(np.argsort(cnt)[len(cnt) // 2])
        return {"curve": pp.band_data(eps, st, 25, 75),
                "cells": _maze_cells(M.DYNA_MAZE, r["snap"][k]),
                "metrics": {"第 2 个 episode 平均步数": f"{s['ep2']:.0f}",
                            "最后 10 个 episode 平均步数": f"{s['last10']:.1f}",
                            "第 2 个 episode 第 20 步时有价值的格子": f"{s['snap']:.1f} / 46",
                            "每个真实步的 Q 更新次数": f"{n + 1}"}}

    grid = pp.ParamGrid([pp.Param("n", DYNA_NS, "规划步数 n", default=5)], compute)
    f = pp.make_figure("每个 episode 走了多少步（越少越好）", "episode", "步数（对数坐标）", height=320,
                       y_axis_type="log", y_range=(10, 1500))
    for n, col in [(0, pp.COLORS["muted"]), (50, pp.COLORS["ref"])]:
        st = dyna_job(n)["steps"][:, 1:].mean(0)
        f.line(eps, st, color=col, line_dash="dashed", line_width=1.6, legend_label=f"参考：n = {n}（均值）")
    pp.add_band(f, grid.source("curve"), legend_label="当前 n：均值（带：25%~75% 分位）")
    f.add_layout(Span(location=14, dimension="width", line_color=pp.COLORS["accent"], line_dash="dotted", line_width=1.5))
    f.legend.location = "top_right"
    fm = _maze_figure(grid.source("cells"), nrows, ncols, "第 2 个 episode 第 20 步时的贪心策略（只画 Q>0 的格子）",
                      height=320)
    return grid.layout(row(f, fm, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 2：环境变化，Dyna-Q vs Dyna-Q+
# ---------------------------------------------------------------------------
def fig_changing():
    st = change_stats()

    def compute(maze_label, kappa, n):
        maze = CHANGE_MAZES[maze_label]
        before, after, t_change, total = M.MAZES[maze]
        c = change_job(maze, kappa, n)
        sub = slice(None, None, 20)
        t = np.arange(1, total + 1)
        s = st[(maze, kappa, n)]
        return {"curve": pp.band_data(t[sub], c[:, sub]),
                "change": {"x": [t_change, t_change], "y": [0, float(c.max())]},
                "before": _maze_cells(before), "after": _maze_cells(after),
                "metrics": {"变化前累计奖励": f"{s['before']:.0f}", "变化后新增奖励": f"{s['after']:.0f}",
                            "变化前最短路径": f"{M.TabularMaze(before).shortest_path()} 步",
                            "变化后最短路径": f"{M.TabularMaze(after).shortest_path()} 步"}}

    grid = pp.ParamGrid([pp.Param("maze_label", list(CHANGE_MAZES), "迷宫", widget="select"),
                         pp.Param("kappa", CHANGE_KAPPAS, "探索奖励系数 κ（0 = Dyna-Q）", fmt="{:g}", default=1e-3),
                         pp.Param("n", CHANGE_NS, "规划步数 n", default=50)], compute)
    f = pp.make_figure("累计奖励（每到一次终点 +1）", "真实环境步数", "累计奖励", height=320)
    pp.add_band(f, grid.source("curve"), legend_label="均值（带：10 个 seed 的范围）")
    f.line("x", "y", source=grid.source("change"), color=pp.COLORS["danger"], line_dash="dashed", line_width=1.5,
           legend_label="迷宫改变的时刻")
    f.legend.location = "top_left"
    nrows, ncols = 6, 9
    fb = _maze_figure(grid.source("before"), nrows, ncols, "变化前", height=200)
    fa = _maze_figure(grid.source("after"), nrows, ncols, "变化后", height=200)
    return column(grid.controls(ncols=3), f, row(fb, fa, sizing_mode="stretch_width"), sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 3：学到的模型，开环误差累积
# ---------------------------------------------------------------------------
def fig_model_error():
    ms = model_stats()
    phys = physics_open_loop()
    ks = np.arange(OL_K + 1)
    t_ex = np.arange(41) * 0.1

    def compute(n_data, n_ens):
        rs = [model_job(n_data, n_ens, i) for i in range(len(MODEL_SEEDS))]
        err = np.array([r["err"].mean(0) for r in rs])
        spread = np.array([r["spread"].mean(0) for r in rs])
        ex = rs[0]["ex_pred"]                                   # (K, 41)
        ex_cols = {"t": t_ex}
        for m in range(max(MODEL_ENS)):                         # K = 1 时其余成员列为 NaN（不画）
            ex_cols[f"m{m}"] = ex[m] if m < len(ex) else np.full(len(t_ex), np.nan)
        d = ms[(n_data, n_ens)]
        return {"err": pp.band_data(ks * 0.1, err), "spread": pp.band_data(ks * 0.1, spread),
                "ex": ex_cols, "ex_true": {"t": t_ex, "gap": rs[0]["ex_true"]},
                "metrics": {"1 步车距误差": f"{d['err1']:.3f} m", "1 s 后": f"{d['err10']:.2f} m",
                            "3 s 后": f"{d['err30']:.2f} m",
                            "3 s 后成员分歧（标准差）": "—" if n_ens == 1 else f"{d['spread30']:.2f} m",
                            "分布外 / 分布内一步均方误差": f"{d['mse_ood'] / d['mse_in']:.0f} 倍"}}

    grid = pp.ParamGrid([pp.Param("n_data", MODEL_DATA, "训练数据量", unit="条转移", default=1000),
                         pp.Param("n_ens", MODEL_ENS, "集成成员数 K", widget="select", fmt="{:d}", default=5)],
                        compute)
    f1 = pp.make_figure("开环预测的车距误差随预测步数增长", "预测时长（s）", "|车距误差|（m）", height=300)
    f1.line(ks * 0.1, phys, color=pp.COLORS["muted"], line_dash="dashed", line_width=2,
            legend_label="物理模型（前车匀速假设）")
    _add_band(f1, grid.source("err"), legend_label="学到的模型：集成均值预测的误差")
    _add_band(f1, grid.source("spread"), color=pp.COLORS["accent"], legend_label="成员之间的分歧（标准差）",
                line_dash="dotdash")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("一个例子：按同一串动作开环推演 4 s", "时间（s）", "车距（m）", height=300)
    for m in range(max(MODEL_ENS)):
        kw = {"legend_label": "每个集成成员的预测"} if m == 0 else {}
        f2.line("t", f"m{m}", source=grid.source("ex"), color=pp.COLORS["primary"], line_alpha=0.65, line_width=1.6,
                **kw)
    f2.line("t", "gap", source=grid.source("ex_true"), color="#17202B", line_width=2.4, legend_label="真实车距")
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 4：MPC 闭环：数据量 × 集成数 × 时域
# ---------------------------------------------------------------------------
def fig_mpc_grid():
    ms = model_stats()
    ps = physics_stats()
    acc = acc_job(0)
    tr_acc = acc["traj"]

    def traj_cols(tr):
        tr = np.asarray(tr)
        return {"t": tr[:, 0], "err": tr[:, 1] - tr[:, 2], "a": tr[:, 5], "gap": tr[:, 1]}

    def compute(n_data, n_ens, H):
        r0 = model_job(n_data, n_ens, 0)
        d = ms[(n_data, n_ens)][H]
        ph = physics_job(H, 0)
        return {"learned": traj_cols(r0["mpc"][H]["traj"]), "phys": traj_cols(ph["traj"]),
                "metrics": {"学到模型的 MPC 回报": f"{d['return']:.1f}",
                            "物理模型 MPC 回报": f"{ps[H]['return']:.1f}",
                            "ACC 基线回报": f"{ps['acc']:.1f}",
                            "碰撞（3 个场景）": f"{d['coll']}",
                            "闭环中的一步模型均方误差": f"日志上的 {d['cl']:.1f} 倍",
                            "每步规划耗时": f"{d['ms']:.0f} ms"}}

    grid = pp.ParamGrid([pp.Param("n_data", MODEL_DATA, "训练数据量", unit="条转移", default=1000),
                         pp.Param("n_ens", MODEL_ENS, "集成成员数 K", widget="select", fmt="{:d}", default=5),
                         pp.Param("H", MPC_HS, "MPC 预测时域 H", unit="步（×0.1 s）", default=5)], compute)
    src_acc = ColumnDataSource(traj_cols(tr_acc))
    f1 = pp.make_figure("车距误差 gap − gap_des（场景 1，前车在 8.7 s 急刹）", "时间（s）", "m", height=280)
    f1.line("t", "err", source=src_acc, color=pp.COLORS["muted"], line_width=1.8, legend_label="ACC 基线")
    f1.line("t", "err", source=grid.source("phys"), color=pp.COLORS["accent"], line_width=1.8, line_dash="dashed",
            legend_label="物理模型 MPC")
    f1.line("t", "err", source=grid.source("learned"), color=pp.COLORS["primary"], line_width=2.4,
            legend_label="学到模型的 MPC")
    f1.add_layout(Span(location=0, dimension="width", line_color="#17202B", line_width=1, line_alpha=0.4))
    f1.legend.location = "bottom_right"
    f2 = pp.make_figure("自车加速度", "时间（s）", "m/s²", height=280, x_range=f1.x_range)
    f2.line("t", "a", source=src_acc, color=pp.COLORS["muted"], line_width=1.8)
    f2.line("t", "a", source=grid.source("phys"), color=pp.COLORS["accent"], line_width=1.8, line_dash="dashed")
    f2.line("t", "a", source=grid.source("learned"), color=pp.COLORS["primary"], line_width=2.2)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=3)


def fig_horizon_summary():
    """静态汇总：各数据量/集成数下，MPC 闭环代价（= −回报）随时域 H 的变化（3 个场景平均）。"""
    ms = model_stats()
    ps = physics_stats()
    f = pp.make_figure("闭环代价 vs 预测时域（3 个评估场景的平均）", "预测时域 H（步，×0.1 s）",
                       "代价 = −回报（对数坐标，越低越好）", height=360, x_axis_type="log", y_axis_type="log",
                       y_range=(12, 30000))
    cost = [-ps[H]["return"] for H in MPC_HS]
    f.line(MPC_HS, cost, color="#17202B", line_width=2, line_dash="dashed", legend_label="物理模型 MPC")
    f.scatter(MPC_HS, cost, color="#17202B", size=6)
    f.line([MPC_HS[0], MPC_HS[-1]], [-ps["acc"]] * 2, color=pp.COLORS["muted"], line_dash="dotted", line_width=2,
           legend_label="ACC 基线")
    for (n, e), col in zip([(300, 1), (300, 5), (3000, 1), (3000, 5)],
                           [pp.COLORS["danger"], pp.PALETTE[3], pp.PALETTE[1], pp.COLORS["primary"]]):
        ys = [-ms[(n, e)][H]["return"] for H in MPC_HS]
        f.line(MPC_HS, ys, color=col, line_width=2.2, legend_label=f"学到的模型：{n} 条数据，K = {e}")
        f.scatter(MPC_HS, ys, color=col, size=6)
    f.xaxis.ticker = MPC_HS
    f.legend.location = "top_left"
    return f


# ---------------------------------------------------------------------------
# 图 5：样本效率：学模型 + MPC vs SAC
# ---------------------------------------------------------------------------
def fig_sample_efficiency():
    c = curve_stats()
    f = pp.make_figure("评估代价 vs 用掉的真实环境步数（2 个固定评估场景，各 30 s）", "真实环境步数（对数坐标）",
                       "评估代价 = −回报（对数坐标，越低越好）", height=380, x_axis_type="log", y_axis_type="log")
    _add_band(f, pp.band_data(c["sc_steps"], -c["sc_eval"]), color=pp.COLORS["danger"],
                legend_label="SAC（无模型）")
    _add_band(f, pp.band_data(c["mb_steps"], -c["mb_eval"]), color=pp.COLORS["primary"],
                legend_label="学模型 + CEM-MPC（K = 5）")
    f.scatter(c["mb_steps"], -c["mb_eval"].mean(0), color=pp.COLORS["primary"], size=6)
    xr = [200, c["sc_steps"][-1] * 1.2]
    f.line(xr, [-c["acc"]] * 2, color=pp.COLORS["muted"], line_dash="dotted", line_width=2, legend_label="ACC 基线")
    f.line(xr, [-c["phys"]] * 2, color="#17202B", line_dash="dashed", line_width=1.5,
           legend_label="物理模型 MPC（已知模型）")
    f.legend.location = "top_right"
    return f


# ---------------------------------------------------------------------------
# 图 6：规划的代价（调参）：真实步数 vs 计算量
# ---------------------------------------------------------------------------
def fig_dyna_cost():
    s = dyna_stats()
    ns = [n for n in DYNA_NS]
    xs = [str(n) for n in ns]
    from bokeh.models import FactorRange
    f1 = pp.make_figure("学会（首次 ≤ 20 步）用掉的真实步数", "规划步数 n", "真实环境步数", height=280,
                        x_range=FactorRange(*xs))
    f1.vbar(x=xs, top=[s[n]["real_to20"] for n in ns], width=0.6, color=pp.COLORS["primary"])
    f2 = pp.make_figure("学会用掉的 Q 更新次数（真实 + 规划）", "规划步数 n", "Q 更新次数（对数）", height=280,
                        x_range=FactorRange(*xs), y_axis_type="log")
    f2.vbar(x=xs, top=[s[n]["upd_to20"] for n in ns], bottom=1, width=0.6, color=pp.COLORS["accent"])
    return row(f1, f2, sizing_mode="stretch_width")
