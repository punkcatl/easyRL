"""08 课 DQN 的全部实验与交互图。build_page.py 只负责文字。

实验（全部经 rlcourse.common.cached 缓存到 course/.cache/08_dqn/，键 = 配置全部字段 + seed）：
  - CartPole：默认 DQN ×4 seed；消融（去回放 / 去目标网络 / 都去掉）×4 seed；
    一次只改一个超参数的敏感性网格（学习率、回放容量、目标同步周期、ε 衰减步数，各 3 个非默认档）×3 seed；
    Huber(κ=1) 对照 ×3 seed。
  - 离散动作跟车（CarFollowingEnv）：DQN ×3 seed，与经典 ACC 反馈对比、闭环回放。
  - 环境单步耗时（CartPole / 跟车 / highway-v0），用于"工程实践"一节。
所有训练任务先用 pmap(workers=4) 一次并行跑完（子进程 torch 单线程），作图时只读结果。
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Span

import rl_page as pp
from rlcourse.algos.dqn import (CAR_ACTIONS, DQNConfig, acc_policy, evaluate, make_env, make_eps_fn,
                                probe_states, rollout_car, train_dqn)
from rlcourse.common import cached, episode_to_step_curve, pmap, spawn_seeds

SLUG = "08_dqn"
VERSION = 1
SEEDS = spawn_seeds(808, 4)          # CartPole：默认/消融用 4 个，网格用前 3 个
GRID_SEEDS = SEEDS[:3]
CAR_SEEDS = spawn_seeds(1808, 3)
WORKERS = 4

BASE = DQNConfig()                    # CartPole 默认超参数（见 rlcourse/algos/dqn.py）
Q_MAX = 1.0 / (1.0 - BASE.gamma)      # CartPole 每步奖励 1：Q 的理论上限 1/(1-γ) = 100

PURE = "纯在线（每步只用最新 1 条，两者都去掉）"
ABLATIONS = {
    "完整 DQN": BASE,
    PURE: replace(BASE, use_replay=False, target_period=0, batch_size=1, train_freq=1),
    "去掉经验回放": replace(BASE, use_replay=False),
    "去掉目标网络": replace(BASE, target_period=0),
    "两者都去掉": replace(BASE, use_replay=False, target_period=0),
}

# 一次只改一个超参数：(显示名, 字段名, 4 个档位（从小到大）, 格式)
SWEEP = [
    ("学习率 lr", "lr", [1e-4, 5e-4, 2e-3, 5e-3], "{:.0e}"),
    ("回放容量 N", "buffer_size", [500, 2_000, 10_000, 50_000], "{:,}"),
    ("目标同步周期 C（梯度更新次数）", "target_period", [1, 10, 100, 1_000], "{:,}"),
    ("ε 衰减步数", "eps_decay_steps", [1_000, 5_000, 10_000, 25_000], "{:,}"),
]
HUBER = replace(BASE, loss="huber", huber_kappa=1.0)

CAR_CFG = DQNConfig(gamma=0.95, loss="huber", reward_scale=0.1, total_steps=40_000,
                    eps_decay_steps=15_000, eval_every=2_000,
                    env_kwargs={"dt": 0.2, "horizon": 150})
CAR_SCENARIOS = [20_001, 20_002, 20_003]   # 闭环回放用的 3 个前车场景（环境种子）

_T0 = time.time()


def _log(msg):
    print(f"[08_dqn {time.time() - _T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 训练任务（带缓存）
# ---------------------------------------------------------------------------
def _strip(log):
    log = dict(log)
    log.pop("agent", None)
    return log


def cartpole_run(cfg: DQNConfig, seed: int):
    return cached(SLUG, "cartpole", lambda: _strip(train_dqn("CartPole-v1", cfg, seed)),
                  version=VERSION, cfg=cfg.key(), seed=seed)


def _train_car(seed):
    log = train_dqn("CarFollowing", CAR_CFG, seed, keep_agent=True)
    agent = log.pop("agent")
    env = make_env("CarFollowing", **CAR_CFG.env_kwargs)
    log["rollouts"] = [rollout_car(agent.greedy, env, s) for s in CAR_SCENARIOS]
    return log


def car_run(seed: int):
    return cached(SLUG, "car", lambda: _train_car(seed), version=VERSION, cfg=CAR_CFG.key(),
                  scen=CAR_SCENARIOS, seed=seed)


def all_jobs():
    jobs = [("car", None, s) for s in CAR_SEEDS]                      # 最慢的先跑
    for cfg in ABLATIONS.values():
        for s in SEEDS:
            jobs.append(("cp", cfg, s))
    for _, field, values, _ in SWEEP:
        for v in values:
            cfg = replace(BASE, **{field: v})
            if cfg == BASE:
                continue
            for s in GRID_SEEDS:
                jobs.append(("cp", cfg, s))
    for s in GRID_SEEDS:
        jobs.append(("cp", HUBER, s))
    return jobs


RESULTS = {}


def run_all():
    """并行跑完（或从缓存读出）全部训练任务。"""
    jobs = all_jobs()

    def work(job):
        kind, cfg, s = job
        return car_run(s) if kind == "car" else cartpole_run(cfg, s)

    _log(f"{len(jobs)} 个训练任务，workers={WORKERS}")
    outs = pmap(work, jobs, workers=WORKERS)
    for (kind, cfg, s), out in zip(jobs, outs):
        RESULTS[(kind, _key(cfg) if cfg is not None else None, s)] = out
    _log("训练完成")


def _key(cfg):
    return repr(sorted(cfg.key().items()))


def runs(cfg, seeds):
    return [RESULTS[("cp", _key(cfg), s)] for s in seeds]


def stack(logs, field):
    return np.stack([lg[field] for lg in logs])


# ---------------------------------------------------------------------------
# 图 1：相邻样本的相关性（CartPole，随机策略）
# ---------------------------------------------------------------------------
def _autocorr(x, max_lag):
    x = np.asarray(x, float) - np.mean(x)
    var = np.dot(x, x) / len(x)
    return np.array([np.dot(x[:-k], x[k:]) / (len(x) * var) if k else 1.0 for k in range(max_lag + 1)])


def correlation_data():
    def compute():
        env = make_env("CartPole-v1")
        rng = np.random.default_rng(0)
        obs, _ = env.reset(seed=0)
        traj = []
        # 手写策略"杆往哪边倒就往哪边推"，70% 时间照做、30% 随机（让 episode 足够长，便于看相关性）
        while len(traj) < 20_000:
            a = int(obs[2] + 0.5 * obs[3] > 0) if rng.random() > 0.3 else int(rng.integers(2))
            nxt, r, term, trunc, _ = env.step(a)
            traj.append(obs)
            obs = nxt
            if term or trunc:
                obs, _ = env.reset()
        traj = np.asarray(traj)
        lags = 60
        ac = {name: _autocorr(traj[:, i], lags) for i, name in enumerate(["位置 x", "速度 ẋ", "杆角 θ", "角速度 θ̇"])}
        # 连续 B 条 vs 随机抽 B 条（B = 默认 batch 大小 128）：batch 内杆角的标准差（覆盖范围）
        B = BASE.batch_size
        starts = rng.integers(0, len(traj) - B, size=500)
        std_seq = np.mean([traj[s:s + B, 2].std() for s in starts])
        std_rand = np.mean([traj[rng.integers(0, len(traj), size=B), 2].std() for _ in range(500)])
        return {"lags": np.arange(lags + 1), "ac": ac, "seg": traj[:400], "std_seq": std_seq,
                "std_rand": std_rand, "std_all": traj[:, 2].std()}

    return cached(SLUG, "corr", compute, version=VERSION, batch=BASE.batch_size)


def fig_correlation():
    d = correlation_data()
    f1 = pp.make_figure("连续 400 步里的杆角 θ（相邻样本几乎一样）", "环境步数", "θ（rad）", height=260)
    f1.line(np.arange(len(d["seg"])), d["seg"][:, 2], color=pp.COLORS["primary"], line_width=1.8)
    f2 = pp.make_figure("自相关系数：相隔 k 步的两个状态有多像", "间隔 k（环境步数）", "相关系数", height=260,
                        y_range=(-1.0, 1.05))
    for (name, ac), c in zip(d["ac"].items(), pp.PALETTE):
        f2.line(d["lags"], ac, color=c, line_width=2, legend_label=name)
    f2.add_layout(Span(location=0, dimension="width", line_color="#999", line_dash="dashed"))
    f2.legend.location = "bottom_right"
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 2：Huber vs 均方误差（解析曲线）
# ---------------------------------------------------------------------------
def fig_huber_shape():
    d = np.linspace(-4, 4, 401)
    f1 = pp.make_figure("损失 L(δ)", "TD 误差 δ = y − Q(s,a)", "损失", height=260, y_range=(0, 6))
    f2 = pp.make_figure("梯度 ∂L/∂δ（决定这条样本\"推\"网络多用力）", "TD 误差 δ", "梯度", height=260)
    f1.line(d, 0.5 * d ** 2, color=pp.COLORS["muted"], line_width=2.2, legend_label="均方 ½δ²")
    f2.line(d, d, color=pp.COLORS["muted"], line_width=2.2, legend_label="均方：δ")
    for kappa, c in [(1.0, pp.COLORS["primary"]), (2.0, pp.COLORS["accent"])]:
        h = np.where(np.abs(d) <= kappa, 0.5 * d ** 2, kappa * (np.abs(d) - 0.5 * kappa))
        g = np.clip(d, -kappa, kappa)
        f1.line(d, h, color=c, line_width=2.2, legend_label=f"Huber κ={kappa:g}")
        f2.line(d, g, color=c, line_width=2.2, legend_label=f"Huber κ={kappa:g}")
    f1.legend.location = "top_center"
    f2.legend.location = "top_left"
    return row(f1, f2, sizing_mode="stretch_width")


# ---------------------------------------------------------------------------
# 图 3：ε 日程
# ---------------------------------------------------------------------------
def fig_eps_schedules():
    t = np.arange(0, BASE.total_steps + 1, 100)
    f = pp.make_figure("ε 日程：探索率随环境步数下降", "环境步数", "ε", height=260, y_range=(0, 1.05))
    for (label, cfg), c in zip([
        ("线性，1,000 步降完", replace(BASE, eps_decay_steps=1_000)),
        ("线性，10,000 步降完（本课默认）", BASE),
        ("线性，25,000 步降完", replace(BASE, eps_decay_steps=25_000)),
        ("指数，时间常数 5,000 步", replace(BASE, eps_schedule="exp", eps_decay_steps=5_000)),
    ], pp.PALETTE):
        fn = make_eps_fn(cfg)
        f.line(t, [fn(x) for x in t], color=c, line_width=2.2, legend_label=label,
               line_dash="dashed" if cfg.eps_schedule == "exp" else "solid")
    f.legend.location = "top_right"
    return f


# ---------------------------------------------------------------------------
# 图 4：默认 DQN 的训练回报 vs 评估回报
# ---------------------------------------------------------------------------
def default_stats():
    logs = runs(BASE, SEEDS)
    steps = logs[0]["eval_steps"]
    ev = stack(logs, "eval_returns")
    tr = np.stack([episode_to_step_curve(lg["ep_returns"], np.diff(np.concatenate([[0], lg["ep_ends"]])), steps)
                   for lg in logs])
    return steps, ev, tr, logs


def fig_train_vs_eval():
    steps, ev, tr, _ = default_stats()
    f = pp.make_figure("完整 DQN（CartPole，4 个 seed）：训练回报 vs 评估回报", "环境步数",
                       "每 episode 回报", height=300, y_range=(0, 520))
    pp.add_band(f, pp.band_data(steps, tr), color=pp.COLORS["muted"], legend_label="训练回报（带 ε 探索，最近结束的 episode）")
    pp.add_band(f, pp.band_data(steps, ev), color=pp.COLORS["primary"], legend_label="评估回报（贪心策略，5 个固定 episode 平均）")
    f.add_layout(Span(location=500, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed"))
    f.legend.location = "bottom_right"
    return f


def _qclip(q):
    return np.clip(q, 0.1, 1e9)


def _show_q_max(f, steps):
    """画出 Q 的理论上限（黄色虚线）。Span 不参与自动坐标范围，另画一个透明点把 100 纳入纵轴，
    否则所有曲线都低于 100 时虚线落在图外、看不见。"""
    f.add_layout(Span(location=Q_MAX, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed",
                      line_width=2))
    f.scatter([float(steps[0])], [Q_MAX], alpha=0.0, size=1)


# ---------------------------------------------------------------------------
# 图 5：消融
# ---------------------------------------------------------------------------
def _summary(logs):
    ev = stack(logs, "eval_returns")
    q = stack(logs, "q_probe")
    half = ev.shape[1] // 2
    return {"last": ev[:, -5:].mean(), "best": ev.max(axis=1).mean(), "qmax": q.max(),
            "qlast": q[:, -1].mean(), "auc": ev.mean(),
            # 后半程相邻两次评估之差的平均绝对值：曲线"大起大落"的程度
            "jump": np.abs(np.diff(ev[:, half:], axis=1)).mean()}


def ablation_table():
    rows = []
    for name, cfg in ABLATIONS.items():
        s = _summary(runs(cfg, SEEDS))
        rows.append((name, s))
    return rows


def fig_ablation():
    steps = runs(BASE, SEEDS)[0]["eval_steps"]
    full = runs(BASE, SEEDS)
    names = [n for n in ABLATIONS if n != "完整 DQN"]

    def compute(variant):
        logs = runs(ABLATIONS[variant], SEEDS)
        s = _summary(logs)
        return {
            "full": pp.band_data(steps, stack(full, "eval_returns")),
            "var": pp.band_data(steps, stack(logs, "eval_returns")),
            "qfull": pp.band_data(steps, _qclip(stack(full, "q_probe"))),
            "qvar": pp.band_data(steps, _qclip(stack(logs, "q_probe"))),
            "metrics": {"该变体：最后 5 次评估平均": f"{s['last']:.0f}",
                        "完整 DQN：最后 5 次评估平均": f"{_summary(full)['last']:.0f}",
                        "该变体：后半程相邻评估的平均跳变": f"{s['jump']:.0f}",
                        "完整 DQN：后半程平均跳变": f"{_summary(full)['jump']:.0f}",
                        "该变体：Q 探针最大值": f"{s['qmax']:.3g}",
                        "Q 的理论上限 1/(1−γ)": f"{Q_MAX:.0f}"},
        }

    grid = pp.ParamGrid([pp.Param("variant", names, "和完整 DQN 对比的变体", default=names[0])], compute)
    f1 = pp.make_figure("评估回报（贪心策略，5 个固定 episode 平均）", "环境步数", "回报", height=300,
                        y_range=(0, 520))
    pp.add_band(f1, grid.source("full"), color=pp.COLORS["primary"], legend_label="完整 DQN")
    pp.add_band(f1, grid.source("var"), color=pp.COLORS["danger"], legend_label="所选变体")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("Q 探针：500 个固定状态上 max Q 的平均（对数轴）", "环境步数", "Q", height=300,
                        y_axis_type="log")
    pp.add_band(f2, grid.source("qfull"), color=pp.COLORS["primary"], legend_label="完整 DQN")
    pp.add_band(f2, grid.source("qvar"), color=pp.COLORS["danger"], legend_label="所选变体")
    _show_q_max(f2, steps)
    f2.legend.location = "top_left"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=1)


# ---------------------------------------------------------------------------
# 图 6：超参数敏感性（一次只改一个）
# ---------------------------------------------------------------------------
def sweep_cfg(field, v):
    return replace(BASE, **{field: v})


def sweep_table():
    """{显示名: [(取值文字, 最后 5 次评估平均, Q 探针最大值, 是否默认)]}"""
    out = {}
    for label, field, values, fmt in SWEEP:
        rows = []
        for v in values:
            cfg = sweep_cfg(field, v)
            seeds = GRID_SEEDS
            s = _summary(runs(cfg, seeds))
            rows.append((fmt.format(v), s["last"], s["qmax"], cfg == BASE))
        out[label] = rows
    return out


def fig_sweep():
    steps = runs(BASE, SEEDS)[0]["eval_steps"]
    base = runs(BASE, GRID_SEEDS)
    labels = [s[0] for s in SWEEP]

    def compute(hyper, level):
        _, field, values, fmt = SWEEP[labels.index(hyper)]
        v = values[int(level) - 1]
        cfg = sweep_cfg(field, v)
        logs = runs(cfg, GRID_SEEDS)
        s = _summary(logs)
        return {
            "cur": pp.band_data(steps, stack(logs, "eval_returns")),
            "base": pp.band_data(steps, stack(base, "eval_returns")),
            "qcur": pp.band_data(steps, _qclip(stack(logs, "q_probe"))),
            "qbase": pp.band_data(steps, _qclip(stack(base, "q_probe"))),
            "metrics": {"当前取值": fmt.format(v) + ("（默认）" if cfg == BASE else ""),
                        "默认值": fmt.format(getattr(BASE, field)),
                        "最后 5 次评估平均": f"{s['last']:.0f}",
                        "默认设置": f"{_summary(base)['last']:.0f}",
                        "Q 探针最大值": f"{s['qmax']:.3g}"},
        }

    grid = pp.ParamGrid([pp.Param("hyper", labels, "改哪个超参数", default=labels[0]),
                         pp.Param("level", [1, 2, 3, 4], "取值档位（从小到大，见下方指标“当前取值”）", default=2)],
                        compute)
    f1 = pp.make_figure("评估回报（贪心策略，3 个 seed：线 = 均值，带 = 最小~最大）", "环境步数", "回报",
                        height=300, y_range=(0, 520))
    pp.add_band(f1, grid.source("base"), color=pp.COLORS["muted"], legend_label="默认设置", alpha=0.10,
                line_dash="dashed")
    pp.add_band(f1, grid.source("cur"), color=pp.COLORS["primary"], legend_label="当前设置")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("Q 探针（对数轴；黄色虚线 = 理论上限 100）", "环境步数", "Q", height=300,
                        y_axis_type="log")
    pp.add_band(f2, grid.source("qbase"), color=pp.COLORS["muted"], alpha=0.10, line_dash="dashed")
    pp.add_band(f2, grid.source("qcur"), color=pp.COLORS["primary"])
    _show_q_max(f2, steps)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 7：Huber vs MSE 实测
# ---------------------------------------------------------------------------
def huber_stats():
    return _summary(runs(BASE, GRID_SEEDS)), _summary(runs(HUBER, GRID_SEEDS))


def fig_huber_runs():
    steps = runs(BASE, SEEDS)[0]["eval_steps"]
    f1 = pp.make_figure("评估回报：均方误差 vs Huber(κ=1)", "环境步数", "回报", height=280,
                        y_range=(0, 520))
    f2 = pp.make_figure("Q 探针（黄色虚线 = 理论上限 100）", "环境步数", "Q", height=280)
    for cfg, c, name in [(BASE, pp.COLORS["primary"], "均方误差（默认）"), (HUBER, pp.COLORS["danger"], "Huber κ=1")]:
        logs = runs(cfg, GRID_SEEDS)
        pp.add_band(f1, pp.band_data(steps, stack(logs, "eval_returns")), color=c, legend_label=name)
        pp.add_band(f2, pp.band_data(steps, stack(logs, "q_probe")), color=c, legend_label=name)
    _show_q_max(f2, steps)
    f1.legend.location = "top_left"
    f2.legend.location = "top_left"
    return row(f1, f2, sizing_mode="stretch_width")


def terminal_td_error():
    """默认 DQN 训练结束时，终止转移与普通转移的 TD 误差量级（用 seed 0 重新训练一份小的不划算，
    这里用 Q 探针近似：普通转移 δ ≈ 1 + γQ − Q，终止转移 δ ≈ 1 − Q）。"""
    q = float(np.mean([lg["q_probe"][-1] for lg in runs(BASE, GRID_SEEDS)]))
    return q, 1.0 - q


# ---------------------------------------------------------------------------
# 图 8：跟车：DQN vs 经典 ACC
# ---------------------------------------------------------------------------
def car_logs():
    return [RESULTS[("car", None, s)] for s in CAR_SEEDS]


def acc_reference():
    """ACC 在同一组评估种子、同样 dt/horizon 下的回报（连续加速度，以及量化到 DQN 的 5 档）。"""
    def compute():
        env = make_env("CarFollowing", **CAR_CFG.env_kwargs)
        from rlcourse.envs import CarFollowingEnv
        cenv = CarFollowingEnv(**CAR_CFG.env_kwargs)
        acts = np.asarray(CAR_ACTIONS)
        cont = evaluate(acc_policy, cenv, CAR_CFG.eval_episodes)
        disc = evaluate(lambda o: int(np.argmin(np.abs(acts - acc_policy(o)[0]))), env, CAR_CFG.eval_episodes)
        rolls = [rollout_car(acc_policy, cenv, s) for s in CAR_SCENARIOS]
        # 100 个随机场景上的碰撞率（ACC 连续版）
        coll = np.mean([rollout_car(acc_policy, cenv, 30_000 + i)["collision"] for i in range(100)])
        return {"cont": cont, "disc": disc, "rolls": rolls, "coll": coll}

    return cached(SLUG, "acc", compute, version=VERSION, cfg=CAR_CFG.key(), scen=CAR_SCENARIOS)


def car_summary():
    logs = car_logs()
    ev = stack(logs, "eval_returns")
    acc = acc_reference()
    rolls = [lg["rollouts"] for lg in logs]
    n_coll = sum(r["collision"] for rs in rolls for r in rs)
    return {"dqn_last": ev[:, -5:].mean(), "dqn_best": ev.max(1).mean(), "acc": acc["cont"],
            "acc_disc": acc["disc"], "dqn_coll": n_coll, "n_roll": sum(len(rs) for rs in rolls),
            "acc_coll100": acc["coll"], "steps": logs[0]["eval_steps"], "ev": ev,
            "n_ep": float(np.mean([len(lg["ep_returns"]) for lg in logs]))}


CAR_YMIN = -400.0     # 跟车评估回报图的纵轴下限（个别评估点更低，图注里写明）


def fig_car_curve():
    s = car_summary()
    f = pp.make_figure("跟车（dt = 0.2 s，30 s 一个 episode）：DQN 的评估回报（3 个 seed）", "环境步数",
                       "评估回报（越接近 0 越好）", height=300, y_range=(CAR_YMIN, 10))
    pp.add_band(f, pp.band_data(s["steps"], s["ev"]), color=pp.COLORS["primary"], legend_label="DQN（5 档离散加速度）")
    f.line(s["steps"], np.full(len(s["steps"]), s["acc"]), color=pp.COLORS["accent"], line_width=2.5,
           line_dash="dashed", legend_label="经典 ACC 线性反馈（连续加速度）")
    f.line(s["steps"], np.full(len(s["steps"]), s["acc_disc"]), color=pp.COLORS["ref"], line_width=2,
           line_dash="dotted", legend_label="ACC 量化到同样 5 档")
    f.legend.location = "bottom_right"
    return f


def fig_car_rollout():
    logs = car_logs()
    acc = acc_reference()
    seed_names = [f"DQN seed {i + 1}" for i in range(len(CAR_SEEDS))]
    scen_names = [f"场景 {i + 1}" for i in range(len(CAR_SCENARIOS))]

    def compute(scen, who):
        i = scen_names.index(scen)
        r = logs[seed_names.index(who)]["rollouts"][i]
        a = acc["rolls"][i]
        return {
            "dqn": {"t": r["t"], "gap": r["gap"], "gap_des": r["gap_des"], "v": r["v_ego"], "vl": r["v_lead"],
                    "a": r["a"]},
            "acc": {"t": a["t"], "gap": a["gap"], "v": a["v_ego"], "a": a["a"]},
            "metrics": {"DQN 回报": f"{r['return']:.1f}" + ("（碰撞）" if r["collision"] else ""),
                        "ACC 回报": f"{a['return']:.1f}" + ("（碰撞）" if a["collision"] else ""),
                        "DQN 最小间距": f"{r['gap'].min():.1f} m", "ACC 最小间距": f"{a['gap'].min():.1f} m"},
        }

    grid = pp.ParamGrid([pp.Param("scen", scen_names, "前车速度场景", default=scen_names[0]),
                         pp.Param("who", seed_names, "DQN 策略（训练 seed）", default=seed_names[0])], compute)
    dqn, accs = grid.source("dqn"), grid.source("acc")
    f1 = pp.make_figure("间距", "时间（s）", "m", height=230)
    f1.line("t", "gap_des", source=dqn, color=pp.COLORS["muted"], line_dash="dashed", line_width=2,
            legend_label="期望间距 d₀ + T_h·v")
    f1.line("t", "gap", source=accs, color=pp.COLORS["accent"], line_width=2, legend_label="ACC")
    f1.line("t", "gap", source=dqn, color=pp.COLORS["primary"], line_width=2.2, legend_label="DQN")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("速度", "时间（s）", "m/s", height=230)
    f2.line("t", "vl", source=dqn, color=pp.COLORS["ref"], line_dash="dotted", line_width=2, legend_label="前车")
    f2.line("t", "v", source=accs, color=pp.COLORS["accent"], line_width=2, legend_label="ACC")
    f2.line("t", "v", source=dqn, color=pp.COLORS["primary"], line_width=2.2, legend_label="DQN")
    f2.legend.location = "bottom_left"
    f3 = pp.make_figure("加速度指令", "时间（s）", "m/s²", height=230)
    f3.line("t", "a", source=accs, color=pp.COLORS["accent"], line_width=2, legend_label="ACC")
    f3.step("t", "a", source=dqn, color=pp.COLORS["primary"], line_width=2, mode="after", legend_label="DQN")
    f3.legend.location = "bottom_left"
    return grid.layout(row(f1, f2, f3, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 工程实践：环境单步耗时
# ---------------------------------------------------------------------------
def env_speed():
    def compute():
        out = {}
        for name, mk, n in [("CartPole-v1", lambda: make_env("CartPole-v1"), 5000),
                            ("跟车 CarFollowingEnv", lambda: make_env("CarFollowing"), 5000),
                            ("highway-v0（highway-env 默认配置）", _highway, 100)]:
            env = mk()
            env.reset(seed=0)
            rng = np.random.default_rng(0)
            t0 = time.perf_counter()
            for _ in range(n):
                _, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
                if term or trunc:
                    env.reset()
            out[name] = (time.perf_counter() - t0) / n
        return out

    return cached(SLUG, "envspeed", compute, version=VERSION)


def _highway():
    import gymnasium as gym
    import highway_env  # noqa: F401
    return gym.make("highway-v0")


def q_net_params():
    from rlcourse.algos.dqn import make_q_net
    from rlcourse.common.nets import num_params
    return {"cartpole": num_params(make_q_net(4, 2, BASE.hidden)),
            "highway": num_params(make_q_net(25, 5, (128, 128)))}


def probe_info():
    return probe_states("CartPole-v1").shape[0]
