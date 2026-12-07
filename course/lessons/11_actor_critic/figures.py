"""11 课 Actor-Critic 与 GAE 的全部实验与交互图。build_page.py 只负责文字。

实验（全部经 rlcourse.common.cached 缓存到 course/.cache/11_actor_critic/，键 = 全部超参数 + seed）：
  - RoadChain（可精确求解的小 MDP，纯 numpy）：GAE(λ) / n 步优势的偏差²、方差与评论家误差 κ、γ 的关系；
  - CartPole：A2C 的 λ × γ 网格、熵系数 × 并行环境数网格（各 3 seed）；A2C 与 REINFORCE+基线对比（5 seed）；
  - Acrobot：A2C 不同 λ 与 REINFORCE 对比（3 seed）。
所有深度 RL 训练任务先用 pmap(workers=4) 一次并行跑完（子进程 torch 单线程），作图时只读结果。
"""
from __future__ import annotations

import time

import numpy as np
from bokeh.layouts import row
from bokeh.models import NumeralTickFormatter, Span

import rl_page as pp
from rlcourse.algos.actor_critic import (RoadChain, VecEnv, _build_net, a2c_loss, advantage_stats, compute_gae,
                                         gae_weights, train_a2c, train_reinforce)
from rlcourse.common import cached, pmap, spawn_seeds

SLUG = "11_actor_critic"
VERSION = 1
WORKERS = 4
SEEDS = spawn_seeds(1111, 5)          # 对比实验 5 个 seed；网格用前 3 个
GRID_SEEDS = SEEDS[:3]

# A2C 默认超参数（CartPole）。网格只改其中一两个。
BASE = dict(total_steps=100_000, n_envs=8, n_steps=16, gamma=0.99, lam=0.95, lr=1e-3,
            vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, hidden=64)
RF_BASE = dict(total_steps=100_000, batch_steps=128, gamma=0.99, lr=1e-3, vf_coef=0.5,
               ent_coef=0.01, max_grad_norm=0.5, hidden=64)
LAMS = [0.0, 0.5, 0.9, 0.95, 1.0]
GAMMAS = [0.9, 0.97, 0.99]
ENTS = [0.0, 0.01, 0.05, 0.2]
NENVS = [1, 4, 8, 16]
ACRO_LAMS = [0.0, 0.95, 1.0]
SOLVED = 195.0                         # CartPole 的传统"解决"线（最近 100 局平均 ≥ 195；这里用 20 局）

# RoadChain 偏差-方差实验
RC_KAPPAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
RC_GAMMAS = [0.9, 0.95, 0.99]
RC_LAMS = np.round(np.linspace(0, 1, 21), 3)
RC_NSTEPS = (1, 2, 4, 8, 16, 32)

_T0 = time.time()


def _log(msg):
    print(f"[11_actor_critic {time.time() - _T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 训练任务（带缓存）
# ---------------------------------------------------------------------------
def _timed(fn):
    t = time.time()
    out = fn()
    out["wall"] = time.time() - t
    return out


def a2c_run(env_id: str, seed: int, **over):
    cfg = dict(BASE, **over)
    return cached(SLUG, "a2c", lambda: _timed(lambda: train_a2c(env_id, seed=seed, **cfg)),
                  version=VERSION, env=env_id, seed=seed, **cfg)


def rf_run(env_id: str, seed: int, **over):
    cfg = dict(RF_BASE, **over)
    return cached(SLUG, "reinforce", lambda: _timed(lambda: train_reinforce(env_id, seed=seed, **cfg)),
                  version=VERSION, env=env_id, seed=seed, **cfg)


def all_jobs():
    jobs = []
    for s in GRID_SEEDS:                                   # 最慢的先跑（Acrobot 一局最多 500 步）
        for lam in ACRO_LAMS:
            jobs.append(("a2c", "Acrobot-v1", s, (("lam", lam),)))
        jobs.append(("rf", "Acrobot-v1", s, ()))
    for s in GRID_SEEDS:
        for n in NENVS:
            for ent in ENTS:
                jobs.append(("a2c", "CartPole-v1", s, (("ent_coef", ent), ("n_envs", n))))
    for s in GRID_SEEDS:
        for lam in LAMS:
            for g in GAMMAS:
                jobs.append(("a2c", "CartPole-v1", s, (("gamma", g), ("lam", lam))))
    for s in SEEDS:
        jobs.append(("a2c", "CartPole-v1", s, ()))
        jobs.append(("rf", "CartPole-v1", s, ()))
    # 去重（默认配置在几个网格里都出现）
    seen, out = set(), []
    for kind, env, s, over in jobs:
        key = (kind, env, s, tuple(sorted(dict(BASE if kind == "a2c" else RF_BASE, **dict(over)).items())))
        if key not in seen:
            seen.add(key)
            out.append((kind, env, s, over))
    return out


def run_all():
    jobs = all_jobs()

    def work(job):
        kind, env, s, over = job
        return (a2c_run if kind == "a2c" else rf_run)(env, s, **dict(over))

    _log(f"{len(jobs)} 个训练任务，workers={WORKERS}")
    pmap(work, jobs, workers=WORKERS)
    _log("训练完成")


def a2c_runs(env_id, seeds, **over):
    return [a2c_run(env_id, s, **over) for s in seeds]


def rf_runs(env_id, seeds, **over):
    return [rf_run(env_id, s, **over) for s in seeds]


def steps_axis(*figs):
    for f in figs:
        f.xaxis.formatter = NumeralTickFormatter(format="0a")


def stack(logs, field):
    return np.stack([np.asarray(lg[field], dtype=float) for lg in logs])


def summary(logs, solved=SOLVED):
    """几项汇总指标（每个 seed 先算，再取平均）。"""
    curves = stack(logs, "curve")
    grid = logs[0]["grid"]
    hit = []
    for c in curves:
        idx = np.where(c >= solved)[0]
        hit.append(grid[idx[0]] if len(idx) else np.nan)
    hit = np.asarray(hit)
    return {
        "last": float(curves[:, -10:].mean()),                 # 最后 10 个网格点（后 20% 训练）的平均
        "auc": float(curves.mean()),                           # 全程平均（越大越"省样本"）
        "eval": float(np.mean([lg["eval"] for lg in logs])),
        "hit": hit,                                            # 每个 seed 第一次达到 solved 的环境步数（nan = 没达到）
        "n_hit": int(np.sum(~np.isnan(hit))),
        "hit_mean": float(np.nanmean(hit)) if np.any(~np.isnan(hit)) else np.nan,
        "wall": float(np.mean([lg["wall"] for lg in logs])),
        "n_updates": int(logs[0].get("n_updates", 0)),
        "n_episodes": float(np.mean([lg["n_episodes"] for lg in logs])),
    }


def _fmt_hit(s, total):
    if s["n_hit"] == 0:
        return f"未达到（{total // 1000}k 步内）"
    return f"{s['hit_mean'] / 1000:.0f}k 步（{s['n_hit']}/{len(s['hit'])} 个 seed）"


# ---------------------------------------------------------------------------
# 图 0：GAE 的权重
# ---------------------------------------------------------------------------
GW_LAMS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
GW_N = 20


def fig_gae_weights():
    def compute(lam, gamma):
        n = np.arange(1, GW_N + 1)
        w = gae_weights(lam, GW_N)                          # 对 n 步优势 A^(n) 的权重
        k = np.arange(GW_N)
        wd = (gamma * lam) ** k                             # 对 δ_k 的权重
        horizon = 1.0 / (1.0 - gamma * lam) if gamma * lam < 1 else np.inf
        mean_n = float(np.sum(n * w))
        return {
            "w": {"n": n.astype(float), "w": w, "tail": np.where(n == GW_N, w, 0.0)},
            "d": {"k": k.astype(float), "wd": wd},
            "metrics": {"λ": f"{lam:g}", "γλ": f"{gamma * lam:.3f}",
                        "δ 的有效视野 1/(1−γλ)": "∞" if not np.isfinite(horizon) else f"{horizon:.1f} 步",
                        "n 的加权平均（前 20 项）": f"{mean_n:.1f}"},
        }

    grid = pp.ParamGrid([pp.Param("lam", GW_LAMS, "λ（GAE 参数）", default=0.9),
                         pp.Param("gamma", [0.9, 0.99], "γ（折扣）", default=0.99)], compute)
    f1 = pp.make_figure("GAE 给每个 n 步优势 A⁽ⁿ⁾ 的权重 (1−λ)λⁿ⁻¹", "n（往后看几步再用评论家自举）", "权重",
                        height=280, y_range=(0, 1.05))
    src = grid.source("w")
    f1.vbar(x="n", top="w", width=0.7, source=src, color=pp.COLORS["primary"], alpha=0.85,
            legend_label="权重")
    f1.vbar(x="n", top="tail", width=0.7, source=src, color=pp.COLORS["accent"], alpha=0.9,
            legend_label=f"n ≥ {GW_N} 的尾巴合计")
    f1.legend.location = "top_right"
    f2 = pp.make_figure("等价写法：每个 TD 误差 δₜ₊ₖ 的权重 (γλ)ᵏ", "k（往后第几步的 TD 误差）", "权重",
                        height=280, y_range=(0, 1.05))
    f2.vbar(x="k", top="wd", width=0.7, source=grid.source("d"), color=pp.COLORS["accent"], alpha=0.85)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 1：A2C 的同步 rollout（N 个环境 × T 步），episode 边界
# ---------------------------------------------------------------------------
def rollout_layout(n_envs=4, n_steps=40, seed=3):
    """随机策略在 CartPole 上走一次 N×T 的 rollout，记录每格属于第几局、哪里终止/截断。"""
    def compute():
        venv = VecEnv("CartPole-v1", n_envs, seed)
        rng = np.random.default_rng(seed)
        ep_id = np.zeros((n_steps, n_envs), dtype=int)
        term = np.zeros((n_steps, n_envs), dtype=bool)
        cur = np.zeros(n_envs, dtype=int)
        for t in range(n_steps):
            ep_id[t] = cur
            _, _, te, tr = venv.step(rng.integers(0, 2, n_envs))
            term[t] = te | tr
            cur = cur + (te | tr)
        return {"ep": ep_id, "term": term}
    return cached(SLUG, "rollout", compute, version=VERSION, n=n_envs, T=n_steps, seed=seed)


def fig_rollout():
    d = rollout_layout()
    ep, term = d["ep"], d["term"]
    T, N = ep.shape
    xs, ys, colors = [], [], []
    pal = [pp.COLORS["primary"], "#5FA8B0"]
    for i in range(N):
        for t in range(T):
            xs.append(t)
            ys.append(N - 1 - i)
            colors.append(pal[ep[t, i] % 2])
    f = pp.make_figure("一次 rollout：N = 4 个环境同步各走 T = 40 步（同一种颜色 = 同一局）",
                       "时间步 t（rollout 内）", "", height=220, x_range=(-1, T + 3.5), y_range=(-0.8, N - 0.2))
    f.rect(xs, ys, width=0.92, height=0.7, color=colors, alpha=0.85, line_color=None)
    tx, ty = np.where(term)
    f.scatter(tx + 0.5, N - 1 - ty, marker="x", size=13, line_width=3, color=pp.COLORS["danger"],
              legend_label="这一步后杆倒了：终止，A 的递推在此切断")
    f.scatter([T - 0.4] * N, list(range(N)), marker="triangle", angle=-np.pi / 2, size=11,
              color=pp.COLORS["accent"], legend_label="rollout 末尾：用 V(s_{t+1}) 自举")
    f.yaxis.ticker = list(range(N))
    f.yaxis.major_label_overrides = {N - 1 - i: f"环境 {i + 1}" for i in range(N)}
    f.legend.location = "top_right"
    f.legend.orientation = "horizontal"
    f.legend.label_text_font_size = "11px"
    f.add_layout(f.legend[0], "below")
    return f


def rollout_stats():
    d = rollout_layout()
    return {"n_term": int(d["term"].sum()), "n_cells": int(d["term"].size)}


# ---------------------------------------------------------------------------
# 图 2：RoadChain 上 GAE(λ) / n 步优势的偏差-方差
# ---------------------------------------------------------------------------
def road_stats(kappa, gamma):
    chain = RoadChain()
    return cached(SLUG, "road", lambda: advantage_stats(chain, gamma, kappa, RC_LAMS, nsteps=RC_NSTEPS),
                  version=VERSION, kappa=kappa, gamma=gamma, lams=list(RC_LAMS), nsteps=RC_NSTEPS,
                  n=chain.n, slip=chain.slip, p=chain.p_forward, rs=chain.reward_std)


def road_all():
    for k in RC_KAPPAS:
        for g in RC_GAMMAS:
            road_stats(k, g)


def fig_bias_variance():
    def compute(kappa, gamma):
        o = road_stats(kappa, gamma)
        i_best = int(np.argmin(o["mse"]))
        n = np.asarray(RC_NSTEPS, dtype=float)
        return {
            "bv": {"lam": RC_LAMS.astype(float), "bias2": o["bias2"], "var": o["var"], "mse": o["mse"]},
            "best": {"x": [float(RC_LAMS[i_best])], "y": [float(o["mse"][i_best])]},
            "nb": {"n": n, "bias2": o["bias2_n"], "var": o["var_n"], "mse": o["mse_n"]},
            "metrics": {"均方误差最小的 λ*": f"{RC_LAMS[i_best]:g}",
                        "λ=0（TD 误差）的 MSE": f"{o['mse'][0]:.2f}",
                        "λ=λ* 的 MSE": f"{o['mse'][i_best]:.2f}",
                        "λ=1（蒙特卡洛）的 MSE": f"{o['mse'][-1]:.2f}",
                        "λ=0 的偏差²": f"{o['bias2'][0]:.2f}"},
        }

    grid = pp.ParamGrid([pp.Param("kappa", RC_KAPPAS, "评论家误差 κ（相对 |V| 的噪声幅度）", default=0.2),
                         pp.Param("gamma", RC_GAMMAS, "γ（折扣）", default=0.95)], compute)
    f1 = pp.make_figure("GAE(λ) 优势估计：偏差² + 方差 = 均方误差", "λ", "（单位：回报²）", height=320,
                        x_range=(-0.02, 1.02))
    src = grid.source("bv")
    f1.line("lam", "bias2", source=src, color=pp.COLORS["danger"], line_width=2.4, legend_label="偏差²（评论家不准导致）")
    f1.line("lam", "var", source=src, color=pp.COLORS["accent"], line_width=2.4, legend_label="方差（随机性导致）")
    f1.line("lam", "mse", source=src, color=pp.COLORS["primary"], line_width=3, legend_label="均方误差 = 两者之和")
    f1.scatter("x", "y", source=grid.source("best"), size=12, color=pp.COLORS["primary"], marker="circle",
               legend_label="最小点 λ*")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("对照：n 步优势 A⁽ⁿ⁾（硬截断）", "n（对数轴）", "（单位：回报²）", height=320,
                        x_axis_type="log")
    src2 = grid.source("nb")
    for col, c, lab in [("bias2", pp.COLORS["danger"], "偏差²"), ("var", pp.COLORS["accent"], "方差"),
                        ("mse", pp.COLORS["primary"], "均方误差")]:
        f2.line("n", col, source=src2, color=c, line_width=2.4, legend_label=lab)
        f2.scatter("n", col, source=src2, color=c, size=6)
    f2.legend.location = "top_left"
    f2.xaxis.ticker = list(RC_NSTEPS)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def road_table():
    """给正文用的几个数：γ=0.95 时各 κ 的 λ* 与 MSE。"""
    out = {}
    for k in RC_KAPPAS:
        for g in RC_GAMMAS:
            o = road_stats(k, g)
            i = int(np.argmin(o["mse"]))
            out[(k, g)] = {"lam_star": float(RC_LAMS[i]), "mse0": float(o["mse"][0]), "mse1": float(o["mse"][-1]),
                           "mse_star": float(o["mse"][i]), "bias0": float(o["bias2"][0]),
                           "var0": float(o["var"][0]), "var1": float(o["var"][-1]),
                           "bias1": float(o["bias2"][-1])}
    return out


# ---------------------------------------------------------------------------
# 图 3：CartPole 上 A2C 的 λ × γ
# ---------------------------------------------------------------------------
def fig_lam_gamma():
    base = a2c_runs("CartPole-v1", GRID_SEEDS)
    grid_x = base[0]["grid"]

    def compute(lam, gamma):
        logs = a2c_runs("CartPole-v1", GRID_SEEDS, lam=lam, gamma=gamma)
        s = summary(logs)
        return {
            "cur": pp.band_data(grid_x, stack(logs, "curve")),
            "base": pp.band_data(grid_x, stack(base, "curve")),
            "ev": pp.band_data(grid_x, stack(logs, "expl_var")),
            "metrics": {"后 20% 训练回报": f"{s['last']:.0f}",
                        "全程平均回报": f"{s['auc']:.0f}",
                        "首次达到 195": _fmt_hit(s, BASE["total_steps"]),
                        "最终贪心评估": f"{s['eval']:.0f}"},
        }

    grid = pp.ParamGrid([pp.Param("lam", LAMS, "λ（GAE）", default=0.95),
                         pp.Param("gamma", GAMMAS, "γ（折扣）", default=0.99)], compute)
    f1 = pp.make_figure("训练回报（最近 20 局平均，3 个 seed）", "环境步数", "每局回报",
                        height=300, y_range=(0, 520))
    pp.add_band(f1, grid.source("base"), color=pp.COLORS["muted"], alpha=0.10, line_dash="dashed",
                legend_label="默认 λ=0.95, γ=0.99")
    pp.add_band(f1, grid.source("cur"), color=pp.COLORS["primary"], legend_label="当前设置")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("评论家的解释方差（1 = 完美，≤ 0 = 不如常数）", "环境步数", "解释方差",
                        height=300, y_range=(-0.6, 1.05))
    pp.add_band(f2, grid.source("ev"), color=pp.COLORS["accent"])
    f2.add_layout(Span(location=0, dimension="width", line_color="#999", line_dash="dashed"))
    steps_axis(f1, f2)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def lam_gamma_table():
    return {(lam, g): summary(a2c_runs("CartPole-v1", GRID_SEEDS, lam=lam, gamma=g)) for lam in LAMS for g in GAMMAS}


# ---------------------------------------------------------------------------
# 图 4：熵系数 × 并行环境数
# ---------------------------------------------------------------------------
def fig_ent_envs():
    base = a2c_runs("CartPole-v1", GRID_SEEDS)
    grid_x = base[0]["grid"]

    def compute(ent, n_envs):
        logs = a2c_runs("CartPole-v1", GRID_SEEDS, ent_coef=ent, n_envs=n_envs)
        s = summary(logs)
        return {
            "cur": pp.band_data(grid_x, stack(logs, "curve")),
            "base": pp.band_data(grid_x, stack(base, "curve")),
            "ent": pp.band_data(grid_x, stack(logs, "entropy")),
            "metrics": {"后 20% 训练回报": f"{s['last']:.0f}",
                        "每次更新的样本数 N×T": f"{n_envs * BASE['n_steps']}",
                        "梯度更新次数": f"{s['n_updates']:,}",
                        "单次训练用时": f"{s['wall']:.0f} s",
                        "最终贪心评估": f"{s['eval']:.0f}"},
        }

    grid = pp.ParamGrid([pp.Param("ent", ENTS, "熵系数 c_ent", default=0.01),
                         pp.Param("n_envs", NENVS, "并行环境数 N（每个环境走 T = 16 步）", fmt="{:d}", default=8)],
                        compute)
    f1 = pp.make_figure("训练回报（最近 20 局平均；3 个 seed）", "环境步数", "每局回报", height=300, y_range=(0, 520))
    pp.add_band(f1, grid.source("base"), color=pp.COLORS["muted"], alpha=0.10, line_dash="dashed",
                legend_label="默认 c_ent=0.01, N=8")
    pp.add_band(f1, grid.source("cur"), color=pp.COLORS["primary"], legend_label="当前设置")
    f1.legend.location = "top_left"
    f2 = pp.make_figure("策略熵（nats；黄色虚线 = 均匀随机 ln 2）", "环境步数", "熵", height=300, y_range=(0, 0.75))
    pp.add_band(f2, grid.source("ent"), color=pp.COLORS["accent"])
    f2.add_layout(Span(location=float(np.log(2)), dimension="width", line_color=pp.COLORS["accent"],
                       line_dash="dashed", line_width=2))
    steps_axis(f1, f2)
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def ent_envs_table():
    return {(e, n): summary(a2c_runs("CartPole-v1", GRID_SEEDS, ent_coef=e, n_envs=n)) for e in ENTS for n in NENVS}


# ---------------------------------------------------------------------------
# 图 5：A2C vs REINFORCE（CartPole 5 seed、Acrobot 3 seed）
# ---------------------------------------------------------------------------
def fig_vs_reinforce():
    a = a2c_runs("CartPole-v1", SEEDS)
    r = rf_runs("CartPole-v1", SEEDS)
    x = a[0]["grid"]
    f1 = pp.make_figure("CartPole：训练回报（5 个 seed）", "环境步数", "每局回报",
                        height=300, y_range=(0, 520))
    pp.add_band(f1, pp.band_data(x, stack(r, "curve")), color=pp.COLORS["muted"], legend_label="REINFORCE + 基线（λ=1，整局）")
    pp.add_band(f1, pp.band_data(x, stack(a, "curve")), color=pp.COLORS["primary"], legend_label="A2C（GAE λ=0.95）")
    f1.add_layout(Span(location=SOLVED, dimension="width", line_color=pp.COLORS["accent"], line_dash="dashed"))
    f1.legend.location = "top_left"
    a2 = a2c_runs("Acrobot-v1", GRID_SEEDS, lam=0.95)
    r2 = rf_runs("Acrobot-v1", GRID_SEEDS)
    f2 = pp.make_figure("Acrobot：训练回报（3 个 seed，越高越好）", "环境步数", "每局回报",
                        height=300, y_range=(-520, 0))
    pp.add_band(f2, pp.band_data(x, stack(r2, "curve")), color=pp.COLORS["muted"], legend_label="REINFORCE + 基线")
    pp.add_band(f2, pp.band_data(x, stack(a2, "curve")), color=pp.COLORS["primary"], legend_label="A2C（λ=0.95）")
    f2.legend.location = "bottom_right"
    steps_axis(f1, f2)
    return row(f1, f2, sizing_mode="stretch_width")


def fig_acrobot_lambda():
    x = a2c_runs("Acrobot-v1", GRID_SEEDS, lam=0.95)[0]["grid"]
    f = pp.make_figure("Acrobot：不同 λ 的 A2C（3 个 seed，越高越好）", "环境步数", "每局回报（最近 20 局平均）",
                       height=300, y_range=(-520, 0))
    for lam, c in zip(ACRO_LAMS, [pp.COLORS["danger"], pp.COLORS["primary"], pp.COLORS["accent"]]):
        pp.add_band(f, pp.band_data(x, stack(a2c_runs("Acrobot-v1", GRID_SEEDS, lam=lam), "curve")), color=c,
                    legend_label=f"λ = {lam:g}")
    f.legend.location = "bottom_right"
    steps_axis(f)
    return f


def compare_table():
    out = {
        "cp_a2c": summary(a2c_runs("CartPole-v1", SEEDS)),
        "cp_rf": summary(rf_runs("CartPole-v1", SEEDS)),
        "ac_rf": summary(rf_runs("Acrobot-v1", GRID_SEEDS), solved=-100.0),
    }
    for lam in ACRO_LAMS:
        out[f"ac_{lam:g}"] = summary(a2c_runs("Acrobot-v1", GRID_SEEDS, lam=lam), solved=-100.0)
    return out


# ---------------------------------------------------------------------------
# 页面里的小数值例子（都用本课代码算出）
# ---------------------------------------------------------------------------
def worked_example():
    """3 步小例子：r = [1, 1, 1]、V = [10, 9, 6]，第 3 步后终止。γ = 0.9。"""
    r = np.array([1.0, 1.0, 1.0])
    v = np.array([10.0, 9.0, 6.0])
    nv = np.array([9.0, 6.0, 0.0])
    term = np.array([False, False, True])
    out = {"r": r, "v": v, "nv": nv}
    for lam in (0.0, 0.5, 1.0):
        adv, ret = compute_gae(r, v, nv, term, term, 0.9, lam)
        out[lam] = adv
    out["delta"] = out[0.0]
    return out


def loss_example():
    """a2c_loss 的一个数值例子：2 个动作，logits 已知。"""
    import torch

    torch.manual_seed(0)
    net = _build_net(4, 2, 8)
    obs = torch.zeros(1, 4)
    p = net.dist(obs).probs[0].detach().numpy()
    loss, info = a2c_loss(net, obs, torch.tensor([1]), torch.tensor([2.0]), torch.tensor([0.0]), 0.5, 0.01)
    return {"p": p, "info": info, "loss": float(loss)}


def road_exact_values(gamma=0.95):
    chain = RoadChain()
    V, Q = chain.exact(gamma)
    return {"V": V, "Q": Q, "n": chain.n, "slip": chain.slip, "p": chain.p_forward, "rs": chain.reward_std}
