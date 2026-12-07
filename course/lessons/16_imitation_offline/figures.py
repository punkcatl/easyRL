"""第 16 课的实验与交互图。计算在 rlcourse/algos/imitation_offline*.py，这里只调度 + 缓存 + 画图。

run_all() 先用 pmap 把所有 (配置, seed) 并行训练并逐个缓存到 course/.cache/16_imitation_offline/，
之后各作图函数只读缓存。
"""
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Label, Span

import rl_page as pp
from rlcourse.algos import imitation_offline as IO
from rlcourse.algos.imitation_offline_env import (LaneParams, LQRExpert, RASTER_X, RASTER_Y, eval_set,
                                                  lane_raster, lqr_gain, observe, rollout)
from rlcourse.common import cached, pmap

SLUG = "16_imitation_offline"
P = LaneParams()
GAMMA = 0.95
Q_MAX = 1.0 / (1.0 - GAMMA)

# ---- 模仿学习网格 ----
SEEDS = [0, 1, 2]
N_DEMOS = [1, 2, 4, 8]
NOISES = [0.0, 0.02, 0.05, 0.1]
IL_CFG = IO.ILConfig(steps_first=1000, steps_iter=400)
DAGGER_ITERS = max(N_DEMOS)
IL_VERSION = 1

# ---- 离线 RL 网格 ----
DATASETS = {"专家（ε = 0）": 0.0, "专家 + 30% 随机动作": 0.3, "纯随机动作": 1.0}
ALPHAS = [0.0, 0.1, 0.5, 3.0, 10.0]
OFF_CFG = IO.OfflineConfig(gamma=GAMMA)
MIN_TRANS = 6000
OFF_VERSION = 1


def _cfg_key(cfg):
    from dataclasses import asdict
    return asdict(cfg)


# ---------------------------------------------------------------------------
# 训练任务（每个任务单独缓存）
# ---------------------------------------------------------------------------
def _slim(ev):
    return {k: (np.asarray(v, dtype=np.float32) if k == "abs_ey" else v) for k, v in ev.items()}


def bc_run(n, noise, seed):
    return cached(SLUG, "bc", lambda: _slim(IO.train_bc(n, noise, seed, IL_CFG, P)), version=IL_VERSION,
                  n=n, noise=noise, seed=seed, cfg=_cfg_key(IL_CFG), p=_cfg_key(P))


def dagger_run(noise, seed):
    return cached(SLUG, "dagger", lambda: [_slim(h) for h in IO.train_dagger(DAGGER_ITERS, noise, seed, IL_CFG, P)],
                  version=IL_VERSION, iters=DAGGER_ITERS, noise=noise, seed=seed, cfg=_cfg_key(IL_CFG), p=_cfg_key(P))


def dataset(eps, seed):
    return cached(SLUG, "dataset", lambda: IO.collect_offline_dataset(eps, seed, MIN_TRANS, P, GAMMA),
                  version=OFF_VERSION, eps=eps, seed=seed, n=MIN_TRANS, p=_cfg_key(P))


def offline_run(eps, alpha, seed):
    from dataclasses import replace
    cfg = replace(OFF_CFG, alpha=alpha)
    return cached(SLUG, "offline", lambda: IO.train_offline(dataset(eps, seed), cfg, seed, P),
                  version=OFF_VERSION, eps=eps, seed=seed, cfg=_cfg_key(cfg), n=MIN_TRANS, p=_cfg_key(P))


def dbc_run(eps, seed):
    return cached(SLUG, "dbc", lambda: IO.train_discrete_bc(dataset(eps, seed), seed, p=P, n_eval=OFF_CFG.n_eval,
                                                            gamma=GAMMA),
                  version=OFF_VERSION, eps=eps, seed=seed, n=MIN_TRANS, p=_cfg_key(P))


LONG_STEPS = 20000
LONG_ALPHAS = [0.0, 0.5]


def long_run(alpha, seed):
    """专家数据上训练更久（20000 次更新）：看 α = 0 时 Q 估计会不会一直涨。"""
    from dataclasses import replace
    cfg = replace(OFF_CFG, alpha=alpha, steps=LONG_STEPS, eval_every=1000)
    return cached(SLUG, "long", lambda: IO.train_offline(dataset(0.0, seed), cfg, seed, P),
                  version=OFF_VERSION, seed=seed, cfg=_cfg_key(cfg), n=MIN_TRANS, p=_cfg_key(P))


def long_mix_run(alpha, seed):
    """练习 10：同样训练 20000 次更新，但换成"专家 + 30% 随机"数据。"""
    from dataclasses import replace
    cfg = replace(OFF_CFG, alpha=alpha, steps=LONG_STEPS, eval_every=1000)
    return cached(SLUG, "long_mix", lambda: IO.train_offline(dataset(0.3, seed), cfg, seed, P),
                  version=OFF_VERSION, seed=seed, cfg=_cfg_key(cfg), n=MIN_TRANS, p=_cfg_key(P))


def run_all(workers=4):
    """并行跑完全部训练任务（有缓存的直接读）。先跑最慢的任务，负载更均衡。"""
    t0 = time.time()
    jobs = [("long", a, s) for a in LONG_ALPHAS for s in SEEDS]
    jobs += [("long_mix", a, s) for a in LONG_ALPHAS for s in SEEDS]
    jobs += [("dagger", nz, s) for nz in NOISES for s in SEEDS]
    jobs += [("offline", e, a, s) for e in DATASETS.values() for a in ALPHAS for s in SEEDS]
    jobs += [("bc", n, nz, s) for n in N_DEMOS for nz in NOISES for s in SEEDS]
    jobs += [("dbc", e, s) for e in DATASETS.values() for s in SEEDS]

    def do(job):
        kind, *args = job
        {"dagger": dagger_run, "offline": offline_run, "bc": bc_run, "dbc": dbc_run, "long": long_run,
         "long_mix": long_mix_run}[kind](*args)
        return 0

    # 先单进程生成数据集（离线 RL 和离散 BC 共用，避免多个进程重复生成）
    for e in DATASETS.values():
        for s in SEEDS:
            dataset(e, s)
    pmap(do, jobs, workers=workers)
    print(f"  [16] 全部训练任务完成/读缓存：{time.time() - t0:.1f} s（{len(jobs)} 个任务）")


# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
def expert_stats():
    roads, ey0, epsi0 = eval_set(24, 777, P)
    o = rollout(LQRExpert(P), roads, ey0, epsi0, P, gamma=GAMMA)
    return {"ret": float(o["ret"].mean()), "abs_ey": np.abs(o["ey"]).mean(axis=0),
            "offroad": float(o["offroad"].mean()), "K": lqr_gain(P)}


def il_table():
    """{(n, noise): {"bc_off": (seeds,), "dag_off": (seeds,), "bc_ey":..., "dag_ey":...}}"""
    out = {}
    for nz in NOISES:
        dags = [dagger_run(nz, s) for s in SEEDS]
        for n in N_DEMOS:
            bcs = [bc_run(n, nz, s) for s in SEEDS]
            out[(n, nz)] = {
                "bc_off": np.array([b["offroad"] for b in bcs]),
                "dag_off": np.array([d[n - 1]["offroad"] for d in dags]),
                "bc_ey": np.array([b["abs_ey"].mean() for b in bcs]),
                "dag_ey": np.array([d[n - 1]["abs_ey"].mean() for d in dags]),
                "bc_n": int(np.mean([b["n_samples"] for b in bcs])),
                "dag_n": int(np.mean([d[n - 1]["n_samples"] for d in dags])),
            }
    return out


def offline_table():
    """{(数据集名, α): {"q": (seeds,), "ret": (seeds,), "off": (seeds,)}}（最后一次评估）。"""
    out = {}
    for name, e in DATASETS.items():
        for a in ALPHAS:
            logs = [offline_run(e, a, s) for s in SEEDS]
            out[(name, a)] = {"q": np.array([lg["q_est"][-1] for lg in logs]),
                              "ret": np.array([lg["ret"][-1] for lg in logs]),
                              "off": np.array([lg["offroad"][-1] for lg in logs]),
                              "q_peak_ret_gap": np.array([lg["q_est"][-1] - lg["ret"][-1] for lg in logs])}
        out[(name, "bc")] = {"ret": np.array([dbc_run(e, s)["ret"] for s in SEEDS]),
                             "off": np.array([dbc_run(e, s)["offroad"] for s in SEEDS])}
        ds = [dataset(e, s) for s in SEEDS]
        out[(name, "data")] = {"ret": np.array([d["behavior_ret"] for d in ds]),
                               "n": int(np.mean([len(d["obs"]) for d in ds])),
                               "episodes": int(np.mean([d["n_episodes"] for d in ds])),
                               "act_frac": np.mean([np.bincount(d["act"], minlength=len(IO.ACTIONS)) / len(d["act"])
                                                    for d in ds], axis=0)}
    return out


def bc_loss_stats():
    """1 条示范、无扰动时 BC 的训练损失（最后 50 步平均）与专家动作的方差，3 个 seed。"""
    def compute():
        from rlcourse.common import set_global_seed
        out = []
        for s in SEEDS:
            set_global_seed(s)
            rng = np.random.default_rng(s + 1)
            obs, act = IO.collect_demos(1, 0.0, s, P)
            net = IO.make_policy_net(IL_CFG)
            _, losses = IO.bc_fit(net, IO.featurize(obs, IL_CFG, P), act, IL_CFG.steps_first, IL_CFG, rng)
            out.append((losses[-50:].mean(), np.var(act)))
        return np.array(out)
    return cached(SLUG, "bc_loss", compute, version=1, cfg=_cfg_key(IL_CFG), p=_cfg_key(P))


def tightrope_numbers(eps=0.01, T=100, n=4000, seed=0):
    bc, dag = IO.tightrope_expected_cost(eps, T)
    sim = IO.tightrope_simulate(eps, T, n, np.random.default_rng(seed))
    return {"bc": bc[-1], "dag": dag[-1], "approx": eps * T * T / 2, "sim": sim[:, -1].mean()}


def toy_numbers():
    """一维玩具的默认设置（α = 0 与 α = 0.3）下的 argmax 与 Q 估计。"""
    out = {}
    for a in (0.0, 0.3):
        r = _toy(a, 0.1)
        out[a] = r
    return out


# ---------------------------------------------------------------------------
# 图 1：走钢丝 —— 失误数随 T 的增长
# ---------------------------------------------------------------------------
def fig_tightrope():
    T = 200
    t = np.arange(1, T + 1)

    def compute(eps):
        bc, dag = IO.tightrope_expected_cost(eps, T)
        sim = IO.tightrope_simulate(eps, T, 3000, np.random.default_rng(int(eps * 1e4)))
        sub = np.arange(4, T, 10)
        return {"curve": {"t": t, "bc": bc, "dag": dag, "approx": eps * t ** 2 / 2},
                "sim": {"t": t[sub], "y": sim.mean(axis=0)[sub]},
                "metrics": {"T=100 BC 期望失误": f"{bc[99]:.1f}", "T=100 DAgger 期望失误": f"{dag[99]:.1f}",
                            "比值": f"{bc[99] / dag[99]:.1f} 倍"}}

    grid = pp.ParamGrid([pp.Param("eps", [0.002, 0.005, 0.01, 0.02, 0.05], "单步犯错概率 ε", default=0.01)], compute)
    f = pp.make_figure("走钢丝：累计失误数随时域 T 的增长", "时域 T（步）", "期望累计失误数", height=330)
    src = grid.source("curve")
    f.line("t", "bc", source=src, color=pp.COLORS["danger"], line_width=2.5, legend_label="BC：Σ[1-(1-ε)^t]")
    f.line("t", "approx", source=src, color=pp.COLORS["danger"], line_width=1.5, line_dash="dashed",
           legend_label="近似 εT²/2")
    f.scatter("t", "y", source=grid.source("sim"), color=pp.COLORS["danger"], size=6, marker="circle",
              fill_color="white", legend_label="BC 蒙特卡洛（3000 次）")
    f.line("t", "dag", source=src, color=pp.COLORS["primary"], line_width=2.5, legend_label="DAgger：εT")
    f.legend.location = "top_left"
    return grid.layout(f, ncols=1)


# ---------------------------------------------------------------------------
# 图 2："摄像头"栅格与数据覆盖
# ---------------------------------------------------------------------------
def _coverage(obs):
    img = lane_raster(obs, P).reshape(len(obs), len(RASTER_X), len(RASTER_Y))
    return img.max(axis=0)


def coverage_data():
    """4 条示范（无扰动 / 扰动 σ=0.05）的栅格覆盖，以及 1 s 之后（初始偏差已被专家拉回）状态的最大偏离。"""
    def compute():
        out = {}
        for key, nz in (("expert", 0.0), ("noisy", 0.05)):
            o, _ = IO.collect_demos(4, nz, 0, P)
            assert len(o) == 4 * P.horizon        # 专家从不驶出：rollout 按时间步堆叠，每步 4 条
            late = o[4 * 10:]                      # t ≥ 1 s
            out[key] = _coverage(o)
            out["ey_" + key] = float(np.abs(late[:, 0]).max())
            out["epsi_" + key] = float(np.abs(late[:, 1]).max() * 0.1)
        return out
    return cached(SLUG, "coverage", compute, version=3, p=_cfg_key(P))


RASTER_DATA = {"专家示范（无扰动）": "expert", "扰动示范 σ = 0.05": "noisy"}


def _unseen(ey, cov):
    img = lane_raster(observe(np.array([ey]), np.array([0.0]), np.array([0.0]), P), P).reshape(
        len(RASTER_X), len(RASTER_Y))
    return img, (img > 0.5) & (cov < 0.2)


def fig_raster():
    cov_all = coverage_data()
    XX, YY = np.meshgrid(RASTER_Y, RASTER_X)        # 列 = 横向（左为正），行 = 前方距离；横轴反向画，左边就是车的左边

    def color(v, base):
        v = np.clip(v, 0, 1)
        a = np.array([0xF4, 0xF6, 0xF8])
        b = np.array(base)
        c = (a + (b - a) * v[..., None]).astype(int)
        return ["#%02x%02x%02x" % tuple(x) for x in c.reshape(-1, 3)]

    def compute(data, ey):
        key = RASTER_DATA[data]
        cv = cov_all[key]
        img, unseen = _unseen(ey, cv)
        cov_colors = color(cv, [0x9A, 0xA3, 0xAF])
        img_colors = color(img, [0xD1, 0x8B, 0x00])
        return {
            "cov": {"x": XX.ravel(), "y": YY.ravel(), "c": cov_colors},
            "img": {"x": XX.ravel(), "y": YY.ravel(), "c": img_colors,
                    "a": np.where(img.ravel() > 0.15, 1.0, 0.0)},
            "bad": {"x": XX[unseen], "y": YY[unseen]},
            "metrics": {"车道线落在\"没亮过\"的格子数": f"{int(unseen.sum())}",
                        "示范里最大 |e_y|（1 s 后）": f"{cov_all['ey_' + key] * 100:.1f} cm",
                        "示范里最大 |e_ψ|（1 s 后）": f"{cov_all['epsi_' + key]:.3f} rad"},
        }

    grid = pp.ParamGrid([pp.Param("data", list(RASTER_DATA), "训练数据（4 条示范）", widget="select",
                                  default=list(RASTER_DATA)[0]),
                         pp.Param("ey", [0.0, 0.15, 0.3, 0.45, 0.6, 0.9], "车辆横向偏移 e_y", unit=" m", default=0.0)],
                        compute)
    kw = dict(x_range=(3.3, -3.3), y_range=(0, 25.5), tools="save")
    f1 = pp.make_figure("训练数据里每个格子最亮到多少（灰）", "横向 y（m，左为正）", "前方距离 x（m）", height=330, **kw)
    f1.rect("x", "y", width=0.25, height=2.0, source=grid.source("cov"), fill_color="c", line_color=None)
    f2 = pp.make_figure("当前这一帧：学生\"看到\"的车道线（黄）", "横向 y（m，左为正）", "前方距离 x（m）",
                        height=330, **kw)
    f2.rect("x", "y", width=0.25, height=2.0, source=grid.source("cov"), fill_color="c", line_color=None)
    f2.rect("x", "y", width=0.25, height=2.0, source=grid.source("img"), fill_color="c", fill_alpha="a",
            line_color=None)
    f2.scatter("x", "y", source=grid.source("bad"), marker="x", size=9, color=pp.COLORS["danger"], line_width=2)
    for f in (f1, f2):
        f.grid.visible = False
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


def raster_unseen_counts():
    """{(数据, e_y): 红叉个数}"""
    cov = coverage_data()
    return {(k, ey): int(_unseen(ey, cov[k])[1].sum()) for k in ("expert", "noisy") for ey in (0.3, 0.45, 0.6)}


# ---------------------------------------------------------------------------
# 图 2b：分布偏移——示范里的状态 vs 学生自己开到的状态
# ---------------------------------------------------------------------------
SHIFT_NOISES = ["无扰动", "扰动 σ = 0.05"]


def shift_data(noise, seed):
    def compute():
        res, (net, _opt, obs, _act, _rng) = IO.train_bc(1, noise, seed, IL_CFG, P, return_net=True)
        roads, ey0, epsi0 = eval_set(24, 777, P)
        o = rollout(IO.torch_policy(net, IL_CFG, P), roads, ey0, epsi0, P)
        so = o["obs"]
        sub = np.random.default_rng(0).permutation(len(so))[:900]
        return {"train": obs[:, :2].astype(np.float32), "student": so[sub, :2].astype(np.float32),
                "student_all_ey": np.abs(so[:, 0]).astype(np.float32), "offroad": res["offroad"]}
    return cached(SLUG, "shift", compute, version=1, noise=noise, seed=seed, cfg=_cfg_key(IL_CFG), p=_cfg_key(P))


def shift_numbers():
    out = {}
    for name, nz in zip(SHIFT_NOISES, (0.0, 0.05)):
        ds = [shift_data(nz, s) for s in SEEDS]
        out[name] = {
            "train_ey": np.array([np.abs(d["train"][:, 0]).max() for d in ds]),
            "train_epsi": np.array([np.abs(d["train"][:, 1]).max() * 0.1 for d in ds]),
            "beyond": np.array([np.mean(d["student_all_ey"] > np.abs(d["train"][:, 0]).max()) for d in ds]),
            "offroad": np.array([d["offroad"] for d in ds]),
        }
    return out


def fig_shift():
    def compute(noise, seed):
        d = shift_data(0.0 if noise == SHIFT_NOISES[0] else 0.05, seed)
        tr, st = d["train"], d["student"]
        lim = np.abs(tr[:, 0]).max()
        return {"train": {"x": tr[:, 0], "y": tr[:, 1] * 0.1},
                "student": {"x": st[:, 0], "y": st[:, 1] * 0.1},
                "box": {"x": [-lim, lim, lim, -lim, -lim],
                        "y": [-np.abs(tr[:, 1]).max() * 0.1, -np.abs(tr[:, 1]).max() * 0.1,
                              np.abs(tr[:, 1]).max() * 0.1, np.abs(tr[:, 1]).max() * 0.1,
                              -np.abs(tr[:, 1]).max() * 0.1]},
                "metrics": {"示范里最大 |e_y|": f"{lim * 100:.1f} cm",
                            "学生状态中 |e_y| 超出示范范围": f"{np.mean(d['student_all_ey'] > lim) * 100:.0f}%",
                            "BC 驶出率": f"{d['offroad'] * 100:.0f}%"}}

    grid = pp.ParamGrid([pp.Param("noise", SHIFT_NOISES, "示范数据（1 条）", widget="select", default=SHIFT_NOISES[0]),
                         pp.Param("seed", SEEDS, "随机种子", default=1)], compute)
    f = pp.make_figure("示范里的状态（黑）vs 学生在评估道路上开到的状态（红）", "横向误差 e_y（m）", "航向误差 e_ψ（rad）",
                       height=360, x_range=(-1.3, 1.3), y_range=(-0.45, 0.45))
    f.scatter("x", "y", source=grid.source("student"), size=4, color=pp.COLORS["danger"], alpha=0.35,
              legend_label="BC 学生自己开到的状态（抽样 900 个）")
    f.scatter("x", "y", source=grid.source("train"), size=6, color="#17202B", alpha=0.9, legend_label="示范数据的状态")
    f.line("x", "y", source=grid.source("box"), color=pp.COLORS["accent"], line_width=3, legend_label="示范数据的范围")
    for x in (-P.half_width, P.half_width):
        f.add_layout(Span(location=x, dimension="height", line_color=pp.COLORS["muted"], line_dash="dashed"))
    f.legend.location = "top_left"
    return grid.layout(f, ncols=2)


# ---------------------------------------------------------------------------
# 图 3：BC vs DAgger 主实验
# ---------------------------------------------------------------------------
def fig_il():
    ex = expert_stats()
    tt = np.arange(P.horizon + 1) * P.dt
    sub = np.arange(0, P.horizon + 1, 2)

    def compute(n, noise):
        bcs = [bc_run(n, noise, s) for s in SEEDS]
        dags = [dagger_run(noise, s) for s in SEEDS]
        bc_ey = np.array([b["abs_ey"] for b in bcs])
        dg_ey = np.array([d[n - 1]["abs_ey"] for d in dags])
        bc_curve = np.array([[bc_run(k, noise, s)["offroad"] * 100 for k in N_DEMOS] for s in SEEDS])
        dg_curve = np.array([[d[k - 1]["offroad"] * 100 for k in range(1, DAGGER_ITERS + 1)] for d in dags])
        return {
            "bc_t": pp.band_data(tt[sub], bc_ey[:, sub]),
            "dg_t": pp.band_data(tt[sub], dg_ey[:, sub]),
            "bc_n": pp.band_data(N_DEMOS, bc_curve),
            "dg_n": pp.band_data(np.arange(1, DAGGER_ITERS + 1), dg_curve),
            "now": {"x": [n, n], "y": [bc_curve[:, N_DEMOS.index(n)].mean(), dg_curve[:, n - 1].mean()]},
            "metrics": {"BC 驶出率": f"{np.mean([b['offroad'] for b in bcs]) * 100:.0f}%",
                        "DAgger 驶出率": f"{np.mean([d[n - 1]['offroad'] for d in dags]) * 100:.0f}%",
                        "BC 平均 |e_y|": f"{bc_ey.mean():.3f} m",
                        "DAgger 平均 |e_y|": f"{dg_ey.mean():.3f} m",
                        "标注样本数 BC / DAgger": f"{int(np.mean([b['n_samples'] for b in bcs]))} / "
                                              f"{int(np.mean([d[n - 1]['n_samples'] for d in dags]))}"},
        }

    grid = pp.ParamGrid([pp.Param("n", N_DEMOS, "专家标注的道路条数（示范数量）", unit=" 条", default=1),
                         pp.Param("noise", NOISES, "示范时注入的转角扰动 σ", default=0.0)], compute)
    f1 = pp.make_figure("偏离曲线：评估道路上的平均 |e_y|", "时间（s）", "|e_y|（m，驶出后记为 1.2）",
                        height=320, y_range=(0, 1.25))
    pp.add_band(f1, grid.source("bc_t"), color=pp.COLORS["danger"], legend_label="BC")
    pp.add_band(f1, grid.source("dg_t"), color=pp.COLORS["primary"], legend_label="DAgger")
    f1.line(tt, ex["abs_ey"], color=pp.COLORS["accent"], line_width=2, line_dash="dashed", legend_label="LQR 专家")
    f1.add_layout(Span(location=P.half_width, dimension="width", line_color=pp.COLORS["muted"], line_dash="dotted"))
    f1.legend.location = "top_left"
    f2 = pp.make_figure("驶出率 vs 专家标注的道路条数", "专家标注的道路条数", "驶出车道的比例（%）",
                        height=320, y_range=(-3, 103))
    pp.add_band(f2, grid.source("bc_n"), color=pp.COLORS["danger"], legend_label="BC")
    pp.add_band(f2, grid.source("dg_n"), color=pp.COLORS["primary"], legend_label="DAgger")
    f2.scatter("x", "y", source=grid.source("now"), size=11, color="#17202B", fill_color="white", line_width=2)
    f2.legend.location = "top_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 4：一维外推误差玩具 + CQL
# ---------------------------------------------------------------------------
TOY_GRID = np.linspace(-1, 1, 81)


def _toy(alpha, spread, n_seeds=5):
    def compute():
        rng = np.random.default_rng(0)
        da = np.clip(-0.2 + spread * rng.standard_normal(20), -1, 1)
        dr = IO.toy_true_q(da) + 0.1 * rng.standard_normal(20)
        qs = np.array([IO.toy_fit_q(da, dr, TOY_GRID, alpha, np.random.default_rng(100 + k)) for k in range(n_seeds)])
        am = TOY_GRID[qs.argmax(axis=1)]
        return {"da": da, "dr": dr, "qs": qs, "argmax": am, "qhat": qs.max(axis=1), "qtrue": IO.toy_true_q(am)}
    return cached(SLUG, "toy", compute, version=1, alpha=alpha, spread=spread, n=n_seeds)


def fig_toy():
    def compute(alpha, spread):
        r = _toy(alpha, spread)
        return {"fit": pp.band_data(TOY_GRID, r["qs"]),
                "data": {"x": r["da"], "y": r["dr"]},
                "pick": {"x": r["argmax"], "y": r["qhat"]},
                "metrics": {"argmax 离数据 > 0.3 的次数": f"{int(np.sum(np.abs(r['argmax'] - r['da'].mean()) > 0.3))} / 5",
                            "Q̂ 自以为": f"{r['qhat'].mean():.2f}",
                            "真实 Q": f"{r['qtrue'].mean():.2f}",
                            "高估量": f"{(r['qhat'] - r['qtrue']).mean():+.2f}"}}

    grid = pp.ParamGrid([pp.Param("alpha", [0.0, 0.03, 0.1, 0.3, 1.0, 3.0], "CQL 系数 α", default=0.0),
                         pp.Param("spread", [0.05, 0.1, 0.3, 0.6], "数据里动作的分散程度 σ_β", default=0.1)], compute)
    f = pp.make_figure("单状态问题：拟合的 Q̂(a)（5 次随机初始化）与真实 Q(a)", "动作 a（归一化转角）", "Q",
                       height=360, y_range=(-5.2, 2.6))
    f.line(TOY_GRID, IO.toy_true_q(TOY_GRID), color=pp.COLORS["accent"], line_width=2.5, line_dash="dashed",
           legend_label="真实 Q(a)")
    pp.add_band(f, grid.source("fit"), color=pp.COLORS["primary"], legend_label="拟合 Q̂(a)：均值与范围")
    f.scatter("x", "y", source=grid.source("data"), size=7, color="#17202B", alpha=0.7, legend_label="离线数据")
    f.scatter("x", "y", source=grid.source("pick"), size=12, marker="triangle", color=pp.COLORS["danger"],
              legend_label="argmax Q̂（每次初始化一个）")
    f.legend.location = "bottom_center"
    return grid.layout(f, ncols=2)


# ---------------------------------------------------------------------------
# 图 5：离线 DQN vs CQL
# ---------------------------------------------------------------------------
def fig_offline():
    tab = offline_table()

    def compute(data, alpha):
        e = DATASETS[data]
        logs = [offline_run(e, alpha, s) for s in SEEDS]
        steps = logs[0]["step"]
        q = np.array([lg["q_est"] for lg in logs])
        ret = np.array([lg["ret"] for lg in logs])
        d = tab[(data, "data")]
        return {"q": pp.band_data(steps, q), "ret": pp.band_data(steps, ret),
                "beh": {"x": [0, steps[-1]], "y": [d["ret"].mean()] * 2},
                "alpha_curve": pp.band_data(np.arange(len(ALPHAS)),
                                            np.array([[offline_run(e, a, s)["ret"][-1] for a in ALPHAS]
                                                      for s in SEEDS])),
                "alpha_q": pp.band_data(np.arange(len(ALPHAS)),
                                        np.array([[offline_run(e, a, s)["q_est"][-1] for a in ALPHAS]
                                                  for s in SEEDS])),
                "bc": {"x": [-0.2, len(ALPHAS) - 0.8], "y": [tab[(data, "bc")]["ret"].mean()] * 2},
                "metrics": {"Q 估计（最后）": f"{q[:, -1].mean():.1f}",
                            "真实折扣回报": f"{ret[:, -1].mean():.1f}",
                            "高估量": f"{(q[:, -1] - ret[:, -1]).mean():+.1f}",
                            "驶出率": f"{np.mean([lg['offroad'][-1] for lg in logs]) * 100:.0f}%",
                            "数据：转移数 / 行为回报": f"{d['n']} / {d['ret'].mean():.1f}"}}

    grid = pp.ParamGrid([pp.Param("data", list(DATASETS), "离线数据集", widget="select", default=list(DATASETS)[0]),
                         pp.Param("alpha", ALPHAS, "CQL 系数 α（0 = 普通离线 DQN）", default=0.0)], compute)
    f1 = pp.make_figure("Q 值估计 vs 真实回报（贪心策略）", "梯度更新次数", "折扣回报", height=330,
                        y_range=(-6, 45))
    pp.add_band(f1, grid.source("q"), color=pp.COLORS["danger"], legend_label="Q 估计：起点 max_a Q(s₀,a)")
    pp.add_band(f1, grid.source("ret"), color=pp.COLORS["primary"], legend_label="真实折扣回报（16 条评估道路）")
    f1.line("x", "y", source=grid.source("beh"), color=pp.COLORS["accent"], line_dash="dashed", line_width=2,
            legend_label="行为策略的回报")
    f1.add_layout(Span(location=Q_MAX, dimension="width", line_color=pp.COLORS["muted"], line_dash="dotted",
                       line_width=2))
    f1.add_layout(Label(x=150, y=Q_MAX + 0.4, text="理论上限 1/(1-γ) = 20", text_font_size="11px",
                        text_color="#687382"))
    f1.legend.location = "top_left"
    f1.legend.background_fill_alpha = 0.85
    f2 = pp.make_figure("这份数据上：α 对最终表现的影响", "CQL 系数 α", "折扣回报", height=330, y_range=(-6, 45))
    pp.add_band(f2, grid.source("alpha_curve"), color=pp.COLORS["primary"], legend_label="真实回报")
    pp.add_band(f2, grid.source("alpha_q"), color=pp.COLORS["danger"], legend_label="Q 估计", line_dash="dashed")
    f2.line("x", "y", source=grid.source("bc"), color=pp.COLORS["muted"], line_width=2, line_dash="dotdash",
            legend_label="离散 BC")
    f2.xaxis.ticker = list(range(len(ALPHAS)))
    f2.xaxis.major_label_overrides = {i: (f"{a:g}" if a else "0（DQN）") for i, a in enumerate(ALPHAS)}
    f2.add_layout(Span(location=Q_MAX, dimension="width", line_color=pp.COLORS["muted"], line_dash="dotted",
                       line_width=2))
    f2.legend.location = "bottom_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"), ncols=2)


# ---------------------------------------------------------------------------
# 图 6：调参总览（静态）
# ---------------------------------------------------------------------------
def fig_noise_heat():
    """BC 驶出率：示范数量 × 扰动 σ 的热力表（DAgger 同表对照）。"""
    tab = il_table()
    xs, ys, vals, txt, which = [], [], [], [], []
    for j, nz in enumerate(NOISES):
        for i, n in enumerate(N_DEMOS):
            for k, key in enumerate(("bc_off", "dag_off")):
                v = tab[(n, nz)][key].mean() * 100
                xs.append(i + k * (len(N_DEMOS) + 1))
                ys.append(j)
                vals.append(v)
                txt.append(f"{v:.0f}%")
                which.append(key)

    def col(v):
        t = min(v / 60.0, 1.0)
        a = np.array([0xEE, 0xF4, 0xF2])
        b = np.array([0xC2, 0x45, 0x3C])
        return "#%02x%02x%02x" % tuple((a + (b - a) * t).astype(int))

    src = ColumnDataSource({"x": xs, "y": ys, "c": [col(v) for v in vals], "t": txt})
    f = pp.make_figure("驶出率（3 个 seed 平均）：左 = BC，右 = DAgger", "专家标注的道路条数", "示范扰动 σ",
                       height=260, x_range=(-0.6, 2 * len(N_DEMOS) + 0.6), y_range=(-0.6, len(NOISES) - 0.4),
                       tools="save")
    f.rect("x", "y", width=0.95, height=0.92, source=src, fill_color="c", line_color=None)
    from bokeh.models import LabelSet
    f.add_layout(LabelSet(x="x", y="y", text="t", source=src, text_align="center", text_baseline="middle",
                          text_font_size="12px", text_color="#17202B"))
    ticks = list(range(len(N_DEMOS))) + [i + len(N_DEMOS) + 1 for i in range(len(N_DEMOS))]
    f.xaxis.ticker = ticks
    f.xaxis.major_label_overrides = {t: str(N_DEMOS[k % len(N_DEMOS)]) for k, t in enumerate(ticks)}
    f.yaxis.ticker = list(range(len(NOISES)))
    f.yaxis.major_label_overrides = {j: f"{nz:g}" for j, nz in enumerate(NOISES)}
    f.grid.visible = False
    return f


# ---------------------------------------------------------------------------
# 图 7：训练更久——离线 DQN 的 Q 估计发散（对数纵轴）
# ---------------------------------------------------------------------------
def long_numbers():
    out = {}
    for a in LONG_ALPHAS:
        logs = [long_run(a, s) for s in SEEDS]
        out[a] = {"q": np.array([lg["q_est"][-1] for lg in logs]), "ret": np.array([lg["ret"][-1] for lg in logs]),
                  "q5k": np.array([lg["q_est"][lg["step"] == OFF_CFG.steps][0] for lg in logs])}
    return out


def long_mix_numbers():
    out = {}
    for a in LONG_ALPHAS:
        logs = [long_mix_run(a, s) for s in SEEDS]
        out[a] = {"q": np.array([lg["q_est"][-1] for lg in logs]), "ret": np.array([lg["ret"][-1] for lg in logs]),
                  "off": np.array([lg["offroad"][-1] for lg in logs]),
                  "q5k": np.array([lg["q_est"][lg["step"] == OFF_CFG.steps][0] for lg in logs])}
    return out


def fig_long():
    f1 = pp.make_figure("Q 估计（对数纵轴）", "梯度更新次数", "起点 max_a Q(s₀,a)", height=300, y_axis_type="log",
                        y_range=(8, 2000))
    f2 = pp.make_figure("真实折扣回报（贪心策略）", "梯度更新次数", "折扣回报", height=300, y_range=(-1, 22))
    for a, color, name in zip(LONG_ALPHAS, (pp.COLORS["danger"], pp.COLORS["primary"]), ("离线 DQN（α = 0）", "CQL（α = 0.5）")):
        logs = [long_run(a, s) for s in SEEDS]
        st = logs[0]["step"]
        pp.add_band(f1, pp.band_data(st, np.array([lg["q_est"] for lg in logs])), color=color, legend_label=name)
        pp.add_band(f2, pp.band_data(st, np.array([lg["ret"] for lg in logs])), color=color, legend_label=name)
    for f in (f1, f2):
        f.add_layout(Span(location=Q_MAX, dimension="width", line_color=pp.COLORS["muted"], line_dash="dotted", line_width=2))
        f.add_layout(Span(location=OFF_CFG.steps, dimension="height", line_color=pp.COLORS["muted"], line_dash="dashed"))
    f1.legend.location = "top_left"
    f2.legend.location = "center_right"
    return row(f1, f2, sizing_mode="stretch_width")


def state_bc_offroad():
    """练习 6：学生直接看真实低维状态时，1 条示范、无扰动的 BC 驶出率（每个 seed 一个数）。"""
    from dataclasses import replace
    cfg = replace(IL_CFG, features="state")
    return [cached(SLUG, "bc_state", lambda s=s: IO.train_bc(1, 0.0, s, cfg, P)["offroad"], version=IL_VERSION,
                   seed=s, cfg=_cfg_key(cfg), p=_cfg_key(P)) for s in SEEDS]
