"""第 17 课的全部实验（不依赖 bokeh）：换道 DQN × 奖励方案、TTC 安全层、跟车 RL+MPC 混合、highway-env 对照。

所有训练/评估结果经 rlcourse.common.cached 缓存到 course/.cache/17_rl_for_driving/，
缓存键 = 奖励权重 / 环境参数 / 训练超参数（dataclass 全部字段）+ seed + 实验版本号。
run_all() 用 4 个进程并行跑完全部任务（冷启动约 10~15 分钟，有缓存时几秒）。
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import asdict, replace
from typing import Optional

import numpy as np

from rlcourse.algos import driving as D
from rlcourse.common import cached, pmap

SLUG = "17_rl_for_driving"
VERSION = 1
SEEDS = [0, 1, 2]
N_EVAL = 30                  # 换道：每个策略评估 30 个固定场景
N_EVAL_CAR = 20              # 跟车：20 个固定前车剖面
N_EVAL_HW = 6                # highway-env：每个 seed 6 个场景（慢）

R = D.RewardWeights
BASE_W = R(speed=1.0, collision=50.0, lane_change=0.1)

#: 奖励方案（交互图的下拉框）。每个方案只改一两处，便于对照
PRESETS = OrderedDict([
    ("① 基准：速度 1、碰撞 50、换道 0.1", BASE_W),
    ("② 碰撞罚太轻：碰撞 5", replace(BASE_W, collision=5.0)),
    ("③ 正向奖励、不罚碰撞：碰撞 0", replace(BASE_W, collision=0.0)),
    ("④ 负向奖励、不罚碰撞（奖励黑客）", replace(BASE_W, collision=0.0, offset=-1.0)),
    ("⑤ 负向奖励 + 碰撞 50", replace(BASE_W, offset=-1.0)),
    ("⑥ 奖励换道（奖励黑客）：换道 −0.3", replace(BASE_W, lane_change=-0.3)),
    ("⑦ 重罚换道：换道 1.0", replace(BASE_W, lane_change=1.0)),
    ("⑧ 加舒适项：jerk 权重 1.0", replace(BASE_W, comfort=1.0)),
])
PRESET_NAMES = list(PRESETS)
RULE = "规则司机（IDM/MOBIL 风格）"
TTCS = [None, 1.0, 2.0, 3.0, 4.0]
TTC_LABELS = ["关", "1 s", "2 s", "3 s", "4 s"]

LANE_CFG = D.LaneDQNConfig(total_steps=30_000, lr=1e-3, target_period=500, eps_decay_steps=10_000,
                           train_freq=4, batch_size=128)
HUBER_CFG = replace(LANE_CFG, loss="huber")
LANE_PARAMS = D.LaneEnvParams()
DR_PARAMS = replace(LANE_PARAMS, randomize=True)

# 跟车：三种混合接口 + 基线
SAC_CFG = D.HybridSACConfig()
CAR_METHODS = OrderedDict([
    ("经典 ACC（线性反馈）", ("acc", None)),
    ("舒适型 MPC（RL 的底座）", ("mpc", D.MPC_COMFORT)),
    ("按奖励调好的 MPC（参照）", ("mpc", D.MPC_MATCHED)),
    ("纯 RL（SAC 直接出加速度）", ("rl", "pure")),
    ("残差 RL（MPC + SAC 修正）", ("rl", "residual")),
    ("RL 调 MPC 权重", ("rl", "weights")),
])
PLANT_NAMES = list(D.PLANTS)


# =============================================================================
# 单个任务（全部带缓存）
# =============================================================================
def lane_run(preset: str, seed: int, kind: str = "main") -> dict:
    """kind: main（默认超参）/ huber（Huber 损失）/ dr（域随机化训练）。"""
    w = PRESETS[preset]
    cfg = HUBER_CFG if kind == "huber" else LANE_CFG
    params = DR_PARAMS if kind == "dr" else LANE_PARAMS
    return cached(SLUG, "lane_dqn", lambda: D.train_lane_dqn(w, seed, cfg, params), version=VERSION,
                  w=asdict(w), seed=seed, cfg=asdict(cfg), params=asdict(params))


def _ranked_for(preset: str, seed: int, kind: str = "main"):
    if preset == RULE:
        return lambda o: D.rule_ranked(o)
    out = lane_run(preset, seed, kind)
    return D.q_policy_ranked(D.load_q_net(out["state"], LANE_CFG.hidden))


def lane_eval(preset: str, seed: int, ttc: Optional[float], kind: str = "main") -> dict:
    """在 30 个固定场景上评估（可叠加安全层）。seed 0 额外记录第 1 个场景的轨迹（鸟瞰回放）。"""
    record = 1 if seed == SEEDS[0] else 0
    w = PRESETS.get(preset, BASE_W)

    def fn():
        return D.evaluate_lane(_ranked_for(preset, seed, kind), N_EVAL, shield_ttc=ttc,
                               params=LANE_PARAMS, weights=w, record=record)
    # 缓存键：评估环境参数 + 被评估策略的训练配置（kind 决定用哪套超参 / 训练环境）
    train_cfg = HUBER_CFG if kind == "huber" else LANE_CFG
    train_params = DR_PARAMS if kind == "dr" else LANE_PARAMS
    return cached(SLUG, "lane_eval", fn, version=VERSION, preset=preset, seed=seed, ttc=ttc, kind=kind,
                  w=asdict(w), n=N_EVAL, record=record, cfg=asdict(train_cfg), params=asdict(LANE_PARAMS),
                  train_params=asdict(train_params))


def car_run(mode: str, seed: int) -> dict:
    return cached(SLUG, "car_sac", lambda: D.train_hybrid_sac(mode, seed, SAC_CFG), version=VERSION,
                  mode=mode, seed=seed, cfg=asdict(SAC_CFG), mpc=D.MPC_COMFORT)


def car_eval(method: str, plant_name: str, seed: int) -> dict:
    kind, arg = CAR_METHODS[method]
    plant = D.PLANTS[plant_name]
    record = 1 if seed == SEEDS[0] else 0

    def fn():
        if kind == "acc":
            return D.evaluate_car(D.acc_rule_u(), "pure", plant, N_EVAL_CAR, record=record)
        if kind == "mpc":
            return D.evaluate_car(D.mpc_policy_u("residual"), "residual", plant, N_EVAL_CAR, record=record,
                                  mpc_weights=arg)
        out = car_run(arg, seed)
        pol = D.load_car_policy(out["actor"], arg, SAC_CFG.hidden)
        return D.evaluate_car(pol, arg, plant, N_EVAL_CAR, record=record,
                              residual_scale=SAC_CFG.residual_scale)
    return cached(SLUG, "car_eval", fn, version=VERSION, method=method, plant=asdict(plant), seed=seed,
                  n=N_EVAL_CAR, cfg=asdict(SAC_CFG), mpc=D.MPC_COMFORT)


def car_curve_ref(method: str) -> float:
    """基线方法（不训练）在学习曲线所用的同一批评估场景上的回报（名义环境、eval_episodes 个场景），
    这样学习曲线图里的水平参照线和 RL 曲线是在同一批前车剖面上比的。"""
    kind, arg = CAR_METHODS[method]

    def fn():
        kw = dict(n_episodes=SAC_CFG.eval_episodes, seed0=D.EVAL_SEED + 5_000)
        if kind == "acc":
            return D.evaluate_car(D.acc_rule_u(), "pure", D.Plant(), **kw)["return"]
        return D.evaluate_car(D.mpc_policy_u("residual"), "residual", D.Plant(), mpc_weights=arg, **kw)["return"]
    assert kind != "rl"
    return cached(SLUG, "car_curve_ref", fn, version=VERSION, method=method, arg=arg,
                  n=SAC_CFG.eval_episodes)


HW_POLICIES = OrderedDict([
    ("规则司机", (RULE, "main", None)),
    ("规则司机 + 安全层", (RULE, "main", 3.0)),
    ("DQN（基准奖励）", (PRESET_NAMES[0], "main", None)),
    ("DQN + 安全层", (PRESET_NAMES[0], "main", 3.0)),
    ("DQN（域随机化训练）", (PRESET_NAMES[0], "dr", None)),
    ("DQN（域随机化）+ 安全层", (PRESET_NAMES[0], "dr", 3.0)),
])


def hw_eval(policy: str, seed: int) -> dict:
    preset, kind, ttc = HW_POLICIES[policy]
    return cached(SLUG, "hw_eval", lambda: D.evaluate_highway(_ranked_for(preset, seed, kind), N_EVAL_HW,
                                                             seed0=D.EVAL_SEED + 100 * seed, shield_ttc=ttc),
                  version=VERSION, policy=policy, seed=seed, n=N_EVAL_HW, cfg=asdict(LANE_CFG),
                  train_params=asdict(DR_PARAMS if kind == "dr" else LANE_PARAMS), hw=D.HIGHWAY_CONFIG)


def seeds_for(preset_or_method: str):
    return SEEDS[:1] if preset_or_method in (RULE,) else SEEDS


# =============================================================================
# 全部任务
# =============================================================================
def run_all(workers: int = 4):
    t0 = time.time()

    def do(job):
        kind, *args = job
        {"lane": lane_run, "car": car_run, "lane_eval": lane_eval, "car_eval": car_eval,
         "hw": hw_eval}[kind](*args)
        return 0

    # 第 1 批：训练（最慢的 SAC 先跑，负载更均衡）
    train = [("car", m, s) for m in ("pure", "residual", "weights") for s in SEEDS]
    train += [("lane", p, s) for p in PRESET_NAMES for s in SEEDS]
    train += [("lane", PRESET_NAMES[0], s, "huber") for s in SEEDS]
    train += [("lane", PRESET_NAMES[0], s, "dr") for s in SEEDS]
    pmap(do, train, workers=workers)
    print(f"  [17] 训练完成/读缓存：{time.time() - t0:.1f} s（{len(train)} 个任务）")
    # 第 2 批：评估
    t1 = time.time()
    ev = [("hw", p, s) for p in HW_POLICIES for s in (SEEDS[:1] if HW_POLICIES[p][0] == RULE else SEEDS)]
    ev += [("lane_eval", p, s, t) for p in PRESET_NAMES for s in SEEDS for t in TTCS]
    ev += [("lane_eval", RULE, 0, t) for t in TTCS]
    ev += [("lane_eval", PRESET_NAMES[0], s, None, k) for s in SEEDS for k in ("huber", "dr")]
    ev += [("lane_eval", PRESET_NAMES[0], s, 3.0, "dr") for s in SEEDS]
    ev += [("car_eval", m, pl, s) for m in CAR_METHODS for pl in PLANT_NAMES
           for s in (SEEDS if CAR_METHODS[m][0] == "rl" else SEEDS[:1])]
    pmap(do, ev, workers=workers)
    print(f"  [17] 评估完成/读缓存：{time.time() - t1:.1f} s（{len(ev)} 个任务）")


# =============================================================================
# 汇总（页面用）
# =============================================================================
def lane_summary(preset: str, ttc: Optional[float], kind: str = "main") -> dict:
    """多 seed 汇总：每个指标的 (均值, 最小, 最大)。"""
    evs = [lane_eval(preset, s, ttc, kind) for s in (SEEDS[:1] if preset == RULE else SEEDS)]
    out = {}
    for k in ("collision", "speed", "jerk_rms", "lane_per_min", "override", "return"):
        v = np.array([e[k] for e in evs])
        out[k] = (float(v.mean()), float(v.min()), float(v.max()))
    out["traj"] = evs[0]["trajs"][0] if "trajs" in evs[0] else None
    return out


def lane_curves(preset: str, kind: str = "main") -> dict:
    runs = [lane_run(preset, s, kind) for s in SEEDS]
    return {"step": runs[0]["step"], **{k: np.array([r[k] for r in runs]) for k in ("collision", "speed", "return")},
            "train_collisions": np.array([r["train_collisions"] for r in runs]),
            "train_episodes": np.array([r["train_episodes"] for r in runs])}


def car_summary(method: str, plant_name: str) -> dict:
    kind = CAR_METHODS[method][0]
    evs = [car_eval(method, plant_name, s) for s in (SEEDS if kind == "rl" else SEEDS[:1])]
    out = {}
    for k in ("return", "collision", "jerk_rms", "gap_rmse", "min_gap"):
        v = np.array([e[k] for e in evs])
        out[k] = (float(v.mean()), float(v.min()), float(v.max()))
    out["traj"] = evs[0]["trajs"][0]
    return out


def car_curves(mode: str) -> dict:
    runs = [car_run(mode, s) for s in SEEDS]
    return {"step": runs[0]["step"], "return": np.array([r["return"] for r in runs]),
            "collision": np.array([r["collision"] for r in runs]),
            "train_collisions": np.array([r["train_collisions"] for r in runs]),
            "train_episodes": np.array([r["train_episodes"] for r in runs])}


def hw_summary(policy: str) -> dict:
    preset = HW_POLICIES[policy][0]
    evs = [hw_eval(policy, s) for s in (SEEDS[:1] if preset == RULE else SEEDS)]
    out = {}
    for k in ("collision", "speed", "jerk_rms", "lane_per_min", "override"):
        v = np.array([e[k] for e in evs])
        out[k] = (float(v.mean()), float(v.min()), float(v.max()))
    return out


def light_summary(policy: str) -> dict:
    """与 hw_summary 同名策略在本课轻量环境里的成绩（对照 sim-to-sim 差距）。"""
    preset, kind, ttc = HW_POLICIES[policy]
    return lane_summary(preset, ttc, kind)
