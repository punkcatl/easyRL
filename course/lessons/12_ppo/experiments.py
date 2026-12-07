"""第 12 课的全部训练实验（不依赖 bokeh）：参数网格、实现细节消融、KL 早停、曲率观测对照。

所有结果经 rlcourse.common.cached 缓存到 course/.cache/12_ppo/，缓存键 = PPOConfig 全部字段 + 环境参数 + seed。
冷启动：run_all() 用 4 个进程并行跑完全部任务（183 次训练，每次约 5~70 s，视 K 与机器负载而定）。
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from rlcourse.algos.ppo import PPOConfig, config_key, train_ppo
from rlcourse.algos.ppo_lane_keeping import LaneKeepingParams
from rlcourse.common import cached, pmap

SLUG = "12_ppo"
VERSION = 1
SEEDS = [0, 1, 2]
BASE = PPOConfig()
NO_CLIP = "∞（不裁剪）"

# 交互网格：裁剪系数 ε × 更新轮数 K × 学习率
GRID_EPS = ["0.1", "0.2", "0.4", NO_CLIP]
GRID_EPOCHS = [1, 3, 10, 30]
GRID_LR = [3e-4, 1e-3, 3e-3]

# 实现细节消融（在默认配置上一次只改一处）
ABLATIONS: List[Tuple[str, dict]] = [
    ("完整 PPO（本课默认）", {}),
    ("去掉优势归一化", dict(norm_adv=False)),
    ("去掉梯度范数裁剪", dict(max_grad_norm=None)),
    ("去掉学习率退火", dict(anneal_lr=False)),
    ("默认初始化（非正交）", dict(ortho_init=False)),
    ("加上价值裁剪 c=0.2", dict(clip_vloss=0.2)),
    ("奖励不缩放（×1）", dict(reward_scale=1.0)),
    ("组合：不归一化优势 + 奖励不缩放", dict(norm_adv=False, reward_scale=1.0)),
    ("组合：再去掉梯度范数裁剪", dict(norm_adv=False, reward_scale=1.0, max_grad_norm=None)),
    ("bug：截断当终止", dict(bootstrap_trunc=False)),
    ("bug：用截断后的动作算 log π", dict(logp_on_clipped_action=True)),
]

# 最危险的组合：不裁剪 + 30 轮 + 学习率 3e-3，看 KL 早停能不能救
DANGER = dict(epochs=30, lr=3e-3)
TARGET_KL = 0.02

NO_KAPPA = LaneKeepingParams(observe_kappa=False)


def eps_value(eps_label: str) -> float:
    return math.inf if eps_label == NO_CLIP else float(eps_label)


def grid_cfg(eps_label: str, epochs: int, lr: float) -> PPOConfig:
    return replace(BASE, clip_eps=eps_value(eps_label), epochs=int(epochs), lr=float(lr))


def _compact(out: dict) -> dict:
    out = dict(out)
    out.pop("final_params", None)
    return out


def run(cfg: PPOConfig, seed: int, env: Optional[LaneKeepingParams] = None) -> dict:
    """一次训练（带缓存）。返回 train_ppo 的监控曲线 dict（不含网络参数）。"""
    env = env or LaneKeepingParams()

    def fn():
        t0 = time.time()
        out = _compact(train_ppo(cfg, seed, env_params=env))
        out["seconds"] = time.time() - t0
        return out

    return cached(SLUG, "run", fn, version=VERSION, seed=seed, env=asdict(env), **config_key(cfg))


def all_jobs() -> List[Tuple[PPOConfig, int, Optional[LaneKeepingParams]]]:
    jobs = []
    for epochs in sorted(GRID_EPOCHS, reverse=True):          # 贵的先跑，进程池更均衡
        for e in GRID_EPS:
            for lr in GRID_LR:
                for s in SEEDS:
                    jobs.append((grid_cfg(e, epochs, lr), s, None))
    for _, kw in ABLATIONS:
        for s in SEEDS:
            jobs.append((replace(BASE, **kw), s, None))
    for clip in (math.inf, 0.2):
        for s in SEEDS:
            jobs.append((replace(BASE, clip_eps=clip, target_kl=TARGET_KL, **DANGER), s, None))
    for s in SEEDS:
        jobs.append((BASE, s, NO_KAPPA))
    # 去重（默认配置在网格和消融里都出现）
    seen, uniq = set(), []
    for c, s, e in jobs:
        k = (tuple(sorted(config_key(c).items())), s, None if e is None else tuple(sorted(asdict(e).items())))
        if k not in seen:
            seen.add(k)
            uniq.append((c, s, e))
    return uniq


def run_all(workers: int = 4) -> None:
    jobs = all_jobs()
    pmap(lambda j: (run(*j), None)[1], jobs, workers=workers)


# ---------------------------------------------------------------------------
# 汇总指标
# ---------------------------------------------------------------------------
LEARNED = 190.0     # "学会了"的门槛：评估回报 ≥ 190（满分 200，LQR 约 199）


def metrics(out: dict) -> Dict[str, float]:
    ev = out["eval_return"]
    reached = np.flatnonzero(ev >= LEARNED)
    worst_after = float(ev[reached[0]:].min()) if len(reached) else float("nan")
    return {
        "final": float(ev[-5:].mean()),                 # 最后 5 轮评估回报
        "auc": float(ev[1:].mean()),                    # 全程平均（学得快不快）
        "first": float(out["steps"][reached[0]]) if len(reached) else float("nan"),
        "worst_after": worst_after,                     # 学会以后掉到过多低
        "kl": float(np.nanmean(out["kl"])),
        "kl_max": float(np.nanmax(out["kl"])),
        "kl_first": float(out["kl"][1]),
        "clipfrac": float(np.nanmean(out["clipfrac"])),
        "seconds": float(out.get("seconds", np.nan)),
    }


def seeds_runs(cfg: PPOConfig, env: Optional[LaneKeepingParams] = None) -> List[dict]:
    return [run(cfg, s, env) for s in SEEDS]


def seeds_metrics(cfg: PPOConfig, env: Optional[LaneKeepingParams] = None) -> Dict[str, np.ndarray]:
    ms = [metrics(o) for o in seeds_runs(cfg, env)]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}
