"""第 14 课的全部训练实验（带磁盘缓存，course/.cache/14_sac/）。

    python lessons/14_sac/experiments.py      # 冷启动先跑这个（4 进程并行），build_page.py 之后只读缓存

实验清单（seed 都是 SEEDS 里的 3 个）：
  GRID     Pendulum 上 SAC：温度设置（自动 α × 3 个目标熵 / 固定 α × 2）× 学习率 3 档
  COMPARE  Pendulum 与车道保持上 SAC / TD3 / PPO 的样本效率（SAC、TD3 保存最终演员，用于鲁棒性测试）
  NOCORR   车道保持上"忘了 tanh 对数概率修正"的 SAC（反面教材）
  PPOFAIL  车道保持上初始 σ = 1 的 PPO（探索噪声太大 → 均值被推出 ±1、学成 bang-bang，反面教材）
  SCALE    车道保持上固定 α = 0.2 / 1 的 SAC（奖励尺度与温度）
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
if COURSE not in sys.path:
    sys.path.insert(0, COURSE)

from rlcourse.algos.sac import SACConfig, env_signature, train_sac  # noqa: E402
from rlcourse.algos.sac_baselines import PPOConfig, TD3Config, train_ppo, train_td3  # noqa: E402
from rlcourse.common import cached, pmap, spawn_seeds  # noqa: E402

SLUG = "14_sac"
VERSION = 1
SEEDS = [int(s) for s in spawn_seeds(14, 3)]

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
GRID_STEPS = 5_000
LRS = [3e-4, 1e-3, 3e-3]
#: (下拉框文字, alpha_mode, alpha, target_entropy)
ALPHA_OPTS = [
    ("自动 α，目标熵 H̄ = −2", "auto", 0.2, -2.0),
    ("自动 α，目标熵 H̄ = −1（默认 = −动作维数）", "auto", 0.2, -1.0),
    ("自动 α，目标熵 H̄ = 0", "auto", 0.2, 0.0),
    ("固定 α = 0.05", "fixed", 0.05, None),
    ("固定 α = 1", "fixed", 1.0, None),
]
DEFAULT_ALPHA = ALPHA_OPTS[1][0]
DEFAULT_LR = 1e-3


def grid_cfg(alpha_label: str, lr: float) -> SACConfig:
    _, mode, alpha, h = next(o for o in ALPHA_OPTS if o[0] == alpha_label)
    return SACConfig(env_id="Pendulum-v1", total_steps=GRID_STEPS, lr=lr, alpha_mode=mode, alpha=alpha,
                     target_entropy=h)


ENVS = {"Pendulum-v1": "倒立摆 Pendulum-v1", "LaneKeep": "车道保持（第 13 课环境）"}
CMP_STEPS = {"Pendulum-v1": 8_000, "LaneKeep": 5_000}
PPO_STEPS = {"Pendulum-v1": 50_000, "LaneKeep": 60_000}
#: 每个环境给 PPO 的超参数（Pendulum 用 RL Zoo 的推荐值；车道保持见"调参与失效模式"）
PPO_KW = {"Pendulum-v1": dict(), "LaneKeep": dict(gamma=0.99, lr=3e-4, log_std_init=-2.0)}


def cmp_sac_cfg(env_id: str) -> SACConfig:
    return SACConfig(env_id=env_id, total_steps=CMP_STEPS[env_id])


def cmp_td3_cfg(env_id: str) -> TD3Config:
    return TD3Config(env_id=env_id, total_steps=CMP_STEPS[env_id])


def cmp_ppo_cfg(env_id: str) -> PPOConfig:
    return PPOConfig(env_id=env_id, total_steps=PPO_STEPS[env_id], **PPO_KW[env_id])


NOCORR_CFG = replace(cmp_sac_cfg("LaneKeep"), logp_correction=False)
PPOFAIL_CFG = replace(cmp_ppo_cfg("LaneKeep"), log_std_init=0.0)
#: 奖励尺度实验：车道保持（每步奖励 ≤ 1）上用固定 α，对照 Pendulum（每步奖励约 −16~0）上同样的 α
SCALE_ALPHAS = [0.2, 1.0]


def scale_cfg(alpha: float) -> SACConfig:
    return replace(cmp_sac_cfg("LaneKeep"), alpha_mode="fixed", alpha=alpha)


# ---------------------------------------------------------------------------
# 带缓存的单次训练
# ---------------------------------------------------------------------------
def run_sac(cfg: SACConfig, seed: int, keep_actor: bool = False):
    return cached(SLUG, "sac", lambda: train_sac(cfg, seed, keep_actor=keep_actor), version=VERSION,
                  cfg=cfg.key(), seed=seed, keep=keep_actor, env=env_signature(cfg.env_id))


def run_td3(cfg: TD3Config, seed: int, keep_actor: bool = False):
    return cached(SLUG, "td3", lambda: train_td3(cfg, seed, keep_actor=keep_actor), version=VERSION,
                  cfg=cfg.key(), seed=seed, keep=keep_actor, env=env_signature(cfg.env_id))


def run_ppo(cfg: PPOConfig, seed: int):
    # rev=2：train_ppo 增加了截断比例诊断（clip / mclip），训练过程本身不变
    return cached(SLUG, "ppo", lambda: train_ppo(cfg, seed), version=VERSION, rev=2,
                  cfg=cfg.key(), seed=seed, env=env_signature(cfg.env_id))


def _job(item):
    kind, cfg, seed, keep = item
    t = time.time()
    if kind == "sac":
        run_sac(cfg, seed, keep)
    elif kind == "td3":
        run_td3(cfg, seed, keep)
    else:
        run_ppo(cfg, seed)
    return time.time() - t


def all_jobs():
    jobs = []
    for env_id in ENVS:
        for s in SEEDS:
            jobs.append(("ppo", cmp_ppo_cfg(env_id), s, False))
            jobs.append(("sac", cmp_sac_cfg(env_id), s, True))
            jobs.append(("td3", cmp_td3_cfg(env_id), s, True))
    for s in SEEDS:
        jobs.append(("sac", NOCORR_CFG, s, False))
        jobs.append(("ppo", PPOFAIL_CFG, s, False))
    for al in SCALE_ALPHAS:
        for s in SEEDS:
            jobs.append(("sac", scale_cfg(al), s, False))
    for label, *_ in ALPHA_OPTS:
        for lr in LRS:
            for s in SEEDS:
                jobs.append(("sac", grid_cfg(label, lr), s, False))
    return jobs


def run_all(workers: int = 4):
    t0 = time.time()
    jobs = all_jobs()
    secs = pmap(_job, jobs, workers=workers)
    print(f"[14_sac] {len(jobs)} 个训练任务，累计 {sum(secs):.0f} s，墙钟 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    from rlcourse.common import set_torch_threads

    set_torch_threads(1)
    run_all()
