"""13 课的全部训练任务（Pendulum / 车道保持），每个 (配置, seed) 单独缓存到 .cache/13_ddpg_td3/。

    python lessons/13_ddpg_td3/experiments.py     # 预先把所有训练跑完（4 进程并行）

figures.py 只读这里的结果。改了 rlcourse/algos/ddpg_td3*.py 的训练逻辑后，把 VERSION 加 1。
"""
import itertools
import os
import sys
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
if COURSE not in sys.path:
    sys.path.insert(0, COURSE)

from rlcourse.algos.ddpg_td3 import TD3Config, with_tricks  # noqa: E402
from rlcourse.common import cached, pmap, spawn_seeds  # noqa: E402

SLUG = "13_ddpg_td3"
VERSION = 1
SEEDS = spawn_seeds(1313, 4)[:3]
WORKERS = int(os.environ.get("RLCOURSE_WORKERS", "4"))

#: 两个环境的基础配置（这是 DDPG；打开三个技巧就是 TD3）
BASE = {
    "Pendulum-v1": TD3Config(env_id="Pendulum-v1", total_steps=10_000, eval_every=500),
    "LaneKeep": TD3Config(env_id="LaneKeep", total_steps=10_000, eval_every=500, gamma=0.9),
}
ENV_NAMES = {"Pendulum-v1": "倒立摆 Pendulum", "LaneKeep": "车道保持"}

#: 三个技巧的 8 种组合 (twin, delay, smooth)
COMBOS = list(itertools.product([False, True], repeat=3))

#: 交互图：Pendulum 上 探索噪声 × 软更新 τ × 算法
NOISES = [0.0, 0.1, 0.5]
TAUS = [0.005, 0.05, 1.0]

#: 车道保持上把平滑噪声调小的 TD3（σ=0.05、截断 0.125，与默认的比例 0.2 : 0.5 相同）
SMALL_SMOOTH = dict(target_noise=0.05, noise_clip=0.125)

#: γ = 0.99 的车道保持（演示软更新让价值传播变慢）
LANE_G99 = replace(BASE["LaneKeep"], gamma=0.99)


def cfg_of(env_id: str, twin=False, delay=False, smooth=False, **kw) -> TD3Config:
    return replace(with_tricks(BASE[env_id], twin, delay, smooth), **kw)


def ddpg(env_id: str, **kw) -> TD3Config:
    return cfg_of(env_id, **kw)


def td3(env_id: str, **kw) -> TD3Config:
    return cfg_of(env_id, True, True, True, **kw)


def run_one(cfg: TD3Config, seed: int) -> dict:
    from rlcourse.algos.ddpg_td3 import train

    return cached(SLUG, "run", lambda: train(cfg, seed), version=VERSION, cfg=cfg.key(), seed=seed)


def results(cfg: TD3Config) -> list:
    """某配置在全部 seed 上的结果（先 ensure_all，否则会在当前进程里训练）。"""
    return [run_one(cfg, s) for s in SEEDS]


def all_configs() -> list:
    cfgs = []
    for env_id in ("Pendulum-v1", "LaneKeep"):
        cfgs += [cfg_of(env_id, *c) for c in COMBOS]
    cfgs.append(td3("LaneKeep", **SMALL_SMOOTH))
    cfgs += [ddpg("LaneKeep", gamma=0.99), td3("LaneKeep", gamma=0.99)]
    for noise, tau, algo in itertools.product(NOISES, TAUS, (ddpg, td3)):
        cfgs.append(algo("Pendulum-v1", expl_noise=noise, tau=tau))
    out = []
    for c in cfgs:                       # 去重（保持顺序）
        if c not in out:
            out.append(c)
    return out


def ensure_all(workers: int = WORKERS) -> float:
    """并行跑完所有还没缓存的训练，返回耗时（秒）。"""
    t0 = time.time()
    jobs = [(c, s) for c in all_configs() for s in SEEDS]
    pmap(lambda job: (run_one(*job), None)[1], jobs, workers=workers)
    return time.time() - t0


if __name__ == "__main__":
    from rlcourse.common import set_torch_threads

    set_torch_threads(1)
    print(f"{len(all_configs()) * len(SEEDS)} 个训练任务，{WORKERS} 进程并行 ...", flush=True)
    print(f"完成，用时 {ensure_all():.0f} s")
