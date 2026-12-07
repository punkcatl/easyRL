"""09 课的全部深度 RL 训练任务（CartPole / Acrobot），每个 (配置, seed) 单独缓存。

    python lessons/09_dqn_improvements/experiments.py     # 预先把所有训练跑完（4 进程并行）

figures.py 只读这里的结果。改了 rlcourse/algos/dqn_ext.py 的训练逻辑后，把 VERSION 加 1。
"""
import itertools
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
if COURSE not in sys.path:
    sys.path.insert(0, COURSE)

from rlcourse.common import cached, pmap, spawn_seeds  # noqa: E402

SLUG = "09_dqn_improvements"
VERSION = 1
SEEDS = spawn_seeds(909, 3)
WORKERS = int(os.environ.get("RLCOURSE_WORKERS", "4"))

#: CartPole：四个开关的全部 16 种组合
CARTPOLE_COMBOS = [dict(double=d, dueling=du, per=p, n_step=n)
                   for d, du, p, n in itertools.product([False, True], [False, True], [False, True], [1, 3])]
#: Acrobot：DQN、四个单项改进、全部打开
ACROBOT_COMBOS = [dict(), dict(double=True), dict(dueling=True), dict(per=True), dict(n_step=3),
                  dict(double=True, dueling=True, per=True, n_step=3)]
#: 过估计实验：训练奖励加 N(0, 1) 噪声（期望不变）
NOISE_COMBOS = [dict(reward_noise=1.0), dict(double=True, reward_noise=1.0)]
#: n-step 敏感性（n=1、3 与上面共用）
NSTEP_VALUES = [1, 3, 5, 10]


def _norm(kw: dict) -> dict:
    """把默认值去掉，保证同一配置只有一个缓存键。"""
    defaults = dict(double=False, dueling=False, per=False, n_step=1, reward_noise=0.0)
    return {k: v for k, v in sorted(kw.items()) if defaults.get(k) != v}


def run_one(env_id: str, kw: dict, seed: int) -> dict:
    from rlcourse.algos.dqn_ext import DQNConfig, train_dqn

    cfg = DQNConfig.for_env(env_id, **_norm(kw))
    return cached(SLUG, "run", lambda: train_dqn(cfg, seed), version=VERSION, cfg=cfg.key(), seed=seed)


def all_jobs():
    jobs = []
    for kw in ACROBOT_COMBOS:                       # Acrobot 最慢，先排
        jobs += [("Acrobot-v1", kw, s) for s in SEEDS]
    for kw in sorted(CARTPOLE_COMBOS, key=lambda k: -(k["per"] + k["dueling"] + (k["n_step"] > 1))):
        jobs += [("CartPole-v1", kw, s) for s in SEEDS]
    for kw in NOISE_COMBOS:
        jobs += [("CartPole-v1", kw, s) for s in SEEDS]
    for n in NSTEP_VALUES:
        if n not in (1, 3):
            jobs += [("CartPole-v1", dict(n_step=n), s) for s in SEEDS]
    return jobs


def ensure_all(workers: int = WORKERS) -> float:
    """并行跑完所有还没缓存的训练，返回耗时（秒）。"""
    t0 = time.time()
    pmap(lambda job: (run_one(*job), None)[1], all_jobs(), workers=workers)
    return time.time() - t0


def results(env_id: str, kw: dict) -> list:
    """某个配置的 3 个 seed 的结果（必须先 ensure_all，否则会在当前进程里训练）。"""
    return [run_one(env_id, kw, s) for s in SEEDS]


if __name__ == "__main__":
    from rlcourse.common import set_torch_threads

    set_torch_threads(1)
    print(f"{len(all_jobs())} 个训练任务，{WORKERS} 进程并行 ...", flush=True)
    print(f"完成，用时 {ensure_all():.0f} s")
