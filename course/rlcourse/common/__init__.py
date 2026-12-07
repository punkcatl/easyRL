"""公共工具（集成阶段统一维护；各课只读不改，需要新功能请在自己的 algos 模块里先实现）。"""
from .seeding import make_rng, set_global_seed, set_torch_threads, spawn_seeds
from .cache import CACHE_DIR, cache_path, cached, disk_cache, hash_key
from .parallel import pmap
from .stats import aggregate, moving_average, ema, episode_to_step_curve
from .schedules import linear_schedule, exponential_schedule

__all__ = [
    "make_rng", "set_global_seed", "set_torch_threads", "spawn_seeds",
    "CACHE_DIR", "cache_path", "cached", "disk_cache", "hash_key",
    "pmap",
    "aggregate", "moving_average", "ema", "episode_to_step_curve",
    "linear_schedule", "exponential_schedule",
]
