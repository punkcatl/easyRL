"""进程并行：多 seed / 参数网格的训练用 fork 进程池并行跑。

    from rlcourse.common import pmap
    results = pmap(lambda seed: train(seed, lr=1e-3), seeds, workers=4)

- fn 可以是 lambda / 闭包（用 fork 继承，不需要可 pickle），返回值必须可 pickle；
- 子进程里自动 torch.set_num_threads(1)、BLAS 线程 = 1；
- workers 默认取环境变量 RLCOURSE_WORKERS（缺省 4）。机器 12 核且多个 agent 共用，单课不要超过 4~6；
- workers <= 1 或只有一个任务时直接串行（便于调试）。
"""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any, Callable, Iterable, List, Optional

_FN: Optional[Callable] = None


def _init_worker():
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # pragma: no cover
        pass


def _call(item):
    return _FN(item)


def default_workers() -> int:
    return max(1, int(os.environ.get("RLCOURSE_WORKERS", "4")))


def pmap(fn: Callable[[Any], Any], items: Iterable[Any], workers: Optional[int] = None) -> List[Any]:
    """并行版 [fn(x) for x in items]，保持顺序。"""
    global _FN
    items = list(items)
    workers = default_workers() if workers is None else workers
    workers = min(workers, len(items))
    if workers <= 1:
        return [fn(x) for x in items]
    _FN = fn
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker) as pool:
            return pool.map(_call, items, chunksize=1)
    finally:
        _FN = None
