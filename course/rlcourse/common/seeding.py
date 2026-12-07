"""随机种子与线程数。

约定：算法内部一律使用显式传入的 np.random.Generator（不用全局 np.random.*），
这样多 seed 实验可复现、可并行。torch 相关的设置都是惰性导入，表格方法不依赖 torch。
"""
from __future__ import annotations

import os
import random
from typing import List, Optional

import numpy as np


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """创建 numpy 随机数发生器（PCG64）。"""
    return np.random.default_rng(seed)


def spawn_seeds(base_seed: int, n: int) -> List[int]:
    """由一个基础种子派生 n 个互不相关的整数种子（用于多 seed 实验）。"""
    ss = np.random.SeedSequence(base_seed)
    return [int(c.generate_state(1)[0]) for c in ss.spawn(n)]


def set_torch_threads(n: int = 1) -> None:
    """限制 torch / BLAS 线程数。机器上多个 agent 并行训练，每个进程用 1~2 个线程。"""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # 已有并行任务启动后不能再设，忽略


def set_global_seed(seed: int, torch_threads: Optional[int] = None) -> None:
    """设置 python / numpy 全局 / torch 的种子（深度 RL 用；表格方法请用 make_rng）。"""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.manual_seed(seed)
    if torch_threads is not None:
        set_torch_threads(torch_threads)
