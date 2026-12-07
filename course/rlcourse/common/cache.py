"""磁盘缓存：训练结果存到 course/.cache/<lesson>/<name>-<hash>.pkl（已 gitignore）。

    from rlcourse.common import cached, disk_cache

    curves = cached("08_dqn", "lr_sweep", lambda: run_sweep(lrs), version=2, lrs=lrs)

    @disk_cache("08_dqn", version=1)
    def train(seed, lr, n_steps): ...        # 参数相同就直接读缓存

缓存键 = 名字 + version + 参数（repr 后取 sha1）。改了算法代码导致旧结果作废时，把 version 加 1。
环境变量：
  RLCOURSE_CACHE_DIR  改缓存目录（默认 course/.cache）
  RLCOURSE_NO_CACHE=1 跳过读缓存（仍会写入，用于强制重算）
写入是"先写临时文件再原子改名"，多进程同时算同一个键也不会读到半截文件。
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import pickle
import tempfile
from typing import Any, Callable

import numpy as np

_COURSE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.environ.get("RLCOURSE_CACHE_DIR", os.path.join(_COURSE_DIR, ".cache"))


def _canon(x: Any) -> Any:
    """把参数变成可稳定 repr 的形式（numpy 数组、浮点、dict 顺序）。"""
    if isinstance(x, np.ndarray):
        return ("ndarray", x.dtype.str, x.shape, hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest())
    if isinstance(x, (np.floating, float)):
        return float(f"{float(x):.12g}")
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, dict):
        return tuple(sorted((str(k), _canon(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(_canon(v) for v in x)
    return x


def hash_key(*args, **kwargs) -> str:
    """参数 -> 16 位十六进制哈希。"""
    text = repr((_canon(args), _canon(kwargs)))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def cache_path(lesson: str, name: str, key: str) -> str:
    return os.path.join(CACHE_DIR, lesson, f"{name}-{key}.pkl")


def _load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def _dump(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def cached(lesson: str, name: str, fn: Callable[[], Any], version: int = 1, **key_params) -> Any:
    """若缓存存在则读取，否则调用 fn() 计算并写入。key_params 只参与缓存键。"""
    path = cache_path(lesson, name, hash_key(version=version, **key_params))
    if os.path.exists(path) and os.environ.get("RLCOURSE_NO_CACHE") != "1":
        try:
            return _load(path)
        except Exception:  # 损坏的缓存：重算
            pass
    out = fn()
    _dump(path, out)
    return out


def disk_cache(lesson: str, version: int = 1, name: str | None = None):
    """装饰器：按函数名 + 全部参数（含默认值）缓存返回值。返回值必须可 pickle。"""

    def deco(func):
        sig = inspect.signature(func)
        fname = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            params = dict(bound.arguments)
            return cached(lesson, fname, lambda: func(*args, **kwargs), version=version, **params)

        wrapper.uncached = func
        return wrapper

    return deco
