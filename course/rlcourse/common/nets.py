"""小型神经网络构建工具（PyTorch，CPU）。torch 在函数内部导入，表格方法的课不需要 torch。

    from rlcourse.common.nets import mlp, soft_update, to_tensor
    q = mlp(4, 2, hidden=(64, 64))                 # 默认 ReLU
    soft_update(target, q, tau=0.005)
"""
from __future__ import annotations

from typing import Sequence


def mlp(in_dim: int, out_dim: int, hidden: Sequence[int] = (64, 64), activation=None,
        out_activation=None, out_gain: float | None = None):
    """全连接网络 in_dim -> hidden... -> out_dim。

    activation：激活层类（默认 nn.ReLU）；out_activation：输出层后的激活（如 nn.Tanh）；
    out_gain：若给出，最后一层权重按此增益正交初始化、偏置置零（策略输出层常用 0.01）。
    """
    import torch.nn as nn

    act = activation or nn.ReLU
    layers = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    last = nn.Linear(d, out_dim)
    if out_gain is not None:
        nn.init.orthogonal_(last.weight, gain=out_gain)
        nn.init.zeros_(last.bias)
    layers.append(last)
    if out_activation is not None:
        layers.append(out_activation())
    return nn.Sequential(*layers)


def soft_update(target, source, tau: float) -> None:
    """Polyak 平均：θ_target ← (1-τ) θ_target + τ θ_source。"""
    import torch

    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.mul_(1.0 - tau).add_(sp, alpha=tau)


def hard_update(target, source) -> None:
    """θ_target ← θ_source（DQN 的周期性目标网络同步）。"""
    target.load_state_dict(source.state_dict())


def to_tensor(x, dtype=None):
    """numpy / 列表 -> float32 张量（CPU）。"""
    import numpy as np
    import torch

    if isinstance(x, torch.Tensor):
        return x
    arr = np.asarray(x)
    if dtype is None:
        dtype = torch.int64 if arr.dtype.kind in "iu" else torch.float32
    return torch.as_tensor(arr, dtype=dtype)


def num_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
