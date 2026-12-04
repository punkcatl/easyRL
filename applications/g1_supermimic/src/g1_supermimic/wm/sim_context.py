"""Per-episode sim context ξ (paper §3.2, Table A.3).

The world model is deterministic because the simulator's randomness has known
sources: it conditions on ξ = (foot friction, torso COM offset, joint
calibration offsets), each normalized to [-1, 1] by its randomization range.
Columns are in this order: friction (1), COM offset (3), calibration (N).

Ported from the official ``sim_context.py``. One deliberate difference: the
official ``CoMOffsetSpec`` reads the absolute ``body_ipos`` (nominal COM +
offset) and normalizes it with the *offset* range, so its feature carries a
constant bias equal to the nominal COM. We subtract the nominal COM so the
feature is the sampled offset itself, as Table A.3 describes it.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEGENERATE_HALF_WIDTH = 1e-3


def mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range → (mean, half-width); near-constant ranges keep scale 1 to avoid amplifying float noise."""
  if hi < lo:
    raise ValueError(f"empty range ({lo}, {hi})")
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices; return the randomization range of each column."""

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Raw per-env values ``(num_envs, dim)``."""


class FootFrictionSpec(SimContextSpec):
  """Tangential friction of the feet. mjlab draws one shared value for all foot geoms of an env."""

  name, dim = "foot_friction", 1

  def bind(self, env):
    params = env.cfg.events[self.name].params
    asset = env.scene[params["asset_cfg"].name]
    pattern = params["asset_cfg"].geom_names
    if isinstance(pattern, str):
      rx = re.compile(pattern)
      matches = [i for i, n in enumerate(asset.geom_names) if rx.match(n)]
    else:
      matches = [i for i, n in enumerate(asset.geom_names) if n in set(pattern)]
    if not matches:
      raise ValueError(f"no geoms match {pattern!r}")
    self._geom = int(asset.indexing.geom_ids[matches[0]])
    ranges = params["ranges"]
    return [tuple(ranges)]

  def read(self, env):
    return env.sim.model.geom_friction[:, self._geom, 0:1]


class CoMOffsetSpec(SimContextSpec):
  """Offset of the torso COM from its nominal position (Table A.3)."""

  name, dim = "base_com", 3

  def bind(self, env):
    params = env.cfg.events[self.name].params
    (body_name,) = params["asset_cfg"].body_names
    asset = env.scene[params["asset_cfg"].name]
    self._body = int(asset.indexing.body_ids[asset.body_names.index(body_name)])
    self._nominal = torch.as_tensor(env.sim.mj_model.body_ipos[self._body], dtype=torch.float32, device=env.device)
    return [tuple(params["ranges"][i]) for i in range(3)]

  def read(self, env):
    return env.sim.model.body_ipos[:, self._body, :] - self._nominal


class EncoderBiasSpec(SimContextSpec):
  """Joint calibration offsets ``Δq0`` (mjlab's ``encoder_bias``)."""

  name = "encoder_bias"

  def bind(self, env):
    params = env.cfg.events[self.name].params
    self._asset = params["asset_cfg"].name
    self.dim = env.scene[self._asset].num_joints
    return [tuple(params["bias_range"])] * self.dim

  def read(self, env):
    return env.scene[self._asset].data.encoder_bias


class _LayoutSpec(SimContextSpec):
  """Placeholder spec used when building a SimContext from a known layout (tests, loading)."""

  def __init__(self, name: str, dim: int) -> None:
    self.name, self.dim = name, dim

  def bind(self, env):
    raise NotImplementedError

  def read(self, env):
    raise NotImplementedError


SPEC_TYPES: tuple[type[SimContextSpec], ...] = (FootFrictionSpec, CoMOffsetSpec, EncoderBiasSpec)


class SimContext(nn.Module):
  """Normalized ξ ``(num_envs, output_dim)`` read from the env's domain-randomization state."""

  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]) -> None:
    super().__init__()
    self.specs = list(specs)
    stats = [mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats]))
    self.register_buffer("scale", torch.tensor([s for _, s in stats]))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    specs = [t() for t in SPEC_TYPES if t.name in env.cfg.events]
    if not specs:
      raise RuntimeError("no domain-randomization events to build ξ from")
    ranges = [r for s in specs for r in s.bind(env)]
    return cls(specs, ranges).to(env.device)

  @classmethod
  def from_layout(cls, layout: list[tuple[str, list[tuple[float, float]]]]) -> SimContext:
    specs = [_LayoutSpec(name, len(r)) for name, r in layout]
    return cls(specs, [x for _, r in layout for x in r])

  @property
  def output_dim(self) -> int:
    return sum(s.dim for s in self.specs)

  def find(self, name: str) -> slice | None:
    off = 0
    for s in self.specs:
      if s.name == name:
        return slice(off, off + s.dim)
      off += s.dim
    return None

  def normalize(self, raw: torch.Tensor) -> torch.Tensor:
    return (raw - self.mean) / self.scale

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self.normalize(torch.cat([s.read(env) for s in self.specs], dim=-1))

  def denormalize(self, xi: torch.Tensor, name: str) -> torch.Tensor:
    cols = self.find(name)
    if cols is None:
      raise KeyError(name)
    return xi[..., cols] * self.scale[cols] + self.mean[cols]
