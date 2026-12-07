"""Shared experiment setup for train / evaluate / play."""

from __future__ import annotations

from pathlib import Path

from g1_amp.agent.ppo_amp import AMPConfig
from g1_amp.amp.features import root_flags

DATA = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz")
APP = Path(__file__).resolve().parents[3]  # applications/g1_amp
RESULTS = APP / "results"

E1_CLIPS = ("walk1_subject5",)
E2_CLIPS = tuple(
  [f"walk1_subject{i}" for i in (1, 2, 5)]
  + [f"walk2_subject{i}" for i in (1, 3, 4)]
  + [f"walk3_subject{i}" for i in (1, 2, 3, 4, 5)]
  + ["walk4_subject1", "run1_subject2", "run1_subject5", "run2_subject1", "run2_subject4"]
)


def experiment_files(experiment: str) -> list[str]:
  assert experiment in ("e1", "e2"), experiment
  clips = E1_CLIPS if experiment == "e1" else E2_CLIPS
  return [str(DATA / f"{c}.npz") for c in clips]


def apply_experiment(cfg: AMPConfig, experiment: str, variant: str) -> AMPConfig:
  """Experiment/variant-specific agent settings (spec §6.1, Table 4)."""
  cfg.variant = variant
  if variant == "mimickit":
    cfg.logit_reg, cfg.disc_weight_decay = 0.01, 1e-4
  if experiment == "e1":
    cfg.w_G, cfg.w_S, cfg.gamma = 0.0, 1.0, 0.95  # single-clip imitation
  return cfg


def make_env(
  experiment: str,
  variant: str,
  num_envs: int,
  device: str,
  auto_reset: bool = False,
  render_mode: str | None = None,
  debug_vis: bool = False,
  action_param: str = "mimickit",
  episode_length_s: float = 10.0,
  speed_range: tuple[float, float] = (0.5, 2.0),
  seed: int | None = None,
):
  """Build the mjlab env and its motion library."""
  from mjlab.envs import ManagerBasedRlEnv

  from g1_amp.tasks.amp_env_cfg import get_motion_lib, make_amp_env_cfg

  files = experiment_files(experiment)
  flags = root_flags(variant)
  env_cfg = make_amp_env_cfg(
    files, num_envs=num_envs, task="none" if experiment == "e1" else "heading",
    feature_flags=flags, debug_vis=debug_vis, action_param=action_param,
    episode_length_s=episode_length_s, speed_range=speed_range,
  )
  env_cfg.auto_reset = auto_reset
  if seed is not None:
    env_cfg.seed = seed  # mjlab seeds python, numpy, warp and torch at env construction
  env = ManagerBasedRlEnv(env_cfg, device=device, render_mode=render_mode)
  lib = get_motion_lib(env, files, flags)
  return env, lib


RUN_KEYS = ("experiment", "variant", "action_param")


def resolve_run_settings(checkpoint, sd: dict, **overrides) -> dict:
  """Run-level settings for re-using a checkpoint (evaluate / play / e4).

  Priority: explicit override > results/<run>/config.json (top level) > the
  checkpoint's stored ``run_args`` (saved by train.py from 2026-12-07 on) >
  legacy defaults. The legacy default ``action_param="mjlab"`` only applies to
  runs from before the action-parameterization switch existed (E1-r1/r2), and a
  warning is printed whenever a default is used.
  """
  import json
  from pathlib import Path

  cfg_file = Path(checkpoint).parent / "config.json"
  run_cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
  stored = sd.get("run_args", {}) or {}
  legacy = {"experiment": "e2", "variant": sd.get("cfg", {}).get("variant", "paper"), "action_param": "mjlab"}
  out = {}
  for k in RUN_KEYS:
    for source in (overrides, run_cfg, stored):
      if source.get(k) is not None:
        out[k] = source[k]
        break
    else:
      out[k] = legacy[k]
      print(f"[g1_amp] WARNING: {k} not found in config.json or checkpoint; assuming legacy default {legacy[k]!r}")
  return out
