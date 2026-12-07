"""Train the PPO-Sim baseline (paper §4.1) on a motion library.

    python -m g1_supermimic.scripts.train_ppo --motion ~/Desktop/myRL/data/lafan1_g1/npz --num-envs 4096 --hours 10
    python -m g1_supermimic.scripts.train_ppo --smoke   # CPU: 2 envs, 2 clips, tiny networks, 2 PPO iterations
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import sys
import time
from pathlib import Path

import torch

from g1_supermimic.baselines.ppo_sim import PPOSimCfg, PPOSimRunner
from g1_supermimic.runner.runner import NonFiniteError
from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

DATA_DIR = Path.home() / "Desktop/myRL/data/lafan1_g1/npz"
APP_DIR = Path(__file__).resolve().parents[3]


def smoke_cfg() -> PPOSimCfg:
  return PPOSimCfg(num_steps_per_env=8, max_iterations=2, actor_hidden=(64, 64), critic_hidden=(32,),
                   log_interval=1, save_every_seconds=0.0)


def main() -> None:
  p = argparse.ArgumentParser(description="Train PPO-Sim")
  p.add_argument("--motion", default=str(DATA_DIR))
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--hours", type=float, default=None)
  p.add_argument("--save-every-hours", type=float, default=1.0)
  p.add_argument("--log-dir", default=None)
  p.add_argument("--resume", default=None)
  p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None)
  p.add_argument("--smoke", action="store_true")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--lr-min", type=float, default=None, help="adaptive-KL learning-rate floor (BeyondMimic 1e-5)")
  args = p.parse_args()

  from mjlab.envs import ManagerBasedRlEnv

  gpu = torch.cuda.is_available() and not args.smoke
  if args.smoke:
    cfg, num_envs = smoke_cfg(), 2
    motion = sorted(glob.glob(str(Path(args.motion) / "walk*.npz")))[:2] if Path(args.motion).is_dir() else args.motion
  else:
    cfg, num_envs, motion = PPOSimCfg(save_every_seconds=args.save_every_hours * 3600.0), args.num_envs, args.motion
  repl = {"tf32": gpu if args.tf32 is None else args.tf32}
  if args.seed is not None:
    repl["seed"] = args.seed
  if args.lr_min is not None:
    repl["lr_min"] = args.lr_min
  if args.hours:
    repl.update(max_wall_seconds=args.hours * 3600.0, max_iterations=10 ** 9)
  cfg = dataclasses.replace(cfg, **repl)
  log_dir = args.log_dir or APP_DIR / "results" / ("ppo_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
  device = "cuda:0" if gpu else "cpu"
  env_cfg = supermimic_tracking_env_cfg(motion, num_envs=num_envs)
  if args.seed is not None:
    env_cfg.seed = args.seed  # domain-randomization draws and resets differ per seed too
  env = ManagerBasedRlEnv(env_cfg, device=device)
  runner = PPOSimRunner(env, cfg, log_dir)
  if args.resume:
    runner.load(args.resume)
  print(f"[INFO] cfg: {dataclasses.asdict(cfg)}", flush=True)
  print(f"[INFO] {len(runner.motion.motion_names)} clips, {runner.motion.duration_s / 3600:.2f} h; {num_envs} envs; "
        f"logging to {log_dir}", flush=True)
  try:
    runner.learn()
  except (torch.OutOfMemoryError, RuntimeError) as e:
    oom = isinstance(e, torch.OutOfMemoryError) or "NVML" in str(e) or "out of memory" in str(e)
    if not oom and not isinstance(e, NonFiniteError):
      raise
    print(f"[ERROR] {'GPU out of memory' if oom else 'non-finite values'} at PPO iteration {runner.iteration}: "
          f"{str(e).splitlines()[0][:300]}", flush=True)
    env.close()
    sys.exit(3)
  path = runner.save()
  print(f"[INFO] done: PPO iteration {runner.iteration}, sim steps {runner.sim_steps}, saved {path}")
  for k, v in sorted(runner.last_logged.items()):
    print(f"  {k:40s} {v: .5f}")
  env.close()


if __name__ == "__main__":
  main()
