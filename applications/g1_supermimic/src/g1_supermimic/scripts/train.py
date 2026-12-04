"""Train SuperMimic on a motion library (paper Algorithm A.1).

    # Full run (GPU; batch sizes from training_log.md once Task 1 has measured them):
    python -m g1_supermimic.scripts.train --motion ~/Desktop/myRL/data/lafan1_g1/npz --num-envs 4096
    # CPU smoke run of the whole loop: 2 envs, 2 clips, tiny networks, 14 simulator steps:
    python -m g1_supermimic.scripts.train --smoke
    # Resume:
    python -m g1_supermimic.scripts.train --resume results/<run>/model_1000.pt --log-dir results/<run>
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import time
from pathlib import Path

import torch

from g1_supermimic.policy.policy_learner import PolicyLearnerCfg
from g1_supermimic.runner.runner import RunnerCfg, SuperMimicRunner
from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg
from g1_supermimic.wm.wm_learner import WorldModelLearnerCfg

DATA_DIR = Path.home() / "Desktop/myRL/data/lafan1_g1/npz"
APP_DIR = Path(__file__).resolve().parents[3]


def smoke_cfg(num_envs: int = 2) -> RunnerCfg:
  """Tiny networks and batches. 14 iterations: 9 to warm up the buffer (k + 1 rows), then one
  update round per iteration, a strict-gap evaluation at iteration 12 and a checkpoint at 14."""
  wm = WorldModelLearnerCfg(num_batches=2, batch_size=16, horizon=8)
  return RunnerCfg(
    buffer_size=64, max_iterations=14, lr_decay_iterations=20,
    replay_ratio=wm.num_batches * wm.batch_size * wm.horizon / num_envs,
    dynamics_hidden=(64, 64), actor_hidden=(64, 64), critic_hidden=(32,),
    wm=wm, policy=PolicyLearnerCfg(batch_size=8, horizon=8), log_interval=7, save_interval=14, gap_interval=12,
  )


def main() -> None:
  p = argparse.ArgumentParser(description="Train SuperMimic (Algorithm A.1)")
  p.add_argument("--motion", default=str(DATA_DIR), help="npz file, directory or glob")
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--max-iterations", type=int, default=None)
  p.add_argument("--log-dir", default=None)
  p.add_argument("--resume", default=None)
  p.add_argument("--smoke", action="store_true", help="CPU smoke run: 2 envs, 2 clips, tiny networks")
  p.add_argument("--compile", action="store_true", help="torch.compile the FK and the dynamics MLP")
  args = p.parse_args()

  from mjlab.envs import ManagerBasedRlEnv

  if args.smoke:
    cfg = smoke_cfg(2)
    num_envs = 2
    motion = sorted(glob.glob(str(Path(args.motion) / "walk*.npz")))[:2] if Path(args.motion).is_dir() else args.motion
  else:
    cfg = RunnerCfg()
    num_envs = args.num_envs
    motion = args.motion
  if args.max_iterations is not None:
    cfg = dataclasses.replace(cfg, max_iterations=args.max_iterations)
  if args.compile:
    cfg = dataclasses.replace(cfg, compile=True)

  log_dir = args.log_dir or APP_DIR / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")
  device = "cpu" if args.smoke else ("cuda:0" if torch.cuda.is_available() else "cpu")
  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg(motion, num_envs=num_envs), device=device)
  runner = SuperMimicRunner(env, cfg, log_dir)
  if args.resume:
    runner.load(args.resume)
  print(f"[INFO] {len(runner.motion.motion_names)} clips, {runner.motion.duration_s / 3600:.2f} h; "
        f"update rounds per iteration (sim step) {runner.updates_per_env_step:.3f}; logging to {log_dir}")
  runner.learn()
  path = runner.save()
  print(f"[INFO] done: iteration (sim steps) {runner.iteration}, update rounds {runner.update_rounds}, saved {path}")
  for k, v in sorted(getattr(runner, "last_logged", {}).items()):
    print(f"  {k:45s} {v: .5f}")
  env.close()


if __name__ == "__main__":
  main()
