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
import sys
import time
from pathlib import Path

import torch

from g1_supermimic.policy.policy_learner import PolicyLearnerCfg
from g1_supermimic.runner.runner import NonFiniteError, RunnerCfg, SuperMimicRunner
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
  p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                 help="torch.compile the FK and the dynamics MLP (default: on for GPU runs, off for --smoke)")
  p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None, help="default: on for GPU runs")
  p.add_argument("--wm-batch", type=int, default=None, help="windows per world-model batch (paper 2048)")
  p.add_argument("--rollouts", type=int, default=None, help="imagined rollouts per policy update (paper 4096)")
  p.add_argument("--horizon", type=int, default=None, help="imagination horizon H (paper 32)")
  p.add_argument("--no-critic", action="store_true", help="critic-free H-step objective (ablation S5)")
  p.add_argument("--log-interval", type=int, default=None)
  p.add_argument("--save-interval", type=int, default=None)
  p.add_argument("--gap-interval", type=int, default=None)
  p.add_argument("--hours", type=float, default=None, help="wall-clock budget")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--actor-obs", choices=["proprio", "rep_state"], default=None,
                 help="actor observation: proprio + 10-frame history (paper, default) or rep_state + history 1 "
                      "(official code default)")
  p.add_argument("--save-every-hours", type=float, default=None,
                 help="wall-clock checkpoints (latest 3 + best + policy snapshots) instead of --save-interval")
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
  gpu = torch.cuda.is_available() and not args.smoke
  repl = {"compile": gpu if args.compile is None else args.compile, "tf32": gpu if args.tf32 is None else args.tf32}
  if args.wm_batch:
    repl["wm"] = dataclasses.replace(cfg.wm, batch_size=args.wm_batch)
  policy_repl = {}
  if args.rollouts:
    policy_repl["batch_size"] = args.rollouts
  if args.horizon:
    policy_repl["horizon"] = args.horizon
  if args.no_critic:
    policy_repl["use_critic"] = False
  if policy_repl:
    repl["policy"] = dataclasses.replace(cfg.policy, **policy_repl)
  for name in ("log_interval", "save_interval", "gap_interval"):
    if getattr(args, name) is not None:
      repl[name] = getattr(args, name)
  if args.hours:
    repl["max_wall_seconds"] = args.hours * 3600.0
  if args.seed is not None:
    repl["seed"] = args.seed
  if args.save_every_hours:
    repl["save_every_seconds"] = args.save_every_hours * 3600.0
  if args.actor_obs == "rep_state":
    repl.update(actor_obs="rep_state", history_length=1)  # official code default
  cfg = dataclasses.replace(cfg, **repl)

  log_dir = args.log_dir or APP_DIR / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")
  device = "cpu" if args.smoke else ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = supermimic_tracking_env_cfg(motion, num_envs=num_envs)
  if args.seed is not None:
    env_cfg.seed = args.seed  # domain-randomization draws and resets differ per seed too
  env = ManagerBasedRlEnv(env_cfg, device=device)
  runner = SuperMimicRunner(env, cfg, log_dir)
  if args.resume:
    runner.load(args.resume)
  print(f"[INFO] cfg: {dataclasses.asdict(cfg)}", flush=True)
  print(f"[INFO] {len(runner.motion.motion_names)} clips, {runner.motion.duration_s / 3600:.2f} h; "
        f"update rounds per iteration (sim step) {runner.updates_per_env_step:.3f}; logging to {log_dir}")
  try:
    runner.learn()
  except (torch.OutOfMemoryError, RuntimeError) as e:
    oom = isinstance(e, torch.OutOfMemoryError) or "NVML" in str(e) or "out of memory" in str(e)
    if not oom and not isinstance(e, NonFiniteError):
      raise
    kind = "non-finite values" if isinstance(e, NonFiniteError) else "GPU out of memory"
    print(f"[ERROR] {kind} at iteration {runner.iteration}: {str(e).splitlines()[0][:300]}", flush=True)
    if oom:
      print("[ERROR] With NVML broken, PyTorch reports OOM as an NVML assert. Reduce --num-envs, --wm-batch "
            "or --rollouts, or wait for other GPU jobs.", flush=True)
      torch.cuda.empty_cache()
      try:
        print(f"[ERROR] saved {runner.save(Path(log_dir) / f'oom_{runner.iteration}.pt')}", flush=True)
      except Exception as save_error:  # noqa: BLE001 - best effort after an OOM
        print(f"[ERROR] could not save a checkpoint: {save_error}", flush=True)
    env.close()
    sys.exit(3)
  path = runner.save()
  print(f"[INFO] done: iteration (sim steps) {runner.iteration}, update rounds {runner.update_rounds}, saved {path}")
  for k, v in sorted(getattr(runner, "last_logged", {}).items()):
    print(f"  {k:45s} {v: .5f}")
  env.close()


if __name__ == "__main__":
  main()
