"""S1 smoke test on CPU: collect simulator data, fit the world model, watch the 8-step error fall.

A small version of experiment S1 (spec §8): a few envs on one clip, zero action plus
``N(0, 0.1²)`` exploration noise (the paper's collection noise), a short replay
buffer, then world-model updates (Eq. 1) with a held-out buffer for the 8-step
normalized state error (Figure 3c's metric).

    python -m g1_supermimic.scripts.s1_smoke --steps 300

Defaults are sized for a CPU; on a GPU pass ``--hidden 2048 2048 2048 --batch-size 2048``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from tensordict import TensorDict

from g1_supermimic.runner.replay_buffer import FieldSpec, ReplayBuffer
from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg
from g1_supermimic.wm.dynamics import Dynamics
from g1_supermimic.wm.representation import build_representation
from g1_supermimic.wm.sim_context import SimContext
from g1_supermimic.wm.wm_learner import WorldModelLearner, WorldModelLearnerCfg

DEFAULT_MOTION = Path.home() / "Desktop/myRL/data/lafan1_g1/npz/walk1_subject1.npz"
ACTION_NOISE_STD = 0.1  # paper Table A.5


def collect(env, rep, ctx, buffer: ReplayBuffer, steps: int, gen: torch.Generator) -> dict[str, int]:
  """Roll out a = 0 + N(0, 0.1²) and store (s_t, a_t, ξ, done_t) rows."""
  obs = env.observation_manager.compute()
  n_act = env.action_manager.total_action_dim
  counts = {"terminated": 0, "truncated": 0}
  for _ in range(steps):
    state = obs["full_state"].clone()
    xi = ctx.read(env).clone()
    action = ACTION_NOISE_STD * torch.randn(env.num_envs, n_act, generator=gen).to(env.device)
    obs, _, terminated, truncated, _ = env.step(action)
    buffer.insert(TensorDict({"state": state, "action": action, "sim_ctx": xi,
                              "terminated": terminated.bool(), "truncated": truncated.bool()},
                             batch_size=[env.num_envs]))
    counts["terminated"] += int(terminated.sum())
    counts["truncated"] += int(truncated.sum())
  return counts


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  p.add_argument("--motion", default=str(DEFAULT_MOTION))
  p.add_argument("--num-envs", type=int, default=8)
  p.add_argument("--collect-steps", type=int, default=200)
  p.add_argument("--eval-steps", type=int, default=60)
  p.add_argument("--steps", type=int, default=300, help="world-model optimizer steps")
  p.add_argument("--batch-size", type=int, default=256)
  p.add_argument("--hidden", type=int, nargs="+", default=[256, 256, 256])
  p.add_argument("--lr", type=float, default=2e-4)
  p.add_argument("--eval-every", type=int, default=25)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cpu")
  p.add_argument("--num-batches", type=int, default=1, help="Adam steps per world-model update (paper: 10)")
  p.add_argument("--tf32", action="store_true")
  p.add_argument("--sampling", default="uniform", help="reset frame sampling of the motion command")
  p.add_argument("--eval-windows", type=int, default=1024)
  p.add_argument("--out", default=None, help="write the error curve as JSON")
  args = p.parse_args()

  from mjlab.envs import ManagerBasedRlEnv

  torch.manual_seed(args.seed)
  gen = torch.Generator().manual_seed(args.seed)
  device = args.device
  torch.backends.cuda.matmul.allow_tf32 = args.tf32
  cfg = supermimic_tracking_env_cfg(args.motion, num_envs=args.num_envs)
  cfg.commands["motion"].sampling_mode = args.sampling
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset()
  rep = build_representation(env)
  ctx = SimContext.from_env(env)
  schema = {"state": FieldSpec(rep.full_state_dim), "action": FieldSpec(env.action_manager.total_action_dim),
            "sim_ctx": FieldSpec(ctx.output_dim), "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool)}
  train_buf = ReplayBuffer(schema, args.collect_steps, args.num_envs, device=device)
  eval_buf = ReplayBuffer(schema, args.eval_steps, args.num_envs, device=device)

  t0 = time.time()
  c_train = collect(env, rep, ctx, train_buf, args.collect_steps, gen)
  c_eval = collect(env, rep, ctx, eval_buf, args.eval_steps, gen)
  print(f"collected {args.collect_steps}+{args.eval_steps} steps x {args.num_envs} envs in {time.time() - t0:.1f}s "
        f"(train dones {c_train}, eval dones {c_eval})")

  dyn = Dynamics.from_env(env, rep, ctx.output_dim, hidden_dims=tuple(args.hidden))
  learner = WorldModelLearner(dyn, rep, WorldModelLearnerCfg(lr=args.lr, num_batches=args.num_batches,
                                                             batch_size=args.batch_size))
  learner.update_normalization_from(train_buf, num_rows=args.collect_steps * args.num_envs)

  print(f"{'update':>6} {'train Loss/state':>17} {'eval 8-step err':>16} {'grad norm':>10} {'sec':>8}")
  err0 = learner.multi_step_error(eval_buf, num_windows=args.eval_windows)
  print(f"{0:>6} {'-':>17} {err0:>16.5f} {'-':>10} {0:>8.1f}", flush=True)
  curve = [{"update": 0, "eval_8step_error": err0}]
  t0 = time.time()
  for step in range(1, args.steps + 1):
    stats = learner.update(train_buf)
    if step % args.eval_every == 0 or step == args.steps:
      err = learner.multi_step_error(eval_buf, num_windows=args.eval_windows)
      print(f"{step:>6} {stats['Loss/state']:>17.5f} {err:>16.5f} {stats['Grad/norm']:>10.3f} "
            f"{time.time() - t0:>8.1f}", flush=True)
      curve.append({"update": step, "train_loss_state": stats["Loss/state"], "eval_8step_error": err,
                    "seconds": time.time() - t0})
  print(f"fit {args.steps} updates in {time.time() - t0:.1f}s; 8-step error {err0:.5f} -> {err:.5f}")
  if device.startswith("cuda"):
    print(f"peak torch memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
  if args.out:
    import json
    Path(args.out).write_text(json.dumps({"args": vars(args), "curve": curve}, indent=1))
  env.close()


if __name__ == "__main__":
  main()
