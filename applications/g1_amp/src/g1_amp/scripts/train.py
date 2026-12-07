"""Train AMP on the G1.

Examples:
  # 2-iteration CPU smoke test (4 envs)
  python -m g1_amp.scripts.train --smoke

  # E1: single-clip imitation (style reward only, gamma 0.95)
  python -m g1_amp.scripts.train --experiment e1 --run-name e1_r1

  # E2: Target Heading with the locomotion set (w_G = w_S = 0.5, gamma 0.99)
  python -m g1_amp.scripts.train --experiment e2 --run-name e2_r1

  # Resume (optimizers, normalizers, iteration counter, replay buffer)
  python -m g1_amp.scripts.train --experiment e2 --run-name e2_r1 \
      --resume results/e2_r1/model_2000.pt

Outputs go to results/<run-name>/: config.json, model_<it>.pt, model_final.pt,
tb/ (TensorBoard scalars for every logged quantity).
Update ``training_log.md`` before every real run.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import tyro

from g1_amp.agent.ppo_amp import AMPAgent, AMPConfig
from g1_amp.scripts.common import RESULTS, apply_experiment, make_env


@dataclass
class TrainArgs:
  experiment: str = "e2"
  """e1 (single-clip imitation) or e2 (Target Heading)."""
  run_name: str = "debug"
  num_envs: int = 4096
  iterations: int = 20_000
  """Total iteration count (a resumed run continues up to this number)."""
  device: str = "cuda:0"
  smoke: bool = False
  """2 iterations, 4 envs, CPU. Overrides num_envs/iterations/device/run_name."""
  variant: str = "paper"
  """paper or mimickit (discriminator loss, reward, features; spec §6.1)."""
  action_param: str = "mimickit"
  """mimickit (zero-centered, 1.4 x joint range; default from E1-r3) or mjlab (E1-r1/r2)."""
  save_every: int = 500
  save_replay: bool = True
  """Store the discriminator replay buffer in checkpoints (about 66 MB at 1e5 x 164)."""
  resume: Path | None = None
  tensorboard: bool = True
  tf32: bool = True
  """Allow TF32 matmuls/convolutions on Ampere+ GPUs (about 2.5x faster fp32 GEMMs)."""
  seed: int = 0
  agent: AMPConfig = field(default_factory=AMPConfig)


def build(args: TrainArgs):
  cfg = apply_experiment(args.agent, args.experiment, args.variant)
  env, lib = make_env(args.experiment, args.variant, args.num_envs, args.device, action_param=args.action_param,
                      seed=args.seed)
  agent = AMPAgent(env, lib.sample_transitions, cfg, device=args.device)
  return env, lib, agent


def _save(agent: AMPAgent, path: Path, include_replay: bool, args: "TrainArgs | None" = None) -> None:
  sd = agent.state_dict(include_replay=include_replay)
  if args is not None:  # run-level settings, so a checkpoint is usable without config.json
    sd["run_args"] = {k: getattr(args, k) for k in ("experiment", "variant", "action_param", "seed", "num_envs")}
  tmp = path.with_suffix(".tmp")
  torch.save(sd, tmp)
  tmp.replace(path)  # atomic: never leave a half-written checkpoint


def main(args: TrainArgs) -> None:
  if args.smoke:
    args.num_envs, args.device = 4, "cpu"
    args.iterations = args.iterations if args.resume else 2
    if args.run_name == "debug":
      args.run_name = "smoke"
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("CUDA is not available (reboot to fix the driver), or use --smoke / --device cpu")
  torch.manual_seed(args.seed)
  if args.tf32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
  out = RESULTS / args.run_name
  out.mkdir(parents=True, exist_ok=True)

  env, lib, agent = build(args)
  # Written after build(): apply_experiment() sets experiment/variant-specific agent values.
  (out / "config.json").write_text(json.dumps(asdict(args), indent=2, default=str))
  if args.resume is not None:
    agent.load_state_dict(torch.load(args.resume, map_location=args.device, weights_only=False))
    print(f"[g1_amp] resumed from {args.resume} at iteration {agent.iteration}")
  print(f"[g1_amp] {args.experiment}: {lib.num_clips} clips, {lib.total_duration / 60:.1f} min of motion, "
        f"{args.num_envs} envs, obs {agent.obs['policy'].shape[1]}, phi {agent.obs['amp'].shape[1]}")

  writer = None
  if args.tensorboard:
    try:
      from torch.utils.tensorboard import SummaryWriter

      writer = SummaryWriter(str(out / "tb"))
    except ImportError:
      print("[g1_amp] tensorboard not installed: scalars are only printed")

  t0 = time.time()
  while agent.iteration < args.iterations:
    logs = agent.train_iteration()
    it = agent.iteration
    if writer is not None:
      for k, v in logs.items():
        writer.add_scalar(k, v, it)
    print(
      f"it {it:5d} | r_task {logs['reward/task_mean']:.3f} r_style {logs['reward/style_mean']:.3f} | "
      f"D loss {logs['disc/loss']:.3f} gp {logs['disc/grad_penalty']:.4f} "
      f"acc demo/agent {logs['disc/acc_demo']:.2f}/{logs['disc/acc_agent']:.2f} | "
      f"pi {logs['ppo/policy_loss']:.4f} V {logs['ppo/value_loss']:.4f} clip {logs['ppo/clip_frac']:.3f} | "
      f"ep_len {logs['episode/length_mean']:.1f} term {logs['episode/terminations']:.0f} | "
      f"|W| {logs['policy/out_w_abs']:.5f} kl {logs['ppo/approx_kl']:.4f} | "
      f"{logs['time/iteration_s']:.1f}s"
      + (f" | mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G" if torch.cuda.is_available() and args.device.startswith("cuda") else ""),
      flush=True,
    )
    if args.save_every and it % args.save_every == 0:
      _save(agent, out / f"model_{it}.pt", args.save_replay, args)
  _save(agent, out / "model_final.pt", args.save_replay, args)
  if writer is not None:
    writer.close()
  print(f"[g1_amp] done at iteration {agent.iteration} in {time.time() - t0:.1f}s, saved to {out}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(TrainArgs))
