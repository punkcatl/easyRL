"""Evaluate an AMP checkpoint (spec §7 metrics).

Runs one deterministic episode per env (policy mean action, no exploration
noise), records per-step data, and computes:

* E1: fraction of 10 s episodes without early termination; discriminator
  accuracy on fresh policy transitions vs. dataset transitions.
* E2: normalized task return and gait statistics (stride frequency, flight-phase
  fraction from ankle-roll ground contact) per target-speed bin.
* E4: velocity-tracking error (COM velocity vs. v* d*), joint-velocity smoothness
  (mean |Δq̇|), upper-body joint amplitude. The metric functions live in
  ``g1_amp.metrics`` and take plain arrays, so they also apply to rollouts
  recorded from other policies (e.g. g1_mjlab round 17).

Usage:
  python -m g1_amp.scripts.evaluate --checkpoint results/e2_r1/model_final.pt
  python -m g1_amp.scripts.evaluate --checkpoint ... --num-envs 8 --device cpu
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from g1_amp import metrics as M
from g1_amp.agent.networks import Actor
from g1_amp.amp.discriminator import Discriminator
from g1_amp.robots import JOINT_NAMES
from g1_amp.scripts.common import make_env
from g1_amp.tasks.amp_env_cfg import FEET_CONTACT_SENSOR
from g1_amp.tasks.heading import com_velocity_w


@dataclass
class EvalArgs:
  checkpoint: Path
  experiment: str | None = None
  """e1/e2; default: read from config.json next to the checkpoint."""
  variant: str | None = None
  num_envs: int = 256
  """One episode per env."""
  device: str = "cuda:0"
  seed: int = 0
  output: Path | None = None
  """JSON file for the metrics (default: <checkpoint>.eval.json)."""


def load_networks(sd: dict, obs_dim: int, phi_dim: int, act_dim: int, device: str):
  hidden = tuple(sd["cfg"]["hidden"])
  actor = Actor(obs_dim, act_dim, hidden, sd["cfg"]["action_std"]).to(device)
  actor.load_state_dict(sd["actor"])
  disc = Discriminator(2 * phi_dim, hidden).to(device)
  disc.load_state_dict(sd["disc"])
  return actor.eval(), disc.eval()


@torch.no_grad()
def record_episodes(env, actor: Actor) -> list[dict[str, np.ndarray]]:
  """One deterministic episode per env. Done envs are reset (mjlab requires it with
  auto_reset=False) but their later data is discarded."""
  N = env.num_envs
  robot = env.scene["robot"]
  heading = env.command_manager.get_term("heading") if "heading" in env.command_manager.active_terms else None
  obs, _ = env.reset()
  alive = torch.ones(N, dtype=torch.bool, device=env.device)
  rec: dict[str, list] = {k: [] for k in ("r", "contact", "com_vel", "cmd_vel", "q", "qd", "phi_s", "phi_s1", "alive")}
  terminated = torch.zeros(N, dtype=torch.bool, device=env.device)
  target_speed = heading.target_speed.clone() if heading is not None else torch.zeros(N, device=env.device)
  for _ in range(env.max_episode_length):
    phi_s = obs["amp"].clone()
    cmd_vel = (heading.target_dir_w * heading.target_speed.unsqueeze(-1)).clone() if heading is not None else torch.zeros(N, 2, device=env.device)
    obs_next, r, term, trunc, _ = env.step(actor(obs["policy"]))
    rec["alive"].append(alive.clone())
    rec["r"].append(r.clone())
    rec["contact"].append(env.scene[FEET_CONTACT_SENSOR].data.found.clone() > 0)
    rec["com_vel"].append(com_velocity_w(robot)[:, :2].clone())
    rec["cmd_vel"].append(cmd_vel)
    rec["q"].append(robot.data.joint_pos.clone())
    rec["qd"].append(robot.data.joint_vel.clone())
    rec["phi_s"].append(phi_s)
    rec["phi_s1"].append(obs_next["amp"].clone())
    done = term | trunc
    terminated |= term & alive
    alive &= ~done
    if not alive.any():
      break
    ids = done.nonzero().flatten()
    obs = env.reset(env_ids=ids)[0] if len(ids) else obs_next
  stack = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}  # (T, N, ...)
  episodes = []
  for i in range(N):
    m = stack["alive"][:, i]
    ep = {k: v[m, i] for k, v in stack.items() if k != "alive"}
    ep["terminated"] = bool(terminated[i])
    ep["target_speed"] = float(target_speed[i])
    episodes.append(ep)
  return episodes


def compute_metrics(episodes, disc: Discriminator, demo_sampler, dt: float, max_len: int, device: str) -> dict:
  out: dict = {"num_episodes": len(episodes), "survival_fraction": M.survival_fraction([e["terminated"] for e in episodes])}
  out["episode_length_mean_s"] = float(np.mean([len(e["r"]) for e in episodes]) * dt)

  agent = torch.from_numpy(np.concatenate([np.concatenate([e["phi_s"], e["phi_s1"]], -1) for e in episodes])).float().to(device)
  demo_s, demo_s1 = demo_sampler(agent.shape[0])
  with torch.no_grad():
    d_agent = disc(agent).cpu().numpy()
    d_demo = disc(torch.cat([demo_s, demo_s1], -1).to(device)).cpu().numpy()
  out["discriminator"] = M.discriminator_accuracy(d_agent, d_demo)

  speeds = [e["target_speed"] for e in episodes]
  if any(s > 0 for s in speeds):  # Target Heading
    returns = [float(e["r"].sum()) for e in episodes]
    out["normalized_task_return"] = M.normalized_task_return(returns, max_len)
    per_ep_norm = [r / max_len for r in returns]
    stride = [M.stride_frequency(e["contact"], dt) for e in episodes]
    flight = [M.flight_fraction(e["contact"]) for e in episodes]
    out["by_speed"] = {
      "normalized_task_return": M.bin_by_speed(speeds, per_ep_norm),
      "stride_frequency_hz": M.bin_by_speed(speeds, stride),
      "flight_fraction": M.bin_by_speed(speeds, flight),
    }
    out["velocity_tracking_error"] = M.mean_over_episodes(lambda e: M.velocity_tracking_error(e["com_vel"], e["cmd_vel"]) if len(e["r"]) else float("nan"), episodes)
  out["joint_velocity_smoothness"] = M.mean_over_episodes(lambda e: M.joint_velocity_smoothness(e["qd"]) if len(e["r"]) else float("nan"), episodes)
  out["upper_body_amplitude_rad"] = M.mean_over_episodes(lambda e: M.upper_body_amplitude(e["q"], JOINT_NAMES) if len(e["r"]) else float("nan"), episodes)
  return out


def _nan_to_none(x):
  """Strict JSON: NaN (e.g. an empty speed bin) becomes null."""
  if isinstance(x, dict):
    return {k: _nan_to_none(v) for k, v in x.items()}
  if isinstance(x, float) and x != x:
    return None
  return x


def main(args: EvalArgs) -> dict:
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("CUDA is not available; pass --device cpu")
  torch.manual_seed(args.seed)
  sd = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
  cfg_file = args.checkpoint.parent / "config.json"
  run_cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
  experiment = args.experiment or run_cfg.get("experiment", "e2")
  variant = args.variant or run_cfg.get("variant", sd["cfg"].get("variant", "paper"))
  # Runs logged before E1-r3 have no action_param and used the mjlab parameterization.
  env, lib = make_env(experiment, variant, args.num_envs, args.device, action_param=run_cfg.get("action_param", "mjlab"))
  obs, _ = env.reset()
  actor, disc = load_networks(sd, obs["policy"].shape[1], obs["amp"].shape[1], env.action_manager.total_action_dim, args.device)
  episodes = record_episodes(env, actor)
  result = compute_metrics(episodes, disc, lib.sample_transitions, env.step_dt, env.max_episode_length, args.device)
  result.update({"checkpoint": str(args.checkpoint), "experiment": experiment, "variant": variant, "iteration": sd.get("iteration")})
  out = args.output or args.checkpoint.with_suffix(".eval.json")
  text = json.dumps(_nan_to_none(result), indent=2)
  out.write_text(text)
  print(text)
  env.close()
  return result


if __name__ == "__main__":
  main(tyro.cli(EvalArgs))
