"""E4: compare the AMP E2 policy with the hand-tuned g1_mjlab round-17 policy.

Both policies are rolled out deterministically on flat ground, walking straight
at the same commanded forward speeds, and scored with the same metric functions
(``g1_amp.metrics``):

* velocity-tracking error: whole-body COM planar velocity vs. the commanded
  planar velocity (g1_mjlab: body-frame vx rotated by the current yaw; AMP:
  v* along d*, with d* set to the robot's initial heading = "straight ahead"),
* joint-velocity smoothness, mean |Δq̇| (all 29 joints, and legs only),
* upper-body amplitude (waist + arms),
* survival over the episode and forward-speed ratio.

The setups differ and the comparison must be read with that in mind:
g1_mjlab round 17 actuates 12 leg joints (waist and arms PD-held at fixed
targets), uses a gait phase clock and a hand-shaped reward with domain
randomization; AMP actuates all 29 joints and learns style from motion data.

g1_mjlab is used read-only: its own env config (``make_g1_flat_env_cfg``, play
mode = no observation noise) with a fixed straight command, only its reset-mode
events (domain randomization and pushes removed, as in its evaluate.py), and its
checkpoint loaded through mjlab's rsl-rl runner.

Usage:
  python -m g1_amp.scripts.e4_compare --device cuda:0
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from g1_amp import metrics as M
from g1_amp.scripts.common import APP, RESULTS, make_env, resolve_run_settings
from g1_amp.tasks.heading import com_velocity_w

G1_MJLAB = APP.parent / "g1_mjlab"


@dataclass
class E4Args:
  amp_checkpoint: Path = RESULTS / "e2_r1" / "model_4000.pt"
  g1_checkpoint: Path = G1_MJLAB / "results_r17" / "model_2998.pt"
  speeds: tuple[float, ...] = (0.5, 1.0)
  num_envs: int = 64
  seconds: float = 10.0
  device: str = "cuda:0"
  output_dir: Path = RESULTS / "e4"
  figure: Path = APP / "docs" / "figures" / "e4_side_by_side.png"
  frame_times: tuple[float, ...] = (4.0, 4.2, 4.4, 4.6)
  warmup_s: float = 2.0
  """Metrics use only steps after this time (steady state). AMP starts from random
  motion-capture states (RSI), possibly turning or standing, while g1_mjlab starts
  from its default stance, so the start-up transient is excluded for both."""


# ---------------------------------------------------------------------------
# Rollout helpers
# ---------------------------------------------------------------------------


def _yaw(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _summarize(rec: dict, alive: np.ndarray, terminated: np.ndarray, joint_names, speed: float, dt: float,
               warmup_s: float = 0.0) -> dict:
  """Per-episode metrics averaged over envs. rec arrays are (T, N, ...); steps
  before ``warmup_s`` are excluded from all metrics except survival/length."""
  names = list(joint_names)
  legs = [i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))]
  out = {"track": [], "smooth_all": [], "smooth_legs": [], "upper": [], "speed_ratio": [], "len": []}
  warm = int(round(warmup_s / dt))
  for i in range(alive.shape[1]):
    m = alive[:, i].copy()
    out["len"].append(m.sum() * dt)
    m[:warm] = False
    if m.sum() < 2:
      continue
    com, cmd, q, qd = rec["com"][m, i], rec["cmd"][m, i], rec["q"][m, i], rec["qd"][m, i]
    head = rec["heading"][m, i]
    out["track"].append(M.velocity_tracking_error(com, cmd))
    out["smooth_all"].append(M.joint_velocity_smoothness(qd))
    out["smooth_legs"].append(M.joint_velocity_smoothness(qd[:, legs]))
    out["upper"].append(M.upper_body_amplitude(q, names))
    out["speed_ratio"].append(float((com * head).sum(-1).mean() / speed))
  res = {k: float(np.mean(v)) for k, v in out.items()}
  res["survival"] = M.survival_fraction(terminated)
  res["episodes"] = int(alive.shape[1])
  return res


def rollout_amp(args: E4Args, speed: float, render: bool):
  from g1_amp.agent.networks import Actor

  sd = torch.load(args.amp_checkpoint, map_location=args.device, weights_only=False)
  run = resolve_run_settings(args.amp_checkpoint, sd)
  assert run["experiment"] == "e2", "E4 needs a Target Heading (E2) checkpoint"
  env, _ = make_env("e2", run["variant"], args.num_envs, args.device, auto_reset=True,
                    render_mode="rgb_array" if render else None, action_param=run["action_param"],
                    speed_range=(speed, speed))
  obs, _ = env.reset()
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("heading")
  cmd.target_yaw[:] = _yaw(robot.data.root_link_quat_w)  # walk straight ahead
  env.command_manager.compute(dt=0.0)
  obs = env.observation_manager.compute()
  actor = Actor(obs["policy"].shape[1], 29, tuple(sd["cfg"]["hidden"]), sd["cfg"]["action_std"]).to(args.device)
  actor.load_state_dict(sd["actor"])
  actor.eval()
  T = int(args.seconds / env.step_dt)
  N = env.num_envs
  alive = torch.ones(N, dtype=torch.bool, device=env.device)
  term_any = torch.zeros_like(alive)
  rec = {k: [] for k in ("com", "cmd", "q", "qd", "heading", "alive")}
  frames = {}
  with torch.no_grad():
    for t in range(T):
      d_w = cmd.target_dir_w.clone()
      obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
      rec["alive"].append(alive.clone())
      rec["com"].append(com_velocity_w(robot)[:, :2].clone())
      rec["cmd"].append(d_w * speed)
      rec["heading"].append(d_w)
      rec["q"].append(robot.data.joint_pos.clone())
      rec["qd"].append(robot.data.joint_vel.clone())
      term_any |= term & alive
      alive &= ~(term | trunc)
      if render and round(t * env.step_dt, 3) in {round(x, 3) for x in args.frame_times}:
        frames[round(t * env.step_dt, 3)] = env.render()
  stack = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
  res = _summarize(stack, stack["alive"], term_any.cpu().numpy(), robot.joint_names, speed, env.step_dt, args.warmup_s)
  env.close()
  return res, frames


_G1_IMPORTS = None


def _import_g1_mjlab():
  """Import g1_mjlab's ``src`` package once (another installed project is also named ``src``)."""
  global _G1_IMPORTS
  if _G1_IMPORTS is not None:
    return _G1_IMPORTS
  for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
    del sys.modules[k]
  sys.path.insert(0, str(G1_MJLAB))
  from src.tasks.velocity.env_cfg import make_g1_flat_env_cfg
  from src.tasks.velocity.rl_cfg import make_g1_ppo_runner_cfg

  _G1_IMPORTS = (make_g1_flat_env_cfg, make_g1_ppo_runner_cfg)
  return _G1_IMPORTS


def rollout_g1_mjlab(args: E4Args, speed: float, render: bool):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

  make_env_cfg, make_rl_cfg = _import_g1_mjlab()
  cfg = make_env_cfg(num_envs=args.num_envs, play=True)
  cfg.commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot", heading_command=False, rel_standing_envs=0.0,
      resampling_time_range=(9999.0, 9999.0),
      ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(speed, speed), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)),
    )
  }
  cfg.events = {k: v for k, v in cfg.events.items() if v.mode == "reset"}  # no DR, no pushes
  env = ManagerBasedRlEnv(cfg, device=args.device, render_mode="rgb_array" if render else None)
  wrapped = RslRlVecEnvWrapper(env)
  runner = MjlabOnPolicyRunner(wrapped, asdict(make_rl_cfg()), log_dir=None, device=args.device)
  runner.load(str(args.g1_checkpoint))
  policy = runner.get_inference_policy(device=args.device)
  robot = env.scene["robot"]
  obs = wrapped.get_observations()
  T = int(args.seconds / env.step_dt)
  N = env.num_envs
  alive = torch.ones(N, dtype=torch.bool, device=env.device)
  term_any = torch.zeros_like(alive)
  rec = {k: [] for k in ("com", "cmd", "q", "qd", "heading", "alive")}
  frames = {}
  with torch.no_grad():
    for t in range(T):
      yaw = _yaw(robot.data.root_link_quat_w)
      head = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
      obs, _, dones, extras = wrapped.step(policy(obs))
      timeouts = extras.get("time_outs", torch.zeros_like(dones)).bool()
      dones = dones.bool()
      rec["alive"].append(alive.clone())
      rec["com"].append(com_velocity_w(robot)[:, :2].clone())
      rec["cmd"].append(head * speed)
      rec["heading"].append(head)
      rec["q"].append(robot.data.joint_pos.clone())
      rec["qd"].append(robot.data.joint_vel.clone())
      term_any |= dones & ~timeouts & alive
      alive &= ~dones
      if render and round(t * env.step_dt, 3) in {round(x, 3) for x in args.frame_times}:
        frames[round(t * env.step_dt, 3)] = env.render()
  stack = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
  res = _summarize(stack, stack["alive"], term_any.cpu().numpy(), robot.joint_names, speed, env.step_dt, args.warmup_s)
  res["episode_length_limit_s"] = env.max_episode_length_s
  env.close()
  return res, frames


def save_figure(frames: dict, path: Path, speed: float) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  times = sorted(frames["amp"])
  fig, axes = plt.subplots(2, len(times), figsize=(2.4 * len(times), 4.4))
  for r, (key, label) in enumerate((("g1_mjlab", "g1_mjlab r17 (12 DoF, hand-tuned)"), ("amp", "AMP E2 (29 DoF)"))):
    for c, t in enumerate(times):
      ax = axes[r, c]
      img = frames[key].get(t)
      if img is not None:
        h, w = img.shape[:2]
        ax.imshow(img[h // 8 : 7 * h // 8, w // 4 : 3 * w // 4])
      ax.set_xticks([])
      ax.set_yticks([])
      if r == 0:
        ax.set_title(f"t = {t:.1f} s", fontsize=9)
      if c == 0:
        ax.set_ylabel(label, fontsize=8)
  fig.suptitle(f"Walking straight at {speed} m/s", fontsize=10)
  fig.tight_layout()
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=80)
  plt.close(fig)


def main(args: E4Args) -> dict:
  args.output_dir.mkdir(parents=True, exist_ok=True)
  results: dict = {"setup_note": "g1_mjlab r17: 12 actuated leg joints, waist/arms PD-held, phase clock, "
                   "hand-shaped reward + DR. AMP E2: 29 actuated joints, style from LAFAN1 via a discriminator."}
  fig_frames = {}
  for speed in args.speeds:
    render = speed == max(args.speeds)
    amp, f_amp = rollout_amp(args, speed, render)
    g1, f_g1 = rollout_g1_mjlab(args, speed, render)
    results[f"{speed:.1f}"] = {"amp": amp, "g1_mjlab": g1}
    if render:
      fig_frames = {"amp": f_amp, "g1_mjlab": f_g1}
      fig_speed = speed
    print(f"v = {speed}: AMP {amp}\n         g1_mjlab {g1}", flush=True)
  if fig_frames:
    save_figure(fig_frames, args.figure, fig_speed)
  (args.output_dir / "e4_metrics.json").write_text(json.dumps(results, indent=2))
  return results


if __name__ == "__main__":
  main(tyro.cli(E4Args))
