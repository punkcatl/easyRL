"""Run an AMP checkpoint in the mjlab viewer, or render an mp4 headlessly.

Target Heading runs draw two arrows above the robot: green = target velocity
v* d*, blue = actual center-of-mass velocity.

Usage:
  # interactive (native MuJoCo viewer; needs a display)
  python -m g1_amp.scripts.play --checkpoint results/e2_r1/model_final.pt

  # headless video
  python -m g1_amp.scripts.play --checkpoint results/e2_r1/model_final.pt --video --seconds 20
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro


@dataclass
class PlayArgs:
  checkpoint: Path | None = None
  """None runs the zero-action policy (useful to check the scene)."""
  experiment: str | None = None
  variant: str | None = None
  num_envs: int = 1
  device: str = "cuda:0"
  video: bool = False
  """Render offscreen to an mp4 instead of opening a viewer."""
  seconds: float = 10.0
  single_episode: bool = False
  """Video of ONE episode without auto-reset: recording stops at the first fall or
  time-out, so a fall cannot be hidden by a reset. The episode limit is raised to
  ``seconds``."""
  speed: float | None = None
  """Fix the Target Heading speed v* (e.g. 0.6 to see walking, 1.9 to see running)."""
  output: Path | None = None
  """mp4 path (default: <checkpoint dir>/play.mp4)."""


def main(args: PlayArgs) -> None:
  if args.video and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"  # headless OpenGL; set before mujoco creates a context
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    args.device = "cpu"

  from g1_amp.agent.networks import Actor
  from g1_amp.scripts.common import RESULTS, make_env, resolve_run_settings

  sd = None
  if args.checkpoint is not None:
    sd = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    run = resolve_run_settings(args.checkpoint, sd, experiment=args.experiment, variant=args.variant)
  else:  # zero-action scene check with the current defaults
    run = {"experiment": args.experiment or "e2", "variant": args.variant or "paper", "action_param": "mimickit"}
  experiment, variant = run["experiment"], run["variant"]
  env, _ = make_env(
    experiment, variant, args.num_envs, args.device,
    auto_reset=not args.single_episode,  # the viewer / looping video do not handle manual resets
    render_mode="rgb_array" if args.video else None,
    debug_vis=True,
    action_param=run["action_param"],
    episode_length_s=max(args.seconds, 10.0) if args.single_episode else 10.0,
    speed_range=(args.speed, args.speed) if args.speed is not None else (0.5, 2.0),
  )
  obs, _ = env.reset()
  act_dim = env.action_manager.total_action_dim

  if sd is not None:
    actor = Actor(obs["policy"].shape[1], act_dim, tuple(sd["cfg"]["hidden"]), sd["cfg"]["action_std"]).to(args.device)
    actor.load_state_dict(sd["actor"])
    actor.eval()

    @torch.no_grad()
    def policy(o):
      return actor(o["policy"])  # deterministic: mean action
  else:

    def policy(o):
      return torch.zeros(env.num_envs, act_dim, device=env.device)

  if not args.video:
    from mjlab.viewer import NativeMujocoViewer

    NativeMujocoViewer(env, policy).run()
    return

  import mediapy

  frames = []
  status = "time limit"
  for _ in range(int(args.seconds / env.step_dt)):
    obs, _, term, trunc, _ = env.step(policy(obs))
    frames.append(env.render())
    if args.single_episode and bool(term[0] | trunc[0]):
      status = "fell (early termination)" if bool(term[0]) else "episode time-out"
      frames += [frames[-1]] * 25  # hold the last frame for 0.5 s
      break
  if args.single_episode:
    print(f"[g1_amp] single episode: {status} after {len(frames) * env.step_dt:.2f} s (incl. 0.5 s hold if ended)")
  out = args.output or ((args.checkpoint.parent if args.checkpoint else RESULTS) / "play.mp4")
  out.parent.mkdir(parents=True, exist_ok=True)
  mediapy.write_video(str(out), frames, fps=round(1.0 / env.step_dt))
  print(f"[g1_amp] wrote {len(frames)} frames to {out}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(PlayArgs))
