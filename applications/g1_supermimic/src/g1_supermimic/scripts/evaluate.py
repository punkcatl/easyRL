"""Deterministic evaluation of a SuperMimic checkpoint on a motion clip (paper Appendix F).

Protocol (paper F.1): foot friction 1.0, no domain randomization, no observation noise,
deterministic policy; a motion fails if it triggers the training termination (root
height / tilt). Besides the paper's single episode from the clip's first frame, we start
``--starts`` episodes at evenly spaced frames of the clip, each running to the clip end,
to get the fraction of episodes that track to the end and partial-credit metrics.

    python -m g1_supermimic.scripts.evaluate --checkpoint results/s2_r1/model_20000.pt \\
        --motion ~/Desktop/myRL/data/lafan1_g1/npz/walk1_subject1.npz --starts 16 --video s2.mp4

Normalized return = undiscounted reward sum / (max per-step reward × steps from the start
frame to the clip end), so an early fall scores low.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # must precede the first mujoco import

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from g1_supermimic.policy.policy_learner import PolicyLearnerCfg
from g1_supermimic.runner.reset_sampler import ReturnSamplerCfg
from g1_supermimic.runner.runner import RunnerCfg, SuperMimicRunner, split_wm_goal
from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg
from g1_supermimic.wm.wm_learner import WorldModelLearnerCfg

ERROR_METRICS = ("error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_body_rot", "error_joint_pos",
                 "error_joint_vel")


def runner_cfg_from_dict(d: dict) -> RunnerCfg:
  d = dict(d)
  d["wm"] = WorldModelLearnerCfg(**d["wm"])
  d["policy"] = PolicyLearnerCfg(**{**d["policy"], "betas": tuple(d["policy"]["betas"])})
  d["sampler"] = ReturnSamplerCfg(**d["sampler"])
  for k in ("dynamics_hidden", "actor_hidden", "critic_hidden"):
    d[k] = tuple(d[k])
  return RunnerCfg(**d)


def deterministic_env_cfg(motion: str, num_envs: int):
  cfg = supermimic_tracking_env_cfg(motion, num_envs=num_envs, play=True)
  cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
  cfg.events["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
  cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  cmd = cfg.commands["motion"]
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  cmd.sampling_mode = "start"
  return cfg


@torch.no_grad()
def evaluate(checkpoint: str, motion: str, starts: int, video: str | None, video_seconds: float,
             device: str) -> dict:
  from mjlab.envs import ManagerBasedRlEnv

  ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
  cfg = dataclasses.replace(runner_cfg_from_dict(ckpt["cfg"]), compile=False, buffer_size=16, gap_interval=0)
  env = ManagerBasedRlEnv(deterministic_env_cfg(motion, starts), device=device)
  runner = SuperMimicRunner(env, cfg, Path(checkpoint).parent / "eval_tb")
  runner.load(checkpoint, load_sampler=False)
  runner.cmd.cfg.sampling_mode = "start"
  runner.cmd.return_sampler = None
  runner.rep.sensor_noise_half_widths.zero_()  # no observation noise
  runner.actor.eval()

  env.reset()
  motion_lib = runner.motion
  total = motion_lib.time_step_total
  start_frames = [int(i * (total - 2) / starts) for i in range(starts)]
  ids = torch.arange(starts, device=env.device)
  for i, f in enumerate(start_frames):
    runner.cmd.reset_to_frame(ids[i:i + 1], f)
  env.action_manager.reset()
  env.sim.forward()
  runner.cmd.update_relative_body_poses()
  runner._obs = env.observation_manager.compute()
  runner._seed_ring(runner._frames(runner._obs))

  renderer, frames = None, []
  if video:
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from mjlab.viewer.viewer_config import ViewerConfig
    vcfg = ViewerConfig(height=480, width=640, origin_type=ViewerConfig.OriginType.ASSET_BODY,
                        entity_name="robot", body_name="pelvis", distance=3.0, elevation=-10.0, azimuth=120.0)
    renderer = OffscreenRenderer(model=env.sim.mj_model, cfg=vcfg, scene=env.scene)
    renderer.initialize()

  start = torch.tensor(start_frames, device=env.device)
  possible = (motion_lib.clip_end(start) - start).float()
  alive = torch.ones(starts, dtype=torch.bool, device=env.device)
  reached_end = torch.zeros_like(alive)
  steps = torch.zeros(starts, device=env.device)
  reward_sum = torch.zeros(starts, device=env.device)
  err_sum = {k: torch.zeros(starts, device=env.device) for k in ERROR_METRICS}
  max_steps = int(possible.max().item())
  for t in range(max_steps):
    action = runner.actor(split_wm_goal(runner._obs["goal"], runner.rep.num_joints), runner._ring)
    for k in ERROR_METRICS:  # tracking errors of the state the action responds to
      err_sum[k] += torch.where(alive, runner.cmd.metrics[k], 0.0)
    reward, terminated, truncated, clip_end = runner._sim_step(action)
    reward_sum += torch.where(alive, reward, 0.0)
    steps += alive.float()
    reached_end |= alive & clip_end & ~terminated
    alive &= ~(terminated | truncated)
    if renderer is not None and t < video_seconds / env.step_dt and bool(alive[0] or t == 0):
      renderer.update(env.sim.data)
      frames.append(renderer.render())
    if not alive.any():
      break

  norm = reward_sum / (runner.rep.max_step_reward() * possible)
  per_start = [{"start_frame": f, "steps": int(s), "possible": int(p), "normalized_return": float(n),
                "tracked_to_end": bool(r)} for f, s, p, n, r in zip(start_frames, steps.tolist(), possible.tolist(),
                                                                  norm.tolist(), reached_end.tolist(), strict=True)]
  result = {
    "checkpoint": checkpoint, "motion": motion, "clip_seconds": total * env.step_dt,
    "first_frame_episode": per_start[0],
    "mean_normalized_return": float(norm.mean()),
    "fraction_tracked_to_end": float(reached_end.float().mean()),
    "mean_tracking_errors": {k: float((v / steps.clamp(min=1)).mean()) for k, v in err_sum.items()},
    "per_start": per_start,
  }
  if video and frames:
    import mediapy
    mediapy.write_video(video, frames, fps=int(round(1 / env.step_dt)))
    result["video"] = video
  env.close()
  return result


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--motion", required=True)
  p.add_argument("--starts", type=int, default=16)
  p.add_argument("--video", default=None)
  p.add_argument("--video-seconds", type=float, default=30.0)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--out", default=None)
  args = p.parse_args()
  result = evaluate(args.checkpoint, args.motion, args.starts, args.video, args.video_seconds, args.device)
  summary = {k: v for k, v in result.items() if k != "per_start"}
  print(json.dumps(summary, indent=1))
  if args.out:
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
  main()
