"""Task 1 GPU probe: memory and time of the policy update, world-model update and env step.

    python -m g1_supermimic.scripts.probe                 # learner probes + env probes (subprocesses)
    python -m g1_supermimic.scripts.probe --env-only 2048 # one env probe (used internally)

Memory of learners is ``torch.cuda.max_memory_allocated`` of this process. The env's
Warp allocations bypass PyTorch, so env memory is the drop in global free memory
(``torch.cuda.mem_get_info``), measured in a fresh subprocess; it is contaminated if
another process changes its usage meanwhile. Timings are contaminated whenever another
job shares the GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from tensordict import TensorDict

from g1_supermimic.policy.imagination import Imagination
from g1_supermimic.policy.networks import Critic, MotionTrackingActor
from g1_supermimic.policy.policy_learner import PolicyLearner, PolicyLearnerCfg
from g1_supermimic.runner.replay_buffer import FieldSpec, ReplayBuffer
from g1_supermimic.task.motion_library import MultiClipMotionLoader
from g1_supermimic.task.observations import NUM_GOAL_FRAMES
from g1_supermimic.wm.dynamics import Dynamics
from g1_supermimic.wm.fk import ForwardKinematics
from g1_supermimic.wm.representation import GenCoordRepresentation
from g1_supermimic.wm.sim_context import SimContext
from g1_supermimic.wm.wm_learner import WorldModelLearner, WorldModelLearnerCfg

DATA_DIR = Path.home() / "Desktop/myRL/data/lafan1_g1/npz"
TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")
GIB = 2 ** 30


def _parts(device: str):
  from mjlab.scene import Scene

  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  model = Scene(supermimic_tracking_env_cfg("/unused.npz", 1).scene, device="cpu").compile()
  fk = ForwardKinematics.from_mj_model(model).to(device)
  n = fk.num_joints
  default = torch.as_tensor(model.key_qpos[0][7:], dtype=torch.float32, device=device)
  limits = torch.stack([torch.full((n,), -2.5), torch.full((n,), 2.5)], -1).to(device)
  rep = GenCoordRepresentation(fk, TRACKED, default, limits, dt=0.02, decimation=4).to(device)
  ctx = SimContext.from_layout([("foot_friction", [(0.3, 1.2)]),
                                ("base_com", [(-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)]),
                                ("encoder_bias", [(-0.01, 0.01)] * n)]).to(device)
  files = sorted(DATA_DIR.glob("walk*.npz"))[:4]
  motion = MultiClipMotionLoader([str(f) for f in files], rep.tracked_idx.cpu(), device=device)
  return rep, ctx, motion, default, n


def _states(motion, frames):
  return torch.cat([motion.body_pos_w[frames, 0], motion.body_quat_w[frames, 0], motion.joint_pos[frames],
                    motion.body_lin_vel_w[frames, 0], motion.body_ang_vel_w[frames, 0], motion.joint_vel[frames]], -1)


def _timed(fn, warmup=2, reps=5):
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()
  t = time.time()
  for _ in range(reps):
    fn()
  torch.cuda.synchronize()
  return (time.time() - t) / reps, torch.cuda.max_memory_allocated() / GIB


def probe_policy(rollouts: int, tf32: bool, device="cuda") -> dict:
  torch.backends.cuda.matmul.allow_tf32 = tf32
  torch.backends.cudnn.allow_tf32 = tf32
  rep, ctx, motion, default, n = _parts(device)
  dyn = Dynamics(rep, n, ctx.output_dim, torch.full((n,), 0.25), default).to(device)
  actor = MotionTrackingActor(NUM_GOAL_FRAMES * (2 * n + 6), 3 * n + 6, n).to(device)
  critic = Critic(rep.rep_state_dim + NUM_GOAL_FRAMES * (2 * n + 9) + ctx.output_dim).to(device)
  learner = PolicyLearner(actor, critic, Imagination(dyn, rep, ctx, motion), PolicyLearnerCfg(batch_size=rollouts),
                          rep.max_step_reward())
  frames = (torch.randint(20, motion.time_step_total - 40, (rollouts,), device=device)[:, None]
            + torch.arange(10, device=device) - 9)
  window = TensorDict({"state": _states(motion, frames), "prev_action": torch.zeros(rollouts, 10, n, device=device),
                       "sim_ctx": torch.zeros(rollouts, 10, ctx.output_dim, device=device), "motion_time": frames},
                      batch_size=[rollouts, 10])
  padded = torch.zeros(rollouts, 10, dtype=torch.bool, device=device)
  sec, mem = _timed(lambda: learner.update(window, padded), warmup=1, reps=3)
  return {"probe": "policy", "rollouts": rollouts, "tf32": tf32, "sec_per_update": sec, "peak_gib": mem}


def probe_wm(batch: int, tf32: bool, device="cuda") -> dict:
  torch.backends.cuda.matmul.allow_tf32 = tf32
  rep, ctx, motion, default, n = _parts(device)
  dyn = Dynamics(rep, n, ctx.output_dim, torch.full((n,), 0.25), default).to(device)
  learner = WorldModelLearner(dyn, rep, WorldModelLearnerCfg(batch_size=batch))
  envs, steps = 256, 200
  schema = {"state": FieldSpec(rep.full_state_dim), "action": FieldSpec(n), "sim_ctx": FieldSpec(ctx.output_dim),
            "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool)}
  buf = ReplayBuffer(schema, steps, envs, device=device)
  t0 = torch.randint(0, motion.time_step_total - steps - 1, (envs,), device=device)
  for t in range(steps):
    buf.insert(TensorDict({"state": _states(motion, t0 + t), "action": 0.1 * torch.randn(envs, n, device=device),
                           "sim_ctx": torch.zeros(envs, ctx.output_dim, device=device),
                           "terminated": torch.zeros(envs, dtype=torch.bool, device=device),
                           "truncated": torch.zeros(envs, dtype=torch.bool, device=device)}, batch_size=[envs]))
  sec, mem = _timed(lambda: learner.update(buf), warmup=1, reps=3)
  return {"probe": "wm", "windows_per_batch": batch, "batches": 10, "tf32": tf32, "sec_per_update": sec,
          "peak_gib": mem}


def probe_env(num_envs: int) -> dict:
  from mjlab.envs import ManagerBasedRlEnv

  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  free0 = torch.cuda.mem_get_info()[0]
  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg(str(DATA_DIR), num_envs=num_envs), device="cuda:0")
  env.reset()
  a = torch.zeros(num_envs, env.action_manager.total_action_dim, device="cuda:0")
  step = lambda: env.step(a + 0.1 * torch.randn_like(a))
  for _ in range(10):
    step()
  torch.cuda.synchronize()
  t = time.time()
  for _ in range(50):
    step()
  torch.cuda.synchronize()
  sec = (time.time() - t) / 50
  used = (free0 - torch.cuda.mem_get_info()[0]) / GIB
  env.close()
  return {"probe": "env", "num_envs": num_envs, "sec_per_step": sec, "gib_used_global_delta": used,
          "torch_peak_gib": torch.cuda.max_memory_allocated() / GIB}


def _safe(fn, **kw) -> dict:
  try:
    out = fn(**kw)
  except torch.OutOfMemoryError:
    out = {"probe": fn.__name__, **kw, "error": "OOM"}
  except RuntimeError as e:  # with NVML broken, the allocator's OOM path raises an NVML assert instead
    if "NVML" not in str(e) and "out of memory" not in str(e):
      raise
    out = {"probe": fn.__name__, **kw, "error": "OOM (allocator NVML assert)"}
  gc.collect()
  torch.cuda.empty_cache()
  print(json.dumps(out), flush=True)
  return out


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--env-only", type=int, default=None)
  p.add_argument("--out", default=None)
  p.add_argument("--policy", type=int, nargs="*", default=[512, 1024, 2048, 4096])
  p.add_argument("--wm", type=int, nargs="*", default=[512, 1024, 2048])
  p.add_argument("--envs", type=int, nargs="*", default=[1024, 2048, 4096])
  p.add_argument("--tf32-modes", type=int, nargs="*", default=[0, 1])
  args = p.parse_args()
  if args.env_only:
    print(json.dumps(probe_env(args.env_only)), flush=True)
    return
  results = []
  for tf32 in (bool(m) for m in args.tf32_modes):
    for b in args.policy:
      results.append(_safe(probe_policy, rollouts=b, tf32=tf32))
    for b in args.wm:
      results.append(_safe(probe_wm, batch=b, tf32=tf32))
  for n in args.envs:
    out = subprocess.run([sys.executable, "-m", "g1_supermimic.scripts.probe", "--env-only", str(n)],
                         capture_output=True, text=True)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith('{"probe": "env"')]
    res = json.loads(lines[-1]) if lines else {"probe": "env", "num_envs": n, "error": out.stderr[-300:]}
    print(json.dumps(res), flush=True)
    results.append(res)
  if args.out:
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
  main()
