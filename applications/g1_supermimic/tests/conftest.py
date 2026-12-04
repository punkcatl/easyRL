"""Shared fixtures: G1 model (CPU), synthetic reference motions, optional mjlab env.

Synthetic motions are generated with plain MuJoCo (CPU) forward kinematics and
saved in the same npz layout that mjlab's ``csv_to_npz`` produces, so tests do
not depend on the LAFAN1 data (which lives outside the repo).
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

REAL_MOTION_DIR = Path.home() / "Desktop/myRL/data/lafan1_g1/npz"
# Tests run on CPU by default (warp CPU backend); set SUPERMIMIC_TEST_DEVICE=cuda:0 to use a GPU.
TEST_DEVICE = os.environ.get("SUPERMIMIC_TEST_DEVICE", "cpu")


def _g1_model() -> mujoco.MjModel:
  from mjlab.scene import Scene
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  cfg = unitree_g1_flat_tracking_env_cfg()
  return Scene(cfg.scene, device="cpu").compile()


@pytest.fixture(scope="session")
def g1_model() -> mujoco.MjModel:
  return _g1_model()


def robot_body_ids(model: mujoco.MjModel) -> list[int]:
  """Global ids of the robot bodies in mjlab's robot order (ascending id)."""
  return [
    i
    for i in range(model.nbody)
    if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(
      "robot/"
    )
  ]


def body_state_mujoco(
  model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Reference body states from MuJoCo CPU: pos, quat (wxyz), lin vel, ang vel (world)."""
  data = mujoco.MjData(model)
  data.qpos[:] = qpos
  data.qvel[:] = qvel
  mujoco.mj_forward(model, data)
  ids = robot_body_ids(model)
  vel = np.zeros((len(ids), 6))
  for j, b in enumerate(ids):
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, vel[j], 0)
  return data.xpos[ids].copy(), data.xquat[ids].copy(), vel[:, 3:].copy(), vel[:, :3].copy()


def make_synthetic_motion(
  model: mujoco.MjModel, path: Path, num_frames: int = 120, fps: float = 50.0, seed: int = 0
) -> Path:
  """A walking-like motion: root translates and yaws, joints oscillate.

  Joint and root velocities are analytic derivatives, and body states come from
  MuJoCo forward kinematics, so the file is self-consistent.
  """
  nq_joints = model.nq - 7
  key = model.key_qpos[0].copy() if model.nkey else np.zeros(model.nq)
  t = np.arange(num_frames) / fps
  out = {k: [] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                         "body_lin_vel_w", "body_ang_vel_w")}
  rng = np.random.default_rng(seed)
  amp = rng.uniform(0.05, 0.25, nq_joints)
  phase = rng.uniform(0, 2 * np.pi, nq_joints)
  omega = 2 * np.pi * 1.2
  yaw_rate = 0.3
  for ti in t:
    yaw = yaw_rate * ti
    qpos = key.copy()
    qpos[0:3] = [0.6 * ti, 0.05 * np.sin(omega * ti), 0.76 + 0.02 * np.sin(2 * omega * ti)]
    qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    qpos[7:] = key[7:] + amp * np.sin(omega * ti + phase)
    qvel = np.zeros(model.nv)
    qvel[0:3] = [0.6, 0.05 * omega * np.cos(omega * ti), 0.04 * omega * np.cos(2 * omega * ti)]
    qvel[3:6] = [0.0, 0.0, yaw_rate]  # free-joint angular velocity is in the body frame; pure yaw is the same in both
    qvel[6:] = amp * omega * np.cos(omega * ti + phase)
    pos, quat, lin, ang = body_state_mujoco(model, qpos, qvel)
    out["joint_pos"].append(qpos[7:])
    out["joint_vel"].append(qvel[6:])
    out["body_pos_w"].append(pos)
    out["body_quat_w"].append(quat)
    out["body_lin_vel_w"].append(lin)
    out["body_ang_vel_w"].append(ang)
  np.savez(path, fps=[fps], **{k: np.stack(v).astype(np.float32) for k, v in out.items()})
  return path


@pytest.fixture(scope="session")
def synthetic_motion(g1_model, tmp_path_factory) -> Path:
  return make_synthetic_motion(g1_model, tmp_path_factory.mktemp("motion") / "synth.npz")


@pytest.fixture(scope="session")
def synthetic_clips(g1_model, tmp_path_factory) -> list[Path]:
  """Three short clips of different lengths for multi-clip tests."""
  d = tmp_path_factory.mktemp("clips")
  return [make_synthetic_motion(g1_model, d / f"clip{i}.npz", num_frames=n, seed=i)
          for i, n in enumerate((40, 55, 30))]


@pytest.fixture(scope="session")
def real_motion() -> Path:
  files = sorted(REAL_MOTION_DIR.glob("walk*.npz")) if REAL_MOTION_DIR.exists() else []
  if not files:
    pytest.skip(f"no LAFAN1 npz found in {REAL_MOTION_DIR}")
  return files[0]


@pytest.fixture(scope="module")
def sim_env(synthetic_motion):
  """A 2-env SuperMimic tracking env on CPU (warp). Slow: marked by tests as ``sim``."""
  from mjlab.envs import ManagerBasedRlEnv

  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  cfg = supermimic_tracking_env_cfg(str(synthetic_motion), num_envs=2)
  env = ManagerBasedRlEnv(cfg, device=TEST_DEVICE)
  env.reset()
  yield env
  env.close()
