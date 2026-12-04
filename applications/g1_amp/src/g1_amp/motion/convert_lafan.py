"""Convert LAFAN1 G1 retargeting CSVs into mjlab motion npz files.

This reproduces mjlab's ``scripts/csv_to_npz.py`` step for step:

1. Read the CSV (30 fps): root position, root quaternion (x, y, z, w), 29 joint
   angles in mjlab's G1 joint order.
2. Resample to 50 fps on mjlab's time grid: lerp for positions and joint angles,
   slerp for the root quaternion.
3. Velocities: ``torch.gradient`` for root position and joint angles, and a
   central SO(3) difference for the root angular velocity.
4. Write the state into the G1 model and record every body's world pose and
   velocity.

Step 4 differs only in *how* it is computed: mjlab steps a mujoco-warp
simulation (``sim.forward()``), which is far too slow on a CPU for 440k frames,
so we call MuJoCo's kinematics directly on the same compiled model and convert
``cvel`` to world-frame link velocities with mjlab's own formula
(``mjlab.entity.data.compute_velocity_from_cvel``). ``tests/test_convert_lafan.py``
checks the result against an mjlab simulation.

Output keys (identical to mjlab): fps, joint_pos, joint_vel, body_pos_w,
body_quat_w (w, x, y, z), body_lin_vel_w, body_ang_vel_w. Bodies follow
``Entity.body_names`` order, joints follow ``Entity.joint_names`` order.

The data is LAFAN1 (CC BY-NC-ND 4.0): output goes outside the repository.

Usage:
  python -m g1_amp.motion.convert_lafan \
    --raw-dir ~/Desktop/myRL/data/lafan1_g1/raw \
    --out-dir ~/Desktop/myRL/data/lafan1_g1/npz
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from g1_amp.robots import BODY_NAMES, JOINT_NAMES
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

DEFAULT_RAW = (Path.home() / "Desktop/myRL/data/lafan1_g1/raw")
DEFAULT_OUT = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz")


# ---------------------------------------------------------------------------
# Steps 1-3: load, resample, differentiate (pure torch, mirrors MotionLoader)
# ---------------------------------------------------------------------------


def load_csv(path: Path, max_frames: int | None = None):
  """Return root position (T, 3), root quaternion wxyz (T, 4), joints (T, 29)."""
  motion = np.loadtxt(path, delimiter=",", max_rows=max_frames)
  motion = torch.from_numpy(motion).to(torch.float32)
  pos = motion[:, :3]
  quat = motion[:, 3:7][:, [3, 0, 1, 2]]  # xyzw -> wxyz
  dof = motion[:, 7:]
  assert dof.shape[1] == len(JOINT_NAMES), f"{path}: expected 29 joints, got {dof.shape[1]}"
  return pos, quat, dof


def slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  """Batched version of mjlab's ``quat_slerp`` (same branches, wxyz)."""
  eps = torch.finfo(q0.dtype).eps * 4.0
  q1_in = q1
  d = (q0 * q1).sum(-1)
  flip = d < 0.0
  q1 = torch.where(flip.unsqueeze(-1), -q1, q1)
  d = d.abs()
  angle = torch.acos(d.clamp(-1.0, 1.0))
  sin = torch.sin(angle)
  safe_sin = torch.where(sin.abs() < eps, torch.ones_like(sin), sin)
  w0 = torch.sin((1.0 - t) * angle) / safe_sin
  w1 = torch.sin(t * angle) / safe_sin
  out = w0.unsqueeze(-1) * q0 + w1.unsqueeze(-1) * q1
  # mjlab returns q0 when the quaternions coincide or the angle is ~0,
  # and the endpoints unchanged when t == 0 or t == 1.
  same = ((d - 1.0).abs() < eps) | (angle.abs() < eps)
  out = torch.where(same.unsqueeze(-1), q0, out)
  out = torch.where((t == 0.0).unsqueeze(-1), q0, out)
  out = torch.where((t == 1.0).unsqueeze(-1), q1_in, out)  # mjlab returns q2 before flipping
  return out


def interpolate(pos, quat, dof, in_fps: float, out_fps: float):
  """Resample to ``out_fps`` on mjlab's grid ``arange(0, duration, 1/out_fps)``."""
  n_in = pos.shape[0]
  duration = (n_in - 1) / in_fps
  times = torch.arange(0, duration, 1.0 / out_fps, dtype=torch.float32)
  phase = times / duration
  i0 = (phase * (n_in - 1)).floor().long()
  i1 = torch.minimum(i0 + 1, torch.tensor(n_in - 1))
  blend = phase * (n_in - 1) - i0
  b = blend.unsqueeze(1)
  pos_out = pos[i0] * (1 - b) + pos[i1] * b
  dof_out = dof[i0] * (1 - b) + dof[i1] * b
  quat_out = slerp(quat[i0], quat[i1], blend)
  return pos_out, quat_out, dof_out


def so3_derivative(quat: torch.Tensor, dt: float) -> torch.Tensor:
  """World angular velocity from a quaternion sequence (central difference)."""
  q_rel = quat_mul(quat[2:], quat_conjugate(quat[:-2]))
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  return torch.cat([omega[:1], omega, omega[-1:]], dim=0)


def compute_velocities(pos, quat, dof, dt: float):
  lin = torch.gradient(pos, spacing=dt, dim=0)[0]
  dof_vel = torch.gradient(dof, spacing=dt, dim=0)[0]
  ang = so3_derivative(quat, dt)
  return lin, ang, dof_vel


# ---------------------------------------------------------------------------
# Step 4: body states with plain MuJoCo on mjlab's compiled G1 tracking scene
# ---------------------------------------------------------------------------


class G1Kinematics:
  """Forward kinematics + link velocities on the mjlab G1 tracking scene."""

  def __init__(self) -> None:
    from mjlab.scene import Scene
    from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

    scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device="cpu")
    self.model: mujoco.MjModel = scene.compile()
    self.data = mujoco.MjData(self.model)
    m = self.model

    def jid(name):
      return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}")

    def bid(name):
      return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{name}")

    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1, "expected one free joint (robot root)"
    self.free_q = int(m.jnt_qposadr[free[0]])
    self.free_v = int(m.jnt_dofadr[free[0]])
    ids = [jid(n) for n in JOINT_NAMES]
    assert min(ids) >= 0, "joint name lookup failed"
    self.joint_q = np.array([m.jnt_qposadr[j] for j in ids])
    self.joint_v = np.array([m.jnt_dofadr[j] for j in ids])
    self.body_ids = np.array([bid(n) for n in BODY_NAMES])
    assert self.body_ids.min() >= 0, "body name lookup failed"
    self.root_body = int(self.body_ids[0])

  def __call__(self, root_pos, root_quat, root_lin_w, root_ang_w, joint_pos, joint_vel):
    """All inputs are numpy (T, ...). Returns body pos/quat/lin_vel/ang_vel (T, B, ·)."""
    m, d = self.model, self.data
    T, B = root_pos.shape[0], len(self.body_ids)
    pos = np.zeros((T, B, 3), np.float32)
    quat = np.zeros((T, B, 4), np.float32)
    lin = np.zeros((T, B, 3), np.float32)
    ang = np.zeros((T, B, 3), np.float32)
    rot = np.zeros(9)
    for t in range(T):
      d.qpos[self.free_q : self.free_q + 3] = root_pos[t]
      d.qpos[self.free_q + 3 : self.free_q + 7] = root_quat[t]
      d.qpos[self.joint_q] = joint_pos[t]
      # Free-joint qvel: world linear velocity, body-frame angular velocity
      # (same conversion as mjlab's EntityData.write_root_velocity).
      mujoco.mju_quat2Mat(rot, root_quat[t].astype(np.float64))
      d.qvel[self.free_v : self.free_v + 3] = root_lin_w[t]
      d.qvel[self.free_v + 3 : self.free_v + 6] = rot.reshape(3, 3).T @ root_ang_w[t]
      d.qvel[self.joint_v] = joint_vel[t]
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      mujoco.mj_comVel(m, d)
      xpos = d.xpos[self.body_ids]
      cvel = d.cvel[self.body_ids]
      com = d.subtree_com[self.root_body]
      # mjlab.entity.data.compute_velocity_from_cvel
      ang_c, lin_c = cvel[:, 0:3], cvel[:, 3:6]
      pos[t] = xpos
      quat[t] = d.xquat[self.body_ids]
      lin[t] = lin_c - np.cross(ang_c, com - xpos)
      ang[t] = ang_c
    return pos, quat, lin, ang


_KIN: G1Kinematics | None = None


def _kinematics() -> G1Kinematics:
  global _KIN
  if _KIN is None:
    _KIN = G1Kinematics()
  return _KIN


def convert_clip(
  csv_path: Path,
  in_fps: float = 30.0,
  out_fps: float = 50.0,
  max_frames_in: int | None = None,
) -> dict[str, np.ndarray]:
  """Convert one CSV clip; returns the npz dictionary."""
  pos, quat, dof = load_csv(Path(csv_path), max_frames_in)
  pos, quat, dof = interpolate(pos, quat, dof, in_fps, out_fps)
  lin, ang, dof_vel = compute_velocities(pos, quat, dof, 1.0 / out_fps)
  body = _kinematics()(pos.numpy(), quat.numpy(), lin.numpy(), ang.numpy(), dof.numpy(), dof_vel.numpy())
  return {
    "fps": np.array([out_fps]),
    "joint_pos": dof.numpy().astype(np.float32),
    "joint_vel": dof_vel.numpy().astype(np.float32),
    "body_pos_w": body[0],
    "body_quat_w": body[1],
    "body_lin_vel_w": body[2],
    "body_ang_vel_w": body[3],
  }


def main(raw_dir: Path = DEFAULT_RAW, out_dir: Path = DEFAULT_OUT, overwrite: bool = False) -> None:
  """Convert every CSV in ``raw_dir`` into ``out_dir/<clip>.npz``."""
  out_dir.mkdir(parents=True, exist_ok=True)
  csvs = sorted(raw_dir.glob("*.csv"))
  assert csvs, f"no CSV files in {raw_dir}"
  total = 0.0
  for csv in csvs:
    out = out_dir / f"{csv.stem}.npz"
    if out.exists() and not overwrite:
      n = np.load(out)["joint_pos"].shape[0]
    else:
      data = convert_clip(csv)
      np.savez(out, **data)
      n = data["joint_pos"].shape[0]
    total += n / 50.0
    print(f"{csv.stem:28s} {n:6d} frames {n / 50.0:8.1f} s")
  print(f"{len(csvs)} clips, total {total / 3600:.3f} h")


if __name__ == "__main__":
  import tyro

  tyro.cli(main)
