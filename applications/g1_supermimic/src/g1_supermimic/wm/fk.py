"""Differentiable forward kinematics for the G1 (floating base + hinge joints).

The analytic reward head (paper §3.2, "each head is either learned or computed
analytically") scores world-frame body poses and velocities, so it needs body
states as a differentiable function of the GenCoord state. The official code
gets this from ``mjlab_research``'s ``ForwardKinematics``; mjlab 1.4.0 has no
such module, so we implement it here and verify it against MuJoCo
(``tests/test_fk.py``).

Conventions match mjlab's ``body_link_*_w``: body *frame origin* position,
rotation matrix, linear velocity of the frame origin and angular velocity, all
in the world frame. Quaternions are (w, x, y, z).
"""

from __future__ import annotations

import mujoco
import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat


def _axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Rodrigues: rotation by ``angle`` (...,) about a fixed unit ``axis`` (3,)."""
  k = axis.new_zeros(3, 3)
  k[0, 1], k[0, 2] = -axis[2], axis[1]
  k[1, 0], k[1, 2] = axis[2], -axis[0]
  k[2, 0], k[2, 1] = -axis[1], axis[0]
  s = torch.sin(angle)[..., None, None]
  c = torch.cos(angle)[..., None, None]
  eye = torch.eye(3, dtype=axis.dtype, device=axis.device)
  return eye + s * k + (1 - c) * (k @ k)


class ForwardKinematics(nn.Module):
  """Batched FK over the robot's kinematic tree.

  Bodies are in mjlab's robot order (ascending MuJoCo body id, root first);
  joint columns follow the robot's hinge joints in qpos order, which is also
  mjlab's ``joint_pos`` order.
  """

  def __init__(
    self,
    body_names: list[str],
    parent: list[int],
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
    joint_index: list[int],
    joint_axis: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> None:
    super().__init__()
    self.body_names = body_names
    self.parent = parent  # local parent index, -1 for the root
    self.joint_index = joint_index  # column in qj, -1 if the body has no joint
    self.register_buffer("body_pos", body_pos)  # (B, 3) offset in parent frame
    self.register_buffer("body_rot", matrix_from_quat(body_quat))  # (B, 3, 3)
    self.register_buffer("joint_axis", joint_axis)  # (B, 3) in body frame
    self.register_buffer("joint_pos", joint_pos)  # (B, 3) joint anchor in body frame

  @property
  def num_bodies(self) -> int:
    return len(self.body_names)

  @property
  def num_joints(self) -> int:
    return sum(j >= 0 for j in self.joint_index)

  @classmethod
  def from_mj_model(
    cls,
    model: mujoco.MjModel,
    prefix: str = "robot/",
    dtype: torch.dtype = torch.float32,
  ) -> ForwardKinematics:
    ids = [
      i
      for i in range(model.nbody)
      if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(prefix)
    ]
    local = {g: k for k, g in enumerate(ids)}
    hinge_qadr = sorted(
      int(model.jnt_qposadr[j])
      for j in range(model.njnt)
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_bodyid[j] in local
    )
    col_of_qadr = {a: c for c, a in enumerate(hinge_qadr)}
    names, parent, jidx = [], [], []
    axis = torch.zeros(len(ids), 3, dtype=torch.float64)
    jpos = torch.zeros(len(ids), 3, dtype=torch.float64)
    for k, g in enumerate(ids):
      names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, g)[len(prefix):])
      parent.append(local.get(int(model.body_parentid[g]), -1))
      jn, ja = int(model.body_jntnum[g]), int(model.body_jntadr[g])
      if k == 0:
        if not (jn == 1 and model.jnt_type[ja] == mujoco.mjtJoint.mjJNT_FREE):
          raise ValueError("root body must have exactly one free joint")
        jidx.append(-1)
      elif jn == 0:
        jidx.append(-1)
      elif jn == 1 and model.jnt_type[ja] == mujoco.mjtJoint.mjJNT_HINGE:
        jidx.append(col_of_qadr[int(model.jnt_qposadr[ja])])
        axis[k] = torch.as_tensor(model.jnt_axis[ja])
        jpos[k] = torch.as_tensor(model.jnt_pos[ja])
      else:
        raise ValueError(f"unsupported joint setup on body {names[-1]}")
    return cls(
      names,
      parent,
      torch.as_tensor(model.body_pos[ids], dtype=torch.float64),
      torch.as_tensor(model.body_quat[ids], dtype=torch.float64),
      jidx,
      axis,
      jpos,
    ).to(dtype)

  def forward(
    self,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-frame ``(pos (...,B,3), rot (...,B,3,3), lin_vel (...,B,3), ang_vel (...,B,3))``.

    ``root_lin_vel`` / ``root_ang_vel`` are the root frame-origin twist in the world frame.
    """
    pos = [root_pos]
    rot = [matrix_from_quat(root_quat)]
    lin = [root_lin_vel]
    ang = [root_ang_vel]
    for k in range(1, self.num_bodies):
      p = self.parent[k]
      r_pre = rot[p] @ self.body_rot[k]
      p_pre = pos[p] + (rot[p] @ self.body_pos[k].unsqueeze(-1)).squeeze(-1)
      j = self.joint_index[k]
      if j >= 0:
        q, qd = joint_pos[..., j], joint_vel[..., j]
        axis_w = (r_pre @ self.joint_axis[k].unsqueeze(-1)).squeeze(-1)
        anchor = p_pre + (r_pre @ self.joint_pos[k].unsqueeze(-1)).squeeze(-1)
        r_k = r_pre @ _axis_angle_matrix(self.joint_axis[k], q)
        p_k = anchor - (r_k @ self.joint_pos[k].unsqueeze(-1)).squeeze(-1)
        w_k = ang[p] + axis_w * qd.unsqueeze(-1)
        v_k = (
          lin[p]
          + torch.cross(ang[p], p_k - pos[p], dim=-1)
          + qd.unsqueeze(-1) * torch.cross(axis_w, p_k - anchor, dim=-1)
        )
      else:
        r_k, p_k, w_k = r_pre, p_pre, ang[p]
        v_k = lin[p] + torch.cross(ang[p], p_k - pos[p], dim=-1)
      pos.append(p_k)
      rot.append(r_k)
      lin.append(v_k)
      ang.append(w_k)
    return (
      torch.stack(pos, dim=-2),
      torch.stack(rot, dim=-3),
      torch.stack(lin, dim=-2),
      torch.stack(ang, dim=-2),
    )
