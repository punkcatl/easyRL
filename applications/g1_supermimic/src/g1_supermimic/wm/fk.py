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
    # Skew matrices of the joint axes, for batched Rodrigues rotations.
    k = torch.zeros(len(body_names), 3, 3, dtype=joint_axis.dtype)
    ax = joint_axis
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0] = -ax[:, 2], ax[:, 1], ax[:, 2]
    k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -ax[:, 0], -ax[:, 1], ax[:, 0]
    self.register_buffer("axis_skew", k)
    self.register_buffer("axis_skew2", k @ k)
    self.register_buffer("_root", torch.tensor([0]), persistent=False)
    # Bodies grouped by tree depth: every body of one level is computed in one batch.
    depth = [0] * len(body_names)
    for i in range(1, len(body_names)):
      depth[i] = depth[parent[i]] + 1
    self.num_levels = max(depth)
    for lvl in range(1, self.num_levels + 1):
      ids = [i for i in range(len(body_names)) if depth[i] == lvl]
      self.register_buffer(f"_lvl{lvl}_ids", torch.tensor(ids), persistent=False)
      self.register_buffer(f"_lvl{lvl}_parent", torch.tensor([parent[i] for i in ids]), persistent=False)
      self.register_buffer(f"_lvl{lvl}_col", torch.tensor([max(joint_index[i], 0) for i in ids]), persistent=False)
      self.register_buffer(f"_lvl{lvl}_has", torch.tensor([float(joint_index[i] >= 0) for i in ids],
                                                          dtype=joint_axis.dtype), persistent=False)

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

  def _level(self, lvl: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (getattr(self, f"_lvl{lvl}_ids"), getattr(self, f"_lvl{lvl}_parent"),
            getattr(self, f"_lvl{lvl}_col"), getattr(self, f"_lvl{lvl}_has"))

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
    For each body with parent p and hinge joint (axis u, anchor c, angle q, rate q̇):
    ``R = R_p R_off Rot(u, q)``; the joint anchor ``c = x_p + R_p o + R_pre c_b`` stays fixed, so
    ``x = c − R c_b`` (``o``: body offset, ``c_b``: anchor in the body frame);
    ``ω = ω_p + q̇ R_pre u``, ``v = v_p + ω_p × (x − x_p) + q̇ (R_pre u) × (x − anchor)``.
    """
    b = self.num_bodies
    lead = root_pos.shape[:-1]
    pos = root_pos.new_zeros(*lead, b, 3).index_copy(-2, self._root, root_pos.unsqueeze(-2))
    rot = root_pos.new_zeros(*lead, b, 3, 3).index_copy(-3, self._root, matrix_from_quat(root_quat).unsqueeze(-3))
    lin = root_pos.new_zeros(*lead, b, 3).index_copy(-2, self._root, root_lin_vel.unsqueeze(-2))
    ang = root_pos.new_zeros(*lead, b, 3).index_copy(-2, self._root, root_ang_vel.unsqueeze(-2))
    for lvl in range(1, self.num_levels + 1):
      ids, par, col, has = self._level(lvl)
      r_p, x_p, w_p, v_p = rot[..., par, :, :], pos[..., par, :], ang[..., par, :], lin[..., par, :]
      r_pre = r_p @ self.body_rot[ids]
      x_pre = x_p + (r_p @ self.body_pos[ids].unsqueeze(-1)).squeeze(-1)
      q = joint_pos[..., col] * has
      qd = (joint_vel[..., col] * has).unsqueeze(-1)
      eye = torch.eye(3, dtype=root_pos.dtype, device=root_pos.device)
      r_joint = eye + torch.sin(q)[..., None, None] * self.axis_skew[ids] + (1 - torch.cos(q))[..., None, None] * self.axis_skew2[ids]
      axis_w = (r_pre @ self.joint_axis[ids].unsqueeze(-1)).squeeze(-1)
      jp = self.joint_pos[ids].unsqueeze(-1)
      anchor = x_pre + (r_pre @ jp).squeeze(-1)
      r = r_pre @ r_joint
      x = anchor - (r @ jp).squeeze(-1)
      w = w_p + axis_w * qd
      v = v_p + torch.cross(w_p, x - x_p, dim=-1) + qd * torch.cross(axis_w, x - anchor, dim=-1)
      pos = pos.index_copy(-2, ids, x)
      rot = rot.index_copy(-3, ids, r)
      ang = ang.index_copy(-2, ids, w)
      lin = lin.index_copy(-2, ids, v)
    return pos, rot, lin, ang
