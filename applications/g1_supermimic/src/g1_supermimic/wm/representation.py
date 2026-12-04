"""GenCoord state representation and the analytic world-model heads (paper §3.2).

The world model is ``ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`` plus reward, observation and
termination heads, "each either learned or computed analytically" (paper §3.2).
Following the official code, only the dynamics is learned; the three heads
below are analytic functions of ``ŝ`` and therefore add no term to Eq. 1.

Layouts (same as the official ``gencoord`` representation):

- full state ``s``: ``[root_pos(3), root_quat(4), qj(N), root_lin_vel_w(3), root_ang_vel_w(3), vj(N)]``
- rep state  ``ŝ``: ``[z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]`` (root-frame velocities,
  projected gravity ``g_b = R^T (0, 0, -1)``)
- aux state       : ``[root_pos(3), root_quat(4)]``, the world pose carried alongside ``ŝ``
- prediction      : ``[Δv_b(3), Δw_b(3), Δvj(N)]``, accel-level deltas in the current root frame

Quaternions are (w, x, y, z).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  yaw_quat,
)

from g1_supermimic.task.tracking_cfg import (
  ACTION_RATE_WEIGHT,
  ACTOR_OBS_NOISE,
  JOINT_LIMIT_WEIGHT,
  ROOT_HEIGHT_THRESHOLD,
  ROOT_TILT_THRESHOLD,
  TRACKING_REWARD_TERMS,
)
from g1_supermimic.wm.fk import ForwardKinematics

TERMINATION_SOFTNESS = 0.05  # official code default (``termination_softness``)


@dataclass
class ReferenceFrame:
  """Reference tracked-body state at one motion frame, in the motion-file world frame.

  Shapes ``(..., B, 3)`` / ``(..., B, 4)``; body 0 is the root (pelvis).
  """

  body_pos: torch.Tensor
  body_quat: torch.Tensor
  body_lin_vel: torch.Tensor
  body_ang_vel: torch.Tensor


# --- small math helpers ----------------------------------------------------------------


def quat_integrate(quat: torch.Tensor, ang_vel_w: torch.Tensor, dt: float) -> torch.Tensor:
  """``q ← exp(ω dt) ⊗ q`` for a world-frame angular velocity, normalized."""
  omega = ang_vel_w * dt
  angle = torch.sqrt((omega * omega).sum(-1, keepdim=True) + 1e-12)
  axis = omega / angle
  dq = torch.cat([torch.cos(angle / 2), torch.sin(angle / 2) * axis], dim=-1)
  q = quat_mul(dq, quat)
  return q / q.norm(dim=-1, keepdim=True)


def rotation_angle(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
  """Geodesic angle between rotation matrices; clamped so the gradient stays finite."""
  cos = ((mat1 * mat2).sum(dim=(-2, -1)) - 1.0) / 2.0
  return torch.acos(torch.clamp(cos, -1.0 + 1e-7, 1.0 - 1e-7))


def _gravity_z(quat: torch.Tensor) -> torch.Tensor:
  """z-component of the projected gravity ``R^T (0, 0, -1)`` for a unit quaternion."""
  return 2.0 * (quat[..., 1:3] ** 2).sum(-1) - 1.0


def _normalized_root_error(root_pos, root_quat, ref_root_pos, ref_root_quat, height_thr, tilt_thr):
  height = (ref_root_pos[..., 2] - root_pos[..., 2]).abs()
  tilt = (_gravity_z(ref_root_quat) - _gravity_z(root_quat)).abs()
  return torch.maximum(height / height_thr, tilt / tilt_thr)


def hard_termination(root_pos, root_quat, ref_root_pos, ref_root_quat,
                     height_thr=ROOT_HEIGHT_THRESHOLD, tilt_thr=ROOT_TILT_THRESHOLD) -> torch.Tensor:
  """The simulator's termination rule (paper Appendix A): height or tilt beyond threshold."""
  return _normalized_root_error(root_pos, root_quat, ref_root_pos, ref_root_quat, height_thr, tilt_thr) > 1.0


def soft_termination(root_pos, root_quat, ref_root_pos, ref_root_quat,
                     height_thr=ROOT_HEIGHT_THRESHOLD, tilt_thr=ROOT_TILT_THRESHOLD,
                     softness: float = TERMINATION_SOFTNESS) -> torch.Tensor:
  """Differentiable termination probability ``d̂ = sigmoid((e − 1) / softness)`` (official code).

  ``e`` is the larger of the height and tilt errors, each divided by its threshold,
  so ``d̂ = 0.5`` exactly where the hard rule fires.
  """
  e = _normalized_root_error(root_pos, root_quat, ref_root_pos, ref_root_quat, height_thr, tilt_thr)
  return torch.sigmoid((e - 1.0) / softness)


# --- representation ------------------------------------------------------------------------


class GenCoordRepresentation(nn.Module):
  """Generalized-coordinate representation with analytic reward / observation / termination heads."""

  def __init__(
    self,
    fk: ForwardKinematics,
    tracked_body_names: tuple[str, ...],
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    dt: float,
    decimation: int,
  ) -> None:
    super().__init__()
    self.fk = fk
    self.num_joints = n = default_joint_pos.shape[-1]
    if fk.num_joints != n:
      raise ValueError(f"FK has {fk.num_joints} joints, default pose has {n}")
    if tracked_body_names[0] != fk.body_names[0]:
      raise ValueError("the first tracked body must be the root")
    self.tracked_body_names = tracked_body_names
    self.register_buffer(
      "tracked_idx", torch.tensor([fk.body_names.index(b) for b in tracked_body_names]), persistent=False
    )
    self.register_buffer("default_joint_pos", default_joint_pos.clone())
    self.register_buffer("soft_joint_pos_limits", soft_joint_pos_limits.clone())  # (N, 2)
    half = [ACTOR_OBS_NOISE[k] for k in ("joint_pos", "joint_vel", "base_ang_vel", "projected_gravity", "actions")]
    widths = [n, n, 3, 3, n]
    self.register_buffer(
      "sensor_noise_half_widths",
      torch.cat([torch.full((w,), h) for w, h in zip(widths, half, strict=True)]).to(default_joint_pos.dtype),
      persistent=False,
    )
    self.dt = dt
    # Pose updates weight the velocity delta like ``decimation`` semi-implicit
    # substeps under constant acceleration: (d + 1) / (2 d) (official code).
    self.substep_coeff = (decimation + 1) / (2 * decimation)
    self.full_state_dim = 13 + 2 * n
    self.rep_state_dim = 10 + 2 * n
    self.prediction_dim = 6 + n

  # --- layouts -----------------------------------------------------------------------------

  def split_full_state(self, full: torch.Tensor):
    n = self.num_joints
    return (full[..., 0:3], full[..., 3:7], full[..., 7:7 + n], full[..., 7 + n:10 + n],
            full[..., 10 + n:13 + n], full[..., 13 + n:13 + 2 * n])

  def split_rep_state(self, rep: torch.Tensor):
    n = self.num_joints
    return (rep[..., 0:1], rep[..., 1:4], rep[..., 4:7], rep[..., 7:10],
            rep[..., 10:10 + n], rep[..., 10 + n:10 + 2 * n])

  def represent(self, full: torch.Tensor) -> torch.Tensor:
    pos, quat, qj, v_w, w_w, vj = self.split_full_state(full)
    down = torch.zeros_like(v_w)
    down[..., 2] = -1.0
    return torch.cat([pos[..., 2:3], quat_apply_inverse(quat, down), quat_apply_inverse(quat, v_w),
                      quat_apply_inverse(quat, w_w), qj, vj], dim=-1)

  @staticmethod
  def aux_state(full: torch.Tensor) -> torch.Tensor:
    return full[..., :7]

  def reconstruct_full_state(self, aux: torch.Tensor, rep: torch.Tensor) -> torch.Tensor:
    z, _, v_b, w_b, qj, vj = self.split_rep_state(rep)
    quat = aux[..., 3:7]
    pos = torch.cat([aux[..., :2], z], dim=-1)
    return torch.cat([pos, quat, qj, quat_apply(quat, v_b), quat_apply(quat, w_b), vj], dim=-1)

  def joint_pos(self, rep: torch.Tensor) -> torch.Tensor:
    return self.split_rep_state(rep)[4]

  # --- dynamics integration (used by f_ω in Task 5) ------------------------------------------

  def apply_prediction(self, aux: torch.Tensor, rep: torch.Tensor, pred: torch.Tensor):
    """Semi-implicit integration of ``[Δv_b, Δw_b, Δvj]`` → ``(next_aux, next_rep)`` (official code).

    Velocities advance by the full delta; poses use ``v + c Δv`` with ``c = substep_coeff``.
    ``z`` and ``g_b`` are derived from the integrated pose, so the state stays consistent.
    """
    n, c, dt = self.num_joints, self.substep_coeff, self.dt
    _, _, v_b, w_b, qj, vj = self.split_rep_state(rep)
    dv, dw, dvj = pred[..., 0:3], pred[..., 3:6], pred[..., 6:6 + n]
    pos, quat = aux[..., :3], aux[..., 3:7]
    v_next_w = quat_apply(quat, v_b + dv)
    w_next_w = quat_apply(quat, w_b + dw)
    next_pos = pos + quat_apply(quat, v_b + c * dv) * dt
    next_quat = quat_integrate(quat, quat_apply(quat, w_b + c * dw), dt)
    next_qj = qj + (vj + c * dvj) * dt
    next_vj = vj + dvj
    down = torch.zeros_like(v_next_w)
    down[..., 2] = -1.0
    next_aux = torch.cat([next_pos, next_quat], dim=-1)
    next_rep = torch.cat([next_pos[..., 2:3], quat_apply_inverse(next_quat, down),
                          quat_apply_inverse(next_quat, v_next_w), quat_apply_inverse(next_quat, w_next_w),
                          next_qj, next_vj], dim=-1)
    return next_aux, next_rep

  # --- observation head g_ω(ŝ, ξ) ---------------------------------------------------------

  def proprio_obs(self, rep: torch.Tensor, joint_bias: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
    """Noise-free proprioception in paper Table A.1 order.

    ``[q + Δq0 − q0, q̇, ω_b, g_b, a_{t−1}]``. The calibration offset ``Δq0`` comes from the
    sim context ξ, which is why the paper writes the head as ``g_ω(ŝ, ξ)``.
    """
    _, g_b, _, w_b, qj, vj = self.split_rep_state(rep)
    return torch.cat([qj + joint_bias - self.default_joint_pos, vj, w_b, g_b, last_action], dim=-1)

  def add_sensor_noise(self, obs: torch.Tensor) -> torch.Tensor:
    """Re-add sensor noise η ~ U[−h, h] outside the world model (paper §3.1, Table A.1)."""
    return obs + ((torch.rand_like(obs) * 2 - 1) * self.sensor_noise_half_widths).detach()

  # --- reward head r_ω(ŝ, a, g) ------------------------------------------------------------

  def tracked_bodies(self, aux: torch.Tensor, rep: torch.Tensor):
    """World-frame ``(pos, rot_mat, lin_vel, ang_vel)`` of the tracked bodies via FK."""
    _, _, v_b, w_b, qj, vj = self.split_rep_state(rep)
    pos, quat = aux[..., :3], aux[..., 3:7]
    p, r, v, w = self.fk(pos, quat, qj, quat_apply(quat, v_b), quat_apply(quat, w_b), vj)
    i = self.tracked_idx
    return p[..., i, :], r[..., i, :, :], v[..., i, :], w[..., i, :]

  def reward_terms(self, aux: torch.Tensor, rep: torch.Tensor, ref: ReferenceFrame) -> dict[str, torch.Tensor]:
    """The six Gaussian tracking kernels of Table A.2, exactly as mjlab's BeyondMimic env computes them.

    Body position/orientation targets are re-anchored to the robot root's xy and yaw
    (keeping the reference root height and roll/pitch), as in
    ``MotionCommand.update_relative_body_poses``. Velocity targets are rotated by the same
    yaw offset (official ``mjlab_research`` ``motion_relative_body_*_velocity`` terms).
    """
    pos, rot, lin, ang = self.tracked_bodies(aux, rep)
    robot_root_pos, robot_root_quat = aux[..., :3], aux[..., 3:7]
    ref_root_pos, ref_root_quat = ref.body_pos[..., 0, :], ref.body_quat[..., 0, :]
    ref_rot = matrix_from_quat(ref.body_quat)

    delta_quat = yaw_quat(quat_mul(robot_root_quat, quat_inv(ref_root_quat)))
    delta_pos = torch.cat([robot_root_pos[..., :2], ref_root_pos[..., 2:3]], dim=-1)
    delta_rot = matrix_from_quat(delta_quat).unsqueeze(-3)
    tgt_pos = delta_pos.unsqueeze(-2) + (delta_rot @ (ref.body_pos - ref_root_pos.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    tgt_rot = delta_rot @ ref_rot
    rotate = lambda v: (delta_rot @ v.unsqueeze(-1)).squeeze(-1)

    errors = {
      "motion_global_root_pos": ((ref_root_pos - robot_root_pos) ** 2).sum(-1),
      "motion_global_root_ori": rotation_angle(ref_rot[..., 0, :, :], rot[..., 0, :, :]) ** 2,
      "motion_body_pos": ((tgt_pos - pos) ** 2).sum(-1).mean(-1),
      "motion_body_ori": (rotation_angle(tgt_rot, rot) ** 2).mean(-1),
      "motion_body_lin_vel": ((rotate(ref.body_lin_vel) - lin) ** 2).sum(-1).mean(-1),
      "motion_body_ang_vel": ((rotate(ref.body_ang_vel) - ang) ** 2).sum(-1).mean(-1),
    }
    return {k: torch.exp(-errors[k] / TRACKING_REWARD_TERMS[k][1] ** 2) for k in TRACKING_REWARD_TERMS}

  def reward(self, aux: torch.Tensor, rep: torch.Tensor, action: torch.Tensor,
             last_action: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
    """Per-step reward ``r̂_{t+1}``, scaled by ``dt`` like mjlab's reward manager.

    ``action``/``last_action`` are raw policy outputs (before scale/offset), as mjlab's
    ``action_rate_l2`` uses them.
    """
    terms = self.reward_terms(aux, rep, ref)
    tracking = sum(TRACKING_REWARD_TERMS[k][0] * v for k, v in terms.items())
    action_rate = ((action - last_action) ** 2).sum(-1)
    qj = self.joint_pos(rep)
    lo, hi = self.soft_joint_pos_limits.unbind(-1)
    joint_limit = ((lo - qj).clamp(min=0) + (qj - hi).clamp(min=0)).sum(-1)
    return self.dt * (tracking + ACTION_RATE_WEIGHT * action_rate + JOINT_LIMIT_WEIGHT * joint_limit)

  # --- termination head d_ω(ŝ, g) -------------------------------------------------------

  def termination_prob(self, aux: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
    return soft_termination(aux[..., :3], aux[..., 3:7], ref.body_pos[..., 0, :], ref.body_quat[..., 0, :])

  def max_step_reward(self) -> float:
    """Largest attainable per-step reward (positive weights × dt), for the normalized return."""
    return self.dt * sum(w for w, _ in TRACKING_REWARD_TERMS.values())


# --- construction from an mjlab env --------------------------------------------------------


def reference_frame(motion, time_steps: torch.Tensor) -> ReferenceFrame:
  """Tracked-body reference state at ``time_steps`` from an mjlab ``MotionLoader``.

  Positions are in the motion-file frame (no env origin), matching ``full_state``'s ``root_pos``.
  """
  return ReferenceFrame(
    motion.body_pos_w[time_steps],
    motion.body_quat_w[time_steps],
    motion.body_lin_vel_w[time_steps],
    motion.body_ang_vel_w[time_steps],
  )


def build_representation(env) -> GenCoordRepresentation:
  """GenCoord representation bound to an mjlab tracking env (robot model, tracked bodies, limits, dt)."""
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("motion")
  fk = ForwardKinematics.from_mj_model(env.sim.mj_model).to(env.device)
  if fk.body_names != list(robot.body_names):
    raise ValueError("FK body order differs from the robot's body order")
  return GenCoordRepresentation(
    fk,
    tuple(cmd.cfg.body_names),
    robot.data.default_joint_pos[0].clone(),
    robot.data.soft_joint_pos_limits[0].clone(),
    dt=env.step_dt,
    decimation=env.cfg.decimation,
  ).to(env.device)
