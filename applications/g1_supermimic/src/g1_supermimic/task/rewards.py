"""Heading-aligned body-velocity tracking terms (official ``mjlab_research`` version).

mjlab 1.4.0's BeyondMimic compares reference body velocities with the robot's in the
world frame. The official SuperMimic code (``mjlab_research``) rotates the reference
velocities by the yaw offset between the reference root and the robot root first,
the same rotation BeyondMimic already applies to body positions and orientations.
We use the aligned version so that the analytic world-model reward equals the
simulator reward (paper Table A.2 gives no frame).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def yaw_offset_quat(command: MotionCommand) -> torch.Tensor:
  """Yaw rotation from the reference anchor to the robot anchor, ``(E, 4)``."""
  return yaw_quat(quat_mul(command.robot_anchor_quat_w, quat_inv(command.anchor_quat_w)))


def to_robot_heading(command: MotionCommand, vec_w: torch.Tensor) -> torch.Tensor:
  yaw = yaw_offset_quat(command)[:, None].expand(-1, vec_w.shape[1], -1)
  return quat_apply(yaw, vec_w)


def motion_relative_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  cmd = cast(MotionCommand, env.command_manager.get_term(command_name))
  err = torch.sum(torch.square(to_robot_heading(cmd, cmd.body_lin_vel_w) - cmd.robot_body_lin_vel_w), dim=-1)
  return torch.exp(-err.mean(-1) / std**2)


def motion_relative_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  cmd = cast(MotionCommand, env.command_manager.get_term(command_name))
  err = torch.sum(torch.square(to_robot_heading(cmd, cmd.body_ang_vel_w) - cmd.robot_body_ang_vel_w), dim=-1)
  return torch.exp(-err.mean(-1) / std**2)
