"""Target Heading task (AMP §7 and Appendix A, Eq. 11).

Goal g_t = (d~*_t, v*): the target direction expressed in the character's local
heading frame, and the target speed. Task reward

    r_G = exp(-0.25 * (v* - d* . x_dot_com)^2)              (Eq. 11)

with x_dot_com the center-of-mass velocity of the whole character (mass-weighted
average of all body COM velocities, horizontal part) and d* the world-frame unit
target direction.

The paper samples v* in [1, 5] m/s for its 34-DoF humanoid; for the G1 and the
LAFAN1 data we use [0.5, 2.0] m/s (spec §6.2). The command is resampled once per
episode (the resampling period is longer than the episode).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


def com_velocity_w(robot: "Entity") -> torch.Tensor:
  """Whole-body center-of-mass linear velocity in the world frame, (N, 3)."""
  data = robot.data
  mass = data.model.body_mass[:, data.indexing.body_ids]  # (N or 1, B)
  vel = data.body_com_lin_vel_w  # (N, B, 3)
  mass = mass.expand(vel.shape[0], -1)
  return (mass.unsqueeze(-1) * vel).sum(1) / mass.sum(1, keepdim=True)


class HeadingCommand(CommandTerm):
  cfg: "HeadingCommandCfg"

  def __init__(self, cfg: "HeadingCommandCfg", env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.target_yaw = torch.zeros(self.num_envs, device=self.device)  # world direction angle
    self.target_speed = torch.zeros(self.num_envs, device=self.device)
    self._command = torch.zeros(self.num_envs, 3, device=self.device)
    self.metrics["speed_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """(N, 3): local target direction (x, y) and target speed v*."""
    return self._command

  @property
  def target_dir_w(self) -> torch.Tensor:
    """(N, 2) world-frame unit target direction d*."""
    return torch.stack([torch.cos(self.target_yaw), torch.sin(self.target_yaw)], dim=-1)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    self.target_yaw[env_ids] = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
    self.target_speed[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.speed_range)

  def _update_command(self) -> None:
    heading = yaw_quat(self.robot.data.root_link_quat_w)
    d_w = torch.zeros(self.num_envs, 3, device=self.device)
    d_w[:, :2] = self.target_dir_w
    d_local = quat_apply_inverse(heading, d_w)
    self._command[:, :2] = d_local[:, :2]
    self._command[:, 2] = self.target_speed

  def _debug_vis_impl(self, visualizer) -> None:
    """Green arrow: target velocity v* d*. Blue arrow: actual COM velocity."""
    import numpy as np

    env_ids = visualizer.get_env_indices(self.num_envs)
    if not env_ids:
      return
    root = self.robot.data.root_link_pos_w.cpu().numpy()
    target = (self.target_dir_w * self.target_speed.unsqueeze(-1)).cpu().numpy()
    actual = com_velocity_w(self.robot)[:, :2].cpu().numpy()
    for i in env_ids:
      start = root[i] + np.array([0.0, 0.0, 0.5])
      visualizer.add_arrow(start, start + np.append(target[i], 0.0), color=(0.1, 0.8, 0.1, 0.9))
      visualizer.add_arrow(start, start + np.append(actual[i], 0.0), color=(0.2, 0.4, 1.0, 0.9))

  def _update_metrics(self) -> None:
    v = (com_velocity_w(self.robot)[:, :2] * self.target_dir_w).sum(-1)
    step = self._env.step_dt / self._env.max_episode_length_s
    self.metrics["speed_error"] += (self.target_speed - v).abs() * step


@dataclass(kw_only=True)
class HeadingCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  speed_range: tuple[float, float] = (0.5, 2.0)
  resampling_time_range: tuple[float, float] = (1e9, 1e9)  # once per episode

  def build(self, env: "ManagerBasedRlEnv") -> HeadingCommand:
    return HeadingCommand(self, env)


def heading_reward(env: "ManagerBasedRlEnv", command_name: str = "heading") -> torch.Tensor:
  """AMP Eq. 11: exp(-0.25 (v* - d* . x_dot_com)^2)."""
  cmd: HeadingCommand = env.command_manager.get_term(command_name)
  v = (com_velocity_w(cmd.robot)[:, :2] * cmd.target_dir_w).sum(-1)
  return torch.exp(-0.25 * (cmd.target_speed - v).pow(2))
