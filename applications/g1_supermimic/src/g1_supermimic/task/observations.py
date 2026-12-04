"""Observation terms for the SuperMimic tracking task.

- ``full_state`` group: the noise-free simulator state the world model is fit to
  (paper §3.2). Layout ``[root_pos(3), root_quat(4), qj(N), root_lin_vel_w(3),
  root_ang_vel_w(3), vj(N)]``, same as the official ``gencoord`` full state.
  ``root_pos`` is relative to the env origin so it lives in the same frame as the
  reference motion file.
- ``goal`` group: the K = 10 future reference frames (paper Appendix A, "Goal").
  The paper does not give the spacing; we follow the official code: frames are
  ``GOAL_FRAME_STRIDE = 5`` control steps apart (about 0.9 s lookahead), each
  frame carries reference ``[joint_pos, joint_vel]``, plus the reference root
  pose relative to the robot root (position for the world model / critic only,
  orientation as rot6d for the actor too).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms

from g1_supermimic.task.motion_library import clip_ends_of

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5


def _robot(env: ManagerBasedRlEnv) -> Entity:
  return env.scene["robot"]


# --- full_state group -------------------------------------------------------


def root_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _robot(env).data.root_link_pos_w - env.scene.env_origins


def root_quat(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _robot(env).data.root_link_quat_w


def joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  """True (unbiased) joint positions; the calibration offset is part of the sim context."""
  return _robot(env).data.joint_pos


def root_lin_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _robot(env).data.root_link_lin_vel_w


def root_ang_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _robot(env).data.root_link_ang_vel_w


def joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _robot(env).data.joint_vel


# --- goal group ---------------------------------------------------------------


def _motion(env: ManagerBasedRlEnv, command_name: str) -> MotionCommand:
  return cast(MotionCommand, env.command_manager.get_term(command_name))


def goal_frame_indices(time_steps: torch.Tensor, motion) -> torch.Tensor:
  """``[t, t+s, ..., t+(K-1)s]`` clamped to the last frame of ``t``'s own clip, shape ``(E, K)``.

  With a multi-clip library the window must never read into the next clip, which is
  concatenated right after; a single-clip mjlab ``MotionLoader`` clamps at its end.
  """
  offsets = torch.arange(NUM_GOAL_FRAMES, device=time_steps.device) * GOAL_FRAME_STRIDE
  last = clip_ends_of(motion, time_steps) - 1
  return torch.minimum(time_steps[:, None] + offsets, last[:, None])


def goal_parts(
  motion, motion_times: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor, anchor_index: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """``(content, rel_pos, rel_rot6d)`` of the K goal frames from ``motion_times``.

  ``content`` is the reference ``[joint_pos, joint_vel]`` per frame, ``(E, K*2N)``;
  ``rel_*`` are the reference root poses in the robot root frame. ``root_pos`` must be
  in the motion file's frame (``full_state`` root position = world minus env origin).
  Shared by the env's ``goal`` group and the imagination, so both build the same goal.
  """
  idx = goal_frame_indices(motion_times, motion)
  content = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1).flatten(1)
  rel_pos, rel_ori = relative_anchor_window(
    root_pos, root_quat, motion.body_pos_w[idx, anchor_index], motion.body_quat_w[idx, anchor_index]
  )
  return content, rel_pos, rel_ori


def goal_vectors(motion, motion_times, root_pos, root_quat, anchor_index: int = 0):
  """``(wm_goal, actor_goal)``: ``[content, rel_pos, rel_rot6d]`` for the world model and critic,
  ``[content, rel_rot6d]`` for the motion encoder (the official actor drops ``rel_pos``)."""
  content, rel_pos, rel_ori = goal_parts(motion, motion_times, root_pos, root_quat, anchor_index)
  return torch.cat([content, rel_pos, rel_ori], dim=-1), torch.cat([content, rel_ori], dim=-1)


def _env_goal(env: ManagerBasedRlEnv, command_name: str):
  cmd = _motion(env, command_name)
  return goal_parts(cmd.motion, cmd.time_steps, cmd.robot_anchor_pos_w - env.scene.env_origins,
                    cmd.robot_anchor_quat_w, cmd.motion_anchor_body_index)


def motion_command_window(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  """Reference ``[joint_pos, joint_vel]`` for each of the K goal frames, ``(E, K*2N)``."""
  return _env_goal(env, command_name)[0]


def relative_anchor_window(
  root_pos: torch.Tensor, root_quat: torch.Tensor, tgt_pos: torch.Tensor, tgt_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Reference root poses in the robot root frame: ``(rel_pos (E, K*3), rel_rot6d (E, K*6))``."""
  e, k = tgt_pos.shape[:2]
  rel_pos, rel_quat = subtract_frame_transforms(
    root_pos[:, None, :].expand(e, k, 3).reshape(-1, 3),
    root_quat[:, None, :].expand(e, k, 4).reshape(-1, 4),
    tgt_pos.reshape(-1, 3),
    tgt_quat.reshape(-1, 4),
  )
  rot6d = matrix_from_quat(rel_quat)[..., :2].reshape(e, -1)
  return rel_pos.reshape(e, -1), rot6d


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  return _env_goal(env, command_name)[1]


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  return _env_goal(env, command_name)[2]


# --- helpers -------------------------------------------------------------------


def term_major_to_frames(flat: torch.Tensor, term_widths: list[int], history_length: int) -> torch.Tensor:
  """mjlab's flattened history ``[term0_t0..tH-1, term1_t0..tH-1, ...]`` → ``(..., H, sum(w))``.

  mjlab's circular buffer orders history oldest → newest, so frame ``-1`` is the latest.
  """
  parts, off = [], 0
  for w in term_widths:
    parts.append(flat[..., off : off + history_length * w].unflatten(-1, (history_length, w)))
    off += history_length * w
  if off != flat.shape[-1]:
    raise ValueError(f"widths {term_widths} x {history_length} != {flat.shape[-1]}")
  return torch.cat(parts, dim=-1)
