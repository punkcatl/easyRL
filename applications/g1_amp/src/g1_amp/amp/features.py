"""Discriminator observation map Phi(s) (AMP §5.3).

The paper lists the features fed to the discriminator, all expressed in the
character's local frame (origin at the root, x along the facing direction,
up axis aligned with gravity):

* linear and angular velocity of the root,
* local rotation of each joint,
* local velocity of each joint,
* 3D positions of the end-effectors (hands and feet).

G1 adaptation: every actuated joint is a 1-DoF hinge, so the joint angle *is*
the exact local joint rotation (the paper's 6D normal-tangent encoding is only
needed for spherical joints). The "local frame" is the heading frame: the root
orientation with roll and pitch removed (z-up here, y-up in the paper).

Root terms (decision at Milestone 1 review):

* ``include_root_tilt`` (default True): the root rotation in the heading frame,
  6D normal-tangent encoding. §5.3's "local rotation of each joint" covers the
  root free joint, whose rotation in the local heading frame is exactly the tilt;
  without it the discriminator cannot see leaning or falling.
* ``include_root_height`` (default False): not in the §5.3 list; the authors'
  code (DeepMimic/MimicKit) uses it. ``variant="mimickit"`` turns both on.

The same function is used for simulator states and motion-library frames, so
dataset and policy transitions are featurized identically.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_mul, yaw_quat, quat_conjugate

NUM_JOINTS = 29


def feature_dim(
  num_key_bodies: int, include_root_tilt: bool = True, include_root_height: bool = False
) -> int:
  """[1 height] + [6 tilt] + 3 root lin vel + 3 root ang vel + 29 + 29 joints + 3 per key body."""
  d = 3 + 3 + NUM_JOINTS + NUM_JOINTS + 3 * num_key_bodies
  return d + (6 if include_root_tilt else 0) + (1 if include_root_height else 0)


def root_flags(variant: str = "paper") -> dict[str, bool]:
  """Feature flags per variant: paper (tilt only) or mimickit (tilt + height)."""
  if variant == "paper":
    return {"include_root_tilt": True, "include_root_height": False}
  if variant == "mimickit":
    return {"include_root_tilt": True, "include_root_height": True}
  raise ValueError(f"unknown variant {variant!r}")


def _rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate v (..., 3) by the inverse of q (..., 4), broadcasting q over v."""
  q = q.expand(*v.shape[:-1], 4)
  return quat_apply_inverse(q.reshape(-1, 4), v.reshape(-1, 3)).reshape(v.shape)


def compute_amp_features(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  root_lin_vel_w: torch.Tensor,
  root_ang_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  key_body_pos_w: torch.Tensor,
  include_root_tilt: bool = True,
  include_root_height: bool = False,
) -> torch.Tensor:
  """Phi(s) for a batch of states.

  Args:
    root_pos: (N, 3) world root position.
    root_quat: (N, 4) world root orientation, (w, x, y, z).
    root_lin_vel_w, root_ang_vel_w: (N, 3) world-frame root velocities.
    joint_pos, joint_vel: (N, 29) hinge angles and velocities.
    key_body_pos_w: (N, K, 3) world positions of the end-effectors.
    include_root_tilt, include_root_height: optional root terms (module docstring).

  Returns:
    (N, feature_dim(K, include_root_tilt, include_root_height)) features, laid out
    [height?, tilt?, lin vel, ang vel, joint pos, joint vel, key-body positions].
  """
  heading = yaw_quat(root_quat)  # (N, 4)
  lin = _rotate_inverse(heading, root_lin_vel_w)
  ang = _rotate_inverse(heading, root_ang_vel_w)
  rel = key_body_pos_w - root_pos.unsqueeze(-2)
  key_local = _rotate_inverse(heading.unsqueeze(-2), rel).flatten(-2)
  parts = [lin, ang, joint_pos, joint_vel, key_local]
  if include_root_tilt:
    parts = [tan_norm(quat_mul(quat_conjugate(heading), root_quat))] + parts
  if include_root_height:
    parts = [root_pos[..., 2:3]] + parts
  return torch.cat(parts, dim=-1)


def tan_norm(quat: torch.Tensor) -> torch.Tensor:
  """6D normal-tangent encoding of a rotation: its rotated x and z axes (AMP §5.3)."""
  mat = matrix_from_quat(quat)
  return torch.cat([mat[..., :, 0], mat[..., :, 2]], dim=-1)


def features_from_body_arrays(
  body_pos_w: torch.Tensor,
  body_quat_w: torch.Tensor,
  body_lin_vel_w: torch.Tensor,
  body_ang_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  key_body_ids: Sequence[int],
  include_root_tilt: bool = True,
  include_root_height: bool = False,
) -> torch.Tensor:
  """Phi(s) from per-body arrays laid out in ``BODY_NAMES`` order (root = index 0).

  Works for motion npz arrays and for mjlab ``EntityData`` (body_link_* fields).
  """
  ids = list(key_body_ids)
  return compute_amp_features(
    body_pos_w[..., 0, :],
    body_quat_w[..., 0, :],
    body_lin_vel_w[..., 0, :],
    body_ang_vel_w[..., 0, :],
    joint_pos,
    joint_vel,
    body_pos_w[..., ids, :],
    include_root_tilt=include_root_tilt,
    include_root_height=include_root_height,
  )
