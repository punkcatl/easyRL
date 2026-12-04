"""Unitree G1 (29 actuated DoF) for the AMP reproduction.

AMP imitates whole-body style, so every joint (legs, waist, arms) is in the
action space. Actuator gains come from mjlab's G1 constants, which is also what
``applications/g1_mjlab`` builds on; g1_mjlab additionally freezes the arms with
a stiff PD hold, which AMP must not do.

Collisions: all ``*_collision`` geoms collide with the ground but not with each
other. Ground contact of non-foot bodies drives AMP's early termination (§6.3).
"""

from __future__ import annotations

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  FULL_COLLISION_WITHOUT_SELF,
  G1_ACTION_SCALE,
  G1_ARTICULATION,
  KNEES_BENT_KEYFRAME,
  get_spec,
)
from mjlab.entity import EntityCfg

# Joint order of mjlab's G1 entity. It also matches the column order of the
# LAFAN1 G1 retargeting CSVs (columns 7..35) and mjlab's csv_to_npz.
JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)

# Body order of mjlab's G1 entity (``Entity.body_names``). Motion npz files
# store body arrays in this order, as mjlab's csv_to_npz does.
BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
  "waist_yaw_link",
  "waist_roll_link",
  "torso_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_link",
  "left_wrist_pitch_link",
  "left_wrist_yaw_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_link",
  "right_wrist_pitch_link",
  "right_wrist_yaw_link",
)

ROOT_BODY_NAME = "pelvis"

# End-effectors for the discriminator features (AMP §5.3: "hands and feet").
# mjlab's G1 has no head body, so MimicKit's extra head_link is not available.
KEY_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)

# Bodies allowed to touch the ground without triggering early termination
# (AMP §6.3: any body part except the feet). G1 foot geoms belong to these.
FOOT_BODY_NAMES: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")

# mjlab's action parameterization: target = default pose + a * scale,
# scale = 0.25 * effort_limit / stiffness (regex keys). action_param="mjlab".
ACTION_SCALE = G1_ACTION_SCALE

# MimicKit's action parameterization (action_param="mimickit", the default):
# zero-centered target = a * 1.4 * max(|q_low|, |q_high|) per revolute joint
# (MimicKit char_env._build_action_bounds_pos with zero_center_action=True,
# mapped through base_agent._build_action_normalizer). Joint ranges are the
# model's HARD limits (jnt_range from the XML), as in MimicKit; mjlab's soft
# limits (soft_joint_pos_limit_factor = 0.9) are not used.
MIMICKIT_RANGE_FACTOR = 1.4


def joint_hard_ranges() -> dict[str, tuple[float, float]]:
  """Hard (XML) position limits of the 29 actuated joints."""
  import mujoco

  from mjlab.entity import Entity

  model = Entity(get_g1_amp_robot_cfg()).spec.compile()
  out = {}
  for name in JOINT_NAMES:
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert j >= 0 and model.jnt_limited[j], f"{name} must be a limited joint"
    lo, hi = model.jnt_range[j]
    out[name] = (float(lo), float(hi))
  return out


def mimickit_action_scale() -> dict[str, float]:
  """Per-joint action scale 1.4 * max(|low|, |high|), keyed by exact joint name."""
  return {n: MIMICKIT_RANGE_FACTOR * max(abs(lo), abs(hi)) for n, (lo, hi) in joint_hard_ranges().items()}


def get_g1_amp_robot_cfg() -> EntityCfg:
  """Fresh 29-DoF G1 entity config (all joints actuated)."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=G1_ARTICULATION,
  )
