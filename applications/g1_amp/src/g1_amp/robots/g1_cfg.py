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

ACTION_SCALE = G1_ACTION_SCALE


def get_g1_amp_robot_cfg() -> EntityCfg:
  """Fresh 29-DoF G1 entity config (all joints actuated)."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=G1_ARTICULATION,
  )
