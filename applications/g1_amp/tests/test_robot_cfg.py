"""The 29-DoF G1 config must expose all joints in the order the data uses."""

import mujoco

from g1_amp.robots import BODY_NAMES, JOINT_NAMES, KEY_BODY_NAMES, get_g1_amp_robot_cfg
from mjlab.entity import Entity


def _names(model, obj, n):
  return [mujoco.mj_id2name(model, obj, i) for i in range(n)]


def test_all_29_joints_actuated_in_data_order():
  model = Entity(get_g1_amp_robot_cfg()).spec.compile()
  hinge = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    for j in range(model.njnt)
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  assert tuple(hinge) == JOINT_NAMES
  assert model.nu == 29
  act_joints = {
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
    for a in range(model.nu)
  }
  assert act_joints == set(JOINT_NAMES)


def test_body_order_and_key_bodies():
  model = Entity(get_g1_amp_robot_cfg()).spec.compile()
  bodies = _names(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody)[1:]  # drop world
  assert tuple(bodies) == BODY_NAMES
  assert set(KEY_BODY_NAMES) <= set(BODY_NAMES)
