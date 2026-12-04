"""Differentiable forward kinematics vs. MuJoCo CPU ground truth."""

import mujoco
import numpy as np
import torch
from conftest import body_state_mujoco, robot_body_ids
from mjlab.utils.lab_api.math import quat_from_matrix

from g1_supermimic.wm.fk import ForwardKinematics


def _random_state(model, rng):
  qpos = model.key_qpos[0].copy() if model.nkey else np.zeros(model.nq)
  qpos[0:3] = rng.uniform(-1, 1, 3)
  q = rng.normal(size=4)
  qpos[3:7] = q / np.linalg.norm(q)
  qpos[7:] += rng.uniform(-0.4, 0.4, model.nq - 7)
  qvel = rng.normal(scale=0.8, size=model.nv)
  return qpos, qvel


def _fk_inputs(model, qpos, qvel):
  """Our FK takes world-frame root twist; MuJoCo's free joint stores angular velocity in the body frame."""
  data = mujoco.MjData(model)
  data.qpos[:] = qpos
  mujoco.mj_kinematics(model, data)
  root_rot = data.xmat[robot_body_ids(model)[0]].reshape(3, 3)
  ang_w = root_rot @ qvel[3:6]
  t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)[None]
  return t(qpos[0:3]), t(qpos[3:7]), t(qpos[7:]), t(qvel[0:3]), t(ang_w), t(qvel[6:])


def test_fk_matches_mujoco(g1_model):
  fk = ForwardKinematics.from_mj_model(g1_model, dtype=torch.float64)
  rng = np.random.default_rng(1)
  for _ in range(5):
    qpos, qvel = _random_state(g1_model, rng)
    pos_ref, quat_ref, lin_ref, ang_ref = body_state_mujoco(g1_model, qpos, qvel)
    pos, rot, lin, ang = fk(*_fk_inputs(g1_model, qpos, qvel))
    np.testing.assert_allclose(pos[0].numpy(), pos_ref, atol=1e-9)
    np.testing.assert_allclose(lin[0].numpy(), lin_ref, atol=1e-9)
    np.testing.assert_allclose(ang[0].numpy(), ang_ref, atol=1e-9)
    quat = quat_from_matrix(rot[0]).numpy()
    # q and -q are the same rotation.
    dots = np.abs(np.sum(quat * quat_ref, axis=-1))
    np.testing.assert_allclose(dots, 1.0, atol=1e-9)


def test_fk_body_count_and_order(g1_model):
  fk = ForwardKinematics.from_mj_model(g1_model)
  assert fk.num_bodies == len(robot_body_ids(g1_model)) == 30
  assert fk.body_names[0] == "pelvis"
  assert fk.num_joints == 29


def test_fk_is_differentiable(g1_model):
  fk = ForwardKinematics.from_mj_model(g1_model)
  qj = torch.zeros(1, 29, requires_grad=True)
  args = (torch.zeros(1, 3), torch.tensor([[1.0, 0, 0, 0]]), qj,
          torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, 29))
  pos, _, _, _ = fk(*args)
  pos[..., -1, :].sum().backward()
  assert qj.grad is not None and torch.isfinite(qj.grad).all() and qj.grad.abs().sum() > 0


def test_fk_batched_leading_dims(g1_model):
  fk = ForwardKinematics.from_mj_model(g1_model)
  b = (4, 3)
  quat = torch.zeros(*b, 4)
  quat[..., 0] = 1
  pos, rot, lin, ang = fk(torch.zeros(*b, 3), quat, torch.zeros(*b, 29),
                          torch.zeros(*b, 3), torch.zeros(*b, 3), torch.zeros(*b, 29))
  assert pos.shape == (*b, 30, 3) and rot.shape == (*b, 30, 3, 3)
  assert lin.shape == ang.shape == (*b, 30, 3)
