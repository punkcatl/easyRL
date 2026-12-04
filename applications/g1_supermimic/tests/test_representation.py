"""Task 3: GenCoord representation and its analytic heads (pure torch, no sim)."""

import math

import pytest
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from g1_supermimic.task.tracking_cfg import ROOT_HEIGHT_THRESHOLD, ROOT_TILT_THRESHOLD
from g1_supermimic.wm.fk import ForwardKinematics
from g1_supermimic.wm.representation import (
  GenCoordRepresentation,
  ReferenceFrame,
  hard_termination,
  soft_termination,
)

N = 29
TRACKED = (
  "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
  "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
  "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
  "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
DT = 0.02


@pytest.fixture(scope="module")
def rep(g1_model):
  fk = ForwardKinematics.from_mj_model(g1_model, dtype=torch.float64)
  default = torch.as_tensor(g1_model.key_qpos[0][7:], dtype=torch.float64)
  limits = torch.stack([torch.full((N,), -2.0), torch.full((N,), 2.0)], -1).double()
  return GenCoordRepresentation(fk, TRACKED, default, limits, dt=DT, decimation=4).double()


def _full_state(b=3, seed=0):
  g = torch.Generator().manual_seed(seed)
  quat = torch.randn(b, 4, generator=g, dtype=torch.float64)
  quat = quat / quat.norm(dim=-1, keepdim=True)
  return torch.cat([
    torch.randn(b, 3, generator=g, dtype=torch.float64),
    quat,
    0.3 * torch.randn(b, N, generator=g, dtype=torch.float64),
    torch.randn(b, 3, generator=g, dtype=torch.float64),
    torch.randn(b, 3, generator=g, dtype=torch.float64),
    torch.randn(b, N, generator=g, dtype=torch.float64),
  ], dim=-1)


def test_layout_dims(rep):
  assert rep.full_state_dim == 13 + 2 * N
  assert rep.rep_state_dim == 10 + 2 * N
  assert rep.prediction_dim == 6 + N
  assert rep.substep_coeff == pytest.approx(5 / 8)  # (decimation + 1) / (2 decimation)


def test_represent_reconstruct_roundtrip(rep):
  full = _full_state()
  back = rep.reconstruct_full_state(rep.aux_state(full), rep.represent(full))
  torch.testing.assert_close(back, full)


def test_projected_gravity_and_body_velocity(rep):
  full = _full_state(b=1)
  full[:, 3:7] = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
  r = rep.represent(full)
  torch.testing.assert_close(r[:, 1:4], torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64))
  # Yaw by 90 degrees: world x velocity appears as -y in the body frame.
  full[:, 3:7] = torch.tensor([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)], dtype=torch.float64)
  full[:, 7 + N : 10 + N] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
  r = rep.represent(full)
  torch.testing.assert_close(r[:, 4:7], torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float64))


def test_apply_prediction_zero_delta_integrates_twist(rep):
  full = _full_state(b=2)
  aux, r = rep.aux_state(full), rep.represent(full)
  next_aux, next_r = rep.apply_prediction(aux, r, torch.zeros(2, rep.prediction_dim, dtype=torch.float64))
  _, _, qj, v_w, _, vj = rep.split_full_state(full)
  torch.testing.assert_close(next_aux[:, :3], aux[:, :3] + v_w * DT)
  torch.testing.assert_close(next_r[:, 10:10 + N], qj + vj * DT)
  torch.testing.assert_close(next_r[:, 10 + N:], vj)
  torch.testing.assert_close(next_aux[:, 3:7].norm(dim=-1), torch.ones(2, dtype=torch.float64))
  # Derived channels stay consistent with the integrated pose.
  torch.testing.assert_close(next_r, rep.represent(rep.reconstruct_full_state(next_aux, next_r)))


def _reference_from_state(rep, full):
  """A reference frame equal to the robot's own tracked bodies."""
  pos, rot, lin, ang = rep.tracked_bodies(rep.aux_state(full), rep.represent(full))
  from mjlab.utils.lab_api.math import quat_from_matrix
  return ReferenceFrame(pos, quat_from_matrix(rot), lin, ang)


def test_reward_is_maximal_on_reference(rep):
  full = _full_state(b=2)
  full[:, 7:7 + N] = 0.0  # inside joint limits
  ref = _reference_from_state(rep, full)
  a = torch.zeros(2, N, dtype=torch.float64)
  r = rep.reward(rep.aux_state(full), rep.represent(full), a, a, ref)
  torch.testing.assert_close(r, torch.full((2,), DT * 5.0, dtype=torch.float64), atol=1e-5, rtol=0)


def test_reward_reanchors_body_terms_but_not_root_terms(rep):
  """A pure xy + yaw offset of the whole body keeps the body pos/ori terms maximal
  (BeyondMimic re-anchors them to the robot root) but lowers the global root terms."""
  full = _full_state(b=1)
  full[:, 7:7 + N] = 0.0
  full[:, 3:7] = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
  full[:, 7 + N:] = 0.0  # static, so velocity terms are unaffected by the yaw offset
  ref = _reference_from_state(rep, full)
  moved = full.clone()
  moved[:, 0:2] += torch.tensor([0.2, -0.1], dtype=torch.float64)
  yaw = quat_from_euler_xyz(*(torch.tensor([v], dtype=torch.float64) for v in (0.0, 0.0, 0.3)))
  moved[:, 3:7] = quat_mul(yaw, moved[:, 3:7])
  terms = rep.reward_terms(rep.aux_state(moved), rep.represent(moved), ref)
  assert terms["motion_body_pos"].item() == pytest.approx(1.0, abs=1e-6)
  assert terms["motion_body_ori"].item() == pytest.approx(1.0, abs=1e-5)
  assert terms["motion_global_root_pos"].item() < 0.9
  assert terms["motion_global_root_ori"].item() < 0.9


def test_reward_penalties(rep):
  full = _full_state(b=1)
  full[:, 7:7 + N] = 0.0
  full[:, 7] = 2.5  # 0.5 rad beyond the upper soft limit of joint 0
  ref = _reference_from_state(rep, full)
  a0 = torch.zeros(1, N, dtype=torch.float64)
  a1 = a0.clone()
  a1[:, 0] = 1.0
  r = rep.reward(rep.aux_state(full), rep.represent(full), a1, a0, ref)
  expected = DT * (5.0 - 0.1 * 1.0 - 2.0 * 0.5)
  assert r.item() == pytest.approx(expected, abs=1e-5)


def test_reward_is_differentiable(rep):
  full = _full_state(b=2)
  ref = _reference_from_state(rep, _full_state(b=2, seed=1))
  r_state = rep.represent(full).requires_grad_(True)
  a = torch.zeros(2, N, dtype=torch.float64, requires_grad=True)
  rep.reward(rep.aux_state(full), r_state, a, torch.zeros_like(a), ref).sum().backward()
  assert torch.isfinite(r_state.grad).all() and torch.isfinite(a.grad).all()


def test_soft_termination_matches_hard_threshold():
  root_quat = torch.tensor([[1.0, 0, 0, 0]] * 3)
  ref_quat = root_quat.clone()
  ref_pos = torch.zeros(3, 3)
  root_pos = torch.zeros(3, 3)
  root_pos[:, 2] = torch.tensor([0.0, ROOT_HEIGHT_THRESHOLD, 2 * ROOT_HEIGHT_THRESHOLD])
  p = soft_termination(root_pos, root_quat, ref_pos, ref_quat, ROOT_HEIGHT_THRESHOLD, ROOT_TILT_THRESHOLD)
  assert p[0] < 1e-6 and p[1] == pytest.approx(0.5) and p[2] > 1 - 1e-6
  hard = hard_termination(root_pos, root_quat, ref_pos, ref_quat, ROOT_HEIGHT_THRESHOLD, ROOT_TILT_THRESHOLD)
  assert hard.tolist() == [False, False, True]


def test_soft_termination_tilt_rule():
  """e_tilt = |gz_ref - gz_robot|; 90 degrees of pitch gives 1.0 > 0.8."""
  ref_quat = torch.tensor([[1.0, 0, 0, 0]] * 2)
  pitch = torch.tensor([0.3, math.pi / 2])
  root_quat = quat_from_euler_xyz(torch.zeros(2), pitch, torch.zeros(2))
  z = torch.zeros(2, 3)
  p = soft_termination(z, root_quat, z, ref_quat, ROOT_HEIGHT_THRESHOLD, ROOT_TILT_THRESHOLD)
  assert p[0] < 0.01 and p[1] > 0.99
  e_tilt_small = 1 - math.cos(0.3)
  assert hard_termination(z, root_quat, z, ref_quat, ROOT_HEIGHT_THRESHOLD, ROOT_TILT_THRESHOLD).tolist() == [
    e_tilt_small > ROOT_TILT_THRESHOLD, True]


def test_proprio_obs_layout_table_a1(rep):
  full = _full_state(b=2)
  r = rep.represent(full)
  bias = 0.01 * torch.ones(2, N, dtype=torch.float64)
  last_a = torch.randn(2, N, dtype=torch.float64)
  o = rep.proprio_obs(r, bias, last_a)
  _, _, qj, _, _, vj = rep.split_full_state(full)
  assert o.shape == (2, 3 * N + 6)
  torch.testing.assert_close(o[:, :N], qj + bias - rep.default_joint_pos)
  torch.testing.assert_close(o[:, N:2 * N], vj)
  torch.testing.assert_close(o[:, 2 * N:2 * N + 3], r[:, 7:10])  # base angular velocity (body frame)
  torch.testing.assert_close(o[:, 2 * N + 3:2 * N + 6], r[:, 1:4])  # projected gravity
  torch.testing.assert_close(o[:, 2 * N + 6:], last_a)


def test_sensor_noise_bounds(rep):
  o = torch.zeros(1000, 3 * N + 6, dtype=torch.float64)
  noisy = rep.add_sensor_noise(o)
  half = rep.sensor_noise_half_widths
  assert (noisy.abs() <= half + 1e-12).all()
  assert (noisy[:, -N:] == 0).all()  # previous action has no noise
  assert noisy[:, :N].abs().max() > 0.009  # joint_pos noise reaches ~0.01


def test_quat_integrate_uses_world_frame_angular_velocity():
  from mjlab.utils.lab_api.math import quat_apply

  from g1_supermimic.wm.representation import quat_integrate
  q = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([math.pi / 2]), torch.tensor([0.0]))
  q2 = quat_integrate(q, torch.tensor([[0.0, 0.0, 1.0]]), math.pi / 2)  # 90 degrees about world z
  torch.testing.assert_close(quat_apply(q2, torch.tensor([[0.0, 1.0, 0.0]])), torch.tensor([[-1.0, 0.0, 0.0]]),
                             atol=1e-5, rtol=0)


def test_apply_prediction_semi_implicit_joint_update(rep):
  full = _full_state(b=1)
  aux, r = rep.aux_state(full), rep.represent(full)
  pred = torch.zeros(1, rep.prediction_dim, dtype=torch.float64)
  pred[:, 6:] = 0.4
  _, next_r = rep.apply_prediction(aux, r, pred)
  _, _, qj, _, _, vj = rep.split_full_state(full)
  torch.testing.assert_close(next_r[:, 10 + N:], vj + 0.4)
  torch.testing.assert_close(next_r[:, 10:10 + N], qj + (vj + rep.substep_coeff * 0.4) * DT)


def test_velocity_terms_are_heading_aligned(rep):
  """With moving bodies, a pure xy + yaw offset of the robot keeps the velocity terms maximal
  (official mjlab_research terms rotate the reference velocities to the robot heading)."""
  full = _full_state(b=1)
  full[:, 7:7 + N] = 0.0
  full[:, 3:7] = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
  ref = _reference_from_state(rep, full)
  yaw = quat_from_euler_xyz(*(torch.tensor([v], dtype=torch.float64) for v in (0.0, 0.0, 0.7)))
  moved = full.clone()
  moved[:, 0:2] += 0.3
  moved[:, 3:7] = quat_mul(yaw, full[:, 3:7])
  # Rotate the world-frame root twist with the body so the motion is the same in the robot frame.
  from mjlab.utils.lab_api.math import quat_apply
  moved[:, 7 + N:10 + N] = quat_apply(yaw, full[:, 7 + N:10 + N])
  moved[:, 10 + N:13 + N] = quat_apply(yaw, full[:, 10 + N:13 + N])
  terms = rep.reward_terms(rep.aux_state(moved), rep.represent(moved), ref)
  assert terms["motion_body_lin_vel"].item() == pytest.approx(1.0, abs=1e-6)
  assert terms["motion_body_ang_vel"].item() == pytest.approx(1.0, abs=1e-6)
