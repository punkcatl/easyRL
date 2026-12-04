"""Task 2: the tracking task matches paper Appendix A (Tables A.1-A.3). Config-level, no sim."""

import pytest
import torch

from g1_supermimic.task.observations import term_major_to_frames
from g1_supermimic.task.tracking_cfg import (
  ACTOR_HISTORY_LENGTH,
  ACTOR_OBS_NOISE,
  TRACKING_REWARD_TERMS,
  supermimic_tracking_env_cfg,
)


@pytest.fixture(scope="module")
def cfg():
  return supermimic_tracking_env_cfg("/nonexistent/motion.npz", num_envs=4)


def test_reward_terms_table_a2(cfg):
  expected = {
    "motion_body_pos": (1.0, 0.3),
    "motion_body_ori": (1.0, 0.4),
    "motion_body_lin_vel": (1.0, 1.0),
    "motion_body_ang_vel": (1.0, 3.14),
    "motion_global_root_pos": (0.5, 0.3),
    "motion_global_root_ori": (0.5, 0.4),
  }
  assert TRACKING_REWARD_TERMS == expected
  for name, (w, std) in expected.items():
    assert cfg.rewards[name].weight == w
    assert cfg.rewards[name].params["std"] == std
  assert cfg.rewards["action_rate_l2"].weight == -0.1
  assert cfg.rewards["joint_limit"].weight == -2.0  # lowered from BeyondMimic's -10
  assert "self_collisions" not in cfg.rewards  # removed (paper Appendix A)
  assert set(cfg.rewards) == set(expected) | {"action_rate_l2", "joint_limit"}
  from g1_supermimic.task import rewards as sm
  assert cfg.rewards["motion_body_lin_vel"].func is sm.motion_relative_body_linear_velocity_error_exp
  assert cfg.rewards["motion_body_ang_vel"].func is sm.motion_relative_body_angular_velocity_error_exp


def test_terminations_appendix_a(cfg):
  assert set(cfg.terminations) == {"time_out", "motion_end", "anchor_pos", "anchor_ori"}  # no EE term
  assert cfg.terminations["motion_end"].time_out  # clip end is a truncation, not a failure
  assert cfg.terminations["anchor_pos"].params["threshold"] == 0.25
  assert cfg.terminations["anchor_ori"].params["threshold"] == 0.8
  # The root body that the root terms and terminations refer to is the pelvis.
  assert cfg.commands["motion"].anchor_body_name == "pelvis"
  assert cfg.commands["motion"].body_names[0] == "pelvis"


def test_domain_randomization_table_a3(cfg):
  assert set(cfg.events) == {"foot_friction", "base_com", "encoder_bias"}  # no pushes
  assert cfg.events["foot_friction"].params["ranges"] == (0.3, 1.2)
  assert cfg.events["encoder_bias"].params["bias_range"] == (-0.01, 0.01)
  com = cfg.events["base_com"].params
  assert com["asset_cfg"].body_names == ("torso_link",)
  assert com["ranges"] == {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}


def test_actor_observation_table_a1(cfg):
  actor = cfg.observations["actor"]
  assert list(actor.terms) == ["joint_pos", "joint_vel", "base_ang_vel", "projected_gravity", "actions"]
  assert actor.history_length == ACTOR_HISTORY_LENGTH == 10
  assert actor.enable_corruption
  assert ACTOR_OBS_NOISE == {
    "joint_pos": 0.01, "joint_vel": 0.5, "base_ang_vel": 0.2, "projected_gravity": 0.05, "actions": 0.0,
  }
  for name, half in ACTOR_OBS_NOISE.items():
    noise = actor.terms[name].noise
    if half == 0.0:
      assert noise is None
    else:
      assert (noise.n_min, noise.n_max) == (-half, half)
  assert actor.terms["joint_pos"].params["biased"] is True  # calibration offset is observed


def test_goal_and_full_state_groups(cfg):
  assert list(cfg.observations["goal"].terms) == ["command", "motion_anchor_pos_b", "motion_anchor_ori_b"]
  assert list(cfg.observations["full_state"].terms) == [
    "root_pos", "root_quat", "joint_pos", "root_lin_vel", "root_ang_vel", "joint_vel",
  ]
  assert not cfg.observations["full_state"].enable_corruption


def test_term_major_to_frames():
  # Two terms of widths 2 and 1, history 3: [a_t0 a_t1 a_t2 | b_t0 b_t1 b_t2].
  a = torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.float32)  # (1, 3, 2)
  b = torch.tensor([[[7], [8], [9]]], dtype=torch.float32)
  flat = torch.cat([a.flatten(1), b.flatten(1)], dim=-1)
  frames = term_major_to_frames(flat, [2, 1], 3)
  assert frames.shape == (1, 3, 3)
  assert torch.equal(frames, torch.cat([a, b], dim=-1))


def test_contact_capacity_for_fallen_robots(cfg):
  assert cfg.sim.nconmax >= 128 and cfg.sim.njmax >= 512
