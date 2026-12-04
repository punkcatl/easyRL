"""AMP mjlab environment (Task 6). Runs mujoco-warp on the CPU (slow marker)."""

import math
from pathlib import Path

import pytest
import torch

NPZ = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz/walk1_subject5.npz")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not NPZ.exists(), reason="converted data missing")]


@pytest.fixture(scope="module")
def env():
  from g1_amp.tasks.amp_env_cfg import make_amp_env_cfg
  from mjlab.envs import ManagerBasedRlEnv

  e = ManagerBasedRlEnv(make_amp_env_cfg([str(NPZ)], num_envs=3, task="heading"), device="cpu")
  yield e
  e.close()


def test_observation_groups(env):
  obs, _ = env.reset()
  assert obs["policy"].shape == (3, 447 + 3)
  assert obs["amp"].shape == (3, 82)
  assert env.action_manager.total_action_dim == 29
  assert env.cfg.auto_reset is False and env.cfg.scale_rewards_by_dt is False
  assert env.max_episode_length == 500  # 10 s at 50 Hz


def test_rsi_puts_robot_on_a_motion_frame(env):
  from g1_amp.tasks.amp_env_cfg import get_motion_lib

  obs, _ = env.reset()
  lib = get_motion_lib(env, [str(NPZ)], {})
  dist = torch.cdist(obs["amp"], lib.features, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1).values
  assert (dist < 1e-3).all(), dist  # Phi right after reset equals some reference frame


def test_rsi_then_one_step_does_not_terminate(env):
  env.reset()
  _, _, term, trunc, _ = env.step(torch.zeros(3, 29))
  assert not term.any() and not trunc.any()


def test_heading_reward_is_one_when_com_velocity_matches(env):
  from g1_amp.tasks.heading import com_velocity_w, heading_reward

  env.reset()
  cmd = env.command_manager.get_term("heading")
  v = com_velocity_w(env.scene["robot"])[:, :2]
  cmd.target_yaw[:] = torch.atan2(v[:, 1], v[:, 0])
  cmd.target_speed[:] = v.norm(dim=-1)
  torch.testing.assert_close(heading_reward(env), torch.ones(3), atol=1e-5, rtol=0)
  cmd.target_speed[:] += 2.0
  torch.testing.assert_close(heading_reward(env), torch.full((3,), math.exp(-1.0)), atol=1e-5, rtol=0)


def test_goal_observation_is_local_direction(env):
  env.reset()
  cmd = env.command_manager.get_term("heading")
  g = env.command_manager.get_command("heading")
  torch.testing.assert_close(g[:, :2].norm(dim=-1), torch.ones(3), atol=1e-5, rtol=0)
  torch.testing.assert_close(g[:, 2], cmd.target_speed)


def test_lying_on_the_ground_terminates(env):
  env.reset()
  robot = env.scene["robot"]
  root = robot.data.default_root_state.clone()
  root[:, 2] = 0.12  # pelvis at ground level
  root[:, 3:7] = torch.tensor([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])  # pitched 90°
  root[:, :2] += env.scene.env_origins[:, :2]
  robot.write_root_state_to_sim(root)
  robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros(3, 29))
  _, _, term, _, _ = env.step(torch.zeros(3, 29))
  assert term.all()


def test_mimickit_scale_uses_hard_joint_limits():
  """1.4 * max(|low|, |high|) from the model's XML ranges (not mjlab's 0.9 soft limits)."""
  import mujoco

  from g1_amp.robots import JOINT_NAMES, get_g1_amp_robot_cfg
  from g1_amp.robots.g1_cfg import joint_hard_ranges, mimickit_action_scale
  from mjlab.entity import Entity

  model = Entity(get_g1_amp_robot_cfg()).spec.compile()
  ranges, scale = joint_hard_ranges(), mimickit_action_scale()
  assert set(scale) == set(JOINT_NAMES)
  for n in JOINT_NAMES:
    lo, hi = model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
    assert ranges[n] == pytest.approx((lo, hi))
    assert scale[n] == pytest.approx(1.4 * max(abs(lo), abs(hi)))
  assert scale["left_knee_joint"] == pytest.approx(1.4 * 2.8798, abs=1e-3)  # hard limit 2.88 rad


def test_mimickit_action_targets_and_noise_in_rad(env):
  """Zero-centered targets q = a * 1.4 * max|limit|; sigma = 0.05 maps to 0.05 * that in rad."""
  from g1_amp.robots.g1_cfg import mimickit_action_scale

  assert env.cfg.actions["joint_pos"].use_default_offset is False
  term = env.action_manager.get_term("joint_pos")
  expected = torch.tensor([mimickit_action_scale()[n] for n in term.target_names])
  term.process_actions(torch.zeros(3, 29))
  torch.testing.assert_close(term._processed_actions, torch.zeros(3, 29))  # no default-pose offset
  term.process_actions(torch.ones(3, 29))
  torch.testing.assert_close(term._processed_actions, expected.expand(3, 29))  # a = 1 -> 1.4 * max|limit|
  term.process_actions(-torch.ones(3, 29))
  torch.testing.assert_close(term._processed_actions, -expected.expand(3, 29))
  noise = torch.randn(20000, 29) * 0.05  # fixed sigma in normalized action space
  term_scale = term._scale[0]
  torch.testing.assert_close((noise * term_scale).std(0), 0.05 * expected, rtol=0.03, atol=0)


def test_mjlab_action_param_keeps_default_offset():
  from g1_amp.tasks.amp_env_cfg import make_amp_env_cfg

  cfg = make_amp_env_cfg([str(NPZ)], num_envs=1, action_param="mjlab")
  assert cfg.actions["joint_pos"].use_default_offset is True
  cfg = make_amp_env_cfg([str(NPZ)], num_envs=1)
  assert cfg.actions["joint_pos"].use_default_offset is False  # default is MimicKit's parameterization
