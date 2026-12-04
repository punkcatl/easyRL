"""Task 3: the analytic heads reproduce the mjlab env's reward, termination and observation.

Each test writes a state into the simulator, calls ``sim.forward()`` and refreshes the
command's re-anchored targets, then evaluates mjlab's own managers on that state and
compares with the analytic head on the ``full_state`` observation. This checks the
formulas on one consistent state. (During a normal ``env.step`` mjlab evaluates rewards
on body kinematics that are one physics substep stale and on targets re-anchored to the
previous step's root; see the milestone report.)
"""

import pytest
import torch
from mjlab.tasks.tracking import mdp
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from g1_supermimic.wm.representation import build_representation, hard_termination, reference_frame
from g1_supermimic.wm.sim_context import SimContext

pytestmark = pytest.mark.sim


def _write_perturbed_state(env, frame: int, seed: int):
  """Put every env near reference frame ``frame``, with a random root/joint/velocity perturbation."""
  g = torch.Generator(device="cpu").manual_seed(seed)
  cmd = env.command_manager.get_term("motion")
  robot = env.scene["robot"]
  e = env.num_envs
  dev = env.device
  ids = torch.arange(e, device=dev)
  cmd.time_steps[:] = frame
  rnd = lambda *s, scale=1.0: (scale * torch.randn(*s, generator=g)).to(dev)
  root_pos = cmd.body_pos_w[:, 0] + rnd(e, 3, scale=0.05)
  dq = quat_from_euler_xyz(rnd(e, scale=0.1), rnd(e, scale=0.1), rnd(e, scale=0.4))
  root_quat = quat_mul(dq, cmd.body_quat_w[:, 0])
  root_lin = cmd.body_lin_vel_w[:, 0] + rnd(e, 3, scale=0.3)
  root_ang = cmd.body_ang_vel_w[:, 0] + rnd(e, 3, scale=0.3)
  q = cmd.joint_pos + rnd(e, cmd.joint_pos.shape[1], scale=0.15)
  q[:, 0] = robot.data.soft_joint_pos_limits[:, 0, 1] + 0.05  # exercise the joint-limit penalty
  qd = cmd.joint_vel + rnd(e, cmd.joint_pos.shape[1], scale=0.5)
  robot.write_joint_state_to_sim(q, qd, env_ids=ids)
  robot.write_root_state_to_sim(torch.cat([root_pos, root_quat, root_lin, root_ang], -1), env_ids=ids)
  env.sim.forward()
  cmd.update_relative_body_poses()
  am = env.action_manager
  am._prev_action[:] = rnd(e, am.total_action_dim, scale=0.3)
  am._action[:] = rnd(e, am.total_action_dim, scale=0.3)
  return cmd, robot


@pytest.fixture(scope="module")
def rep(sim_env):
  return build_representation(sim_env)


def test_joint_and_body_order_match_robot(sim_env, rep):
  robot = sim_env.scene["robot"]
  assert rep.fk.body_names == list(robot.body_names)
  cmd = sim_env.command_manager.get_term("motion")
  assert rep.tracked_body_names == tuple(cmd.cfg.body_names)


@pytest.mark.parametrize("frame,seed", [(10, 0), (60, 1), (100, 2)])
def test_reward_matches_env(sim_env, rep, frame, seed):
  cmd, _ = _write_perturbed_state(sim_env, frame, seed)
  env_reward = sim_env.reward_manager.compute(dt=sim_env.step_dt)
  full = sim_env.observation_manager.compute_group("full_state")
  am = sim_env.action_manager
  ref = reference_frame(cmd.motion, cmd.time_steps)
  ours = rep.reward(rep.aux_state(full), rep.represent(full), am.action, am.prev_action, ref)
  torch.testing.assert_close(ours, env_reward, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("frame,seed", [(20, 3), (80, 4)])
def test_reward_terms_match_env(sim_env, rep, frame, seed):
  cmd, _ = _write_perturbed_state(sim_env, frame, seed)
  full = sim_env.observation_manager.compute_group("full_state")
  ours = rep.reward_terms(rep.aux_state(full), rep.represent(full), reference_frame(cmd.motion, cmd.time_steps))
  for name, value in ours.items():
    term = sim_env.reward_manager.get_term_cfg(name)
    env_value = term.func(sim_env, **term.params)
    torch.testing.assert_close(value, env_value, atol=1e-5, rtol=1e-4, msg=name)


def test_termination_matches_env(sim_env, rep):
  cmd, robot = _write_perturbed_state(sim_env, 40, 5)
  # Push env 0 down by 0.3 m so it violates the height rule.
  st = robot.data.root_link_pose_w.clone()
  st[0, 2] -= 0.3
  robot.write_root_link_pose_to_sim(st)
  sim_env.sim.forward()
  full = sim_env.observation_manager.compute_group("full_state")
  ref = reference_frame(cmd.motion, cmd.time_steps)
  env_term = torch.stack([
    mdp.bad_anchor_pos_z_only(sim_env, "motion", 0.25),
    mdp.bad_anchor_ori(sim_env, sim_env.cfg.terminations["anchor_ori"].params["asset_cfg"], "motion", 0.8),
  ]).any(0)
  ours = hard_termination(full[:, :3], full[:, 3:7], ref.body_pos[:, 0], ref.body_quat[:, 0])
  assert ours.tolist() == env_term.tolist()
  assert ours[0]
  prob = rep.termination_prob(rep.aux_state(full), ref)
  assert ((prob > 0.5) == ours).all()


def test_proprio_obs_matches_env_terms(sim_env, rep):
  _write_perturbed_state(sim_env, 30, 6)
  sim_env.sim.sense()
  full = sim_env.observation_manager.compute_group("full_state")
  xi = SimContext.from_env(sim_env).read(sim_env)
  bias = SimContext.from_env(sim_env).denormalize(xi, "encoder_bias")
  env_obs = torch.cat([
    mdp.joint_pos_rel(sim_env, biased=True),
    mdp.joint_vel_rel(sim_env),
    mdp.builtin_sensor(sim_env, "robot/imu_ang_vel"),
    mdp.projected_gravity(sim_env),
    mdp.last_action(sim_env),
  ], dim=-1)
  ours = rep.proprio_obs(rep.represent(full), bias, sim_env.action_manager.action)
  torch.testing.assert_close(ours, env_obs, atol=1e-5, rtol=1e-4)


def test_actor_group_shape(sim_env, rep):
  obs = sim_env.observation_manager.compute_group("actor", update_history=False)
  assert obs.shape == (sim_env.num_envs, 10 * (3 * rep.num_joints + 6))
