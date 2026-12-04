"""Milestone 3, Task 7: the Algorithm A.1 loop, its schedule, and a 2-iteration CPU smoke run."""

import math

import pytest
import torch

from g1_supermimic.runner.runner import cosine_lr_factor, split_wm_goal, updates_per_env_step
from g1_supermimic.task.observations import NUM_GOAL_FRAMES, goal_vectors
from g1_supermimic.wm.wm_learner import WorldModelLearnerCfg


def test_paper_sizes_give_utd_0_4():
  assert updates_per_env_step(4096, 16.0, WorldModelLearnerCfg()) == pytest.approx(0.4)


def test_cosine_schedule_table_a5():
  assert cosine_lr_factor(0, 250_000, 0.03) == pytest.approx(1.0)
  assert cosine_lr_factor(125_000, 250_000, 0.03) == pytest.approx(0.03 + 0.97 * 0.5)
  assert cosine_lr_factor(250_000, 250_000, 0.03) == pytest.approx(0.03)
  assert cosine_lr_factor(320_000, 250_000, 0.03) == pytest.approx(0.03)


def test_split_wm_goal_drops_rel_pos():
  n = 29
  content, pos, ori = (torch.full((2, NUM_GOAL_FRAMES * w), float(i)) for i, w in enumerate((2 * n, 3, 6)))
  actor = split_wm_goal(torch.cat([content, pos, ori], -1), n)
  assert torch.equal(actor, torch.cat([content, ori], -1))


@pytest.fixture(scope="module")
def smoke(synthetic_clips, tmp_path_factory):
  from mjlab.envs import ManagerBasedRlEnv

  from g1_supermimic.runner.runner import SuperMimicRunner
  from g1_supermimic.scripts.train import smoke_cfg
  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  from conftest import TEST_DEVICE as device
  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg([str(p) for p in synthetic_clips[:2]], num_envs=2), device=device)
  runner = SuperMimicRunner(env, smoke_cfg(2), tmp_path_factory.mktemp("run"))
  yield runner
  env.close()


@pytest.mark.sim
def test_env_goal_group_equals_goal_vectors(smoke):
  env = smoke.env
  smoke.reset()
  obs = env.observation_manager.compute_group("goal")
  full = env.observation_manager.compute_group("full_state")
  wm_goal, actor_goal = goal_vectors(smoke.motion, smoke.cmd.time_steps, full[:, :3], full[:, 3:7])
  torch.testing.assert_close(obs, wm_goal, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(split_wm_goal(obs, smoke.rep.num_joints), actor_goal, atol=1e-5, rtol=1e-5)


@pytest.mark.sim
def test_collect_stores_executed_noisy_action_and_shifts_ring(smoke):
  smoke.reset()
  ring0 = smoke._ring.clone()
  smoke.collect_step()
  row = smoke.buffer._storage[:, (smoke.buffer._step - 1) % smoke.buffer.buffer_size]
  done = row["terminated"] | row["truncated"]
  live = ~done
  # The env applied exactly the stored (noisy) action; on reset mjlab zeroes it.
  torch.testing.assert_close(row["action"][live], smoke.env.action_manager.action[live])
  torch.testing.assert_close(smoke._ring[live, :-1], ring0[live, 1:])
  assert smoke.cmd.cfg.sampling_mode == "return" and smoke.cmd.return_sampler is smoke.sampler


@pytest.mark.sim
def test_two_iteration_smoke_and_resume(smoke, tmp_path):
  smoke.learn(2)
  assert smoke.iteration == 2
  logged = smoke.last_logged
  for key in ("Loss/state", "Policy/objective", "Policy/imagined_return", "Critic/loss", "Sim/reward_per_step",
              "Gap/imagined_minus_sim_reward_per_step", "LR/factor"):
    assert key in logged and math.isfinite(logged[key]), key
  assert list(smoke.log_dir.glob("events.out.tfevents.*"))  # TensorBoard file written
  path = smoke.save(tmp_path / "ckpt.pt")
  actor_w = [p.detach().clone() for p in smoke.actor.parameters()]
  with torch.no_grad():
    for p in smoke.actor.parameters():
      p.add_(1.0)
  smoke.load(path)
  assert all(torch.equal(a, b) for a, b in zip(smoke.actor.parameters(), actor_w, strict=True))
  assert smoke.iteration == 2
  smoke.learn(1)
  assert smoke.iteration == 3
