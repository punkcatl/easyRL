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
def test_iterations_are_simulator_steps_and_resume(smoke, tmp_path):
  start_it, start_rounds = smoke.iteration, smoke.update_rounds
  smoke.learn(14)
  assert smoke.iteration == start_it + 14  # one iteration = one simulator step of all envs
  # Update rounds start once the buffer holds k + 1 rows; smoke UTD is 1 round per iteration.
  assert smoke.update_rounds - start_rounds >= 14 - 9
  assert smoke.lr_factor() == pytest.approx(cosine_lr_factor(smoke.iteration, 20, 0.03))
  logged = smoke.last_logged
  for key in ("Loss/state", "Policy/objective", "Policy/imagined_return", "Critic/loss", "Sim/reward_per_step",
              "Gap/approx_imagined_minus_sim_reward_per_step", "Gap/strict_reward_per_step",
              "Gap/strict_alive_fraction", "LR/factor", "Perf/update_rounds"):
    assert key in logged and math.isfinite(logged[key]), key
  assert list(smoke.log_dir.glob("events.out.tfevents.*"))  # TensorBoard file written
  path = smoke.save(tmp_path / "ckpt.pt")
  actor_w = [p.detach().clone() for p in smoke.actor.parameters()]
  it, rounds = smoke.iteration, smoke.update_rounds
  with torch.no_grad():
    for p in smoke.actor.parameters():
      p.add_(1.0)
  smoke.load(path)
  assert all(torch.equal(a, b) for a, b in zip(smoke.actor.parameters(), actor_w, strict=True))
  assert (smoke.iteration, smoke.update_rounds) == (it, rounds)
  smoke.learn(1)
  assert smoke.iteration == it + 1


@pytest.mark.sim
def test_strict_gap_marks_a_buffer_break(smoke):
  if not smoke._ready():
    smoke.learn(10)
  stats = smoke.strict_gap(horizon=4)
  last = (smoke.buffer._step - 1) % smoke.buffer.buffer_size
  assert smoke.buffer._storage["truncated"][:, last].all()
  for k in ("Gap/strict_reward_per_step", "Gap/strict_imagined_reward_per_step", "Gap/strict_sim_reward_per_step",
            "Gap/strict_alive_fraction"):
    assert math.isfinite(stats[k])
  if stats["Gap/strict_alive_fraction"] > 0:
    assert stats["Gap/strict_final_state_error"] >= 0


@pytest.mark.sim
def test_normalized_return_bookkeeping(smoke):
  smoke.reset()
  smoke._log = {}
  max_r = smoke.rep.max_step_reward()
  start = smoke._ep_start.clone()
  e = smoke.num_envs
  for _ in range(3):
    smoke._track_episodes(torch.full((e,), max_r), torch.zeros(e, dtype=torch.bool), torch.zeros(e, dtype=torch.bool))
  # env 0 falls on the 4th step with full reward each step; env 1 is truncated.
  smoke._track_episodes(torch.full((e,), max_r), torch.tensor([True, False]), torch.tensor([False, True]))
  s, n = smoke._log["Sim/normalized_return"]
  assert n == 2
  possible0 = min(int(smoke.motion.clip_end(start[:1]) - start[0]), smoke.env.max_episode_length)
  expected = 4 / possible0 + 1.0  # a fall is scored against the steps it could have tracked
  assert s == pytest.approx(expected, rel=1e-5)


@pytest.mark.sim
def test_nonfinite_update_stops_with_checkpoint(smoke, monkeypatch):
  from g1_supermimic.runner.runner import NonFiniteError
  if not smoke._ready():
    smoke.learn(10)
  monkeypatch.setattr(smoke.wm_learner, "update", lambda buf: {"Loss/state": float("nan")})
  with pytest.raises(NonFiniteError):
    smoke.update_round()
  assert list(smoke.log_dir.glob("nonfinite_*.pt"))


@pytest.mark.sim
def test_deterministic_evaluation_runs(smoke, synthetic_clips, tmp_path):
  from g1_supermimic.scripts.evaluate import evaluate
  path = smoke.save(tmp_path / "eval.pt")
  res = evaluate(str(path), str(synthetic_clips[0]), starts=2, video=None, video_seconds=0, device="cpu")
  assert 0 <= res["fraction_tracked_to_end"] <= 1
  assert len(res["per_start"]) == 2 and res["per_start"][0]["start_frame"] == 0
  assert all(r["steps"] <= r["possible"] for r in res["per_start"])
  assert set(res["mean_tracking_errors"]) >= {"error_body_pos", "error_joint_pos"}


@pytest.fixture(scope="module")
def smoke_rep_state(synthetic_clips, tmp_path_factory):
  """The official actor observation: noise-free ŝ, history 1."""
  import dataclasses

  from mjlab.envs import ManagerBasedRlEnv

  from conftest import TEST_DEVICE
  from g1_supermimic.runner.runner import SuperMimicRunner
  from g1_supermimic.scripts.train import smoke_cfg
  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg([str(p) for p in synthetic_clips[:2]], num_envs=2),
                          device=TEST_DEVICE)
  cfg = dataclasses.replace(smoke_cfg(2), actor_obs="rep_state", history_length=1)
  runner = SuperMimicRunner(env, cfg, tmp_path_factory.mktemp("rep_state"))
  yield runner
  env.close()


@pytest.mark.sim
def test_rep_state_actor_observation(smoke_rep_state, synthetic_clips, tmp_path):
  r = smoke_rep_state
  assert r.frame_dim == r.rep.rep_state_dim and r.actor.frame_dim == r.rep.rep_state_dim
  r.reset()
  full = r._obs["full_state"]
  # The actor sees the exact (noise-free) WM state, one frame.
  assert r._ring.shape == (r.num_envs, 1, r.rep.rep_state_dim)
  torch.testing.assert_close(r._ring[:, -1], r.rep.represent(full))
  r.learn(12)  # warm-up + update rounds + imagination with rep_state frames
  assert r.update_rounds > 0
  assert math.isfinite(r.update_round()["Policy/objective"])
  imag = r.imagination
  assert imag.history.shape[1:] == (1, r.rep.rep_state_dim)
  torch.testing.assert_close(imag.history[:, -1], imag.rep_state.detach())
  # Snapshots carry the setting so evaluation rebuilds the same actor.
  snap = r.policy_snapshot()
  assert snap["actor_cfg"]["actor_obs"] == "rep_state" and snap["actor_cfg"]["history_length"] == 1
  path = tmp_path / "snap.pt"
  torch.save({**snap, "iteration": r.iteration, "wall_seconds": 0.0, "score": None}, path)
  from g1_supermimic.scripts.evaluate import evaluate
  res = evaluate(str(path), str(synthetic_clips[0]), starts=2, video=None, video_seconds=0, device="cpu")
  assert len(res["per_start"]) == 2


def test_train_cli_rep_state_sets_history_one():
  import subprocess
  import sys
  out = subprocess.run([sys.executable, "-c",
                        "import g1_supermimic.scripts.train as t, inspect; src = inspect.getsource(t.main); "
                        "assert 'actor_obs=\"rep_state\", history_length=1' in src; print('ok')"],
                       capture_output=True, text=True)
  assert "ok" in out.stdout, out.stderr[-500:]
