"""Milestone 6: PPO-Sim baseline, wall-clock checkpoints and per-clip evaluation."""

import math

import pytest
import torch

from g1_supermimic.baselines.ppo_sim import gae


def test_gae_hand_example():
  r = torch.tensor([[1.0], [1.0]])
  v = torch.tensor([[0.5], [0.5]])
  d = torch.tensor([[0.0], [1.0]])  # episode ends after the second step
  ret, adv = gae(r, v, d, last_value=torch.tensor([9.0]), gamma=0.9, lam=1.0)
  torch.testing.assert_close(ret, torch.tensor([[1.9], [1.0]]))
  torch.testing.assert_close(adv, ret - v)


@pytest.fixture(scope="module")
def ppo(synthetic_clips, tmp_path_factory):
  from mjlab.envs import ManagerBasedRlEnv

  from conftest import TEST_DEVICE
  from g1_supermimic.baselines.ppo_sim import PPOSimRunner
  from g1_supermimic.scripts.train_ppo import smoke_cfg
  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg([str(p) for p in synthetic_clips[:2]], num_envs=2),
                          device=TEST_DEVICE)
  runner = PPOSimRunner(env, smoke_cfg(), tmp_path_factory.mktemp("ppo"))
  yield runner
  env.close()


@pytest.mark.sim
def test_one_ppo_iteration_end_to_end(ppo):
  before = [p.detach().clone() for p in ppo.actor.parameters()]
  ppo.learn(1)
  assert ppo.iteration == 1 and ppo.sim_steps == ppo.cfg.num_steps_per_env
  for k in ("PPO/surrogate", "PPO/value_loss", "PPO/entropy", "PPO/kl", "PPO/learning_rate", "Sim/reward_per_step"):
    assert k in ppo.last_logged and math.isfinite(ppo.last_logged[k]), k
  assert any(not torch.equal(a, b) for a, b in zip(ppo.actor.parameters(), before, strict=True))
  assert ppo.cmd.return_sampler is ppo.sampler  # same return-based resets as SuperMimic


@pytest.mark.sim
def test_networks_match_supermimic(ppo):
  from g1_supermimic.policy.networks import Critic, MotionTrackingActor
  sm_actor = MotionTrackingActor(ppo.actor_goal_dim, ppo.frame_dim, ppo.num_actions, ppo.cfg.history_length,
                                 ppo.cfg.latent_dim, ppo.cfg.actor_hidden)
  ours = {k: v.shape for k, v in ppo.actor.mean_net.state_dict().items()}
  assert ours == {k: v.shape for k, v in sm_actor.state_dict().items()}
  assert ppo.actor.std.shape == (ppo.num_actions,)
  assert torch.allclose(ppo.actor.std, torch.full((ppo.num_actions,), ppo.cfg.init_std), atol=0.05)  # init 1.0
  sm_critic = Critic(ppo.critic_input_dim, ppo.cfg.critic_hidden)
  assert {k: v.shape for k, v in ppo.critic.net.state_dict().items()} == {
    k: v.shape for k, v in sm_critic.state_dict().items()}


@pytest.mark.sim
def test_wall_clock_checkpoints_keep_latest_and_best(ppo, synthetic_clips):
  ppo.save_every_seconds = 1e-6
  ppo.keep = 2
  for i, score in enumerate([0.1, 0.5, 0.2, 0.3]):
    ppo._last_ckpt_wall = -1.0
    ppo.maybe_checkpoint(100 + i, score)
  ckpts = sorted(p.name for p in ppo.log_dir.glob("ckpt_*.pt"))
  assert ckpts == ["ckpt_102.pt", "ckpt_103.pt"]
  assert (ppo.log_dir / "best.pt").exists() and ppo._best_return == 0.5
  snaps = sorted(ppo.log_dir.glob("policy_*.pt"))
  assert len(snaps) == 4
  # The policy snapshot evaluates per clip, with the deterministic Gaussian mean.
  from g1_supermimic.scripts.evaluate import evaluate
  res = evaluate(str(snaps[-1]), [str(p) for p in synthetic_clips[:2]], starts=0, video=None, video_seconds=0,
                 device="cpu", per_clip=True)
  assert res["kind"] == "ppo" and [p["clip"] for p in res["per_start"]] == ["clip0", "clip1"]
  assert [p["start_frame"] for p in res["per_start"]] == [0, 40]
  assert all(p["possible"] == n for p, n in zip(res["per_start"], (40, 55), strict=True))
  ppo.save_every_seconds = 0.0


@pytest.mark.sim
def test_reward_log_excludes_timeout_bootstrap(ppo, monkeypatch):
  """Sim/reward_per_step is the raw reward; the γ·V time-out bootstrap only enters the PPO targets."""
  if ppo._obs is None:
    ppo.reset()
  e, dt = ppo.num_envs, ppo.env.step_dt

  def fake_step(action):
    t = torch.ones(e, dtype=torch.bool, device=ppo.device)
    f = torch.zeros(e, dtype=torch.bool, device=ppo.device)
    return torch.full((e,), 0.01, device=ppo.device), f, t, f  # every step is a time-out

  monkeypatch.setattr(ppo, "_sim_step", fake_step)
  monkeypatch.setattr(ppo.critic, "forward", lambda x: torch.full((x.shape[0],), 10.0, device=x.device))
  ppo._log = {}
  batch = ppo.rollout()
  s, n = ppo._log["Sim/reward_per_step"]
  assert s / n == pytest.approx(0.01 / dt)
  torch.testing.assert_close(batch["reward"], torch.full_like(batch["reward"], 0.01 + ppo.cfg.gamma * 10.0))


def test_lr_floor_is_configurable():
  from g1_supermimic.baselines.ppo_sim import PPOSimCfg
  assert PPOSimCfg().lr_min == 1e-5  # BeyondMimic / rsl-rl default
  assert PPOSimCfg(lr_min=1e-4).lr_min == 1e-4
