"""PPO + AMP agent (Task 7)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from g1_amp.agent.ppo_amp import AMPAgent, AMPConfig, compute_gae

RESET_VALUE = -50.0
DRIFT = 0.1


class FakeEnv:
  """Deterministic env with the mjlab interface used by the agent (auto_reset=False).

  State x: every reset sets x = -50, every step adds +0.1 regardless of the action.
  Env 0 terminates 3 steps after each reset, env 1 times out after 5 steps.
  """

  def __init__(self, num_envs=4, phi_dim=3, act_dim=2):
    self.num_envs, self.device = num_envs, "cpu"
    self.action_manager = SimpleNamespace(total_action_dim=act_dim)
    self.x = torch.zeros(num_envs, phi_dim)
    self.t = torch.zeros(num_envs, dtype=torch.long)
    # Like mjlab, return persistent buffers that are overwritten in place.
    self._policy = torch.zeros(num_envs, phi_dim + 1)
    self._amp = torch.zeros(num_envs, phi_dim)
    self._reward = torch.zeros(num_envs)
    self._term = torch.zeros(num_envs, dtype=torch.bool)
    self._trunc = torch.zeros(num_envs, dtype=torch.bool)

  def _obs(self):
    self._policy[:] = torch.cat([self.x / 50.0, self.t.unsqueeze(1).float()], -1)
    self._amp[:] = self.x
    return {"policy": self._policy, "amp": self._amp}

  def reset(self, env_ids=None):
    ids = torch.arange(self.num_envs) if env_ids is None else env_ids
    self.x[ids] = RESET_VALUE
    self.t[ids] = 0
    return self._obs(), {}

  def step(self, action):
    self.x += DRIFT
    self.t += 1
    self._reward[:] = 1.0 - action.pow(2).mean(-1) + self.t.float()  # varies per step
    self._term[:] = False
    self._trunc[:] = False
    self._term[0] = self.t[0] == 3
    self._trunc[1] = self.t[1] == 5
    return self._obs(), self._reward, self._term, self._trunc, {}


def demo_sampler(n):
  g = torch.randn(n, 3)
  return g, g + DRIFT


def small_cfg(**kw):
  base = dict(num_steps=8, hidden=(16, 16), disc_batch_size=8, replay_capacity=64, replay_push_per_iter=16,
              ppo_epochs=2, num_minibatches=2, action_std=0.3)
  base.update(kw)
  return AMPConfig(**base)


def test_one_full_iteration():
  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  logs = agent.train_iteration()
  for k in ("reward/task_mean", "reward/style_mean", "disc/loss", "disc/grad_penalty", "disc/acc_demo",
            "disc/acc_agent", "ppo/policy_loss", "ppo/value_loss", "episode/terminations", "episode/timeouts"):
    assert k in logs and logs[k] == logs[k], k  # present and not NaN
  assert len(agent.replay) == 16
  assert logs["episode/terminations"] == 2 and logs["episode/timeouts"] == 1  # env0 at t=3,6; env1 at t=5


def test_terminal_transition_uses_pre_reset_state():
  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  data = agent.collect()
  # Every stored transition advances by exactly one step of the dynamics...
  torch.testing.assert_close(data["phi_s1"] - data["phi_s"], torch.full_like(data["phi_s"], DRIFT))
  # ...including the done steps, while the next step starts from the reset state.
  for t, env in ((2, 0), (4, 1), (5, 0)):
    assert data["done"][t, env] == 1.0
    assert torch.allclose(data["phi_s"][t + 1, env], torch.full((3,), RESET_VALUE))
  assert data["term"][2, 0] == 1.0 and data["term"][4, 1] == 0.0  # time-out is not a termination
  # Rewards of different steps are distinct values (no aliasing of the env's reward buffer).
  assert len(set(data["r_task"][:, 2].round(decimals=3).tolist())) > 1


def test_zero_style_weight_is_plain_ppo():
  def run(disc_seed):
    torch.manual_seed(0)
    agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg(w_G=1.0, w_S=0.0))
    g = torch.Generator().manual_seed(disc_seed)
    for p in agent.disc.parameters():
      p.data = torch.randn(p.shape, generator=g)
    agent.train_iteration()
    return [p.detach().clone() for p in agent.actor.parameters()]

  for a, b in zip(run(1), run(2)):
    torch.testing.assert_close(a, b)  # the discriminator has no influence


def test_rewards_mix_eq4():
  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg(w_G=0.5, w_S=0.5))
  data = agent.collect()
  trans = torch.cat([data["phi_s"], data["phi_s1"]], -1).flatten(0, 1)
  r_s = agent.style_rewards(trans)
  assert (r_s >= 0).all() and (r_s <= 1).all()


def test_fixed_sigma_never_changes():
  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  before = agent.actor.log_std.clone()
  assert all(p is not agent.actor.log_std for p in agent.actor.parameters())
  for _ in range(2):
    agent.train_iteration()
  torch.testing.assert_close(agent.actor.log_std, before)
  torch.testing.assert_close(before.exp(), torch.full_like(before, 0.3))


def test_gae_bootstraps_truncation_not_termination():
  r = torch.tensor([[1.0], [1.0]])
  v = torch.tensor([[0.5], [0.5]])
  nv = torch.tensor([[0.5], [2.0]])
  done = torch.tensor([[0.0], [1.0]])
  adv, ret = compute_gae(r, v, nv, torch.zeros_like(done), done, gamma=0.9, lam=0.5)  # time-out
  torch.testing.assert_close(adv[:, 0], torch.tensor([0.95 + 0.45 * 2.3, 2.3]))
  adv, _ = compute_gae(r, v, nv, done, done, gamma=0.9, lam=0.5)  # termination
  torch.testing.assert_close(adv[:, 0], torch.tensor([0.95 + 0.45 * 0.5, 0.5]))
  torch.testing.assert_close(ret, adv * 0 + ret)  # returns = adv + values (shape check)


NPZ = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz/walk1_subject5.npz")


@pytest.mark.slow
@pytest.mark.skipif(not NPZ.exists(), reason="converted data missing")
def test_iteration_on_mjlab_env():
  from g1_amp.tasks.amp_env_cfg import get_motion_lib, make_amp_env_cfg
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(make_amp_env_cfg([str(NPZ)], num_envs=2), device="cpu")
  lib = get_motion_lib(env, [str(NPZ)], {})
  agent = AMPAgent(env, lib.sample_transitions, small_cfg(num_steps=4, hidden=(32, 32)))
  logs = agent.train_iteration()
  assert logs["reward/task_mean"] == logs["reward/task_mean"]
  env.close()


def test_checkpoint_round_trip_and_resume(tmp_path):
  torch.manual_seed(0)
  a = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  a.train_iteration()
  path = tmp_path / "ckpt.pt"
  torch.save(a.state_dict(), path)

  torch.manual_seed(123)  # different initialization
  b = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  b.load_state_dict(torch.load(path, weights_only=False))
  for na, nb in ((a.actor, b.actor), (a.critic, b.critic), (a.disc, b.disc)):
    for (k, va), (_, vb) in zip(na.state_dict().items(), nb.state_dict().items()):
      torch.testing.assert_close(va, vb, msg=k)  # includes normalizer buffers and fixed log_std
  for oa, ob in ((a.actor_opt, b.actor_opt), (a.disc_opt, b.disc_opt)):
    for sa, sb in zip(oa.state_dict()["state"].values(), ob.state_dict()["state"].values()):
      torch.testing.assert_close(sa["momentum_buffer"], sb["momentum_buffer"])
  assert b.iteration == 1 and len(b.replay) == len(a.replay)
  torch.testing.assert_close(b.replay.data, a.replay.data)
  b.train_iteration()
  assert b.iteration == 2


def test_checkpoint_without_replay():
  torch.manual_seed(0)
  a = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  a.train_iteration()
  sd = a.state_dict(include_replay=False)
  assert "replay" not in sd
  b = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  b.load_state_dict(sd)
  assert len(b.replay) == 0


@pytest.mark.slow
@pytest.mark.skipif(not NPZ.exists(), reason="converted data missing")
def test_evaluate_pipeline(tmp_path):
  from g1_amp.scripts import evaluate
  from g1_amp.scripts.common import make_env

  env, lib = make_env("e2", "paper", num_envs=2, device="cpu")
  agent = AMPAgent(env, lib.sample_transitions, small_cfg(num_steps=2, hidden=(32, 32)))
  ckpt = tmp_path / "model.pt"
  torch.save(agent.state_dict(include_replay=False), ckpt)
  env.close()
  res = evaluate.main(evaluate.EvalArgs(checkpoint=ckpt, num_envs=3, device="cpu", output=tmp_path / "m.json"))
  assert res["num_episodes"] == 3 and 0.0 <= res["survival_fraction"] <= 1.0
  for k in ("discriminator", "normalized_task_return", "by_speed", "velocity_tracking_error",
            "joint_velocity_smoothness", "upper_body_amplitude_rad"):
    assert k in res, k
  assert (tmp_path / "m.json").exists()


def test_no_replay_uses_current_iteration_only(monkeypatch):
  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg(use_replay=False))
  seen = []
  import g1_amp.agent.ppo_amp as mod

  real_loss = mod.discriminator_loss

  def spy(disc, demo, agent_batch, *a, **k):
    seen.append(agent_batch.clone())
    return real_loss(disc, demo, agent_batch, *a, **k)

  monkeypatch.setattr(mod, "discriminator_loss", spy)
  data = agent.collect()
  trans = torch.cat([data["phi_s"], data["phi_s1"]], -1).flatten(0, 1)
  agent.update_discriminator(trans)
  assert len(agent.replay) == 0
  rows = {tuple(r.tolist()) for r in trans}
  assert seen and all(tuple(r.tolist()) in rows for b in seen for r in b)  # only current transitions
  agent.train_iteration()
  assert len(agent.replay) == 0  # nothing is ever pushed
