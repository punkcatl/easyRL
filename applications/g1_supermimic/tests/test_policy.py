"""Milestone 3, Task 6: networks, imagination, Eq. 2 actor objective and Eq. 3 critic."""

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from g1_supermimic.policy.imagination import Imagination, advance_reference, noisy_history, proprio_frames
from g1_supermimic.policy.networks import ACTOR_HIDDEN, CRITIC_HIDDEN, LATENT_DIM, Critic, MotionTrackingActor
from g1_supermimic.policy.policy_learner import PolicyLearner, PolicyLearnerCfg, lambda_returns, survival_weights
from g1_supermimic.task.motion_library import MultiClipMotionLoader
from g1_supermimic.task.observations import NUM_GOAL_FRAMES
from g1_supermimic.wm.dynamics import Dynamics
from g1_supermimic.wm.fk import ForwardKinematics
from g1_supermimic.wm.representation import GenCoordRepresentation
from g1_supermimic.wm.sim_context import SimContext

N = 29
FRAME = 3 * N + 6
TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")


# --- pure formulas -------------------------------------------------------------------------------


def test_lambda_returns_hand_example():
  """Two steps, γ = 0.9, λ = 0.5, soft done 0.2 on the first transition."""
  r = torch.tensor([[1.0], [2.0]])
  d = torch.tensor([[0.2], [0.0]])
  v = torch.tensor([[10.0], [20.0]])  # V_0, V_1
  v_last = torch.tensor([30.0])  # V_2
  R1 = 2.0 + 0.9 * 1.0 * (0.5 * 30.0 + 0.5 * 30.0)  # R̂_H = V_H
  R0 = 1.0 + 0.9 * 0.8 * (0.5 * 20.0 + 0.5 * R1)
  torch.testing.assert_close(lambda_returns(r, d, v, v_last, 0.9, 0.5), torch.tensor([[R0], [R1]]))


def test_lambda_returns_equals_official_gae_form():
  g = torch.Generator().manual_seed(0)
  r, v = torch.rand(6, 3, generator=g), torch.rand(6, 3, generator=g)
  d, vl = torch.rand(6, 3, generator=g) * 0.5, torch.rand(3, generator=g)
  gamma, lam = 0.99, 0.95
  ret, adv, nv = torch.empty_like(r), 0.0, vl  # official gae_returns
  for t in reversed(range(6)):
    nd = 1 - d[t]
    delta = r[t] + nd * gamma * nv - v[t]
    adv = delta + nd * gamma * lam * adv
    ret[t], nv = adv + v[t], v[t]
  torch.testing.assert_close(lambda_returns(r, d, v, vl, gamma, lam), ret)


def test_survival_weights_binary_equal_simulator_survival():
  d = torch.tensor([[0.0], [0.0], [1.0], [0.0]])  # falls on the 3rd transition
  torch.testing.assert_close(survival_weights(d).squeeze(-1), torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0]))


def test_survival_weights_are_differentiable():
  d = torch.full((3, 2), 0.1, requires_grad=True)
  survival_weights(d)[-1].sum().backward()
  torch.testing.assert_close(d.grad, torch.full((3, 2), -(0.9 ** 2)))


# --- dummy imagination for the exact Eq. 2 objective ----------------------------------------------


class _TwoStepImagination:
  """Reward 1 + a per step; the first transition terminates with probability 0.5."""

  dt = 1.0

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.t = 0

  def reset(self, window, padded):
    self.t = 0
    return self._obs(window.shape[0])

  def step(self, action):
    d = torch.full((action.shape[0],), 0.5 if self.t == 0 else 0.0)
    self.t += 1
    return self._obs(action.shape[0]), 1.0 + action.squeeze(-1), d

  def _obs(self, b):
    return {"goal": torch.zeros(b, 1), "history": torch.zeros(b, 1, 1), "critic": torch.zeros(b, 1)}


class _ZeroActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.w = nn.Parameter(torch.zeros(()))

  def forward(self, goal, history):
    return goal * self.w


class _ConstCritic(nn.Module):
  def __init__(self, v):
    super().__init__()
    self.v = nn.Parameter(torch.tensor(v))

  def forward(self, x):
    return x[..., 0] * 0 + self.v


def _window(b=2):
  return TensorDict({}, batch_size=[b, 1]), torch.zeros(b, 1, dtype=torch.bool)


def test_objective_survival_counts_current_reward_before_done():
  learner = PolicyLearner(_ZeroActor(), _ConstCritic(0.0), _TwoStepImagination(),
                          PolicyLearnerCfg(horizon=2, gamma=1.0, use_critic=False), max_step_reward=1e9)
  stats = learner.update(*_window())
  assert stats["Policy/objective"] == pytest.approx(1.0 + 0.5 * 1.0)


def test_objective_bootstraps_with_gamma_h_and_survival():
  learner = PolicyLearner(_ZeroActor(), _ConstCritic(1.0), _TwoStepImagination(),
                          PolicyLearnerCfg(horizon=2, gamma=0.99), max_step_reward=1e9)
  stats = learner.update(*_window())
  expected = 1.0 + 0.99 * 0.5 * 1.0 + 0.99 ** 2 * 0.5 * 1.0
  assert stats["Policy/objective"] == pytest.approx(expected)
  assert stats["Policy/imagined_return"] == pytest.approx(1.0 + 0.99 * 0.5)
  assert "Critic/loss" in stats


def test_bootstrap_value_clamped_at_v_max():
  learner = PolicyLearner(_ZeroActor(), _ConstCritic(1e6), _TwoStepImagination(),
                          PolicyLearnerCfg(horizon=2, gamma=0.5), max_step_reward=1.0)
  stats = learner.update(*_window())
  assert stats["Policy/objective"] == pytest.approx(1.0 + 0.5 * 0.5 + 0.25 * 0.5 * 2.0)  # v_max = 1/(1-0.5)


# --- real imagination on G1 ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def parts(g1_model, synthetic_clips):
  fk = ForwardKinematics.from_mj_model(g1_model)
  body_idx = torch.tensor([fk.body_names.index(b) for b in TRACKED])
  motion = MultiClipMotionLoader([str(p) for p in synthetic_clips], body_idx)
  default = torch.as_tensor(g1_model.key_qpos[0][7:], dtype=torch.float32)
  limits = torch.stack([torch.full((N,), -2.5), torch.full((N,), 2.5)], -1)
  rep = GenCoordRepresentation(fk, TRACKED, default, limits, dt=0.02, decimation=4)
  ctx = SimContext.from_layout([("foot_friction", [(0.3, 1.2)]),
                                ("base_com", [(-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)]),
                                ("encoder_bias", [(-0.01, 0.01)] * N)])
  dyn = Dynamics(rep, N, ctx.output_dim, torch.full((N,), 0.25), default, hidden_dims=(32, 32))
  goal_dim = NUM_GOAL_FRAMES * (2 * N + 6)
  wm_goal_dim = NUM_GOAL_FRAMES * (2 * N + 9)
  actor = MotionTrackingActor(goal_dim, FRAME, N, hidden_dims=(32, 32))
  critic = Critic(rep.rep_state_dim + wm_goal_dim + ctx.output_dim, hidden_dims=(16,))
  return rep, ctx, motion, dyn, actor, critic


def _start_window(motion, ctx, b=4, h=10, pad_first=0, seed=0):
  """Buffer-like rows built from the reference motion itself."""
  g = torch.Generator().manual_seed(seed)
  t0 = torch.tensor([20, 41, 60, 100])[:b]
  frames = t0[:, None] + torch.arange(h) - (h - 1)
  root_pos, root_quat = motion.body_pos_w[frames, 0], motion.body_quat_w[frames, 0]
  state = torch.cat([root_pos, root_quat, motion.joint_pos[frames], motion.body_lin_vel_w[frames, 0],
                     motion.body_ang_vel_w[frames, 0], motion.joint_vel[frames]], -1)
  xi = (torch.rand(b, 1, ctx.output_dim, generator=g) * 2 - 1).expand(b, h, -1)
  padded = torch.zeros(b, h, dtype=torch.bool)
  padded[:, :pad_first] = True
  td = TensorDict({"state": state, "prev_action": 0.1 * torch.randn(b, h, N, generator=g), "sim_ctx": xi,
                   "motion_time": frames}, batch_size=[b, h])
  return td, padded


def test_network_sizes_paper_table_a4():
  actor = MotionTrackingActor(100, FRAME, N)
  lin = lambda seq: [m.out_features for m in seq if isinstance(m, nn.Linear)]
  assert lin(actor.encoder) == [*ACTOR_HIDDEN, LATENT_DIM]
  assert lin(actor.decoder) == [*ACTOR_HIDDEN, N]
  assert actor.decoder[0].in_features == LATENT_DIM + 10 * FRAME
  assert lin(Critic(50).mlp) == [*CRITIC_HIDDEN, 1]
  z = actor.latent(torch.randn(8, 100) * 100)
  assert z.shape == (8, 32) and (z.abs() <= 1).all()


def test_history_seeding_shares_noise_on_padded_slots(parts):
  rep, ctx, motion, *_ = parts
  window, padded = _start_window(motion, ctx, pad_first=3)
  frames = proprio_frames(rep, ctx, window["state"], window["sim_ctx"], window["prev_action"])
  hist = noisy_history(rep, frames, padded)
  assert torch.equal(hist[:, 0], hist[:, 3]) and torch.equal(hist[:, 1], hist[:, 3])  # one shared draw
  assert not torch.equal(hist[:, 4], frames[:, 4])  # real frames are noised
  real = ~padded
  assert ((hist - frames).abs()[real] <= rep.sensor_noise_half_widths + 1e-6).all()


def test_history_shifts_inside_imagination(parts):
  rep, ctx, motion, dyn, *_ = parts
  imag = Imagination(dyn, rep, ctx, motion)
  window, padded = _start_window(motion, ctx)
  obs0 = imag.reset(window, padded)
  assert obs0["history"].shape == (4, 10, FRAME)
  a = 0.05 * torch.randn(4, N)
  obs1, r, d = imag.step(a)
  torch.testing.assert_close(obs1["history"][:, :-1], obs0["history"][:, 1:])
  clean = rep.proprio_obs(imag.rep_state, imag.bias, a)
  assert ((obs1["history"][:, -1] - clean).abs() <= rep.sensor_noise_half_widths + 1e-6).all()
  torch.testing.assert_close(obs1["history"][:, -1, -N:], a)  # previous-action slot is noise-free
  assert r.shape == d.shape == (4,)


def test_reference_advances_and_holds_at_clip_end(parts):
  motion = parts[2]
  t = torch.tensor([0, 38, 39, 40, 94, 124])
  assert advance_reference(motion, t).tolist() == [1, 39, 39, 41, 94, 124]


def test_gradient_reaches_policy_but_not_dynamics(parts):
  rep, ctx, motion, dyn, actor, critic = parts
  imag = Imagination(dyn, rep, ctx, motion)
  learner = PolicyLearner(actor, critic, imag, PolicyLearnerCfg(horizon=4, batch_size=4), rep.max_step_reward())
  window, padded = _start_window(motion, ctx)
  dyn_before = [p.detach().clone() for p in dyn.parameters()]
  actor_before = [p.detach().clone() for p in actor.parameters()]
  for p in dyn.parameters():
    p.grad = None
  learner.update(window, padded)
  assert all(p.grad is None for p in dyn.parameters())
  assert all(torch.equal(a, b) for a, b in zip(dyn.parameters(), dyn_before, strict=True))
  assert all(p.requires_grad for p in dyn.parameters())  # restored for the WM learner
  changed = [not torch.equal(a, b) for a, b in zip(actor.parameters(), actor_before, strict=True)]
  assert sum(changed) >= len(changed) - 2  # normalizer-free params all moved (LayerNorm may stay put)
  assert all(p.grad is not None for p in actor.parameters())


def test_gradient_flows_through_world_model_state(parts):
  """The return at step H depends on a_0 through ŝ: BPTT through the dynamics Jacobians."""
  rep, ctx, motion, dyn, *_ = parts
  imag = Imagination(dyn, rep, ctx, motion)
  window, padded = _start_window(motion, ctx)
  imag.reset(window, padded)
  a0 = torch.zeros(4, N, requires_grad=True)
  imag.step(a0)
  for _ in range(3):
    _, r, _ = imag.step(torch.zeros(4, N))
  r.sum().backward()
  assert a0.grad.abs().sum() > 0
