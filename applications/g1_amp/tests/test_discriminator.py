"""Discriminator, LSGAN loss (Eq. 6), gradient penalty (Eq. 8), style reward (Eq. 7), replay buffer."""

import pytest
import torch

from g1_amp.amp.discriminator import (
  Discriminator,
  RunningNorm,
  bce_loss,
  discriminator_loss,
  gradient_penalty,
  lsgan_loss,
)
from g1_amp.amp.replay_buffer import TransitionReplayBuffer
from g1_amp.amp.style_reward import style_reward


def test_lsgan_loss_zero_at_targets_and_formula():
  ones = torch.ones(8)
  assert lsgan_loss(ones, -ones).item() == 0.0
  d_demo, d_agent = torch.tensor([0.0, 2.0]), torch.tensor([0.0, -3.0])
  # E[(D-1)^2] + E[(D+1)^2] = mean(1, 1) + mean(1, 4)
  assert lsgan_loss(d_demo, d_agent).item() == pytest.approx(1.0 + 2.5)


def test_bce_loss_matches_torch():
  d_demo, d_agent = torch.randn(16), torch.randn(16)
  ref = 0.5 * (
    torch.nn.functional.binary_cross_entropy_with_logits(d_agent, torch.zeros(16))
    + torch.nn.functional.binary_cross_entropy_with_logits(d_demo, torch.ones(16))
  )
  torch.testing.assert_close(bce_loss(d_demo, d_agent), ref)


def test_gradient_penalty_linear_function():
  w = torch.tensor([3.0, -4.0])
  x = torch.randn(10, 2, requires_grad=True)
  d = x @ w
  assert gradient_penalty(d, x).item() == pytest.approx(25.0)  # ||w||^2


def test_gradient_penalty_matches_finite_difference():
  torch.manual_seed(0)
  disc = Discriminator(6, hidden_dims=(32, 16)).double()
  x = torch.randn(4, 6, dtype=torch.float64)
  xn = disc.normalize(x).detach().requires_grad_(True)
  gp = gradient_penalty(disc.logits_from_normalized(xn), xn)
  eps = 1e-6
  fd = torch.zeros(4, 6, dtype=torch.float64)
  for j in range(6):
    e = torch.zeros(6, dtype=torch.float64)
    e[j] = eps
    fd[:, j] = (disc.logits_from_normalized(xn.detach() + e) - disc.logits_from_normalized(xn.detach() - e)) / (2 * eps)
  assert gp.item() == pytest.approx(fd.pow(2).sum(-1).mean().item(), rel=1e-6)


def test_paper_loss_penalizes_dataset_samples_only():
  torch.manual_seed(1)
  disc = Discriminator(6, hidden_dims=(32, 16))
  demo, agent = torch.randn(32, 6), torch.randn(32, 6) * 3
  loss, info = discriminator_loss(disc, demo, agent, w_gp=10.0, variant="paper")
  demo_n = disc.normalize(demo).requires_grad_(True)
  gp_demo = gradient_penalty(disc.logits_from_normalized(demo_n), demo_n)
  assert info["grad_penalty"] == pytest.approx(gp_demo.item(), rel=1e-5)
  expected = lsgan_loss(disc(demo), disc(agent)) + 0.5 * 10.0 * gp_demo
  assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_mimickit_variant_terms():
  torch.manual_seed(2)
  disc = Discriminator(6, hidden_dims=(32, 16))
  demo, agent = torch.randn(32, 6), torch.randn(32, 6)
  loss, info = discriminator_loss(disc, demo, agent, w_gp=10.0, variant="mimickit", logit_reg=0.01)
  expected = (
    bce_loss(disc(demo), disc(agent))
    + 10.0 * info["grad_penalty"]
    + 0.01 * disc.out.weight.pow(2).sum()
  )
  assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_accuracy_and_shapes():
  disc = Discriminator(6, hidden_dims=(8,))
  assert disc(torch.randn(5, 6)).shape == (5,)
  _, info = discriminator_loss(disc, torch.randn(9, 6), torch.randn(9, 6))
  for k in ("loss", "grad_penalty", "d_demo", "d_agent", "acc_demo", "acc_agent"):
    assert k in info


def test_running_norm():
  norm = RunningNorm(3)
  data = torch.randn(10000, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([2.0, -1.0, 0.0])
  for chunk in data.split(1000):
    norm.update(chunk)
  torch.testing.assert_close(norm.mean, data.mean(0), atol=1e-4, rtol=1e-4)
  torch.testing.assert_close(norm.var, data.var(0, unbiased=False), atol=1e-3, rtol=1e-3)
  z = norm(data)
  torch.testing.assert_close(z.mean(0), torch.zeros(3), atol=1e-3, rtol=0)


@pytest.mark.parametrize("d,r", [(1.0, 1.0), (0.0, 0.75), (-1.0, 0.0), (-3.0, 0.0), (3.0, 0.0), (2.0, 0.75)])
def test_style_reward_paper(d, r):
  assert style_reward(torch.tensor([d])).item() == pytest.approx(r)


def test_style_reward_mimickit():
  d = torch.tensor([0.0, 50.0, -50.0])
  r = style_reward(d, variant="mimickit", scale=2.0)
  assert r[0].item() == pytest.approx(-2.0 * torch.log(torch.tensor(0.5)).item())
  assert r[1].item() == pytest.approx(-2.0 * torch.log(torch.tensor(1e-4)).item())  # clipped
  assert r[2].item() == pytest.approx(0.0, abs=1e-6)


def test_replay_buffer_fifo():
  buf = TransitionReplayBuffer(capacity=5, dim=2)
  buf.push(torch.arange(6.0).reshape(3, 2))  # rows 0,1,2
  assert len(buf) == 3
  buf.push(torch.arange(6.0, 14.0).reshape(4, 2))  # rows 3..6 -> oldest (0,1) overwritten
  assert len(buf) == 5
  stored = set(buf.data[:, 0].tolist())
  assert stored == {4.0, 6.0, 8.0, 10.0, 12.0}
  s = buf.sample(100, generator=torch.Generator().manual_seed(0))
  assert set(s[:, 0].tolist()) <= stored


def test_replay_buffer_push_larger_than_capacity():
  buf = TransitionReplayBuffer(capacity=3, dim=1)
  buf.push(torch.arange(10.0).unsqueeze(1))
  assert sorted(buf.data[:, 0].tolist()) == [7.0, 8.0, 9.0]
