"""Task 3: sim context ξ (paper §3.2, Table A.3)."""

import pytest
import torch

from g1_supermimic.wm.sim_context import SimContext, mean_scale


def test_mean_scale_maps_range_to_unit_interval():
  mean, scale = mean_scale(0.3, 1.2)
  assert (0.3 - mean) / scale == pytest.approx(-1.0)
  assert (1.2 - mean) / scale == pytest.approx(1.0)


def test_mean_scale_degenerate_range_keeps_unit_scale():
  assert mean_scale(0.5, 0.5) == (0.5, 1.0)


def test_layout_and_denormalize_roundtrip():
  ctx = SimContext.from_layout([("foot_friction", [(0.3, 1.2)]),
                                ("base_com", [(-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)]),
                                ("encoder_bias", [(-0.01, 0.01)] * 29)])
  assert ctx.output_dim == 33
  assert ctx.find("foot_friction") == slice(0, 1)
  assert ctx.find("base_com") == slice(1, 4)
  assert ctx.find("encoder_bias") == slice(4, 33)
  assert ctx.find("missing") is None
  raw = torch.cat([torch.tensor([[0.75]]), torch.tensor([[0.01, -0.02, 0.03]]), torch.full((1, 29), 0.005)], -1)
  norm = ctx.normalize(raw)
  assert norm.abs().max() <= 1.0
  torch.testing.assert_close(ctx.denormalize(norm, "encoder_bias"), raw[:, 4:])
  torch.testing.assert_close(ctx.denormalize(norm, "base_com"), raw[:, 1:4])


@pytest.mark.sim
def test_from_env_reads_randomized_values(sim_env):
  ctx = SimContext.from_env(sim_env)
  assert [s.name for s in ctx.specs] == ["foot_friction", "base_com", "encoder_bias"]
  assert ctx.output_dim == 1 + 3 + 29
  xi = ctx.read(sim_env)
  assert xi.shape == (sim_env.num_envs, 33)
  assert (xi.abs() <= 1.0 + 1e-5).all()
  robot = sim_env.scene["robot"]
  torch.testing.assert_close(ctx.denormalize(xi, "encoder_bias"), robot.data.encoder_bias)
  friction = ctx.denormalize(xi, "foot_friction")
  assert ((friction >= 0.3 - 1e-6) & (friction <= 1.2 + 1e-6)).all()
  com = ctx.denormalize(xi, "base_com")  # offset from the nominal torso COM, not the absolute COM
  assert (com[:, 0].abs() <= 0.025 + 1e-6).all() and (com[:, 1:].abs() <= 0.05 + 1e-6).all()
  # Different envs get different draws.
  assert not torch.allclose(xi[0], xi[1])
