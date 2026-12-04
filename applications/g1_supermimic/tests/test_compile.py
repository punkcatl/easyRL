"""torch.compile of the FK and the dynamics MLP gives the same numbers as eager (GPU only)."""

import pytest
import torch

from g1_supermimic.runner.runner import apply_compile
from g1_supermimic.wm.dynamics import Dynamics
from g1_supermimic.wm.fk import ForwardKinematics
from g1_supermimic.wm.representation import GenCoordRepresentation

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="compile equality is checked on a GPU")
N = 29


def test_compiled_fk_and_dynamics_match_eager(g1_model):
  dev = "cuda"
  fk = ForwardKinematics.from_mj_model(g1_model).to(dev)
  default = torch.as_tensor(g1_model.key_qpos[0][7:], dtype=torch.float32)
  limits = torch.stack([torch.full((N,), -2.0), torch.full((N,), 2.0)], -1)
  rep = GenCoordRepresentation(fk, ("pelvis", "torso_link"), default, limits, dt=0.02, decimation=4).to(dev)
  dyn = Dynamics(rep, N, 33, torch.full((N,), 0.25), default, hidden_dims=(256, 256)).to(dev)
  g = torch.Generator(device="cpu").manual_seed(0)
  b = 512
  quat = torch.randn(b, 4, generator=g)
  full = torch.cat([torch.randn(b, 3, generator=g), quat / quat.norm(dim=-1, keepdim=True),
                    0.3 * torch.randn(b, N, generator=g), torch.randn(b, 6, generator=g),
                    torch.randn(b, N, generator=g)], -1).to(dev)
  act, xi = torch.randn(b, N, generator=g).to(dev), torch.rand(b, 33, generator=g).to(dev)
  r, aux = rep.represent(full), rep.aux_state(full)
  with torch.no_grad():
    eager_fk = rep.tracked_bodies(aux, r)
    eager_dyn = dyn(r, act, aux, xi)
  keys_before = set(dyn.state_dict())
  apply_compile(rep, dyn)
  with torch.no_grad():
    comp_fk = rep.tracked_bodies(aux, r)
    comp_dyn = dyn(r, act, aux, xi)
  for a, c in zip(eager_fk, comp_fk, strict=True):
    torch.testing.assert_close(c, a, atol=1e-5, rtol=1e-5)
  for a, c in zip(eager_dyn, comp_dyn, strict=True):
    torch.testing.assert_close(c, a, atol=1e-4, rtol=1e-4)
  assert set(dyn.state_dict()) == keys_before  # checkpoints stay compatible
