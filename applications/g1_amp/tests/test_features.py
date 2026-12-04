"""Discriminator features Phi(s) (AMP §5.3)."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from g1_amp.amp import features as F
from g1_amp.robots import BODY_NAMES, KEY_BODY_NAMES
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

NPZ = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz/walk1_subject5.npz")
needs_data = pytest.mark.skipif(not NPZ.exists(), reason="converted LAFAN1 data missing")


def _random_state(n, g):
  q = torch.randn(n, 4, generator=g)
  q = q / q.norm(dim=-1, keepdim=True)
  return dict(
    root_pos=torch.randn(n, 3, generator=g),
    root_quat=q,
    root_lin_vel_w=torch.randn(n, 3, generator=g),
    root_ang_vel_w=torch.randn(n, 3, generator=g),
    joint_pos=torch.randn(n, 29, generator=g),
    joint_vel=torch.randn(n, 29, generator=g),
    key_body_pos_w=torch.randn(n, len(KEY_BODY_NAMES), 3, generator=g),
  )


def _yaw_shift(s, yaw, shift):
  n = s["root_pos"].shape[0]
  qz = quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), torch.full((n,), yaw))
  t = torch.tensor([shift[0], shift[1], 0.0])
  k = s["key_body_pos_w"].shape[1]
  return dict(
    root_pos=quat_apply(qz, s["root_pos"]) + t,
    root_quat=quat_mul(qz, s["root_quat"]),
    root_lin_vel_w=quat_apply(qz, s["root_lin_vel_w"]),
    root_ang_vel_w=quat_apply(qz, s["root_ang_vel_w"]),
    joint_pos=s["joint_pos"],
    joint_vel=s["joint_vel"],
    key_body_pos_w=quat_apply(qz.unsqueeze(1).expand(n, k, 4).reshape(-1, 4), s["key_body_pos_w"].reshape(-1, 3)).reshape(n, k, 3) + t,
  )


FLAGS = [
  dict(include_root_tilt=False, include_root_height=False),
  dict(include_root_tilt=True, include_root_height=False),
  dict(include_root_tilt=True, include_root_height=True),
]


@pytest.mark.parametrize("flags", FLAGS)
def test_dimension(flags):
  s = _random_state(5, torch.Generator().manual_seed(0))
  phi = F.compute_amp_features(**s, **flags)
  assert phi.shape == (5, F.feature_dim(len(KEY_BODY_NAMES), **flags))


def test_defaults_and_variants():
  assert F.feature_dim(4) == 82  # paper default: tilt on, height off
  assert F.root_flags("paper") == dict(include_root_tilt=True, include_root_height=False)
  assert F.root_flags("mimickit") == dict(include_root_tilt=True, include_root_height=True)


def test_tilt_encoding_upright_and_pitched():
  s = _random_state(1, torch.Generator().manual_seed(3))
  yaw = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([0.7]))
  s["root_quat"] = yaw
  phi = F.compute_amp_features(**s)
  torch.testing.assert_close(phi[0, :6], torch.tensor([1.0, 0, 0, 0, 0, 1.0]), atol=1e-6, rtol=0)
  s["root_quat"] = quat_mul(yaw, quat_from_euler_xyz(torch.zeros(1), torch.tensor([0.3]), torch.zeros(1)))
  phi = F.compute_amp_features(**s)
  assert abs(phi[0, 2].item() + math.sin(0.3)) < 1e-5  # pitched forward: x-axis z component = -sin


@pytest.mark.parametrize("flags", FLAGS)
def test_invariant_to_world_yaw_and_horizontal_translation(flags):
  g = torch.Generator().manual_seed(1)
  s = _random_state(16, g)
  phi = F.compute_amp_features(**s, **flags)
  phi2 = F.compute_amp_features(**_yaw_shift(s, 1.234, (3.0, -2.0)), **flags)
  torch.testing.assert_close(phi, phi2, atol=1e-5, rtol=1e-5)


def test_sensitive_to_body_tilt():
  """Tilt is visible through local key-body positions even without the root tilt term."""
  s = _random_state(4, torch.Generator().manual_seed(2))
  phi = F.compute_amp_features(**s, include_root_tilt=False)
  tilted = dict(s)
  qx = quat_from_euler_xyz(torch.full((4,), 0.5), torch.zeros(4), torch.zeros(4))
  rel = s["key_body_pos_w"] - s["root_pos"].unsqueeze(1)
  tilted["key_body_pos_w"] = s["root_pos"].unsqueeze(1) + quat_apply(
    qx.unsqueeze(1).expand(4, 4, 4).reshape(-1, 4), rel.reshape(-1, 3)
  ).reshape(4, 4, 3)
  assert not torch.allclose(phi, F.compute_amp_features(**tilted, include_root_tilt=False))


def test_known_values():
  """Facing +y (yaw 90°) and moving +y means local forward velocity +x."""
  n = 1
  yaw = torch.tensor([math.pi / 2])
  q = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), yaw)
  s = dict(
    root_pos=torch.tensor([[1.0, 2.0, 0.8]]),
    root_quat=q,
    root_lin_vel_w=torch.tensor([[0.0, 1.5, 0.0]]),
    root_ang_vel_w=torch.tensor([[0.0, 0.0, 0.3]]),
    joint_pos=torch.zeros(n, 29),
    joint_vel=torch.zeros(n, 29),
    key_body_pos_w=torch.tensor([[[1.0, 3.0, 0.8]] * 4]),  # 1 m in front of the root
  )
  phi = F.compute_amp_features(**s, include_root_tilt=False)
  torch.testing.assert_close(phi[0, 0:3], torch.tensor([1.5, 0.0, 0.0]), atol=1e-6, rtol=0)
  torch.testing.assert_close(phi[0, 3:6], torch.tensor([0.0, 0.0, 0.3]), atol=1e-6, rtol=0)
  torch.testing.assert_close(phi[0, -3:], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6, rtol=0)


@needs_data
def test_motion_arrays_wrapper_uses_pelvis_and_key_bodies():
  d = {k: torch.from_numpy(v) for k, v in np.load(NPZ).items() if k != "fps"}
  key_ids = [BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
  phi = F.features_from_body_arrays(
    d["body_pos_w"][:10], d["body_quat_w"][:10], d["body_lin_vel_w"][:10], d["body_ang_vel_w"][:10],
    d["joint_pos"][:10], d["joint_vel"][:10], key_ids,
  )
  ref = F.compute_amp_features(
    d["body_pos_w"][:10, 0], d["body_quat_w"][:10, 0], d["body_lin_vel_w"][:10, 0], d["body_ang_vel_w"][:10, 0],
    d["joint_pos"][:10], d["joint_vel"][:10], d["body_pos_w"][:10][:, key_ids],
  )
  torch.testing.assert_close(phi, ref)


@needs_data
@pytest.mark.slow
def test_dataset_frame_equals_simulator_state():
  """The same pose gives the same Phi from motion data and from the simulator."""
  from mjlab.scene import Scene
  from mjlab.sim.sim import Simulation, SimulationCfg
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  d = {k: torch.from_numpy(v) for k, v in np.load(NPZ).items() if k != "fps"}
  key_ids = [BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
  cfg = SimulationCfg()
  scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device="cpu")
  sim = Simulation(num_envs=1, cfg=cfg, model=scene.compile(), device="cpu")
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  i = 500
  root = robot.data.default_root_state.clone()
  root[:, 0:3], root[:, 3:7] = d["body_pos_w"][i, 0], d["body_quat_w"][i, 0]
  root[:, 7:10], root[:, 10:13] = d["body_lin_vel_w"][i, 0], d["body_ang_vel_w"][i, 0]
  robot.write_root_state_to_sim(root)
  robot.write_joint_state_to_sim(d["joint_pos"][i : i + 1], d["joint_vel"][i : i + 1])
  sim.forward()
  scene.update(cfg.mujoco.timestep)
  rd = robot.data
  phi_sim = F.features_from_body_arrays(
    rd.body_link_pos_w, rd.body_link_quat_w, rd.body_link_lin_vel_w, rd.body_link_ang_vel_w,
    rd.joint_pos, rd.joint_vel, key_ids,
  )
  phi_data = F.features_from_body_arrays(
    d["body_pos_w"][i : i + 1], d["body_quat_w"][i : i + 1], d["body_lin_vel_w"][i : i + 1],
    d["body_ang_vel_w"][i : i + 1], d["joint_pos"][i : i + 1], d["joint_vel"][i : i + 1], key_ids,
  )
  torch.testing.assert_close(phi_sim, phi_data, atol=5e-4, rtol=1e-4)
