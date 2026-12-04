"""LAFAN1 G1 CSV -> mjlab motion npz.

The converter must reproduce mjlab's ``scripts/csv_to_npz.py`` exactly (same
interpolation, same velocities, same keys and orderings) while computing body
states with plain MuJoCo on the CPU instead of a mujoco-warp simulation.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from g1_amp.motion import convert_lafan as cl
from g1_amp.robots import BODY_NAMES, JOINT_NAMES
from mjlab.utils.lab_api.math import quat_slerp

RAW = (Path.home() / "Desktop/myRL/data/lafan1_g1/raw")
CLIP = RAW / "walk1_subject1.csv"
needs_data = pytest.mark.skipif(not CLIP.exists(), reason="LAFAN1 data not downloaded")


def _rand_quat(n, g):
  q = torch.randn(n, 4, generator=g)
  return q / q.norm(dim=-1, keepdim=True)


def test_batched_slerp_matches_mjlab():
  g = torch.Generator().manual_seed(0)
  q0, q1 = _rand_quat(64, g), _rand_quat(64, g)
  t = torch.rand(64, generator=g)
  t[0], t[1] = 0.0, 1.0
  q1[2] = q0[2]  # identical quaternions branch
  ours = cl.slerp(q0, q1, t)
  ref = torch.stack([quat_slerp(q0[i].clone(), q1[i].clone(), float(t[i])) for i in range(64)])
  torch.testing.assert_close(ours, ref, atol=1e-6, rtol=1e-5)


def test_interpolation_frame_grid():
  T, in_fps, out_fps = 31, 30.0, 50.0  # 1 s of input
  pos = torch.linspace(0, 1, T).unsqueeze(1).repeat(1, 3)
  quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(T, 1)
  dof = torch.zeros(T, 29)
  p, q, d = cl.interpolate(pos, quat, dof, in_fps, out_fps)
  # mjlab: times = arange(0, duration, 1/out_fps) with duration = (T-1)/in_fps
  assert p.shape[0] == torch.arange(0, (T - 1) / in_fps, 1 / out_fps).shape[0] == 50
  torch.testing.assert_close(p[:, 0], torch.arange(50) / 50.0)  # linear motion stays linear


@needs_data
def test_clip_conversion_consistency():
  out = cl.convert_clip(CLIP, max_frames_in=300)
  assert int(out["fps"][0]) == 50
  T = out["joint_pos"].shape[0]
  assert out["joint_pos"].shape == (T, len(JOINT_NAMES))
  assert out["body_pos_w"].shape == (T, len(BODY_NAMES), 3)
  assert out["body_quat_w"].shape == (T, len(BODY_NAMES), 4)
  dt = 1 / 50
  # Joint velocities are the finite difference of joint positions (torch.gradient).
  np.testing.assert_allclose(out["joint_vel"], np.gradient(out["joint_pos"], dt, axis=0), atol=1e-4)
  # Root (pelvis) linear velocity equals the finite difference of its position.
  np.testing.assert_allclose(
    out["body_lin_vel_w"][:, 0], np.gradient(out["body_pos_w"][:, 0], dt, axis=0), atol=1e-4
  )
  # Quaternions are unit and wxyz (pelvis roughly upright: |w| dominant in LAFAN walk).
  np.testing.assert_allclose(np.linalg.norm(out["body_quat_w"], axis=-1), 1.0, atol=1e-5)


@needs_data
@pytest.mark.slow
def test_matches_mjlab_simulation():
  """Body states from plain MuJoCo equal mjlab's (mujoco-warp, CPU) for a few frames."""
  from mjlab.scene import Scene
  from mjlab.sim.sim import Simulation, SimulationCfg
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  out = cl.convert_clip(CLIP, max_frames_in=60)
  cfg = SimulationCfg()
  cfg.mujoco.timestep = 1 / 50
  scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device="cpu")
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=cfg, model=model, device="cpu")
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  assert tuple(robot.joint_names) == JOINT_NAMES
  assert tuple(robot.body_names) == BODY_NAMES
  for i in (0, 17, 40):
    root = robot.data.default_root_state.clone()
    root[:, 0:3] = torch.from_numpy(out["body_pos_w"][i, 0])
    root[:, 3:7] = torch.from_numpy(out["body_quat_w"][i, 0])
    root[:, 7:10] = torch.from_numpy(out["body_lin_vel_w"][i, 0])
    root[:, 10:13] = torch.from_numpy(out["body_ang_vel_w"][i, 0])
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(
      torch.from_numpy(out["joint_pos"][i : i + 1]), torch.from_numpy(out["joint_vel"][i : i + 1])
    )
    sim.forward()
    scene.update(cfg.mujoco.timestep)
    for key, ref in (
      ("body_pos_w", robot.data.body_link_pos_w),
      ("body_quat_w", robot.data.body_link_quat_w),
      ("body_lin_vel_w", robot.data.body_link_lin_vel_w),
      ("body_ang_vel_w", robot.data.body_link_ang_vel_w),
    ):
      np.testing.assert_allclose(out[key][i], ref[0].numpy(), atol=2e-4, err_msg=f"{key} frame {i}")
