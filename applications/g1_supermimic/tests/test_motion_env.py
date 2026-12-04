"""Milestone 2 A: the multi-clip motion command inside the mjlab tracking env (CPU via warp)."""

import pytest
import torch

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def clip_env(synthetic_clips):
  from mjlab.envs import ManagerBasedRlEnv

  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  from conftest import TEST_DEVICE as device
  cfg = supermimic_tracking_env_cfg([str(p) for p in synthetic_clips], num_envs=4)
  cfg.commands["motion"].sampling_mode = "uniform"
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset()
  yield env
  env.close()


def test_library_loaded(clip_env):
  cmd = clip_env.command_manager.get_term("motion")
  assert cmd.motion.motion_ends.tolist() == [40, 95, 125]
  assert cmd.bin_count == int(125 // (1 / clip_env.step_dt)) + 1


def test_time_stays_inside_its_clip(clip_env):
  """Over many steps, an env changes clip only on a step that ends its episode, and
  an env sitting on its clip's last frame is always truncated by ``motion_end``."""
  cmd = clip_env.command_manager.get_term("motion")
  motion = cmd.motion
  zero = torch.zeros(clip_env.num_envs, clip_env.action_manager.total_action_dim, device=clip_env.device)
  saw_clip_end = 0
  for _ in range(120):
    t_before = cmd.time_steps.clone()
    clip_before = motion.clip_of(t_before)
    on_last = motion.is_last_frame(t_before)
    _, _, terminated, truncated, _ = clip_env.step(zero)
    done = terminated | truncated
    clip_after = motion.clip_of(cmd.time_steps)
    assert ((clip_after == clip_before) | done).all()
    assert (truncated[on_last]).all()
    # Without a reset, time advances by exactly one frame.
    assert (cmd.time_steps[~done] == t_before[~done] + 1).all()
    # The first observed frame after a reset is never past its clip's last frame.
    assert (cmd.time_steps < motion.clip_end(cmd.time_steps)).all()
    saw_clip_end += int(on_last.sum())
  assert saw_clip_end > 0  # the test actually exercised clip ends


def test_goal_window_clamps_at_own_clip_in_env(clip_env):
  cmd = clip_env.command_manager.get_term("motion")
  cmd.time_steps[:] = torch.tensor([38, 39, 93, 124], device=clip_env.device)
  goal = clip_env.observation_manager.compute_group("goal")
  n = cmd.motion.joint_pos.shape[1]
  content = goal[:, : 10 * 2 * n].reshape(4, 10, 2 * n)
  ref = torch.cat([cmd.motion.joint_pos, cmd.motion.joint_vel], dim=-1)
  last_of_clip = torch.tensor([39, 39, 94, 124], device=clip_env.device)
  # Every window frame after the clip's last frame repeats the last frame, never the next clip.
  torch.testing.assert_close(content[:, -1], ref[last_of_clip])
  torch.testing.assert_close(content[1], ref[39].expand(10, -1))
