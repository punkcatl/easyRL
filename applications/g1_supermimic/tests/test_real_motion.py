"""Optional checks on a real LAFAN1 npz (skipped until ~/Desktop/myRL/data/lafan1_g1/npz exists)."""

import numpy as np
import torch

from g1_supermimic.wm.fk import ForwardKinematics


def test_fk_reproduces_stored_body_states(g1_model, real_motion):
  data = np.load(real_motion)
  fk = ForwardKinematics.from_mj_model(g1_model, dtype=torch.float64)
  t = lambda k: torch.as_tensor(data[k], dtype=torch.float64)
  idx = slice(0, None, 25)
  pos_w, quat_w = t("body_pos_w")[idx], t("body_quat_w")[idx]
  lin_w, ang_w = t("body_lin_vel_w")[idx], t("body_ang_vel_w")[idx]
  assert pos_w.shape[1] == fk.num_bodies
  pos, _, lin, ang = fk(pos_w[:, 0], quat_w[:, 0], t("joint_pos")[idx], lin_w[:, 0], ang_w[:, 0], t("joint_vel")[idx])
  torch.testing.assert_close(pos, pos_w, atol=1e-4, rtol=0)
  torch.testing.assert_close(ang, ang_w, atol=1e-3, rtol=0)
  torch.testing.assert_close(lin, lin_w, atol=1e-3, rtol=0)
