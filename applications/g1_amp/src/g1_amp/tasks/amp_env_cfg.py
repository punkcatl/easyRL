"""mjlab environment for AMP on the 29-DoF G1 (AMP §6).

* Policy / value observation (§6.1): for every link, its position relative to
  the root, its rotation (6D normal-tangent), and its linear and angular
  velocity, all in the character's local heading frame; plus the task goal.
  No phase variable or target pose. No sensor noise (simulation only, as in the
  paper).
* "amp" observation group: Phi(s) of the current state (features.py), so the
  agent can form discriminator transitions (Phi(s_t), Phi(s_{t+1})).
* Reference state initialization (§6.3): every reset samples a random frame of
  the motion library (100% RSI; the paper has no default-pose fraction).
* Early termination (§6.3): any body other than the feet touching the ground.
* Episode length 10 s, 50 Hz control (4 x 5 ms physics substeps).
* ``auto_reset=False``: ``step()`` returns the true terminal observation (so the
  last transition's Phi(s') and the time-out bootstrap value use the pre-reset
  state); the agent calls ``reset(env_ids=...)`` for done envs afterwards.
* ``scale_rewards_by_dt=False``: the task reward is Eq. 11 exactly, in [0, 1],
  on the same scale as the style reward (Eq. 7).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from g1_amp.amp.features import features_from_body_arrays
from g1_amp.motion.motion_lib import MotionLib
from g1_amp.robots import BODY_NAMES, FOOT_BODY_NAMES, JOINT_NAMES, KEY_BODY_NAMES, get_g1_amp_robot_cfg
from g1_amp.robots.g1_cfg import ACTION_SCALE, mimickit_action_scale
from g1_amp.tasks.heading import HeadingCommandCfg, heading_reward
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import terminations as mjlab_terms
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_mul, quat_conjugate, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

ILLEGAL_CONTACT_SENSOR = "illegal_ground_contact"
FEET_CONTACT_SENSOR = "feet_ground_contact"  # evaluation only (gait statistics)
# Bodies that may touch the ground: the feet. G1 foot geoms hang off the ankle
# roll link; the ankle pitch link is part of the same foot assembly.
FOOT_LIKE_BODIES = FOOT_BODY_NAMES + ("left_ankle_pitch_link", "right_ankle_pitch_link")


# ---------------------------------------------------------------------------
# Motion library shared by the RSI event and the agent
# ---------------------------------------------------------------------------


def get_motion_lib(env: "ManagerBasedRlEnv", motion_files: Sequence[str], feature_flags: dict) -> MotionLib:
  """Build (once) and cache the motion library on the env."""
  lib = getattr(env, "_amp_motion_lib", None)
  if lib is None:
    lib = MotionLib(list(motion_files), control_dt=env.step_dt, device=env.device, **feature_flags)
    env._amp_motion_lib = lib  # type: ignore[attr-defined]
  return lib


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def _local(q_heading_inv_src: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  q = q_heading_inv_src.unsqueeze(1).expand(*v.shape[:-1], 4)
  return quat_apply_inverse(q.reshape(-1, 4), v.reshape(-1, 3)).reshape(v.shape)


def link_state_obs(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """AMP §6.1 state: link positions (rel. root), 6D rotations, lin/ang velocities.

  All in the local heading frame. The root's own relative position is always
  zero and is omitted. Size: 29*3 + 30*6 + 30*3 + 30*3 = 447.
  """
  d = env.scene["robot"].data
  pos, quat = d.body_link_pos_w, d.body_link_quat_w
  heading = yaw_quat(quat[:, 0])
  rel = _local(heading, pos[:, 1:] - pos[:, :1])
  q_local = quat_mul(quat_conjugate(heading).unsqueeze(1).expand_as(quat), quat)
  mat = matrix_from_quat(q_local)
  rot6 = torch.cat([mat[..., :, 0], mat[..., :, 2]], dim=-1)
  lin = _local(heading, d.body_link_lin_vel_w)
  ang = _local(heading, d.body_link_ang_vel_w)
  n = pos.shape[0]
  return torch.cat([rel.reshape(n, -1), rot6.reshape(n, -1), lin.reshape(n, -1), ang.reshape(n, -1)], dim=-1)


def amp_features_obs(env: "ManagerBasedRlEnv", include_root_tilt: bool = True, include_root_height: bool = False) -> torch.Tensor:
  """Phi(s) of the current simulator state (same function as for motion data)."""
  d = env.scene["robot"].data
  key_ids = [BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
  return features_from_body_arrays(
    d.body_link_pos_w, d.body_link_quat_w, d.body_link_lin_vel_w, d.body_link_ang_vel_w,
    d.joint_pos, d.joint_vel, key_ids,
    include_root_tilt=include_root_tilt, include_root_height=include_root_height,
  )


def heading_goal_obs(env: "ManagerBasedRlEnv", command_name: str = "heading") -> torch.Tensor:
  return env.command_manager.get_command(command_name)


# ---------------------------------------------------------------------------
# Events and terminations
# ---------------------------------------------------------------------------


def reset_from_motion(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  motion_files: tuple[str, ...],
  feature_flags: dict,
) -> None:
  """Reference state initialization: write a random motion frame into the robot."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  lib = get_motion_lib(env, motion_files, feature_flags)
  s = lib.sample_states(len(env_ids))
  robot = env.scene["robot"]
  root = torch.zeros(len(env_ids), 13, device=env.device)
  root[:, 0:3] = s["root_pos"]
  root[:, :2] += env.scene.env_origins[env_ids, :2]
  root[:, 3:7] = s["root_quat"]
  root[:, 7:10] = s["root_lin_vel_w"]
  root[:, 10:13] = s["root_ang_vel_w"]
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(s["joint_pos"], s["joint_vel"], env_ids=env_ids)


def illegal_ground_contact(env: "ManagerBasedRlEnv", sensor_name: str = ILLEGAL_CONTACT_SENSOR) -> torch.Tensor:
  """AMP §6.3 early termination: a non-foot body touches the ground."""
  found = env.scene[sensor_name].data.found
  return (found > 0).any(dim=-1)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def make_amp_env_cfg(
  motion_files: Sequence[str],
  num_envs: int = 4096,
  task: str = "heading",
  speed_range: tuple[float, float] = (0.5, 2.0),
  feature_flags: dict | None = None,
  episode_length_s: float = 10.0,
  debug_vis: bool = False,
  action_param: str = "mimickit",
) -> ManagerBasedRlEnvCfg:
  """AMP env config. ``task="heading"`` (E2) or ``task="none"`` (E1, style only).

  ``action_param``:
    * "mimickit" (default): zero-centered PD targets q = a * 1.4 * max(|q_low|, |q_high|)
      per joint (hard limits), MimicKit's parameterization. The paper defines actions
      as PD target joint positions without an offset, and the fixed sigma = 0.05 copied
      from MimicKit only has its meaning in these units.
    * "mjlab": q = default pose + a * 0.25 * effort / stiffness (E1-r1/E1-r2 runs).
  """
  assert task in ("heading", "none")
  assert action_param in ("mimickit", "mjlab"), action_param
  flags = feature_flags or {"include_root_tilt": True, "include_root_height": False}
  files = tuple(str(f) for f in motion_files)

  non_foot = tuple(b for b in BODY_NAMES if b not in FOOT_LIKE_BODIES)
  illegal_contact = ContactSensorCfg(
    name=ILLEGAL_CONTACT_SENSOR,
    primary=ContactMatch(mode="body", pattern=tuple(f"^{b}$" for b in non_foot), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  feet_contact = ContactSensorCfg(
    name=FEET_CONTACT_SENSOR,
    primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )

  policy_terms = {"link_state": ObservationTermCfg(func=link_state_obs)}
  if task == "heading":
    policy_terms["goal"] = ObservationTermCfg(func=heading_goal_obs, params={"command_name": "heading"})
  observations = {
    "policy": ObservationGroupCfg(terms=policy_terms, concatenate_terms=True, enable_corruption=False),
    "amp": ObservationGroupCfg(
      terms={"phi": ObservationTermCfg(func=amp_features_obs, params=dict(flags))},
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  commands = {}
  rewards = {}
  if task == "heading":
    commands["heading"] = HeadingCommandCfg(speed_range=speed_range, debug_vis=debug_vis)
    rewards["heading"] = RewardTermCfg(func=heading_reward, weight=1.0, params={"command_name": "heading"})

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      entities={"robot": get_g1_amp_robot_cfg()},
      sensors=(illegal_contact, feet_contact),
      terrain=TerrainEntityCfg(terrain_type="plane"),
    ),
    observations=observations,
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=mimickit_action_scale() if action_param == "mimickit" else ACTION_SCALE,
        use_default_offset=action_param == "mjlab",
      )
    },
    commands=commands,
    events={
      "rsi": EventTermCfg(
        func=reset_from_motion, mode="reset", params={"motion_files": files, "feature_flags": dict(flags)}
      )
    },
    rewards=rewards,
    terminations={
      "time_out": TerminationTermCfg(func=mjlab_terms.time_out, time_out=True),
      "illegal_contact": TerminationTermCfg(func=illegal_ground_contact),
    },
    curriculum={},
    metrics={},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="pelvis", distance=4.0,
      height=480, width=640,
    ),
    sim=SimulationCfg(
      nconmax=64,
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=episode_length_s,
    auto_reset=False,
    scale_rewards_by_dt=False,
  )


__all__ = [
  "JOINT_NAMES",
  "get_motion_lib",
  "make_amp_env_cfg",
  "link_state_obs",
  "amp_features_obs",
  "reset_from_motion",
  "illegal_ground_contact",
]
