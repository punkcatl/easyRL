"""SuperMimic motion-tracking task: mjlab's G1 BeyondMimic task modified per paper Appendix A.

Changes relative to ``mjlab.tasks.tracking`` (BeyondMimic):

- Reward (Table A.2): self-collision penalty removed; joint-limit weight -10 → -2;
  body velocities compared in the robot heading frame (official ``mjlab_research`` terms).
- Termination: only root height ``|e_pz| > 0.25 m`` and tilt ``e_tilt > 0.8``;
  no end-effector termination. The root body is the pelvis (paper: "root
  (pelvis)"), so the motion anchor is moved from ``torso_link`` to ``pelvis``.
- Domain randomization (Table A.3): friction, joint calibration offsets, torso
  COM offset. BeyondMimic's root-velocity pushes are removed.
- Actor observation (Table A.1): proprioception only, with the listed uniform
  sensor noise and a history of the last 10 frames.
- Extra groups: ``full_state`` (noise-free state for the world model) and
  ``goal`` (K = 10 future reference frames).
- Motion library: the motion command accepts many clips (``MultiClipMotionCommand``);
  an episode is truncated on its clip's last frame (``motion_end``, as in the official
  ``mjlab_research`` task), so time never runs into the next clip.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from g1_supermimic.task import observations as obs
from g1_supermimic.task import rewards as sm_rewards
from g1_supermimic.task.motion_library import MultiClipMotionCommandCfg, motion_end

# Paper Table A.2: tracking terms, name -> (weight, std). Shared with the analytic reward head.
TRACKING_REWARD_TERMS: dict[str, tuple[float, float]] = {
  "motion_body_pos": (1.0, 0.3),
  "motion_body_ori": (1.0, 0.4),
  "motion_body_lin_vel": (1.0, 1.0),
  "motion_body_ang_vel": (1.0, 3.14),
  "motion_global_root_pos": (0.5, 0.3),
  "motion_global_root_ori": (0.5, 0.4),
}
ACTION_RATE_WEIGHT = -0.1
JOINT_LIMIT_WEIGHT = -2.0

# Paper Appendix A termination thresholds.
ROOT_HEIGHT_THRESHOLD = 0.25
ROOT_TILT_THRESHOLD = 0.8

# Paper Table A.1: per-dimension uniform noise half-widths, in the table's order.
ACTOR_OBS_NOISE: dict[str, float] = {
  "joint_pos": 0.01,
  "joint_vel": 0.5,
  "base_ang_vel": 0.2,
  "projected_gravity": 0.05,
  "actions": 0.0,
}
ACTOR_HISTORY_LENGTH = 10

DR_EVENTS = ("foot_friction", "base_com", "encoder_bias")

# Contact / constraint capacity per world. mjlab's tracking G1 uses nconmax=35,
# njmax=250, which overflows when a G1 falls and lies on the ground (mujoco-warp:
# "broadphase overflow"). Worst case over 400 random lying poses in MuJoCo: 96
# contacts, 370 constraint rows; we allocate with margin.
SIM_NCONMAX = 128
SIM_NJMAX = 512


def _actor_group() -> ObservationGroupCfg:
  funcs = {
    "joint_pos": (mdp.joint_pos_rel, {"biased": True}),
    "joint_vel": (mdp.joint_vel_rel, {}),
    "base_ang_vel": (mdp.builtin_sensor, {"sensor_name": "robot/imu_ang_vel"}),
    "projected_gravity": (mdp.projected_gravity, {}),
    "actions": (mdp.last_action, {}),
  }
  terms = {}
  for name, half in ACTOR_OBS_NOISE.items():
    func, params = funcs[name]
    kwargs: dict = {"func": func}
    if params:
      kwargs["params"] = params
    if half > 0:
      kwargs["noise"] = Unoise(n_min=-half, n_max=half)
    terms[name] = ObservationTermCfg(**kwargs)
  return ObservationGroupCfg(
    terms=terms,
    concatenate_terms=True,
    enable_corruption=True,
    history_length=ACTOR_HISTORY_LENGTH,
    flatten_history_dim=True,
  )


def _full_state_group() -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=obs.root_pos),
      "root_quat": ObservationTermCfg(func=obs.root_quat),
      "joint_pos": ObservationTermCfg(func=obs.joint_pos),
      "root_lin_vel": ObservationTermCfg(func=obs.root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=obs.root_ang_vel),
      "joint_vel": ObservationTermCfg(func=obs.joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _goal_group() -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(func=obs.motion_command_window),
      "motion_anchor_pos_b": ObservationTermCfg(func=obs.motion_anchor_pos_b),
      "motion_anchor_ori_b": ObservationTermCfg(func=obs.motion_anchor_ori_b),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def supermimic_tracking_env_cfg(
  motion_file: str | list[str], num_envs: int = 4096, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """G1 tracking task per paper Appendix A.

  ``motion_file``: one npz (mjlab ``csv_to_npz`` layout), a list of npz, a directory or a glob.
  """
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  cfg.scene.num_envs = num_envs
  cfg.sim.nconmax = SIM_NCONMAX
  cfg.sim.njmax = SIM_NJMAX

  base = cfg.commands["motion"]
  fields = {f: getattr(base, f) for f in base.__dataclass_fields__}
  fields.update(motion_file=motion_file, anchor_body_name="pelvis")
  motion_cmd = MultiClipMotionCommandCfg(**fields)
  cfg.commands["motion"] = motion_cmd
  assert motion_cmd.body_names[0] == "pelvis"

  # Rewards (Table A.2).
  cfg.rewards.pop("self_collisions", None)
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "self_collision")
  for name, (weight, std) in TRACKING_REWARD_TERMS.items():
    cfg.rewards[name].weight = weight
    cfg.rewards[name].params["std"] = std
  # Body velocities are compared after aligning the reference to the robot heading
  # (official mjlab_research terms), consistent with the re-anchored body poses.
  cfg.rewards["motion_body_lin_vel"].func = sm_rewards.motion_relative_body_linear_velocity_error_exp
  cfg.rewards["motion_body_ang_vel"].func = sm_rewards.motion_relative_body_angular_velocity_error_exp
  cfg.rewards["action_rate_l2"].weight = ACTION_RATE_WEIGHT
  cfg.rewards["joint_limit"].weight = JOINT_LIMIT_WEIGHT

  # Terminations (Appendix A).
  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["motion_end"] = TerminationTermCfg(
    func=motion_end, time_out=True, params={"command_name": "motion"}
  )
  cfg.terminations["anchor_pos"].params["threshold"] = ROOT_HEIGHT_THRESHOLD
  cfg.terminations["anchor_ori"].params["threshold"] = ROOT_TILT_THRESHOLD

  # Domain randomization (Table A.3); drop root-velocity pushes.
  cfg.events = {k: v for k, v in cfg.events.items() if k in DR_EVENTS}

  # Observations (Table A.1 + world-model groups). The critic group stays as in
  # BeyondMimic for the PPO-Sim baseline.
  cfg.observations["actor"] = _actor_group()
  cfg.observations["full_state"] = _full_state_group()
  cfg.observations["goal"] = _goal_group()
  if play:
    cfg.observations["actor"].enable_corruption = False
  return cfg
