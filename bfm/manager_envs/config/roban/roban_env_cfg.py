from __future__ import annotations

from pathlib import Path

import isaaclab.envs.mdp as isaac_mdp
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from bfm.manager_envs.config.env_cfg import (
    BFMZeroActionsCfg,
    BFMZeroEventCfg,
    BFMZeroManagerEnvCfg as BFMZeroBaseManagerEnvCfg,
    BFMZeroRewardsCfg,
    apply_bfmzero_runtime_to_manager_cfg,
    body_cfg,
    build_bfmzero_manager_env_from_cfg,
    contact_cfg,
)
from bfm.manager_envs.mdp.robot_runtime import BFMZeroRobotRuntimeCfg
from bfm.manager_envs.robots.roban_s22 import (
    RobanS22_ACTION_DOF_NAMES,
    RobanS22_ACTION_OBS_SCALE,
    RobanS22_ACTION_SCALE_BY_JOINT,
    RobanS22_CYLINDER_CFG,
    RobanS22_EFFORT_LIMITS,
    RobanS22_VELOCITY_LIMITS,
)

BFMZERO_DEFAULT_MOTION_FILE = "/home/thl/wt_wbc/BFM-Zero-ManagerOnly/bfm/data/roban/npz_10s"
BFMZERO_ROBOT_CONFIG = "roban/roban"
BFMZERO_BASE_ANG_VEL_OBS_SCALE = 1.0

ROBAN_DOF_NAMES = RobanS22_ACTION_DOF_NAMES
ROBAN_BODY_NAMES = (
    "base_link",
    "leg_l1_link",
    "leg_l2_link",
    "leg_l3_link",
    "leg_l4_link",
    "leg_l5_link",
    "leg_l6_link",
    "leg_r1_link",
    "leg_r2_link",
    "leg_r3_link",
    "leg_r4_link",
    "leg_r5_link",
    "leg_r6_link",
    "waist_yaw_link",
    "zarm_l1_link",
    "zarm_l2_link",
    "zarm_l3_link",
    "zarm_l4_link",
    "zarm_r1_link",
    "zarm_r2_link",
    "zarm_r3_link",
    "zarm_r4_link",
    "zhead_1_link",
    "zhead_2_link",
)
ROBAN_MOTION_BODY_NAMES = ROBAN_BODY_NAMES
ROBAN_ANKLE_ROLL_DOF_NAMES = ("leg_l6_joint", "leg_r6_joint")
ROBAN_FEET_BODY_NAMES = ("leg_l6_link", "leg_r6_link")
ROBAN_PENALIZED_CONTACT_BODY_NAMES = (
    "base_link",
    "zarm_l1_link",
    "zarm_l2_link",
    "zarm_l3_link",
    "zarm_l4_link",
    "zarm_r1_link",
    "zarm_r2_link",
    "zarm_r3_link",
    "zarm_r4_link",
    "leg_l1_link",
    "leg_l2_link",
    "leg_l3_link",
    "leg_l4_link",
    "leg_l5_link",
    "leg_l6_link",
    "leg_r1_link",
    "leg_r2_link",
    "leg_r3_link",
    "leg_r4_link",
    "leg_r5_link",
    "leg_r6_link",
)
ROBAN_RANDOMIZE_LINK_BODY_NAMES = (
    "base_link",
    "waist_yaw_link",
    "leg_l1_link",
    "leg_l2_link",
    "leg_l3_link",
    "leg_l4_link",
    "leg_r1_link",
    "leg_r2_link",
    "leg_r3_link",
    "leg_r4_link",
)
ROBAN_TORSO_NAME = "waist_yaw_link"

ROBAN_ACTION_OBS_SCALE = RobanS22_ACTION_OBS_SCALE
ROBAN_ACTION_CLIP_VALUE = 5.0
ROBAN_NORMALIZE_ACTION_FROM = 1.0
ROBAN_ACTION_SCALE_BY_JOINT = RobanS22_ACTION_SCALE_BY_JOINT
ROBAN_EFFORT_LIMITS = RobanS22_EFFORT_LIMITS
ROBAN_VELOCITY_LIMITS = RobanS22_VELOCITY_LIMITS


ROBAN_RUNTIME_CFG = BFMZeroRobotRuntimeCfg(
    dof_names=ROBAN_DOF_NAMES,
    body_names=ROBAN_BODY_NAMES,
    motion_body_names=ROBAN_MOTION_BODY_NAMES,
    action_obs_scale=ROBAN_ACTION_OBS_SCALE,
    action_clip_value=ROBAN_ACTION_CLIP_VALUE,
    normalize_action_from=ROBAN_NORMALIZE_ACTION_FROM,
    base_ang_vel_obs_scale=BFMZERO_BASE_ANG_VEL_OBS_SCALE,
)


def _all_joint_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(ROBAN_DOF_NAMES), preserve_order=True)


@configclass
class RobanActionsCfg(BFMZeroActionsCfg):
    joint_pos = isaac_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(ROBAN_DOF_NAMES),
        preserve_order=True,
        use_default_offset=True,
        scale=ROBAN_ACTION_SCALE_BY_JOINT,
    )


@configclass
class RobanRewardsCfg(BFMZeroRewardsCfg):
    def __post_init__(self):
        all_joints = _all_joint_cfg()
        feet = list(ROBAN_FEET_BODY_NAMES)
        self.penalty_torques.params["asset_cfg"] = all_joints
        self.penalty_action_rate.params.update(
            action_scale=ROBAN_ACTION_OBS_SCALE,
            action_clip_value=ROBAN_ACTION_CLIP_VALUE,
        )
        self.limits_dof_pos.params["asset_cfg"] = all_joints
        self.limits_torque.params.update(asset_cfg=all_joints, effort_limits=ROBAN_EFFORT_LIMITS)
        self.limits_dof_vel.params.update(asset_cfg=all_joints, velocity_limits=ROBAN_VELOCITY_LIMITS)
        self.penalty_undesired_contact.params["sensor_cfg"] = contact_cfg(list(ROBAN_PENALIZED_CONTACT_BODY_NAMES))
        self.penalty_feet_ori.params.update(sensor_cfg=contact_cfg(feet), asset_cfg=body_cfg(feet))
        self.penalty_ankle_roll.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            joint_names=list(ROBAN_ANKLE_ROLL_DOF_NAMES),
            preserve_order=True,
        )
        self.feet_heading_alignment.params["asset_cfg"] = body_cfg(feet)
        self.penalty_slippage.params.update(sensor_cfg=contact_cfg(feet), asset_cfg=body_cfg(feet))


@configclass
class RobanEventCfg(BFMZeroEventCfg):
    def __post_init__(self):
        self.randomize_link_mass.params["asset_cfg"] = body_cfg(list(ROBAN_RANDOMIZE_LINK_BODY_NAMES))
        self.randomize_base_com.params["asset_cfg"] = body_cfg([ROBAN_TORSO_NAME])
        self.randomize_default_dof_pos.params["asset_cfg"] = _all_joint_cfg()


@configclass
class BFMZeroManagerEnvCfg(BFMZeroBaseManagerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions = RobanActionsCfg()
        self.rewards = RobanRewardsCfg()
        self.scene.robot = RobanS22_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.commands.motion.robot_config = BFMZERO_ROBOT_CONFIG
        self.commands.motion.robot_runtime = ROBAN_RUNTIME_CFG
        self.observations.policy.state.params["base_ang_vel_obs_scale"] = BFMZERO_BASE_ANG_VEL_OBS_SCALE
        self.observations.policy.privileged_state.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            body_names=list(ROBAN_BODY_NAMES),
            preserve_order=True,
        )


def build_bfmzero_manager_env(
    *,
    num_envs: int = 1,
    device: str = "cuda:0",
    motion_file: str | Path = BFMZERO_DEFAULT_MOTION_FILE,
    robot_config: str = BFMZERO_ROBOT_CONFIG,
    default_motion_id: int = 0,
    episode_length_s: float = 10.0,
    training_randomize_motions: bool = False,
    training_max_num_seqs: int | None = None,
    base_ang_vel_obs_scale: float | None = None,
    enable_domain_randomization: bool = False,
    render_mode: str | None = None,
) -> ManagerBasedRLEnv:
    del robot_config
    cfg = BFMZeroManagerEnvCfg()
    if enable_domain_randomization:
        cfg.events = RobanEventCfg()
    apply_bfmzero_runtime_to_manager_cfg(
        cfg,
        num_envs=num_envs,
        device=device,
        motion_file=motion_file,
        default_motion_id=default_motion_id,
        episode_length_s=episode_length_s,
        training_randomize_motions=training_randomize_motions,
        training_max_num_seqs=training_max_num_seqs,
        base_ang_vel_obs_scale=base_ang_vel_obs_scale,
    )
    return build_bfmzero_manager_env_from_cfg(
        cfg,
        render_mode=render_mode,
        domain_randomization_enabled=enable_domain_randomization,
    )
