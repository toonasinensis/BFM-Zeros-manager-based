from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from bfm.manager_envs.robots.actuator import DelayedImplicitActuatorCfg

ASSET_DIR = Path(__file__).resolve().parents[2] / "data" / "robots"

RobanS22_ACTION_DOF_NAMES = (
    "leg_l1_joint",
    "leg_l2_joint",
    "leg_l3_joint",
    "leg_l4_joint",
    "leg_l5_joint",
    "leg_l6_joint",
    "leg_r1_joint",
    "leg_r2_joint",
    "leg_r3_joint",
    "leg_r4_joint",
    "leg_r5_joint",
    "leg_r6_joint",
    "waist_yaw_joint",
    "zarm_l1_joint",
    "zarm_l2_joint",
    "zarm_l3_joint",
    "zarm_l4_joint",
    "zarm_r1_joint",
    "zarm_r2_joint",
    "zarm_r3_joint",
    "zarm_r4_joint",
)
RobanS22_ACTION_SCALE = 0.25
RobanS22_ACTION_OBS_SCALE = 5.0
RobanS22_ACTION_RESCALE = True


# ============================================================
# Motor armature parameters for RobanS2.2 (biped_s17)
# ============================================================
# NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
# DAMPING_RATIO = 2.0
#
# Motor types based on URDF effort limits:
#   - 150N motors  (leg_l/r 1,2,4):  Large leg actuators
#   - 80N  motor   (waist_yaw):      Waist actuator
#   - 70N  motors  (leg_l/r 3):      Leg yaw actuators
#   - 74N  motors  (leg_l/r 5,6):    Ankle actuators
#   - 37N  motors  (zarm_l/r 2,3,4): Arm actuators
#   - 14.1N motors (zarm_l/r 1):     Arm shoulder
#   - 12N  motor   (zhead_2):        Head pitch
#   - 1.5N motor   (zhead_1):        Head yaw
# ============================================================


# RobanS22_CYLINDER_CFG is the configuration for the RobanS22 robot.
# It contains:
# - Basic URDF settings
# - Initial state: joint positions and velocities
# - Soft joint pos limit factor: factor to scale the joint positions
# - Actuators: configuration for the actuators
RobanS22_CYLINDER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,
        asset_path=str(ASSET_DIR / "roban_s22/urdf/biped_s17_hands.urdf"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        rot=(1, 0.0, 0.0, 0.0),
        joint_pos={
            "waist_yaw_joint": 0.0,
            "leg_l1_joint": 0.0,
            "leg_l2_joint": 0.0,
            "leg_l3_joint": 0.0,
            "leg_l4_joint": 0.0,
            "leg_l5_joint": 0.0,
            "leg_l6_joint": 0.0,
            "leg_r1_joint": 0.0,
            "leg_r2_joint": 0.0,
            "leg_r3_joint": 0.0,
            "leg_r4_joint": 0.0,
            "leg_r5_joint": 0.0,
            "leg_r6_joint": 0.0,
            "zarm_l1_joint": 0.0,
            "zarm_l2_joint": 0.0,
            "zarm_l3_joint": 0.0,
            "zarm_l4_joint": 0.0,
            "zarm_r1_joint": 0.0,
            "zarm_r2_joint": 0.0,
            "zarm_r3_joint": 0.0,
            "zarm_r4_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "motor": DelayedImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "leg_.*",
                "zarm_.*",
            ],
            effort_limit_sim={
                "waist_yaw_joint": 80.0,
                "leg_l1_joint": 150.0,
                "leg_l2_joint": 150.0,
                "leg_l3_joint": 70.0,
                "leg_l4_joint": 150.0,
                "leg_l5_joint": 74.0,
                "leg_l6_joint": 74.0,
                "leg_r1_joint": 150.0,
                "leg_r2_joint": 150.0,
                "leg_r3_joint": 70.0,
                "leg_r4_joint": 150.0,
                "leg_r5_joint": 74.0,
                "leg_r6_joint": 74.0,
                "zarm_l1_joint": 14.1,
                "zarm_l2_joint": 37.0,
                "zarm_l3_joint": 37.0,
                "zarm_l4_joint": 37.0,
                "zarm_r1_joint": 14.1,
                "zarm_r2_joint": 37.0,
                "zarm_r3_joint": 37.0,
                "zarm_r4_joint": 37.0,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 12.0,
                "leg_l1_joint": 14.6,
                "leg_l2_joint": 14.6,
                "leg_l3_joint": 12.0,
                "leg_l4_joint": 14.6,
                "leg_l5_joint": 17.0,
                "leg_l6_joint": 17.0,
                "leg_r1_joint": 14.6,
                "leg_r2_joint": 14.6,
                "leg_r3_joint": 12.0,
                "leg_r4_joint": 14.6,
                "leg_r5_joint": 17.0,
                "leg_r6_joint": 17.0,
                "zarm_l1_joint": 10.5,
                "zarm_l2_joint": 15.0,
                "zarm_l3_joint": 15.0,
                "zarm_l4_joint": 15.0,
                "zarm_r1_joint": 10.5,
                "zarm_r2_joint": 15.0,
                "zarm_r3_joint": 15.0,
                "zarm_r4_joint": 15.0,
            },
            stiffness={
                "waist_yaw_joint": 40.1792,
                "leg_l1_joint": 90.1792,
                "leg_l2_joint": 150.0984,
                "leg_l3_joint": 40.1792,
                "leg_l4_joint": 150.0984,
                "leg_l5_joint": 34.2506,
                "leg_l6_joint": 34.2506,
                "leg_r1_joint": 90.1792,
                "leg_r2_joint": 150.0984,
                "leg_r3_joint": 40.1792,
                "leg_r4_joint": 150.0984,
                "leg_r5_joint": 34.2506,
                "leg_r6_joint": 34.2506,
                "zarm_l1_joint": 14.2506,
                "zarm_l2_joint": 14.2506,
                "zarm_l3_joint": 14.2506,
                "zarm_l4_joint": 14.2506,
                "zarm_r1_joint": 14.2506,
                "zarm_r2_joint": 14.2506,
                "zarm_r3_joint": 14.2506,
                "zarm_r4_joint": 14.2506,
            },
            damping={
                "waist_yaw_joint": 3.5579,
                "leg_l1_joint": 3.5579,
                "leg_l2_joint": 8.3088,
                "leg_l3_joint": 3.5579,
                "leg_l4_joint": 8.3088,
                "leg_l5_joint": 2.9072,
                "leg_l6_joint": 2.9072,
                "leg_r1_joint": 3.5579,
                "leg_r2_joint": 8.3088,
                "leg_r3_joint": 3.5579,
                "leg_r4_joint": 8.3088,
                "leg_r5_joint": 2.9072,
                "leg_r6_joint": 2.9072,
                "zarm_l1_joint": 1.9072,
                "zarm_l2_joint": 1.9072,
                "zarm_l3_joint": 1.9072,
                "zarm_l4_joint": 1.9072,
                "zarm_r1_joint": 1.9072,
                "zarm_r2_joint": 1.9072,
                "zarm_r3_joint": 1.9072,
                "zarm_r4_joint": 1.9072,
            },
            armature={
                "waist_yaw_joint": 0.03178707,
                "leg_l1_joint": 0.0493,
                "leg_l2_joint": 0.0493,
                "leg_l3_joint": 0.03178707,
                "leg_l4_joint": 0.0493,
                "leg_l5_joint": 0.036,
                "leg_l6_joint": 0.036,
                "leg_r1_joint": 0.0493,
                "leg_r2_joint": 0.0493,
                "leg_r3_joint": 0.03178707,
                "leg_r4_joint": 0.0493,
                "leg_r5_joint": 0.036,
                "leg_r6_joint": 0.036,
                "zarm_l1_joint": 0.015,
                "zarm_l2_joint": 0.018,
                "zarm_l3_joint": 0.018,
                "zarm_l4_joint": 0.018,
                "zarm_r1_joint": 0.015,
                "zarm_r2_joint": 0.018,
                "zarm_r3_joint": 0.018,
                "zarm_r4_joint": 0.018,
            },
            friction=0,
            min_delay=0,
            max_delay=4,
        ),
    },
)


def _dict_value_for_joint(values: dict[str, float] | float, joint_name: str) -> float:
    if isinstance(values, dict):
        return float(values[joint_name])
    return float(values)


def _motor_values(attribute_name: str) -> dict[str, float]:
    motor_cfg = RobanS22_CYLINDER_CFG.actuators["motor"]
    values = getattr(motor_cfg, attribute_name)
    if not isinstance(values, dict):
        values = {joint_name: float(values) for joint_name in RobanS22_ACTION_DOF_NAMES}
    return dict(values)


def _ordered_values(values: dict[str, float]) -> tuple[float, ...]:
    return tuple(float(values[joint_name]) for joint_name in RobanS22_ACTION_DOF_NAMES)


def _action_scale_by_joint() -> dict[str, float]:
    effort_limits = _motor_values("effort_limit_sim")
    stiffness = _motor_values("stiffness")
    scales = {}
    for joint_name in RobanS22_ACTION_DOF_NAMES:
        scale = float(RobanS22_ACTION_SCALE)
        if RobanS22_ACTION_RESCALE:
            scale *= _dict_value_for_joint(effort_limits, joint_name) / _dict_value_for_joint(stiffness, joint_name)
        scale *= RobanS22_ACTION_OBS_SCALE
        scales[joint_name] = scale
    return scales


RobanS22_ACTION_SCALE_BY_JOINT = _action_scale_by_joint()
RobanS22_EFFORT_LIMITS = _ordered_values(_motor_values("effort_limit_sim"))
RobanS22_VELOCITY_LIMITS = _ordered_values(_motor_values("velocity_limit_sim"))
