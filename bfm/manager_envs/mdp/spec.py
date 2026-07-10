from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
import re

from omegaconf import OmegaConf

BFM_PACKAGE_NAME = "bfm"
LEGACY_PACKAGE_NAME = "humanoidverse"

BFMZERO_DEFAULT_MOTION_FILE = "bfm/data/lafan_29dof_10s-clipped.pkl"
BFMZERO_DEFAULT_ROBOT_CONFIG = "g1/g1_29dof_hard_waist_no_head"

BFMZERO_OBS_KEYS = ("state", "privileged_state", "last_action", "history_actor")
BFMZERO_ACTOR_KEYS = ("state", "last_action", "history_actor")
BFMZERO_BACKWARD_KEYS = ("state", "privileged_state")
BFMZERO_HISTORY_CONFIG = {
    "base_ang_vel": 4,
    "projected_gravity": 4,
    "dof_pos": 4,
    "dof_vel": 4,
    "actions": 4,
}
BFMZERO_HISTORY_ORDER = tuple(sorted(BFMZERO_HISTORY_CONFIG))
BFMZERO_BASE_ANG_VEL_OBS_SCALE = 1.0


@dataclass(frozen=True)
class BFMZeroRobotSpec:
    """Common robot contract used by the manager MDP/motion code."""

    config_name: str
    bfm_dir: Path
    dof_names: tuple[str, ...]
    body_names: tuple[str, ...]
    motion_body_names: tuple[str, ...]
    default_joint_angles: dict[str, float]
    effort_limits: tuple[float, ...]
    velocity_limits: tuple[float, ...]
    armatures: tuple[float, ...]
    joint_frictions: tuple[float, ...]
    stiffness_by_key: dict[str, float]
    damping_by_key: dict[str, float]
    action_scale: float
    action_clip_value: float
    normalize_action_to: float
    normalize_action_from: float
    action_rescale: bool
    usd_path: Path
    mjcf_path: Path
    motion_asset_root: Path
    motion_asset_file_name: str
    motion_urdf_file_name: str
    torso_name: str
    foot_name: str
    penalize_contacts_on: tuple[str, ...]
    randomize_link_body_names: tuple[str, ...]
    num_bodies: int
    ankle_roll_dof_names: tuple[str, ...] = ()
    asset_urdf_path: Path | None = None

    @property
    def num_actions(self) -> int:
        return len(self.dof_names)

    @property
    def observation_body_names(self) -> tuple[str, ...]:
        return self.motion_body_names

    @property
    def default_joint_pos(self) -> tuple[float, ...]:
        return tuple(float(self.default_joint_angles[name]) for name in self.dof_names)

    @property
    def action_obs_scale(self) -> float:
        if not self.normalize_action_to:
            return 1.0
        return float(self.normalize_action_to) / float(self.normalize_action_from)

    def p_gain_for_joint(self, joint_name: str) -> float:
        stem = joint_name.replace("_joint", "")
        for key, value in self.stiffness_by_key.items():
            if key == joint_name or key in stem or re.fullmatch(key, joint_name):
                return float(value)
        raise KeyError(f"No stiffness key in BFM-Zero config matches joint {joint_name!r}.")

    def d_gain_for_joint(self, joint_name: str) -> float:
        stem = joint_name.replace("_joint", "")
        for key, value in self.damping_by_key.items():
            if key == joint_name or key in stem or re.fullmatch(key, joint_name):
                return float(value)
        raise KeyError(f"No damping key in BFM-Zero config matches joint {joint_name!r}.")

    def manager_action_scale_by_joint(self) -> dict[str, float]:
        scales = {}
        for index, joint_name in enumerate(self.dof_names):
            scale = float(self.action_scale)
            if self.action_rescale:
                scale *= float(self.effort_limits[index]) / self.p_gain_for_joint(joint_name)
            scale *= self.action_obs_scale
            scales[joint_name] = scale
        return scales


def get_bfm_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str | Path, *, bfm_dir: Path | None = None) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    bfm_dir = bfm_dir or get_bfm_dir()
    repo_root = bfm_dir.parent
    raw = str(path)
    if raw in (BFM_PACKAGE_NAME, LEGACY_PACKAGE_NAME):
        return bfm_dir
    for package_name in (BFM_PACKAGE_NAME, LEGACY_PACKAGE_NAME):
        prefix = f"{package_name}/"
        if raw.startswith(prefix):
            return bfm_dir / raw[len(prefix) :]
    return repo_root / path


def as_tuple(values: Any, cast=float) -> tuple:
    if values is None:
        return ()
    return tuple(cast(value) for value in values)


_as_tuple = as_tuple


def robot_config_path(config_name: str | Path, *, bfm_dir: Path | None = None) -> Path:
    bfm_dir = bfm_dir or get_bfm_dir()
    config_path = Path(config_name)
    if config_path.suffix in {".yaml", ".yml"}:
        if config_path.is_absolute():
            return config_path
        if config_path.is_file():
            return config_path.resolve()
        robot_config_relative = bfm_dir / "config" / "robot" / config_path
        if robot_config_relative.is_file():
            return robot_config_relative
        return resolve_repo_path(config_path, bfm_dir=bfm_dir)
    return bfm_dir / "config" / "robot" / f"{config_name}.yaml"


def robot_config_name(config_name: str | Path, *, bfm_dir: Path | None = None) -> str:
    bfm_dir = bfm_dir or get_bfm_dir()
    config_path = robot_config_path(config_name, bfm_dir=bfm_dir)
    robot_config_dir = bfm_dir / "config" / "robot"
    try:
        return str(config_path.relative_to(robot_config_dir).with_suffix(""))
    except ValueError:
        return str(config_path)


def load_robot_config(config_name: str | Path):
    bfm_dir = get_bfm_dir()
    config_dir = bfm_dir / "config"
    robot_base = OmegaConf.load(config_dir / "robot" / "robot_base.yaml")
    robot_cfg = OmegaConf.load(robot_config_path(config_name, bfm_dir=bfm_dir))
    return OmegaConf.merge(robot_base, robot_cfg)


_load_robot_config = load_robot_config


def _xml_float_pair(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    parts = [float(part) for part in value.split()]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _load_xml_root(path: Path) -> ElementTree.Element | None:
    if not path.is_file():
        return None
    return ElementTree.parse(path).getroot()


def _mjcf_actuated_joint_names(root: ElementTree.Element | None) -> tuple[str, ...]:
    if root is None or root.tag != "mujoco":
        return ()
    names = [motor.get("joint") for motor in root.findall(".//actuator/motor")]
    return tuple(str(name) for name in names if name)


def _mjcf_body_names(root: ElementTree.Element | None) -> tuple[str, ...]:
    if root is None or root.tag != "mujoco":
        return ()
    return tuple(str(body.get("name")) for body in root.findall(".//worldbody//body") if body.get("name"))


def _mjcf_joint_maps(root: ElementTree.Element | None) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    effort: dict[str, float] = {}
    armature: dict[str, float] = {}
    friction: dict[str, float] = {}
    if root is None or root.tag != "mujoco":
        return effort, armature, friction
    for joint in root.findall(".//joint"):
        name = joint.get("name")
        if not name:
            continue
        if force_range := _xml_float_pair(joint.get("actuatorfrcrange")):
            effort[name] = max(abs(force_range[0]), abs(force_range[1]))
        if joint.get("armature") is not None:
            armature[name] = float(joint.get("armature"))
        if joint.get("frictionloss") is not None:
            friction[name] = float(joint.get("frictionloss"))
    for motor in root.findall(".//actuator/motor"):
        name = motor.get("joint")
        if not name:
            continue
        if ctrl_range := _xml_float_pair(motor.get("ctrlrange")):
            effort[name] = max(abs(ctrl_range[0]), abs(ctrl_range[1]))
    return effort, armature, friction


def _urdf_joint_maps(root: ElementTree.Element | None) -> tuple[dict[str, float], dict[str, float]]:
    effort: dict[str, float] = {}
    velocity: dict[str, float] = {}
    if root is None or root.tag != "robot":
        return effort, velocity
    for joint in root.findall(".//joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if not name or limit is None:
            continue
        if limit.get("effort") is not None:
            effort[name] = abs(float(limit.get("effort")))
        if limit.get("velocity") is not None:
            velocity[name] = abs(float(limit.get("velocity")))
    return effort, velocity


def _values_by_joint(
    configured: Any,
    joint_names: tuple[str, ...],
    inferred: dict[str, float],
    *,
    default: float | None = None,
    field_name: str,
) -> tuple[float, ...]:
    configured_values = as_tuple(configured, float)
    if len(configured_values) == len(joint_names):
        return configured_values
    if configured_values:
        raise ValueError(f"robot.{field_name} has length {len(configured_values)} but dof_names has length {len(joint_names)}.")
    missing = [name for name in joint_names if name not in inferred and default is None]
    if missing:
        raise ValueError(f"Cannot infer robot.{field_name} for joints: {missing}")
    return tuple(float(inferred.get(name, default)) for name in joint_names)


def robot_spec_kwargs(config_name: str | Path, robot: Any, *, bfm_dir: Path | None = None) -> dict[str, Any]:
    bfm_dir = bfm_dir or get_bfm_dir()

    asset_root = resolve_repo_path(robot.asset.asset_root, bfm_dir=bfm_dir)
    motion_asset_root = resolve_repo_path(robot.motion.asset.assetRoot, bfm_dir=bfm_dir)
    usd_file = robot.asset.get("usd_file")
    urdf_file = robot.asset.get("urdf_file")
    usd_path = asset_root / str(usd_file) if usd_file else asset_root / "__missing_robot_asset__.usd"
    asset_urdf_path = asset_root / str(urdf_file) if urdf_file else None
    mjcf_path = motion_asset_root / robot.motion.asset.assetFileName
    motion_urdf_path = motion_asset_root / robot.motion.asset.urdfFileName

    mjcf_root = _load_xml_root(mjcf_path)
    urdf_root = _load_xml_root(motion_urdf_path)
    if urdf_root is None and asset_urdf_path is not None:
        urdf_root = _load_xml_root(asset_urdf_path)

    mjcf_effort, mjcf_armature, mjcf_friction = _mjcf_joint_maps(mjcf_root)
    urdf_effort, urdf_velocity = _urdf_joint_maps(urdf_root)

    dof_names = as_tuple(robot.dof_names, str) or _mjcf_actuated_joint_names(mjcf_root)
    body_names = as_tuple(robot.body_names, str) or _mjcf_body_names(mjcf_root)
    motion_body_names = as_tuple(robot.motion.get("body_names", body_names), str) or body_names
    default_joint_angles_cfg = robot.init_state.get("default_joint_angles")
    default_joint_angles = (
        {str(k): float(v) for k, v in default_joint_angles_cfg.items()}
        if default_joint_angles_cfg is not None
        else {name: 0.0 for name in dof_names}
    )
    for name in dof_names:
        default_joint_angles.setdefault(name, 0.0)

    effort_limits = _values_by_joint(
        robot.dof_effort_limit_list,
        dof_names,
        {**mjcf_effort, **urdf_effort},
        field_name="dof_effort_limit_list",
    )
    velocity_limits = _values_by_joint(
        robot.dof_vel_limit_list,
        dof_names,
        urdf_velocity,
        field_name="dof_vel_limit_list",
    )
    armatures = _values_by_joint(
        robot.dof_armature_list,
        dof_names,
        mjcf_armature,
        default=0.0,
        field_name="dof_armature_list",
    )
    joint_frictions = _values_by_joint(
        robot.dof_joint_friction_list,
        dof_names,
        mjcf_friction,
        default=0.0,
        field_name="dof_joint_friction_list",
    )

    return {
        "config_name": robot_config_name(config_name, bfm_dir=bfm_dir),
        "bfm_dir": bfm_dir,
        "dof_names": dof_names,
        "body_names": body_names,
        "motion_body_names": motion_body_names,
        "default_joint_angles": default_joint_angles,
        "effort_limits": effort_limits,
        "velocity_limits": velocity_limits,
        "armatures": armatures,
        "joint_frictions": joint_frictions,
        "stiffness_by_key": {str(k): float(v) for k, v in robot.control.stiffness.items()},
        "damping_by_key": {str(k): float(v) for k, v in robot.control.damping.items()},
        "action_scale": float(robot.control.action_scale),
        "action_clip_value": float(robot.control.action_clip_value),
        "normalize_action_to": float(robot.control.normalize_action_to),
        "normalize_action_from": float(robot.control.normalize_action_from),
        "action_rescale": bool(robot.control.action_rescale),
        "usd_path": usd_path,
        "mjcf_path": mjcf_path,
        "motion_asset_root": motion_asset_root,
        "motion_asset_file_name": str(robot.motion.asset.assetFileName),
        "motion_urdf_file_name": str(robot.motion.asset.urdfFileName),
        "torso_name": str(robot.torso_name),
        "foot_name": str(robot.foot_name),
        "penalize_contacts_on": as_tuple(robot.penalize_contacts_on, str),
        "randomize_link_body_names": as_tuple(robot.get("randomize_link_body_names", robot.body_names), str),
        "num_bodies": len(body_names) if not int(robot.num_bodies or 0) or not robot.body_names else int(robot.num_bodies),
        "ankle_roll_dof_names": as_tuple(robot.get("ankle_roll_dof_names", ()), str),
        "asset_urdf_path": asset_urdf_path,
    }


def load_bfmzero_robot_spec(config_name: str | Path = BFMZERO_DEFAULT_ROBOT_CONFIG) -> BFMZeroRobotSpec:
    cfg = load_robot_config(config_name)
    return BFMZeroRobotSpec(**robot_spec_kwargs(config_name, cfg.robot, bfm_dir=get_bfm_dir()))


def assert_robot_spec_consistent(spec: BFMZeroRobotSpec, *, expected_num_actions: int | None = None) -> None:
    if expected_num_actions is not None and spec.num_actions != expected_num_actions:
        raise AssertionError(f"Expected {expected_num_actions} BFM-Zero actions, got {spec.num_actions}.")
    for name, values in {
        "effort_limits": spec.effort_limits,
        "velocity_limits": spec.velocity_limits,
        "armatures": spec.armatures,
        "joint_frictions": spec.joint_frictions,
        "default_joint_pos": spec.default_joint_pos,
    }.items():
        if len(values) != spec.num_actions:
            raise AssertionError(f"{name} has length {len(values)} but dof_names has length {spec.num_actions}.")
    if spec.body_names != spec.motion_body_names:
        raise AssertionError("robot.body_names and robot.motion.body_names must stay in the same order.")
    if len(spec.body_names) != spec.num_bodies:
        raise AssertionError(
            f"robot.num_bodies={spec.num_bodies} but body_names has length {len(spec.body_names)}."
        )
    missing_randomize_bodies = [name for name in spec.randomize_link_body_names if name not in spec.body_names]
    if missing_randomize_bodies:
        raise AssertionError(f"randomize_link_body_names contains bodies not in body_names: {missing_randomize_bodies}")
    missing_ankle_roll_joints = [name for name in spec.ankle_roll_dof_names if name not in spec.dof_names]
    if missing_ankle_roll_joints:
        raise AssertionError(f"ankle_roll_dof_names contains joints not in dof_names: {missing_ankle_roll_joints}")
    if not spec.usd_path.is_file() and (spec.asset_urdf_path is None or not spec.asset_urdf_path.is_file()):
        raise FileNotFoundError(f"Robot USD not found: {spec.usd_path}")
    if not spec.mjcf_path.is_file():
        raise FileNotFoundError(f"Motion MJCF not found: {spec.mjcf_path}")


def assert_model_matches_bfmzero_contract(
    model: Any,
    obs: dict[str, Any] | None = None,
    *,
    expected_action_dim: int | None = None,
) -> None:
    action_dim = int(getattr(model, "action_dim", -1))
    if expected_action_dim is not None and action_dim != int(expected_action_dim):
        raise AssertionError(f"Checkpoint action_dim must be {int(expected_action_dim)}, got {action_dim}.")
    z_dim = int(model.cfg.archi.z_dim)
    if z_dim != 256:
        raise AssertionError(f"Checkpoint z_dim must be 256, got {z_dim}.")
    actor_keys = tuple(model.cfg.archi.actor.input_filter.key)
    backward_keys = tuple(model.cfg.archi.b.input_filter.key)
    if actor_keys != BFMZERO_ACTOR_KEYS:
        raise AssertionError(f"Actor keys mismatch: {actor_keys} != {BFMZERO_ACTOR_KEYS}")
    if backward_keys != BFMZERO_BACKWARD_KEYS:
        raise AssertionError(f"Backward keys mismatch: {backward_keys} != {BFMZERO_BACKWARD_KEYS}")
    if obs is None:
        return
    missing = [key for key in BFMZERO_OBS_KEYS if key not in obs]
    if missing:
        raise AssertionError(f"Manager observation is missing checkpoint keys: {missing}")
    if hasattr(model, "obs_space"):
        for key in BFMZERO_OBS_KEYS:
            expected = tuple(model.obs_space[key].shape)
            actual = tuple(obs[key].shape[1:])
            if actual != expected:
                raise AssertionError(f"Observation {key!r} shape mismatch: {actual} != {expected}")

__all__ = [
    "BFMZERO_ACTOR_KEYS",
    "BFMZERO_BACKWARD_KEYS",
    "BFMZERO_BASE_ANG_VEL_OBS_SCALE",
    "BFMZERO_DEFAULT_MOTION_FILE",
    "BFMZERO_DEFAULT_ROBOT_CONFIG",
    "BFMZERO_HISTORY_CONFIG",
    "BFMZERO_HISTORY_ORDER",
    "BFMZERO_OBS_KEYS",
    "BFMZeroRobotSpec",
    "as_tuple",
    "assert_model_matches_bfmzero_contract",
    "assert_robot_spec_consistent",
    "get_bfm_dir",
    "load_robot_config",
    "load_bfmzero_robot_spec",
    "resolve_repo_path",
    "robot_config_name",
    "robot_config_path",
    "robot_spec_kwargs",
]
