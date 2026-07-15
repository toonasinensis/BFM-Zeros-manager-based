from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
import numpy as np
import torch
from torch.utils._pytree import tree_map

from bfm.agents.fb.model import FBModel
from bfm.agents.fb_cpr.model import FBcprModel
from bfm.agents.fb_cpr_aux.model import FBcprAuxModel
from bfm.manager_envs.mdp.spec import (
    BFMZERO_BASE_ANG_VEL_OBS_SCALE,
    BFMZERO_DEFAULT_MOTION_FILE,
    assert_model_matches_bfmzero_contract,
    resolve_repo_path,
)

DEFAULT_MODEL_FOLDER = Path("/home/thl/wt_wbc/BFM-Zero/results/results/bfmzero-isaac1")
DEFAULT_ROBOT_CONFIG = "g1/g1_29dof_hard_waist_no_head"
MODEL_NAME_TO_CLASS = {
    "FBModel": FBModel,
    "FBcprModel": FBcprModel,
    "FBcprAuxModel": FBcprAuxModel,
}


@dataclass
class _KeyboardPushHook:
    """Translate a viewer key press into a one-shot push request."""

    key: str
    pending: int = 0
    subscription: object | None = None

    def install(self) -> None:
        import carb
        import omni.appwindow

        key_name = self.key.strip().upper()
        keyboard_key = getattr(carb.input.KeyboardInput, key_name, None)
        if keyboard_key is None:
            raise ValueError(f"Unknown keyboard key {self.key!r}; use a carb KeyboardInput name such as P or SPACE.")
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        input_interface = carb.input.acquire_input_interface()

        def on_keyboard_event(event, *_args):
            if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input == keyboard_key:
                self.pending += 1
            return True

        self.subscription = input_interface.subscribe_to_keyboard_events(keyboard, on_keyboard_event)
        print(f"Keyboard push enabled: key={key_name}", flush=True)

    def consume(self) -> bool:
        if self.pending <= 0:
            return False
        self.pending -= 1
        return True

    def close(self) -> None:
        if self.subscription is not None:
            try:
                self.subscription.unsubscribe()
            except AttributeError:
                pass
            self.subscription = None


def _resolve_checkpoint(model_folder: Path, checkpoint_dir: Path | None) -> Path:
    checkpoint = Path(checkpoint_dir) if checkpoint_dir is not None else Path(model_folder) / "checkpoint"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")
    return checkpoint


def _resolve_motion_candidate(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    resolved = resolve_repo_path(path)
    if resolved.exists():
        return resolved
    raw = str(path)
    if raw.startswith("humanoidverse/"):
        legacy_root = os.environ.get("BFMZERO_HUMANOIDVERSE_REPO")
        candidates = []
        if legacy_root:
            candidates.append(Path(legacy_root).expanduser() / raw)
        candidates.append(Path("/home/zhangqiqi/Downloads/bfm-leju") / raw)
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
    return resolved


def _resolve_motion_file(model_folder: Path, data_path: Path | None) -> Path:
    if data_path is not None:
        return Path(data_path).expanduser().resolve()
    config_path = Path(model_folder) / "config.json"
    if config_path.exists():
        with config_path.open("r") as f:
            config = json.load(f)
        configured = config.get("env", {}).get("lafan_tail_path")
        if configured:
            path = _resolve_motion_candidate(configured)
            if path.exists():
                return path
    return resolve_repo_path(BFMZERO_DEFAULT_MOTION_FILE)


def _resolve_robot_config(model_folder: Path, robot_config: str | None) -> str:
    if robot_config:
        return robot_config
    config_path = Path(model_folder) / "config.json"
    if config_path.exists():
        with config_path.open("r") as f:
            config = json.load(f)
        configured = config.get("env", {}).get("robot_config")
        if configured:
            return str(configured)
    return DEFAULT_ROBOT_CONFIG


def _resolve_base_ang_vel_obs_scale(model_folder: Path, base_ang_vel_obs_scale: float | None) -> float:
    if base_ang_vel_obs_scale is not None:
        return float(base_ang_vel_obs_scale)
    config_path = Path(model_folder) / "config.json"
    if config_path.exists():
        with config_path.open("r") as f:
            config = json.load(f)
        configured = config.get("env", {}).get("base_ang_vel_obs_scale")
        if configured is not None:
            return float(configured)
    return float(BFMZERO_BASE_ANG_VEL_OBS_SCALE)


def _training_env_config(model_folder: Path) -> dict:
    config_path = Path(model_folder) / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r") as f:
        config = json.load(f)
    env_cfg = config.get("env", {})
    return env_cfg if isinstance(env_cfg, dict) else {}


def _print_inference_consistency(
    *,
    model_folder: Path,
    motion_file: Path,
    robot_config: str,
    base_ang_vel_obs_scale: float,
) -> None:
    env_cfg = _training_env_config(model_folder)
    if not env_cfg:
        print(f"Training config not found or has no env section: {model_folder / 'config.json'}", flush=True)
        return

    trained_motion = env_cfg.get("lafan_tail_path")
    trained_robot = env_cfg.get("robot_config")
    trained_base_ang_vel = env_cfg.get("base_ang_vel_obs_scale")
    trained_motion_resolved = _resolve_motion_candidate(trained_motion) if trained_motion is not None else None
    print(
        "Training/inference consistency "
        f"trained_motion={trained_motion!r} trained_motion_resolved={str(trained_motion_resolved)!r} "
        f"inference_motion={str(motion_file)!r} "
        f"trained_robot={trained_robot!r} inference_robot={robot_config!r} "
        f"trained_base_ang_vel_obs_scale={trained_base_ang_vel!r} "
        f"inference_base_ang_vel_obs_scale={base_ang_vel_obs_scale!r}",
        flush=True,
    )

    warnings = []
    if trained_motion_resolved is not None and trained_motion_resolved != Path(motion_file):
        warnings.append("motion path differs")
    if trained_robot is not None and str(trained_robot) != str(robot_config):
        warnings.append("robot_config differs")
    if trained_base_ang_vel is not None and abs(float(trained_base_ang_vel) - float(base_ang_vel_obs_scale)) > 1.0e-8:
        warnings.append("base_ang_vel_obs_scale differs")
    if warnings:
        print(f"WARNING: training/inference mismatch: {', '.join(warnings)}", flush=True)


def _print_motion_source_info(motion_file: Path) -> None:
    path = Path(motion_file)
    if path.is_dir():
        files = sorted(path.glob("*.npz"))
        if not files:
            print(f"Motion source has no npz files: {path}", flush=True)
            return
        path = files[0]
    if path.suffix != ".npz" or not path.is_file():
        print(f"Motion source is not a named npz file/directory: {motion_file}", flush=True)
        return
    with np.load(path, allow_pickle=False) as data:
        joint_pos_shape = tuple(np.asarray(data["joint_pos"]).shape) if "joint_pos" in data.files else None
        body_pos_shape = tuple(np.asarray(data["body_pos_w"]).shape) if "body_pos_w" in data.files else None
        joint_names = np.asarray(data["joint_names"]).reshape(-1).tolist() if "joint_names" in data.files else []
        body_names = np.asarray(data["body_names"]).reshape(-1).tolist() if "body_names" in data.files else []
        fps = np.asarray(data["fps"]).reshape(-1).tolist() if "fps" in data.files else None
    print(
        "Motion source sample "
        f"file={path.name} fps={fps} joint_pos_shape={joint_pos_shape} body_pos_shape={body_pos_shape} "
        f"joint_count={len(joint_names)} body_count={len(body_names)}",
        flush=True,
    )


def _print_pkl_motion_source_info(motion_file: Path) -> None:
    path = Path(motion_file)
    if path.suffix != ".pkl" or not path.is_file():
        return
    data = joblib.load(path)
    if not isinstance(data, dict) or not data:
        print(f"Motion source pkl file={path.name} type={type(data).__name__}", flush=True)
        return
    first_key = next(iter(data))
    first = data[first_key]
    shapes = {}
    for key in ("root_trans_offset", "pose_aa", "dof", "root_rot", "smpl_joints"):
        if key in first:
            shapes[key] = list(np.asarray(first[key]).shape)
    print(
        "Motion source pkl "
        f"file={path} clips={len(data)} first_key={first_key!r} fps={first.get('fps')} shapes={shapes}",
        flush=True,
    )


def _checkpoint_load_device(device: str) -> str:
    device_type = torch.device(device).type
    if device_type == "cuda":
        return "cuda"
    if device_type == "cpu":
        return "cpu"
    raise ValueError(f"BFM-Zero checkpoint loader only supports cpu/cuda devices, got {device!r}.")


def _load_model_from_checkpoint_dir(checkpoint_dir: Path, device: str):
    checkpoint_dir = Path(checkpoint_dir)
    config_path = checkpoint_dir / "model" / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Checkpoint model config not found: {config_path}")
    with config_path.open("r") as f:
        config = json.load(f)

    model_name = config["name"]
    if model_name not in MODEL_NAME_TO_CLASS:
        raise ValueError(f"Unknown checkpoint model name: {model_name}. Available: {list(MODEL_NAME_TO_CLASS)}")
    return MODEL_NAME_TO_CLASS[model_name].load(checkpoint_dir / "model", device=device)


def _load_optional_video_tools():
    raise RuntimeError(
        "--save-mp4 is not available in the manager-only repo. "
        "Run without --save-mp4, or use the full BFM-Zero repo if you need the legacy MuJoCo comparison renderer."
    )


def _tracking_z(model, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    z = model.backward_map(obs)
    for step in range(z.shape[0]):
        end_idx = min(step + 1, z.shape[0])
        z[step] = z[step:end_idx].mean(dim=0)
    return model.project_z(z)


def _assert_finite_obs(obs: dict[str, torch.Tensor], *, context: str) -> None:
    bad = [key for key, value in obs.items() if torch.is_floating_point(value) and not torch.isfinite(value).all()]
    if bad:
        raise FloatingPointError(f"Non-finite observation tensors in {context}: {bad}")


def _float(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean().cpu().item())
    return float(value)


def _tensor_preview(value: torch.Tensor, *, count: int = 6) -> list[float]:
    flat = value.detach().reshape(-1).float().cpu()
    return [float(item) for item in flat[:count].tolist()]


def _print_tensor_stats(name: str, value: torch.Tensor, *, count: int = 6) -> None:
    tensor = value.detach().float()
    print(
        f"{name} shape={list(value.shape)} "
        f"min={float(tensor.min().cpu().item()):.6f} "
        f"max={float(tensor.max().cpu().item()):.6f} "
        f"mean={float(tensor.mean().cpu().item()):.6f} "
        f"head={_tensor_preview(value, count=count)}",
        flush=True,
    )


def _print_backward_debug(motion_id: int, backward_obs: dict[str, torch.Tensor], ref_dict: dict[str, torch.Tensor]) -> None:
    obs_shapes = {key: list(value.shape) for key, value in backward_obs.items()}
    print(f"Backward obs motion={motion_id} shapes={obs_shapes}", flush=True)
    for key in ("state", "privileged_state", "last_action"):
        if key in backward_obs:
            _print_tensor_stats(f"backward_obs[{key}]", backward_obs[key])
    for key in ("dof_pos", "ref_dof_pos", "ref_dof_vel", "projected_gravity", "ref_base_ang_vel", "ref_body_pos"):
        if key in ref_dict:
            _print_tensor_stats(f"ref_dict[{key}]", ref_dict[key])


def _render(adapter) -> None:
    sim = getattr(adapter.unwrapped, "sim", None)
    if sim is None:
        return
    if hasattr(sim, "render"):
        sim.render()


def _make_reference_keypoint_markers(radius: float = 0.035):
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/reference_keypoints",
        markers={
            "reference": sim_utils.SphereCfg(
                radius=float(radius),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.9, 0.0)),
            ),
        },
    )
    return VisualizationMarkers(cfg)


def _update_reference_keypoint_markers(markers, adapter, ref_body_pos: torch.Tensor, frame_idx: int) -> None:
    if markers is None:
        return
    idx = min(max(int(frame_idx), 0), int(ref_body_pos.shape[0]) - 1)
    translations = ref_body_pos[idx].detach().to(device=adapter.device, dtype=torch.float32)
    env_origin = adapter.unwrapped.scene.env_origins[0].detach().to(device=adapter.device, dtype=torch.float32)
    markers.visualize(translations=translations + env_origin.reshape(1, 3))


def _snapshot_rollout_state(adapter) -> dict[str, np.ndarray]:
    robot = adapter.robot
    joint_ids = adapter.joint_indexes
    return {
        "root_state_w": robot.data.root_state_w.detach().cpu().numpy().copy(),
        "joint_pos": robot.data.joint_pos[:, joint_ids].detach().cpu().numpy().copy(),
        "joint_vel": robot.data.joint_vel[:, joint_ids].detach().cpu().numpy().copy(),
    }


def _replay_command(
    *,
    rollout_path: Path,
    robot_config: str,
    motion_file: Path,
    device: str,
    base_ang_vel_obs_scale: float,
) -> str:
    return (
        "ACCEPT_EULA=Y .venv/bin/python scripts/play_manager_motion_usd.py "
        f"--rollout-file {rollout_path} "
        f"--robot-config {robot_config} "
        f"--motion-file {motion_file} "
        f"--device {device} "
        f"--base-ang-vel-obs-scale {base_ang_vel_obs_scale} "
        "--no-headless --real-time"
    )


def main(
    model_folder: Path = DEFAULT_MODEL_FOLDER,
    checkpoint_dir: Path | None = None,
    data_path: Path | None = None,
    robot_config: str | None = None,
    motion_list: list[int] = [25],
    steps: int = 100,
    headless: bool = True,
    device: str = "cuda:0",
    base_ang_vel_obs_scale: float | None = None,
    save_mp4: bool = False,
    output_dir: Path | None = None,
    rollout_output_path: Path | None = None,
    real_time: bool = False,
    real_time_dt: float = 0.02,
    render_every_steps: int = 1,
    debug_compare: bool = True,
    warmup_zero_action: bool = False,
    disable_domain_randomization: bool = False,
    show_reference_keypoints: bool = False,
    reference_keypoint_radius: float = 0.035,
    push_key: str = "P",
    push_velocity: float = 2.0,
    push_axis: str = "x",
    push_duration_steps: int = 1,
):
    model_folder = Path(model_folder)
    checkpoint = _resolve_checkpoint(model_folder, checkpoint_dir)
    motion_file = _resolve_motion_file(model_folder, data_path)
    resolved_robot_config = _resolve_robot_config(model_folder, robot_config)
    resolved_base_ang_vel_obs_scale = _resolve_base_ang_vel_obs_scale(model_folder, base_ang_vel_obs_scale)
    output_dir = Path(output_dir) if output_dir is not None else model_folder / "tracking_inference_manager"
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout_output_path = (
        Path(rollout_output_path)
        if rollout_output_path is not None
        else model_folder / "tracking_inference" / "tracking_rollout.pkl"
    )
    rollout_output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        "Manager inference config "
        f"model_folder={model_folder} checkpoint={checkpoint} motion_file={motion_file} "
        f"robot_config={resolved_robot_config} base_ang_vel_obs_scale={resolved_base_ang_vel_obs_scale} "
        f"device={device} headless={headless}",
        flush=True,
    )
    _print_inference_consistency(
        model_folder=model_folder,
        motion_file=motion_file,
        robot_config=resolved_robot_config,
        base_ang_vel_obs_scale=resolved_base_ang_vel_obs_scale,
    )
    _print_motion_source_info(motion_file)
    _print_pkl_motion_source_info(motion_file)

    model = _load_model_from_checkpoint_dir(checkpoint, device=_checkpoint_load_device(device))
    model.to(device)
    model.eval()
    print(
        f"Loaded checkpoint model={model.__class__.__name__} action_dim={model.action_dim} z_dim={model.cfg.archi.z_dim}",
        flush=True,
    )

    from bfm.manager_envs.mdp.isaac_app import instantiate_isaac_sim

    instantiate_isaac_sim(num_envs=1, enable_cameras=False, headless=headless)

    from bfm.manager_envs.mdp.adapter import BFMZeroManagerBuildConfig, BFMZeroManagerVectorEnvAdapter

    adapter = BFMZeroManagerVectorEnvAdapter.build(
        BFMZeroManagerBuildConfig(
            num_envs=1,
            device=device,
            motion_file=motion_file,
            robot_config=resolved_robot_config,
            default_motion_id=int(motion_list[0]),
            episode_length_s=max(float(steps) * 0.02 + 1.0, 10.0),
            base_ang_vel_obs_scale=resolved_base_ang_vel_obs_scale,
            enable_domain_randomization=not bool(disable_domain_randomization),
            render_mode=None,
        )
    )

    try:
        assert_model_matches_bfmzero_contract(model, expected_action_dim=adapter.num_actions)
        print(f"Manager inference robot_config={resolved_robot_config}", flush=True)
        push_axis_name = push_axis.strip().lower()
        if push_axis_name not in {"x", "y", "z"}:
            raise ValueError(f"push_axis must be one of x/y/z, got {push_axis!r}")
        push_axis_index = {"x": 0, "y": 1, "z": 2}[push_axis_name]
        push_duration_steps = max(1, int(push_duration_steps))
        keyboard_push = None if headless else _KeyboardPushHook(push_key)
        if keyboard_push is not None:
            keyboard_push.install()
            print(
                f"Push config: velocity={float(push_velocity):g} m/s axis={push_axis_name} "
                f"duration_steps={push_duration_steps}",
                flush=True,
            )
        reference_markers = _make_reference_keypoint_markers(reference_keypoint_radius) if show_reference_keypoints else None
        if reference_markers is not None:
            print(
                f"Reference keypoint markers enabled radius={reference_keypoint_radius} color=yellow",
                flush=True,
            )
        all_metrics = {}
        rollout_dump: dict[str, object] = {
            "format": "bfmzero_manager_tracking_rollout_v1",
            "model_folder": str(model_folder),
            "checkpoint": str(checkpoint),
            "motion_file": str(motion_file),
            "robot_config": str(resolved_robot_config),
            "base_ang_vel_obs_scale": float(resolved_base_ang_vel_obs_scale),
            "step_dt": float(adapter.step_dt),
            "joint_names": list(adapter.spec.dof_names),
            "body_names": list(adapter.spec.body_names),
            "motions": {},
        }
        for motion_id in motion_list:
            print(f"Preparing manager inference motion={motion_id}", flush=True)
            backward_obs, ref_dict = adapter.get_backward_observation(int(motion_id))
            if debug_compare:
                _print_backward_debug(int(motion_id), backward_obs, ref_dict)
            z = _tracking_z(model, tree_map(lambda x: x[1:].to(device), backward_obs))
            if debug_compare:
                _print_tensor_stats(f"tracking_z motion={motion_id}", z)
            joblib.dump(z.detach().cpu().numpy(), output_dir / f"zs_{motion_id}.pkl")

            observation, reset_info = adapter.reset_to_motion(int(motion_id), frame_id=0)
            reset_joint_error = torch.max(torch.abs(reset_info["joint_pos_abs"] - ref_dict["dof_pos"][0:1])).detach()
            if warmup_zero_action:
                zero_action = torch.zeros(
                    (adapter.num_envs, adapter.num_actions),
                    dtype=torch.float32,
                    device=adapter.device,
                )
                observation, _warmup_reward, warmup_terminated, warmup_truncated, warmup_extras = adapter.step(zero_action)
                if bool(torch.logical_or(warmup_terminated, warmup_truncated).any().item()):
                    raise RuntimeError(f"Warmup zero-action step reset motion={motion_id}.")
                if debug_compare:
                    _print_tensor_stats(f"warmup_joint_pos_abs motion={motion_id}", warmup_extras["joint_pos_abs"])
                    for key in ("state", "last_action", "history_actor", "privileged_state"):
                        _print_tensor_stats(f"warmup_observation[{key}] motion={motion_id}", observation[key])
            motion_rollout: dict[str, object] = {
                "motion_id": int(motion_id),
                "states": [_snapshot_rollout_state(adapter)],
                "actions": [],
            }
            if not headless:
                _update_reference_keypoint_markers(reference_markers, adapter, ref_dict["ref_body_pos"], 0)
                _render(adapter)
            adapter.assert_checkpoint_contract(model, observation)
            _assert_finite_obs(observation, context=f"reset motion={motion_id}")
            adapter_obs_shapes = {key: list(value.shape[1:]) for key, value in observation.items()}
            print(f"Adapter checkpoint obs shapes motion={motion_id}: {adapter_obs_shapes}", flush=True)

            metrics = {
                "motion_id": int(motion_id),
                "requested_steps": int(steps),
                "z_steps": int(z.shape[0]),
                "adapter_obs_shapes": adapter_obs_shapes,
                "reset_max_abs_joint_error": _float(reset_joint_error),
                "warmup_zero_action": bool(warmup_zero_action),
                "completed_steps": 0,
                "terminated_steps": 0,
                "truncated_steps": 0,
                "action_abs_max": 0.0,
                "action_abs_mean": [],
                "action_saturation_ratio_0_99": [],
                "action_saturation_ratio_0_95": [],
                "action_step_abs_max": [],
                "joint_abs_error_mean": [],
                "body_pos_error_mean": [],
                "body_pos_error_max": [],
            }
            action_abs_max_by_joint = torch.zeros(adapter.num_actions, dtype=torch.float32)
            push_steps_remaining = 0

            frames = []
            expert_video = None
            rgb_renderer = None
            rollout_steps = min(int(steps), int(z.shape[0]))
            if save_mp4:
                IsaacRendererWithMuJoco, write_video_or_frames = _load_optional_video_tools()
                expert_qpos = np.concatenate(
                    [
                        ref_dict["ref_body_pos"][:, 0].detach().cpu().numpy(),
                        np.roll(ref_dict["ref_body_rots_xyzw"][:, 0].detach().cpu().numpy(), 1, axis=-1),
                        ref_dict["dof_pos"].detach().cpu().numpy(),
                    ],
                    axis=-1,
                )
                rgb_renderer = IsaacRendererWithMuJoco(render_size=256)
                expert_video = rgb_renderer.from_qpos(expert_qpos[: 1 + rollout_steps])
                raise RuntimeError(
                    "--save-mp4 needs a renderer-side state conversion in the manager-only repo; "
                    "adapter no longer exports MuJoCo qpos."
                )

            with torch.no_grad():
                for step in range(rollout_steps):
                    step_start = time.perf_counter()
                    _assert_finite_obs(observation, context=f"rollout motion={motion_id} step={step}")
                    action = model.act(observation, z[step].reshape(1, -1).repeat(adapter.num_envs, 1), mean=True)
                    if action.shape != (adapter.num_envs, adapter.num_actions):
                        raise AssertionError(f"Action shape mismatch at step {step}: {tuple(action.shape)}")
                    if not torch.isfinite(action).all():
                        raise FloatingPointError(f"Non-finite action at step {step}.")
                    if debug_compare and step < 3:
                        _print_tensor_stats(f"action motion={motion_id} step={step}", action)
                    if keyboard_push is not None and keyboard_push.consume():
                        push_steps_remaining = push_duration_steps
                        print(
                            f"Applying push: {float(push_velocity):g} m/s along {push_axis_name} "
                            f"for {push_duration_steps} step(s)",
                            flush=True,
                        )
                    if push_steps_remaining > 0:
                        root_velocity = adapter.robot.data.root_vel_w[:, :3].clone()
                        root_velocity[:, push_axis_index] += float(push_velocity)
                        adapter.apply_base_velocity_push(root_velocity)
                        push_steps_remaining -= 1
                    action_abs = action.detach().abs().float().cpu()
                    metrics["action_abs_max"] = max(metrics["action_abs_max"], float(action_abs.max().item()))
                    metrics["action_abs_mean"].append(float(action_abs.mean().item()))
                    metrics["action_saturation_ratio_0_99"].append(float((action_abs >= 0.99).float().mean().item()))
                    metrics["action_saturation_ratio_0_95"].append(float((action_abs >= 0.95).float().mean().item()))
                    metrics["action_step_abs_max"].append(float(action_abs.max().item()))
                    action_abs_max_by_joint = torch.maximum(action_abs_max_by_joint, action_abs.reshape(-1, adapter.num_actions).max(dim=0).values)
                    observation, reward, terminated, truncated, extras = adapter.step(action)
                    motion_rollout["actions"].append(action.detach().cpu().numpy().copy())
                    motion_rollout["states"].append(_snapshot_rollout_state(adapter))
                    target_idx = min(step + 1, ref_dict["dof_pos"].shape[0] - 1)
                    joint_error = torch.mean(torch.abs(extras["joint_pos_abs"] - ref_dict["dof_pos"][target_idx : target_idx + 1]))
                    metrics["joint_abs_error_mean"].append(_float(joint_error))
                    command_metrics = adapter.motion_command.metrics
                    if "error_body_pos" in command_metrics:
                        metrics["body_pos_error_mean"].append(_float(command_metrics["error_body_pos"]))
                    if "max_error_body_pos" in command_metrics:
                        metrics["body_pos_error_max"].append(_float(command_metrics["max_error_body_pos"]))
                    metrics["terminated_steps"] += int(terminated.sum().item())
                    metrics["truncated_steps"] += int(truncated.sum().item())
                    metrics["completed_steps"] += 1
                    if save_mp4:
                        raise RuntimeError(
                            "--save-mp4 needs a renderer-side state conversion in the manager-only repo; "
                            "adapter no longer exports MuJoCo qpos."
                        )
                    _update_reference_keypoint_markers(reference_markers, adapter, ref_dict["ref_body_pos"], target_idx)
                    if not headless and int(render_every_steps) > 0 and step % int(render_every_steps) == 0:
                        _render(adapter)
                    if real_time and not headless:
                        sleep_time = float(real_time_dt) - (time.perf_counter() - step_start)
                        if sleep_time > 0.0:
                            time.sleep(sleep_time)
                    if bool(torch.logical_or(terminated, truncated).any().item()):
                        break

            for key in [
                "action_abs_mean",
                "action_saturation_ratio_0_99",
                "action_saturation_ratio_0_95",
                "action_step_abs_max",
                "joint_abs_error_mean",
                "body_pos_error_mean",
                "body_pos_error_max",
            ]:
                values = metrics[key]
                metrics[key] = float(np.mean(values)) if values else 0.0
            metrics["action_abs_max_by_joint"] = {
                name: float(value)
                for name, value in zip(adapter.spec.dof_names, action_abs_max_by_joint.tolist())
            }

            if save_mp4 and frames:
                video_path = output_dir / f"tracking_manager_{motion_id}.mp4"
                compare_frames = [np.concatenate([a, b], axis=1) for a, b in zip(expert_video, frames)]
                video_result = write_video_or_frames(video_path, compare_frames, fps=int(round(1.0 / adapter.step_dt)))
                metrics["video"] = video_result
                metrics["video_path"] = video_result["path"]

            all_metrics[str(motion_id)] = metrics
            rollout_dump["motions"][str(motion_id)] = motion_rollout
            metrics_path = output_dir / f"metrics_{motion_id}.json"
            with metrics_path.open("w") as f:
                json.dump(metrics, f, indent=2, sort_keys=True)
            print(f"Manager inference motion={motion_id} metrics={metrics}", flush=True)

        joblib.dump(rollout_dump, rollout_output_path)
        print(f"Saved manager tracking rollout to {rollout_output_path}", flush=True)
        print(
            "Replay command:\n"
            + _replay_command(
                rollout_path=rollout_output_path,
                robot_config=resolved_robot_config,
                motion_file=motion_file,
                device=device,
                base_ang_vel_obs_scale=resolved_base_ang_vel_obs_scale,
            ),
            flush=True,
        )
        summary_path = output_dir / "summary.json"
        with summary_path.open("w") as f:
            json.dump(all_metrics, f, indent=2, sort_keys=True)
        print(f"Saved manager inference summary to {summary_path}", flush=True)
    finally:
        if "keyboard_push" in locals() and keyboard_push is not None:
            keyboard_push.close()
        adapter.close()


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
