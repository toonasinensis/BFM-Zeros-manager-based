#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def _arg_was_provided(name: str) -> bool:
    prefix = f"{name}="
    return any(arg == name or arg.startswith(prefix) for arg in sys.argv[1:])


def _apply_model_folder_defaults(args) -> None:
    if args.model_folder is None:
        return
    config_path = Path(args.model_folder) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"model folder config does not exist: {config_path}")
    with config_path.open("r") as f:
        config = json.load(f)
    env_cfg = config.get("env", {})
    if not isinstance(env_cfg, dict):
        return

    if not _arg_was_provided("--motion-file") and env_cfg.get("lafan_tail_path"):
        args.motion_file = Path(env_cfg["lafan_tail_path"])
    if not _arg_was_provided("--robot-config") and env_cfg.get("robot_config"):
        args.robot_config = str(env_cfg["robot_config"])
    if not _arg_was_provided("--base-ang-vel-obs-scale") and env_cfg.get("base_ang_vel_obs_scale") is not None:
        args.base_ang_vel_obs_scale = float(env_cfg["base_ang_vel_obs_scale"])

    print(
        "model_folder config "
        f"model_folder={args.model_folder} motion_file={args.motion_file} "
        f"robot_config={args.robot_config} base_ang_vel_obs_scale={args.base_ang_vel_obs_scale}",
        flush=True,
    )


def _names(value: np.ndarray) -> tuple[str, ...]:
    return tuple(str(name) for name in value.reshape(-1).tolist())


def _permutation(actual: tuple[str, ...], expected: tuple[str, ...], *, context: str) -> list[int]:
    name_to_index = {}
    duplicates = []
    for index, name in enumerate(actual):
        if name in name_to_index:
            duplicates.append(name)
        name_to_index[name] = index
    if duplicates:
        raise ValueError(f"duplicate {context} names in motion: {duplicates}")
    missing = [name for name in expected if name not in name_to_index]
    if missing:
        raise ValueError(f"motion is missing {context} names required by spec: {missing}")
    return [name_to_index[name] for name in expected]


def _first_npz(path: Path, motion_id: int) -> Path:
    if path.is_file():
        return path
    files = sorted(path.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found: {path}")
    return files[int(motion_id)]


def _load_spec(robot_config: str):
    if robot_config.startswith("roban/"):
        from bfm.manager_envs.config.roban.roban_spec import assert_bfmzero_spec_consistent, load_bfmzero_roban_spec

        spec = load_bfmzero_roban_spec(robot_config)
        assert_bfmzero_spec_consistent(spec)
        return spec
    if robot_config.startswith("g1/"):
        from bfm.manager_envs.config.g1.g1_spec import assert_bfmzero_spec_consistent, load_bfmzero_g1_spec

        spec = load_bfmzero_g1_spec(robot_config)
        assert_bfmzero_spec_consistent(spec)
        return spec
    raise ValueError(f"Unsupported robot_config={robot_config!r}")


def _print_mapping(label: str, expected: tuple[str, ...], actual: tuple[str, ...], perm: list[int]) -> None:
    print(f"{label}: expected={len(expected)} actual={len(actual)}")
    for out_index, (name, in_index) in enumerate(zip(expected, perm)):
        print(f"  {out_index:02d}: {name} <- motion[{in_index}] {actual[in_index]}")
    extras = [name for name in actual if name not in set(expected)]
    if extras:
        print(f"  extras ignored ({len(extras)}): {extras}")


def _check_motion_file(spec, motion_path: Path) -> None:
    with np.load(motion_path, allow_pickle=False) as data:
        joint_names = _names(np.asarray(data["joint_names"]))
        body_names = _names(np.asarray(data["body_names"]))
        joint_pos_shape = tuple(np.asarray(data["joint_pos"]).shape)
        body_pos_shape = tuple(np.asarray(data["body_pos_w"]).shape)
        fps = np.asarray(data["fps"]).reshape(-1).tolist() if "fps" in data.files else None

    joint_perm = _permutation(joint_names, spec.dof_names, context="joint")
    body_perm = _permutation(body_names, spec.motion_body_names, context="body")

    print(f"motion_file={motion_path}")
    print(f"fps={fps} joint_pos_shape={joint_pos_shape} body_pos_shape={body_pos_shape}")
    _print_mapping("joint mapping", spec.dof_names, joint_names, joint_perm)
    _print_mapping("body mapping", spec.motion_body_names, body_names, body_perm)


def _cfg_value(mapping, name: str):
    if isinstance(mapping, dict):
        if name in mapping:
            return mapping[name]
        for key, value in mapping.items():
            if key == ".*" or key in name:
                return value
    return mapping


def _print_actuator_cfg(robot, spec) -> None:
    actuators = getattr(robot.cfg, "actuators", {})
    print("actuator cfg:")
    if not actuators:
        print("  no actuators on robot.cfg")
        return
    for actuator_name, actuator_cfg in actuators.items():
        print(f"  actuator={actuator_name} class={actuator_cfg.__class__.__name__}")
        for joint_name in spec.dof_names:
            stiffness = _cfg_value(getattr(actuator_cfg, "stiffness", None), joint_name)
            damping = _cfg_value(getattr(actuator_cfg, "damping", None), joint_name)
            effort = _cfg_value(getattr(actuator_cfg, "effort_limit_sim", None), joint_name)
            velocity = _cfg_value(getattr(actuator_cfg, "velocity_limit_sim", None), joint_name)
            armature = _cfg_value(getattr(actuator_cfg, "armature", None), joint_name)
            friction = _cfg_value(getattr(actuator_cfg, "friction", None), joint_name)
            print(
                f"    {joint_name}: kp={stiffness} kd={damping} "
                f"effort_limit={effort} velocity_limit={velocity} armature={armature} friction={friction}"
            )


def _check_env_indexes(args, spec) -> None:
    from bfm.manager_envs.mdp.isaac_app import instantiate_isaac_sim

    instantiate_isaac_sim(num_envs=1, enable_cameras=False, headless=True)

    from bfm.manager_envs.mdp.adapter import BFMZeroManagerBuildConfig, BFMZeroManagerVectorEnvAdapter

    adapter = BFMZeroManagerVectorEnvAdapter.build(
        BFMZeroManagerBuildConfig(
            num_envs=1,
            device=args.device,
            motion_file=args.motion_file,
            robot_config=args.robot_config,
            default_motion_id=args.motion_id,
            training_randomize_motions=False,
            base_ang_vel_obs_scale=args.base_ang_vel_obs_scale,
        )
    )
    try:
        robot = adapter.robot
        if args.print_actuators:
            _print_actuator_cfg(robot, spec)
        joint_ids = robot.find_joints(list(spec.dof_names), preserve_order=True)[0]
        body_ids = robot.find_bodies(list(spec.body_names), preserve_order=True)[0]
        print(f"env joint ids preserve_order=True: {list(joint_ids)}")
        print(f"adapter joint indexes: {adapter.joint_indexes.detach().cpu().tolist()}")
        print(f"motion_command joint indexes: {adapter.motion_command.joint_indexes.detach().cpu().tolist()}")
        print(f"env body ids preserve_order=True: {list(body_ids)}")
        print(f"adapter body indexes: {adapter.body_indexes.detach().cpu().tolist()}")
        print(f"motion_command body indexes: {adapter.motion_command.body_indexes.detach().cpu().tolist()}")
        if adapter.joint_indexes.detach().cpu().tolist() != list(joint_ids):
            raise AssertionError("adapter joint indexes differ from direct find_joints result")
        if adapter.motion_command.joint_indexes.detach().cpu().tolist() != list(joint_ids):
            raise AssertionError("motion_command joint indexes differ from direct find_joints result")
        if adapter.body_indexes.detach().cpu().tolist() != list(body_ids):
            raise AssertionError("adapter body indexes differ from direct find_bodies result")
        if adapter.motion_command.body_indexes.detach().cpu().tolist() != list(body_ids):
            raise AssertionError("motion_command body indexes differ from direct find_bodies result")
        obs, info = adapter.reset_to_motion(args.motion_id, frame_id=args.frame_id)
        env_ids = torch.tensor([0], dtype=torch.long, device=adapter.device)
        ref_state = adapter.motion_command.current_motion_state(env_ids)
        max_joint_error = (info["joint_pos_abs"] - ref_state["dof_pos"][:, : spec.num_actions]).abs().max().item()
        print(f"reset joint max abs error vs motion frame {args.frame_id}: {max_joint_error:.9f}")

        env_body_pos = robot.data.body_pos_w[:, adapter.body_indexes] - adapter.unwrapped.scene.env_origins[:, None, :]
        ref_body_pos = ref_state["rg_pos_t"][:, : len(spec.body_names)]
        body_error = torch.linalg.norm(env_body_pos - ref_body_pos, dim=-1).detach().cpu().reshape(-1)
        print(
            "body_pos_w error vs npz "
            f"frame={args.frame_id} mean={body_error.mean().item():.9f} "
            f"max={body_error.max().item():.9f} min={body_error.min().item():.9f}",
            flush=True,
        )
        worst = torch.argsort(body_error, descending=True)[: min(int(args.top_k), len(spec.observation_body_names))]
        obs_body_names = spec.observation_body_names
        for rank, body_index in enumerate(worst.tolist(), start=1):
            name = obs_body_names[body_index]
            env_xyz = env_body_pos[0, body_index].detach().cpu().tolist()
            ref_xyz = ref_body_pos[0, body_index].detach().cpu().tolist()
            print(
                f"  worst#{rank}: {name} error={body_error[body_index].item():.9f} "
                f"env={env_xyz} npz={ref_xyz}",
                flush=True,
            )
        print(f"obs shapes: { {k: tuple(v.shape) for k, v in obs.items()} }")
        if args.load_checkpoint:
            from bfm.tracking_inference_manager import _checkpoint_load_device, _load_model_from_checkpoint_dir, _resolve_checkpoint

            if args.model_folder is None:
                raise ValueError("--load-checkpoint requires --model-folder")
            checkpoint = _resolve_checkpoint(Path(args.model_folder), args.checkpoint_dir)
            model = _load_model_from_checkpoint_dir(checkpoint, device=_checkpoint_load_device(args.device))
            model.to(args.device)
            adapter.assert_checkpoint_contract(model, obs)
            print(
                f"checkpoint loaded: {checkpoint} model={model.__class__.__name__} "
                f"action_dim={model.action_dim} obs_shapes={ {k: tuple(v.shape) for k, v in obs.items()} }",
                flush=True,
            )
    finally:
        adapter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check named npz motion names against robot spec and IsaacLab env indexes.")
    parser.add_argument("--model-folder", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--load-checkpoint", action="store_true")
    parser.add_argument("--robot-config", default="roban/roban_21dof")
    parser.add_argument("--motion-file", type=Path, default=Path("bfm/data/named_roban_lafan_10s"))
    parser.add_argument("--motion-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-ang-vel-obs-scale", type=float, default=0.25)
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--print-actuators", action="store_true")
    parser.add_argument("--frame-id", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    _apply_model_folder_defaults(args)

    spec = _load_spec(args.robot_config)
    print(f"robot_config={spec.config_name} num_actions={spec.num_actions} num_bodies={len(spec.body_names)}")
    motion_path = _first_npz(args.motion_file, args.motion_id)
    _check_motion_file(spec, motion_path)
    if args.check_env:
        _check_env_indexes(args, spec)


if __name__ == "__main__":
    main()
