#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import torch


def _render(adapter) -> None:
    sim = getattr(adapter.unwrapped, "sim", None)
    if sim is None:
        return
    if hasattr(sim, "render"):
        sim.render()


def _write_rollout_state(adapter, state: dict) -> None:
    root_state = torch.as_tensor(state["root_state_w"], dtype=torch.float32, device=adapter.device)
    joint_pos = torch.as_tensor(state["joint_pos"], dtype=torch.float32, device=adapter.device)
    joint_vel = torch.as_tensor(state["joint_vel"], dtype=torch.float32, device=adapter.device)
    adapter.robot.write_root_state_to_sim(root_state)
    adapter.robot.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=adapter.joint_indexes)
    adapter.unwrapped.scene.write_data_to_sim()
    adapter.unwrapped.sim.forward()


def _play_rollout(adapter, rollout: dict, args) -> None:
    motions = rollout.get("motions", {})
    if not motions:
        raise ValueError(f"Rollout file has no motions: {args.rollout_file}")
    motion_key = str(args.motion_id)
    if motion_key not in motions:
        motion_key = next(iter(motions))
        print(f"motion_id={args.motion_id} not in rollout; using motion_id={motion_key}", flush=True)
    motion_rollout = motions[motion_key]
    states = list(motion_rollout.get("states", []))
    if not states:
        raise ValueError(f"Rollout motion {motion_key} has no states: {args.rollout_file}")
    max_steps = min(int(args.steps), max(1, len(states[:: max(1, int(args.frame_stride))])))
    print(
        f"Playing saved rollout={args.rollout_file} motion_id={motion_key} "
        f"states={len(states)} steps={max_steps} frame_stride={args.frame_stride}",
        flush=True,
    )
    for step, state_index in enumerate(range(0, len(states), max(1, int(args.frame_stride)))):
        if step >= max_steps:
            break
        step_start = time.perf_counter()
        _write_rollout_state(adapter, states[state_index])
        _render(adapter)
        if step % 50 == 0 or step == max_steps - 1:
            print(f"step={step}/{max_steps - 1} state_index={state_index}", flush=True)
        if args.real_time and not args.headless:
            sleep_time = float(args.real_time_dt) - (time.perf_counter() - step_start)
            if sleep_time > 0.0:
                time.sleep(sleep_time)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a manager env and play a reference motion or saved rollout.")
    parser.add_argument("--robot-config", default="roban/roban_21dof")
    parser.add_argument("--motion-file", type=Path, default=Path("bfm/data/roban_21dof_10s"))
    parser.add_argument("--rollout-file", type=Path, default=None)
    parser.add_argument("--motion-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--episode-length", type=float, default=10.0)
    parser.add_argument("--base-ang-vel-obs-scale", type=float, default=None)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", dest="headless", action="store_false")
    parser.add_argument("--real-time", action="store_true")
    parser.add_argument("--real-time-dt", type=float, default=0.02)
    args = parser.parse_args()
    rollout = None
    if args.rollout_file is not None:
        rollout = joblib.load(args.rollout_file)
        args.robot_config = str(rollout.get("robot_config", args.robot_config))
        args.motion_file = Path(str(rollout.get("motion_file", args.motion_file)))
        if args.base_ang_vel_obs_scale is None and rollout.get("base_ang_vel_obs_scale") is not None:
            args.base_ang_vel_obs_scale = float(rollout["base_ang_vel_obs_scale"])

    from bfm.manager_envs.mdp.isaac_app import instantiate_isaac_sim

    instantiate_isaac_sim(num_envs=1, enable_cameras=False, headless=args.headless)

    from bfm.manager_envs.mdp.adapter import BFMZeroManagerBuildConfig, BFMZeroManagerVectorEnvAdapter

    print(
        "Building manager env "
        f"robot_config={args.robot_config} motion_file={args.motion_file} device={args.device} headless={args.headless}",
        flush=True,
    )
    adapter = BFMZeroManagerVectorEnvAdapter.build(
        BFMZeroManagerBuildConfig(
            num_envs=1,
            device=args.device,
            motion_file=args.motion_file,
            robot_config=args.robot_config,
            default_motion_id=args.motion_id,
            episode_length_s=args.episode_length,
            training_randomize_motions=False,
            base_ang_vel_obs_scale=args.base_ang_vel_obs_scale,
            render_mode=None,
        )
    )

    try:
        spec = adapter.spec
        print(f"Loaded spec={spec.config_name}", flush=True)
        print(f"URDF={spec.motion_asset_root / spec.motion_urdf_file_name} exists={(spec.motion_asset_root / spec.motion_urdf_file_name).is_file()}", flush=True)
        print(f"USD={spec.usd_path} exists={spec.usd_path.is_file()} (not used by Roban URDF spawn)", flush=True)
        print(f"MJCF={spec.mjcf_path} exists={spec.mjcf_path.is_file()}", flush=True)
        print(f"actions={spec.num_actions} bodies={len(spec.body_names)} step_dt={adapter.step_dt:.6f}", flush=True)

        if rollout is not None:
            _play_rollout(adapter, rollout, args)
            return

        provider = adapter.motion_command.provider
        provider.load_for_global_motion(args.motion_id)
        motion_length = float(provider.motion_length(args.motion_id).detach().cpu())
        max_steps = min(int(args.steps), max(1, int(motion_length / adapter.step_dt) + 1))
        print(
            f"Playing motion_id={args.motion_id} length={motion_length:.3f}s "
            f"steps={max_steps} frame_stride={args.frame_stride}",
            flush=True,
        )

        for step in range(max_steps):
            step_start = time.perf_counter()
            frame_id = step * int(args.frame_stride)
            _obs, info = adapter.reset_to_motion(args.motion_id, frame_id=frame_id)
            if step == 0:
                print(
                    "Reset ok "
                    f"joint_pos_abs_shape={tuple(info['joint_pos_abs'].shape)} "
                    f"motion_time={float(info['motion_time'].reshape(-1)[0]):.3f}",
                    flush=True,
                )
            _render(adapter)
            if step % 50 == 0 or step == max_steps - 1:
                print(f"step={step}/{max_steps - 1} frame_id={frame_id}", flush=True)
            if args.real_time and not args.headless:
                sleep_time = float(args.real_time_dt) - (time.perf_counter() - step_start)
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
