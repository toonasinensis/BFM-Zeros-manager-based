#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


TIME_SERIES_KEYS = {
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
}


def _is_metadata_key(key: str) -> bool:
    return key == "fps" or key.endswith("_name") or key.endswith("_names")


def _fps(data: np.lib.npyio.NpzFile, src: Path) -> int:
    if "fps" not in data.files:
        raise KeyError(f"{src}: missing fps")
    values = np.asarray(data["fps"]).reshape(-1)
    if values.size == 0:
        raise ValueError(f"{src}: empty fps")
    fps = int(values[0])
    if fps <= 0:
        raise ValueError(f"{src}: fps must be positive, got {fps}")
    return fps


def _num_frames(data: np.lib.npyio.NpzFile, src: Path) -> int:
    if "joint_pos" not in data.files:
        raise KeyError(f"{src}: missing joint_pos")
    joint_pos = np.asarray(data["joint_pos"])
    if joint_pos.ndim != 2:
        raise ValueError(f"{src}: joint_pos must be [T, num_joints], got {joint_pos.shape}")
    if joint_pos.shape[0] <= 0:
        raise ValueError(f"{src}: motion has no frames")
    return int(joint_pos.shape[0])


def _clip_frame_count(duration_s: float, fps: int, include_endpoint: bool) -> int:
    frames = int(round(float(duration_s) * float(fps)))
    if include_endpoint:
        frames += 1
    return max(frames, 1)


def _starts(num_frames: int, clip_frames: int, stride_frames: int, mode: str, keep_short: bool) -> list[int]:
    if num_frames < clip_frames:
        return [0] if keep_short else []
    if mode == "first":
        return [0]
    starts = list(range(0, num_frames - clip_frames + 1, stride_frames))
    tail_start = num_frames - clip_frames
    if starts and starts[-1] != tail_start:
        starts.append(tail_start)
    return starts or [0]


def _slice_data(
    data: np.lib.npyio.NpzFile,
    src: Path,
    start: int,
    end: int,
    num_frames: int,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in data.files:
        value = np.asarray(data[key])
        if key in TIME_SERIES_KEYS:
            if value.shape[0] != num_frames:
                raise ValueError(f"{src}: {key} first dim {value.shape[0]} != joint_pos frames {num_frames}")
            out[key] = value[start:end].copy()
        elif value.ndim > 0 and value.shape[0] == num_frames and not _is_metadata_key(key):
            out[key] = value[start:end].copy()
        else:
            out[key] = value.copy()
    return out


def clip_file(
    src: Path,
    output_dir: Path,
    *,
    duration_s: float,
    stride_s: float | None,
    mode: str,
    include_endpoint: bool,
    keep_short: bool,
    overwrite: bool,
) -> int:
    with np.load(src, allow_pickle=False) as data:
        fps = _fps(data, src)
        num_frames = _num_frames(data, src)
        clip_frames = _clip_frame_count(duration_s, fps, include_endpoint)
        stride_frames = _clip_frame_count(stride_s if stride_s is not None else duration_s, fps, include_endpoint=False)
        starts = _starts(num_frames, clip_frames, stride_frames, mode, keep_short)

        written = 0
        multi = len(starts) > 1
        for index, start in enumerate(starts):
            end = min(start + clip_frames, num_frames)
            suffix = f"_{index:04d}" if multi or mode == "windows" else ""
            dst = output_dir / f"{src.stem}{suffix}.npz"
            if dst.exists() and not overwrite:
                continue
            out = _slice_data(data, src, start, end, num_frames)
            out["clip_start_frame"] = np.asarray([start], dtype=np.int64)
            out["clip_end_frame"] = np.asarray([end], dtype=np.int64)
            out["clip_duration_s"] = np.asarray([(end - start - int(include_endpoint)) / float(fps)], dtype=np.float32)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **out)
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Clip named npz motions into fixed-duration segments.")
    parser.add_argument("--input-dir", type=Path, default=Path("bfm/data/named_lafan"))
    parser.add_argument("--output-dir", type=Path, default=Path("bfm/data/named_lafan_10s"))
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--stride", type=float, default=None, help="Window stride in seconds. Defaults to duration.")
    parser.add_argument("--mode", choices=("windows", "first"), default="windows")
    parser.add_argument("--no-include-endpoint", action="store_true", help="Use duration*fps frames instead of duration*fps+1.")
    parser.add_argument("--keep-short", action="store_true", help="Write motions shorter than duration as one shorter clip.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.duration <= 0.0:
        raise ValueError("--duration must be positive")
    if args.stride is not None and args.stride <= 0.0:
        raise ValueError("--stride must be positive")

    files = sorted(args.input_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {args.input_dir}")
    if args.limit is not None:
        files = files[: args.limit]

    total_written = 0
    for index, src in enumerate(files, start=1):
        written = clip_file(
            src,
            args.output_dir,
            duration_s=args.duration,
            stride_s=args.stride,
            mode=args.mode,
            include_endpoint=not args.no_include_endpoint,
            keep_short=args.keep_short,
            overwrite=args.overwrite,
        )
        total_written += written
        if index == 1 or index % 50 == 0 or index == len(files):
            print(f"[{index}/{len(files)}] wrote={written} {src.name}")

    print(f"Done: wrote {total_written} clips under {args.output_dir}")


if __name__ == "__main__":
    main()
