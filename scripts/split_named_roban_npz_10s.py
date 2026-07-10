#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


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
    if joint_pos.ndim == 0:
        raise ValueError(f"{src}: joint_pos must have a frame dimension")
    frames = int(joint_pos.shape[0])
    if frames <= 0:
        raise ValueError(f"{src}: empty motion")
    return frames


def _slice_arrays(data: np.lib.npyio.NpzFile, num_frames: int, start: int, end: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in data.files:
        value = data[key]
        if value.ndim > 0 and value.shape[0] == num_frames:
            out[key] = np.ascontiguousarray(value[start:end])
        else:
            out[key] = value
    return out


def split_file(src: Path, output_dir: Path, seconds: float, overwrite: bool, keep_tail: bool) -> int:
    with np.load(src, allow_pickle=False) as data:
        fps = _fps(data, src)
        num_frames = _num_frames(data, src)
        window = int(round(float(seconds) * fps))
        if window <= 0:
            raise ValueError(f"seconds={seconds} and fps={fps} produce invalid window={window}")

        starts = list(range(0, num_frames, window)) if keep_tail else list(range(0, num_frames - window + 1, window))
        written = 0
        for segment_id, start in enumerate(starts):
            end = min(start + window, num_frames)
            if end <= start:
                continue
            if not keep_tail and end - start < window:
                continue

            dst = output_dir / f"{src.stem}_{segment_id:04d}.npz"
            if dst.exists() and not overwrite:
                continue
            out = _slice_arrays(data, num_frames, start, end)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **out)
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Split named Roban npz motions into fixed-duration clips.")
    parser.add_argument("--input-dir", type=Path, default=Path("bfm/data/roban/npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("bfm/data/roban/npz_10s"))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-tail", action="store_true", help="Keep the final shorter-than-window clip.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {args.input_dir}")
    if args.limit is not None:
        files = files[: args.limit]

    total_written = 0
    for index, src in enumerate(files, start=1):
        written = split_file(src, args.output_dir, args.seconds, args.overwrite, args.keep_tail)
        total_written += written
        if index == 1 or index % 25 == 0 or index == len(files):
            print(f"[{index}/{len(files)}] {src.name}: wrote {written} clips")

    print(f"Done: wrote {total_written} clips under {args.output_dir}")


if __name__ == "__main__":
    main()
