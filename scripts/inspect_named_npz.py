#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _format_value(value: np.ndarray, preview: bool) -> str:
    shape = "x".join(str(dim) for dim in value.shape) if value.shape else "scalar"
    text = f"shape={shape} dtype={value.dtype}"
    if preview and value.size <= 16:
        text += f" value={value.tolist()}"
    return text


def inspect_file(path: Path, *, preview: bool) -> None:
    with np.load(path, allow_pickle=False) as data:
        print(f"\n{path}")
        print(f"fields={len(data.files)}")
        for key in data.files:
            value = np.asarray(data[key])
            print(f"  {key}: {_format_value(value, preview)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print field names, shapes, and dtypes for named npz motion files.")
    parser.add_argument("path", type=Path, help="A .npz file or directory containing .npz files.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--preview", action="store_true", help="Print small scalar/name values.")
    args = parser.parse_args()

    if args.path.is_file():
        files = [args.path]
    else:
        files = sorted(args.path.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found at {args.path}")
    if args.limit is not None:
        files = files[: args.limit]

    for file in files:
        inspect_file(file, preview=args.preview)

    print(f"\nDone: inspected {len(files)} file(s)")


if __name__ == "__main__":
    main()
