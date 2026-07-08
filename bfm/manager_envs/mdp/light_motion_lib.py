from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
from easydict import EasyDict

from .spec import BFMZeroRobotSpec


def _legacy_repo_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("BFMZERO_HUMANOIDVERSE_REPO")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(Path("/home/zhangqiqi/Downloads/bfm-leju"))
    return candidates


def _ensure_legacy_humanoidverse_importable() -> Path:
    for candidate in _legacy_repo_candidates():
        if (candidate / "humanoidverse").is_dir():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return candidate
    searched = ", ".join(str(path) for path in _legacy_repo_candidates())
    raise ImportError(
        "Cannot import legacy humanoidverse MotionLibRobot. "
        "Set BFMZERO_HUMANOIDVERSE_REPO to the repo containing the humanoidverse package. "
        f"Searched: {searched}"
    )


def _as_easydict(value: Any) -> Any:
    if isinstance(value, dict):
        return EasyDict({key: _as_easydict(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_as_easydict(item) for item in value]
    return value


class BFMZeroLightMotionLib:
    """Thin adapter around the legacy humanoidverse pkl motion lib."""

    _SYNC_ATTRS = (
        "_num_unique_motions",
        "_curr_motion_ids",
        "_motion_lengths",
        "_motion_num_frames",
        "_motion_dt",
        "_sampling_prob",
        "_sampling_batch_prob",
        "_num_motions",
        "curr_motion_keys",
        "all_motions_loaded",
        "num_envs",
        "num_bodies",
    )

    def __init__(
        self,
        *,
        motion_file: str | Path,
        spec: BFMZeroRobotSpec,
        num_envs: int,
        device: torch.device,
    ):
        self.motion_file = Path(motion_file).expanduser().resolve()
        self.spec = spec
        self.num_envs = int(num_envs)
        self._device = torch.device(device)
        if not self.motion_file.exists():
            raise FileNotFoundError(f"Motion pkl not found: {self.motion_file}")

        legacy_repo = _ensure_legacy_humanoidverse_importable()
        from humanoidverse.utils.motion_lib.motion_lib_robot import MotionLibRobot

        cfg = EasyDict(
            {
                "motion_file": str(self.motion_file),
                "step_dt": 1.0 / 50.0,
                "asset": EasyDict(
                    {
                        "assetRoot": str(spec.motion_asset_root),
                        "assetFileName": str(spec.motion_asset_file_name),
                    }
                ),
                "extend_config": [_as_easydict(config) for config in spec.extend_body_configs],
            }
        )
        self._legacy_repo = legacy_repo
        self._legacy = MotionLibRobot(motion_lib_cfg=cfg, num_envs=self.num_envs, device=self._device)
        self._sync_attrs()
        print(
            "Legacy humanoidverse motion lib "
            f"repo={legacy_repo} motion_file={self.motion_file} "
            f"unique_motions={self._num_unique_motions} "
            f"body_count={len(getattr(self._legacy.mesh_parsers, 'body_names', []))} "
            f"aug_body_count={len(getattr(self._legacy.mesh_parsers, 'body_names_augment', []))}",
            flush=True,
        )

    def _sync_attrs(self) -> None:
        for name in self._SYNC_ATTRS:
            if hasattr(self._legacy, name):
                setattr(self, name, getattr(self._legacy, name))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._legacy, name)

    def load_motions_for_training(self, max_num_seqs=None) -> None:
        self._legacy.load_motions_for_training(max_num_seqs=max_num_seqs)
        self._sync_attrs()

    def load_motions_for_evaluation(self, start_idx=0) -> None:
        self._legacy.load_motions_for_evaluation(start_idx=start_idx)
        self._sync_attrs()

    def load_motions(self, *args, **kwargs) -> None:
        self._legacy.load_motions(*args, **kwargs)
        self._sync_attrs()

    def sample_motions(self, n: int) -> torch.Tensor:
        return self._legacy.sample_motions(n)

    def sample_time(self, motion_ids: torch.Tensor, truncate_time=None) -> torch.Tensor:
        return self._legacy.sample_time(motion_ids, truncate_time=truncate_time)

    def get_motion_length(self, motion_ids=None) -> torch.Tensor:
        return self._legacy.get_motion_length(motion_ids)

    def num_motions(self) -> int:
        return self._legacy.num_motions()

    def update_sampling_weight_by_id(self, priorities: list, motions_id: list, file_name: list | None = None) -> None:
        self._legacy.update_sampling_weight_by_id(priorities, motions_id, file_name=file_name)
        self._sync_attrs()

    def get_motion_state(self, motion_ids: torch.Tensor, motion_times: torch.Tensor) -> dict[str, torch.Tensor]:
        state = self._legacy.get_motion_state(motion_ids, motion_times)
        if "root_rot_xyzw" not in state:
            state["root_rot_xyzw"] = state["root_rot"]
        if "rb_rot_xyzw" not in state:
            state["rb_rot_xyzw"] = state["rb_rot"]
        if "rg_rot_t_xyzw" not in state:
            state["rg_rot_t_xyzw"] = state["rg_rot_t"]
        return state
