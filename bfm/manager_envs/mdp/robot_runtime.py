from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spec import BFMZeroRobotSpec


@dataclass(frozen=True)
class BFMZeroRobotRuntimeCfg:
    dof_names: tuple[str, ...]
    body_names: tuple[str, ...]
    motion_body_names: tuple[str, ...]
    action_obs_scale: float
    action_clip_value: float
    normalize_action_from: float
    base_ang_vel_obs_scale: float

    @classmethod
    def from_spec(cls, source: "BFMZeroRobotSpec", *, base_ang_vel_obs_scale: float | None = None) -> "BFMZeroRobotRuntimeCfg":
        from .spec import BFMZERO_BASE_ANG_VEL_OBS_SCALE

        return cls(
            dof_names=tuple(source.dof_names),
            body_names=tuple(source.body_names),
            motion_body_names=tuple(source.motion_body_names),
            action_obs_scale=float(source.action_obs_scale),
            action_clip_value=float(source.action_clip_value),
            normalize_action_from=float(source.normalize_action_from),
            base_ang_vel_obs_scale=(
                float(base_ang_vel_obs_scale)
                if base_ang_vel_obs_scale is not None
                else float(getattr(source, "base_ang_vel_obs_scale", BFMZERO_BASE_ANG_VEL_OBS_SCALE))
            ),
        )

    @property
    def num_actions(self) -> int:
        return len(self.dof_names)

    @property
    def observation_body_names(self) -> tuple[str, ...]:
        return self.motion_body_names
