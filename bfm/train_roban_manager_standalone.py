from __future__ import annotations

import tyro

from bfm.manager_training.roban_standalone_config import BFMZeroRobanManagerTrainSettings
from bfm.manager_training.roban_standalone_runner import run_roban_standalone_manager_training


def main(settings: BFMZeroRobanManagerTrainSettings = BFMZeroRobanManagerTrainSettings.from_env()) -> None:
    run_roban_standalone_manager_training(settings)


if __name__ == "__main__":
    tyro.cli(main)
