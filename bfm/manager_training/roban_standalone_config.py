from __future__ import annotations

import dataclasses

from .standalone_config import (
    BFMZeroManagerTrainSettings,
    StandaloneManagerTrainingConfig,
    build_standalone_manager_train_config,
)


@dataclasses.dataclass(frozen=True)
class BFMZeroRobanManagerTrainSettings(BFMZeroManagerTrainSettings):
    device: str = "cuda:0"
    agent_device: str = "cuda"
    buffer_device: str = "cuda"
    compile_model: bool = False
    seed: int = 4728

    online_parallel_envs: int = 1024
    num_env_steps: int = 384000000
    log_every_updates: int = 10240
    update_agent_every: int = 1024
    num_seed_steps: int = 10240
    num_agent_updates: int = 16
    batch_size: int = 1024
    buffer_size: int = 3000000
    checkpoint_every_steps: int = 1024000
    checkpoint_buffer: bool = True

    enable_eval: bool = True
    eval_every_steps: int = 1024000
    prioritization: bool = True

    work_dir: str = "results/bfmzero-roban-manager-standalone-urdf"

    use_wandb: bool = True
    wandb_name: str = ""
    wandb_entity: str = "1943978282-institution"
    wandb_project: str = "bfmzero-roban-manager"
    wandb_group: str = "bfmzero-roban-manager"
    disable_tqdm: bool = False

    

    motion_file: str = "bfm/data/named_roban_lafan_10s"
    robot_config: str = "roban/roban_21dof"
    max_episode_length_s: float = 10.0
    base_ang_vel_obs_scale: float = 0.25
    expert_base_ang_vel_obs_scale: float = 0.25
    training_randomize_motions: bool = True
    training_max_num_seqs: int | None = None
    enable_domain_randomization: bool = True

def build_roban_standalone_manager_train_config(
    settings: BFMZeroRobanManagerTrainSettings,
) -> StandaloneManagerTrainingConfig:
    cfg = build_standalone_manager_train_config(settings)
    tags = {
        **cfg.tags,
        "robot": "roban",
        "robot_config": settings.robot_config,
        "manager_no_head": False,
    }
    return dataclasses.replace(cfg, tags=tags)
