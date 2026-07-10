#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export BFM_MOTION_DATA_LOCAL="${BFM_MOTION_DATA_LOCAL:-bfm/data/roban/npz_10s}"
export BFM_MOTION_FILE="${BFM_MOTION_FILE:-bfm/data/roban/npz_10s}"
export BFM_ROBOT_CONFIG="${BFM_ROBOT_CONFIG:-roban/roban}"
export BFM_CUDA_VISIBLE_DEVICES="${BFM_CUDA_VISIBLE_DEVICES:-3}"

export BFM_RUN_NAME="${BFM_RUN_NAME:-roban-10s-$(date +%Y%m%d-%H%M%S)}"
export BFM_WANDB_GROUP="${BFM_WANDB_GROUP:-roban-manager-10s}"
export BFM_ENABLE_DOMAIN_RANDOMIZATION="${BFM_ENABLE_DOMAIN_RANDOMIZATION:-1}"
export BFM_ENABLE_EVAL="${BFM_ENABLE_EVAL:-1}"
export BFM_PRIORITIZATION="${BFM_PRIORITIZATION:-1}"

exec "$SCRIPT_DIR/server_train_manager.sh" "$@"
