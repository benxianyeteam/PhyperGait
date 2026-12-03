#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/PhyperGait/PhyperGait_for_casiab.yaml}"
CHECKPOINT_ITERATION="${2:-40000}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
NUM_GPUS="${#GPU_IDS[@]}"

python -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  fastposegait/main.py \
  --cfgs "${CONFIG_PATH}" \
  --phase test \
  --iter "${CHECKPOINT_ITERATION}" \
  --log_to_file
