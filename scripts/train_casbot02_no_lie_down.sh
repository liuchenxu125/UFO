#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# Match the 30% Casbot02 run's training settings and start in a separate directory.
exec ./run_train.sh --robot casbot02 --agent fb --gpu-ids all \
  --num-envs 1024 --num-env-steps 192000000 --buffer-size 2560000 \
  --num-agent-updates 16 --network-width 1024 --shared-critic --seed 4728 \
  --disable-lie-down-init --work-dir runs/casbot02_fb_8gpu_no_lie_down
