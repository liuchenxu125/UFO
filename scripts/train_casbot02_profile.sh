#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( "$1" != "g1" && "$1" != "rp1" && "$1" != "rp1_ff" && "$1" != "g1_release" && "$1" != "rpo" ) ]]; then
  echo "Usage: $0 {g1|rp1|rp1_ff|g1_release|rpo}" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
args=()
if [[ "$1" == "rp1_ff" ]]; then
  args=(--buffer-size 2560000 --data-path ufo/data/lafan_casbot02_50hz_10s.pkl)
elif [[ "$1" == "rp1" ]]; then
  args=(--buffer-size 2560000)
elif [[ "$1" != "rpo" ]]; then
  args=(--num-envs 1024 --num-env-steps 192000000 --buffer-size 2560000
        --num-agent-updates 16 --network-width 1024 --shared-critic --seed 4728)
fi
exec ./run_train.sh --robot casbot02 --training-profile "$1" --agent fb --gpu-ids all "${args[@]}"
