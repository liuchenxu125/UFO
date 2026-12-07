#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( "$1" != "g1" && "$1" != "rp1" && "$1" != "g1_release" && "$1" != "rpo" ) ]]; then
  echo "Usage: $0 {g1|rp1|g1_release|rpo}" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
# G1, RP1 and G1 release share a comparison budget. RPO uses its official FB defaults.
args=()
if [[ "$1" != "rpo" ]]; then
  args=(--num-envs 1024 --num-env-steps 192000000 --buffer-size 2560000
        --num-agent-updates 16 --network-width 1024 --shared-critic --seed 4728)
fi
exec ./run_train.sh --robot casbot02 --training-profile "$1" --agent fb --gpu-ids all "${args[@]}"
