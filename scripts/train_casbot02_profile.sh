#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 {g1|rp1|rp1_ff|rp1_half_penalty|rp1_half_action_rate|rp1_half_action_rate_half_mass|rp1_velocity|rp1_velocity_amp|rp1_velocity_amp_command|g1_release|rpo}" >&2
  exit 2
}
[[ $# -eq 1 ]] || usage
case "$1" in
  rp1_ff|rp1_half_penalty|rp1_half_action_rate|rp1_half_action_rate_half_mass|rp1_velocity)
    args=(--buffer-size 2560000 --data-path ufo/data/lafan_casbot02_50hz_10s.pkl) ;;
  rp1|rp1_velocity_amp|rp1_velocity_amp_command) args=(--buffer-size 2560000) ;;
  g1|g1_release)
    args=(--num-envs 1024 --num-env-steps 192000000 --buffer-size 2560000
          --num-agent-updates 16 --network-width 1024 --shared-critic --seed 4728) ;;
  rpo) args=() ;;
  *) usage ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
exec ./run_train.sh --robot casbot02 --training-profile "$1" --agent fb --gpu-ids all "${args[@]}"
