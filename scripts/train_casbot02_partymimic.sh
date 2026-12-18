#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

replay="${1:-1280000}"
if [[ $# -gt 1 || ( "$replay" != 1280000 && "$replay" != 2560000 ) ]]; then
  echo "Usage: $0 [1280000|2560000]" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
exec ./run_train.sh --robot casbot02 --training-profile rp1_half_penalty \
  --agent fb --gpu-ids all --lazy-expert --buffer-size "$replay" \
  --data-path ufo/data/casbot02_partymimic_10537_no_jumps_50hz_10s.pkl \
  --num-env-steps 384000000 \
  --work-dir "runs/casbot02_fb_rp1_half_penalty_partymimic_10537_z10_384m_seed52_b${replay}"
