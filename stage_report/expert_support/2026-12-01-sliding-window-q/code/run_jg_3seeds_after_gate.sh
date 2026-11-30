#!/usr/bin/env bash
set -euo pipefail

base=/ssd_data/resample_offline_q_20261130
out=/ssd_data/resample_sliding_q_20261130
code="$out/code"
python=/home/ruihao/train_critic/.venv/bin/python3

export SLIDING_BASE="$base"
export SLIDING_OLD="$base"
export SLIDING_OUT="$out"
export SLIDING_REPO="$out"
export CUDA_VISIBLE_DEVICES=0

test -f "$out/HANDOFF_VERIFIED.json"
(
  cd "$out"
  sha256sum -c MANIFEST.sha256
)
"$python" "$code/verify_jg_bundle.py"

mkdir -p "$out/logs"
for seed in 1042 2042 3042; do
  log="$out/logs/stride2_sarsa_seed${seed}.log"
  if "$python" "$code/verify_jg_training.py" --seed "$seed" >/dev/null 2>&1; then
    echo "Verified existing Stride2 seed $seed; skipping retrain"
    continue
  fi
  while true; do
    used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1024 )); then break; fi
    echo "JG GPU0 is occupied ($used MiB); waiting before seed $seed"
    sleep 30
  done
  echo "Starting verified Stride2 seed $seed; log=$log"
  "$python" -u "$code/train_sliding.py" --stride 2 --seed "$seed" --device cuda \
    >"$log" 2>&1
  "$python" "$code/verify_jg_training.py" --seed "$seed" >"$out/logs/seed${seed}_verification.json"
  echo "Completed seed $seed"
done
"$python" "$code/verify_jg_training.py" >"$out/logs/all_seed_verification.json"
