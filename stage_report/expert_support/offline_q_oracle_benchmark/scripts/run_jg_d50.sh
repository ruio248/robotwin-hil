#!/usr/bin/env bash
set -euo pipefail
root=/ssd_data/resample_offline_q_20261130
python=/home/ruihao/train_critic/.venv/bin/python3
mkdir -p "$root/logs" "$root/runs"
for seed in 1042 2042 3042; do
  pids=()
  for method in sarsa mc td5 iql; do
    "$python" "$root/train_offline_q.py" \
      --data "$root" --output "$root/runs" \
      --method "$method" --seed "$seed" --steps 10000 \
      >"$root/logs/${method}_${seed}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  printf 'completed seed=%s\n' "$seed"
done
printf 'D50 training complete\n'
