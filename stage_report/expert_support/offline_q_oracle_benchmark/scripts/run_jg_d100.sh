#!/usr/bin/env bash
set -euo pipefail
root=/ssd_data/resample_offline_q_20261130
python=/home/ruihao/train_critic/.venv/bin/python3
"$python" - "$root" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
extra = json.loads((root/'extra_train.json').read_text())
split = json.loads((root/'split.json').read_text())
assert len(extra) == len(set(extra)) == 50
assert not set(extra) & set(split['train']+split['validation']+split['evaluation'])
assert all((root/'data'/f'{seed}_sft.npz').is_file() for seed in extra)
PY
mkdir -p "$root/logs" "$root/runs"
for seed in 1042 2042 3042; do
  pids=()
  for method in sarsa mc td5 iql; do
    "$python" "$root/train_offline_q.py" \
      --data "$root" --output "$root/runs" --extra "$root/extra_train.json" \
      --method "$method" --seed "$seed" --steps 10000 \
      >"$root/logs/d100_${method}_${seed}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  printf 'completed D100 seed=%s\n' "$seed"
done
printf 'D100 training complete\n'
