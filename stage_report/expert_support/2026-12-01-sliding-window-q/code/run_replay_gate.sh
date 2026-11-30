#!/usr/bin/env bash
set -euo pipefail

repo=/hdd/robotwin-hil-worktrees/dagger-audit
base="$repo/outputs/offline_q_oracle_benchmark_20261130"
out="$repo/outputs/sliding_window_q_learning_20261130/gate"
code=/hdd/robotwin-hil-worktrees/sliding-window-q-20261130/experiments/sliding_window_q_learning
python=/hdd/miniconda3/envs/robotwin_hil/bin/python

test -f "$base/EXPERIMENT_PIPELINE_COMPLETE" || {
  echo 'Canonical Oracle and conditional online pipeline have not completed; replay gate deferred.' >&2
  exit 2
}
for unit in resample-oracle12-dual-development-20261130.service \
            resample-finish-after-dev-dual-20261130.service \
            oracle-local-multiplex-pilot-20261130.service; do
  if systemctl --user is-active --quiet "$unit"; then
    echo "Canonical simulation or policy service still active: $unit" >&2
    exit 2
  fi
done

mkdir -p "$out"
"$python" -u "$code/replay_episode.py" --seed 420000 --run-id gate1 --gate \
  >"$out/420000_gate1.log" 2>&1
"$python" -u "$code/replay_episode.py" --seed 420000 --run-id gate2 --gate \
  >"$out/420000_gate2.log" 2>&1
"$python" "$code/compare_replays.py" \
  "$out/420000_gate1.npz" "$out/420000_gate2.npz" \
  --output "$out/420000_comparison.json"

echo 'Single-episode two-run replay gate complete. Review comparison before any bulk replay.'
