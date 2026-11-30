#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
source_dir="$base/collect50/place_dual_shoes/data"
oracle="$base/oracle12"

while true; do
  count=$(find "$source_dir" -maxdepth 1 -type f -name '*_sft.npz' 2>/dev/null | wc -l || true)
  if [[ "$count" -eq 50 ]] && ! ss -ltn '( sport = :19329 )' | grep -q 127.0.0.1; then
    break
  fi
  sleep 30
done

"$python" "$base/audit_inputs.py" --require-complete >"$oracle/input_audit.log" 2>&1
"$python" -u "$oracle/control/driver.py" >"$oracle/collect.log" 2>&1
"$python" -u "$oracle/control/run.py" --stage development >"$oracle/oracle_development.log" 2>&1
"$python" -u "$base/evaluate_oracle.py" --stage development >"$oracle/development_evaluation.log" 2>&1
