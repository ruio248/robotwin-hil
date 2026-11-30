#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
oracle=$base/oracle12

while true; do
  if [[ -f "$base/D100_SYNC_COMPLETE" && -f "$oracle/ORACLE_DEVELOPMENT_COMPLETE" ]]; then
    # The development collector also writes a provisional evaluation. Let it exit
    # before rescoring with all D50 and D100 checkpoints to avoid a write race.
    if ! systemctl --user is-active --quiet resample-oracle12-run-audit-20261130.service; then
      break
    fi
  fi
  sleep 60
done

if [[ ! -f "$base/selection_lock.json" ]]; then
  "$python" "$base/evaluate_oracle.py" --stage development >"$base/development_full.log" 2>&1
  "$python" "$base/lock_selection.py" >"$base/selection.log" 2>&1
fi

if [[ ! -f "$oracle/ORACLE_FINAL_COMPLETE" ]]; then
  "$python" -u "$oracle/control/run.py" --stage final >"$oracle/oracle_final.log" 2>&1
fi
"$python" "$base/evaluate_oracle.py" --stage final >"$base/final_evaluation.log" 2>&1
"$python" "$base/plot_oracle.py" >"$base/figures.log" 2>&1

if "$python" - "$base/selection_lock.json" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    eligible=json.load(f)['closed_loop_eligible']
sys.exit(0 if eligible else 1)
PY
then
  if [[ ! -f "$base/online/ONLINE_COMPLETE" ]]; then
    "$python" -u "$base/online/control/driver.py" >"$base/online/online.log" 2>&1
  fi
  "$python" "$base/report_online.py" >"$base/online/report.log" 2>&1
fi

"$python" "$base/assemble_report.py" >"$base/assemble.log" 2>&1
date -Is >"$base/EXPERIMENT_PIPELINE_COMPLETE"
