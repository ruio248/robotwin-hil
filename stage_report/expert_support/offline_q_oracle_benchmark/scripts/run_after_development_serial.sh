#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
oracle=$base/oracle12
export ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1

while [[ ! -f "$base/D100_SYNC_COMPLETE" || \
         ! -f "$oracle/SERIAL_DEVELOPMENT_EVALUATION_COMPLETE" ]]; do
  if [[ -f "$base/JG_DUAL_SWITCH_IN_PROGRESS" || \
        -f "$base/JG_INTERLEAVED_SWITCH_IN_PROGRESS" ]]; then
    exit 0
  fi
  if ! systemctl --user is-active --quiet resample-oracle12-serial-resume-20261130.service; then
    echo 'Serial Oracle service stopped before development evaluation' >&2
    exit 1
  fi
  sleep 30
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
bash "$base/publish_report.sh" >"$base/publish.log" 2>&1
date -Is >"$base/EXPERIMENT_PIPELINE_COMPLETE"
