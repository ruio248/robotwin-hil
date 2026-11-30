#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
export ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1 ORACLE_MULTIPLEX=1
export ORACLE_POLICY_HOST=127.0.0.1 ORACLE_POLICY_PORT=19330

while [[ ! -f "$oracle/DUAL_DEVELOPMENT_EVALUATION_COMPLETE" ]]; do
  systemctl --user is-active --quiet resample-oracle12-dual-development-20261130.service || {
    echo 'Dual Oracle development stopped before evaluation' >&2
    exit 1
  }
  systemctl --user is-active --quiet oracle-local-multiplex-pilot-20261130.service || {
    echo 'Shared Ubuntu policy server stopped during development' >&2
    exit 1
  }
  sleep 30
done

if [[ ! -f "$base/selection_lock.json" ]]; then
  "$python" "$base/evaluate_oracle.py" --stage development >"$base/development_full.log" 2>&1
  "$python" "$base/lock_selection.py" >"$base/selection.log" 2>&1
fi

if [[ ! -f "$oracle/ORACLE_FINAL_COMPLETE" ]]; then
  "$python" -u "$oracle/control/run.py" --stage final --stream-half first \
    --external-server --pool-writer >"$oracle/oracle_final_first.log" 2>&1 &
  first_pid=$!
  "$python" -u "$oracle/control/run.py" --stage final --stream-half second \
    --external-server >"$oracle/oracle_final_second.log" 2>&1 &
  second_pid=$!
  wait "$first_pid"
  wait "$second_pid"
fi

"$python" "$base/evaluate_oracle.py" --stage final >"$base/final_evaluation.log" 2>&1
"$python" "$base/plot_oracle.py" >"$base/figures.log" 2>&1
systemctl --user stop oracle-local-multiplex-pilot-20261130.service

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
"$python" "$base/verify_complete.py" >"$base/final_verification.json" 2>"$base/final_verification.err"
date -Is >"$base/EXPERIMENT_PIPELINE_COMPLETE"
