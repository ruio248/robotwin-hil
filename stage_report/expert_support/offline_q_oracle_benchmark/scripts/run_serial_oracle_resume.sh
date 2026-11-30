#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
export ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1
test -f "$oracle/ANCHOR_TRAJECTORIES_COMPLETE"
"$python" "$base/audit_inputs.py" --require-complete >"$oracle/input_audit.log" 2>&1
if [[ ! -f "$oracle/ORACLE_DEVELOPMENT_COMPLETE" ]]; then
  "$python" -u "$oracle/control/run.py" --stage development \
    >"$oracle/oracle_development.log" 2>&1
fi
"$python" "$base/evaluate_oracle.py" --stage development \
  >"$oracle/development_evaluation.log" 2>&1
date -Is >"$oracle/SERIAL_DEVELOPMENT_EVALUATION_COMPLETE"
