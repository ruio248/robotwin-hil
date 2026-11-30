#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
export ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1 ORACLE_MULTIPLEX=1
export ORACLE_POLICY_HOST=127.0.0.1 ORACLE_POLICY_PORT=19330
test -f "$oracle/ANCHOR_TRAJECTORIES_COMPLETE"
test -f "$base/D100_SYNC_COMPLETE"
ss -ltn '( sport = :19330 )' | /usr/bin/grep -q 19330
"$python" "$base/audit_inputs.py" --require-complete >"$oracle/input_audit.log" 2>&1
if [[ ! -f "$oracle/ORACLE_DEVELOPMENT_COMPLETE" ]]; then
  "$python" -u "$oracle/control/run.py" --stage development --stream-half first \
    --external-server --pool-writer >"$oracle/oracle_development_first.log" 2>&1 &
  first_pid=$!
  "$python" -u "$oracle/control/run.py" --stage development --stream-half second \
    --external-server >"$oracle/oracle_development_second.log" 2>&1 &
  second_pid=$!
  wait "$first_pid"
  wait "$second_pid"
fi
"$python" "$base/evaluate_oracle.py" --stage development \
  >"$oracle/development_evaluation.log" 2>&1
date -Is >"$oracle/DUAL_DEVELOPMENT_EVALUATION_COMPLETE"
