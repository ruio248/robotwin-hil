#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
stage=${1:?development or final}
half=${2:?first or second}
[[ "$stage" == development || "$stage" == final ]]
[[ "$half" == first || "$half" == second ]]
base=outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
oracle=$base/oracle12
if [[ "$half" == second ]]; then
  export ORACLE_POLICY_HOST=192.168.101.11
  export ORACLE_POLICY_PORT=19332
  "$python" -u "$oracle/control/run.py" --stage "$stage" --stream-half second \
    --external-server >"$oracle/oracle_${stage}_second.log" 2>&1
else
  "$python" -u "$oracle/control/run.py" --stage "$stage" --stream-half first \
    >"$oracle/oracle_${stage}_first.log" 2>&1
fi
date -Is >"$oracle/ORACLE_${stage^^}_${half^^}_WORKER_DONE"
