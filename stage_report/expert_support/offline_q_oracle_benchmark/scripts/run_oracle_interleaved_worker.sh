#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
stage=${1:?development or final}
node=${2:?ubuntu or jg}
[[ "$stage" == development || "$stage" == final ]]
[[ "$node" == ubuntu || "$node" == jg ]]
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
export ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1
args=(--stage "$stage" --stream-half "$node")
if [[ "$node" == jg ]]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  export ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19332
  args+=(--external-server)
else
  unset ORACLE_POLICY_HOST ORACLE_POLICY_PORT
fi
"$python" -u "$oracle/control/run.py" "${args[@]}" \
  >"$oracle/oracle_${stage}_${node}.log" 2>&1
date -Is >"$oracle/ORACLE_${stage^^}_${node^^}_WORKER_DONE"
