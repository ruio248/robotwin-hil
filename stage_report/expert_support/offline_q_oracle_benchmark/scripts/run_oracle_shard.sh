#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
stage=${1:?development or final}
shard=${2:?0, 1, or 2}
[[ "$stage" == development || "$stage" == final ]]
[[ "$shard" == 0 || "$shard" == 1 || "$shard" == 2 ]]
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
args=(--stage "$stage" --stream-half "shard$shard")
case "$shard" in
  0) unset ORACLE_POLICY_HOST ORACLE_POLICY_PORT ;;
  1) export ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19332
     args+=(--external-server) ;;
  2) export ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19333
     args+=(--external-server) ;;
esac
"$python" -u "$oracle/control/run.py" "${args[@]}" \
  >"$oracle/oracle_${stage}_shard${shard}.log" 2>&1
date -Is >"$oracle/ORACLE_${stage^^}_SHARD${shard}_WORKER_DONE"
