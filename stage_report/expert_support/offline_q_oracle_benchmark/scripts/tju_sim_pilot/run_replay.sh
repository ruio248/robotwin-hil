#!/usr/bin/env bash
set -euo pipefail

pilot=/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130/tju_sim_pilot
remote=/mnt/18T/lrh/oracle_tju_pilot_20261130
repo=$remote/repo
oracle=$repo/outputs/offline_q_oracle_benchmark_20261130/oracle12

while [[ ! -f "$pilot/ENV_TRANSFER_COMPLETE" ]]; do
  systemctl --user is-active --quiet resample-tju-sim-transfer-20261130.service || {
    echo 'Remote environment transfer stopped before completion' >&2
    exit 1
  }
  sleep 30
done

ssh -o BatchMode=yes tju 'ss -ltn "( sport = :19330 )" | grep -q LISTEN'
ssh -o BatchMode=yes tju \
  "cd '$repo' && CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONPATH='$remote/curobo_src' ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1 ORACLE_MULTIPLEX=1 ORACLE_POLICY_HOST=127.0.0.1 ORACLE_POLICY_PORT=19330 ORACLE_SAVE_ACTIONS=1 ORACLE_RECORD_ROOT='$remote/pilot_records' '$remote/env/bin/python' -u '$oracle/control/branch.py' 430004 8 701001 0 >'$remote/remote_replay.log' 2>&1"
scp -q "tju:$remote/pilot_records/430004/branches/701001/0.json" \
  "$pilot/remote_430004_701001_0.json"
python3 "$pilot/compare_replay.py" >"$pilot/compare_replay.log" 2>&1
date -Is >"$pilot/STRICT_REPLAY_PASS"
