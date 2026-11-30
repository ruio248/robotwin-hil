#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
oracle=$base/oracle12

while [[ ! -f "$base/D100_SYNC_COMPLETE" || ! -f "$oracle/ORACLE_DEVELOPMENT_COMPLETE" || \
         ! -f "$oracle/ORACLE_DEVELOPMENT_SHARD0_WORKER_DONE" || \
         ! -f "$oracle/ORACLE_DEVELOPMENT_SHARD1_WORKER_DONE" || \
         ! -f "$oracle/ORACLE_DEVELOPMENT_SHARD2_WORKER_DONE" ]]; do
  for shard in 0 1 2; do
    if [[ ! -f "$oracle/ORACLE_DEVELOPMENT_SHARD${shard}_WORKER_DONE" ]] && \
       ! systemctl --user is-active --quiet "resample-oracle-dev-shard${shard}-20261130.service"; then
      echo "Development shard $shard stopped before completion" >&2
      exit 1
    fi
  done
  sleep 30
done

if [[ ! -f "$base/selection_lock.json" ]]; then
  "$python" "$base/evaluate_oracle.py" --stage development >"$base/development_full.log" 2>&1
  "$python" "$base/lock_selection.py" >"$base/selection.log" 2>&1
fi

if [[ ! -f "$oracle/ORACLE_FINAL_COMPLETE" ]]; then
  for shard in 0 1 2; do
    systemd-run --user --unit="resample-oracle-final-shard${shard}-20261130" --collect \
      --property=Restart=on-failure --property=RestartSec=30 \
      /bin/bash "$base/run_oracle_shard.sh" final "$shard"
  done
  while [[ ! -f "$oracle/ORACLE_FINAL_COMPLETE" || \
           ! -f "$oracle/ORACLE_FINAL_SHARD0_WORKER_DONE" || \
           ! -f "$oracle/ORACLE_FINAL_SHARD1_WORKER_DONE" || \
           ! -f "$oracle/ORACLE_FINAL_SHARD2_WORKER_DONE" ]]; do
    for shard in 0 1 2; do
      if [[ ! -f "$oracle/ORACLE_FINAL_SHARD${shard}_WORKER_DONE" ]] && \
         ! systemctl --user is-active --quiet "resample-oracle-final-shard${shard}-20261130.service"; then
        echo "Final shard $shard stopped before completion" >&2
        exit 1
      fi
    done
    sleep 30
  done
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
