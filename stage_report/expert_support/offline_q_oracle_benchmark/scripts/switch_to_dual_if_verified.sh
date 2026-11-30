#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python

while [[ ! -f "$base/JG_SAME_CONDITION_CHECK_COMPLETE" ]]; do
  if ! systemctl --user is-active --quiet resample-jg-oracle-validation-v3-20261130.service; then
    # The validation service may be starting; require the ready asset marker.
    if [[ -f "$base/JG_ORACLE_SERVER_ASSETS_READY" ]]; then
      sleep 30
      if ! systemctl --user is-active --quiet resample-jg-oracle-validation-v3-20261130.service; then
        echo 'JG validation service stopped before writing comparison' >&2
        exit 1
      fi
    fi
  fi
  sleep 30
done

mode=$("$python" - "$base/jg_same_condition_check.json" <<'PY'
import json,sys
row=json.load(open(sys.argv[1]))
def passed(r):
    return bool(r and r['same_prefix_hash'] and r['same_success'] and r['same_final_step']
        and r['same_reward_length'] and r['max_abs_reward_error'] is not None
        and r['max_abs_reward_error'] <= 1e-3 and r['abs_return_error'] <= 1e-3
        and r['same_query_action_shape'] and r['max_abs_action_error'] is not None
        and r['max_abs_action_error'] <= 1e-4
        and max(r['local_restoration'].values()) == 0
        and max(r['jg_restoration'].values()) == 0)
if not passed(row):
    sys.exit(1)
print('triple' if passed(row.get('second_server')) else 'dual')
PY
) || {
  date -Is >"$base/JG_DUAL_REJECTED_EQUIVALENCE"
  exit 0
}

# Existing records are immutable and the selected stream groups are disjoint.
date -Is >"$base/JG_DUAL_SWITCH_IN_PROGRESS"
systemctl --user stop resample-finish-after-dev-20261130.service
systemctl --user stop resample-oracle12-run-audit-20261130.service
systemctl --user stop resample-finish-after-dev-serial-20261130.service
systemctl --user stop resample-oracle12-serial-resume-20261130.service
if [[ "$mode" == triple ]]; then
  for shard in 0 1 2; do
    systemd-run --user --unit="resample-oracle-dev-shard${shard}-20261130" --collect \
      --property=Restart=on-failure --property=RestartSec=30 \
      /bin/bash "$base/run_oracle_shard.sh" development "$shard"
  done
  systemd-run --user --unit=resample-finish-after-dev-triple-20261130 --collect \
    --property=Restart=on-failure --property=RestartSec=30 \
    /bin/bash "$base/run_after_development_triple.sh"
  date -Is >"$base/JG_TRIPLE_ORACLE_STARTED"
else
  systemd-run --user --unit=resample-oracle-dev-first-20261130 --collect \
    --property=Restart=on-failure --property=RestartSec=30 \
    /bin/bash "$base/run_oracle_half.sh" development first
  systemd-run --user --unit=resample-oracle-dev-second-20261130 --collect \
    --property=Restart=on-failure --property=RestartSec=30 \
    /bin/bash "$base/run_oracle_half.sh" development second
  systemd-run --user --unit=resample-finish-after-dev-dual-20261130 --collect \
    --property=Restart=on-failure --property=RestartSec=30 \
    /bin/bash "$base/run_after_development_dual.sh"
  date -Is >"$base/JG_DUAL_ORACLE_STARTED"
fi
