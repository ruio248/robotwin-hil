#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python

while [[ ! -f "$base/JG_SAME_CONDITION_CHECK_V4_COMPLETE" ]]; do
  if [[ -f "$base/JG_ORACLE_SERVER_ASSETS_READY" ]] && \
     ! systemctl --user is-active --quiet resample-jg-oracle-validation-v4-20261130.service; then
    sleep 30
    if ! systemctl --user is-active --quiet resample-jg-oracle-validation-v4-20261130.service; then
      echo 'JG validation exited before comparison' >&2
      exit 1
    fi
  fi
  sleep 30
done

if ! "$python" - "$base/jg_same_condition_check_v4.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['accepted'] and len(r['cases'])>=1
assert r['same_checkpoint_hash_26_of_26']
assert all(x['match'] for x in r['code_checks'])
assert all(x['accepted'] for x in r['cases'])
PY
then
  date -Is >"$base/JG_INTERLEAVED_REJECTED_EQUIVALENCE"
  exit 0
fi

# Each continuation stream stays on one policy server. Interleaving balances
# the two independent four-stream Oracle halves across Ubuntu and JG.
date -Is >"$base/JG_INTERLEAVED_SWITCH_IN_PROGRESS"
systemctl --user stop resample-finish-after-dev-serial-20261130.service
systemctl --user stop resample-oracle12-serial-resume-20261130.service
systemd-run --user --unit=resample-oracle-dev-ubuntu-20261130 --collect \
  --property=Restart=on-failure --property=RestartSec=30 \
  /bin/bash "$base/run_oracle_interleaved_worker.sh" development ubuntu
systemd-run --user --unit=resample-oracle-dev-jg-20261130 --collect \
  --property=Restart=on-failure --property=RestartSec=30 \
  /bin/bash "$base/run_oracle_interleaved_worker.sh" development jg
systemd-run --user --unit=resample-finish-after-dev-interleaved-20261130 --collect \
  --property=Restart=on-failure --property=RestartSec=30 \
  /bin/bash "$base/run_after_development_interleaved.sh"
date -Is >"$base/JG_INTERLEAVED_ORACLE_STARTED"
