#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
remote=/ssd_data/resample_offline_q_20261130
ssh_args='ssh -o BatchMode=yes -o IdentitiesOnly=yes -i /home/ruio/.ssh/id_ed25519_JG'

while true; do
  if $ssh_args JG "grep -qx 'D100 training complete' $remote/logs/d100_driver.log" 2>/dev/null; then
    break
  fi
  sleep 60
done
rsync -a -e "$ssh_args" "JG:$remote/runs/" "$base/jg_runs/"
for method in sarsa mc td5 iql; do
  for seed in 1042 2042 3042; do
    for step in 1000 3000 5000 10000; do
      test -s "$base/jg_runs/$method/100/$seed/q_$step.pt"
    done
  done
done
/hdd/miniconda3/envs/robotwin_hil/bin/python "$base/plot_learning_curves.py"
date -Is >"$base/D100_SYNC_COMPLETE"
