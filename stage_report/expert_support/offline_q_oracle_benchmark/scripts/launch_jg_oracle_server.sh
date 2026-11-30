#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
test -f "$base/JG_ORACLE_SERVER_ASSETS_READY"
ssh_args='ssh -o BatchMode=yes -o IdentitiesOnly=yes -i /home/ruio/.ssh/id_ed25519_JG'
remote=/ssd_data/resample_oracle_server_20261130
if ! systemctl --user is-active --quiet resample-jg-policy-keepalive-20261130.service; then
  systemd-run --user --unit=resample-jg-policy-keepalive-20261130 --collect \
    --property=Restart=always --property=RestartSec=10 \
    /usr/bin/ssh -o BatchMode=yes -o IdentitiesOnly=yes \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -i /home/ruio/.ssh/id_ed25519_JG JG sleep infinity
fi
if $ssh_args JG 'systemctl --user is-active --quiet resample-oracle-policy-20261130.service'; then
  echo 'Reusing active JG oracle policy server'
  exit 0
fi
$ssh_args JG "systemd-run --user --unit=resample-oracle-policy-20261130 --collect \
  --property=Restart=on-failure --property=RestartSec=30 \
  --property=WorkingDirectory=$remote \
  --setenv=PYTHONPATH=$remote:$remote/XPolicyLab:$remote/openpi_src \
  --setenv=CUDA_VISIBLE_DEVICES=0 \
  --setenv=XLA_PYTHON_CLIENT_PREALLOCATE=false \
  --setenv=XLA_PYTHON_CLIENT_MEM_FRACTION=0.65 \
  --setenv=XDG_CACHE_HOME=$remote/cache \
  --setenv=ROBOTWIN_ROOT=$remote \
  /home/ruihao/openpi-rtc-sync/.venv/bin/python -u \
  $remote/control/serve_fixed_noise.py Pi_05_RobotTwin \
  $remote/XPolicyLab/setup_policy_server.py \
  --config_path $remote/control/policy.yml --host 0.0.0.0 --port 19332"
