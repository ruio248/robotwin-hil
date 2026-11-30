#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
test -f "$base/JG_ORACLE_SERVER_ASSETS_READY"
systemctl --user is-active --quiet resample-jg-policy-keepalive-20261130.service
ssh_args='ssh -o BatchMode=yes -o IdentitiesOnly=yes -i /home/ruio/.ssh/id_ed25519_JG'
remote=/ssd_data/resample_oracle_server_20261130
$ssh_args JG "sed 's/^port: 19332$/port: 19333/' \
  $remote/control/policy.yml >$remote/control/policy2.yml && \
  systemd-run --user --unit=resample-oracle-policy2-20261130 --collect \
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
  --config_path $remote/control/policy2.yml --host 0.0.0.0 --port 19333"
