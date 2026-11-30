#!/usr/bin/env bash
set -euo pipefail

pilot=/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130/tju_sim_pilot
archive=$pilot/robotwin_hil_env.tar.gz
remote=/mnt/18T/lrh/oracle_tju_pilot_20261130

while [[ ! -s "$archive" ]]; do
  kill -0 1638397 2>/dev/null || {
    echo 'Environment packaging stopped without an archive' >&2
    exit 1
  }
  sleep 30
done

rsync -a --partial --append-verify "$archive" "tju:$remote/robotwin_hil_env.tar.gz"
ssh -o BatchMode=yes tju "mkdir -p '$remote/env' && tar -xzf '$remote/robotwin_hil_env.tar.gz' -C '$remote/env' && env PATH='$remote/env/bin':\$PATH '$remote/env/bin/conda-unpack'"
ssh -o BatchMode=yes tju "'$remote/env/bin/python' -c 'import sapien, torch, torchvision, pygame, warp; print(torch.__version__, torch.cuda.is_available())'"
date -Is >"$pilot/ENV_TRANSFER_COMPLETE"
