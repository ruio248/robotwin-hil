#!/usr/bin/env bash
set -euo pipefail

base=/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python

while [[ ! -f "$oracle/preliminary_four_repeat_audit.json" ]]; do
  ready=$("$python" - "$oracle" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
anchors=[x for x in json.loads((root/'anchor_plan.json').read_text())['anchors']
         if x['split']=='development']
streams=(701001,701002,701005,701006)
print(sum((root/str(x['scene_seed'])/'branches'/str(stream)/f'{i}.json').is_file()
          for x in anchors for stream in streams for i in range(32)))
PY
  )
  if [[ "$ready" == 1024 ]]; then
    "$python" "$base/preliminary_four_repeat.py" >"$oracle/preliminary_four_repeat.log" 2>&1
    break
  fi
  systemctl --user is-active --quiet resample-oracle12-dual-development-20261130.service || {
    echo "Oracle development stopped with $ready/1024 preliminary records" >&2
    exit 1
  }
  sleep 30
done
