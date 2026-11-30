#!/usr/bin/env bash
set -euo pipefail
base=/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
while :; do
  "$python" - "$base" <<'PY' >>"$base/oracle_monitor.jsonl"
from datetime import datetime
from pathlib import Path
import json,subprocess,sys
base=Path(sys.argv[1]);root=base/'oracle12'
records=list(root.glob('[0-9]*/branches/*/*.json'))
def state(name):
    return subprocess.run(['systemctl','--user','is-active',name],capture_output=True,
                          text=True,check=False).stdout.strip()
print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),
    records=len(records),target=3072,
    development_complete=(root/'ORACLE_DEVELOPMENT_COMPLETE').exists(),
    final_complete=(root/'ORACLE_FINAL_COMPLETE').exists(),
    pipeline_complete=(base/'EXPERIMENT_PIPELINE_COMPLETE').exists(),
    development_service=state('resample-oracle12-dual-development-20261130.service'),
    finisher_service=state('resample-finish-after-dev-dual-20261130.service'),
    policy_server=state('oracle-local-multiplex-pilot-20261130.service'))),flush=True)
PY
  [[ ! -f "$base/EXPERIMENT_PIPELINE_COMPLETE" ]] || break
  sleep 3600
done
