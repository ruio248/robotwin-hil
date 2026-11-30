#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python

while [[ ! -f "$base/JG_ORACLE_SERVER_ASSETS_READY" ]]; do
  sleep 30
done
while [[ ! -f "$oracle/430004/branches/701001/0.json" ]]; do
  sleep 10
done
bash "$base/launch_jg_oracle_server.sh" >"$base/jg_server_launch.log" 2>&1
"$python" - <<'PY'
import socket,time
for attempt in range(600):
    try:
        with socket.create_connection(('192.168.101.11',19332),timeout=2):
            print('JG policy server reachable',flush=True)
            break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError('JG policy server did not become reachable')
PY
ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19332 \
ORACLE_RECORD_ROOT="$PWD/$base/jg_validation" \
ORACLE_SAVE_ACTIONS=1 \
  "$python" -u "$oracle/control/branch.py" 430004 8 701001 0 \
  >"$base/jg_validation.log" 2>&1
second_ready=false
if bash "$base/launch_jg_oracle_server2.sh" >"$base/jg_server2_launch.log" 2>&1; then
  if "$python" - <<'PY'
import socket,time
for attempt in range(90):
    try:
        with socket.create_connection(('192.168.101.11',19333),timeout=2):
            print('JG second policy server reachable',flush=True)
            break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError('JG second policy server did not become reachable')
PY
  then
    if ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19333 \
       ORACLE_RECORD_ROOT="$PWD/$base/jg_validation2" \
       ORACLE_SAVE_ACTIONS=1 \
       "$python" -u "$oracle/control/branch.py" 430004 8 701001 0 \
       >"$base/jg_validation2.log" 2>&1; then
      second_ready=true
    fi
  fi
fi
"$python" - "$base" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
a=json.loads((root/'oracle12/430004/branches/701001/0.json').read_text())
def comparison(b):
    x=np.array(a['rewards']);y=np.array(b['rewards'])
    ax=np.asarray(a['query_actions']);bx=np.asarray(b['query_actions'])
    same_action_shape=ax.shape==bx.shape
    return dict(
        scene_seed=430004,anchor_query=8,continuation_seed=701001,candidate=0,
        same_prefix_hash=a['prefix_hash']==b['prefix_hash'],
        same_success=a['success']==b['success'],same_final_step=a['final_step']==b['final_step'],
        local_success=a['success'],jg_success=b['success'],
        local_final_step=a['final_step'],jg_final_step=b['final_step'],
        same_reward_length=len(x)==len(y),
        max_abs_reward_error=float(np.max(np.abs(x-y))) if len(x)==len(y) else None,
        same_query_action_shape=same_action_shape,
        max_abs_action_error=float(np.max(np.abs(ax-bx))) if same_action_shape else None,
        query_action_count=len(ax),
        local_return=a['discounted_return'],jg_return=b['discounted_return'],
        abs_return_error=abs(a['discounted_return']-b['discounted_return']),
        local_restoration=a['restoration'],jg_restoration=b['restoration'],
    )
b=json.loads((root/'jg_validation/430004/branches/701001/0.json').read_text())
result=comparison(b)
second=root/'jg_validation2/430004/branches/701001/0.json'
result['second_server']=comparison(json.loads(second.read_text())) if second.is_file() else None
(root/'jg_same_condition_check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
PY
date -Is >"$base/JG_SAME_CONDITION_CHECK_COMPLETE"
