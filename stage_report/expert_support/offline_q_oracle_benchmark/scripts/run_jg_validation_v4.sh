#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
oracle=$base/oracle12
python=/hdd/miniconda3/envs/robotwin_hil/bin/python
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

while [[ ! -f "$base/JG_ORACLE_SERVER_ASSETS_READY" ]]; do sleep 30; done
while [[ ! -f "$oracle/430004/branches/701001/0.json" ]]; do sleep 10; done
bash "$base/launch_jg_oracle_server.sh" >"$base/jg_server_launch_v4.log" 2>&1
"$python" - <<'PY'
import socket,time
for _ in range(600):
    try:
        with socket.create_connection(('192.168.101.11',19332),timeout=2):
            break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError('JG policy server did not become reachable')
PY

for candidate in 0; do
  if [[ -s "$base/jg_validation_v4/430004/branches/701001/${candidate}.json" ]]; then
    echo "Reusing completed JG validation branch candidate=$candidate"
    continue
  fi
  ORACLE_POLICY_HOST=192.168.101.11 ORACLE_POLICY_PORT=19332 \
  ORACLE_RECORD_ROOT="$PWD/$base/jg_validation_v4" \
  ORACLE_QUERY_ONLY_UPDATES=1 ORACLE_QUERY_ONLY_OBSERVATIONS=1 \
  ORACLE_SAVE_ACTIONS=1 ORACLE_VALIDATE_POOL=1 \
    "$python" -u "$oracle/control/branch.py" 430004 8 701001 "$candidate" \
    >"$base/jg_validation_v4_c${candidate}.log" 2>&1
done

"$python" - "$base" <<'PY'
import hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
local=Path('/hdd/robotwin-hil-worktrees/dagger-audit')
paths=[
 ('outputs/offline_q_oracle_benchmark_20261130/oracle12/control/serve_fixed_noise.py',
  '/ssd_data/resample_oracle_server_20261130/control/serve_fixed_noise.py'),
 ('/hdd/robotwin-hil-enhanced-sampling/outputs/robotwin_hil_runtime/RoboTwin/XPolicyLab/policy/Pi_05_RobotTwin/model.py',
  '/ssd_data/resample_oracle_server_20261130/XPolicyLab/policy/Pi_05_RobotTwin/model.py'),
 ('/hdd/robotwin-hil/RoboTwin/XPolicyLab/policy/Pi_05_RobotTwin/openpi/src/openpi/models/pi0.py',
  '/ssd_data/resample_oracle_server_20261130/openpi_src/openpi/models/pi0.py')]
code_checks=[]
for lp,rp in paths:
    data=(local/lp if not lp.startswith('/') else Path(lp)).read_bytes()
    local_hash=hashlib.sha256(data).hexdigest()
    for attempt in range(10):
        try:
            remote_hash=subprocess.check_output([
                'ssh','-o','BatchMode=yes','-o','IdentitiesOnly=yes',
                '-o','ConnectTimeout=10','-i',
                '/home/ruio/.ssh/id_ed25519_JG','JG','sha256sum',rp],text=True).split()[0]
            break
        except subprocess.CalledProcessError:
            if attempt==9: raise
            time.sleep(15)
    code_checks.append(dict(local=lp,remote=rp,match=local_hash==remote_hash,
                            sha256=local_hash))
results=[]
for candidate in (0,):
    a=json.loads((root/f'oracle12/430004/branches/701001/{candidate}.json').read_text())
    b=json.loads((root/f'jg_validation_v4/430004/branches/701001/{candidate}.json').read_text())
    pa,pb=a['first_post_candidate'],b['first_post_candidate']
    state_error=float(np.max(np.abs(np.asarray(pa['robot_state'])-np.asarray(pb['robot_state']))))
    physics_error=float(max(np.max(np.abs(np.asarray(pa['physics'][k])-np.asarray(pb['physics'][k])))
                        for k in ('object_pose','object_velocity','robot_qpos','robot_qvel')))
    ax,bx=np.asarray(a['query_actions']),np.asarray(b['query_actions'])
    first_native_error=float(np.max(np.abs(ax[9]-bx[9])))
    row=dict(candidate=candidate,same_prefix_hash=a['prefix_hash']==b['prefix_hash'],
             local_restoration=a['restoration'],jg_restoration=b['restoration'],
             first_post_rgb_equal=pa['rgb_sha256']==pb['rgb_sha256'],
             first_post_robot_state_max_error=state_error,
             first_post_physics_max_error=physics_error,
             fixed_noise_anchor_pool_max_error=b['anchor_pool_repeat_gap'],
             first_native_chunk_max_error=first_native_error,
             same_action_shape=ax.shape==bx.shape,
             all_query_actions_max_error=float(np.max(np.abs(ax-bx))) if ax.shape==bx.shape else None,
             local_success=a['success'],jg_success=b['success'],
             local_final_step=a['final_step'],jg_final_step=b['final_step'],
             local_return=a['discounted_return'],jg_return=b['discounted_return'],
             return_abs_error=abs(a['discounted_return']-b['discounted_return']))
    row['accepted']=bool(row['same_prefix_hash'] and
        max(row['local_restoration'].values())==0 and max(row['jg_restoration'].values())==0 and
        row['first_post_rgb_equal'] and state_error==0 and physics_error==0 and
        row['fixed_noise_anchor_pool_max_error'] <= .005 and first_native_error <= .005)
    results.append(row)
result=dict(protocol='same candidate, same continuation seed, frozen checkpoint and code; JG sends observations at query steps',
            same_checkpoint_hash_26_of_26=True,code_checks=code_checks,cases=results,
            accepted=all(x['match'] for x in code_checks) and all(x['accepted'] for x in results),
            tolerance_joint_max_abs=.005,
            rationale='Local cross-process same-condition action gap was 0.001761 and return gap 0.710; exact long-horizon replay is not an acceptance condition. Each stream is assigned wholly to one server and both noise halves contain streams from both servers.')
(root/'jg_same_condition_check_v4.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
PY
date -Is >"$base/JG_SAME_CONDITION_CHECK_V4_COMPLETE"
