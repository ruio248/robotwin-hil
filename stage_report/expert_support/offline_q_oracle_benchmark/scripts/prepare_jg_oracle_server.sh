#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
remote=/ssd_data/resample_oracle_server_20261130
ssh_args='ssh -o BatchMode=yes -o IdentitiesOnly=yes -i /home/ruio/.ssh/id_ed25519_JG'
runtime=/hdd/robotwin-hil-enhanced-sampling/outputs/robotwin_hil_runtime/RoboTwin
openpi=/hdd/robotwin-hil/RoboTwin/XPolicyLab/policy/Pi_05_RobotTwin/openpi/src
checkpoint=checkpoints/h10/tju_a800_eval_20261117/checkpoints/place_dual_shoes/full_h10_sft/4999
control=outputs/offline_q_oracle_benchmark_20261130/oracle12/control

$ssh_args JG "mkdir -p $remote/XPolicyLab $remote/openpi_src $remote/checkpoint $remote/control $remote/env_cfg/robot"
rsync -a -e "$ssh_args" "$runtime/XPolicyLab/" "JG:$remote/XPolicyLab/"
rsync -a -e "$ssh_args" "$openpi/" "JG:$remote/openpi_src/"
rsync -a -e "$ssh_args" "$runtime/env_cfg/aloha_agilex.yml" "JG:$remote/env_cfg/"
rsync -a -e "$ssh_args" "$runtime/env_cfg/robot/_robot_info.json" "JG:$remote/env_cfg/robot/"
$ssh_args JG '/home/ruihao/.local/bin/uv pip install --python /home/ruihao/openpi-rtc-sync/.venv/bin/python msgpack-numpy==0.4.8'
transfer_group() {
  local group=$1
  local list=outputs/offline_q_oracle_benchmark_20261130/jg_transfer_lists/$group.txt
  local attempt
  for attempt in {1..10}; do
    if rsync -a --partial --append-verify --timeout=120 --bwlimit=4m \
        --files-from="$list" -e "$ssh_args" "$checkpoint/" "JG:$remote/checkpoint/"; then
      printf 'Checkpoint group %s complete\n' "$group"
      return 0
    fi
    printf 'Checkpoint group %s interrupted; retry %s/10\n' "$group" "$attempt" >&2
    sleep 10
  done
  return 1
}
pids=()
for group in {0..4}; do
  transfer_group "$group" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
test "$status" -eq 0
rsync -a -e "$ssh_args" "$control/serve_fixed_noise.py" \
  outputs/offline_q_oracle_benchmark_20261130/checkpoint_hash.json \
  "JG:$remote/control/"

$ssh_args JG "/home/ruihao/openpi-rtc-sync/.venv/bin/python - $remote" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/'control/checkpoint_hash.json').read_text())
assert len(manifest['files'])==26
for item in manifest['files']:
    h=hashlib.sha256()
    with (root/'checkpoint'/item['path']).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    assert h.hexdigest()==item['sha256'],item['path']
print('JG checkpoint files match frozen Ubuntu checkpoint: 26/26',flush=True)
PY
cat >"$control/jg_policy.yml" <<EOF
policy_name: Pi_05_RobotTwin
task_name: place_dual_shoes
action_type: joint
env_cfg_type: aloha_agilex
train_config_name: pi05_place_dual_shoes_official50_h10_state_5000_20261117
repo_id: place_dual_shoes_official50_h10_v30_20261117
model_path: $remote/checkpoint
lora: false
host: 0.0.0.0
port: 19332
protocol: ws
EOF
rsync -a -e "$ssh_args" "$control/jg_policy.yml" "JG:$remote/control/policy.yml"
date -Is >outputs/offline_q_oracle_benchmark_20261130/JG_ORACLE_SERVER_ASSETS_READY
