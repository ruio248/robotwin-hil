#!/usr/bin/env bash
set -euo pipefail
cd /hdd/robotwin-hil-worktrees/dagger-audit
base=outputs/offline_q_oracle_benchmark_20261130
source_dir="$base/collect50/place_dual_shoes"
remote=/ssd_data/resample_offline_q_20261130
ssh_args='ssh -o BatchMode=yes -o IdentitiesOnly=yes -i /home/ruio/.ssh/id_ed25519_JG'

while true; do
  if [[ -f "$source_dir/screened.json" && -d "$source_dir/data" ]]; then
    count=$(find "$source_dir/data" -maxdepth 1 -name '*_sft.npz' -type f | wc -l)
    if [[ "$count" -eq 50 ]]; then break; fi
  fi
  sleep 30
done

/hdd/miniconda3/envs/robotwin_hil/bin/python "$base/audit_inputs.py" --require-complete

python3 - "$source_dir" "$base/extra_train.json" <<'PY'
import json, sys
from pathlib import Path
folder, output = map(Path, sys.argv[1:])
rows = json.loads((folder/'screened.json').read_text())['episodes']
seeds = [r['scene_seed'] for r in rows]
assert len(seeds) == len(set(seeds)) == 50
assert all((folder/'data'/f'{seed}_sft.npz').is_file() for seed in seeds)
output.write_text(json.dumps(seeds, indent=2)+'\n')
PY

rsync -a -e "$ssh_args" "$source_dir/data/" "JG:$remote/data/"
rsync -a -e "$ssh_args" "$base/extra_train.json" "JG:$remote/extra_train.json"
$ssh_args JG "test ! -e $remote/logs/d100_driver.log && nohup bash $remote/run_jg_d100.sh >$remote/logs/d100_driver.log 2>&1 </dev/null &"
printf 'D100 handoff complete at %s\n' "$(date -Is)"
