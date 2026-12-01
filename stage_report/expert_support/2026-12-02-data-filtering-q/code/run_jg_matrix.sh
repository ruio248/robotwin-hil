#!/usr/bin/env bash
set -euo pipefail

base=/ssd_data/resample_offline_q_20261130
sliding=/ssd_data/resample_sliding_q_20261130
out=/ssd_data/resample_data_filter_q_20261201
python=/home/ruihao/train_critic/.venv/bin/python3
code="$out/code"
mkdir -p "$out/logs"

run_one() {
  local method="$1" stride="$2" variant="$3" seed="$4"
  local dest="$out/training/$method/stride$stride/$variant/$seed"
  local log="$out/logs/${method}_s${stride}_${variant}_${seed}.log"
  if [[ -f "$dest/q_10000.pt" && -f "$dest/training_manifest.json" ]]; then
    echo "[reuse] $method stride=$stride $variant seed=$seed"
    return
  fi
  echo "[train] $method stride=$stride $variant seed=$seed log=$log"
  "$python" -u "$code/train_filter.py" \
    --base "$base" \
    --dataset "$sliding/datasets/d100_stride2.npz" \
    --metrics "$out/input/window_metrics.npz" \
    --audit "$out/input/DATA_AUDIT.json" \
    --output "$out/training" \
    --method "$method" --stride "$stride" --variant "$variant" \
    --seed "$seed" --device cuda > "$log" 2>&1
}

exec 9>"$out/matrix.lock"
flock -n 9 || { echo 'another matrix runner is active' >&2; exit 1; }

for variant in hard soft; do
  for method in sarsa mc; do
    for seed in 1042 2042 3042; do run_one "$method" 10 "$variant" "$seed"; done
  done
done
for variant in hard soft; do
  for seed in 1042 2042 3042; do run_one sarsa 2 "$variant" "$seed"; done
done
for variant in baseline hard soft; do
  for seed in 1042 2042 3042; do run_one mc 2 "$variant" "$seed"; done
done

"$python" - "$out" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);items=[]
for method in ('sarsa','mc'):
 for stride in (10,2):
  for variant in (('hard','soft') if stride==10 or method=='sarsa' else ('baseline','hard','soft')):
   for seed in (1042,2042,3042):
    folder=root/'training'/method/f'stride{stride}'/variant/str(seed)
    manifest=json.loads((folder/'training_manifest.json').read_text())
    if manifest['masked_draws'] < 0:raise ValueError(folder)
    if len(manifest['checkpoint_sha256'])!=4:raise ValueError(folder)
    for step in (1000,3000,5000,10000):
     if not (folder/f'q_{step}.pt').is_file():raise ValueError(folder)
    items.append(dict(method=method,stride=stride,variant=variant,seed=seed,
                      checkpoint_sha256=manifest['checkpoint_sha256']))
assert len(items)==27
(root/'TRAINING_COMPLETE.json').write_text(json.dumps(dict(groups=27,items=items),indent=2)+'\n')
print('Completed 27 newly trained groups')
PY
