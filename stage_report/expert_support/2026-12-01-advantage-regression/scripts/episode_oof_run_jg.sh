#!/usr/bin/env bash
set -euo pipefail

root=/ssd_data/resample_advantage_oof_20261201
source_root=/ssd_data/resample_offline_q_20261130
python=/home/ruihao/train_critic/.venv/bin/python3

test -f "$root/results/source_manifest.json"
test ! -e "$root/TRAINING_COMPLETE.json"
for seed in 1042 2042 3042; do
  "$python" -u "$root/code/oof_experiment.py" train \
    --source "$source_root" --output "$root/results" \
    --seed "$seed" --steps 10000 --device cuda \
    >"$root/train_${seed}.log" 2>&1
done

"$python" - "$root" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
paths = [root / 'code/oof_experiment.py', root / 'results/source_manifest.json']
for seed in (1042, 2042, 3042):
    folder = root / 'results' / str(seed)
    paths.extend((folder / 'value.pt', folder / 'value_curve.json',
                  folder / 'mc_curve.json', folder / 'td_curve.json'))
    paths.extend(folder / f'value_fold{fold}.pt' for fold in range(5))
    for method in ('mc', 'td'):
        paths.extend(folder / f'{method}_{step}.pt'
                     for step in (1000, 3000, 5000, 10000))
missing = [str(path) for path in paths if not path.is_file()]
if missing:
    raise RuntimeError(f'Missing training artifacts: {missing}')
hashes = {}
for path in paths:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    hashes[str(path.relative_to(root))] = h.hexdigest()
result = {'variant': 'five_fold_episode_oof_value',
          'seeds': [1042, 2042, 3042], 'steps': 10000,
          'methods': ['mc', 'td'], 'sha256': hashes}
(root / 'TRAINING_COMPLETE.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'artifact_count': len(paths), 'seeds': result['seeds']}))
PY
