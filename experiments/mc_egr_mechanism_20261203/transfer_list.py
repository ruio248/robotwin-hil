"""List only archived inputs needed on JG. Run on the read-only Ubuntu archive."""
import json
import sys
from pathlib import Path

ARCHIVE = Path('/hdd/robotwin-hil-worktrees/active-enhanced-sampling-20261203')
REPORT = ARCHIVE / 'stage_report/expert_support/2026-12-03-active-enhanced-sampling'

def main():
    assets = json.loads((REPORT / 'ASSET_MANIFEST.json').read_text())
    files = [Path(r['path']) for r in assets['expert']['records'].values()]
    files.append(Path(assets['expert']['manifest']))
    for seed in (1042, 2042, 3042):
        record = json.loads((REPORT / f'phase5/training/mc_egr_{seed}.json').read_text())
        folder = Path(record['checkpoint']).parent
        files.extend(folder / f'checkpoint_{step}.pt' for step in (1000, 3000, 5000, 10000))
    oracle = Path(assets['oracle']['anchor_plan']).parent
    files.append(oracle / 'anchor_plan.json')
    for seed in assets['oracle']['anchors']:
        files.extend((oracle / seed / 'pool.npz', oracle / 'place_dual_shoes/data' / f'{seed}_sft.npz'))
        files.extend(oracle / seed / 'branches' / str(stream) / f'{i}.json'
                     for stream in range(701001,701009) for i in range(32))
    assert all(p.is_file() for p in files)
    for p in sorted(set(files)):
        print(p.relative_to('/'))

if __name__ == '__main__':
    main()
