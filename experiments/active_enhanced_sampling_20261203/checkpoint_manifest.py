"""List and verify every selected checkpoint without copying large tensors to Git."""

import argparse
import json
from pathlib import Path

from .run_supervised_egr_phase5_6 import SEEDS, atomic_json, sha256


def add_checkpoint(rows, method, seed, checkpoint, expected_sha256, source):
    checkpoint = Path(checkpoint).resolve()
    actual = sha256(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f'Checkpoint changed: {checkpoint}')
    rows.append(dict(method=method, seed=seed, checkpoint=str(checkpoint),
                     sha256=actual, bytes=checkpoint.stat().st_size, source=str(source)))


def run(args):
    report = args.report.resolve()
    phase7 = json.loads((report / 'phase7/PHASE7_COMPLETE.json').read_text())
    if phase7['status'] != 'complete_phase7_dual_head_and_full':
        raise ValueError('Phase 7 is incomplete')
    rows = []
    cup_source = report / 'phase1/CUP_MC_TRAINING.json'
    cup = json.loads(cup_source.read_text())['selected']
    cup_checkpoint = Path(cup['checkpoint'])
    if not cup_checkpoint.is_absolute():
        cup_checkpoint = report.parents[2] / cup_checkpoint
    add_checkpoint(rows, 'cup_mc_q_s10', 1042, cup_checkpoint,
                   cup['checkpoint_sha256'], cup_source)
    assets = json.loads((report / 'ASSET_MANIFEST.json').read_text())
    add_checkpoint(rows, 'shoes_historical_mc_q_s10', 2042,
                   assets['shoes']['selected_mc_q'], assets['shoes']['selected_mc_q_sha256'],
                   report / 'ASSET_MANIFEST.json')
    controls = json.loads((report / 'MC_MATCHED_CONTROL_AUDIT.json').read_text())
    for control in controls['checkpoints']:
        add_checkpoint(rows, 'shoes_matched_mc_only_10k', control['seed'],
                       control['checkpoint'], control['checkpoint_sha256'],
                       report / 'MC_MATCHED_CONTROL_AUDIT.json')
    phase6_source = report / 'phase6/PHASE6_COMPLETE.json'
    phase6 = json.loads(phase6_source.read_text())
    if len(phase6['fixed10k_failure_q']) != 3:
        raise ValueError('Failure Q fixed-10k controls incomplete')
    for control in phase6['fixed10k_failure_q']:
        add_checkpoint(rows, 'shoes_failure_q_fixed10k', control['seed'],
                       control['checkpoint'], control['checkpoint_sha256'], phase6_source)
    sources = (('phase2', 'phase2/training/*.json'),
               ('phase4', 'phase4/training/*.json'),
               ('phase5', 'phase5/training/*.json'),
               ('phase6', 'phase6/training/*.json'),
               ('phase7', 'phase7/training/*.json'))
    counts = {}
    for phase, pattern in sources:
        files = sorted(report.glob(pattern))
        counts[phase] = len(files)
        for source in files:
            record = json.loads(source.read_text())
            add_checkpoint(rows, record['kind'], record['seed'], record['checkpoint'],
                           record['checkpoint_sha256'], source)
    if counts != dict(phase2=6, phase4=3, phase5=3, phase6=3, phase7=6):
        raise ValueError(f'Trained checkpoint count mismatch: {counts}')
    if any(row['seed'] not in SEEDS for row in rows):
        raise ValueError('Unexpected checkpoint seed')
    atomic_json(report / 'CHECKPOINT_MANIFEST.json',
                dict(status='all_selected_checkpoints_verified',
                     total_checkpoints=len(rows), selected_checkpoints=rows,
                     training_records_by_phase=counts,
                     note='Large checkpoint tensors remain at the verified local paths; Git tracks metadata and hashes.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
