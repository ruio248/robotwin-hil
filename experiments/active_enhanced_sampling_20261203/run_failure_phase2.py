"""Run the fixed three-seed shoes Failure Q/V study after cup Phase 1 locks."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
SEEDS = (1042, 2042, 3042)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def wait_for_phase1_worker(pid):
    if pid is None:
        return
    while True:
        proc = Path(f'/proc/{pid}')
        if not proc.exists():
            return
        try:
            status = (proc / 'stat').read_text().split()[2]
            command = (proc / 'cmdline').read_bytes()
        except FileNotFoundError:
            return
        if status == 'Z' or b'cup_phase1_after' not in command:
            return
        time.sleep(30)


def run_logged(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(args):
    wait_for_phase1_worker(args.after_pid)
    phase1 = json.loads(args.phase1.read_text())
    if (phase1['status'] != 'complete_phase1' or phase1['episodes_per_arm'] != 100
            or set(phase1['success']['success']) != {'native', 'random', 'max', 'min'}):
        raise ValueError('Cannot start shoes Phase 2 before complete cup Phase 1')
    phase1_sha = sha256(args.phase1)
    assets = json.loads(args.manifest.read_text())
    oracle_plan_sha = assets['oracle']['anchor_plan_sha256']
    records = []
    for kind in ('q', 'v'):
        for seed in SEEDS:
            run_root = args.output_root / kind / str(seed)
            training_command = [sys.executable, '-u', str(HERE / 'train_failure.py'),
                                '--manifest', str(args.manifest),
                                '--output', str(args.output_root),
                                '--kind', kind, '--seed', str(seed), '--device', 'cuda:0']
            run_logged(training_command, args.report_root / 'logs' / f'{kind}_{seed}_train.log')
            selection = json.loads((run_root / 'selected.json').read_text())
            checkpoint = Path(selection['checkpoint']).resolve()
            saved_sha = sha256(checkpoint)
            curve = json.loads((run_root / 'curve.json').read_text())
            if (selection['kind'] != kind or selection['seed'] != seed
                    or selection['step'] not in (1000, 3000, 5000, 10000)
                    or len(curve) != 4 or curve[-1]['step'] != 10000):
                raise ValueError(f'Failure {kind}/{seed} training record incomplete')
            record = dict(kind=kind, seed=seed, step=selection['step'],
                          checkpoint=str(checkpoint), checkpoint_sha256=saved_sha,
                          selection_rule=selection['rule'],
                          phase1_complete_sha256=phase1_sha,
                          asset_manifest_sha256=sha256(args.manifest),
                          curve=curve)
            atomic_json(args.report_root / 'training' / f'{kind}_{seed}.json', record)
            dev = args.report_root / 'oracle' / kind / str(seed) / 'development.json'
            dev_command = [sys.executable, '-u', '-m',
                           'experiments.active_enhanced_sampling_20261203.failure_oracle',
                           '--manifest', str(args.manifest), '--checkpoint', str(checkpoint),
                           '--stage', 'development', '--kind', kind, '--output', str(dev)]
            run_logged(dev_command, args.report_root / 'logs' / f'{kind}_{seed}_development.log')
            development = json.loads(dev.read_text())
            if (development['stage'] != 'development' or development['anchor_count'] != 8
                    or development['checkpoint_sha256'] != saved_sha):
                raise ValueError(f'Failure {kind}/{seed} Development result incomplete')
            lock_path = args.report_root / 'oracle' / kind / str(seed) / 'development_lock.json'
            lock = dict(kind=kind, seed=seed, step=selection['step'],
                        checkpoint_sha256=saved_sha,
                        anchor_plan_sha256=oracle_plan_sha,
                        development_result=str(dev),
                        development_result_sha256=sha256(dev),
                        selection_rule=selection['rule'])
            atomic_json(lock_path, lock)
            final = args.report_root / 'oracle' / kind / str(seed) / 'final.json'
            final_command = [sys.executable, '-u', '-m',
                             'experiments.active_enhanced_sampling_20261203.failure_oracle',
                             '--manifest', str(args.manifest), '--checkpoint', str(checkpoint),
                             '--stage', 'final', '--kind', kind,
                             '--development-lock', str(lock_path), '--output', str(final)]
            run_logged(final_command, args.report_root / 'logs' / f'{kind}_{seed}_final.log')
            result = json.loads(final.read_text())
            if result['stage'] != 'final' or result['anchor_count'] != 4:
                raise ValueError(f'Failure {kind}/{seed} Final result incomplete')
            record.update(development_result_sha256=sha256(dev),
                          final_result_sha256=sha256(final),
                          development_lock_sha256=sha256(lock_path))
            records.append(record)
            print(json.dumps(dict(kind=kind, seed=seed, step=selection['step'],
                                  development_anchors=8, final_anchors=4)), flush=True)
    atomic_json(args.report_root / 'PHASE2_COMPLETE.json',
                dict(status='complete_phase2_failure_q_v', task='place_dual_shoes',
                     phase1_complete_sha256=phase1_sha,
                     asset_manifest_sha256=sha256(args.manifest),
                     seeds=list(SEEDS), training_steps=10000,
                     records=records,
                     note='Failure labels apply only to actually executed D100 chunks.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-pid', type=int)
    parser.add_argument('--phase1', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, required=True)
    args = parser.parse_args()
    for name in ('phase1', 'manifest', 'output_root', 'report_root'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
