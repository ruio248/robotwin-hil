"""Gate, train, and evaluate the Phase 7 dual-head controls and Full Model."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .run_supervised_egr_phase5_6 import SEEDS, atomic_json, sha256


def wait_for_phase6(pid):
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
        if status == 'Z' or b'run_supervised_egr_phase5_6' not in command:
            return
        time.sleep(30)


def run_logged(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def train_and_evaluate(args, kind, seed, cache_manifest):
    command = [sys.executable, '-u', '-m',
               'experiments.active_enhanced_sampling_20261203.train_dual_head',
               '--asset-manifest', str(args.asset_manifest),
               '--cache-manifest', str(cache_manifest),
               '--output', str(args.output_root), '--seed', str(seed), '--device', 'cuda:0']
    if kind == 'full':
        command += ['--geometry']
    run_logged(command, args.report_root / 'phase7/logs' / f'{kind}_{seed}_train.log')
    root = args.output_root / kind / str(seed)
    selected = json.loads((root / 'selected.json').read_text())
    curve = json.loads((root / 'curve.json').read_text())
    checkpoint = Path(selected['checkpoint'])
    if (selected['kind'] != kind or selected['seed'] != seed or selected['step'] != 10000
            or selected['checkpoint_sha256'] != sha256(checkpoint)
            or len(curve) != 4 or curve[-1]['step'] != 10000):
        raise ValueError(f'Phase 7 training incomplete: {kind}/{seed}')
    oracle_root = args.report_root / 'phase7/oracle' / kind / str(seed)
    base = [sys.executable, '-u', '-m',
            'experiments.active_enhanced_sampling_20261203.dual_oracle',
            '--manifest', str(args.asset_manifest), '--cache-manifest', str(cache_manifest),
            '--checkpoint', str(checkpoint)]
    dev = oracle_root / 'development.json'
    run_logged(base + ['--stage', 'development', '--output', str(dev)],
               args.report_root / 'phase7/logs' / f'{kind}_{seed}_development.log')
    development = json.loads(dev.read_text())
    if (development['anchor_count'] != 8 or development['checkpoint_sha256'] != sha256(checkpoint)
            or set(development['summary']) != {'mc', 'failure', 'fusion'}):
        raise ValueError('Phase 7 Development Oracle incomplete')
    assets = json.loads(args.asset_manifest.read_text())
    lock = oracle_root / 'development_lock.json'
    atomic_json(lock, dict(kind=kind, seed=seed, step=10000,
                           checkpoint_sha256=sha256(checkpoint),
                           anchor_plan_sha256=assets['oracle']['anchor_plan_sha256'],
                           development_result=str(dev), development_result_sha256=sha256(dev),
                           selection_rule='fixed 10000-step checkpoint; equal within-pool rank weights 0.5/0.5'))
    final = oracle_root / 'final.json'
    run_logged(base + ['--stage', 'final', '--development-lock', str(lock), '--output', str(final)],
               args.report_root / 'phase7/logs' / f'{kind}_{seed}_final.log')
    historical = json.loads(final.read_text())
    if historical['anchor_count'] != 4 or set(historical['summary']) != {'mc', 'failure', 'fusion'}:
        raise ValueError('Phase 7 Historical Final Oracle incomplete')
    record = dict(kind=kind, seed=seed, step=10000, checkpoint=str(checkpoint),
                  checkpoint_sha256=sha256(checkpoint), source_hashes=selected['source_hashes'],
                  curve=curve, development_result_sha256=sha256(dev),
                  development_lock_sha256=sha256(lock), final_result_sha256=sha256(final))
    atomic_json(args.report_root / 'phase7/training' / f'{kind}_{seed}.json', record)
    print(json.dumps(dict(kind=kind, seed=seed, development_anchors=8,
                          final_anchors=4, heads=['mc', 'failure', 'fusion'])), flush=True)
    return record


def run(args):
    wait_for_phase6(args.phase6_pid)
    phase6 = json.loads(args.phase6_complete.read_text())
    cache_manifest = args.report_root / 'phase3/cache/manifest.json'
    if (phase6['status'] != 'complete_phase6_failure_egr' or phase6['seeds'] != list(SEEDS)
            or phase6['cache_manifest_sha256'] != sha256(cache_manifest)):
        raise ValueError('Phase 7 requires a complete locked Phase 6 and geometry cache')
    records = {kind: [train_and_evaluate(args, kind, seed, cache_manifest) for seed in SEEDS]
               for kind in ('dual_no_egr', 'full')}
    atomic_json(args.report_root / 'phase7/PHASE7_COMPLETE.json',
                dict(status='complete_phase7_dual_head_and_full',
                     phase6_complete_sha256=sha256(args.phase6_complete),
                     cache_manifest_sha256=sha256(cache_manifest),
                     seeds=list(SEEDS), training_steps=10000,
                     lambda_failure=1., lambda_geometry_full=.1,
                     supervised_batch=256, geometry_observations=32,
                     fusion='0.5 rank(-MC) + 0.5 rank(Failure), within each K32 pool',
                     records=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase6-pid', type=int)
    parser.add_argument('--phase6-complete', type=Path, required=True)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, required=True)
    args = parser.parse_args()
    for name in ('phase6_complete', 'asset_manifest', 'output_root', 'report_root'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
