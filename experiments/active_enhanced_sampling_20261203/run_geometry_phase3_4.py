"""Build frozen expert geometry and run three-seed EGR-only Oracle study."""

import argparse
import hashlib
import json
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


def wait_for_phase2(pid):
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
        if status == 'Z' or b'run_failure_phase2' not in command:
            return
        time.sleep(30)


def run_logged(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run(args):
    wait_for_phase2(args.phase2_pid)
    phase2 = json.loads(args.phase2_complete.read_text())
    if (phase2['status'] != 'complete_phase2_failure_q_v'
            or phase2['seeds'] != list(SEEDS)
            or len(phase2['records']) != 6):
        raise ValueError('Cannot start Phase 3 before complete shoes Failure Q/V results')
    assets = json.loads(args.asset_manifest.read_text())
    if sha256(args.asset_manifest) != phase2['asset_manifest_sha256']:
        raise ValueError('Frozen shoes asset manifest differs from Phase 2')
    cache_root = args.report_root / 'phase3/cache'
    cache_command = [sys.executable, '-u', str(HERE / 'build_geometry_cache.py'),
                     '--asset-manifest', str(args.asset_manifest),
                     '--output', str(cache_root)]
    run_logged(cache_command, args.report_root / 'phase3/cache_build.log')
    cache_manifest = cache_root / 'manifest.json'
    cache = json.loads(cache_manifest.read_text())
    if (cache['source_asset_manifest_sha256'] != sha256(args.asset_manifest)
            or cache['train_episodes'] != 50 or cache['validation_episodes'] != 20
            or cache['policy_candidate_actions'] != 32 * cache['observations']):
        raise ValueError('Expert geometry cache incomplete or inconsistent')
    phase3 = dict(status='complete_phase3_geometry_cache',
                  phase2_complete_sha256=sha256(args.phase2_complete),
                  asset_manifest_sha256=sha256(args.asset_manifest),
                  cache_manifest_sha256=sha256(cache_manifest),
                  expert_train_episodes=50, expert_validation_episodes=20,
                  observations=cache['observations'],
                  policy_candidate_actions=cache['policy_candidate_actions'],
                  delta=cache['delta'], environment_interactions=0)
    atomic_json(args.report_root / 'phase3/PHASE3_COMPLETE.json', phase3)
    records = []
    oracle_plan_sha = assets['oracle']['anchor_plan_sha256']
    for seed in SEEDS:
        run_root = args.output_root / str(seed)
        training_command = [sys.executable, '-u', '-m',
                            'experiments.active_enhanced_sampling_20261203.train_geometry',
                            '--asset-manifest', str(args.asset_manifest),
                            '--cache-manifest', str(cache_manifest),
                            '--output', str(args.output_root), '--seed', str(seed),
                            '--device', 'cuda:0']
        run_logged(training_command, args.report_root / 'phase4/logs' / f'{seed}_train.log')
        selection = json.loads((run_root / 'heldout_selection.json').read_text())
        curve = json.loads((run_root / 'curve.json').read_text())
        checkpoint = Path(selection['checkpoint']).resolve()
        checkpoint_sha = sha256(checkpoint)
        if (selection['kind'] != 'egr_only' or selection['seed'] != seed
                or len(curve) != 4 or curve[-1]['step'] != 10000
                or selection['step'] not in (1000, 3000, 5000, 10000)):
            raise ValueError(f'EGR-only training incomplete: {seed}')
        record = dict(kind='egr_only', seed=seed, step=selection['step'],
                      checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                      selection_rule=selection['rule'],
                      cache_manifest_sha256=sha256(cache_manifest),
                      phase3_complete_sha256=sha256(args.report_root / 'phase3/PHASE3_COMPLETE.json'),
                      curve=curve)
        atomic_json(args.report_root / 'phase4/training' / f'{seed}.json', record)
        oracle_root = args.report_root / 'phase4/oracle' / str(seed)
        dev = oracle_root / 'development.json'
        base = [sys.executable, '-u', '-m',
                'experiments.active_enhanced_sampling_20261203.failure_oracle',
                '--manifest', str(args.asset_manifest), '--checkpoint', str(checkpoint),
                '--kind', 'egr', '--cache-manifest', str(cache_manifest)]
        run_logged(base + ['--stage', 'development', '--output', str(dev)],
                   args.report_root / 'phase4/logs' / f'{seed}_development.log')
        development = json.loads(dev.read_text())
        if development['stage'] != 'development' or development['anchor_count'] != 8:
            raise ValueError(f'EGR-only Development result incomplete: {seed}')
        lock = oracle_root / 'development_lock.json'
        atomic_json(lock, dict(kind='egr_only', seed=seed, step=selection['step'],
                               checkpoint_sha256=checkpoint_sha,
                               anchor_plan_sha256=oracle_plan_sha,
                               development_result=str(dev),
                               development_result_sha256=sha256(dev),
                               selection_rule=selection['rule']))
        final = oracle_root / 'final.json'
        run_logged(base + ['--stage', 'final', '--development-lock', str(lock),
                           '--output', str(final)],
                   args.report_root / 'phase4/logs' / f'{seed}_final.log')
        final_data = json.loads(final.read_text())
        if final_data['stage'] != 'final' or final_data['anchor_count'] != 4:
            raise ValueError(f'EGR-only Final result incomplete: {seed}')
        record.update(development_result_sha256=sha256(dev),
                      development_lock_sha256=sha256(lock),
                      final_result_sha256=sha256(final))
        records.append(record)
        print(json.dumps(dict(seed=seed, step=selection['step'],
                              development_anchors=8, final_anchors=4)), flush=True)
    atomic_json(args.report_root / 'phase4/PHASE4_COMPLETE.json',
                dict(status='complete_phase4_egr_only',
                     phase3_complete_sha256=sha256(args.report_root / 'phase3/PHASE3_COMPLETE.json'),
                     cache_manifest_sha256=sha256(cache_manifest),
                     seeds=list(SEEDS), training_steps=10000,
                     records=records,
                     semantics='VGAS-inspired reverse geometric risk ranking; not Bellman Q'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2-pid', type=int)
    parser.add_argument('--phase2-complete', type=Path, required=True)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, required=True)
    args = parser.parse_args()
    for name in ('phase2_complete', 'asset_manifest', 'output_root', 'report_root'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
