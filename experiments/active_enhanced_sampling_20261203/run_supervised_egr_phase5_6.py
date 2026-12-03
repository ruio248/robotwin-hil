"""Run matched MC-only controls, MC+EGR, and Failure+EGR in phase order."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch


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


def wait_for_phase4(pid):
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
        if status == 'Z' or b'run_geometry_phase3_4' not in command:
            return
        time.sleep(30)


def run_logged(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def oracle_pair(args, phase, kind, seed, step, checkpoint, rule,
                cache_manifest=None, control_audit=None):
    oracle_root = args.report_root / phase / 'oracle' / kind / str(seed)
    dev = oracle_root / 'development.json'
    command = [sys.executable, '-u', '-m',
               'experiments.active_enhanced_sampling_20261203.failure_oracle',
               '--manifest', str(args.asset_manifest),
               '--checkpoint', str(checkpoint), '--kind', kind]
    if cache_manifest is not None:
        command += ['--cache-manifest', str(cache_manifest)]
    if control_audit is not None:
        command += ['--control-audit', str(control_audit)]
    run_logged(command + ['--stage', 'development', '--output', str(dev)],
               args.report_root / phase / 'logs' / f'{kind}_{seed}_development.log')
    development = json.loads(dev.read_text())
    model_sha = sha256(checkpoint)
    if (development['stage'] != 'development' or development['anchor_count'] != 8
            or development['checkpoint_sha256'] != model_sha):
        raise ValueError(f'{kind}/{seed} Development Oracle result incomplete')
    lock = oracle_root / 'development_lock.json'
    assets = json.loads(args.asset_manifest.read_text())
    atomic_json(lock, dict(kind=kind, seed=seed, step=step,
                           checkpoint_sha256=model_sha,
                           anchor_plan_sha256=assets['oracle']['anchor_plan_sha256'],
                           development_result=str(dev),
                           development_result_sha256=sha256(dev),
                           selection_rule=rule))
    final = oracle_root / 'final.json'
    run_logged(command + ['--stage', 'final', '--development-lock', str(lock),
                          '--output', str(final)],
               args.report_root / phase / 'logs' / f'{kind}_{seed}_final.log')
    result = json.loads(final.read_text())
    if result['stage'] != 'final' or result['anchor_count'] != 4:
        raise ValueError(f'{kind}/{seed} Historical Final Oracle result incomplete')
    return dict(kind=kind, seed=seed, step=step, checkpoint=str(checkpoint),
                checkpoint_sha256=model_sha,
                selection_rule=rule,
                development_result_sha256=sha256(dev),
                development_lock_sha256=sha256(lock),
                final_result_sha256=sha256(final))


def train_and_score(args, phase, kind, seed, cache_manifest):
    command = [sys.executable, '-u', '-m',
               'experiments.active_enhanced_sampling_20261203.train_supervised_egr',
               '--asset-manifest', str(args.asset_manifest),
               '--cache-manifest', str(cache_manifest),
               '--output', str(args.output_root), '--kind', kind,
               '--seed', str(seed), '--device', 'cuda:0']
    run_logged(command, args.report_root / phase / 'logs' / f'{kind}_{seed}_train.log')
    root = args.output_root / kind / str(seed)
    selected = json.loads((root / 'selected.json').read_text())
    curve = json.loads((root / 'curve.json').read_text())
    checkpoint = Path(selected['checkpoint']).resolve()
    if (selected['kind'] != kind or selected['seed'] != seed or selected['step'] != 10000
            or selected['checkpoint_sha256'] != sha256(checkpoint)
            or len(curve) != 4 or curve[-1]['step'] != 10000):
        raise ValueError(f'{kind}/{seed} training result incomplete')
    record = oracle_pair(args, phase, kind, seed, 10000, checkpoint,
                         selected['selection_rule'], cache_manifest=cache_manifest)
    record.update(source_hashes=selected['source_hashes'], curve=curve,
                  lambda_geometry=0.1, supervised_batch=256,
                  geometry_observations=32)
    atomic_json(args.report_root / phase / 'training' / f'{kind}_{seed}.json', record)
    print(json.dumps(dict(phase=phase, kind=kind, seed=seed,
                          development_anchors=8, final_anchors=4)), flush=True)
    return record


def run(args):
    wait_for_phase4(args.phase4_pid)
    phase4 = json.loads(args.phase4_complete.read_text())
    cache_manifest = args.report_root / 'phase3/cache/manifest.json'
    if (phase4['status'] != 'complete_phase4_egr_only'
            or phase4.get('seeds') != list(SEEDS)):
        raise ValueError('Cannot start Phase 5 before complete EGR-only study')
    if phase4['cache_manifest_sha256'] != sha256(cache_manifest):
        raise ValueError('Frozen expert geometry cache differs from Phase 4')
    audit = json.loads(args.control_audit.read_text())
    if len(audit['checkpoints']) != 3 or {row['seed'] for row in audit['checkpoints']} != set(SEEDS):
        raise ValueError('Matched MC-only three-seed control audit incomplete')
    control_records = []
    for row in sorted(audit['checkpoints'], key=lambda value: value['seed']):
        checkpoint = Path(row['checkpoint'])
        if sha256(checkpoint) != row['checkpoint_sha256']:
            raise ValueError('Historical matched MC-only checkpoint changed')
        control_records.append(oracle_pair(args, 'phase5', 'mc_control', row['seed'],
                                           10000, checkpoint,
                                           'historical fixed 10000-step MC-only matched control',
                                           control_audit=args.control_audit))
    joint_records = [train_and_score(args, 'phase5', 'mc_egr', seed, cache_manifest)
                     for seed in SEEDS]
    phase5 = dict(status='complete_phase5_mc_egr_and_matched_control',
                  phase4_complete_sha256=sha256(args.phase4_complete),
                  cache_manifest_sha256=sha256(cache_manifest),
                  matched_control_audit_sha256=sha256(args.control_audit),
                  seeds=list(SEEDS), training_steps=10000,
                  matched_mc_only=control_records, mc_egr=joint_records)
    atomic_json(args.report_root / 'phase5/PHASE5_COMPLETE.json', phase5)
    failure_controls = []
    for seed in SEEDS:
        checkpoint = args.output_root / 'q' / str(seed) / 'checkpoint_10000.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if (saved['kind'] != 'q' or saved['seed'] != seed or saved['step'] != 10000
                or saved['source_hash'] != sha256(args.asset_manifest)):
            raise ValueError(f'Failure Q fixed-10k control changed: {seed}')
        failure_controls.append(oracle_pair(
            args, 'phase6', 'q', seed, 10000, checkpoint,
            'Phase 2 executed-label Failure Q fixed 10000-step matched control'))
    failure_records = [train_and_score(args, 'phase6', 'failure_egr', seed, cache_manifest)
                       for seed in SEEDS]
    atomic_json(args.report_root / 'phase6/PHASE6_COMPLETE.json',
                dict(status='complete_phase6_failure_egr',
                     phase5_complete_sha256=sha256(args.report_root / 'phase5/PHASE5_COMPLETE.json'),
                     cache_manifest_sha256=sha256(cache_manifest),
                     seeds=list(SEEDS), training_steps=10000,
                     fixed10k_failure_q=failure_controls,
                     failure_egr=failure_records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase4-pid', type=int)
    parser.add_argument('--phase4-complete', type=Path, required=True)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--control-audit', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, required=True)
    args = parser.parse_args()
    for name in ('phase4_complete', 'asset_manifest', 'control_audit', 'output_root', 'report_root'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
