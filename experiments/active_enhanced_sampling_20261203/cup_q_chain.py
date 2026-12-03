"""Finish cup MC Q Max audit, then run and audit Min on the paired cohort."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .cup_batches import SIM_PY, complete_batch
from .cup_metrics import load_mode, validate_q_pool


def wait_for_max(pid):
    while True:
        proc = Path(f'/proc/{pid}')
        if not proc.exists():
            return
        try:
            status = (proc / 'stat').read_text().split()[2]
            command = (proc / 'cmdline').read_bytes()
        except FileNotFoundError:
            return
        if status == 'Z' or b'cup_batches.py' not in command or b'--mode\x00max' not in command:
            return
        time.sleep(30)


def audit_pools(root, rows, mode, checkpoint_sha256):
    count = 0
    for batch_index in range(10):
        batch_root = root / f'batch_{batch_index:02d}'
        manifest = json.loads((batch_root / 'trace/manifest.json').read_text())
        for episode in manifest['episodes']:
            count += validate_q_pool(batch_root, episode, mode, checkpoint_sha256)
    if count != sum(row['queries'] for row in rows):
        raise ValueError(f'Cup {mode} candidate-pool count mismatch')
    return count


def replay_and_summarize(mode, args, scenes, checkpoint_sha256):
    root = args.phase1 / 'formal' / mode
    rows = load_mode(root, scenes)
    count = audit_pools(root, rows, mode, checkpoint_sha256)
    print(json.dumps(dict(mode=mode, status='formal_and_pools_validated',
                          episodes=len(rows), pools=count)), flush=True)
    replay = args.phase1 / 'replay' / mode
    replay.mkdir(parents=True, exist_ok=True)
    replay_command = [str(SIM_PY), '-u', str(Path(__file__).with_name('cup_replay.py')),
                      '--scenes', str(args.scenes.resolve()), '--mode-root', str(root.resolve()),
                      '--output', str(replay.resolve())]
    env = dict(os.environ, MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0',
               XLA_PYTHON_CLIENT_PREALLOCATE='false')
    with (replay / 'replay.log').open('a') as log:
        subprocess.run(replay_command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary_command = [str(SIM_PY), '-m',
                       'experiments.active_enhanced_sampling_20261203.summarize_cup_arm',
                       '--scenes', str(args.scenes.resolve()),
                       '--formal-root', str(root.resolve()),
                       '--replay-root', str(replay.resolve()), '--mode', mode,
                       '--checkpoint-sha256', checkpoint_sha256,
                       '--output', str((args.phase1 / f'{mode.upper()}_SUMMARY.json').resolve())]
    subprocess.run(summary_command, check=True)


def run(args):
    args.phase1 = args.phase1.resolve()
    args.scenes = args.scenes.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.selected = args.selected.resolve()
    selected = json.loads(args.selected.read_text())
    import hashlib
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != selected['checkpoint_sha256']:
        raise ValueError('Frozen cup MC Q checkpoint hash changed')
    scenes = json.loads(args.scenes.read_text())['episodes']
    smoke = args.phase1 / 'smoke/mc_new'
    for mode in ('max', 'min'):
        if not complete_batch(smoke / mode, scenes[:3]):
            raise ValueError(f'Cup MC Q {mode} smoke is incomplete')
    wait_for_max(args.max_pid)
    replay_and_summarize('max', args, scenes, selected['checkpoint_sha256'])
    min_root = args.phase1 / 'formal/min'
    min_command = [str(SIM_PY), '-u', str(Path(__file__).with_name('cup_batches.py')),
                   '--mode', 'min', '--scenes', str(args.scenes),
                   '--output', str(min_root), '--checkpoint', str(args.checkpoint),
                   '--selected', str(args.selected), '--port', str(args.port)]
    with (args.phase1 / 'min_runner.log').open('a') as log:
        subprocess.run(min_command, stdout=log, stderr=subprocess.STDOUT, check=True)
    replay_and_summarize('min', args, scenes, selected['checkpoint_sha256'])
    print(json.dumps(dict(status='max_min_formal_replay_and_summary_complete',
                          checkpoint_sha256=selected['checkpoint_sha256'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-pid', type=int, required=True)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--phase1', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18947)
    run(parser.parse_args())
