"""Run resumable Native cup evaluation on the frozen paired scene cohort."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np


AUDIT = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
RUNTIME = AUDIT / 'outputs/place_empty_cup_3epoch_20261122/eval_runtime'
SIM_PY = Path('/hdd/miniconda3/envs/robotwin_hil/bin/python')
ACTOR = AUDIT / 'checkpoints/h10/tju_h10_sft_fixed100_20261113/checkpoints/place_empty_cup/full_h10_sft/4999'


def batches(scenes, size=10):
    if len(scenes) != 100 or size != 10:
        raise ValueError('Formal cup evaluation requires exactly ten batches of ten scenes')
    seeds = [int(row['scene_seed']) for row in scenes]
    if len(set(seeds)) != 100:
        raise ValueError('Cup scene IDs are not unique')
    return [scenes[start:start + size] for start in range(0, 100, size)]


def random_selection_index(scene_seed, decision):
    return int(np.random.default_rng([20261203, int(scene_seed), int(decision)]).integers(32))


def complete_batch(root, scenes):
    path = Path(root) / 'trace/manifest.json'
    if not path.is_file():
        return False
    try:
        trace = json.loads(path.read_text())
        actual = [(row['scene_seed'], row['instruction']) for row in trace['episodes']]
        expected = [(row['scene_seed'], row['instruction']) for row in scenes]
        return (trace['status'] == 'complete' and trace['infra_error_episodes'] == 0
                and trace.get('d_analysis_ready') is not False
                and actual == expected
                and all(not row['rollout_failed'] for row in trace['episodes']))
    except (KeyError, TypeError, ValueError):
        return False


def make_eval_command(folder, batch_manifest, port, count, mode='native',
                      checkpoint=None, selected=None):
    folder = Path(folder).resolve()
    batch_manifest = Path(batch_manifest).resolve()
    if mode not in ('native', 'random', 'max', 'min'):
        raise ValueError(f'Unsupported cup mode: {mode}')
    if mode == 'native':
        entry = [str(RUNTIME / 'scripts/eval_fixed100.py')]
    elif mode == 'random':
        entry = [str(Path(__file__).with_name('cup_random_eval.py')),
                 '--evaluator', str(RUNTIME / 'scripts/eval_fixed100.py'),
                 '--pools', str(folder / 'pools')]
    else:
        if checkpoint is None or selected is None:
            raise ValueError('MC Q cup evaluation requires a checkpoint and selection lock')
        entry = [str(Path(__file__).with_name('cup_q_eval.py')),
                 '--evaluator', str(RUNTIME / 'scripts/eval_fixed100.py'),
                 '--pools', str(folder / 'pools'),
                 '--mode', mode, '--checkpoint', str(Path(checkpoint).resolve()),
                 '--selected', str(Path(selected).resolve())]
    return [str(SIM_PY), '-u', *entry,
            '--task_name', 'place_empty_cup', '--env_cfg_type', 'aloha_agilex',
            '--policy_name', 'Pi_05', '--host', '127.0.0.1', '--port', str(port),
            '--protocol', 'ws', '--root_dir', str(RUNTIME), '--device_id', '0',
            '--task_config', 'demo_clean', '--seed', '0', '--test_num', str(count),
            '--eval_batch', 'false', '--expert_check', 'false',
            '--instruction_type', 'seen', '--frequency', '50',
            '--additional_info', f'ckpt_setting=active_enhanced_sampling_{mode},action_type=joint',
            '--trace_dir', str(folder / 'trace'), '--scene_manifest', str(batch_manifest)]


def archive_incomplete_trace(folder):
    folder = Path(folder)
    trace = folder / 'trace'
    pools = folder / 'pools'
    if not trace.exists() and not pools.exists():
        return None
    index = 0
    while ((folder / f'trace_failed_{index:02d}').exists()
           or (folder / f'pools_failed_{index:02d}').exists()):
        index += 1
    archived = folder / f'trace_failed_{index:02d}'
    if trace.exists():
        trace.rename(archived)
    if pools.exists():
        pools.rename(folder / f'pools_failed_{index:02d}')
    return archived


def run(args):
    sys.path.insert(0, str(AUDIT / 'experiments/support_three_tasks_20261123'))
    from run_online20 import SPECS, port_open, start_server

    manifest_path = args.scenes
    source = json.loads(manifest_path.read_text())
    if source['task'] != 'place_empty_cup' or source['task_config'] != 'demo_clean':
        raise ValueError('Scene manifest is not cup/demo_clean')
    groups = batches(source['episodes'])
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    pending = [(index, group) for index, group in enumerate(groups)
               if not complete_batch(args.output / f'batch_{index:02d}', group)]
    if not pending:
        print(f'all 100 {args.mode} cup episodes already verified', flush=True)
        return
    if port_open(args.port):
        raise RuntimeError(f'Actor port {args.port} already in use')
    server = None
    try:
        if args.mode in ('random', 'max', 'min'):
            os.environ['SUPPORT_FIXED_FLOW'] = '1'
        server = start_server('place_empty_cup', dict(SPECS['place_empty_cup'], port=args.port), args.output)
        if server is None:
            raise RuntimeError('Actor server was not started by this run')
        for index, group in pending:
            folder = args.output / f'batch_{index:02d}'
            folder.mkdir(exist_ok=True)
            archive_incomplete_trace(folder)
            batch_manifest = folder / 'scenes.json'
            payload = dict(source, episodes=group)
            batch_manifest.write_text(json.dumps(payload, indent=2) + '\n')
            argv = make_eval_command(folder, batch_manifest, args.port, len(group),
                                     mode=args.mode, checkpoint=args.checkpoint,
                                     selected=args.selected)
            (folder / 'command.json').write_text(json.dumps(dict(
                argv=argv, actor=str(ACTOR),
                scene_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()), indent=2) + '\n')
            env = dict(os.environ, PYTHONPATH=':'.join((str(RUNTIME), str(RUNTIME / 'XPolicyLab'),
                                                        str(AUDIT / 'robotwin_hil/overlay/scripts'))),
                       MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0', XLA_PYTHON_CLIENT_PREALLOCATE='false')
            with (folder / 'eval.log').open('w') as log:
                subprocess.run(argv, cwd=RUNTIME, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if not complete_batch(folder, group):
                raise RuntimeError(f'Batch {index} trace failed verification')
            print(f'{args.mode} cup batch {index + 1}/10 complete', flush=True)
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('native', 'random', 'max', 'min'), default='native')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--selected', type=Path)
    parser.add_argument('--port', type=int, default=18947)
    run(parser.parse_args())
