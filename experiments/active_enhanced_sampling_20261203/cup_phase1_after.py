"""After Max/Min, score reached-state cup rewards and lock paired Phase 1."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from .cup_batches import SIM_PY


def wait_for_chain(pid):
    while True:
        proc = Path(f'/proc/{pid}')
        if not proc.exists():
            return
        try:
            status = (proc / 'stat').read_text().split()[2]
            command = (proc / 'cmdline').read_bytes()
        except FileNotFoundError:
            return
        if status == 'Z' or b'cup_q_chain' not in command:
            return
        time.sleep(30)


def run(args):
    args.phase1 = args.phase1.resolve()
    args.scenes = args.scenes.resolve()
    wait_for_chain(args.chain_pid)
    for mode in ('max', 'min'):
        summary = json.loads((args.phase1 / f'{mode.upper()}_SUMMARY.json').read_text())
        if summary['status'] != f'complete_{mode}_arm_only' or summary['episodes'] != 100:
            raise ValueError(f'Cup {mode} closed-loop arm was not fully audited')
    record = args.phase1 / 'CUP_MC_TRAINING.json'
    env = dict(os.environ, MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0',
               XLA_PYTHON_CLIENT_PREALLOCATE='false')
    for mode in ('native', 'random', 'max', 'min'):
        command = [str(SIM_PY), '-u', '-m',
                   'experiments.active_enhanced_sampling_20261203.cup_reward',
                   '--scenes', str(args.scenes),
                   '--formal-root', str((args.phase1 / 'formal' / mode).resolve()),
                   '--replay-root', str((args.phase1 / 'replay' / mode).resolve()),
                   '--training-record', str(record),
                   '--output', str(args.phase1 / f'{mode.upper()}_REWARD.json')]
        subprocess.run(command, env=env, check=True)
    command = [str(SIM_PY), '-u', '-m',
               'experiments.active_enhanced_sampling_20261203.finalize_cup_phase1',
               '--phase1', str(args.phase1)]
    subprocess.run(command, check=True)
    print(json.dumps(dict(status='cup_phase1_reward_and_paired_result_locked')),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chain-pid', type=int, required=True)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--phase1', type=Path, required=True)
    run(parser.parse_args())
