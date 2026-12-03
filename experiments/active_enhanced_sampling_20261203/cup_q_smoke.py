"""Run three preformal cup MC Q episodes per frozen Max/Min arm."""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from .cup_batches import (AUDIT, RUNTIME, ACTOR, archive_incomplete_trace,
                          complete_batch, make_eval_command)


def run(args):
    sys.path.insert(0, str(AUDIT / 'experiments/support_three_tasks_20261123'))
    from run_online20 import SPECS, port_open, start_server
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.scenes.read_text())
    scenes = source['episodes'][:3]
    if len(scenes) != 3 or source['task'] != 'place_empty_cup':
        raise ValueError('Cup MC Q smoke requires the frozen cup scene manifest')
    if port_open(args.port):
        raise RuntimeError('Cup smoke actor port is already in use')
    os.environ['SUPPORT_FIXED_FLOW'] = '1'
    server_dir = base / 'server'
    server_dir.mkdir(exist_ok=True)
    server = None
    try:
        server = start_server('place_empty_cup',
                              dict(SPECS['place_empty_cup'], port=args.port), server_dir)
        if server is None:
            raise RuntimeError('Cup actor server did not start')
        for mode in ('max', 'min'):
            folder = base / mode
            folder.mkdir(exist_ok=True)
            if complete_batch(folder, scenes):
                print(f'{mode} cup MC Q smoke already verified', flush=True)
                continue
            archive_incomplete_trace(folder)
            manifest = folder / 'scenes.json'
            manifest.write_text(json.dumps(dict(source, episodes=scenes), indent=2) + '\n')
            argv = make_eval_command(folder, manifest, args.port, 3, mode=mode,
                                     checkpoint=args.checkpoint, selected=args.selected)
            (folder / 'command.json').write_text(json.dumps(dict(argv=argv, actor=str(ACTOR)), indent=2) + '\n')
            env = dict(os.environ,
                       PYTHONPATH=':'.join((str(RUNTIME), str(RUNTIME / 'XPolicyLab'),
                                            str(AUDIT / 'robotwin_hil/overlay/scripts'))),
                       MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false')
            with (folder / 'eval.log').open('w') as log:
                subprocess.run(argv, cwd=RUNTIME, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if not complete_batch(folder, scenes):
                raise RuntimeError(f'{mode} cup MC Q smoke failed trace validation')
            trace = json.loads((folder / 'trace/manifest.json').read_text())
            print(json.dumps(dict(mode=mode, smoke_episodes=3,
                                  successes=sum(row['success'] for row in trace['episodes']),
                                  queries=sum(len(row['queries']) for row in trace['episodes']))), flush=True)
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18947)
    run(parser.parse_args())
