"""Run and resume the four paired Shoes arms in ten-scene batches on Ubuntu."""
import fcntl
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

from common import AUDIT, BASE, BENCH, EVAL, MODES, OUT, PORT, REPORT, SIM, TASK, assets, digest, read, write
from cup_batches import batches, complete_batch
from run_online20 import port_open

HERE = Path(__file__).resolve().parent
def ready(folder, group):
    return complete_batch(folder, group) and all(
        (folder / 'reached' / f"{row['scene_seed']}.npz").is_file() for row in group)

def evaluate_batch(mode, index, group, folder, source, port=PORT, entry=HERE/'evaluate.py',
                   protocol=REPORT/'protocol.json', setting='shoes_mc_s10_620000'):
    if folder.exists():
        retry = 0
        while folder.with_name(f'{folder.name}_incomplete_{retry}').exists():
            retry += 1
        folder.rename(folder.with_name(f'{folder.name}_incomplete_{retry}'))
    folder.mkdir(parents=True)
    write(folder / 'scenes.json', dict(source, episodes=group))
    argv = [str(SIM), '-u', str(entry), '--mode', mode,
            '--folder', str(folder), '--task_name', TASK, '--env_cfg_type', 'aloha_agilex',
            '--policy_name', 'Pi_05_RobotTwin', '--host', '127.0.0.1', '--port', str(port),
            '--protocol', 'ws', '--root_dir', str(EVAL), '--device_id', '0',
            '--task_config', 'demo_clean', '--seed', '0', '--test_num', str(len(group)),
            '--eval_batch', 'false', '--expert_check', 'false', '--instruction_type', 'seen',
            '--frequency', '50', '--additional_info', f'ckpt_setting={setting}_{mode}_{index},action_type=joint',
            '--trace_dir', str(folder / 'trace'), '--scene_manifest', str(folder / 'scenes.json')]
    write(folder / 'command.json', dict(argv=argv, cwd=str(EVAL), protocol_sha256=digest(protocol)))
    env = dict(os.environ, MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0', XLA_PYTHON_CLIENT_PREALLOCATE='false',
               PYTHONPATH=':'.join(map(str, (EVAL, EVAL / 'XPolicyLab', AUDIT / 'robotwin_hil/overlay/scripts'))))
    print(f'Start {mode} batch {index:02d}', flush=True)
    with (folder / 'eval.log').open('w') as log:
        subprocess.run(argv, cwd=EVAL, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not ready(folder, group):
        raise RuntimeError(f'Incomplete batch {folder}')

def run():
    q, d, spec = assets()
    scenes = REPORT / 'scenes.json'
    protocol = read(REPORT / 'protocol.json')
    assert protocol['scene_sha256'] == digest(scenes)
    source = read(scenes)
    groups = batches(source['episodes'])
    jobs = [(mode, i, group, OUT / mode / f'batch_{i:02d}')
            for i, group in enumerate(groups) for mode in MODES]
    todo = [job for job in jobs if not ready(job[-1], job[-2])]
    if not todo:
        return
    server_module_path = BASE / 'stage_report/expert_support/offline_q_oracle_benchmark/scripts/oracle12/server.py'
    module = importlib.util.spec_from_file_location('shoes_fixed_server', server_module_path)
    server_module = importlib.util.module_from_spec(module)
    module.loader.exec_module(server_module)
    if port_open(PORT):
        raise RuntimeError(f'Policy port already in use: {PORT}')
    os.environ['SUPPORT_FIXED_FLOW'] = '1'
    server = server_module.start_server(TASK, dict(spec, port=PORT), OUT)
    try:
        for mode, index, group, folder in todo:
            evaluate_batch(mode, index, group, folder, source)
            if mode == 'min':
                from report import audit
                checked = audit([index])
                write(OUT / 'batch_checks' / f'{index:02d}.json', dict(
                    batch=index, verified_episodes=sum(len(rows) for rows in checked.values()),
                    verified_queries=sum(row['queries'] for rows in checked.values() for row in rows)))
            print(f'Verified {mode} batch {index:02d}', flush=True)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=45)

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / 'experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
        subprocess.run([str(SIM), str(HERE / 'report.py')], check=True)
