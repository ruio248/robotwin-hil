from common import *
from server import start_server
import subprocess, signal

task = TASKS[0]
folder = OUT/task
subprocess.run([str(SIM_PY), '-u', str(CTL/'screen.py')], check=True)
os.environ.update(SUPPORT_FIXED_FLOW='1', SARSA_SERVICE='offline_q_oracle12_20261130')
assert not port_open(19330)
server = start_server(task, dict(SPECS[task], port=19330), CTL)
try:
    rows = read(folder/'screened.json')['episodes']
    for idx, row in enumerate(rows):
        seed = row['scene_seed']
        done = folder/'data'/f'{seed}_sft.npz'
        if done.exists():
            continue
        for attempt in range(3):
            try:
                subprocess.run([str(SIM_PY), '-u', str(CTL/'episode.py'), task, 'collect', str(idx)], check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 2 or server.poll() is not None:
                    raise
        assert done.is_file()
        print('oracle anchor trajectory', idx+1, len(rows), seed, flush=True)
finally:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=60)
(OUT/'ANCHOR_TRAJECTORIES_COMPLETE').write_text('12 native SFT anchor trajectories collected\n')
