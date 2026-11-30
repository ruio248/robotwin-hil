"""Run independent 50-scene Native/Random/improved Max-Q/Min-Q rollouts."""
from common import *
from server import start_server
import shutil
import signal
import subprocess
import torch

task=TASKS[0]
folder=OUT/task
folder.mkdir(parents=True,exist_ok=True)
base=OUT.parent
lock=read(base/'selection_lock.json')
if not lock['closed_loop_eligible']:
    raise RuntimeError('Development Oracle did not qualify for the planned improved-Q closed-loop test')
selected=lock['selected']
qfile=base/'jg_runs'/selected['method']/str(selected['data_size'])/str(selected['selected_seed'])/f'q_{selected["checkpoint_step"]}.pt'
dfile=REPO/'outputs/failure_shoes_20261129'/task/'models/d.pt'
old_qfile=REPO/'outputs/failure_shoes_20261129'/task/'models/q.pt'
assert qfile.is_file() and dfile.is_file() and old_qfile.is_file()
old=read(REPO/'outputs/failure_shoes_20261129'/task/'scenes.json')['evaluation']
assert len(old)==len({row['scene_seed'] for row in old})==50
source=read(REPO/'outputs/failure_shoes_20261129'/task/'split.json')['evaluation']
assert [r['scene_seed'] for r in old]==source
assert not {r['scene_seed'] for r in old} & {r['scene_seed'] for r in read(base/'oracle12/anchor_plan.json')['anchors']}
write(folder/'scenes.json',dict(evaluation=old))
(folder/'scenes.sha256').write_text(digest(folder/'scenes.json'))
models=folder/'models';models.mkdir(exist_ok=True)
q=torch.load(qfile,map_location='cpu',weights_only=False)
d=torch.load(dfile,map_location='cpu',weights_only=False)
old_q=torch.load(old_qfile,map_location='cpu',weights_only=False)
for name in ('state_mean','state_scale','action_mean','action_scale'):
    assert torch.equal(q['normalization'][name],d['normalization'][name])
    assert torch.equal(old_q['normalization'][name],d['normalization'][name])
if not (models/'q.pt').exists():shutil.copy2(qfile,models/'q.pt')
if not (models/'d.pt').exists():shutil.copy2(dfile,models/'d.pt')
if not (models/'old_q.pt').exists():shutil.copy2(old_qfile,models/'old_q.pt')
assert digest(models/'q.pt')==digest(qfile) and digest(models/'d.pt')==digest(dfile)
assert digest(models/'old_q.pt')==digest(old_qfile)
write(OUT/'online_protocol.json',dict(task=task,scenes=[r['scene_seed'] for r in old],
      modes=MODES,model_key=lock['model_key'],q_sha256=digest(qfile),d_sha256=digest(dfile),
      historical_q_sha256=digest(old_qfile),
      reward='sigmoid D(s_next)',gamma=.9,flow='frozen native H10 checkpoint4999',
      observation_rule='observe and update only at action-query steps; execute every physics action; observe terminal state for reward',
      candidate_count=32,native_seed_rule='20261129+scene_seed',
      candidate_noise_rule='PCG64([20261127,scene_seed,query_index,candidate_index])'))
os.environ.update(SUPPORT_FIXED_FLOW='1',SARSA_SERVICE='offline_q_improved_20261130')
assert not port_open(19331)
server=start_server(task,dict(SPECS[task],port=19331),CTL)
try:
    for index,row in enumerate(old):
        seed=row['scene_seed']
        done=folder/'paired_checks'/f'{seed}.json'
        if done.is_file():continue
        for attempt in range(3):
            try:
                subprocess.run([str(SIM_PY),'-u',str(CTL/'episode.py'),task,'eval',str(index)],check=True)
                break
            except subprocess.CalledProcessError:
                if attempt==2 or server.poll() is not None:raise
        assert done.is_file()
        print('online scene',index+1,len(old),seed,flush=True)
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        server.wait(timeout=60)
assert all((folder/'paired_checks'/f'{r["scene_seed"]}.json').is_file() for r in old)
(OUT/'ONLINE_COMPLETE').write_text('50 scenes × five modes complete\n')
