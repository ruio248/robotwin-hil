"""Collect all fixed Oracle Q-D/Q-F continuations with resumable records."""
from config import *
from server import start_server
import argparse
import signal
import socket
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--stage', choices=('development','final'), default='development')
parser.add_argument('--stream-half', choices=('all','first','second','shard0','shard1','shard2','ubuntu','jg'), default='all')
parser.add_argument('--external-server', action='store_true')
parser.add_argument('--pool-writer', action='store_true',
                    help='External-server worker allowed to create missing anchor pools')
options = parser.parse_args()
assert not options.pool_writer or options.external_server
assert os.environ.get('ORACLE_QUERY_ONLY_UPDATES') == '1'
assert os.environ.get('ORACLE_QUERY_ONLY_OBSERVATIONS') == '1'
stage = options.stage
selected_plan = [row for row in plan if row['split'] == stage]
assert len(selected_plan) == (8 if stage == 'development' else 4)
stream_groups = dict(all=streams, first=streams[:4], second=streams[4:],
                     shard0=streams[:3], shard1=streams[3:6], shard2=streams[6:],
                     ubuntu=streams[::2], jg=streams[1::2])
selected_streams = stream_groups[options.stream_half]
assert len(selected_streams) in (2,3,4,8)
if stage == 'final':
    assert (OUT.parent/'selection_lock.json').is_file(), 'Lock model selection before final Oracle'
assert (OUT/'ANCHOR_TRAJECTORIES_COMPLETE').is_file()
meta = read(previous/'models/training.json')
assert digest(previous/'models'/'d.pt') == meta['d_sha256']
assert digest(SPECS[task]['encoder']) == meta['encoder_sha256']
checkpoint_hash = read(OUT.parent/'checkpoint_hash.json')
assert checkpoint_hash['root'] == str(SPECS[task]['checkpoint'].resolve())
for anchor in plan:
    seed = anchor['scene_seed']
    with np.load(source/'data'/f'{seed}_sft.npz') as z:
        n = len(z['actions'])
        assert anchor['query_index'] < n
        assert z['actions'].shape == (n,10,14)
        assert z['query_features'].shape == (n+1,1536)
        assert z['query_state'].shape == (n+1,14)
        assert z['object_pose'].shape == (n+1,3,7)
        assert z['robot_qpos'].shape == (n+1,76)
        assert len(z['rgb']) == len(z['steps']) == n+1
        assert len(z['history_hash']) == n
if not options.external_server:
    assert not port_open(19330)
else:
    host=os.environ['ORACLE_POLICY_HOST']
    port=int(os.environ['ORACLE_POLICY_PORT'])
    with socket.create_connection((host,port),timeout=5):
        pass
os.environ['SUPPORT_FIXED_FLOW'] = '1'
if not options.external_server:
    write(OUT/'oracle_protocol.json',dict(
    task=task,anchor_plan=plan,streams=streams,candidates=32,
    repeats=8,paired_noise_halves=[streams[:4],streams[4:]],
    candidate_noise_rule='PCG64([20261127,scene_seed,query_index,candidate_index])',
    continuation='frozen native SFT, same stream seed across candidates',
    observation_rule='observe and update every physics step through anchor; after anchor, only at action-query steps; execute every physics action',
    reward='sigmoid(frozen failure discriminator logit on each reached query state)',
    gamma=.9,d_sha256=meta['d_sha256'],encoder_sha256=meta['encoder_sha256'],
    checkpoint=meta['checkpoint'],checkpoint_directory_sha256=checkpoint_hash['sha256'],
    replay_audit='RGB, robot observation, rolling observation history, full object poses and velocities, robot qpos/qvel, task step/stage/limit'))
server = None if options.external_server else start_server(task,dict(SPECS[task],port=19330),CTL)
def run_branch(command):
    for attempt in range(1,4):
        try:
            subprocess.run(command,check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            print(f'[ORACLE] branch process failed; retry {attempt}/2 after 10s',flush=True)
            time.sleep(10)
try:
    # A noninitial anchor checks the full replay protocol before the long queue.
    smoke = next(row for row in selected_plan if row['query_index'] > 0)
    if options.external_server and not options.pool_writer:
        while not (OUT/str(smoke['scene_seed'])/'pool.npz').is_file():
            time.sleep(5)
    command = [str(SIM_PY),'-u',str(CTL/'branch.py'),str(smoke['scene_seed']),
               str(smoke['query_index']),str(selected_streams[0]),'0']
    run_branch(command)
    for stream in selected_streams:
        for anchor in selected_plan:
            seed,j = anchor['scene_seed'],anchor['query_index']
            if options.external_server and not options.pool_writer:
                while not (OUT/str(seed)/'pool.npz').is_file():
                    time.sleep(5)
            missing = [i for i in range(32) if not record(seed,stream,i).exists()]
            for begin in range(0,len(missing),8):
                command = [str(SIM_PY),'-u',str(CTL/'branch.py'),str(seed),str(j),
                           str(stream),*map(str,missing[begin:begin+8])]
                run_branch(command)
                complete = sum(record(a['scene_seed'],s,i).is_file()
                               for a in selected_plan for s in streams for i in range(32))
                progress_name=(f'oracle_{stage}_progress.json' if options.stream_half=='all'
                               else f'oracle_{stage}_{options.stream_half}_progress.json')
                write(OUT/progress_name,dict(complete=complete,total=len(selected_plan)*256,
                      stream=stream,scene_seed=seed,query_index=j,worker_half=options.stream_half))
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        server.wait(timeout=60)
assert sum(record(a['scene_seed'],s,i).is_file()
           for a in selected_plan for s in selected_streams for i in range(32)) == len(selected_plan)*32*len(selected_streams)
halfway=sum(record(a['scene_seed'],s,i).is_file()
            for a in selected_plan for s in streams[:4] for i in range(32))
if halfway == len(selected_plan)*128:
    (OUT/f'ORACLE_{stage.upper()}_FIRST_HALF_COMPLETE').write_text(
        f'{halfway} first-half branch records present\n')
all_complete = sum(record(a['scene_seed'],s,i).is_file()
                   for a in selected_plan for s in streams for i in range(32)) == len(selected_plan)*256
if all_complete:
    (OUT/f'ORACLE_{stage.upper()}_COMPLETE').write_text(
        f'{len(selected_plan)*256} verified {stage} branch records present\n')
