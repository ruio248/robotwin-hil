"""Ubuntu paths and frozen inputs for the six-arm paired Shoes evaluation."""
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/'experiments/shoes_mc_s10_closed_loop_20261203'))
from common import AUDIT, D_HASH, HISTORY, Q_HASH, SIM, TASK, assets, digest, read, write

BRANCH = 'codex/shoes-egr-same-host-20261203'
BASELINE = Path('/hdd/robotwin-hil-worktrees/shoes-mc-s10-closed-loop-20261203')
OLD_REPORT = BASELINE/'stage_report/expert_support/2026-12-03-shoes-mc-s10-closed-loop'
OLD_OUT = BASELINE/'outputs/shoes_mc_s10_closed_loop_20261203'
STUDY = REPO/'stage_report/expert_support/2026-12-03-mc-egr-mechanism'
REPORT = REPO/'stage_report/expert_support/2026-12-03-shoes-egr-same-host'
OUT = REPO/'outputs/shoes_egr_same_host_20261203'
REFERENCE_SHA = 'c60c44214085fe8d6f0a76c67114dacc4872d589'
EGR_SHA = '5d9ff51e2b50ab00190d28c66b656d32917b77004a8c08f1c0664f8ca0ee145c'
SCENE_SHA = '80969d548148d8aed9e1fbc781d959da33f5612d61a9ab8473c1aae75d826fba'
GPU = 'GPU-841d1ef1-8a6b-6b19-1c3e-5ba845645c6a'
PORT = 19685
CHECKPOINT = Path('/hdd/robotwin-hil-worktrees/active-enhanced-sampling-20261203/outputs/active_enhanced_sampling_20261203/mc_egr/2042/checkpoint_10000.pt')
ARM_SPECS = {m:(OLD_OUT/m,m,Q_HASH) for m in ('native','random','max','min')}
ARM_SPECS.update({f'egr_{m}':(OUT/m,m,EGR_SHA) for m in ('max','min')})
def update(phase,**fields):
    write(OUT/'progress.json',dict(phase=phase,updated_unix=time.time(),**fields))

def checkpoint_state(historical_path):
    import torch
    original = torch.load(historical_path,map_location='cpu',weights_only=False)
    ck = torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert digest(CHECKPOINT)==EGR_SHA
    assert (ck['kind'],ck['task'],ck['lambda_geometry'],ck['seed'],ck['step'])==('mc_egr',TASK,0.1,2042,10000)
    assert ck['source_hashes']['frozen_discriminator']==D_HASH
    assert all(torch.equal(torch.as_tensor(v),torch.as_tensor(original['normalization'][k])) for k,v in ck['normalization'].items())
    return ck

def preflight():
    import torch
    from evaluate import Q
    _,d,spec=assets()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert gpu==[GPU],gpu
    assert read(STUDY/'CONFIG_MANIFEST.json')['phase6_lock']['sha256']==EGR_SHA
    old=read(OLD_REPORT/'protocol.json')
    original=REPO/OLD_REPORT.relative_to(BASELINE)
    for filename in ('scenes.json','protocol.json'):
        assert digest(OLD_REPORT/filename)==digest(original/filename)
    assert digest(OLD_REPORT/'scenes.json')==old['scene_sha256']==SCENE_SHA
    scenes=read(OLD_REPORT/'scenes.json')['episodes']
    assert len(scenes)==len(set(x['scene_seed'] for x in scenes))==100
    ck=checkpoint_state(Path(old['checkpoint']))
    model=Q(ck['normalization']).eval()
    model.load_state_dict(ck['model'])
    # A CPU check on archived feature tensors needs no GPU allocation or rollout.
    import numpy as np
    history=read(HISTORY/'phase5/oracle/mc_egr/2042/development.json')
    anchor=history['anchors'][0];seed=anchor['scene_seed'];j=anchor['query_index']
    base=AUDIT/'outputs/offline_q_oracle_benchmark_20261130/oracle12'
    with np.load(base/'place_dual_shoes/data'/f'{seed}_sft.npz') as z,np.load(base/str(seed)/'pool.npz') as pool,torch.no_grad():
        f=torch.as_tensor(z['query_features'][j],dtype=torch.float32).expand(32,-1)
        s=torch.as_tensor(z['query_state'][j],dtype=torch.float32).expand(32,-1)
        t=torch.full((32,1),1-float(z['steps'][j])/float(z['limit']))
        q=model(f,s,torch.as_tensor(pool['chunks'],dtype=torch.float32),t).numpy()
        expected=np.asarray(anchor['score_logits'])
        error=float(np.max(np.abs(q-expected)))
        assert error<1e-4 and q.argmax()==expected.argmax() and q.argmin()==expected.argmin()
    write(REPORT/'protocol.json',dict(task=TASK,host=socket.gethostname(),gpu_uuid=GPU,reference_checkout=REFERENCE_SHA,
          scene_sha256=SCENE_SHA,official_scenes=100,baseline_protocol_sha256=digest(OLD_REPORT/'protocol.json'),
          baseline_dir=str(OLD_OUT),egr_dir=str(OUT),checkpoint=str(CHECKPOINT),checkpoint_sha256=EGR_SHA,
          seed=2042,step=10000,weight=.1,direction='negative',horizon=10,candidates=32,gamma=.9,
          scoring='raw discounted failure propensity; max and min at every decision',
          actor=str(spec['checkpoint']),discriminator_sha256=digest(d),smoke_scene=seed,fixed_feature_q_max_abs_error=error,
          initial_candidates='Use the 32 original Ubuntu SFT candidates at identical initial RGB and joint state. Also regenerate the live first pool, verify noise hashes and record the maximum difference. All later decisions sample from their actual live state.',
          arms=list(ARM_SPECS),bootstrap={'unit':'scene','seed':42,'replicates':10000},
          training_environment_interactions=0,additional_eval_episodes=200))
