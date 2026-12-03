"""Compare JG against the three archived Ubuntu decision-zero observations."""
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from .common import D100,REPORT,ROOT,SOURCE,data,save,sha
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ

HERE=Path(__file__).resolve().parent
DEST=ROOT/'parity'
ACTOR=Path('/ssd_data/resample_oracle_server_20261130')
HOME=Path.home()
def probe(name, cmd, **kwargs):
    log=ROOT/'logs'/f'gate_{name}.log'
    start=time.time()
    with log.open('w') as fd:
        try:
            proc=subprocess.run(cmd,stdout=fd,stderr=subprocess.STDOUT,timeout=480,**kwargs)
            rc=proc.returncode
        except subprocess.TimeoutExpired:
            rc=124
    return dict(exit=rc,seconds=time.time()-start,log=str(log),log_sha=sha(log),tail=log.read_text(errors='replace')[-700:])

def run():
    DEST.mkdir(exist_ok=True)
    prot=next((ROOT/'frozen').rglob('2026-12-03-shoes-mc-s10-closed-loop/protocol.json'))
    scenes=prot.with_name('scenes.json')
    assert sha(scenes)==data(prot)['scene_sha256'] and len(data(scenes)['episodes'])==100
    qpath=D100/'runs/mc/100/2042/q_5000.pt'
    ck=torch.load(qpath,weights_only=False,map_location='cpu')
    qc=FailureQ(ck['normalization']).cuda().eval(); qc.load_state_dict(ck['model'])
    model=data(REPORT/'CONFIG_MANIFEST.json')['phase6_lock']
    eck=torch.load(model['path'],weights_only=False,map_location='cpu')
    egr=FailureQ(eck['normalization']).eval(); egr.load_state_dict(eck['model'])
    import copy
    egpu=copy.deepcopy(egr).cuda()
    from importlib.util import spec_from_file_location, module_from_spec
    from torchvision.models import resnet18
    prep=DEST/'encode_matched_pairs_r3m.py'
    weights=DEST/'resnet18-f37072fd.pth'
    assert sha(prep)=='88640c0722a4ce4377ada1dfbb2768a3efca360e5e3025f29746cbf6c563eefa'
    assert sha(weights)=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    spec=spec_from_file_location('archived_image_preprocessing',prep)
    image_preprocessing=module_from_spec(spec); spec.loader.exec_module(image_preprocessing)
    encoder=resnet18(weights=None);encoder.fc=torch.nn.Identity()
    encoder.load_state_dict({k:v for k,v in torch.load(weights,map_location='cpu',weights_only=True).items() if not k.startswith('fc.')})
    encoder=encoder.cuda().eval()
    qchecks=[]
    env=dict(os.environ,SHOES_EGR_ROOT=str(ROOT))
    for row in data(scenes)['episodes'][:3]:
        seed=row['scene_seed']
        pool=next((ROOT/'frozen').rglob(f'scene_{seed}_query_000.npz'))
        reached=next((ROOT/'frozen').glob(f'**/max/batch_00/reached/{seed}.npz'))
        with np.load(pool) as p,np.load(reached) as r,torch.inference_mode():
            assert str(p['checkpoint_sha256'])==sha(qpath)
            trace=next((ROOT/'frozen').glob(f'**/max/batch_00/trace/episodes/*seed_{seed}/query_0000.npz'))
            with np.load(trace) as obs:
                views=[encoder(image_preprocessing.image_tensor(obs['rgb_'+cam])[None].cuda()).float().cpu() for cam in ('cam_head','cam_left_wrist','cam_right_wrist')]
            f=torch.cat(views,dim=1).expand(32,-1)
            reached_batch_feat=torch.tensor(r['features'][0],dtype=torch.float32).expand(32,-1)
            s=torch.tensor(r['state'][0],dtype=torch.float32).expand(32,-1)
            a=torch.tensor(p['actions'],dtype=torch.float32)
            inputs=[f,s,a,torch.ones(32,1)]
            gpu=[t.cuda() for t in inputs]
            q=qc(*gpu).cpu().numpy(); ep=egr(*inputs).numpy(); eq=egpu(*gpu).cpu().numpy()
            retrospective=qc(reached_batch_feat.cuda(),*gpu[1:]).cpu().numpy()
            qchecks.append(dict(seed=seed,saved_batch_vs_online_max_abs=float(np.abs(retrospective-p['scores']).max()),ubuntu_jg_mc_max_abs=float(np.abs(q-p['scores']).max()),mc_argmax_agrees=int(q.argmax())==int(p['selected']),egr_cpu_gpu_max_abs=float(np.abs(ep-eq).max()),egr_indices_agree=bool(ep.argmax()==eq.argmax() and ep.argmin()==eq.argmin())))
    status={}
    render_env=dict(env,PYTHONPATH=str(HOME/'robotwin_hil/RoboTwin/envs/curobo/src')+':'+str(ACTOR/'XPolicyLab'),PATH=f'{HOME}/robotwin_hil/conda/bin:'+os.environ['PATH'],LD_LIBRARY_PATH=f'{HOME}/robotwin_hil/conda/lib:/usr/local/cuda-12.8/lib64',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',PYTHONNOUSERSITE='1',CUDA_HOME='/usr/local/cuda-12.8',ROBOTWIN_ROOT=str(DEST/'runtime'))
    for row in qchecks:
        key=f"render_{row['seed']}"
        status[key]=probe(key,[str(HOME/'robotwin_hil/conda/bin/python'),str(HERE/'render_probe.py'),str(row['seed'])],env=render_env)
        if not (DEST/f'{key}.json').exists(): break
        if data(DEST/f'{key}.json')['rgb_max_abs']>0: break
    actor_env=dict(env,PYTHONPATH=':'.join(str(p) for p in [ACTOR,ACTOR/'XPolicyLab',ACTOR/'openpi_src']),XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.65',ROBOTWIN_ROOT=str(ACTOR))
    status['actor']=probe('actor',[str(HOME/'openpi-rtc-sync/.venv/bin/python'),str(ACTOR/'control/serve_fixed_noise.py'),'Pi_05_RobotTwin',str(HERE/'actor_probe.py')],cwd=ACTOR,env=actor_env)
    actor=data(DEST/'actor_current.json') if (DEST/'actor_current.json').is_file() else []
    renders=[data(p) for p in sorted(DEST.glob('render_*.json'))]
    ok=len(actor)==len(renders)==3 and all(v['noise_match'] and v['max_abs']<=.005 for v in actor) and all(v['rgb_max_abs']==0 and v['state_max_abs']<=1e-6 and v['limit']==600 and v['shoe_id']==v['expected_shoe_id'] for v in renders) and all(v['mc_argmax_agrees'] and v['egr_indices_agree'] and max(v['ubuntu_jg_mc_max_abs'],v['egr_cpu_gpu_max_abs'])<1e-4 for v in qchecks)
    save(REPORT/'PHASE6_GATE.json',dict(comparable=ok,scene_sha=sha(scenes),frozen_checkpoint=model,actor=actor,render=renders,q=qchecks,processes=status,official_episodes=0,
         gate='Exact initial RGB; state <=1e-6; historical fixed-input actor max abs <=0.005; same noise hashes, Q tolerance 1e-4 and stable selection.',
         disposition='eligible for paired Max/Min evaluation' if ok else 'cross-machine comparability has not passed; formal episodes withheld'))
    print('Phase 6 parity:',ok,flush=True)

if __name__=='__main__':
    run()
