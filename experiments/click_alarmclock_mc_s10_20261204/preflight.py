"""CPU-only asset, instruction, and training-interface checks before scheduler eligibility."""
import argparse
import importlib.util
import random
import subprocess
import numpy as np
import torch
from settings import *
from train_offline_q import Q,mlp

def get_manifest():
    return {str(p.relative_to(CK)):sha(p) for p in sorted(CK.rglob('*')) if p.is_file()}

def main(verify):
    checked=assets()
    expected=read(ROOT/'actor_files.json') if verify else get_manifest()
    if verify:
        actual=get_manifest()
        if actual!=expected: raise ValueError('transferred actor files differ from the Ubuntu actor')
    else:
        write(ROOT/'actor_files.json',expected)
    assert len(expected)>3 and sum((CK/p).stat().st_size for p in expected)>10_000_000_000
    assert sha(RUNTIME/'description/task_instruction/click_alarmclock.json')=='46cc55f23d3224ff3bbdd5958b90d23fba6f2dbda0ac72471e0c5744697e0424'
    assert (RUNTIME/'assets/objects/046_alarm-clock/model_data3.json').is_file()
    generator=RUNTIME/'description/utils/generate_episode_instructions.py'
    spec=importlib.util.spec_from_file_location('clock_prompt_test',generator)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for ident in [1,3]:
        for arm in ['left','right']:
            random.seed(730000+ident)
            prompts=mod.generate_episode_descriptions(TASK,[{'{A}':f'046_alarm-clock/base{ident}','{a}':arm}],10)[0]['seen']
            assert prompts and all(p and '{' not in p and '/base' not in p for p in prompts)
    norm={k+'_'+t:torch.full((14,),v) for k in ('state','action') for t,v in [('mean',0.),('scale',1.)]}
    with torch.inference_mode():
        q=Q(norm)(torch.zeros(32,1536),torch.zeros(32,14),torch.zeros(32,10,14),torch.ones(32,1))
        assert q.shape==(32,) and torch.isfinite(q).all()
        r=mlp(1550)(torch.zeros(2,1550)).flatten().sigmoid()
        assert torch.all((r>=0)&(r<=1))
    paths=[str(SRC),str(ACTOR),str(ACTOR/'XPolicyLab')]
    if not JG: paths.append(str(ACTOR_PKG/'src'))
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(paths),CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    code=f"from openpi.training.config import get_config; c=get_config('{CONFIG}'); assert c.model.action_horizon==50 and c.data.repo_id=='{ASSET}'; print(c.name,c.model.action_horizon)"
    subprocess.run([ACTOR_PY,'-c',code],cwd=ACTOR,env=env,check=True)
    write(ROOT/'assets_ready.json',dict(host=socket.gethostname(),files=len(expected),actor_files_sha256=sha(ROOT/'actor_files.json'),
          assets=checked,prompt_variants=4,actor_horizon=50,q_input_shape=[32,10,14]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify-transfer',action='store_true')
    main(p.parse_args().verify_transfer)
