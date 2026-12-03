"""Train the preregistered MC + EGR ablations on frozen JG input tensors."""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import ASSET, CACHE, D100, MODELS, REPORT, ROOT, SEEDS, STEPS, data, save, sha, tag
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ, mlp
from experiments.active_enhanced_sampling_20261203.geometry import reverse_geometry_loss
from experiments.active_enhanced_sampling_20261203.geometry_training import score_candidate_sets, geometry_diagnostics
from experiments.active_enhanced_sampling_20261203.train_supervised_egr import RiskView, supervised_metrics, atomic_checkpoint

def geometry_objective(raw, distances, delta, direction):
    if direction not in ('positive','negative'):
        raise ValueError(direction)
    return reverse_geometry_loss(raw if direction=='positive' else -raw, distances, delta)

def losses(model, executed, expert, margin, direction):
    pred = model(executed['features'], executed['state'], executed['actions'], executed['remaining_time'][:,None])
    raw = score_candidate_sets(model, expert['features'], expert['state'], expert['actions'], expert['remaining_time'])
    return F.mse_loss(pred,executed['mc_return']),geometry_objective(raw, expert['distances'], margin, direction)

def tensors(split, aligned=False):
    with np.load(ROOT/f'{split}_tensors.npz') as z:
        def group(prefix, names):
            return {k:torch.as_tensor(z[prefix+k],dtype=torch.float32,device='cuda') for k in names}
        mc=group('mc_',('features','state','actions','remaining_time','mc_return'))
        geo=group('geo_',('features','state','actions','remaining_time','distances'))
    if aligned:
        with np.load(ROOT/f'{split}_aligned.npz') as z:
            geo['actions'] = geo['actions'].clone()
            geo['actions'][:,0] = torch.as_tensor(z['expert'],device='cuda')
            geo['distances'] = torch.as_tensor(z['distances'],device='cuda')
    return mc,geo

def subset(dataset, idx):
    return {key: value[idx] for key,value in dataset.items()}

def gradient_diagnostic(model, mc, geo, delta, direction, weight):
    a,b = losses(model,mc,geo,delta,direction)
    def vector(term):
        return torch.cat([v.flatten() for v in torch.autograd.grad(term,tuple(model.parameters()))])
    g,h=vector(a),vector(b)
    n,m=g.norm(),h.norm()
    return dict(mc_grad_norm=n.item(), geometry_grad_norm=m.item(),
                weighted_geometry_grad_norm=(weight*m).item(), total_grad_norm=(g+weight*h).norm().item(),
                cosine=float((g@h)/(n*m)) if n*m>0 else None,diagnostic_mc_mse=a.item(),diagnostic_geometry_loss=b.item())

def train(direction,weight,seed,aligned=False,*, distance_permutation=None, output_root=None):
    # A shuffled-label run has its own output tree and uses the original validation labels.
    shuffled = distance_permutation is not None
    if shuffled and (output_root is None or aligned or weight != .1):
        raise ValueError('A shuffled run requires an isolated output root, original H10 data and λ=.1')
    run_root = ROOT if output_root is None else output_root
    model_root = MODELS if output_root is None else run_root/'training'
    config=data(REPORT/'CONFIG_MANIFEST.json')
    assert seed in SEEDS and ([direction,weight] in config['phase1_and_2_grid'] or aligned and weight==.1 or shuffled and direction in ('negative','positive'))
    path=model_root/tag(direction,weight,aligned)/str(seed)
    path.mkdir(exist_ok=True,parents=True)
    if (path/'complete.json').exists():
        old=data(path/'complete.json')
        assert sha(path/'checkpoint_10000.pt')==old['sha256']
        if shuffled:
            assert old['permutation_sha256']==sha(distance_permutation)
        return
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_mc,train_g=tensors('train',aligned)
    val_mc,val_g=tensors('validation',aligned)
    if shuffled:
        permutation=torch.as_tensor(np.load(distance_permutation),dtype=torch.int64,device='cuda')
        train_g['distances']=torch.gather(train_g['distances'],1,permutation)
    # The historical trainer instantiates the frozen D once per split before Q initialization.
    for _ in range(2):
        mlp(1550)
    norm=torch.load(D100/'runs/mc/100/2042/q_5000.pt',map_location='cpu',weights_only=False)['normalization']
    model=FailureQ(norm).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    delta=data(REPORT/'TIME_ALIGNMENT.json')['aligned_margin'] if aligned else config['delta']
    lock=dict(config_sha=sha(REPORT/'CONFIG_MANIFEST.json'),seed=seed,direction=direction,weight=weight,aligned=aligned,delta=delta)
    if shuffled:
        lock['permutation_sha256']=sha(distance_permutation)
    view=RiskView(model,direction=='negative')
    fixed=config['fixed_diagnostic_batches']['train']
    fixed_mc=subset(train_mc,fixed['executed'])
    fixed_g=subset(train_g,fixed['geometry'])
    curve=[]; begin=0; elapsed=0.
    for step in reversed(STEPS):
        ckpath=path/f'checkpoint_{step}.pt'
        if ckpath.exists():
            ck=torch.load(ckpath,map_location='cpu',weights_only=False)
            assert ck['lock']==lock
            model.load_state_dict(ck['model'])
            optimizer.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['rng_cpu'])
            torch.cuda.set_rng_state(ck['rng_cuda'])
            begin=step; elapsed=ck['elapsed_seconds']; curve=ck['curve']
            break
    started=time.perf_counter()
    for step in range(begin+1,10001):
        a=torch.randint(len(train_mc['features']),(256,),device='cuda')
        b=torch.randint(len(train_g['features']),(32,),device='cuda')
        loss_mc,loss_geo=losses(model,subset(train_mc,a),subset(train_g,b),delta,direction)
        optimizer.zero_grad(set_to_none=True)
        (loss_mc+weight*loss_geo).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%250==0:
            save(run_root/'progress.json',dict(phase=3 if aligned else 1 if direction=='positive' and weight==.1 else 2,
                 configuration=tag(direction,weight,aligned),seed=seed,step=step,total_steps=10000,
                 completed_training_runs=len(list(model_root.glob('*/*/complete.json'))),updated_unix=time.time()))
        if step in STEPS:
            row=dict(step=step,train=supervised_metrics(model,train_mc,'mc_egr'),
                     validation=supervised_metrics(model,val_mc,'mc_egr'),
                     geometry_train=geometry_diagnostics(view,train_g,delta),
                     geometry_validation=geometry_diagnostics(view,val_g,delta),
                     gradient=gradient_diagnostic(model,fixed_mc,fixed_g,delta,direction,weight))
            row['elapsed_seconds']=elapsed+time.perf_counter()-started
            curve.append(row)
            atomic_checkpoint(path/f'checkpoint_{step}.pt',dict(lock=lock,step=step,normalization=norm,
                model=model.state_dict(),optimizer=optimizer.state_dict(),rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state(),elapsed_seconds=row['elapsed_seconds'],curve=curve))
            save(path/'curve.json',curve)
            print(json.dumps(dict(**lock,**row)),flush=True)
    save(path/'curve.json',curve)
    save(path/'complete.json',dict(**lock,step=10000,sha256=sha(path/'checkpoint_10000.pt'),
                                    gpu_wall_seconds=curve[-1]['elapsed_seconds'],curve=curve))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('direction',choices=('positive','negative'));parser.add_argument('weight',type=float)
    parser.add_argument('seed',type=int);parser.add_argument('--aligned',action='store_true')
    args=parser.parse_args()
    train(args.direction,args.weight,args.seed,args.aligned)
