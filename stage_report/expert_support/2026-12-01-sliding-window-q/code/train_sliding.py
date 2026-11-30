"""Train original Q on verified sliding data, with the original fixed validation set."""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import BASE, OLD, OUT, digest

sys.path.insert(0, str(BASE))
from train_offline_q import Q, evaluate as original_evaluate, load_data, mlp


def episode_mse(error, seeds):
    """Equal weight per episode, irrespective of its window count."""
    unique, inverse = torch.unique(seeds, return_inverse=True)
    sums = torch.zeros(len(unique), device=error.device).scatter_add_(0, inverse, error)
    counts = torch.zeros(len(unique), device=error.device).scatter_add_(
        0, inverse, torch.ones_like(error))
    return (sums / counts).mean()


def q_eval(q, b, mask=None):
    ix = torch.ones_like(b['reward'], dtype=torch.bool) if mask is None else mask
    with torch.inference_mode():
        pred = q(b['feature'][ix], b['state'][ix], b['action'][ix], b['time'][ix])
        error = (pred-b['mc_return'][ix]).square()
        return dict(mc_mse=float(error.mean()), mc_rmse=float(error.mean().sqrt()),
                    episode_mean_mse=float(episode_mse(error,b['scene_seed'][ix])),
                    pred_mean=float(pred.mean()), pred_std=float(pred.std()))


def bellman_target(reward, done, bootstrap, gamma=.9):
    if not torch.isfinite(reward).all() or not torch.isfinite(bootstrap).all():
        raise ValueError('nonfinite Bellman input')
    return reward + gamma*(~done).float()*bootstrap


def load_sliding(path, device):
    with np.load(path) as source:
        arrays = {key:source[key] for key in source.files}
    n=len(arrays['reward'])
    assert arrays['feature'].shape==(n,1536)
    assert arrays['state'].shape==(n,14)
    assert arrays['action'].shape==(n,10,14)
    assert arrays['next_feature'].shape==(n,1536)
    assert arrays['next_state'].shape==(n,14)
    assert arrays['next_action'].shape==(n,10,14)
    assert np.array_equal(arrays['next_action_valid'],~arrays['done'])
    assert np.all(np.isfinite(arrays['reward']))
    assert int(arrays['original'].sum())==3861
    return {key:torch.as_tensor(value,device=device) for key,value in arrays.items()}


def train(seed, stride, device, steps=10000):
    if steps!=10000:
        raise ValueError('primary protocol fixes 10000 updates')
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    source=OUT/'datasets'/f'd100_stride{stride}.npz'
    parity=json.loads((OUT/'datasets/d100_stride2_original_parity.json').read_text())
    assert parity['parity_passed'] and parity['original_rows']==3861
    statistics=json.loads((OUT/'datasets'/f'd100_stride{stride}_statistics.json').read_text())
    assert statistics['training_transitions']>3861
    assert digest(source)==statistics['dataset_sha256']
    if stride==2:
        assert parity['dataset_sha256']==statistics['dataset_sha256']
    train_b=load_sliding(source,device)
    payload=torch.load(OLD/'models/d.pt',map_location='cpu',weights_only=False)
    norm=payload['normalization']
    d=mlp(1550).to(device).eval()
    d.load_state_dict(payload['model']); d.requires_grad_(False)
    split=json.loads((OLD/'split.json').read_text())
    val_b=load_data(OLD,split['validation'],d,norm,device)
    assert len(val_b['reward'])==409
    assert not set(train_b['scene_seed'].cpu().numpy().tolist()) & set(split['validation'])
    q=Q(norm).to(device)
    target=copy.deepcopy(q).requires_grad_(False)
    optimizer=torch.optim.AdamW(q.parameters(),lr=1e-4,weight_decay=1e-4)
    out=OUT/'training'/f'stride{stride}'/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(seed=seed,stride=stride,train_dataset=str(source),
        train_dataset_sha256=statistics['dataset_sha256'],
        discriminator_checkpoint=str(OLD/'models/d.pt'),
        discriminator_sha256=digest(OLD/'models/d.pt'),
        validation_ids=split['validation'],
        validation_archives_sha256={str(v):digest(OLD/'data'/f'{v}_sft.npz')
                                   for v in split['validation']},
        q_architecture='original Q: 3-layer 256-width MLP',optimizer='AdamW',
        learning_rate=1e-4,weight_decay=1e-4,batch_size=256,
        gamma=.9,target_ema=.005,gradient_clip=1.,updates=steps)
    (out/'training_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]; started=time.monotonic()
    for step in range(1,steps+1):
        ix=torch.randint(len(train_b['reward']),(256,),device=device)
        with torch.no_grad():
            bootstrap=target(train_b['next_feature'][ix],train_b['next_state'][ix],
                             train_b['next_action'][ix],train_b['next_time'][ix])
            y=bellman_target(train_b['reward'][ix],train_b['done'][ix],bootstrap)
        pred=q(train_b['feature'][ix],train_b['state'][ix],
               train_b['action'][ix],train_b['time'][ix])
        loss=F.mse_loss(pred,y)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for dst,src in zip(target.parameters(),q.parameters()): dst.lerp_(src,.005)
        if step in (1000,3000,5000,10000):
            row=dict(step=step,loss=float(loss),train_original=q_eval(q,train_b,train_b['original']),
                     train_all=q_eval(q,train_b),validation=original_evaluate(q,val_b),
                     elapsed_seconds=time.monotonic()-started)
            rows.append(row)
            torch.save(dict(model=q.state_dict(),normalization=norm,step=step,method='sarsa_style',
                seed=seed,stride=stride,train_ids=[r['scene_seed'] for r in statistics['episode_stats']],
                validation_ids=split['validation'],dataset_sha256=statistics['dataset_sha256']),
                out/f'q_{step}.pt')
            (out/'curve.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps(row),flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stride',type=int,choices=(2,5,1),required=True)
    p.add_argument('--seed',type=int,choices=(1042,2042,3042),required=True)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    train(args.seed,args.stride,args.device)
