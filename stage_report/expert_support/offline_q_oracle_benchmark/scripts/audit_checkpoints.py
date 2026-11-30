"""Verify all 96 offline Q checkpoints against the frozen experiment matrix."""
import hashlib
import json
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
METHODS=('sarsa','mc','td5','iql')
SEEDS=(1042,2042,3042)
STEPS=(1000,3000,5000,10000)

def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

split=read(REPO/'outputs/failure_shoes_20261129/place_dual_shoes/split.json')
extra=read(ROOT/'extra_train.json')
d=torch.load(REPO/'outputs/failure_shoes_20261129/place_dual_shoes/models/d.pt',
             map_location='cpu',weights_only=False)
norm=d['normalization']
assert len(split['train'])==40 and len(split['validation'])==10 and len(extra)==50
assert len(set(split['train']+split['validation']+extra))==100
rows=[]
for size in (50,100):
    expected_train=split['train']+(extra if size==100 else [])
    for method in METHODS:
        for seed in SEEDS:
            for step in STEPS:
                path=ROOT/'jg_runs'/method/str(size)/str(seed)/f'q_{step}.pt'
                assert path.is_file(),path
                q=torch.load(path,map_location='cpu',weights_only=False)
                assert (q['method'],q['seed'],q['step'])==(method,seed,step)
                assert q['train_ids']==expected_train
                assert q['validation_ids']==split['validation']
                assert set(q['normalization'])==set(norm)
                assert all(torch.equal(q['normalization'][name],norm[name]) for name in norm)
                state=q['model']
                assert tuple(state['net.0.weight'].shape)==(256,1536+1+14+10*14)
                assert tuple(state['net.9.weight'].shape)==(1,256)
                assert all(torch.isfinite(t).all() for t in state.values())
                rows.append(dict(method=method,data_size=size,seed=seed,step=step,
                                 checkpoint=str(path.relative_to(REPO)),sha256=sha(path)))
assert len(rows)==96
result=dict(checkpoint_count=len(rows),methods=METHODS,data_sizes=(50,100),
            seeds=SEEDS,steps=STEPS,normalization='exact frozen discriminator tensors',
            action_shape=(10,14),input_dim=1536+1+14+10*14,checkpoints=rows)
(ROOT/'checkpoint_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(f'Verified {len(rows)} Q checkpoints; fixed normalization, splits, dimensions and finite weights')
