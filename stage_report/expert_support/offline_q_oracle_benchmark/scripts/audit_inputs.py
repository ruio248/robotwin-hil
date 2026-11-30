"""Validate split isolation, frozen assets and collected rollout records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]

def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--require-complete',action='store_true')
    p.add_argument('--full-checkpoint-hash',action='store_true')
    args=p.parse_args()
    old=REPO/'outputs/failure_shoes_20261129/place_dual_shoes'
    split=read(old/'split.json')
    assert len(split['train'])==40 and len(split['validation'])==10 and len(split['evaluation'])==50
    original=set(split['train']+split['validation']+split['evaluation'])
    assert len(original)==100
    new_folder=ROOT/'collect50/place_dual_shoes'
    screened=read(new_folder/'screened.json')['episodes']
    new_seeds=[r['scene_seed'] for r in screened]
    assert len(new_seeds)==len(set(new_seeds))==50
    assert not original & set(new_seeds)
    plan=read(ROOT/'oracle12/anchor_plan.json')['anchors']
    oracle_seeds=[r['scene_seed'] for r in plan]
    assert len(oracle_seeds)==len(set(oracle_seeds))==12
    assert not set(oracle_seeds)&(original|set(new_seeds))
    assert sum(r['split']=='development' for r in plan)==8
    assert sum(r['split']=='final' for r in plan)==4
    checkpoint=read(ROOT/'checkpoint_hash.json')
    checkpoint_root=Path(checkpoint['root'])
    assert checkpoint_root.is_dir() and len(checkpoint['files'])==26
    for relative in ('params/manifest.ocdbt',
                     'assets/place_dual_shoes_official50_h10_v30_20261117/norm_stats.json'):
        item=next(r for r in checkpoint['files'] if r['path']==relative)
        assert sha(checkpoint_root/relative)==item['sha256']
    trained=read(old/'models/training.json')
    assert trained['checkpoint']==str(checkpoint_root)
    assert sha(old/'models/d.pt')==trained['d_sha256']
    assert trained['gamma']==.9 and trained['transitions']==[1721,409]
    rows=[]
    for seed in new_seeds:
        path=new_folder/'data'/f'{seed}_sft.npz'
        if not path.is_file():continue
        with np.load(path) as z:
            n=len(z['actions']);steps=z['steps'];limit=int(z['limit'])
            assert int(z['scene_seed'])==seed and limit==600
            assert z['actions'].shape==(n,10,14)
            assert z['query_features'].shape==(n+1,1536)
            assert z['query_state'].shape==(n+1,14)
            assert z['rgb'].shape[:2]==(n+1,3)
            assert np.array_equal(steps[:-1],np.arange(n)*10)
            assert steps[-1]<=limit and 0<steps[-1]-steps[-2]<=10
            assert bool(z['success']) or steps[-1]==limit
            assert bool(z['terminated'])==bool(z['success'])
            assert bool(z['truncated'])!=bool(z['success'])
            assert np.isfinite(z['actions']).all() and np.isfinite(z['query_features']).all()
            rows.append(dict(scene_seed=seed,success=bool(z['success']),query_count=n,
                             final_step=int(steps[-1])))
    if args.require_complete:
        assert len(rows)==50
    if args.full_checkpoint_hash:
        h=hashlib.sha256()
        for item in checkpoint['files']:
            path=checkpoint_root/item['path']
            digest=sha(path)
            assert digest==item['sha256']
            h.update(item['path'].encode()+b'\0'+bytes.fromhex(digest))
        assert h.hexdigest()==checkpoint['sha256']
    result=dict(original_train=40,original_validation=10,original_evaluation=50,
                new_screened=50,new_collected=len(rows),
                new_successes=sum(r['success'] for r in rows),
                new_failures=sum(not r['success'] for r in rows),
                oracle_development=8,oracle_final=4,
                split_intersection_count=0,
                d_sha256=trained['d_sha256'],
                sft_checkpoint_directory_sha256=checkpoint['sha256'],
                full_checkpoint_rehashed=args.full_checkpoint_hash,
                episodes=rows)
    (ROOT/'input_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'},indent=2))

if __name__=='__main__':main()
