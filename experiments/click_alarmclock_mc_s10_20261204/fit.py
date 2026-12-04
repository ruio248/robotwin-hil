"""Fit a state-only failure classifier and then the fixed-step historical MC learner."""
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from settings import *
from train_offline_q import mlp,train

def main():
    torch.set_num_threads(4)
    seeds=[r['seed'] for r in read(ROOT/'scenes.json')['development']]
    assert len(seeds)==len(set(seeds))==100
    (ROOT/'data').mkdir(exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    rows={}
    for seed in seeds:
        folder=ROOT/'development/native'/str(seed)
        path=folder/'trajectory.npz'
        episode=read(folder/'episode.json')
        assert sha(path)==episode['trajectory_sha256'] and episode['scene']['seed']==seed
        with np.load(path) as z:
            n=len(z['actions'])
            assert z['query_features'].shape==(n+1,1536) and z['actions'].shape==(n,10,14)
            assert z['steps'][:-1].tolist()==list(range(0,10*n,10))
            rows[seed]=(z['query_features'][:-1],z['query_state'][:-1],z['actions'],int(not bool(z['success'])))
        target=ROOT/'data'/f'{seed}_sft.npz'
        if not target.exists():
            target.symlink_to(path)
    tr,va=train_test_split(seeds,test_size=10,random_state=42,stratify=[rows[s][3] for s in seeds])
    formal={r['seed'] for r in read(ROOT/'scenes.json')['formal']}
    assert len(formal)==100 and not formal.intersection(tr+va)
    write(ROOT/'split.json',dict(train=tr,validation=va,evaluation=sorted(formal)))
    norm={}
    for key,data in [('state',np.concatenate([rows[s][1] for s in tr])),
                     ('action',np.concatenate([rows[s][2].reshape(-1,14) for s in tr]))]:
        norm[key+'_mean']=torch.tensor(data.mean(0),dtype=torch.float32)
        norm[key+'_scale']=torch.tensor(data.std(0).clip(.05),dtype=torch.float32)
    def pack(ids):
        xs=[]; labels=[]; weights=[]
        for s in ids:
            feat,state,_,label=rows[s]
            scaled=(torch.from_numpy(state)-norm['state_mean'])/norm['state_scale']
            xs.append(torch.cat([torch.from_numpy(feat),scaled],1))
            labels.extend([label]*len(feat))
            weights.extend([.5/(sum(rows[k][3]==label for k in ids)*len(feat))]*len(feat))
        return torch.cat(xs).cuda(),np.asarray(labels),np.asarray(weights)
    x,y,w=pack(tr)
    xv,yv,wv=pack(va)
    validation_has_both_classes = np.unique(yv).size == 2
    torch.manual_seed(1042); torch.cuda.manual_seed_all(1042)
    model=mlp(1550).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    groups=[torch.tensor(np.flatnonzero(y==v),device='cuda') for v in (0,1)]
    probs=[torch.tensor(w[y==v],device='cuda',dtype=torch.float32) for v in (0,1)]
    labels=torch.tensor([0.]*128+[1.]*128,device='cuda')
    best=float('inf'); curve=[]
    for step in range(1,10001):
        ix=torch.cat([g[torch.multinomial(p,128,replacement=True)] for g,p in zip(groups,probs)])
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x[ix]).flatten(),labels)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step in (100,500,1000,5000,10000):
            with torch.inference_mode(): z=model(xv).flatten().cpu().numpy()
            bce=float(np.average(np.logaddexp(0,np.where(yv==1,-z,z)),weights=wv))
            validation_auc = None
            if validation_has_both_classes:
                validation_auc = float(roc_auc_score(yv,z,sample_weight=wv))
            curve.append(dict(step=step,validation_bce=bce,validation_auc=validation_auc))
            if bce<best:
                best=bce; selected=step
                tmp=ROOT/'models/d.tmp.pt'
                torch.save(dict(model=model.state_dict(),normalization=norm,step=step),tmp)
                tmp.replace(ROOT/'models/d.pt')
    write(ROOT/'discriminator.json',dict(curve=curve,selected_step=selected,
          validation_size=len(va),
          validation_auc_reason=None if validation_has_both_classes else 'Only one outcome class in validation',
          train_failures=sum(rows[s][3] for s in tr),validation_failures=sum(rows[s][3] for s in va)))
    train(SimpleNamespace(data=ROOT,output=ROOT/'weights',method='mc',seed=2042,steps=5000,extra=None))
    q=torch.load(QFILE,map_location='cpu',weights_only=False)
    assert q['train_ids']==tr and q['validation_ids']==va
    write(ROOT/'frozen_models.json',dict(task=TASK,q_sha256=sha(QFILE),d_sha256=sha(ROOT/'models/d.pt'),
          scene_sha256=sha(ROOT/'scenes.json'),split_sha256=sha(ROOT/'split.json'),q_seed=2042,q_step=5000,
          gamma=.9,discount_unit='10-step decision',reward='sigmoid(D(reached state)), including terminal'))

if __name__=='__main__': main()
