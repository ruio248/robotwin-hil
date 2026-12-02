"""Frozen-D Advantage Learning: native Stride10 versus cached Stride2.

No simulation or Oracle data is used for fitting.  Oracle files are read only by
the evaluation command after all checkpoints have been written.
"""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import spearmanr

GAMMA=.9; SEEDS=(1042,2042,3042); METHODS=('mc','td'); STEPS=(1000,3000,5000,10000)
SRC=Path('/hdd/robotwin-hil-worktrees/advantage-dstride-source')
TRACE=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/sliding_window_q_learning_20261130')
OLD=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/failure_shoes_20261129/place_dual_shoes')

def mlp(d):
    x=[]
    for _ in range(3): x += [nn.Linear(d,256),nn.LayerNorm(256),nn.SiLU()]; d=256
    return nn.Sequential(*x,nn.Linear(d,1))
class V(nn.Module):
    def __init__(self,n):
        super().__init__(); self.register_buffer('sm',torch.as_tensor(n['state_mean']).float()); self.register_buffer('ss',torch.as_tensor(n['state_scale']).float()); self.net=mlp(1551)
    def forward(self,f,s,t): return self.net(torch.cat((f,(s-self.sm)/self.ss,t),1)).flatten()
class A(nn.Module):
    def __init__(self,n):
        super().__init__()
        for k in ('state_mean','state_scale','action_mean','action_scale'): self.register_buffer(k,torch.as_tensor(n[k]).float())
        self.net=mlp(1691)
    def forward(self,f,s,a,t): return self.net(torch.cat((f,t,(s-self.state_mean)/self.state_scale,((a-self.action_mean)/self.action_scale).flatten(1)),1)).flatten()
def sha(p):
    h=hashlib.sha256();
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def returns(r):
    x=r.clone()
    for i in range(len(x)-2,-1,-1):x[i]+=GAMMA*x[i+1]
    return x
def episode(path,seed,norm,d,device):
    with np.load(path) as z:
        f=torch.from_numpy(z['query_features'].astype('f')).to(device); s=torch.from_numpy(z['query_state'].astype('f')).to(device); a=torch.from_numpy(z['actions'].astype('f')).to(device); steps=torch.from_numpy(z['steps'].astype('f')).to(device); lim=float(z['limit']); ok=bool(z['success'])
    with torch.no_grad():
        x=torch.cat((f[1:],(s[1:]-torch.as_tensor(norm['state_mean'],device=device))/torch.as_tensor(norm['state_scale'],device=device)),1); r=d(x).sigmoid().flatten(); g=returns(r)
    return dict(seed=seed,f=f,s=s,a=a,t=(1-steps/lim).reshape(-1,1),r=r,g=g,done=torch.tensor([False]*(len(a)-1)+[True],device=device),success=ok)
def load_all(device):
    payload=torch.load(OLD/'models/d.pt',map_location='cpu',weights_only=False); n=payload['normalization']; d=mlp(1550).to(device); d.load_state_dict(payload['model']); d.eval().requires_grad_(False)
    sp=json.loads((OLD/'split.json').read_text()); ids=sp['train']+json.loads((SRC/'extra_train.json').read_text()); val=sp['validation']
    paths={i:SRC/'data'/f'{i}_sft.npz' for i in ids+val}
    train=[episode(paths[i],i,n,d,device) for i in ids]; valid=[episode(paths[i],i,n,d,device) for i in val]
    with np.load(TRACE/'datasets/d100_stride2.npz') as archive:
        names=('feature','state','action','time','next_feature','next_state','next_time','reward','mc_return','done')
        data={name:torch.from_numpy(archive[name].astype('f' if name!='done' else 'bool')).to(device) for name in names}
        scene_seed=archive['scene_seed'].copy()
    rows=[]
    for i,seed in enumerate(scene_seed):
        rows.append(dict(seed=int(seed),f=data['feature'][i:i+1],s=data['state'][i:i+1],a=data['action'][i:i+1],t=data['time'][i:i+1],next_f=data['next_feature'][i:i+1],next_s=data['next_state'][i:i+1],next_t=data['next_time'][i:i+1],r=data['reward'][i:i+1],g=data['mc_return'][i:i+1],done=data['done'][i:i+1]))
    return n,train,valid,rows
def batch10(rows,kind,values,foldmap):
    fs=[]
    for r in rows:
        with torch.no_grad():
            model=values[foldmap[r['seed']]]
            v=model(r['f'][:-1],r['s'][:-1],r['t'][:-1])
            vn=model(r['f'][1:],r['s'][1:],r['t'][1:])
        y=(r['g']-v) if kind=='mc' else (r['r']+GAMMA*(1-r['done'].float())*vn-v)
        fs.append((r['f'][:-1],r['s'][:-1],r['a'],r['t'][:-1],y))
    return tuple(torch.cat(x) for x in zip(*fs))
def batch2(rows,kind,values,foldmap):
    out=[[],[],[],[],[]]
    with torch.no_grad():
      for r in rows:
        v=values[foldmap[r['seed']]](r['f'],r['s'],r['t']); vn=values[foldmap[r['seed']]](r['next_f'],r['next_s'],r['next_t'])
        y=r['g']-v if kind=='mc' else r['r']+GAMMA*(1-r['done'].float())*vn-v
        for dst,x in zip(out,(r['f'],r['s'],r['a'],r['t'],y)):dst.append(x)
    return tuple(torch.cat(x) for x in out)
def train_value(n,train,valid,seed,steps,device,out):
    rng=np.random.default_rng(seed); ids=[r['seed'] for r in train]; p=rng.permutation(ids); folds=[[int(x) for x in p[i*18:(i+1)*18]] for i in range(5)]; vals=[]
    for fi,held in enumerate(folds):
        torch.manual_seed(seed+fi)
        m=V(n).to(device); opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4); fit=[r for r in train if r['seed'] not in held]; f=torch.cat([r['f'][:-1] for r in fit]); s=torch.cat([r['s'][:-1] for r in fit]); t=torch.cat([r['t'][:-1] for r in fit]); y=torch.cat([r['g'] for r in fit])
        for u in range(steps):
            ix=torch.randint(len(y),(256,),device=device); loss=F.mse_loss(m(f[ix],s[ix],t[ix]),y[ix]); opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        m.eval().requires_grad_(False);vals.append(m);torch.save({'model':m.state_dict(),'held':held,'seed':seed},out/f'value_fold{fi}.pt')
    v=nn.ModuleList(vals); return folds,vals
def main_train(args):
    device=args.device; n,train,valid,rows=load_all(device); root=Path(args.output); out=root/str(args.seed);out.mkdir(parents=True,exist_ok=True)
    shared=root/'shared_value'; shared.mkdir(parents=True,exist_ok=True)
    if (shared/'folds.json').exists():
        folds=json.loads((shared/'folds.json').read_text())
        vals=[]
        for fi in range(5):
            payload=torch.load(shared/f'value_fold{fi}.pt',map_location=device,weights_only=False)
            model=V(n).to(device);model.load_state_dict(payload['model']);model.eval().requires_grad_(False);vals.append(model)
    else:
        folds,vals=train_value(n,train,valid,1042,args.value_steps,device,shared)
        (shared/'folds.json').write_text(json.dumps(folds,indent=2))
    fmap={x:i for i,f in enumerate(folds) for x in f};
    for stride,src in [('s10',train),('s2',rows)]:
      for kind in METHODS:
        f,s,a,t,y=(batch10(src,kind,vals,fmap) if stride=='s10' else batch2(src,kind,vals,fmap)); torch.manual_seed(args.seed+100+(0 if stride=='s10' else 10)+(0 if kind=='mc' else 1)); m=A(n).to(device);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4);log=[]
        for u in range(1,args.steps+1):
            ix=torch.randint(len(y),(256,),device=device); loss=F.mse_loss(m(f[ix],s[ix],a[ix],t[ix]),y[ix]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            if u in STEPS:
                torch.save({'model':m.state_dict(),'seed':args.seed,'method':kind,'stride':stride,'updates':u,'normalization':n},out/f'{kind}_{stride}_{u}.pt');log.append({'step':u,'loss':float(loss)})
        (out/f'{kind}_{stride}_curve.json').write_text(json.dumps(log,indent=2))
    (out/'folds.json').write_text(json.dumps(folds,indent=2))
def oracle(source,stage):
    plan=json.loads((source/'oracle12/anchor_plan.json').read_text())['anchors']; want=[a for a in plan if a['split']==stage]; entries=[]
    streams=range(701001,701009)
    for a in want:
      seed=a['scene_seed']; j=a['query_index']; z=np.load(source/'oracle12/place_dual_shoes/data'/f'{seed}_sft.npz'); f=z['query_features'][j].astype('f'); s=z['query_state'][j].astype('f'); tm=1-float(z['steps'][j])/float(z['limit']); pool=np.load(source/'oracle12'/str(seed)/'pool.npz')['chunks'].astype('f'); ret=[]; fail=[]
      for i in range(32):
        bs=[json.loads((source/'oracle12'/str(seed)/'branches'/str(st)/f'{i}.json').read_text()) for st in streams]; ret.append([b['discounted_return'] for b in bs]);fail.append([b['failure'] for b in bs])
      entries.append((str(seed),f,s,tm,pool,np.array(ret),np.array(fail)))
    return entries
def corr(x,y):
    if np.ptp(x)<1e-10 or np.ptp(y)<1e-10:return None
    return float(spearmanr(x,y).statistic)
def eval_one(args):
    device='cpu'; n,_,_,_=load_all(device); out=Path(args.output); entries=oracle(SRC,args.stage); result={}
    for method in METHODS:
      for stride in ('s10','s2'):
       for seed in SEEDS:
        for step in STEPS:
         ck=out/str(seed)/f'{method}_{stride}_{step}.pt';
         if not ck.exists():continue
         p=torch.load(ck,map_location=device,weights_only=False);m=A(n).eval();m.load_state_dict(p['model']); per=[]
         for name,f,s,tm,actions,ret,fail in entries:
          with torch.no_grad():
           ff=torch.from_numpy(np.repeat(f[None],32,0));ss=torch.from_numpy(np.repeat(s[None],32,0));aa=torch.from_numpy(actions);tt=torch.full((32,1),tm); score=m(ff,ss,aa,tt).numpy()
          qd=ret.mean(1);qf=fail.mean(1); per.append({'anchor':name,'spearman_qd':corr(score,qd),'spearman_qf':corr(score,qf),'failure_gain':float(qf[np.argmax(score)]-qf.mean()),'selected_qf':float(qf[np.argmax(score)]),'random_qf':float(qf.mean()),'scores':score.tolist()})
         result[f'{method}_{stride}_seed{seed}_step{step}']={'per_anchor':per,'mean_qf_gain':float(np.mean([x['failure_gain'] for x in per]))}
    (out/f'{args.stage}_evaluation.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate']);p.add_argument('--seed',type=int);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=10000);p.add_argument('--value-steps',type=int,default=5000);p.add_argument('--stage',default='development');a=p.parse_args(); main_train(a) if a.command=='train' else eval_one(a)
