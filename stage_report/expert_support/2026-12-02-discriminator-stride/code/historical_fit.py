from common import *
import numpy as np
import torch
import train_occupancy as td
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.special import expit

task=TASKS[0]
folder=OUT/task
td.ROOT=folder/'models'
td.ROOT.mkdir(exist_ok=True)
torch.set_num_threads(4)
rows={}
for r in read(folder/'screened.json')['episodes']:
    seed=r['scene_seed']
    with np.load(folder/'data'/f'{seed}_sft.npz') as z:
        steps=z['steps']; l=int(z['limit']); n=len(steps)-1
        assert steps[0]==0 and l==600 and z['actions'].shape==(n,10,14)
        assert len(z['query_features'])==len(z['query_state'])==len(z['rgb'])==len(z['geometry'])==n+1
        assert np.all(np.diff(steps)[:-1]==10) and 0<np.diff(steps)[-1]<=10
        assert z['success'] or steps[-1]==l
        rows[seed]=dict(features=z['query_features'],state=z['query_state'],actions=z['actions'],time=(1-steps[:,None]/l).astype('f'),failure=int(not z['success']),geom=z['geometry'],step=steps)
seeds=list(rows)
tr,va=train_test_split(seeds,test_size=10,random_state=42,stratify=[rows[s]['failure'] for s in seeds])
ev=[r['scene_seed'] for r in read(folder/'scenes.json')['evaluation']]
assert len(set(tr+va+ev))==100
write(folder/'split.json',dict(train=tr,validation=va,evaluation=ev))
norm={}
for key,array in [('state',np.concatenate([rows[s]['state'][:-1] for s in tr])),('action',np.concatenate([rows[s]['actions'].reshape(-1,14) for s in tr]))]:
    norm[key+'_mean']=torch.tensor(array.mean(0)).float()
    norm[key+'_scale']=torch.tensor(array.std(0).clip(.05)).float()
def pack(ids,kind):
    vectors=[]; ys=[]; ws=[]; offsets={};offset=0
    for s in ids:
        r=rows[s]; y=r['failure'];n=len(r['actions'])
        state=td.state_input(td.tensor(r['features'][:-1]),td.tensor(r['state'][:-1]),norm)
        tm=td.tensor(r['time'][:-1])
        vectors.append({'state':state,'state_time':torch.cat([state,tm],1),'time_only':tm}[kind])
        offsets[s]=slice(offset,offset+n);offset+=n
        ys.extend([y]*n)
        ws.extend([.5/(sum(rows[k]['failure']==y for k in ids)*n)]*n)
    return torch.cat(vectors),np.array(ys),np.array(ws),offsets
def measures(z,y,w):
    pred=expit(z)
    return dict(auc=float(roc_auc_score(y,z,sample_weight=w)),bce=float(np.average(np.logaddexp(0,np.where(y==1,-z,z)),weights=w)),success_mean=float(np.average(pred[y==0],weights=w[y==0])),failure_mean=float(np.average(pred[y==1],weights=w[y==1])),saturation=float(np.average((pred<.01)|(pred>.99),weights=w)))
def metrics(model,data):
    x,y,w,parts=data
    with torch.no_grad():z=model(x).flatten().cpu().numpy()
    result=measures(z,y,w)
    for name,window in [('initial',1),('first5',5)]:
        vals=[z[p][:window] for p in parts.values()]
        yy=np.concatenate([np.repeat(rows[s]['failure'],len(v)) for s,v in zip(parts,vals)])
        ww=np.concatenate([np.full(len(v),1/len(v)) for v in vals])
        result[name+'_auc']=float(roc_auc_score(yy,np.concatenate(vals),sample_weight=ww))
    return result,z
allreports={}
for kind in ['state','state_time','time_only']:
    td.base.seed_all(1042)
    train=pack(tr,kind);valid=pack(va,kind)
    x,y,w,_=train
    ids=[td.tensor(np.flatnonzero(y==v)).long() for v in (0,1)]
    prob=[td.tensor(w[ix.cpu().numpy()]) for ix in ids]
    model=td.mlp(x.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    labs=td.tensor([0]*128+[1]*128)
    best=float('inf');curve=[]
    for step in range(1,10001):
        idx=torch.cat([ix[torch.multinomial(pr,128,replacement=True)] for ix,pr in zip(ids,prob)])
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x[idx]).flatten(),labs)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step not in (100,500,1000,5000,10000):continue
        mt,_=metrics(model,train);mv,z=metrics(model,valid)
        curve.append(dict(step=step,train=mt,validation=mv))
        file=td.ROOT/f'{kind}_{step}.pt'
        torch.save(dict(step=step,model=model.state_dict(),normalization=norm),file)
        if mv['bce']<best:
            best=mv['bce'];selected=step
            import shutil
            shutil.copyfile(file,td.ROOT/('d.pt' if kind=='state' else kind+'.pt'))
    model.load_state_dict(torch.load(td.ROOT/f'{kind}_{selected}.pt',weights_only=False)['model'])
    scores={}
    for data in (train,valid):
        _,zs=metrics(model,data)
        for s,p in data[3].items():
            r=rows[s]; z=zs[p];g=r['geom'][:-1];height=g[:,:2,2]-g[0,:2,2]
            phase=np.where(np.max(height,axis=1)<.04,'near_initial_height',np.where(np.min(height,axis=1)>.04,'both_raised','one_raised'))
            scores[s]=dict(step=r['step'][:-1].tolist(),failure=r['failure'],score=expit(z).tolist(),height_phase=phase.tolist())
    write(td.ROOT/f'{kind}_scores.json',scores)
    allreports[kind]=dict(selected=selected,curve=curve)
write(td.ROOT/'d_metrics.json',allreports)
d=td.mlp(1550).cuda().eval()
d.load_state_dict(torch.load(td.ROOT/'d.pt',weights_only=False)['model'])
@torch.no_grad()
def rewards(model,row,norm):
    return model(td.state_input(td.tensor(row['features']),td.tensor(row['state']),norm)).flatten().sigmoid().cpu().numpy()
td.rewards=rewards
batch=[td.transition_batch([rows[s] for s in split],d,norm) for split in (tr,va)]
td.base.seed_all(1042)
curve=td.train_value(*batch,norm,True)
write(td.ROOT/'training.json',dict(q_curve=curve,encoder_sha256=digest(SPECS[task]['encoder']),gamma=.9,transitions=[len(b['reward']) for b in batch],d_sha256=digest(td.ROOT/'d.pt'),q_sha256=digest(td.ROOT/'q.pt'),checkpoint=str(SPECS[task]['checkpoint']),split_sha256=digest(folder/'split.json')))
