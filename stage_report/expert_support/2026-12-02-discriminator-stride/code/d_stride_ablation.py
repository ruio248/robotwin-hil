import argparse,json,shutil
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
ROOT=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/failure_shoes_20261129/place_dual_shoes')
TRACE=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/sliding_window_q_learning_20261130/physical_trace')
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.net=nn.Sequential(nn.Linear(1550,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1))
 def forward(self,x): return self.net(x).flatten()
def main(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True); sp=json.loads((ROOT/'split.json').read_text()); payload=torch.load(ROOT/'models/d.pt',map_location='cpu',weights_only=False); norm=payload['normalization']; sm=torch.tensor(norm['state_mean']); ss=torch.tensor(norm['state_scale'])
 def rows(ids,stride):
  X=[];Y=[];E=[]
  for seed in ids:
   if stride==10:
    z=np.load(ROOT/'data'/f'{seed}_sft.npz'); f=z['query_features'][:-1];s=z['query_state'][:-1]
   else:
    z=np.load(TRACE/f'{seed}_full.npz'); ix=np.arange(0,len(z['features'])-1,2); f=z['features'][ix];s=z['state'][ix]
   X.append(np.concatenate([f,(s-sm.numpy())/ss.numpy()],1));Y.extend([int(not bool(np.load(ROOT/'data'/f'{seed}_sft.npz')['success']))]*len(f));E.extend([seed]*len(f))
  return torch.tensor(np.concatenate(X)).float(),torch.tensor(Y).float(),E
 def metrics(m,X,y):
  with torch.no_grad(): z=m(X.to(a.device)).cpu()
  return {'bce':float(F.binary_cross_entropy_with_logits(z,y)),'auc':float(roc_auc_score(y,z)),'score_mean':float(torch.sigmoid(z).mean())}
 for stride in (10,2):
  X,y,e=rows(sp['train'],stride); V,Vy,ve=rows(sp['validation'],10)
  torch.manual_seed(a.seed)
  m=Net().to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4); curve=[]; best=1e9; selected=None
  classes={label: sorted(set(e[i] for i in range(len(e)) if int(y[i])==label)) for label in (0,1)}
  episode_rows={seed:torch.tensor([i for i,episode in enumerate(e) if episode==seed]) for seed in sp['train']}
  generator=torch.Generator().manual_seed(a.seed)
  for step in range(1,10001):
   selected_episodes=[]
   for label in (0,1):
    episode_ids=torch.randint(len(classes[label]),(128,),generator=generator)
    selected_episodes.extend(classes[label][index] for index in episode_ids.tolist())
   ix=torch.stack([episode_rows[seed][torch.randint(len(episode_rows[seed]),(1,),generator=generator)] for seed in selected_episodes]).flatten()
   loss=F.binary_cross_entropy_with_logits(m(X[ix].to(a.device)),y[ix].to(a.device));opt.zero_grad();loss.backward();opt.step()
   if step in (50,100,200,500,1000,3000,5000,10000):
    tr=metrics(m,X,y);va=metrics(m,V,Vy);curve.append({'step':step,'train':tr,'validation':va});torch.save({'step':step,'model':m.state_dict(),'normalization':norm},out/f'd_stride{stride}_{step}.pt')
    if va['bce']<best:best=va['bce'];selected=step;shutil.copyfile(out/f'd_stride{stride}_{step}.pt',out/f'd_stride{stride}.pt')
  (out/f'd_stride{stride}_metrics.json').write_text(json.dumps({'selected':selected,'curve':curve,'train_rows':len(y),'validation_rows':len(V)},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=1042);p.add_argument('--device',default='cuda');main(p.parse_args())
