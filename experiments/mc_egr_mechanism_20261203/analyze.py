"""Score immutable Oracle branches, expert holdout and fixed-gradient diagnostics."""
import itertools
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from .common import GRID,MODELS,OLD,REPORT,ROOT,SEEDS,SOURCE,STEPS,data,save,sha,tag
from .train import gradient_diagnostic,subset,tensors
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ
from experiments.active_enhanced_sampling_20261203.geometry_training import score_candidate_sets
from experiments.active_enhanced_sampling_20261203.train_supervised_egr import supervised_metrics
sys.path.insert(0,str(SOURCE/'stage_report/expert_support/2026-12-02-data-filtering-q/code'))
from oracle_metrics import correlation,macro,score_anchor

def registry():
    entries=data(REPORT/'HISTORICAL_CHECKPOINTS.json')
    for e in entries:
        e['method']={'historical':'historical_5k','historical_negative':'negative_0.1','matched_mc':'matched_mc'}[e['kind']]
        e['direction']='negative' if e['kind']=='historical_negative' else 'none'
        e['weight']=.1 if e['kind']=='historical_negative' else 0.
    for path in sorted(MODELS.glob('*/*/complete.json')):
        done=data(path)
        for step in STEPS:
            p=path.parent/f'checkpoint_{step}.pt'
            entries.append(dict(method=path.parents[1].name,kind='new',path=str(p),sha256=sha(p),step=step,seed=done['seed'],weight=done['weight'],direction=done['direction']))
    return entries

def selection(q, labels):
    order=np.argsort(-q,kind='stable')
    low=np.argsort(q,kind='stable')
    result={}
    for k in (1,4,8):
        for side,rank in [('top',order),('bottom',low)]:
            f=float(labels[rank[:k]].mean())
            result[f'{side}{k}_rate']=f
            result[f'{side}{k}_gain']=f-float(labels.mean())
    result.update({f'quartile{i+1}':float(labels[g].mean()) for i,g in enumerate(np.array_split(order[::-1],4))})
    result['max_minus_min']=float(labels[order[0]]-labels[low[0]])
    return result

def oracle(model,inputs,scale):
    f=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
    rows=[]; raw={}
    for anchor,arr in inputs:
        a=f(arr['chunks']).requires_grad_()
        q=model(f(arr['features']).reshape(1,-1).expand(32,-1), f(arr['state']).reshape(1,-1).expand(32,-1),a,
                f(arr['time']).reshape(1,1).expand(32,1))
        grad=torch.autograd.grad(q.sum(),a)[0].flatten(1).norm(dim=1)
        q=q.detach().cpu().numpy()
        assert np.isfinite(q).all()
        ret,fail=arr['returns'],arr['failures']
        row=score_anchor(q,ret,fail)
        row.update(selection(q,fail.mean(1)))
        row.update({f'half{idx}_{k}':v for idx,ids in enumerate((slice(0,4),slice(4,8)),1)
                    for k,v in selection(q,fail[:,ids].mean(1)).items()})
        for first,second,suffix in [(slice(0,4),slice(4,8),'12'),(slice(4,8),slice(0,4),'21')]:
            for criterion,scores in [('QD',ret),('QF',fail)]:
                for target,outcomes in [('QD',ret),('QF',fail)]:
                    cross=selection(scores[:,first].mean(1),outcomes[:,second].mean(1))
                    row.update({f'cross{suffix}_{criterion}_{target}_{k}':cross[k] for k in ('top1_gain','top4_gain','top8_gain','max_minus_min')})
        d_action=pdist(((arr['chunks']-model.action_mean.cpu().numpy())/model.action_scale.cpu().numpy()).reshape(32,-1))
        row.update(scene_seed=anchor['scene_seed'],split=anchor['split'],planned_phase=anchor['planned_phase'],
                   q_std=float(q.std()),q_variance=float(q.var()),spread_fixed_scale=float(np.ptp(q)/scale),
                   action_gradient_norm=float(grad.mean()),action_distance_abs_q_difference=correlation(d_action,pdist(q[:,None]),'spearman'))
        rows.append(row);raw[str(anchor['scene_seed'])]=q.tolist()
    return rows,raw

def geometry(model,val,ids,margin,direction):
    with torch.no_grad():
        q=torch.cat([score_candidate_sets(model,val['features'][i:i+16],val['state'][i:i+16],val['actions'][i:i+16],val['remaining_time'][i:i+16]) for i in range(0,len(ids),16)]).cpu().numpy()
    d=val['distances'].cpu().numpy()
    rows=[]
    for ep in np.unique(ids):
        indexes=np.flatnonzero(ids==ep)
        for t,i in enumerate(indexes):
            valid=(d[i,:,None]-d[i,None,:])>margin
            gap=q[i,:,None]-q[i,None,:]
            accuracy=float(((gap[valid]>0).sum()+.5*(gap[valid]==0).sum())/valid.sum()) if valid.any() else None
            rows.append(dict(episode=str(ep),query=t,stage=('early','middle','late')[min(2,3*t//len(indexes))],rho=correlation(q[i],d[i],'spearman'),
                expert_ascending_rank=float(rankdata(q[i])[0]),raw_far_higher_accuracy=accuracy,
                direction_accuracy=(None if accuracy is None or direction=='none' else 1-accuracy if direction=='negative' else accuracy)))
    return rows

def aggregate(groups):
    result=[]
    for (method,step,split),items in sorted(groups.items()):
        keys=items[0]['metrics']
        cells={}
        for k in keys:
            v=[item['metrics'][k] for item in items if item['metrics'][k] is not None]
            cells[k]=dict(mean=float(np.mean(v)) if v else None,std=float(np.std(v,ddof=1)) if len(v)>1 else None,defined_seeds=len(v))
        result.append(dict(method=method,step=step,split=split,seeds=[i['seed'] for i in items],metrics=cells))
    return result

def run():
    torch.set_num_threads(3)
    start=time.time()
    config=data(REPORT/'CONFIG_MANIFEST.json'); reg=registry()
    assert len([e for e in reg if e['kind']=='new'])>=84
    save(REPORT/'CHECKPOINT_MANIFEST.json',reg)
    with np.load(ROOT/'validation_tensors.npz') as z: ids=z['geo_episode_ids']
    train,gtrain=tensors('train'); val,gval=tensors('validation')
    scale=float(train['mc_return'].std(unbiased=False))
    fixed=config['fixed_diagnostic_batches']['train']
    mc=subset(train,fixed['executed']); geo=subset(gtrain,fixed['geometry'])
    inputs=[]
    for a in data(REPORT/'ORACLE_INPUTS.json'):
        assert sha(a['file'])==a['sha256']
        with np.load(a['file']) as z: inputs.append((a,dict(z)))
    groups=defaultdict(list); curves=[]; geos=[]; parity=[]
    for i,e in enumerate(reg):
        folder=REPORT/'scores'/e['method']/str(e['seed'])
        file=folder/f"{e['step']}.json"
        if not file.is_file():
            assert sha(e['path'])==e['sha256']
            ck=torch.load(e['path'],map_location='cpu',weights_only=False)
            model=FailureQ(ck['normalization']).cuda().eval()
            model.load_state_dict(ck['model'])
            rows,scores=oracle(model,inputs,scale)
            curve=dict(train=supervised_metrics(model,train,'mc_egr'),validation=supervised_metrics(model,val,'mc_egr'))
            curve['gap_rmse']=curve['validation']['mc_rmse']-curve['train']['mc_rmse']
            if e['weight']>0:
                curve['gradient']=gradient_diagnostic(model,mc,geo,config['delta'],e['direction'],e['weight'])
            held=geometry(model,gval,ids,config['delta'],e['direction'])
            save(file,dict(checkpoint_hash=e['sha256'],candidates=scores,anchors=rows,curve=curve,expert_holdout=held))
        result=data(file);assert result['checkpoint_hash']==e['sha256']
        ident={k:e[k] for k in ('method','seed','step','weight','direction')}
        curves.append(dict(**ident,**result['curve']))
        bystage={}
        for stage in ('all','early','middle','late'):
            per_ep=[]
            for ep in sorted(set(ids)):
                subset_rows=[r for r in result['expert_holdout'] if r['episode']==ep and (stage=='all' or r['stage']==stage)]
                per_ep.append(macro(subset_rows,['rho','expert_ascending_rank','raw_far_higher_accuracy','direction_accuracy']))
            bystage[stage]=macro(per_ep,['rho','expert_ascending_rank','raw_far_higher_accuracy','direction_accuracy'])
        geos.append(dict(**ident,stages=bystage))
        for split in ('development','final'):
            rows=[a for a in result['anchors'] if a['split']==split]
            keys=[k for k in rows[0] if k not in ('scene_seed','split','planned_phase','qf_constant','max_index','min_index','reliable_pairs')]
            groups[e['method'],e['step'],split].append(dict(seed=e['seed'],metrics=macro(rows,keys)))
        if e['step']==10000 and e['kind'] in ('historical_negative','matched_mc'):
            reference='mc_egr' if e['kind']=='historical_negative' else 'mc_control'
            for split in ('development','final'):
                previous=data(OLD/'phase5/oracle'/reference/str(e['seed'])/f'{split}.json')
                for row in previous['anchors']:
                    pred=np.asarray(result['candidates'][str(row['scene_seed'])])
                    error=float(np.max(np.abs(pred-np.asarray(row['score_logits']))))
                    parity.append(dict(**ident,split=split,anchor=row['scene_seed'],max_abs=error,
                        max_agrees=bool(pred.argmax()==np.argmax(row['score_logits'])),min_agrees=bool(pred.argmin()==np.argmin(row['score_logits']))))
        
        save(ROOT/'analysis_progress.json',dict(scored=i+1,total=len(reg),updated_unix=time.time()))
    save(REPORT/'HISTORICAL_SCORE_PARITY.json',parity)
    save(REPORT/'ORACLE_SUMMARY.json',aggregate(groups))
    save(REPORT/'FIT_AND_GRADIENTS.json',curves)
    save(REPORT/'GEOMETRY_SUMMARY.json',geos)
    save(REPORT/'ANALYSIS_COST.json',dict(seconds=time.time()-start,fixed_normalization_mc_return_sd=scale,scored=len(reg),new_continuations=0))
    print('Scored all checkpoints, anchor pools and held-out expert episodes.',flush=True)

if __name__=='__main__':
    run()
