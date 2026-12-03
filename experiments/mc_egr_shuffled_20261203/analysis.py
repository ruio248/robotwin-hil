"""Evaluate registered checkpoints, fixed-half Oracle choices and paired differences."""
from collections import defaultdict
import itertools
from pathlib import Path
import time
import numpy as np
import torch
from scipy.stats import rankdata

from .design import *
from experiments.mc_egr_mechanism_20261203.train import tensors,subset,gradient_diagnostic
from experiments.mc_egr_mechanism_20261203.analyze import oracle,aggregate,correlation,macro
from experiments.active_enhanced_sampling_20261203.geometry_training import score_candidate_sets
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ

SPLITS=('development','final')
MAIN=('qd_spearman','qf_spearman','top1_gain','max_minus_min')
TOP=tuple(f'{s}{k}_gain' for s in ('top','bottom') for k in (1,4,8))
HK=('top1_gain','top4_gain','top8_gain','max_minus_min','qd_spearman','qf_spearman')
HALVES=tuple(f'half{i}_{k}' for i in (1,2) for k in HK)
SENS=('q_std','learned_q_range','spread_fixed_scale','q_variance','action_gradient_norm','action_r2',*(f'quartile{i}' for i in range(1,5)))
METRICS=tuple(dict.fromkeys((*MAIN,*TOP,*HALVES,*SENS)))
PAIR_METRICS=tuple(dict.fromkeys((*MAIN,*TOP,*HALVES)))
def avg(vals):
    x=[v for v in vals if v is not None]
    return float(np.mean(x)) if x else None

def difference(a,b):
    return float(a-b) if a is not None and b is not None else None

def registry():
    controls=[e for e in data(PRIOR/'CHECKPOINT_MANIFEST.json') if e['method'] in CONTROLS]
    for e in controls:e['label_scheme']='true' if e['weight'] else 'none'
    new=[]
    for kind,direction,seed in itertools.product(KINDS,DIRECTIONS,SEEDS):
        path=ROOT/kind/'training'/f'{direction}_0.1'/str(seed)
        done=data(path/'complete.json')
        assert done['step']==10000 and done['permutation_sha256']==sha(permfile(kind,seed))
        for step in STEPS:
            p=path/f'checkpoint_{step}.pt'
            h=sha(p);assert step!=10000 or h==done['sha256']
            new.append(dict(method=f'{kind}_{direction}',label_scheme=kind,direction=direction,seed=seed,step=step,
                            weight=.1,path=str(p),sha256=h,permutation_sha256=done['permutation_sha256']))
    return controls+new

def calibration(model,batch,cuts):
    with torch.inference_mode():
        prediction=model(batch['features'],batch['state'],batch['actions'],batch['remaining_time'][:,None]).cpu().numpy().astype(float)
    target=batch['mc_return'].cpu().numpy().astype(float)
    groups=np.searchsorted(cuts,prediction)
    bins=[]
    for i in range(len(cuts)+1):
        sel=groups==i
        bins.append(dict(n=int(sel.sum()),pred=avg(prediction[sel]),target=avg(target[sel])))
    gap=prediction-target
    slope,intercept=np.polyfit(prediction,target,1)
    return dict(rmse=float(np.sqrt(np.mean(gap**2))),mse=float(np.mean(gap**2)),bias=float(np.mean(gap)),slope=float(slope),intercept=float(intercept),
                weighted_bin_absolute_error=float(sum(b['n']*abs(b['pred']-b['target']) for b in bins if b['n'])/len(target)),bins=bins)

def held_geometry(model,val,ids,margin,direction):
    with torch.inference_mode():
        q=torch.cat([score_candidate_sets(model,val['features'][i:i+16],val['state'][i:i+16],val['actions'][i:i+16],val['remaining_time'][i:i+16]) for i in range(0,len(ids),16)]).cpu().numpy()
    d=val['distances'].cpu().numpy()
    assert q.shape==d.shape==(436,33)
    vd=d[:,:,None]-d[:,None,:]>margin
    qdiff=q[:,:,None]-q[:,None,:]
    hits=(qdiff>0)+.5*(qdiff==0)
    near=(~np.eye(33,dtype=bool)); expert=np.arange(33)==0
    masks={'all':near,'expert_vs_candidates':expert[:,None]^expert[None,:],'candidates_only':(~expert[:,None])&(~expert[None,:])&near}
    ranks=rankdata(q,axis=1)[:,0]
    corr=[correlation(x,y,'spearman') for x,y in zip(q,d)]
    ep_rows=[]
    for ep in np.unique(ids):
        take=ids==ep
        item=dict(episode=str(ep),rho=avg([v for v,yes in zip(corr,take) if yes]),expert_rank=float(ranks[take].mean()))
        for k,mask in masks.items():
            valid=vd[take]&mask
            counts=valid.sum((1,2));hit=(hits[take]*valid).sum((1,2))
            raw=avg(hit[counts>0]/counts[counts>0]);item['raw_'+k]=raw
            item['aligned_'+k]=None if (raw is None or direction=='none') else raw if direction=='positive' else 1-raw
            item[k+'_valid_pairs']=int(counts.sum())
        ep_rows.append(item)
    metrics={k:avg([r[k] for r in ep_rows]) for k in ep_rows[0] if k!='episode' and not k.endswith('_pairs')}
    return dict(summary=metrics,episodes=ep_rows)

def comparisons():
    for direction in DIRECTIONS:
        a=f'{direction}_0.1'; b='full_'+direction; c='preserved_'+direction
        for x,y in [(a,'matched_mc'),(b,'matched_mc'),(a,b),(a,c),(c,b),(c,'matched_mc')]:yield x,y

def compute_pairs(primary,anchors):
    paired={}; indexed={(m,z,s):r for (m,z),rows in primary.items() for r in rows for s in [r['scene_seed']]}
    for a,b in comparisons():
        panel={}
        for sp in SPLITS:
            scenes=[x['scene_seed'] for x in anchors if x['split']==sp]
            rows=[]
            for z,s in itertools.product(SEEDS,scenes):
                x,y=indexed[a,z,s],indexed[b,z,s]
                rows.append(dict(seed=z,scene=s,delta={k:difference(x[k],y[k]) for k in PAIR_METRICS}))
            def means(sel):
                per_seed=[{k:avg([x['delta'][k] for x in sel if x['seed']==z]) for k in PAIR_METRICS} for z in SEEDS]
                return {k:avg([r[k] for r in per_seed]) for k in PAIR_METRICS}
            panel[sp]=dict(pairs=rows,mean=means(rows),
                per_seed={str(z):means([r for r in rows if r['seed']==z]) for z in SEEDS},
                per_anchor={str(s):means([r for r in rows if r['scene']==s]) for s in scenes},
                leave_one_out={str(s):means([r for r in rows if r['scene']!=s]) for s in scenes})
        paired[a+'__'+b]=panel
    return paired

def analyze():
    start=time.time();torch.set_num_threads(4)
    reg=registry(); assert len(reg)==85
    save(REPORT/'CHECKPOINT_MANIFEST.json',reg)
    mc,geo=tensors('train'); val,gval=tensors('validation')
    with np.load(ORIGINAL/'validation_tensors.npz') as z:ids=z['geo_episode_ids']
    cfg=data(PRIOR/'CONFIG_MANIFEST.json');margin=cfg['delta']
    fixed=cfg['fixed_diagnostic_batches']['train']
    fixed_mc=subset(mc,fixed['executed']);true_g=subset(geo,fixed['geometry'])
    cuts=np.quantile(mc['mc_return'].cpu().numpy(),np.arange(.1,1,.1)).astype(float)
    scale=float(mc['mc_return'].std(unbiased=False)); anchors=data(PRIOR/'ORACLE_INPUTS.json')
    inputs=[]
    for a in anchors:
        assert sha(a['file'])==a['sha256']
        with np.load(a['file']) as z:inputs.append((a,dict(z)))
    save(REPORT/'ORACLE_LABELS.json',[dict(scene=a['scene_seed'],split=a['split'],input_sha256=a['sha256'],returns=z['returns'].tolist(),failures=z['failures'].tolist()) for a,z in inputs])
    primary={}; fits=[]; groups=defaultdict(list); parity=[]; rng_checks=[]
    for e in reg:
        m,z,st=e['method'],e['seed'],e['step']
        out=REPORT/'scores'/m/str(z)/f'{st}.json'
        if not out.exists():
            assert sha(e['path'])==e['sha256']
            ck=torch.load(e['path'],map_location='cpu',weights_only=False)
            model=FailureQ(ck['normalization']).cuda().eval();model.load_state_dict(ck['model'])
            rows,scores=oracle(model,inputs,scale)
            for row,(_,arr) in zip(rows,inputs):
                q=scores[str(row['scene_seed'])]
                for i,idx in enumerate((slice(0,4),slice(4,8)),1):
                    for metric,target in [('qd_spearman','returns'),('qf_spearman','failures')]:
                        row[f'half{i}_{metric}']=correlation(q,arr[target][:,idx].mean(1),'spearman')
            train_fit=calibration(model,mc,cuts); val_fit=calibration(model,val,cuts)
            fit=dict(train=train_fit,validation=val_fit,gap_rmse=val_fit['rmse']-train_fit['rmse'])
            if e['weight']:
                assigned=dict(true_g)
                if e['label_scheme'] in KINDS:
                    p=np.load(permfile(e['label_scheme'],z))[fixed['geometry']]
                    assigned['distances']=torch.gather(true_g['distances'],1,torch.as_tensor(p,dtype=torch.long,device='cuda'))
                fit['gradient_assigned']=gradient_diagnostic(model,fixed_mc,assigned,margin,e['direction'],e['weight'])
                fit['gradient_true']=fit['gradient_assigned'] if e['label_scheme']=='true' else gradient_diagnostic(model,fixed_mc,true_g,margin,e['direction'],e['weight'])
            held=held_geometry(model,gval,ids,margin,e['direction'])
            save(out,dict(checkpoint_sha256=e['sha256'],candidates=scores,anchors=rows,fit=fit,true_geometry=held))
        saved=data(out); assert saved['checkpoint_sha256']==e['sha256']
        fits.append(dict(method=m,seed=z,step=st,**saved['fit'],true_geometry=saved['true_geometry']['summary']))
        if e['label_scheme'] in KINDS:
            trained=torch.load(e['path'],map_location='cpu',weights_only=False)
            ctrl=next(v for v in reg if v['method']==e['direction']+'_0.1' and v['seed']==z and v['step']==st)
            orig=torch.load(ctrl['path'],map_location='cpu',weights_only=False)
            assert all(torch.equal(trained[k],orig[k]) for k in ('rng_cpu','rng_cuda'))
            diagnostic=trained['curve'][-1]['gradient']
            error=max(abs(diagnostic[k]-saved['fit']['gradient_assigned'][k]) for k in diagnostic if diagnostic[k] is not None)
            assert error < 1e-3, (m,z,st,error)
            rng_checks.append(dict(method=m,seed=z,step=st,reference_sha256=ctrl['sha256'],cpu_rng_equal=True,cuda_rng_equal=True,
                                   max_abs_fixed_gradient_diagnostic_replay_error=error))
        if st!=PRIMARY(m):continue
        primary[m,z]=saved['anchors']
        if m in CONTROLS:
            old=data(PRIOR/'scores'/m/str(z)/f'{st}.json')['candidates']
            max_error=max(float(np.max(np.abs(np.array(q)-old[k]))) for k,q in saved['candidates'].items())
            same=all(np.argmax(q)==np.argmax(old[k]) and np.argmin(q)==np.argmin(old[k]) for k,q in saved['candidates'].items())
            assert max_error<1e-4 and same
            parity.append(dict(method=m,seed=z,max_abs=max_error,all_extrema_agree=same))
        for sp in SPLITS:
            rows=[r for r in saved['anchors'] if r['split']==sp]
            groups[m,st,sp].append(dict(seed=z,metrics=macro(rows,METRICS)))
    save(REPORT/'FIT_AND_GRADIENTS.json',dict(fixed_prediction_bin_cutpoints=cuts.tolist(),fixed_return_sd=scale,checkpoints=fits))
    save(REPORT/'ORACLE_SUMMARY.json',aggregate(groups))
    save(REPORT/'PER_SEED.json',[dict(method=m,split=sp,step=st,**x) for (m,st,sp),items in groups.items() for x in items])
    save(REPORT/'PAIRED.json',compute_pairs(primary,anchors))
    lock=data(REPORT/'SHUFFLE_MANIFEST.json')
    for split in ('train','validation'):
        with np.load(ORIGINAL/f'{split}_tensors.npz') as frozen:
            assert all(array_sha(frozen[k])==v for k,v in lock['split_array_sha256'][split].items())
    save(REPORT/'ANALYSIS_AUDIT.json',dict(prior_control_parity=parity,training_rng_and_gradient_replay=rng_checks,all_source_tensors_unchanged=True,unique_anchors=12,unique_fixed_continuations=3072,checkpoints=len(reg),primary_models=len(primary),seconds=time.time()-start))
    print('Verified all checkpoint scores, fixed selections, paired and leave-one-anchor-out analyses.',flush=True)

if __name__=='__main__':analyze()
