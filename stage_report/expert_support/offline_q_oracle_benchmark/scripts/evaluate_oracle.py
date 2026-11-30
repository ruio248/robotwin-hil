"""Score fixed Q checkpoints against independent K32 branch continuations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from train_offline_q import Q


ROOT = Path(__file__).resolve().parent
ORACLE = ROOT/'oracle12'
OLD = ROOT.parent/'failure_shoes_20261129'/'place_dual_shoes'/'models'
STEPS = (1000,3000,5000,10000)
SEEDS = (1042,2042,3042)
METHODS = ('sarsa','mc','td5','iql')
STREAMS = tuple(range(701001,701009))


def load_anchor(anchor):
    seed,j = anchor['scene_seed'],anchor['query_index']
    with np.load(ORACLE/'place_dual_shoes'/'data'/f'{seed}_sft.npz') as z:
        feat = z['query_features'][j].astype('f')
        state = z['query_state'][j].astype('f')
        remaining = 1-float(z['steps'][j])/float(z['limit'])
    with np.load(ORACLE/str(seed)/'pool.npz') as z:
        chunks = z['chunks'].astype('f')
        assert np.array_equal(z['anchor_state'],state)
        prefix_hash = str(z['prefix_hash'])
        step_limit = int(z['step_limit'])
    assert chunks.shape == (32,10,14)
    rows = [[json.loads((ORACLE/str(seed)/'branches'/str(stream)/f'{i}.json').read_text())
             for stream in STREAMS] for i in range(32)]
    returns = np.array([[r['discounted_return'] for r in batch] for batch in rows], dtype=float)
    failures = np.array([[r['failure'] for r in batch] for batch in rows], dtype=float)
    assert returns.shape == failures.shape == (32,8)
    for i,batch in enumerate(rows):
        for stream,r in zip(STREAMS,batch):
            assert r['scene_seed']==seed and r['anchor_query']==j
            assert r['candidate']==i and r['continuation_seed']==stream
            assert r['split']==anchor['split']
            assert r['planned_phase']==anchor['planned_phase']
            assert r['prefix_hash']==prefix_hash
            assert r['remaining_step_budget']==step_limit-10*j
            assert 10*j < r['final_step'] <= step_limit
            assert len(r['rewards'])==(r['final_step']-10*j+9)//10
            assert bool(r['success']) != bool(r['failure'])
            assert all(0 <= reward <= 1 for reward in r['rewards'])
            assert np.isfinite(r['discounted_return']) and all(np.isfinite(r['rewards']))
            assert abs(r['discounted_return']-np.dot(r['rewards'],.9**np.arange(len(r['rewards']))))<1e-5
            assert max(r['restoration'].values()) <= 1e-6
    return dict(anchor=anchor,features=feat,state=state,time=remaining,chunks=chunks,
                returns=returns,failures=failures)


def rank(x,y):
    if np.ptp(x)<=1e-10 or np.ptp(y)<=1e-10:
        return None
    out=float(spearmanr(x,y).statistic)
    return out if np.isfinite(out) else None


def linear_correlation(x,y):
    if np.ptp(x)<=1e-10 or np.ptp(y)<=1e-10:
        return None
    out=float(np.corrcoef(x,y)[0,1])
    return out if np.isfinite(out) else None


def pairwise(q,oracle,returns):
    correct, total, reliable_correct, reliable_total, predicted_ties = 0.,0,0.,0,0
    for i in range(32):
        for j in range(i+1,32):
            delta = oracle[i]-oracle[j]
            if abs(delta)<=1e-9:
                continue
            predicted_delta=q[i]-q[j]
            if abs(predicted_delta)<=1e-9:
                hit=.5
                predicted_ties+=1
            else:
                hit=float(predicted_delta*delta>0)
            total += 1; correct += hit
            paired = returns[i]-returns[j]
            se = float(paired.std(ddof=1)/np.sqrt(len(paired)))
            if abs(delta)>2*se:
                reliable_total += 1; reliable_correct += hit
    return dict(all_accuracy=correct/total if total else None,all_pairs=total,
                reliable_accuracy=reliable_correct/reliable_total if reliable_total else None,
                reliable_pairs=reliable_total,reliable_fraction=reliable_total/496,
                predicted_ties=predicted_ties)


def oracle_reliability(item):
    returns,failures=item['returns'],item['failures']
    a,b=returns[:,:4].mean(1),returns[:,4:].mean(1)
    af,bf=failures[:,:4].mean(1),failures[:,4:].mean(1)
    picked=int(np.argmax(a))
    return dict(return_halves_spearman=rank(a,b),failure_halves_spearman=rank(af,bf),
                return_failure_spearman=rank(returns.mean(1),failures.mean(1)),
                return_failure_pearson=linear_correlation(returns.mean(1),failures.mean(1)),
                return_failure_cross_spearman=rank(a,bf),
                return_failure_cross_pearson=linear_correlation(a,bf),
                return_failure_reverse_cross_spearman=rank(b,af),
                return_failure_reverse_cross_pearson=linear_correlation(b,af),
                first_half_best_index=picked,
                first_half_best_second_half_gain=float(b[picked]-b.mean()),
                return_variance_mean=float(returns.var(1,ddof=1).mean()),
                return_se_mean=float((returns.std(1,ddof=1)/np.sqrt(8)).mean()),
                failure_rate_saturated=bool(np.ptp(failures.mean(1))<=1e-10))


def model_scores(path,items):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    model=Q(payload['normalization']).eval()
    model.load_state_dict(payload['model'])
    scores=[]
    with torch.inference_mode():
        for item in items:
            f=torch.from_numpy(item['features']).repeat(32,1)
            s=torch.from_numpy(item['state']).repeat(32,1)
            a=torch.from_numpy(item['chunks'])
            t=torch.full((32,1),item['time'],dtype=torch.float32)
            scores.append(model(f,s,a,t).cpu().numpy().astype(float))
    return scores


def evaluate_model(scores,items):
    details=[]
    for q,item in zip(scores,items):
        r=item['returns']; oracle=r.mean(1)
        centered_q=q-q.mean(); centered_oracle=oracle-oracle.mean()
        mean_error=float((q.mean()-oracle.mean())**2)
        rel=float(np.mean((centered_q-centered_oracle)**2))
        chosen=int(np.argmax(q))
        first_best=int(np.argmax(r[:,:4].mean(1)))
        second=r[:,4:].mean(1)
        weights=np.exp(q-q.max()); weights/=weights.sum()
        action=item['chunks']
        diffs=action[:,None]-action[None,:]
        diversity=float(np.sqrt(np.mean(diffs[np.triu_indices(32,1)]**2,axis=(1,2))).mean())
        details.append(dict(scene_seed=item['anchor']['scene_seed'],split=item['anchor']['split'],
            query_index=item['anchor']['query_index'],selected=chosen,
            mse=float(np.mean((q-oracle)**2)),relative_mse=rel,state_mean_mse=mean_error,
            decomposition_error=float(abs(np.mean((q-oracle)**2)-rel-mean_error)),
            spearman=rank(q,oracle),pairwise=pairwise(q,oracle,r),
            oracle_q_range=float(np.ptp(oracle)),learned_q_range=float(np.ptp(q)),
            learned_pair_gap=float(np.abs(q[:,None]-q[None,:])[np.triu_indices(32,1)].mean()),
            ess_over_k=float(1/(32*np.square(weights).sum())),
            candidate_action_diversity=diversity,
            selection_gain=float(oracle[chosen]-oracle.mean()),
            selection_regret=float(oracle.max()-oracle[chosen]),
            second_half_selection_gain=float(second[chosen]-second.mean()),
            second_half_regret_vs_first_half_best=float(second[first_best]-second[chosen]),
            selected_failure_rate=float(item['failures'][chosen].mean())))
    def avg(key):
        values=[row[key] for row in details if row[key] is not None]
        return float(np.mean(values)) if values else None
    return dict(per_anchor=details,summary=dict(
        oracle_mse=avg('mse'),relative_mse=avg('relative_mse'),
        state_mean_mse=avg('state_mean_mse'),spearman=avg('spearman'),
        valid_spearman_anchors=sum(row['spearman'] is not None for row in details),
        selection_gain=avg('selection_gain'),selection_regret=avg('selection_regret'),
        second_half_selection_gain=avg('second_half_selection_gain'),
        second_half_regret_vs_first_half_best=avg('second_half_regret_vs_first_half_best'),
        selected_failure_rate=avg('selected_failure_rate'),
        reliable_pair_accuracy=float(np.mean([r['pairwise']['reliable_accuracy'] for r in details
            if r['pairwise']['reliable_accuracy'] is not None])) if any(
            r['pairwise']['reliable_accuracy'] is not None for r in details) else None))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('development','final'),required=True)
    args=p.parse_args()
    assert (ORACLE/f'ORACLE_{args.stage.upper()}_COMPLETE').is_file()
    plan=json.loads((ORACLE/'anchor_plan.json').read_text())['anchors']
    selected=[a for a in plan if a['split']==args.stage]
    items=[load_anchor(a) for a in selected]
    reliability={str(x['anchor']['scene_seed']):oracle_reliability(x) for x in items}
    models={}
    paths={f'{method}/D{size}/seed{seed}/step{step}':
           ROOT/'jg_runs'/method/str(size)/str(seed)/f'q_{step}.pt'
           for size in (50,100) for method in METHODS for seed in SEEDS for step in STEPS}
    paths.update({f'historical_sarsa/step{step}':OLD/f'q_{step}.pt' for step in STEPS})
    if args.stage=='final':
        lock=json.loads((ROOT/'selection_lock.json').read_text())
        allowed={lock['model_key'],lock['historical_key']}
        assert allowed <= set(paths)
        paths={key:value for key,value in paths.items() if key in allowed}
    for name,path in paths.items():
        if not path.is_file():
            continue
        scores=model_scores(path,items)
        models[name]=dict(checkpoint=str(path),q_scores={str(a['scene_seed']):q.tolist()
            for a,q in zip(selected,scores)},**evaluate_model(scores,items))
    output=dict(stage=args.stage,anchors=selected,reliability=reliability,models=models,
                oracle={str(x['anchor']['scene_seed']):dict(
                    q_d=x['returns'].mean(1).tolist(),q_f=x['failures'].mean(1).tolist(),
                    q_d_first4=x['returns'][:,:4].mean(1).tolist(),
                    q_d_second4=x['returns'][:,4:].mean(1).tolist(),
                    q_f_first4=x['failures'][:,:4].mean(1).tolist(),
                    q_f_second4=x['failures'][:,4:].mean(1).tolist(),
                    return_variance=x['returns'].var(1,ddof=1).tolist(),
                    return_se=(x['returns'].std(1,ddof=1)/np.sqrt(8)).tolist()) for x in items})
    path=ROOT/f'{args.stage}_evaluation.json'
    path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(stage=args.stage,anchors=len(items),models=len(models),
                          reliability=reliability),indent=2))


if __name__=='__main__':
    torch.set_num_threads(4)
    main()
