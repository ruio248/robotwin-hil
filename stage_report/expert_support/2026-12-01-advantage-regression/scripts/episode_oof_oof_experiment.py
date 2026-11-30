"""Five-fold out-of-fold value MC/TD advantage regression against Oracle branches."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

GAMMA = 0.9
STEPS = (1000, 3000, 5000, 10000)
SEEDS = (1042, 2042, 3042)
METHODS = ('mc', 'td')
STREAMS = tuple(range(701001, 701009))
ORACLE_IDS = (430002,430003,430004,430005,430006,430007,430008,430009,430010,430012,430013,430014)


def mlp(dim):
    layers = []
    for _ in range(3):
        layers.extend((nn.Linear(dim, 256), nn.LayerNorm(256), nn.SiLU()))
        dim = 256
    return nn.Sequential(*layers, nn.Linear(dim, 1))


class Value(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.register_buffer('state_mean', torch.as_tensor(norm['state_mean']).float().clone())
        self.register_buffer('state_scale', torch.as_tensor(norm['state_scale']).float().clone())
        self.net = mlp(1551)

    def forward(self, feat, state, time):
        return self.net(torch.cat((feat, (state-self.state_mean)/self.state_scale, time), -1)).flatten()


class ValueEnsemble(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.models=nn.ModuleList(Value(norm) for _ in range(5))

    def forward(self, feat, state, time):
        return torch.stack([model(feat,state,time) for model in self.models]).mean(0)


class Advantage(nn.Module):
    def __init__(self, norm):
        super().__init__()
        for name in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
            self.register_buffer(name, torch.as_tensor(norm[name]).float().clone())
        self.net = mlp(1691)

    def forward(self, feat, state, action, time):
        x = torch.cat((feat, time, (state-self.state_mean)/self.state_scale,
                       ((action-self.action_mean)/self.action_scale).flatten(1)), -1)
        return self.net(x).flatten()


def discounted_returns(reward, gamma=GAMMA):
    result = reward.clone()
    for i in range(len(reward)-2, -1, -1):
        result[i] += gamma*result[i+1]
    return result


def advantage_targets(reward, values, gamma=GAMMA):
    assert values.shape == (len(reward)+1,)
    mc = discounted_returns(reward, gamma) - values[:-1]
    td = reward + gamma*values[1:].clone() - values[:-1]
    if len(td):
        td[-1] = reward[-1] - values[-2]
    return mc, td


def assert_splits(train, validation, oracle):
    groups = [list(train), list(validation), list(oracle)]
    all_ids = sum(groups, [])
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('scene split overlap or duplicate')


def episode_folds(ids, seed):
    ids=list(ids)
    if len(ids)!=90 or len(set(ids))!=90:
        raise ValueError('OOF requires 90 distinct training episodes')
    shuffled=np.random.default_rng(seed).permutation(ids).tolist()
    folds=[sorted(shuffled[i*18:(i+1)*18]) for i in range(5)]
    assert sorted(sum(folds,[]))==sorted(ids)
    return folds


def load_episode(path, seed):
    with np.load(path) as z:
        if 'scene_seed' in z and int(z['scene_seed']) != seed:
            raise ValueError(f'scene seed mismatch: {path}')
        feat = np.asarray(z['query_features'], dtype=np.float32)
        state = np.asarray(z['query_state'], dtype=np.float32)
        action = np.asarray(z['actions'], dtype=np.float32)
        steps = np.asarray(z['steps'], dtype=np.int64)
        limit = int(z['limit'])
        success = bool(z['success'])
    n = len(action)
    if not (feat.shape == (n+1,1536) and state.shape == (n+1,14) and
            action.shape == (n,10,14) and steps.shape == (n+1,) and
            np.array_equal(steps[:-1], np.arange(n)*10) and
            0 < steps[-1]-steps[-2] <= 10 and
            (success or steps[-1] == limit)):
        raise ValueError(f'invalid trajectory shapes or terminal steps: {path}')
    if not all(np.isfinite(x).all() for x in (feat,state,action)):
        raise ValueError(f'nonfinite trajectory: {path}')
    time = (1 - steps.astype(np.float32)/limit)[:,None]
    return dict(seed=seed, features=torch.from_numpy(feat), state=torch.from_numpy(state),
                actions=torch.from_numpy(action), time=torch.from_numpy(time),
                done=torch.tensor([False]*(n-1)+[True]), steps=steps, success=success)


def source_paths(source):
    consolidated = (source/'split.json').is_file()
    old = source if consolidated else source.parent/'failure_shoes_20261129'/'place_dual_shoes'
    split = json.loads((old/'split.json').read_text())
    extra = json.loads((source/'extra_train.json').read_text())
    plan_path=source/'oracle12'/'anchor_plan.json'
    oracle = json.loads(plan_path.read_text())['anchors'] if plan_path.is_file() else [
        dict(scene_seed=seed) for seed in ORACLE_IDS]
    train = split['train'] + extra
    val = split['validation']
    assert len(train) == 90 and len(val) == 10 and len(oracle) == 12
    assert_splits(train, val, [x['scene_seed'] for x in oracle])
    paths = {seed:old/'data'/f'{seed}_sft.npz' for seed in split['train']+val}
    new_data = source/'data' if consolidated else source/'collect50'/'place_dual_shoes'/'data'
    paths.update({seed:new_data/f'{seed}_sft.npz' for seed in extra})
    return old, train, val, oracle, paths


def load_batches(source, device):
    old, train, val, _, paths = source_paths(source)
    payload = torch.load(old/'models'/'d.pt', map_location='cpu', weights_only=False)
    norm = payload['normalization']
    d = mlp(1550).to(device).eval()
    d.load_state_dict(payload['model'])
    d.requires_grad_(False)
    def build(ids):
        rows=[]
        for seed in ids:
            row=load_episode(paths[seed],seed)
            row={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in row.items()}
            with torch.no_grad():
                x=torch.cat((row['features'][1:],
                             (row['state'][1:]-torch.as_tensor(norm['state_mean'],device=device))/
                             torch.as_tensor(norm['state_scale'],device=device)),1)
                row['reward']=d(x).flatten().sigmoid()
                row['return']=discounted_returns(row['reward'])
            rows.append(row)
        return rows
    return norm, build(train), build(val)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_manifest(source, output):
    old,train,val,oracle,paths=source_paths(source)
    provenance=[old/'split.json', old/'models'/'d.pt',source/'extra_train.json',Path(__file__)]
    if (source/'oracle12'/'anchor_plan.json').is_file():provenance.append(source/'oracle12'/'anchor_plan.json')
    hashes={str(path):sha256(path) for path in provenance}
    hashes.update({str(paths[seed]):sha256(paths[seed]) for seed in train+val})
    result=dict(variant='five_fold_episode_oof_value',source=str(source.resolve()),train_ids=train,validation_ids=val,
                oracle_ids=[x['scene_seed'] for x in oracle],gamma=GAMMA,
                frozen_checkpoint_hash_manifest=str(source/'checkpoint_hash.json'),source_sha256=hashes)
    output.mkdir(parents=True,exist_ok=True)
    (output/'source_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def verify_manifest(output):
    manifest=json.loads((output/'source_manifest.json').read_text())
    for name,expected in manifest['source_sha256'].items():
        if sha256(name)!=expected:
            raise ValueError(f'source hash mismatch: {name}')
    return manifest


def query_batch(rows, target=None):
    fields=('features','state','actions','time')
    batch={key:torch.cat([r[key][:-1] if key != 'actions' else r[key] for r in rows]) for key in fields}
    if target:
        batch['target']=torch.cat([r[target] for r in rows])
    return batch


def value_batch(rows):
    return {key:torch.cat([r[key][:-1] for r in rows]) for key in ('features','state','time')} | \
           {'target':torch.cat([r['return'] for r in rows])}


def value_mse(model, rows):
    with torch.inference_mode():
        errors=[]
        for r in rows:
            pred=model(r['features'][:-1],r['state'][:-1],r['time'][:-1])
            errors.append((pred-r['return']).square())
        return float(torch.cat(errors).mean()),float(torch.stack([x.mean() for x in errors]).mean())


def assign_targets(value, rows):
    with torch.inference_mode():
        for row in rows:
            v=value(row['features'],row['state'],row['time'])
            row['mc_target'],row['td_target']=advantage_targets(row['reward'],v)


def assign_oof_targets(values, folds, rows):
    if len(values)!=5 or len(folds)!=5:
        raise ValueError('exactly five held-out value models required')
    mapping={}
    for index,held in enumerate(folds):
        for seed in held:
            if seed in mapping:raise ValueError('episode occurs in multiple held-out folds')
            mapping[seed]=index
    if set(mapping)!=set(row['seed'] for row in rows):
        raise ValueError('held-out folds do not match training episodes')
    with torch.inference_mode():
        for row in rows:
            model=values[mapping[row['seed']]]
            v=model(row['features'],row['state'],row['time'])
            row['mc_target'],row['td_target']=advantage_targets(row['reward'],v)


def reconstructed_mse(value, advantage, rows):
    with torch.inference_mode():
        errors=[]
        for r in rows:
            pred=value(r['features'][:-1],r['state'][:-1],r['time'][:-1]) + \
                 advantage(r['features'][:-1],r['state'][:-1],r['actions'],r['time'][:-1])
            errors.append((pred-r['return']).square())
        return float(torch.cat(errors).mean()),float(torch.stack([x.mean() for x in errors]).mean())


def train(source, output, seed, device='cuda', steps=10000):
    if seed not in SEEDS: raise ValueError('unexpected training seed')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    verify_manifest(output)
    norm,train_rows,val_rows=load_batches(source,device)
    folder=output/str(seed);folder.mkdir(parents=True,exist_ok=True)
    folds=episode_folds([r['seed'] for r in train_rows],seed)
    values=[];fold_curves=[]
    for fold,held in enumerate(folds):
        torch.manual_seed(seed+fold)
        model=Value(norm).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        held_ids=set(held)
        fitting=[r for r in train_rows if r['seed'] not in held_ids]
        assert len(fitting)==72
        batch=value_batch(fitting)
        curve=[]
        for update in range(1,steps+1):
            ix=torch.randint(len(batch['target']),(256,),device=device)
            loss=F.mse_loss(model(batch['features'][ix],batch['state'][ix],batch['time'][ix]),batch['target'][ix])
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if update in STEPS or update==steps:
                row=dict(step=update,fit_mse=value_mse(model,fitting),held_out_mse=value_mse(model,
                         [r for r in train_rows if r['seed'] in held_ids]),validation_mse=value_mse(model,val_rows))
                curve.append(row)
                print(json.dumps(dict(kind='value_oof',seed=seed,fold=fold,**row)),flush=True)
        model.eval().requires_grad_(False)
        values.append(model);fold_curves.append(curve)
        torch.save(dict(model=model.state_dict(),seed=seed,fold=fold,held_out_ids=held,
                        fitting_ids=[r['seed'] for r in fitting],normalization=norm,updates=steps),
                   folder/f'value_fold{fold}.pt')
    value=ValueEnsemble(norm).to(device)
    for dst,src in zip(value.models,values):dst.load_state_dict(src.state_dict())
    value.eval().requires_grad_(False)
    torch.save(dict(model=value.state_dict(),seed=seed,folds=folds,normalization=norm,
                    updates=steps,variant='five_fold_oof'),folder/'value.pt')
    (folder/'value_curve.json').write_text(json.dumps(fold_curves,indent=2)+'\n')
    assign_oof_targets(values,folds,train_rows)
    torch.manual_seed(seed+100)
    initial_advantage=Advantage(norm).to(device)
    models={name:copy.deepcopy(initial_advantage) for name in METHODS}
    opts={name:torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4) for name,model in models.items()}
    batches={name:query_batch(train_rows,f'{name}_target') for name in METHODS}
    curves={name:[] for name in METHODS}
    for update in range(1,steps+1):
        ix=torch.randint(len(batches['mc']['target']),(256,),device=device)
        for name in METHODS:
            model=models[name];b=batches[name];optimizer=opts[name]
            loss=F.mse_loss(model(b['features'][ix],b['state'][ix],b['actions'][ix],b['time'][ix]),b['target'][ix])
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            if update in STEPS or update==steps:
                row=dict(step=update,train_mc_mse=reconstructed_mse(value,model,train_rows),
                         validation_mc_mse=reconstructed_mse(value,model,val_rows),loss=float(loss))
                curves[name].append(row)
                torch.save(dict(model=model.state_dict(),seed=seed,method=name,normalization=norm,
                                updates=update,value_checkpoint=str(folder/'value.pt')),
                           folder/f'{name}_{update}.pt')
                (folder/f'{name}_curve.json').write_text(json.dumps(curves[name],indent=2)+'\n')
                print(json.dumps(dict(kind=name,seed=seed,**row)),flush=True)


def rank(x,y):
    if np.ptp(x)<=1e-10 or np.ptp(y)<=1e-10:return None
    result=float(spearmanr(x,y).statistic)
    return result if np.isfinite(result) else None


def pearson(x,y):
    if np.ptp(x)<=1e-10 or np.ptp(y)<=1e-10:return None
    result=float(np.corrcoef(x,y)[0,1])
    return result if np.isfinite(result) else None


def oracle_metrics(scores, returns, failures, names):
    details=[]; numerator=denominator=0.
    for name,q,r,f in zip(names,scores,returns,failures):
        q=np.asarray(q,dtype=float);r=np.asarray(r,dtype=float);f=np.asarray(f,dtype=float)
        oracle=r.mean(1);qf=f.mean(1)
        assert q.shape==oracle.shape==qf.shape and r.shape==f.shape
        cq=q-q.mean();co=oracle-oracle.mean()
        err=float(np.square(cq-co).mean());variance=float(np.square(co).mean())
        numerator+=float(np.square(cq-co).sum());denominator+=float(np.square(co).sum())
        chosen=int(np.argmax(q))
        details.append(dict(anchor=name,candidate_scores=q.tolist(),oracle_q_d=oracle.tolist(),
            oracle_q_f=qf.tolist(),selected=chosen,relative_mse=err,
            action_r2=(1-err/variance if variance>1e-12 else None),
            spearman=rank(q,oracle),q_f_spearman=rank(q,qf),q_f_pearson=pearson(q,qf),
            failure_selection_gain=float(qf[chosen]-qf.mean()),
            return_selection_gain=float(oracle[chosen]-oracle.mean()),
            absolute_mse=float(np.square(q-oracle).mean())))
    def avg(field):
        vals=[d[field] for d in details if d[field] is not None]
        return float(np.mean(vals)) if vals else None
    return dict(per_anchor=details,summary=dict(relative_mse=avg('relative_mse'),
        action_r2=(1-numerator/denominator if denominator>1e-12 else None),
        spearman=avg('spearman'),q_f_spearman=avg('q_f_spearman'),q_f_pearson=avg('q_f_pearson'),
        failure_selection_gain=avg('failure_selection_gain'),
        return_selection_gain=avg('return_selection_gain'),absolute_mse=avg('absolute_mse')))


def oracle_source_manifest(source, stage):
    if stage not in ('development','final'):raise ValueError(stage)
    oracle=source/'oracle12'
    plan_path=oracle/'anchor_plan.json'
    plan=json.loads(plan_path.read_text())['anchors']
    expected=8 if stage=='development' else 4
    selected=[a for a in plan if a['split']==stage]
    if len(selected)!=expected:
        raise ValueError(f'expected {expected} {stage} anchors, found {len(selected)}')
    if len(plan)!=12 or set(a['scene_seed'] for a in plan)!=set(ORACLE_IDS):
        raise ValueError('unexpected complete Oracle anchor plan')
    paths=[plan_path,oracle/f'ORACLE_{stage.upper()}_COMPLETE']
    for anchor in selected:
        seed=anchor['scene_seed']
        paths.extend((oracle/'place_dual_shoes'/'data'/f'{seed}_sft.npz',
                      oracle/str(seed)/'pool.npz'))
        paths.extend(oracle/str(seed)/'branches'/str(stream)/f'{candidate}.json'
                     for stream in STREAMS for candidate in range(32))
    hashes={str(path.resolve()):sha256(path) for path in paths}
    return dict(stage=stage,anchor_count=expected,branch_count=expected*32*8,
                source_sha256=hashes)


def validate_final_lock(source, output):
    locked=json.loads((output/'development_lock.json').read_text())
    evaluation=output/'development_evaluation.json'
    if sha256(evaluation)!=locked.get('development_evaluation_sha256'):
        raise ValueError('development evaluation hash mismatch')
    manifest_path=output/'oracle_development_source_manifest.json'
    if sha256(manifest_path)!=locked.get('development_source_manifest_sha256'):
        raise ValueError('development Oracle manifest hash mismatch')
    saved=json.loads(manifest_path.read_text())
    if oracle_source_manifest(source,'development')!=saved:
        raise ValueError('development Oracle source drift')
    models=json.loads(evaluation.read_text())['models']
    for method,key in locked['selected'].items():
        model_name=f"{method}/seed{key['seed']}/step{key['step']}"
        if method!=key['method'] or model_name not in models:
            raise ValueError('selected checkpoint absent from development evaluation')
        for kind,path in (('value',output/str(key['seed'])/'value.pt'),
                          ('advantage',output/str(key['seed'])/f"{method}_{key['step']}.pt")):
            expected=locked['selected_checkpoint_sha256'][method][kind]
            if sha256(path)!=expected or models[model_name]['checkpoints'][kind]['sha256']!=expected:
                raise ValueError(f'selected checkpoint hash mismatch: {method}/{kind}')
    return locked


def load_oracle(source, stage):
    if stage not in ('development','final'):raise ValueError(stage)
    if not (source/'oracle12'/f'ORACLE_{stage.upper()}_COMPLETE').is_file():
        raise FileNotFoundError(f'{stage} Oracle incomplete')
    plan=json.loads((source/'oracle12'/'anchor_plan.json').read_text())['anchors']
    entries=[]
    for anchor in plan:
        if anchor['split']!=stage:continue
        seed=anchor['scene_seed'];j=anchor['query_index']
        with np.load(source/'oracle12'/'place_dual_shoes'/'data'/f'{seed}_sft.npz') as z:
            feat=z['query_features'][j].astype('f');state=z['query_state'][j].astype('f')
            time=1-float(z['steps'][j])/float(z['limit'])
        with np.load(source/'oracle12'/str(seed)/'pool.npz') as z:
            actions=z['chunks'].astype('f')
            assert actions.shape==(32,10,14) and np.array_equal(z['anchor_state'],state)
        branches=[[json.loads((source/'oracle12'/str(seed)/'branches'/str(stream)/f'{i}.json').read_text())
                  for stream in STREAMS] for i in range(32)]
        returns=np.array([[b['discounted_return'] for b in row] for row in branches])
        failures=np.array([[b['failure'] for b in row] for row in branches])
        assert returns.shape==failures.shape==(32,8)
        entries.append(dict(name=str(seed),features=feat,state=state,time=time,actions=actions,
                            returns=returns,failures=failures))
    if len(entries)!=(8 if stage=='development' else 4):
        raise ValueError(f'unexpected {stage} anchor count: {len(entries)}')
    return entries


def evaluate(source, output, stage, device='cpu'):
    if stage=='final':
        if not (output/'development_lock.json').is_file():
            raise RuntimeError('development lock required before final scoring')
        validate_final_lock(source,output)
    elif (output/'development_lock.json').exists():
        raise RuntimeError('development evaluation locked; cannot rescore')
    manifest=oracle_source_manifest(source,stage)
    manifest_path=output/f'oracle_{stage}_source_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    entries=load_oracle(source,stage)
    keys=(json.loads((output/'development_lock.json').read_text())['selected'].values() if stage=='final' else
          (dict(method=method,seed=seed,step=step) for method in METHODS for seed in SEEDS for step in STEPS))
    results={}
    for key in keys:
        method,seed,step=key['method'],key['seed'],key['step']
        folder=output/str(seed)
        vp=torch.load(folder/'value.pt',map_location='cpu',weights_only=False)
        ap=torch.load(folder/f'{method}_{step}.pt',map_location='cpu',weights_only=False)
        assert vp['seed']==ap['seed']==seed and ap['method']==method and ap['updates']==step
        assert vp['variant']=='five_fold_oof' and len(vp['folds'])==5
        value=ValueEnsemble(vp['normalization']).to(device).eval()
        value.load_state_dict(vp['model'])
        advantage=Advantage(ap['normalization']).to(device).eval()
        advantage.load_state_dict(ap['model'])
        scores=[]
        with torch.inference_mode():
            for entry in entries:
                f=torch.from_numpy(entry['features']).to(device).repeat(32,1)
                s=torch.from_numpy(entry['state']).to(device).repeat(32,1)
                a=torch.from_numpy(entry['actions']).to(device)
                t=torch.full((32,1),entry['time'],device=device)
                scores.append((value(f,s,t)+advantage(f,s,a,t)).cpu().numpy())
        name=f'{method}/seed{seed}/step{step}'
        results[name]=dict(checkpoints=dict(value=dict(path=str(folder/'value.pt'),sha256=sha256(folder/'value.pt')),
            advantage=dict(path=str(folder/f'{method}_{step}.pt'),sha256=sha256(folder/f'{method}_{step}.pt'))),
            **oracle_metrics(scores,[x['returns'] for x in entries],
                             [x['failures'] for x in entries],[x['name'] for x in entries]))
    payload=dict(variant='five_fold_episode_oof_value',stage=stage,metric_conventions=dict(action_r2='within-anchor centered Q-D variance; null if denominator <= 1e-12',
        q_f_spearman='signed score versus empirical failure probability; positive tracks failure',
        failure_selection_gain='selected empirical Q-F minus uniform candidate mean; positive means more failures'),
        oracle_source_manifest_sha256=sha256(manifest_path),
        disclosure='Final comparison is retrospective: all four final Oracle anchors were inspected for record shapes and zero-score diagnostics before advantage lock, without scoring trained advantage models.',
        models=results)
    (output/f'{stage}_evaluation.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def lock(output):
    evaluation_path=output/'development_evaluation.json'
    payload=json.loads(evaluation_path.read_text())
    if payload['stage']!='development':raise ValueError('wrong evaluation stage')
    models=payload['models'];selected={}
    for method in METHODS:
        candidates=[]
        for step in STEPS:
            keys=[f'{method}/seed{seed}/step{step}' for seed in SEEDS]
            if not all(k in models for k in keys):raise ValueError(f'missing models {keys}')
            rel=float(np.mean([models[k]['summary']['relative_mse'] for k in keys]))
            candidates.append((rel,step))
        _,best_step=min(candidates)
        best_seed=min(SEEDS,key=lambda seed:(models[f'{method}/seed{seed}/step{best_step}']['summary']['relative_mse'],seed))
        selected[method]=dict(method=method,seed=best_seed,step=best_step)
    manifest_path=output/'oracle_development_source_manifest.json'
    if sha256(manifest_path)!=payload['oracle_source_manifest_sha256']:
        raise ValueError('development Oracle manifest hash mismatch')
    selected_hashes={}
    for method,key in selected.items():
        name=f"{method}/seed{key['seed']}/step{key['step']}"
        model=models[name]
        selected_hashes[method]={}
        for kind,path in (('value',output/str(key['seed'])/'value.pt'),
                          ('advantage',output/str(key['seed'])/f"{method}_{key['step']}.pt")):
            digest=sha256(path)
            if model['checkpoints'][kind]['sha256']!=digest:
                raise ValueError(f'checkpoint changed since development evaluation: {name}/{kind}')
            selected_hashes[method][kind]=digest
    result=dict(variant='five_fold_episode_oof_value',rule='step by three-seed mean development relative Q-D MSE; seed by lowest development relative Q-D MSE at step; ties choose smaller step/seed',
                selected=selected,development_evaluation_sha256=sha256(evaluation_path),
                development_source_manifest_sha256=sha256(manifest_path),
                selected_checkpoint_sha256=selected_hashes,
                disclosure='All four final Oracle anchor records were inspected for shapes and zero-score diagnostics before advantage lock; no trained advantage model was scored. Final comparison is retrospective.')
    target=output/'development_lock.json'
    if target.exists():raise FileExistsError('lock already exists')
    target.write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('audit','train','evaluate-dev','lock','evaluate-final'))
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=10000)
    args=p.parse_args()
    if args.command=='audit':print(json.dumps(make_manifest(args.source,args.output),indent=2))
    elif args.command=='train':
        if not (args.output/'source_manifest.json').is_file():raise RuntimeError('run audit first')
        train(args.source,args.output,args.seed,args.device,args.steps)
    elif args.command=='evaluate-dev':evaluate(args.source,args.output,'development',args.device)
    elif args.command=='lock':print(json.dumps(lock(args.output),indent=2))
    else:evaluate(args.source,args.output,'final',args.device)


if __name__=='__main__':main()
