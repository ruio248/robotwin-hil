"""Audit frozen D and real action traces after exact physical-step replay."""
import json
from pathlib import Path

import numpy as np

from dataset import OUT


def describe(values):
    values=np.asarray(values,dtype=np.float64)
    if not len(values): return dict(count=0)
    return dict(count=len(values),mean=float(values.mean()),std=float(values.std()),
                p05=float(np.quantile(values,.05)),median=float(np.median(values)),
                p95=float(np.quantile(values,.95)),minimum=float(values.min()),
                maximum=float(values.max()))


def action_diagnostics(actions,starts):
    actions=np.asarray(actions,dtype=np.float64)
    starts=np.asarray(starts)
    adjacent=np.abs(np.diff(actions,axis=1))
    gripper=adjacent[:,:,[6,13]]
    relative=np.abs(actions[:,0,:]-starts)
    return dict(value=describe(actions.ravel()),
                within_chunk_adjacent_abs=describe(adjacent.ravel()),
                gripper_adjacent_abs=describe(gripper.ravel()),
                first_action_vs_state_abs=describe(relative.ravel()),
                per_dim_mean=actions.mean(axis=(0,1)).tolist(),
                per_dim_std=actions.std(axis=(0,1)).tolist())


def compute(dataset, traces):
    d=dataset
    orig=np.asarray(d['original'],dtype=bool)
    success=np.asarray(d['episode_success'],dtype=bool)
    phase=np.asarray(d['phase'])
    reward=np.asarray(d['reward'])
    result=dict(query_reward=describe(reward[orig]),
                intermediate_reward=describe(reward[~orig]),
                success_reward=describe(reward[success]),
                failure_reward=describe(reward[~success]),
                phase={str(p):dict(reward=describe(reward[phase==p]),
                                    actions=action_diagnostics(d['action'][phase==p],
                                                               d['state'][phase==p]))
                       for p in range(10) if (phase==p).any()},
                adjacent_physical_step_abs_change=describe(np.concatenate([
                    np.abs(np.diff(t['d_score'])) for t in traces])),
                original_vs_intermediate_action=dict(
                    original=action_diagnostics(d['action'][orig],d['state'][orig]),
                    intermediate=action_diagnostics(d['action'][~orig],d['state'][~orig])),
                boundary_jump_abs=describe(np.concatenate([
                    np.abs(t['physical_actions'][9:-1:10]-t['physical_actions'][10::10]).ravel()
                    for t in traces if len(t['physical_actions'])>10])))
    return result


def main():
    stats=json.loads((OUT/'datasets/d100_stride2_statistics.json').read_text())
    with np.load(OUT/'datasets/d100_stride2.npz') as source:
        dataset={key:source[key] for key in source.files}
    traces=[]
    for row in stats['episode_stats']:
        with np.load(OUT/'physical_trace'/f"{row['scene_seed']}_full.npz") as source:
            traces.append(dict(d_score=source['d_score'],physical_actions=source['physical_actions']))
    result=compute(dataset,traces)
    result['source_dataset_sha256']=stats['dataset_sha256']
    result['episode_count']=len(traces)
    (OUT/'REWARD_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('query_reward','intermediate_reward',
                                             'adjacent_physical_step_abs_change')},indent=2))


if __name__=='__main__': main()
