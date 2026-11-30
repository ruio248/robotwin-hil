"""Read-only comparison against the original fixed Oracle continuation benchmark."""
import argparse
import json
import sys
from pathlib import Path
import torch

from dataset import BASE, OUT, digest

sys.path.insert(0,str(BASE))
from evaluate_oracle import ORACLE, evaluate_model, load_anchor, model_scores, oracle_reliability

SEEDS=(1042,2042,3042)
STEPS=(1000,3000,5000,10000)


def model_paths(stage):
    paths={f'stride10/seed{seed}/step{step}':
           BASE/'jg_runs/sarsa/100'/str(seed)/f'q_{step}.pt'
           for seed in SEEDS for step in STEPS}
    paths.update({f'stride2/seed{seed}/step{step}':
                  OUT/'training/stride2'/str(seed)/f'q_{step}.pt'
                  for seed in SEEDS for step in STEPS})
    if stage=='final':
        lock=json.loads((OUT/'oracle_selection_lock.json').read_text())
        assert lock['selection_basis']=='development_only'
        assert digest(OUT/'oracle_development_evaluation.json')==lock['development_evaluation_sha256']
        allowed={lock['baseline_model_key'],lock['sliding_model_key']}
        assert len(allowed)==2 and allowed<=set(paths)
        paths={key:value for key,value in paths.items() if key in allowed}
    return paths


def evaluate(stage):
    assert stage in ('development','final')
    torch.set_num_threads(4)  # canonical evaluate_oracle.py uses four CPU threads
    marker=ORACLE/f'ORACLE_{stage.upper()}_COMPLETE'
    if not marker.is_file(): raise RuntimeError(f'Canonical Oracle unfinished: {marker}')
    plan=json.loads((ORACLE/'anchor_plan.json').read_text())['anchors']
    anchors=[row for row in plan if row['split']==stage]
    items=[load_anchor(row) for row in anchors]
    baseline_snapshot=None
    if stage=='development':
        verification=json.loads((OUT/'stride10_baseline_verification.json').read_text())
        snapshot_file=OUT/'stride10_baseline_development.json'
        if (verification['stage']!='development' or verification['checkpoint_count']!=12 or
                verification['maximum_numeric_error']!=0 or
                verification['baseline_snapshot_sha256']!=digest(snapshot_file) or
                verification['original_evaluation_sha256']!=digest(BASE/'development_evaluation.json')):
            raise ValueError('Stride10 development baseline verification is stale')
        baseline_snapshot=json.loads(snapshot_file.read_text())
    models={}
    for name,path in model_paths(stage).items():
        if not path.is_file(): raise FileNotFoundError(path)
        scores=model_scores(path,items)
        evaluated=evaluate_model(scores,items)
        score_map={str(row['scene_seed']):q.tolist() for row,q in zip(anchors,scores)}
        if name.startswith('stride10/') and baseline_snapshot is not None:
            source_key=name.replace('stride10/','sarsa/D100/')
            archived=baseline_snapshot['models'][source_key]
            if (archived['q_scores']!=score_map or archived['per_anchor']!=evaluated['per_anchor']
                    or archived['summary']!=evaluated['summary']):
                raise ValueError(f'Stride10 scoring differs from frozen development baseline: {name}')
        models[name]=dict(checkpoint=str(path),checkpoint_sha256=digest(path),
            q_scores=score_map,**evaluated)
    result=dict(stage=stage,benchmark=str(ORACLE),anchors=anchors,
                anchor_plan_sha256=digest(ORACLE/'anchor_plan.json'),
                pool_sha256={str(row['scene_seed']):digest(ORACLE/str(row['scene_seed'])/'pool.npz')
                             for row in anchors},
                reliability={str(item['anchor']['scene_seed']):oracle_reliability(item)
                             for item in items},models=models)
    path=OUT/f'oracle_{stage}_evaluation.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('development','final'),required=True)
    args=p.parse_args()
    result=evaluate(args.stage)
    print(json.dumps({key:row['summary'] for key,row in result['models'].items()},indent=2))
