"""Verify the frozen D100 Stride10 development baseline without reading final anchors."""
import json
from pathlib import Path

import numpy as np
import torch

from dataset import BASE, OUT, digest


def expected_keys():
    return {f'sarsa/D100/seed{seed}/step{step}'
            for seed in (1042,2042,3042) for step in (1000,3000,5000,10000)}


def verify_snapshot(snapshot,original,source_path,paths):
    if snapshot['stage']!='development' or original['stage']!='development':
        raise ValueError('Only development anchors are permitted')
    if snapshot['source_sha256']!=digest(source_path):
        raise ValueError('Original development evaluation hash differs')
    if snapshot['anchor_count']!=len(original['anchors']) or len(original['anchors'])!=8:
        raise ValueError('Development anchor count differs')
    if set(snapshot['models'])!=expected_keys():
        raise ValueError('Expected exactly 12 D100 SARSA baseline checkpoints')
    result={}
    for source_key in sorted(expected_keys()):
        local_key=source_key.replace('sarsa/D100/','stride10/')
        archived=snapshot['models'][source_key]
        if archived!=original['models'][source_key]:
            raise ValueError(f'Historical values differ: {source_key}')
        path=Path(archived['checkpoint'])
        if path!=paths[local_key] or not path.is_file():
            raise ValueError(f'Checkpoint path differs: {source_key}')
        if set(archived['q_scores'])!={str(a['scene_seed']) for a in original['anchors']}:
            raise ValueError(f'Candidate pool differs: {source_key}')
        if any(np.asarray(scores).shape!=(32,) or not np.isfinite(scores).all()
               for scores in archived['q_scores'].values()):
            raise ValueError(f'Candidate scores invalid: {source_key}')
        result[local_key]=dict(source_key=source_key,checkpoint_sha256=digest(path),
                               relative_mse=archived['summary']['relative_mse'],
                               spearman=archived['summary']['spearman'])
    return result


def maximum_numeric_error(actual,expected):
    if isinstance(expected,dict):
        if set(actual)!=set(expected): raise ValueError('Metric keys differ')
        return max((maximum_numeric_error(actual[key],value) for key,value in expected.items()),
                   default=0.)
    if isinstance(expected,list):
        if len(actual)!=len(expected): raise ValueError('Metric list lengths differ')
        return max((maximum_numeric_error(a,b) for a,b in zip(actual,expected)),default=0.)
    if isinstance(expected,(int,float)) and not isinstance(expected,bool):
        if not isinstance(actual,(int,float)) or not np.isfinite(actual):
            raise ValueError('Metric is missing or nonfinite')
        return abs(float(actual)-float(expected))
    if actual!=expected: raise ValueError(f'Non-numeric metric differs: {actual!r} != {expected!r}')
    return 0.


def main():
    from evaluate_oracle_sliding import model_paths, load_anchor, model_scores, evaluate_model
    torch.set_num_threads(4)
    source=BASE/'development_evaluation.json'
    snapshot_file=OUT/'stride10_baseline_development.json'
    original=json.loads(source.read_text())
    snapshot=json.loads(snapshot_file.read_text())
    result=verify_snapshot(snapshot,original,source,model_paths('development'))
    items=[load_anchor(anchor) for anchor in original['anchors']]
    maximum=0.
    for local_key,row in result.items():
        archived=snapshot['models'][row['source_key']]
        scores=model_scores(model_paths('development')[local_key],items)
        recalc=dict(q_scores={str(anchor['scene_seed']):q.tolist()
                              for anchor,q in zip(original['anchors'],scores)},
                    **evaluate_model(scores,items))
        for section in ('q_scores','per_anchor','summary'):
            maximum=max(maximum,maximum_numeric_error(recalc[section],archived[section]))
    if maximum>1e-6: raise ValueError(f'Own Oracle baseline evaluator differs: {maximum}')
    report=dict(stage='development',original_evaluation_sha256=digest(source),
                baseline_snapshot_sha256=digest(snapshot_file),anchor_count=8,
                checkpoint_count=12,recomputed_with_sliding_evaluator=True,
                maximum_numeric_error=maximum,models=result)
    target=OUT/'stride10_baseline_verification.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('stage','anchor_count','checkpoint_count',
                                                  'original_evaluation_sha256',
                                                  'baseline_snapshot_sha256',
                                                  'maximum_numeric_error')},indent=2))


if __name__=='__main__':main()
