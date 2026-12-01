"""Score frozen checkpoints on cached Oracle branches without simulation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from oracle_metrics import macro, score_anchor

STEPS=(1000,3000,5000,10000)
SEEDS=(1042,2042,3042)
METHODS=('sarsa','mc')
STRIDES=(10,2)
VARIANTS=('baseline','soft','hard')
METRIC_KEYS=('oracle_mse','state_mean_mse','relative_mse','action_r2',
             'learned_q_range','oracle_q_range','range_ratio','qd_pearson','qd_spearman',
             'qf_pearson','qf_spearman','reliable_pair_accuracy','random_failure_rate',
             'oracle_qd_qf_pearson','oracle_qd_qf_spearman',
             'oracle_qd_halves_spearman','oracle_qf_halves_spearman',
             'first_qd_second_qf_spearman','second_qd_first_qf_spearman',
             'max_failure_rate','min_failure_rate','failure_selection_gain',
             'max_minus_min_failure','oracle_qd_selection_gain','top4_failure_rate',
             'top8_failure_rate','qd_selection_gain','qd_selection_regret',
             'first_half_failure_gain','second_half_failure_gain')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def model_path(base,sliding,output,method,stride,variant,seed,step):
    if variant=='baseline' and stride==10:
        return base/'jg_runs'/method/'100'/str(seed)/f'q_{step}.pt'
    if variant=='baseline' and stride==2 and method=='sarsa':
        return sliding/'training/stride2'/str(seed)/f'q_{step}.pt'
    return output/'training'/method/f'stride{stride}'/variant/str(seed)/f'q_{step}.pt'


def model_key(method,stride,variant,seed,step):
    return f'{method}/s{stride}/{variant}/{seed}/{step}'


def evaluate(args):
    sys.path.insert(0,str(args.base))
    from evaluate_oracle import load_anchor, model_scores
    torch.set_num_threads(4)
    plan=json.loads((args.base/'oracle12/anchor_plan.json').read_text())
    selected=[a for a in plan['anchors'] if a['split']==args.stage]
    if len(selected)!=(8 if args.stage=='development' else 4):raise ValueError('anchor split changed')
    if args.stage=='final':
        lock=json.loads((args.output/'SELECTION_LOCK.json').read_text())
        if lock['development_results_sha256']!=digest(args.output/'DEVELOPMENT_RESULTS.json'):
            raise ValueError('development results changed since lock')
        keys=set(lock['selected_model_keys'])
        keys.update(model_key(m,s,v,seed,10000) for m in METHODS for s in STRIDES
                    for v in VARIANTS for seed in SEEDS)
    else:
        keys=None
    items=[load_anchor(a) for a in selected]
    result=dict(stage=args.stage,anchor_count=len(items),candidates_per_anchor=32,
                continuations_per_candidate=8,oracle_anchor_plan_sha256=digest(args.base/'oracle12/anchor_plan.json'),
                models=[])
    for method in METHODS:
      for stride in STRIDES:
       for variant in VARIANTS:
        for seed in SEEDS:
         for step in STEPS:
          key=model_key(method,stride,variant,seed,step)
          if keys is not None and key not in keys:continue
          path=model_path(args.base,args.sliding,args.output,method,stride,variant,seed,step)
          if not path.is_file():raise FileNotFoundError(path)
          curve=json.loads((path.parent/'curve.json').read_text())
          training_row=next((r for r in curve if r['step']==step),None)
          if training_row is None:raise ValueError(f'missing curve step: {path}')
          qs=model_scores(path,items)
          anchor_rows=[]
          for item,q in zip(items,qs):
              m=score_anchor(q,item['returns'],item['failures'])
              anchor_rows.append(dict(scene_seed=item['anchor']['scene_seed'],
                  query_index=item['anchor']['query_index'],planned_phase=item['anchor']['planned_phase'],
                  metrics=m,candidates=dict(q_learned=np.asarray(q).tolist(),
                      oracle_qd=item['returns'].mean(1).tolist(),
                      oracle_qf=item['failures'].mean(1).tolist(),
                      returns=item['returns'].tolist(),failures=item['failures'].tolist())))
          result['models'].append(dict(key=key,method=method,stride=stride,variant=variant,
              seed=seed,step=step,checkpoint_sha256=digest(path),
              validation=training_row['validation'],
              train_original=training_row.get('train_original',training_row.get('train')),
              train_all=training_row.get('train_all'),
              summary=macro([r['metrics'] for r in anchor_rows],METRIC_KEYS),
              defined_qf_anchors=sum(r['metrics']['qf_spearman'] is not None for r in anchor_rows),
              anchors=anchor_rows))
          print(f'[{args.stage}] {len(result["models"])} {key}',flush=True)
    if args.stage=='development' and len(result['models'])!=144:raise ValueError('missing development models')
    path=args.output/('DEVELOPMENT_RESULTS.json' if args.stage=='development' else 'FINAL_RESULTS.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','sliding','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',choices=('development','final'),required=True)
    evaluate(p.parse_args())
