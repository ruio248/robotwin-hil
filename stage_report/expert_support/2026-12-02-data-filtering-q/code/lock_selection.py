"""Lock two predeclared within-group selections using development only."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows, metric):
    if metric=='relative_mse':
        return min(rows,key=lambda r:(r['summary']['relative_mse'],
                                      -r['summary']['qd_spearman'],r['seed'],r['step']))
    if metric=='failure_selection_gain':
        return max(rows,key=lambda r:(r['summary']['failure_selection_gain'],
                                      -r['summary']['relative_mse'],-r['seed'],-r['step']))
    raise ValueError(metric)


def run(output):
    output=Path(output)
    source=output/'DEVELOPMENT_RESULTS.json'
    dev=json.loads(source.read_text())
    if dev['stage']!='development' or dev['anchor_count']!=8 or len(dev['models'])!=144:
        raise ValueError('development evaluation incomplete')
    selected=[]
    for method in ('sarsa','mc'):
      for stride in (10,2):
       for variant in ('baseline','soft','hard'):
        rows=[r for r in dev['models'] if (r['method'],r['stride'],r['variant'])==
              (method,stride,variant)]
        if len(rows)!=12:raise ValueError('incomplete group')
        for metric in ('relative_mse','failure_selection_gain'):
            winner=select(rows,metric)
            selected.append(dict(method=method,stride=stride,variant=variant,
                                 criterion=metric,model_key=winner['key'],
                                 development_metric=winner['summary'][metric]))
    lock=dict(selection_stage='development_only',
              selection_pool='3 seeds x 4 fixed checkpoints per method/stride/variant',
              development_results_sha256=digest(source),
              selected=selected,
              selected_model_keys=sorted({r['model_key'] for r in selected}),
              final_anchors_used=False)
    (output/'SELECTION_LOCK.json').write_text(json.dumps(lock,indent=2)+'\n')
    return lock


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    print(json.dumps(run(p.parse_args().output),indent=2))
