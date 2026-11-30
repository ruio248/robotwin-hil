"""Freeze one baseline and one sliding checkpoint using development Oracle only."""
import json

from dataset import OUT, digest


def choose(models,prefix):
    candidates=[(key,row) for key,row in models.items()
                if key.startswith(prefix+'/') and key.endswith('/step10000')]
    if len(candidates)!=3: raise ValueError(f'Expected three 10k development models for {prefix}')
    return min(candidates,key=lambda item:(item[1]['summary']['relative_mse'],
               -(item[1]['summary']['spearman'] if item[1]['summary']['spearman'] is not None else -1),
               item[0]))[0]


def main():
    path=OUT/'oracle_development_evaluation.json'
    development=json.loads(path.read_text())
    assert development['stage']=='development'
    lock=dict(selection_basis='development_only',
              objective='minimum development relative Oracle Q MSE among 10k checkpoints; tie-break Spearman',
              baseline_model_key=choose(development['models'],'stride10'),
              sliding_model_key=choose(development['models'],'stride2'),
              development_evaluation=str(path),development_evaluation_sha256=digest(path))
    target=OUT/'oracle_selection_lock.json'
    if target.exists():
        if json.loads(target.read_text())!=lock: raise RuntimeError('Existing lock differs; no overwrite')
    else: target.write_text(json.dumps(lock,indent=2)+'\n')
    print(json.dumps(lock,indent=2))


if __name__=='__main__': main()
