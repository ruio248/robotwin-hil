"""Independent row-by-row parity against the original Q data loader."""
import json
import sys

import numpy as np
import torch

from dataset import BASE, OLD, NEW, OUT, digest

sys.path.insert(0,str(BASE))
from train_offline_q import load_data, mlp


def max_error(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape: raise ValueError(f'shape mismatch: {a.shape}, {b.shape}')
    return float(np.max(np.abs(a-b)))


def main():
    source=OUT/'datasets/d100_stride2.npz'
    with np.load(source) as archive:
        dataset={key:archive[key] for key in archive.files}
    payload=torch.load(OLD/'models/d.pt',map_location='cpu',weights_only=False)
    d=mlp(1550).eval();d.load_state_dict(payload['model']);d.requires_grad_(False)
    audit=json.loads((OUT/'DATA_AUDIT.json').read_text())
    original=np.asarray(dataset['original'])
    observed=[]
    for seed in audit['splits']['d100_train']:
        root=OLD if (OLD/'data'/f'{seed}_sft.npz').is_file() else NEW
        historical=load_data(root,[seed],d,payload['normalization'],'cpu')
        with np.load(root/'data'/f'{seed}_sft.npz') as raw:
            archived={key:raw[key] for key in ('query_features','query_state','actions','steps','limit')}
        ix=original & (dataset['scene_seed']==seed)
        assert int(ix.sum())==len(historical['reward']),seed
        expected_next_action=np.concatenate((archived['actions'][1:],
            np.zeros_like(archived['actions'][:1])))
        checks={
            'feature':max_error(dataset['feature'][ix],historical['feat'].numpy()),
            'state':max_error(dataset['state'][ix],historical['state'].numpy()),
            'action':max_error(dataset['action'][ix],historical['action'].numpy()),
            'time':max_error(dataset['time'][ix],historical['time'].numpy()),
            'reward':max_error(dataset['reward'][ix],historical['reward'].numpy()),
            'mc_return':max_error(dataset['mc_return'][ix],historical['ret'].numpy()),
            'terminal':max_error(dataset['done'][ix].astype(int),historical['done'].numpy().astype(int)),
            'next_feature':max_error(dataset['next_feature'][ix],archived['query_features'][1:]),
            'next_state':max_error(dataset['next_state'][ix],archived['query_state'][1:]),
            'next_action':max_error(dataset['next_action'][ix],expected_next_action),
            'next_action_valid':max_error(dataset['next_action_valid'][ix].astype(int),
                (~historical['done']).numpy().astype(int)),
            'next_time':max_error(dataset['next_time'][ix],
                (1-archived['steps'][1:,None]/int(archived['limit'])).astype(np.float32))}
        if any(checks[key]!=0 for key in ('feature','state','action','time','terminal',
                                          'next_feature','next_state','next_action',
                                          'next_action_valid','next_time')):
            raise AssertionError((seed,checks))
        if checks['reward']>2e-6 or checks['mc_return']>1e-5:
            raise AssertionError((seed,checks))
        observed.append(dict(scene_seed=seed,transitions=int(ix.sum()),max_abs_error=checks))
    result=dict(dataset_sha256=digest(source),episodes=len(observed),original_rows=int(original.sum()),
        maximum={key:max(row['max_abs_error'][key] for row in observed)
                 for key in observed[0]['max_abs_error']},rows=observed,
        parity_passed=True)
    (OUT/'datasets/d100_stride2_original_parity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('episodes','original_rows','maximum','parity_passed')},indent=2))


if __name__=='__main__':main()
