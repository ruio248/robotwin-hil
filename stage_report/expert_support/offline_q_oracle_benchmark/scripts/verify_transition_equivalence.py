"""Check D50 offline tensors against the original shoes SARSA entry point."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO/'experiments/occupancy_cup_20261125'),
              str(REPO/'experiments/support_three_tasks_20261123')]
import train_occupancy as td
from train_offline_q import load_data

td.DEVICE='cpu'
data=REPO/'outputs/failure_shoes_20261129/place_dual_shoes'
payload=torch.load(data/'models/d.pt',map_location='cpu',weights_only=False)
norm=payload['normalization']
d=td.mlp(1550).eval()
d.load_state_dict(payload['model'])

def historical_shoes_rewards(model,row,norm):
    with torch.no_grad():
        x=td.state_input(td.tensor(row['features']),td.tensor(row['state']),norm)
        return model(x).flatten().sigmoid().cpu().numpy()

td.rewards=historical_shoes_rewards
split=json.loads((data/'split.json').read_text())
for name in ('train','validation'):
    rows=[]
    for seed in split[name]:
        with np.load(data/'data'/f'{seed}_sft.npz') as z:
            rows.append(dict(features=z['query_features'],state=z['query_state'],
                             actions=z['actions'],
                             time=(1-z['steps'][:,None]/int(z['limit'])).astype('f')))
    expected=td.transition_batch(rows,d,norm)
    actual=load_data(data,split[name],d,norm,'cpu')
    errors={}
    for old,new in (('reward','reward'),('return','ret'),('features','feat'),
                    ('state','state'),('actions','action'),('time','time'),
                    ('next_index','next'),('done','done')):
        a,b=expected[old],actual[new]
        assert a.shape==b.shape
        if old=='done':
            assert torch.equal(a.bool(),b.bool())
            errors[old]=0
        else:
            errors[old]=float((a-b).abs().max())
            assert errors[old]<1e-5,(name,old,errors[old])
    print(name,'transitions',len(actual['reward']),'max_abs_errors',errors)
print('historical shoes D50 transition equivalence verified')
