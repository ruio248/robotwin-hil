"""Diagnostic only: score D50 checkpoints on the two historical Oracle pilots."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO/'experiments/support_three_tasks_20261123'),
              str(REPO/'experiments/occupancy_cup_20261125')]
from score_outcomes import encode_views,load_encoder
from train_occupancy import CAMERAS,STATE
from train_offline_q import Q

PILOT=REPO/'outputs/oracle_shoes_20261129'
TRACE=REPO/'outputs/sft_repeat50_key20261128/place_dual_shoes/trace'
manifest=json.loads((TRACE/'manifest.json').read_text())
encoder=load_encoder(Path('/home/ruio/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'),
                     'imagenet','cpu')
anchors=[]
for seed,j in ((100001,5),(100002,7)):
    episode=next(row for row in manifest['episodes'] if row['scene_seed']==seed)
    file=TRACE/episode['directory']/f'query_{j:04d}.npz'
    with np.load(file) as z:
        state=np.concatenate([z['state_'+key] for key in STATE]).astype('f')
        rgb=np.stack([z['rgb_'+key] for key in CAMERAS])
    feature=encode_views(encoder,[[rgb[i]] for i in range(3)],'cpu')[0].astype('f')
    with np.load(PILOT/str(seed)/'pool.npz') as z:
        chunks=z['chunks'].astype('f')
    oracle=np.array([np.mean([json.loads((PILOT/str(seed)/'branches'/str(stream)/f'{i}.json').read_text())['return']
                              for stream in (701001,701002,701003,701004)]) for i in range(32)])
    anchors.append(dict(seed=seed,j=j,feature=feature,state=state,chunks=chunks,oracle=oracle))

scores={}
for method in ('sarsa','mc','td5','iql'):
    for seed in (1042,2042,3042):
        for step in (1000,3000,5000,10000):
            path=ROOT/'jg_runs'/method/'50'/str(seed)/f'q_{step}.pt'
            payload=torch.load(path,map_location='cpu',weights_only=False)
            model=Q(payload['normalization']).eval()
            model.load_state_dict(payload['model'])
            result={}
            with torch.inference_mode():
                for anchor in anchors:
                    q=model(torch.from_numpy(anchor['feature']).repeat(32,1),
                            torch.from_numpy(anchor['state']).repeat(32,1),
                            torch.from_numpy(anchor['chunks']),
                            torch.full((32,1),1-anchor['j']/60,dtype=torch.float32)).numpy()
                    oracle=anchor['oracle']
                    result[str(anchor['seed'])]=dict(
                        relative_mse=float(np.mean(((q-q.mean())-(oracle-oracle.mean()))**2)),
                        spearman=float(spearmanr(q,oracle).statistic),
                        selection_gain=float(oracle[int(q.argmax())]-oracle.mean()),
                        q_range=float(np.ptp(q)),oracle_range=float(np.ptp(oracle)))
            scores[f'{method}/seed{seed}/step{step}']=result

out=dict(note='Historical pilot only: two states, four continuation seeds; excluded from model selection and final Oracle benchmark.',models=scores)
(ROOT/'historical_pilot_d50_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
for method in ('sarsa','mc','td5','iql'):
    cells=[(step,float(np.mean([scores[f'{method}/seed{seed}/step{step}'][str(a['seed'])]['relative_mse']
                           for seed in (1042,2042,3042) for a in anchors]))) for step in (1000,3000,5000,10000)]
    print(method,cells)
