"""Apply the historical class and episode balanced validation selection rule."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from d_stride_ablation import Net, ROOT


def main(directory):
    split = json.loads((ROOT/'split.json').read_text())
    historical = json.loads((ROOT/'models/d_metrics.json').read_text())['state']
    episodes = []
    for seed in split['validation']:
        with np.load(ROOT/'data'/f'{seed}_sft.npz') as data:
            episodes.append(dict(seed=seed, features=data['query_features'][:-1].copy(),
                                 state=data['query_state'][:-1].copy(), failure=int(not data['success'])))
    labels = np.concatenate([np.full(len(e['features']),e['failure']) for e in episodes])
    weights = np.concatenate([np.full(len(e['features']),.5/(sum(x['failure']==e['failure'] for x in episodes)*len(e['features']))) for e in episodes])
    report = dict(historical_checkpoint_step=historical['selected'],
                  historical_validation_metrics=next(row['validation'] for row in historical['curve'] if row['step']==historical['selected']),
                  groups={})
    for stride in (10,2):
        metrics_path = directory/f'd_stride{stride}_metrics.json'
        metrics = json.loads(metrics_path.read_text())
        rows = []
        for row in metrics['curve']:
            path = directory/f'd_stride{stride}_{row["step"]}.pt'
            checkpoint = torch.load(path,map_location='cpu',weights_only=False)
            norm = checkpoint['normalization']
            model = Net().eval()
            model.load_state_dict(checkpoint['model'])
            inputs = torch.from_numpy(np.concatenate([
                np.concatenate((e['features'],(e['state']-np.asarray(norm['state_mean']))/np.asarray(norm['state_scale'])),axis=1)
                for e in episodes])).float()
            with torch.no_grad():
                logits = model(inputs).numpy()
            bce = float(np.average(np.logaddexp(0,np.where(labels==1,-logits,logits)),weights=weights))
            auc = float(roc_auc_score(labels,logits,sample_weight=weights))
            rows.append(dict(step=row['step'],validation_balanced_bce=bce,validation_balanced_auc=auc,
                             validation_state_bce=row['validation']['bce'],validation_state_auc=row['validation']['auc']))
        selected = min(rows,key=lambda row:(row['validation_balanced_bce'],row['step']))['step']
        shutil.copyfile(directory/f'd_stride{stride}_{selected}.pt',directory/f'd_stride{stride}.pt')
        report['groups'][f'stride{stride}'] = dict(selected=selected,checkpoints=rows)
        metrics['original_unweighted_selection'] = metrics['selected']
        metrics['selected'] = selected
        metrics['selection_rule'] = 'minimum historical class-and-episode balanced validation BCE'
        metrics_path.write_text(json.dumps(metrics,indent=2)+'\n')
    (directory/'weighted_selection.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,required=True)
    main(parser.parse_args().directory)
