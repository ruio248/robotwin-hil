"""Evaluate frozen and stride-ablated discriminators on archived states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from d_stride_ablation import Net, ROOT, TRACE


RESULTS = Path(__file__).resolve().parents[2] / 'results'
EXTRA = Path('/hdd/robotwin-hil-worktrees/advantage-dstride-source/extra_train.json')
SOURCE_DATA = EXTRA.parent / 'data'


def model(path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    network = Net().eval()
    weights = payload['model']
    if '0.weight' in weights:
        weights = {f'net.{key}': value for key, value in weights.items()}
    network.load_state_dict(weights)
    return network, payload['normalization']


def score(network, norm, features, states):
    normalized = (states - np.asarray(norm['state_mean'])) / np.asarray(norm['state_scale'])
    inputs = torch.from_numpy(np.concatenate((features, normalized), axis=1)).float()
    with torch.no_grad():
        return network(inputs).sigmoid().numpy()


def auc(labels, scores):
    return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None


def evaluate_group(network, norm, ids, intermediate):
    records = []
    for seed in ids:
        source = ROOT / 'data' / f'{seed}_sft.npz'
        if not source.exists():
            source = SOURCE_DATA / f'{seed}_sft.npz'
        with np.load(source) as query:
            success = bool(query['success'])
            query_scores = score(network, norm, query['query_features'][:-1], query['query_state'][:-1])
            steps = query['steps'][:-1].copy()
            records.append(dict(seed=seed, failure=int(not success), kind='query',
                                steps=steps.tolist(), scores=query_scores.tolist()))
        if intermediate:
            with np.load(TRACE / f'{seed}_full.npz') as trace:
                indices = np.arange(0, len(trace['features']) - 1, 2)
                mid = indices[indices % 10 != 0]
                mid_scores = score(network, norm, trace['features'][mid], trace['state'][mid])
                records.append(dict(seed=seed, failure=int(not success), kind='intermediate',
                                    steps=mid.tolist(), scores=mid_scores.tolist()))
    return records


def summarize(records):
    output = {}
    for kind in sorted(set(row['kind'] for row in records)):
        rows = [row for row in records if row['kind'] == kind]
        labels = [row['failure'] for row in rows for _ in row['scores']]
        scores = [score for row in rows for score in row['scores']]
        clipped = np.clip(scores, 1e-7, 1-1e-7)
        losses = -(np.asarray(labels)*np.log(clipped)+(1-np.asarray(labels))*np.log(1-clipped))
        episode_losses = []
        for row in rows:
            p = np.clip(row['scores'], 1e-7, 1-1e-7)
            episode_losses.append(float(np.mean(-row['failure']*np.log(p)-(1-row['failure'])*np.log(1-p))))
        output[kind] = dict(state_auc=auc(labels, scores),
                            state_bce=float(np.mean(losses)),
                            episode_balanced_bce=float(np.mean(episode_losses)),
                            mean_score_success=float(np.mean([s for s, y in zip(scores, labels) if y == 0])),
                            mean_score_failure=float(np.mean([s for s, y in zip(scores, labels) if y == 1])),
                            score_quantiles=np.quantile(scores,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
                            saturation_fraction=float(np.mean((np.asarray(scores) < .01) | (np.asarray(scores) > .99))),
                            states=len(scores), episodes=len(rows))
        for limit in (1, 50, 100, 200):
            subset = [(row['failure'], float(np.mean([s for t, s in zip(row['steps'], row['scores']) if t < limit])))
                      for row in rows if any(t < limit for t in row['steps'])]
            output[kind][f'prefix_{limit}_episode_auc'] = auc([x[0] for x in subset], [x[1] for x in subset])
            output[kind][f'prefix_{limit}_episodes'] = len(subset)
    return output


def main(seed):
    output_dir = RESULTS / f'd_stride_seed{seed}'
    split = json.loads((ROOT / 'split.json').read_text())
    heldout = json.loads(EXTRA.read_text())
    output = {}
    paths = dict(old=ROOT / 'models/d.pt', str10=output_dir / 'd_stride10.pt',
                 str2=output_dir / 'd_stride2.pt')
    for name, path in paths.items():
        network, norm = model(path)
        train = evaluate_group(network, norm, split['train'], False)
        validation = evaluate_group(network, norm, split['validation'], False)
        test = evaluate_group(network, norm, heldout, True)
        train_metrics = summarize(train)
        validation_metrics = summarize(validation)
        output[name] = dict(checkpoint=str(path), train=train_metrics,
                            validation=validation_metrics, heldout=summarize(test),
                            train_validation_bce_gap=validation_metrics['query']['state_bce']-train_metrics['query']['state_bce'])
    (output_dir / 'early_intermediate_evaluation.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    main(parser.parse_args().seed)
