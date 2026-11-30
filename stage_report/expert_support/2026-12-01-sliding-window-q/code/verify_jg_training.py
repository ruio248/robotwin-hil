"""Validate all fixed-budget Stride2 SARSA checkpoints and write completion proof."""
import argparse
import json

import torch

from dataset import OUT, digest

STEPS=(1000,3000,5000,10000)
SEEDS=(1042,2042,3042)


def verify_seed(seed,statistics):
    folder=OUT/'training/stride2'/str(seed)
    curve_file=folder/'curve.json'
    curve=json.loads(curve_file.read_text())
    if [row['step'] for row in curve]!=list(STEPS):
        raise ValueError(f'Incomplete fixed-budget curve: {seed}')
    manifest_file=folder/'training_manifest.json'
    manifest=json.loads(manifest_file.read_text())
    if (manifest['seed']!=seed or manifest['stride']!=2 or manifest['updates']!=10000 or
            manifest['train_dataset_sha256']!=statistics['dataset_sha256']):
        raise ValueError(f'Training manifest differs: {seed}')
    checkpoints={}
    for step in STEPS:
        path=folder/f'q_{step}.pt'
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if (payload['seed']!=seed or payload['stride']!=2 or payload['step']!=step or
                payload['method']!='sarsa_style' or
                payload['dataset_sha256']!=statistics['dataset_sha256']):
            raise ValueError(f'Checkpoint metadata differs: {path}')
        if not all(torch.isfinite(value).all() for value in payload['model'].values()):
            raise ValueError(f'Nonfinite Q checkpoint: {path}')
        checkpoints[str(step)]=digest(path)
    return dict(seed=seed,curve_sha256=digest(curve_file),
                training_manifest_sha256=digest(manifest_file),checkpoints_sha256=checkpoints,
                validation_mc_mse_10000=curve[-1]['validation']['mc_mse'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args()
    stats=json.loads((OUT/'datasets/d100_stride2_statistics.json').read_text())
    if digest(OUT/'datasets/d100_stride2.npz')!=stats['dataset_sha256']:
        raise ValueError('Training dataset changed')
    selected=(args.seed,) if args.seed else SEEDS
    records=[verify_seed(seed,stats) for seed in selected]
    if args.seed is None:
        result=dict(stride=2,updates=10000,seeds=list(SEEDS),
                    dataset_sha256=stats['dataset_sha256'],records=records)
        (OUT/'TRAINING_COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
