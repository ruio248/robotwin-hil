"""Evaluate both shared-critic heads and their fixed within-pool rank fusion."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .dual_head import DualHead, equal_rank_risk
from .failure_oracle import BASE, METRICS, sha256, validate_development_lock


@torch.inference_mode()
def score_items(model, items):
    result = []
    for item in items:
        actions = np.asarray(item['chunks'], dtype=np.float32)
        if actions.shape != (32, 10, 14):
            raise ValueError('Dual-head Oracle requires the original K32 H10 pool')
        features = torch.as_tensor(item['features'], dtype=torch.float32).reshape(1, -1).expand(32, -1)
        state = torch.as_tensor(item['state'], dtype=torch.float32).reshape(1, -1).expand(32, -1)
        time = torch.full((32, 1), float(item['time']))
        mc, failure = model(features, state, torch.as_tensor(actions), time)
        scores = dict(mc=mc, failure=failure,
                      fusion=equal_rank_risk(mc, failure))
        if not all(torch.isfinite(value).all() for value in scores.values()):
            raise ValueError('Dual-head Oracle produced nonfinite scores')
        result.append({key: value.numpy().astype(float) for key, value in scores.items()})
    return result


def evaluate(args):
    started = time.perf_counter()
    assets = json.loads(args.manifest.read_text())
    oracle = assets['oracle']
    plan_path = Path(oracle['anchor_plan'])
    if sha256(plan_path) != oracle['anchor_plan_sha256']:
        raise ValueError('Frozen Oracle plan changed')
    cache = json.loads(args.cache_manifest.read_text())
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if (saved['kind'] not in ('dual_no_egr', 'full') or saved['step'] != 10000
            or saved['source_hashes'] != dict(
                asset_manifest=sha256(args.manifest), cache_manifest=sha256(args.cache_manifest),
                normalization_checkpoint=assets['shoes']['selected_mc_q_sha256'],
                frozen_discriminator=assets['shoes']['frozen_d_sha256'])
            or cache['source_asset_manifest_sha256'] != sha256(args.manifest)):
        raise ValueError('Dual-head checkpoint sources, step, or type changed')
    for key, path in (('selected_mc_q_sha256', assets['shoes']['selected_mc_q']),
                      ('frozen_d_sha256', assets['shoes']['frozen_d'])):
        if sha256(path) != assets['shoes'][key]:
            raise ValueError('Frozen shoes source changed')
    if args.stage == 'final':
        validate_development_lock(args.development_lock, args.checkpoint, saved,
                                  oracle['anchor_plan_sha256'])
    sys.path.insert(0, str(BASE)); sys.path.insert(0, str(METRICS))
    from evaluate_oracle import load_anchor
    from oracle_metrics import macro, score_anchor
    plan = json.loads(plan_path.read_text())
    anchors = [row for row in plan['anchors'] if row['split'] == args.stage]
    if len(anchors) != (8 if args.stage == 'development' else 4):
        raise ValueError('Frozen Oracle split changed')
    items = [load_anchor(row) for row in anchors]
    model = DualHead(saved['normalization'])
    model.load_state_dict(saved['model']); model.eval()
    scores = score_items(model, items)
    rows = []
    for item, score in zip(items, scores):
        rows.append(dict(scene_seed=item['anchor']['scene_seed'],
                         query_index=item['anchor']['query_index'], split=args.stage,
                         metrics={key: score_anchor(value, item['returns'], item['failures'])
                                  for key, value in score.items()},
                         scores={key: value.tolist() for key, value in score.items()},
                         oracle_qd=item['returns'].mean(1).tolist(),
                         oracle_qf=item['failures'].mean(1).tolist()))
    result = dict(stage=args.stage, kind=saved['kind'], seed=saved['seed'], step=saved['step'],
                  checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                  anchor_plan_sha256=oracle['anchor_plan_sha256'], anchor_count=len(rows),
                  candidate_count=32, continuation_count=8,
                  summary={key: macro([row['metrics'][key] for row in rows])
                           for key in ('mc', 'failure', 'fusion')}, anchors=rows,
                  elapsed_seconds=time.perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n'); temporary.replace(args.output)
    print(json.dumps(dict(stage=args.stage, kind=saved['kind'], seed=saved['seed'],
                          anchors=len(rows), output=str(args.output))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--stage', choices=('development', 'final'), required=True)
    parser.add_argument('--development-lock', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parsed = parser.parse_args()
    if parsed.stage == 'final' and parsed.development_lock is None:
        parser.error('Historical Final requires a Development lock')
    evaluate(parsed)
