"""Score frozen shoes Failure Q/V or EGR-only checkpoints on original Oracle pools."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .failure_models import FailureQ, FailureV


AUDIT = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
BASE = AUDIT / 'outputs/offline_q_oracle_benchmark_20261130'
METRICS = Path(__file__).resolve().parents[2] / 'stage_report/expert_support/2026-12-02-data-filtering-q/code'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_development_lock(path, checkpoint, saved, anchor_plan_sha256):
    """Require a frozen Development result for the exact Final checkpoint."""
    lock = json.loads(Path(path).read_text())
    dev_path = Path(lock['development_result'])
    if sha256(dev_path) != lock['development_result_sha256']:
        raise ValueError('Development result changed after selection lock')
    development = json.loads(dev_path.read_text())
    expected = dict(kind=saved['kind'], seed=saved['seed'], step=saved['step'],
                    checkpoint_sha256=sha256(checkpoint),
                    anchor_plan_sha256=anchor_plan_sha256)
    if (development.get('stage') != 'development'
            or development.get('anchor_count') != 8
            or any(development.get(key) != value for key, value in expected.items())
            or any(lock.get(key) != value for key, value in expected.items())
            or not lock.get('selection_rule')):
        raise ValueError('Development lock does not match this Final checkpoint')
    return lock


def validate_egr_checkpoint(saved, manifest_path, cache_manifest_path):
    if saved.get('kind') != 'egr_only':
        raise ValueError('Expected an EGR-only checkpoint')
    manifest_path = Path(manifest_path)
    cache_manifest_path = Path(cache_manifest_path)
    assets = json.loads(manifest_path.read_text())
    cache = json.loads(cache_manifest_path.read_text())
    q_path = Path(assets['shoes']['selected_mc_q'])
    expected = dict(asset_manifest=sha256(manifest_path),
                    cache_manifest=sha256(cache_manifest_path),
                    normalization_checkpoint=sha256(q_path))
    if (cache['source_asset_manifest_sha256'] != expected['asset_manifest']
            or assets['shoes']['selected_mc_q_sha256'] != expected['normalization_checkpoint']
            or saved.get('source_hashes') != expected):
        raise ValueError('EGR checkpoint, expert cache, or normalization source changed')


def validate_supervised_egr_checkpoint(saved, manifest_path, cache_manifest_path):
    if saved.get('kind') not in ('mc_egr', 'failure_egr'):
        raise ValueError('Expected supervised EGR checkpoint')
    manifest_path = Path(manifest_path)
    cache_manifest_path = Path(cache_manifest_path)
    assets = json.loads(manifest_path.read_text())
    cache = json.loads(cache_manifest_path.read_text())
    shoes = assets['shoes']
    q_path = Path(shoes['selected_mc_q'])
    d_path = Path(shoes['frozen_d'])
    expected = dict(asset_manifest=sha256(manifest_path),
                    cache_manifest=sha256(cache_manifest_path),
                    normalization_checkpoint=sha256(q_path),
                    frozen_discriminator=sha256(d_path))
    if (cache['source_asset_manifest_sha256'] != expected['asset_manifest']
            or shoes['selected_mc_q_sha256'] != expected['normalization_checkpoint']
            or shoes['frozen_d_sha256'] != expected['frozen_discriminator']
            or saved.get('source_hashes') != expected):
        raise ValueError('Supervised EGR checkpoint, cache, D, or normalization source changed')


def validate_mc_control_checkpoint(saved, checkpoint, manifest_path, control_audit_path):
    """Bind an existing 10k MC-only control to the D100 split and D normalization."""
    if saved.get('method') != 'mc' or saved.get('step') != 10000:
        raise ValueError('Matched control must be an original 10k MC checkpoint')
    assets = json.loads(Path(manifest_path).read_text())['shoes']
    audit = json.loads(Path(control_audit_path).read_text())
    source_script = Path(audit['source_training_script'])
    if sha256(source_script) != audit['source_training_script_sha256']:
        raise ValueError('Matched MC control training script changed')
    matching = [row for row in audit['checkpoints'] if row['seed'] == saved['seed']]
    if len(matching) != 1:
        raise ValueError('Matched MC control seed is not unique in audit')
    row = matching[0]
    if (Path(row['checkpoint']).resolve() != Path(checkpoint).resolve()
            or row['checkpoint_sha256'] != sha256(checkpoint)):
        raise ValueError('Matched MC control checkpoint changed')
    train_ids = {int(seed) for seed, record in assets['d100_source'].items()
                 if record['split'] == 'train'}
    validation_ids = {int(seed) for seed, record in assets['d100_source'].items()
                      if record['split'] == 'validation'}
    if (set(saved['train_ids']) != train_ids or set(saved['validation_ids']) != validation_ids
            or train_ids & validation_ids):
        raise ValueError('Matched MC control D100 episode split changed')
    d_path = Path(assets['frozen_d'])
    if sha256(d_path) != assets['frozen_d_sha256']:
        raise ValueError('Matched MC control discriminator changed')
    d_norm = torch.load(d_path, map_location='cpu', weights_only=False)['normalization']
    for key in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
        if not np.array_equal(np.asarray(saved['normalization'][key]), np.asarray(d_norm[key])):
            raise ValueError(f'Matched MC control normalization differs: {key}')


@torch.inference_mode()
def score_items(model, items, kind):
    if kind not in ('q', 'v'):
        raise ValueError(f'Unknown failure model kind: {kind}')
    device = next(model.parameters()).device
    output = []
    for item in items:
        actions = np.asarray(item['chunks'], dtype=np.float32)
        if actions.ndim != 3 or actions.shape[1:] != (10, 14):
            raise ValueError('Oracle actions must be H10 14D chunks')
        count = len(actions)
        batch_size = count if kind == 'q' else 1
        features = torch.as_tensor(item['features'], device=device, dtype=torch.float32).reshape(1, -1).expand(batch_size, -1)
        state = torch.as_tensor(item['state'], device=device, dtype=torch.float32).reshape(1, -1).expand(batch_size, -1)
        time = torch.full((batch_size, 1), float(item['time']), device=device)
        if kind == 'q':
            result = model(features, state, torch.as_tensor(actions, device=device), time)
            scores = result.detach().cpu().numpy().astype(float)
        else:
            result = model(features, state, time)
            scores = np.full(count, float(result.item()), dtype=float)
        if scores.shape != (count,) or not np.isfinite(scores).all():
            raise ValueError('Failure model produced invalid Oracle scores')
        output.append(scores)
    return output


def mask_state_only_selection(metrics):
    """A state-only score cannot choose among actions at the same anchor."""
    masked = dict(metrics)
    for key in ('max_failure_rate', 'min_failure_rate', 'failure_selection_gain',
                'max_minus_min_failure', 'top4_failure_rate', 'top8_failure_rate',
                'qd_selection_gain', 'qd_selection_regret', 'max_index', 'min_index',
                'first_half_max_failure', 'second_half_max_failure',
                'first_half_failure_gain', 'second_half_failure_gain'):
        if key in masked:
            masked[key] = None
    return masked


def evaluate(args):
    started = time.perf_counter()
    manifest = json.loads(args.manifest.read_text())
    oracle = manifest['oracle']
    plan_path = Path(oracle['anchor_plan'])
    if sha256(plan_path) != oracle['anchor_plan_sha256']:
        raise ValueError('Oracle anchor plan changed')
    sys.path.insert(0, str(BASE))
    sys.path.insert(0, str(METRICS))
    from evaluate_oracle import load_anchor
    from oracle_metrics import macro, score_anchor

    plan = json.loads(plan_path.read_text())
    anchors = [row for row in plan['anchors'] if row['split'] == args.stage]
    if len(anchors) != (8 if args.stage == 'development' else 4):
        raise ValueError('Oracle split no longer has the frozen anchor count')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if args.kind == 'mc_control':
        if args.control_audit is None:
            raise ValueError('Matched MC control Oracle scoring requires --control-audit')
        validate_mc_control_checkpoint(saved, args.checkpoint, args.manifest, args.control_audit)
        saved['kind'] = 'mc_control'
    elif args.kind in ('egr', 'mc_egr', 'failure_egr'):
        if args.cache_manifest is None:
            raise ValueError('EGR Oracle scoring requires --cache-manifest')
        if args.kind == 'egr':
            validate_egr_checkpoint(saved, args.manifest, args.cache_manifest)
        else:
            if saved['kind'] != args.kind:
                raise ValueError('Supervised EGR Oracle kind differs from checkpoint')
            validate_supervised_egr_checkpoint(saved, args.manifest, args.cache_manifest)
    elif saved['kind'] != args.kind or saved['source_hash'] != sha256(args.manifest):
        raise ValueError('Failure checkpoint source or kind changed')
    if args.stage == 'final':
        validate_development_lock(args.development_lock, args.checkpoint, saved,
                                  oracle['anchor_plan_sha256'])
    items = [load_anchor(row) for row in anchors]
    model = FailureV(saved['normalization']) if args.kind == 'v' else FailureQ(saved['normalization'])
    model.load_state_dict(saved['model'])
    model.eval()
    scores = score_items(model, items, 'v' if args.kind == 'v' else 'q')
    rows = []
    for item, q in zip(items, scores):
        metrics = score_anchor(q, item['returns'], item['failures'])
        if args.kind == 'v':
            metrics = mask_state_only_selection(metrics)
        rows.append(dict(scene_seed=item['anchor']['scene_seed'],
                         query_index=item['anchor']['query_index'],
                         split=args.stage, metrics=metrics,
                         score_logits=q.tolist(),
                         oracle_qd=item['returns'].mean(1).tolist(),
                         oracle_qf=item['failures'].mean(1).tolist()))
    result = dict(stage=args.stage, kind=saved['kind'], seed=saved['seed'], step=saved['step'],
                  checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                  anchor_plan_sha256=oracle['anchor_plan_sha256'],
                  anchor_count=len(rows), candidate_count=32, continuation_count=8,
                  summary=macro([row['metrics'] for row in rows]), anchors=rows,
                  elapsed_seconds=time.perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(stage=args.stage, kind=args.kind, seed=saved['seed'],
                          anchors=len(rows), output=str(args.output))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--stage', choices=('development', 'final'), required=True)
    parser.add_argument('--kind', choices=('q', 'v', 'egr', 'mc_egr', 'failure_egr', 'mc_control'), required=True)
    parser.add_argument('--cache-manifest', type=Path)
    parser.add_argument('--control-audit', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development-lock', type=Path)
    parsed = parser.parse_args()
    if parsed.stage == 'final' and parsed.development_lock is None:
        parser.error('--development-lock is required for final')
    evaluate(parsed)
