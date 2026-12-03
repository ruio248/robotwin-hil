"""Train shoes MC-D+EGR or Failure-Q+EGR from frozen executed and expert data."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .failure_data import load_failure_rows
from .failure_models import FailureQ
from .geometry_data import load_geometry_rows
from .geometry_training import geometry_diagnostics
from .joint_training import failure_egr_loss, mc_egr_loss
from .supervision_data import load_supervision_rows


SEEDS = (1042, 2042, 3042)
CHECKPOINT_STEPS = (1000, 3000, 5000, 10000)
SUPERVISED_BATCH = 256
GEOMETRY_OBSERVATIONS = 32
LAMBDA_GEOMETRY = 0.1


class RiskView(nn.Module):
    def __init__(self, model, negate):
        super().__init__()
        self.model = model
        self.negate = negate

    def forward(self, features, state, actions, remaining_time):
        scores = self.model(features, state, actions, remaining_time)
        return -scores if self.negate else scores


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def as_tensors(raw, keys, device):
    return {key: torch.as_tensor(raw[key], dtype=torch.float32, device=device) for key in keys}


def supervised_metrics(model, data, kind):
    with torch.inference_mode():
        scores = model(data['features'], data['state'], data['actions'],
                       data['remaining_time'][:, None])
        if kind == 'mc_egr':
            mse = F.mse_loss(scores, data['mc_return'])
            return dict(mc_rmse=float(mse.sqrt()), mc_mse=float(mse),
                        prediction_mean=float(scores.mean()),
                        prediction_std=float(scores.std()))
        bce = F.binary_cross_entropy_with_logits(scores, data['failure'])
        predicted = scores.sigmoid()
        return dict(bce=float(bce),
                    observed_failure=float(data['failure'].mean()),
                    predicted_failure=float(predicted.mean()),
                    prediction_std=float(predicted.std()))


def run(args):
    if args.seed not in SEEDS or args.kind not in ('mc_egr', 'failure_egr'):
        raise ValueError('Expected one fixed seed and supervised EGR kind')
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    assets = json.loads(args.asset_manifest.read_text())
    cache = json.loads(args.cache_manifest.read_text())
    if cache['source_asset_manifest_sha256'] != sha256(args.asset_manifest):
        raise ValueError('Geometry cache differs from frozen shoes assets')
    q_path = Path(assets['shoes']['selected_mc_q'])
    d_path = Path(assets['shoes']['frozen_d'])
    if sha256(q_path) != assets['shoes']['selected_mc_q_sha256'] or sha256(d_path) != assets['shoes']['frozen_d_sha256']:
        raise ValueError('Frozen shoes normalization source or D changed')
    q_norm = torch.load(q_path, map_location='cpu', weights_only=False)['normalization']
    d_norm = torch.load(d_path, map_location='cpu', weights_only=False)['normalization']
    for key in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
        if not np.array_equal(np.asarray(q_norm[key]), np.asarray(d_norm[key])):
            raise ValueError(f'MC Q and frozen D normalization differ: {key}')
    action_scale = np.asarray(q_norm['action_scale'], dtype=np.float32)
    if hashlib.sha256(action_scale.tobytes()).hexdigest() != cache['action_scale_sha256']:
        raise ValueError('EGR cache uses different action distance normalization')
    delta = float(cache['delta'])
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('EGR margin must be positive and training-defined')
    if args.kind == 'mc_egr':
        raw_train = load_supervision_rows(args.asset_manifest, 'train', device=device)
        raw_validation = load_supervision_rows(args.asset_manifest, 'validation', device=device)
        supervised_keys = ('features', 'state', 'actions', 'remaining_time', 'mc_return')
    else:
        raw_train = load_failure_rows(args.asset_manifest, 'train')
        raw_validation = load_failure_rows(args.asset_manifest, 'validation')
        supervised_keys = ('features', 'state', 'actions', 'remaining_time', 'failure')
    if len(set(raw_train['episode_ids']) & set(raw_validation['episode_ids'])):
        raise ValueError('Executed train and validation episodes overlap')
    training = as_tensors(raw_train, supervised_keys, device)
    validation = as_tensors(raw_validation, supervised_keys, device)
    geometry_keys = ('features', 'state', 'actions', 'remaining_time', 'distances')
    geometry = as_tensors(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'train'),
                          geometry_keys, device)
    geometry_validation = as_tensors(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'validation'),
                                     geometry_keys, device)
    model = FailureQ(q_norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    root = args.output / args.kind / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    source_hashes = dict(asset_manifest=sha256(args.asset_manifest),
                         cache_manifest=sha256(args.cache_manifest),
                         normalization_checkpoint=sha256(q_path),
                         frozen_discriminator=sha256(d_path))
    latest = root / 'latest.pt'
    curve_path = root / 'curve.json'
    begin = 0
    previous_elapsed = 0.
    curve = []
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        if (saved['kind'] != args.kind or saved['seed'] != args.seed
                or saved['source_hashes'] != source_hashes
                or saved['lambda_geometry'] != LAMBDA_GEOMETRY or saved['delta'] != delta):
            raise ValueError('Supervised EGR run sources or settings changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['rng_cuda'], device)
        begin = int(saved['step'])
        previous_elapsed = float(saved['elapsed_seconds'])
        curve = json.loads(curve_path.read_text())
        if not curve or curve[-1]['step'] != begin:
            raise ValueError('Supervised EGR checkpoint and curve disagree')
    started = time.perf_counter()
    objective = mc_egr_loss if args.kind == 'mc_egr' else failure_egr_loss
    for step in range(begin + 1, 10001):
        executed_index = torch.randint(len(training['features']), (SUPERVISED_BATCH,), device=device)
        geometry_index = torch.randint(len(geometry['features']), (GEOMETRY_OBSERVATIONS,), device=device)
        executed_batch = {key: value[executed_index] for key, value in training.items()}
        geometry_batch = {key: value[geometry_index] for key, value in geometry.items()}
        losses = objective(model, executed_batch, geometry_batch, delta, LAMBDA_GEOMETRY)
        optimizer.zero_grad(set_to_none=True)
        losses['total'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in CHECKPOINT_STEPS:
            elapsed = previous_elapsed + time.perf_counter() - started
            row = dict(step=step, batch_total_loss=float(losses['total'].detach()),
                       batch_supervised_loss=float(losses['mc' if args.kind == 'mc_egr' else 'failure'].detach()),
                       batch_geometry_loss=float(losses['geometry'].detach()),
                       train=supervised_metrics(model, training, args.kind),
                       validation=supervised_metrics(model, validation, args.kind),
                       geometry_train=geometry_diagnostics(RiskView(model, args.kind == 'mc_egr'), geometry, delta),
                       geometry_validation=geometry_diagnostics(RiskView(model, args.kind == 'mc_egr'), geometry_validation, delta),
                       elapsed_seconds=elapsed)
            curve.append(row)
            payload = dict(kind=args.kind, task='place_dual_shoes', seed=args.seed,
                           step=step, source_hashes=source_hashes,
                           lambda_geometry=LAMBDA_GEOMETRY, delta=delta,
                           supervised_batch=SUPERVISED_BATCH,
                           geometry_observations=GEOMETRY_OBSERVATIONS,
                           normalization=q_norm, model=model.state_dict(),
                           optimizer=optimizer.state_dict(), rng_cpu=torch.get_rng_state(),
                           rng_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                           elapsed_seconds=elapsed)
            atomic_checkpoint(root / f'checkpoint_{step}.pt', payload)
            atomic_checkpoint(latest, payload)
            atomic_json(curve_path, curve)
            print(json.dumps(row), flush=True)
    selected = root / 'checkpoint_10000.pt'
    atomic_json(root / 'selected.json', dict(kind=args.kind, seed=args.seed,
                step=10000, checkpoint=str(selected), checkpoint_sha256=sha256(selected),
                source_hashes=source_hashes,
                selection_rule='fixed 10000-step protocol; no Oracle-based checkpoint tuning',
                validation=curve[-1]['validation'],
                geometry_validation=curve[-1]['geometry_validation']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=('mc_egr', 'failure_egr'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
