"""Train the shoes EGR-only geometric risk score after Phase 3 cache validation.

Run as ``python -m experiments.active_enhanced_sampling_20261203.train_geometry``.
This model learns expert-distance ranking only; its scores are not Bellman Q.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .failure_models import FailureQ
from .geometry_data import load_geometry_rows
from .geometry_training import geometry_diagnostics, train_geometry_step


CHECKPOINT_STEPS = (1000, 3000, 5000, 10000)
BATCH_OBSERVATIONS = 32


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select_geometry_step(curve):
    if not curve:
        raise ValueError('No completed geometry checkpoints')
    return min(curve, key=lambda row: (row['validation']['loss'], row['step']))['step']


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def tensor_data(raw, device):
    return {key: torch.as_tensor(raw[key], dtype=torch.float32, device=device)
            for key in ('features', 'state', 'actions', 'remaining_time', 'distances')}


def train(args):
    if args.seed not in (1042, 2042, 3042):
        raise ValueError('Only the three protocol seeds are allowed')
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    assets = json.loads(args.asset_manifest.read_text())
    cache = json.loads(args.cache_manifest.read_text())
    q_path = Path(assets['shoes']['selected_mc_q'])
    if sha256(q_path) != assets['shoes']['selected_mc_q_sha256']:
        raise ValueError('Shoes MC Q normalization source changed')
    if cache['train_episodes'] != 50 or cache['validation_episodes'] != 20:
        raise ValueError('Expert geometry split changed')
    norm = torch.load(q_path, map_location='cpu', weights_only=False)['normalization']
    action_scale = np.asarray(norm['action_scale'], dtype=np.float32)
    if hashlib.sha256(action_scale.tobytes()).hexdigest() != cache['action_scale_sha256']:
        raise ValueError('Expert distance scale differs from shoes MC Q normalization')
    delta = float(cache['delta'])
    if not np.isfinite(delta) or delta < 0:
        raise ValueError('Invalid training-only geometry margin')
    training = tensor_data(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'train'), device)
    validation = tensor_data(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'validation'), device)
    model = FailureQ(norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    output = args.output / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    source_hashes = dict(asset_manifest=sha256(args.asset_manifest),
                         cache_manifest=sha256(args.cache_manifest),
                         normalization_checkpoint=sha256(q_path))
    latest = output / 'latest.pt'
    curve_path = output / 'curve.json'
    start_step = 0
    previous_elapsed = 0.0
    curve = []
    if latest.is_file():
        saved = torch.load(latest, map_location=device, weights_only=False)
        if (saved['kind'] != 'egr_only' or saved['seed'] != args.seed
                or saved['source_hashes'] != source_hashes or saved['delta'] != delta):
            raise ValueError('Saved geometry run has different frozen sources or settings')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['rng_cuda'], device)
        curve = json.loads(curve_path.read_text())
        start_step = int(saved['step'])
        previous_elapsed = float(saved['elapsed_seconds'])
        if not curve or curve[-1]['step'] != start_step:
            raise ValueError('Geometry checkpoint and curve disagree')
    began = time.perf_counter()
    for step in range(start_step + 1, 10001):
        indexes = torch.randint(len(training['features']), (BATCH_OBSERVATIONS,), device=device)
        batch = {key: value[indexes] for key, value in training.items()}
        loss = train_geometry_step(model, optimizer, batch, delta)
        if step in CHECKPOINT_STEPS:
            row = dict(step=step, batch_loss=loss,
                       train=geometry_diagnostics(model, training, delta),
                       validation=geometry_diagnostics(model, validation, delta),
                       elapsed_seconds=previous_elapsed + time.perf_counter() - began)
            curve.append(row)
            payload = dict(kind='egr_only', seed=args.seed, step=step, delta=delta,
                           batch_observations=BATCH_OBSERVATIONS, source_hashes=source_hashes,
                           normalization=norm, model=model.state_dict(),
                           optimizer=optimizer.state_dict(), rng_cpu=torch.get_rng_state(),
                           rng_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                           elapsed_seconds=row['elapsed_seconds'])
            atomic_checkpoint(output / f'checkpoint_{step}.pt', payload)
            atomic_checkpoint(latest, payload)
            atomic_json(curve_path, curve)
            print(json.dumps(row), flush=True)
    selected_step = select_geometry_step(curve)
    atomic_json(output / 'heldout_selection.json', dict(kind='egr_only', seed=args.seed,
                step=selected_step, checkpoint=str(output / f'checkpoint_{selected_step}.pt'),
                rule='minimum held-out expert geometry pairwise softplus loss',
                validation=next(row['validation'] for row in curve if row['step'] == selected_step)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    train(parser.parse_args())
