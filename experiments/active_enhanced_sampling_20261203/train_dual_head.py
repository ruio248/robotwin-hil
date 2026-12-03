"""Train fixed 10k shared-backbone shoes critics, with or without EGR."""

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

from .dual_head import DualHead, HeadView
from .geometry import reverse_geometry_loss
from .geometry_data import load_geometry_rows
from .geometry_training import geometry_diagnostics, score_candidate_sets
from .supervision_data import load_supervision_rows
from .train_supervised_egr import as_tensors, atomic_checkpoint, atomic_json, sha256


STEPS = (1000, 3000, 5000, 10000)
SEEDS = (1042, 2042, 3042)
EXECUTED_BATCH = 256
GEOMETRY_OBSERVATIONS = 32
LAMBDA_FAILURE = 1.
LAMBDA_GEOMETRY = .1


def dual_loss(model, executed, geometry, delta, use_geometry):
    mc, failure = model(executed['features'], executed['state'], executed['actions'],
                        executed['remaining_time'][:, None])
    mc_loss = F.mse_loss(mc, executed['mc_return'])
    failure_loss = F.binary_cross_entropy_with_logits(failure, executed['failure'])
    geometry_loss = mc_loss.new_zeros(())
    if use_geometry:
        mc_risk = score_candidate_sets(HeadView(model, 'mc'), geometry['features'],
                                       geometry['state'], geometry['actions'],
                                       geometry['remaining_time'])
        failure_risk = score_candidate_sets(HeadView(model, 'failure'), geometry['features'],
                                            geometry['state'], geometry['actions'],
                                            geometry['remaining_time'])
        geometry_loss = .5 * (reverse_geometry_loss(mc_risk, geometry['distances'], delta)
                              + reverse_geometry_loss(failure_risk, geometry['distances'], delta))
    return dict(total=mc_loss + LAMBDA_FAILURE * failure_loss + LAMBDA_GEOMETRY * geometry_loss,
                mc=mc_loss, failure=failure_loss, geometry=geometry_loss)


@torch.inference_mode()
def supervised_metrics(model, data):
    mc, failure = model(data['features'], data['state'], data['actions'],
                        data['remaining_time'][:, None])
    return dict(mc_rmse=float(F.mse_loss(mc, data['mc_return']).sqrt()),
                failure_bce=float(F.binary_cross_entropy_with_logits(failure, data['failure'])),
                observed_failure=float(data['failure'].mean()),
                predicted_failure=float(failure.sigmoid().mean()))


def run(args):
    if args.seed not in SEEDS:
        raise ValueError('Seed outside frozen three-seed protocol')
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    assets = json.loads(args.asset_manifest.read_text())
    cache = json.loads(args.cache_manifest.read_text())
    shoes = assets['shoes']
    q_path, d_path = Path(shoes['selected_mc_q']), Path(shoes['frozen_d'])
    if (sha256(q_path) != shoes['selected_mc_q_sha256'] or sha256(d_path) != shoes['frozen_d_sha256']
            or cache['source_asset_manifest_sha256'] != sha256(args.asset_manifest)):
        raise ValueError('Frozen shoes asset, D, or geometry cache changed')
    norm = torch.load(q_path, map_location='cpu', weights_only=False)['normalization']
    d_norm = torch.load(d_path, map_location='cpu', weights_only=False)['normalization']
    for key in ('state_mean', 'state_scale', 'action_mean', 'action_scale'):
        if not np.array_equal(np.asarray(norm[key]), np.asarray(d_norm[key])):
            raise ValueError('Shoes Q and D normalization differ')
    action_scale = np.asarray(norm['action_scale'], dtype=np.float32)
    if hashlib.sha256(action_scale.tobytes()).hexdigest() != cache['action_scale_sha256']:
        raise ValueError('Geometry normalization changed')
    delta = float(cache['delta'])
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('Invalid geometry margin')
    keys = ('features', 'state', 'actions', 'remaining_time', 'mc_return', 'failure')
    raw_train = load_supervision_rows(args.asset_manifest, 'train', device=device)
    raw_val = load_supervision_rows(args.asset_manifest, 'validation', device=device)
    if set(raw_train['episode_ids']) & set(raw_val['episode_ids']):
        raise ValueError('D100 train and validation episodes overlap')
    train = as_tensors(raw_train, keys, device)
    val = as_tensors(raw_val, keys, device)
    geo_keys = ('features', 'state', 'actions', 'remaining_time', 'distances')
    geo_train = as_tensors(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'train'), geo_keys, device)
    geo_val = as_tensors(load_geometry_rows(args.asset_manifest, args.cache_manifest, 'validation'), geo_keys, device)
    model = DualHead(norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    kind = 'full' if args.geometry else 'dual_no_egr'
    root = args.output / kind / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    source_hashes = dict(asset_manifest=sha256(args.asset_manifest),
                         cache_manifest=sha256(args.cache_manifest),
                         normalization_checkpoint=sha256(q_path), frozen_discriminator=sha256(d_path))
    curve_path, latest = root / 'curve.json', root / 'latest.pt'
    curve, begin, prior = [], 0, 0.
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        if (saved['kind'] != kind or saved['seed'] != args.seed
                or saved['source_hashes'] != source_hashes or saved['delta'] != delta):
            raise ValueError('Dual-head resume sources or settings changed')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['rng_cuda'], device)
        begin, prior = int(saved['step']), float(saved['elapsed_seconds'])
        curve = json.loads(curve_path.read_text())
        if curve[-1]['step'] != begin:
            raise ValueError('Dual-head checkpoint and curve disagree')
    started = time.perf_counter()
    for step in range(begin + 1, 10001):
        ei = torch.randint(len(train['features']), (EXECUTED_BATCH,), device=device)
        gi = torch.randint(len(geo_train['features']), (GEOMETRY_OBSERVATIONS,), device=device)
        executed = {key: value[ei] for key, value in train.items()}
        geometry = {key: value[gi] for key, value in geo_train.items()}
        losses = dual_loss(model, executed, geometry, delta, args.geometry)
        optimizer.zero_grad(set_to_none=True); losses['total'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in STEPS:
            elapsed = prior + time.perf_counter() - started
            row = dict(step=step, batch_losses={key: float(value.detach()) for key, value in losses.items()},
                       train=supervised_metrics(model, train), validation=supervised_metrics(model, val),
                       geometry_train={head: geometry_diagnostics(HeadView(model, head), geo_train, delta)
                                       for head in ('mc', 'failure')},
                       geometry_validation={head: geometry_diagnostics(HeadView(model, head), geo_val, delta)
                                            for head in ('mc', 'failure')}, elapsed_seconds=elapsed)
            curve.append(row)
            payload = dict(kind=kind, task='place_dual_shoes', seed=args.seed, step=step,
                           source_hashes=source_hashes, normalization=norm,
                           lambda_failure=LAMBDA_FAILURE,
                           lambda_geometry=LAMBDA_GEOMETRY if args.geometry else 0.,
                           supervised_batch=EXECUTED_BATCH,
                           geometry_observations=GEOMETRY_OBSERVATIONS,
                           delta=delta, model=model.state_dict(), optimizer=optimizer.state_dict(),
                           rng_cpu=torch.get_rng_state(),
                           rng_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                           elapsed_seconds=elapsed)
            atomic_checkpoint(root / f'checkpoint_{step}.pt', payload)
            atomic_checkpoint(latest, payload)
            atomic_json(curve_path, curve)
            print(json.dumps(row), flush=True)
    selected = root / 'checkpoint_10000.pt'
    atomic_json(root / 'selected.json', dict(kind=kind, seed=args.seed, step=10000,
                checkpoint=str(selected), checkpoint_sha256=sha256(selected),
                source_hashes=source_hashes,
                selection_rule='fixed 10000-step protocol; no Oracle-based checkpoint tuning'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--geometry', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
