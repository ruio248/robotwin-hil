"""Train shoes Failure Q or state-only Failure V on executed D100 chunks.

Run only after Phase 1 has finished. Checkpoints include optimizer and RNG state
so resuming from a saved update preserves the subsequent update stream.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from failure_data import load_failure_rows
from failure_models import FailureQ, FailureV


CHECKPOINT_STEPS = (1000, 3000, 5000, 10000)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, record):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(record, indent=2) + '\n')
    tmp.replace(path)


def atomic_checkpoint(path, record):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(record, tmp)
    tmp.replace(path)


def restore_rng_state(saved, device):
    # map_location=device also moves the serialized RNG byte tensors to CUDA.
    # PyTorch's RNG setters require CPU byte tensors even for a CUDA generator.
    torch.set_rng_state(saved['rng_cpu'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state(saved['rng_cuda'].cpu(), device)


def summarize_predictions(logits, labels, episode_ids):
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    episode_ids = np.asarray(episode_ids).reshape(-1)
    if not (len(logits) == len(labels) == len(episode_ids) and len(logits) > 0):
        raise ValueError('Predictions, labels, and episode IDs must align')
    if not np.isfinite(logits).all() or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError('Invalid prediction or binary label')
    losses = np.logaddexp(0, (1 - 2 * labels) * logits)
    probabilities = expit(logits)
    episodes = np.unique(episode_ids)
    episode_losses = [float(losses[episode_ids == episode].mean()) for episode in episodes]
    return dict(states=len(logits), episodes=len(episodes),
                state_bce=float(losses.mean()),
                episode_balanced_bce=float(np.mean(episode_losses)),
                state_auc=float(roc_auc_score(labels, logits)) if len(np.unique(labels)) == 2 else None,
                mean_predicted_failure=float(probabilities.mean()),
                observed_failure=float(labels.mean()),
                mean_success_score=float(probabilities[labels == 0].mean()) if np.any(labels == 0) else None,
                mean_failure_score=float(probabilities[labels == 1].mean()) if np.any(labels == 1) else None,
                score_quantiles=np.quantile(probabilities, [0, .05, .25, .5, .75, .95, 1]).tolist())


def tensors(raw, device):
    return {key: torch.as_tensor(raw[key], device=device, dtype=torch.float32)
            for key in ('features', 'state', 'actions', 'remaining_time', 'failure')}


def predict(model, batch, indices, kind):
    features = batch['features'][indices]
    state = batch['state'][indices]
    remaining_time = batch['remaining_time'][indices, None]
    if kind == 'q':
        return model(features, state, batch['actions'][indices], remaining_time)
    return model(features, state, remaining_time)


def evaluate(model, batch, raw, kind):
    with torch.no_grad():
        logits = predict(model, batch, slice(None), kind).detach().cpu().numpy()
    return summarize_predictions(logits, raw['failure'], raw['episode_ids'])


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
    manifest = json.loads(args.manifest.read_text())
    d_path = Path(manifest['shoes']['frozen_d'])
    if sha256(d_path) != manifest['shoes']['frozen_d_sha256']:
        raise ValueError('Frozen discriminator changed')
    norm = torch.load(d_path, map_location='cpu', weights_only=False)['normalization']
    raw_train = load_failure_rows(args.manifest, 'train')
    raw_validation = load_failure_rows(args.manifest, 'validation')
    if len(set(raw_train['episode_ids']) & set(raw_validation['episode_ids'])):
        raise ValueError('Train and validation episodes overlap')
    training = tensors(raw_train, device)
    validation = tensors(raw_validation, device)
    model = (FailureQ(norm) if args.kind == 'q' else FailureV(norm)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    output = args.output / args.kind / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / 'latest.pt'
    curve_path = output / 'curve.json'
    source_hash = sha256(args.manifest)
    curve = []
    previous_elapsed = 0.0
    start_step = 0
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved['kind'] != args.kind or saved['seed'] != args.seed or saved['source_hash'] != source_hash:
            raise ValueError('Checkpoint does not match this run')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng_state(saved, device)
        curve = json.loads(curve_path.read_text())
        start_step = saved['step']
        previous_elapsed = saved['elapsed_seconds']
        assert curve[-1]['step'] == start_step
    began = time.perf_counter()
    for step in range(start_step + 1, 10001):
        indices = torch.randint(len(training['failure']), (256,), device=device)
        logits = predict(model, training, indices, args.kind)
        loss = F.binary_cross_entropy_with_logits(logits, training['failure'][indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step in CHECKPOINT_STEPS:
            row = dict(step=step, loss=float(loss.detach().cpu()),
                       train=evaluate(model, training, raw_train, args.kind),
                       validation=evaluate(model, validation, raw_validation, args.kind),
                       elapsed_seconds=previous_elapsed + time.perf_counter() - began)
            curve.append(row)
            payload = dict(kind=args.kind, seed=args.seed, step=step,
                           source_hash=source_hash, normalization=norm,
                           model=model.state_dict(), optimizer=optimizer.state_dict(),
                           rng_cpu=torch.get_rng_state(),
                           rng_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                           elapsed_seconds=row['elapsed_seconds'])
            atomic_checkpoint(output / f'checkpoint_{step}.pt', payload)
            atomic_checkpoint(latest, payload)
            atomic_json(curve_path, curve)
            print(json.dumps(row), flush=True)
    if curve:
        selected = min(curve, key=lambda row: (row['validation']['state_bce'], row['step']))
        atomic_json(output / 'selected.json', dict(kind=args.kind, seed=args.seed,
                    step=selected['step'], rule='minimum validation state BCE',
                    checkpoint=str(output / f'checkpoint_{selected["step"]}.pt'),
                    validation=selected['validation']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=('q', 'v'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    train(parser.parse_args())
