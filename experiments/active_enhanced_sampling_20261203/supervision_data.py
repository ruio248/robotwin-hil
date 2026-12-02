"""Aligned shoes MC-D returns and true failure labels on executed D100 chunks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .failure_models import mlp


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def discounted_returns(rewards, gamma=.9):
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.ndim != 1 or not len(rewards) or not np.isfinite(rewards).all() or not 0 <= gamma <= 1:
        raise ValueError('Expected finite nonempty 1D rewards and valid discount')
    result = rewards.copy()
    for index in range(len(result) - 2, -1, -1):
        result[index] += gamma * result[index + 1]
    return result


def load_supervision_rows(manifest_path, split, device='cpu'):
    if split not in ('train', 'validation'):
        raise ValueError(f'Unknown D100 split: {split}')
    manifest = json.loads(Path(manifest_path).read_text())
    shoes = manifest['shoes']
    d_path = Path(shoes['frozen_d'])
    if sha256(d_path) != shoes['frozen_d_sha256']:
        raise ValueError('Frozen shoes discriminator changed')
    payload = torch.load(d_path, map_location='cpu', weights_only=False)
    normalization = payload['normalization']
    model = mlp(1550).to(device).eval()
    model.load_state_dict(payload['model'])
    model.requires_grad_(False)
    state_mean = torch.as_tensor(normalization['state_mean'], device=device)
    state_scale = torch.as_tensor(normalization['state_scale'], device=device)
    fields = {key: [] for key in ('features', 'state', 'actions', 'remaining_time',
                                  'failure', 'reward', 'mc_return', 'episode_ids')}
    sources = sorted((int(seed), row) for seed, row in shoes['d100_source'].items()
                     if row['split'] == split)
    if len(sources) != (90 if split == 'train' else 10):
        raise ValueError('D100 episode split has changed')
    for seed, row in sources:
        path = Path(row['path'])
        if sha256(path) != row['sha256']:
            raise ValueError(f'D100 source changed: {seed}')
        with np.load(path) as data:
            if int(data['scene_seed']) != seed or bool(data['success']) != bool(row['success']):
                raise ValueError(f'D100 episode metadata changed: {seed}')
            features = np.asarray(data['query_features'], dtype=np.float32)
            state = np.asarray(data['query_state'], dtype=np.float32)
            actions = np.asarray(data['actions'], dtype=np.float32)
            steps = np.asarray(data['steps'])
            limit = int(data['limit'])
        count = len(actions)
        if (actions.shape != (count, 10, 14) or features.shape != (count + 1, 1536)
                or state.shape != (count + 1, 14) or len(steps) != count + 1
                or steps[0] != 0 or not np.array_equal(steps[:-1], np.arange(count) * 10)
                or limit <= 0 or not np.isfinite(features).all()
                or not np.isfinite(state).all() or not np.isfinite(actions).all()):
            raise ValueError(f'Invalid executed D100 chunks: {seed}')
        reached_features = torch.as_tensor(features[1:], device=device)
        reached_state = torch.as_tensor(state[1:], device=device)
        d_input = torch.cat((reached_features,
                             (reached_state - state_mean) / state_scale), dim=1)
        with torch.inference_mode():
            reward = model(d_input).flatten().sigmoid().cpu().numpy().astype(np.float32)
        fields['features'].append(features[:-1])
        fields['state'].append(state[:-1])
        fields['actions'].append(actions)
        fields['remaining_time'].append((1 - steps[:-1] / limit).astype(np.float32))
        fields['failure'].append(np.full(count, int(not row['success']), dtype=np.float32))
        fields['reward'].append(reward)
        fields['mc_return'].append(discounted_returns(reward, gamma=float(shoes['gamma'])))
        fields['episode_ids'].append(np.full(count, seed, dtype=np.int64))
    return {key: np.concatenate(parts) for key, parts in fields.items()}
