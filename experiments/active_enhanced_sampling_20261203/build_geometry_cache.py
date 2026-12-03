"""Cache expert-to-candidate distances without new policy or simulator calls.

The original K32 action cache stays authoritative; each new NPZ stores only
distances, the fixed time proxy, and a diversity diagnostic.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from geometry import normalized_chunk_distance, training_distance_margin


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, record):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def build_cache(asset_manifest, output, action_scale):
    asset_manifest = Path(asset_manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assets = json.loads(asset_manifest.read_text())
    records = assets['expert']['records']
    if not records:
        raise ValueError('No expert episodes')
    action_scale = np.asarray(action_scale, dtype=np.float32)
    if action_scale.shape != (14,) or not np.isfinite(action_scale).all() or (action_scale <= 0).any():
        raise ValueError('Expected positive 14-dimensional action scale')
    scale_hash = hashlib.sha256(action_scale.tobytes()).hexdigest()
    prior_path = output / 'manifest.json'
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    prior_records = prior.get('episodes', {})
    cache_records = {}
    training_distances = []
    all_diversity = []
    observation_count = 0
    for episode, entry in sorted(records.items()):
        if entry['split'] not in ('train', 'test'):
            raise ValueError(f'Unknown expert split: {entry["split"]}')
        source = Path(entry['path'])
        source_hash = sha256(source)
        if 'sha256' in entry and entry['sha256'] != source_hash:
            raise ValueError(f'Expert source changed: {episode}')
        target = output / f'{episode}.npz'
        saved = prior_records.get(episode)
        if (saved and prior.get('action_scale_sha256') == scale_hash and target.exists()
                and saved['source_sha256'] == source_hash and saved['cache_sha256'] == sha256(target)):
            with np.load(target) as data:
                distances = data['distances'].copy()
                diversity = data['candidate_rms_from_pool_mean'].copy()
        else:
            with np.load(source) as data:
                expert = data['expert_chunks'].copy()
                policy = data['policy_chunks'].copy()
                frames = data['frame_index'].copy()
                assert data['features'].shape == (len(expert), 1536)
                assert data['state'].shape == (len(expert), 14)
            if policy.shape != (len(expert), 32, 10, 14):
                raise ValueError(f'K32 action shape mismatch: {episode}')
            if not (np.diff(frames) > 0).all() or not (0 <= frames).all() or not (frames < 600).all():
                raise ValueError(f'Invalid expert frame indices: {episode}')
            candidates = np.concatenate((expert[:, None], policy), axis=1)
            distances = normalized_chunk_distance(expert, candidates, action_scale)
            if not np.array_equal(distances[:, 0], np.zeros(len(expert))):
                raise ValueError(f'Expert distance is not zero: {episode}')
            normalized = policy / np.asarray(action_scale)[None, None, None, :]
            diversity = np.sqrt(np.square(normalized - normalized.mean(axis=1, keepdims=True)).mean(axis=(1, 2, 3)))
            remaining_time = (1 - frames / 600).astype(np.float32)
            atomic_npz(target, distances=distances.astype(np.float32),
                       remaining_time=remaining_time,
                       candidate_rms_from_pool_mean=diversity.astype(np.float32),
                       frame_index=frames)
        if distances.shape[1] != 33 or not np.isfinite(distances).all():
            raise ValueError(f'Cached distance invalid: {episode}')
        if entry['split'] == 'train':
            training_distances.append(distances)
        observation_count += len(distances)
        all_diversity.extend(diversity.tolist())
        cache_records[episode] = dict(split=entry['split'], source=str(source),
                                      source_sha256=source_hash, cache=str(target),
                                      cache_sha256=sha256(target), observations=len(distances))
        atomic_json(output / 'progress.json', dict(completed_episodes=len(cache_records),
                                                  observations=observation_count))
    delta = training_distance_margin(training_distances)
    report = dict(source_asset_manifest=str(asset_manifest),
                  source_asset_manifest_sha256=sha256(asset_manifest),
                  action_scale_sha256=scale_hash,
                  definition='mean over H10 of sum of squared normalized joint-action difference',
                  time_proxy='1 - source video frame index / 600; query-index proxy, not physical seconds',
                  candidate_semantics='expert reference plus frozen SFT K32',
                  margin_rule='25th percentile of positive within-observation TRAIN distances only',
                  delta=delta, episodes=cache_records,
                  train_episodes=sum(row['split'] == 'train' for row in cache_records.values()),
                  validation_episodes=sum(row['split'] == 'test' for row in cache_records.values()),
                  observations=observation_count,
                  policy_candidate_actions=32 * observation_count,
                  mean_candidate_rms_from_pool_mean=float(np.mean(all_diversity)))
    atomic_json(prior_path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assets = json.loads(args.asset_manifest.read_text())
    discriminator = torch.load(assets['shoes']['frozen_d'], map_location='cpu', weights_only=False)
    scale = np.asarray(discriminator['normalization']['action_scale'])
    result = build_cache(args.asset_manifest, args.output, scale)
    print(json.dumps({key: result[key] for key in ('train_episodes', 'validation_episodes',
                                                  'observations', 'policy_candidate_actions', 'delta')}))
