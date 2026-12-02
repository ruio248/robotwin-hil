"""Load the frozen expert K32 geometry cache with source-hash checks."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_geometry_rows(asset_manifest, cache_manifest, split):
    source_split = {'train': 'train', 'validation': 'test'}.get(split)
    if source_split is None:
        raise ValueError(f'Unknown expert geometry split: {split}')
    asset_manifest = Path(asset_manifest)
    cache_manifest = Path(cache_manifest)
    assets = json.loads(asset_manifest.read_text())
    cache = json.loads(cache_manifest.read_text())
    if cache['source_asset_manifest_sha256'] != sha256(asset_manifest):
        raise ValueError('Expert cache was made from a different asset manifest')
    output = {name: [] for name in ('features', 'state', 'actions', 'remaining_time',
                                    'distances', 'episode_ids')}
    for episode, row in sorted(assets['expert']['records'].items()):
        if row['split'] != source_split:
            continue
        cached = cache['episodes'].get(episode)
        if cached is None or cached['split'] != source_split:
            raise ValueError(f'Missing expert geometry cache: {episode}')
        source_path = Path(row['path'])
        cache_path = Path(cached['cache'])
        if sha256(source_path) != row['sha256'] or sha256(cache_path) != cached['cache_sha256']:
            raise ValueError(f'Expert source or distance cache changed: {episode}')
        with np.load(source_path) as source, np.load(cache_path) as distances_file:
            features = np.asarray(source['features'], dtype=np.float32)
            state = np.asarray(source['state'], dtype=np.float32)
            expert = np.asarray(source['expert_chunks'], dtype=np.float32)
            policy = np.asarray(source['policy_chunks'], dtype=np.float32)
            distances = np.asarray(distances_file['distances'], dtype=np.float32)
            remaining_time = np.asarray(distances_file['remaining_time'], dtype=np.float32)
        count = len(features)
        if (features.shape != (count, 1536) or state.shape != (count, 14)
                or expert.shape != (count, 10, 14)
                or policy.shape != (count, 32, 10, 14)
                or distances.shape != (count, 33)
                or remaining_time.shape != (count,)
                or not np.array_equal(distances[:, 0], np.zeros(count))
                or not np.isfinite(features).all() or not np.isfinite(state).all()
                or not np.isfinite(expert).all() or not np.isfinite(policy).all()
                or not np.isfinite(distances).all()
                or not ((0 <= remaining_time) & (remaining_time <= 1)).all()):
            raise ValueError(f'Invalid expert K32 geometry rows: {episode}')
        output['features'].append(features)
        output['state'].append(state)
        output['actions'].append(np.concatenate((expert[:, None], policy), axis=1))
        output['remaining_time'].append(remaining_time)
        output['distances'].append(distances)
        output['episode_ids'].append(np.full(count, episode))
    if not output['features']:
        raise ValueError(f'No expert geometry observations for {split}')
    return {name: np.concatenate(parts) for name, parts in output.items()}
