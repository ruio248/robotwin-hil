"""Executed-chunk Failure Q inputs from the frozen shoes D100 archive."""

import json
import hashlib
from pathlib import Path

import numpy as np


def load_failure_rows(manifest_path, split):
    if split not in ('train', 'validation'):
        raise ValueError(f'Unsupported split: {split}')
    manifest = json.loads(Path(manifest_path).read_text())
    sources = manifest['shoes']['d100_source']
    entries = [(int(seed), row) for seed, row in sources.items() if row['split'] == split]
    if not entries:
        raise ValueError(f'No {split} episodes')
    fields = {key: [] for key in ('features', 'state', 'actions', 'remaining_time', 'failure', 'episode_ids')}
    for seed, source in sorted(entries):
        digest = hashlib.sha256()
        with Path(source['path']).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != source['sha256']:
            raise ValueError(f'D100 source changed: {seed}')
        with np.load(source['path']) as episode:
            assert int(episode['scene_seed']) == seed
            success = bool(episode['success'])
            assert success == bool(source['success']), seed
            action = np.asarray(episode['actions'], dtype=np.float32)
            n = len(action)
            features = np.asarray(episode['query_features'][:-1], dtype=np.float32)
            state = np.asarray(episode['query_state'][:-1], dtype=np.float32)
            steps = np.asarray(episode['steps'])
            limit = int(episode['limit'])
            assert n > 0 and action.shape == (n, 10, 14)
            assert features.shape == (n, 1536) and state.shape == (n, 14)
            assert len(steps) == n + 1 and steps[0] == 0 and limit > 0
            assert np.all(np.diff(steps[:-1]) == 10)
            assert np.isfinite(action).all() and np.isfinite(features).all() and np.isfinite(state).all()
            fields['features'].append(features)
            fields['state'].append(state)
            fields['actions'].append(action)
            fields['remaining_time'].append((1 - steps[:-1] / limit).astype(np.float32))
            fields['failure'].append(np.full(n, int(not success), dtype=np.float32))
            fields['episode_ids'].append(np.full(n, seed, dtype=np.int64))
    return {key: np.concatenate(parts) for key, parts in fields.items()}
