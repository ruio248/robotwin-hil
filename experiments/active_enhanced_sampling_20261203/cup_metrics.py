"""Paired closed-loop cup summaries from complete official episode traces."""

import json
from pathlib import Path

import numpy as np

from .cup_batches import complete_batch


def load_mode(root, scenes, batch_size=10):
    root = Path(root)
    if not scenes or len(scenes) % batch_size:
        raise ValueError('Scene count must fill whole batches')
    output = []
    for index in range(len(scenes) // batch_size):
        expected = scenes[index * batch_size:(index + 1) * batch_size]
        folder = root / f'batch_{index:02d}'
        if not complete_batch(folder, expected):
            raise ValueError(f'Incomplete or mismatched cup batch: {folder}')
        payload = json.loads((folder / 'trace/manifest.json').read_text())
        for row in payload['episodes']:
            output.append(dict(scene_seed=int(row['scene_seed']), success=bool(row['success']),
                               rollout_steps=int(row['rollout_steps']), queries=len(row['queries']),
                               trace_directory=str(folder / 'trace' / row['directory'])))
    if len(output) != len(scenes):
        raise ValueError('Cup episode count mismatch')
    return output


def paired_bootstrap_difference(a, b, seed=42, replicates=10000):
    first, second = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if first.ndim != 1 or first.shape != second.shape or not len(first) or not np.isfinite(first - second).all():
        raise ValueError('Paired samples must be finite equal-length vectors')
    if replicates < 1:
        raise ValueError('Bootstrap replicate count must be positive')
    difference = first - second
    rng = np.random.default_rng(seed)
    indexes = rng.integers(len(difference), size=(replicates, len(difference)))
    means = difference[indexes].mean(axis=1)
    return (float(difference.mean()), float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)))


def summarize_success(cohorts, seed=42, replicates=10000):
    modes = ('native', 'random', 'max', 'min')
    if set(cohorts) != set(modes):
        raise ValueError('Expected Native, Random, Max, and Min cohorts')
    ids = [int(row['scene_seed']) for row in cohorts['native']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Native cohort has missing or duplicate scenes')
    success = {}
    vectors = {}
    for mode in modes:
        rows = cohorts[mode]
        if [int(row['scene_seed']) for row in rows] != ids:
            raise ValueError(f'{mode} cohort is not paired by scene')
        vector = np.asarray([bool(row['success']) for row in rows], dtype=float)
        vectors[mode] = vector
        success[mode] = dict(count=int(vector.sum()), episodes=len(vector),
                             rate=float(vector.mean()),
                             mean_episode_steps=float(np.mean([row['rollout_steps'] for row in rows])),
                             mean_queries=float(np.mean([row['queries'] for row in rows])))

    def comparison(first, second):
        point, low, high = paired_bootstrap_difference(
            vectors[first], vectors[second], seed=seed, replicates=replicates)
        return dict(estimate=point, ci95=[low, high], first=first, second=second)

    return dict(scene_ids=ids, success=success,
                failure_selection_gain_max_vs_random=comparison('random', 'max'),
                min_minus_max_success_gap=comparison('min', 'max'),
                random_minus_native=comparison('random', 'native'),
                min_minus_native=comparison('min', 'native'),
                max_minus_native=comparison('max', 'native'))
