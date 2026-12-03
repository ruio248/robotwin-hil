"""Paired closed-loop cup summaries from complete official episode traces."""

import json
import hashlib
from pathlib import Path

import numpy as np

from .cup_batches import complete_batch
from .cup_physics_metrics import failure_category, low_motion_fraction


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


def attach_physics(rows, replay_root):
    replay_root = Path(replay_root)
    output = []
    for row in rows:
        seed = int(row['scene_seed'])
        audit_path = replay_root / f'{seed}.json'
        archive_path = replay_root / f'{seed}.npz'
        if not audit_path.is_file() or not archive_path.is_file():
            raise ValueError(f'Missing validated cup replay for scene {seed}')
        audit = json.loads(audit_path.read_text())
        if (not audit['validated'] or int(audit['scene_seed']) != seed
                or int(audit['original_steps']) != int(row['rollout_steps'])
                or bool(audit['original_success']) != bool(row['success'])):
            raise ValueError(f'Cup replay audit does not match official trace: {seed}')
        with np.load(archive_path) as data:
            joint, cup, coaster = (data[key] for key in ('joint', 'cup', 'coaster'))
        if len(joint) != int(row['rollout_steps']) + 1 or cup.shape != coaster.shape or len(cup) != len(joint):
            raise ValueError(f'Cup replay frame count mismatch: {seed}')
        output.append(dict(row, low_motion_fraction=low_motion_fraction(joint),
                           failure=failure_category(cup, coaster, bool(row['success']))))
    return output


def max_replay_query_error(rows, replay_root):
    """Read only the expected scene audits; ignore non-episode JSON files."""
    if not rows:
        raise ValueError('No cup episodes to audit')
    replay_root = Path(replay_root)
    errors = []
    for row in rows:
        seed = int(row['scene_seed'])
        audit = json.loads((replay_root / f'{seed}.json').read_text())
        error = float(audit['max_query_joint_error'])
        if int(audit['scene_seed']) != seed or not audit['validated'] or not np.isfinite(error):
            raise ValueError(f'Invalid cup replay query audit: {seed}')
        errors.append(error)
    return max(errors)


def validate_random_pool(batch_root, episode):
    batch_root = Path(batch_root)
    seed = int(episode['scene_seed'])
    for query in episode['queries']:
        index = int(query['query_index'])
        pool_path = batch_root / 'pools' / f'scene_{seed}_query_{index:03d}.npz'
        action_path = batch_root / 'trace' / episode['directory'] / query['file']
        if not pool_path.is_file() or not action_path.is_file():
            raise ValueError(f'Missing random K32 pool or executed chunk: {seed}/{index}')
        with np.load(pool_path) as pool:
            actions = np.asarray(pool['actions'])
            selected = int(pool['selected'])
            recorded_hash = str(pool['candidate_sha256'])
            if int(pool['scene_seed']) != seed or int(pool['query_index']) != index:
                raise ValueError('Random pool identity mismatch')
        with np.load(action_path) as trace:
            executed = np.asarray(trace['absolute_joint_chunk'])
        if (actions.shape != (32, 10, 14) or not np.isfinite(actions).all()
                or not 0 <= selected < 32
                or hashlib.sha256(actions.tobytes()).hexdigest() != recorded_hash
                or executed.shape != (10, 14)
                or not np.allclose(actions[selected], executed, atol=1e-6, rtol=0)):
            raise ValueError(f'Random selected action does not match K32 pool: {seed}/{index}')
    return len(episode['queries'])


def validate_q_pool(batch_root, episode, mode, checkpoint_sha256):
    """Verify every MC Q extremum, model hash, and executed K32 action."""
    if mode not in ('max', 'min') or len(checkpoint_sha256) < 1:
        raise ValueError('Expected Max/Min mode and a frozen checkpoint hash')
    count = validate_random_pool(batch_root, episode)
    batch_root = Path(batch_root)
    seed = int(episode['scene_seed'])
    for query in episode['queries']:
        index = int(query['query_index'])
        with np.load(batch_root / 'pools' / f'scene_{seed}_query_{index:03d}.npz') as pool:
            scores = np.asarray(pool['scores'])
            selected = int(pool['selected'])
            model_hash = str(pool['checkpoint_sha256'])
        if (scores.shape != (32,) or not np.isfinite(scores).all()
                or model_hash != checkpoint_sha256
                or selected != (int(np.argmax(scores)) if mode == 'max' else int(np.argmin(scores)))):
            raise ValueError(f'MC Q {mode} pool score or selection mismatch: {seed}/{index}')
    return count
