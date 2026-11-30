"""Read-only inventory of the archived H10 trajectories before any replay."""
import hashlib
import json
from pathlib import Path

import numpy as np


REPO = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
OLD = REPO / 'outputs/failure_shoes_20261129/place_dual_shoes'
BASE = REPO / 'outputs/offline_q_oracle_benchmark_20261130'
NEW = BASE / 'collect50/place_dual_shoes'
OUT = REPO / 'outputs/sliding_window_q_learning_20261130'
HORIZON = 10
STRIDES = (10, 5, 2, 1)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def structural_counts(length, stride):
    original = (length + HORIZON - 1) // HORIZON
    full = max(0, (length - HORIZON) // stride + 1)
    extra_eligible = sum(
        start % HORIZON != 0 and
        (start + HORIZON == length or start + 2 * HORIZON <= length)
        for start in range(0, length - HORIZON + 1, stride))
    return dict(original_query_transitions=original,
                full_h10_action_windows_upper_bound=full,
                extra_td_eligible_action_windows_upper_bound=extra_eligible,
                original_plus_extra_upper_bound=original + extra_eligible)


def main():
    split = json.loads((OLD / 'split.json').read_text())
    extra = json.loads((BASE / 'extra_train.json').read_text())
    assert len(split['train']) == 40 and len(split['validation']) == 10
    assert len(extra) == len(set(extra)) == 50
    assert not set(extra) & set(split['train'] + split['validation'] + split['evaluation'])
    collections = dict(d50_train=split['train'],
                       d100_train=split['train'] + extra,
                       validation=split['validation'])
    unique_ids = list(dict.fromkeys(collections['d100_train'] + collections['validation']))
    original_ids = set(split['train'] + split['validation'])
    records = {}
    required_keys = {'rgb', 'query_features', 'query_state', 'steps', 'actions',
                     'geometry', 'success', 'limit', 'terminated', 'truncated',
                     'policy_seed', 'scene_seed'}
    for seed in unique_ids:
        path = (OLD if seed in original_ids else NEW) / 'data' / f'{seed}_sft.npz'
        assert path.is_file(), path
        with np.load(path) as data:
            assert set(data.files) == required_keys, (seed, data.files)
            steps = data['steps']
            count = len(data['actions'])
            length = int(steps[-1])
            assert int(data['scene_seed']) == seed
            assert int(data['limit']) == 600
            assert data['rgb'].shape == (count + 1, 3, 240, 320, 3)
            assert data['query_features'].shape == (count + 1, 1536)
            assert data['query_state'].shape == (count + 1, 14)
            assert data['geometry'].shape == (count + 1, 3, 3)
            assert data['actions'].shape == (count, HORIZON, 14)
            assert np.array_equal(steps[:-1], np.arange(count) * HORIZON)
            assert 0 < length - int(steps[-2]) <= HORIZON
            assert length <= int(data['limit'])
            success = bool(data['success'])
            assert bool(data['terminated']) == success
            assert bool(data['truncated']) != success
            assert success or length == int(data['limit'])
            assert np.isfinite(data['actions']).all()
            assert np.isfinite(data['query_features']).all()
            records[str(seed)] = dict(path=str(path.relative_to(REPO)),
                                      sha256=digest(path), query_transitions=count,
                                      physical_action_steps=length,
                                      last_query_step=int(steps[-2]),
                                      final_chunk_executed_steps=length-int(steps[-2]),
                                      partial_terminal_chunk=length % HORIZON != 0,
                                      success=success)
    summary = {}
    for name, ids in collections.items():
        rows = [records[str(seed)] for seed in ids]
        total = dict(episodes=len(rows), successes=sum(x['success'] for x in rows),
                     failures=sum(not x['success'] for x in rows),
                     query_transitions=sum(x['query_transitions'] for x in rows),
                     physical_action_steps=sum(x['physical_action_steps'] for x in rows),
                     partial_terminal_chunks=sum(x['partial_terminal_chunk'] for x in rows))
        total['stride_structural_upper_bounds'] = {
            str(stride): {key: sum(structural_counts(x['physical_action_steps'], stride)[key]
                                   for x in rows)
                          for key in structural_counts(rows[0]['physical_action_steps'], stride)}
            for stride in STRIDES}
        summary[name] = total
    result = dict(task='place_dual_shoes', horizon=HORIZON,
                  intermediate_observations_in_archives=False,
                  archive_sampling='query boundaries at 0,10,20,... and final terminal step',
                  action_source='archived executed H10 absolute joint chunks; last chunk may include unexecuted tail',
                  window_counts_are_action_only_upper_bounds=True,
                  training_dataset_ready=False,
                  replay_gate_status='pending; no simulation launched by audit',
                  splits=collections, summary=summary, episodes=records)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'DATA_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
