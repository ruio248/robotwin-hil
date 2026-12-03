"""Audit frozen assets before the serial active-sampling experiment.

The audit is read-only. It refuses to infer a checkpoint's method from its name.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_SOURCE = Path('/hdd/robotwin-hil-worktrees/dagger-audit')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(source):
    offline = source / 'outputs/offline_q_oracle_benchmark_20261130'
    shoes = source / 'outputs/failure_shoes_20261129/place_dual_shoes'
    expert = source / 'outputs/support_three_tasks_20261123/matched_sft_k32/place_dual_shoes'
    original_expert = source / 'outputs/support_three_tasks_20261123/matched_sft_data/place_dual_shoes'
    config = json.loads((source / 'stage_report/expert_support/offline_q_oracle_benchmark/CONFIG.json').read_text())
    selection = json.loads((offline / 'selection_lock.json').read_text())
    assert config['task'] == 'place_dual_shoes'
    assert config['horizon'] == 10 and config['K'] == 32 and config['gamma'] == .9
    assert selection['model_key'] == 'mc/D100/seed2042/step5000'

    q_path = offline / 'jg_runs/mc/100/2042/q_5000.pt'
    d_path = shoes / 'models/d.pt'
    q_sha = sha256(q_path)
    d_sha = sha256(d_path)
    online_protocol = json.loads((offline / 'online/online_protocol.json').read_text())
    assert q_sha == online_protocol['q_sha256']
    assert d_sha == online_protocol['d_sha256']
    actor = Path(config['sft_checkpoint']['root'])
    actor_manifest = actor / 'params/manifest.ocdbt'
    assert actor_manifest.is_file()
    cup_actor = source / 'checkpoints/h10/tju_h10_sft_fixed100_20261113/checkpoints/place_empty_cup/full_h10_sft/4999'
    cup_actor_manifest = cup_actor / 'params/manifest.ocdbt'
    assert cup_actor_manifest.is_file()
    cup_q_references = {}
    for label, relative, method in (
        ('occupancy_v1', 'outputs/occupancy_cup_20261125/q.pt', 'SARSA'),
        ('paired_td_10k', 'outputs/occupancy_cup_paired_td_20261125/q.pt', 'TD'),
        ('paired_td_100k', 'outputs/occupancy_cup_paired_td_100k_20261126/q.pt', 'TD'),
    ):
        path = source / relative
        cup_q_references[label] = dict(path=str(path), sha256=sha256(path), method=method)

    split = json.loads((shoes / 'split.json').read_text())
    extra_ids = json.loads((offline / 'extra_train.json').read_text())
    train_ids = split['train'] + extra_ids
    validation_ids = split['validation']
    assert len(train_ids) == 90 and len(validation_ids) == 10
    assert len(set(train_ids + validation_ids)) == 100
    d100_data = {}
    for seed in train_ids + validation_ids:
        path = (shoes / 'data' / f'{seed}_sft.npz') if seed in split['train'] + split['validation'] else (offline / 'collect50/place_dual_shoes/data' / f'{seed}_sft.npz')
        with np.load(path) as row:
            assert int(row['scene_seed']) == seed
            assert row['actions'].shape[1:] == (10, 14)
            assert len(row['actions']) + 1 == len(row['query_features']) == len(row['query_state'])
            success = bool(row['success'])
            transitions = len(row['actions'])
        d100_data[str(seed)] = dict(path=str(path), sha256=sha256(path),
                                    success=success, transitions=transitions,
                                    split='train' if seed in train_ids else 'validation')

    expert_manifest_path = expert / 'manifest.json'
    expert_manifest = json.loads(expert_manifest_path.read_text())
    source_manifest = json.loads((original_expert / 'manifest.json').read_text())
    assert expert_manifest['complete'] and expert_manifest['cohorts'] == {'train': 50, 'test': 20}
    assert expert_manifest['horizon'] == 10
    assert expert_manifest['candidate_semantics'].startswith('K32')
    assert len(expert_manifest['episodes']) == len(source_manifest['episodes']) == 70
    assert expert_manifest['matched_sft_policy_checkpoint'] == str(actor)
    assert expert_manifest['matched_sft_checkpoint_manifest_sha256'] == sha256(actor_manifest)
    source_entries = {row['id']: row for row in source_manifest['episodes']}
    expert_data = {}
    for row in expert_manifest['episodes']:
        old = source_entries[row['id']]
        assert old['split'] == row['split'] and old['file'] == row['file']
        path = expert / row['file']
        source_path = original_expert / old['file']
        with np.load(path) as current, np.load(source_path) as original:
            n = len(current['state'])
            assert current['features'].shape == (n, 1536)
            assert current['expert_chunks'].shape == (n, 10, 14)
            assert current['policy_chunks'].shape == (n, 32, 10, 14)
            assert np.array_equal(current['policy_chunks'][:, :4], original['policy_chunks'])
            for key in ('features', 'state', 'expert_chunks', 'frame_index'):
                assert np.array_equal(current[key], original[key]), (row['id'], key)
            assert all(np.isfinite(current[key]).all() for key in ('features', 'state', 'expert_chunks', 'policy_chunks'))
        expert_data[str(row['id'])] = dict(split=row['split'], path=str(path),
                                          sha256=sha256(path), source_sha256=sha256(source_path),
                                          observations=n)

    oracle_root = offline / 'oracle12'
    plan_path = oracle_root / 'anchor_plan.json'
    anchors = json.loads(plan_path.read_text())['anchors']
    assert len(anchors) == 12
    assert sum(a['split'] == 'development' for a in anchors) == 8
    assert sum(a['split'] == 'final' for a in anchors) == 4
    oracle = {}
    for anchor in anchors:
        seed = anchor['scene_seed']
        pool = oracle_root / str(seed) / 'pool.npz'
        with np.load(pool) as row:
            assert row['chunks'].shape == (32, 10, 14)
            assert np.isfinite(row['chunks']).all()
        oracle[str(seed)] = dict(split=anchor['split'], query_index=anchor['query_index'],
                                 pool=str(pool), pool_sha256=sha256(pool))

    return dict(
        plan_sha256=sha256(Path(__file__).resolve().parents[2] / 'docs/plans/2026-12-03-active-enhanced-sampling.md'),
        phase1=dict(task='place_empty_cup', actor=str(cup_actor),
                    actor_manifest_sha256=sha256(cup_actor_manifest),
                    known_non_mc_critics=cup_q_references,
                    mc_q_s10_checkpoint='PENDING_USER_PATH',
                    status='checkpoint not yet verified'),
        shoes=dict(task='place_dual_shoes', actor=str(actor), actor_manifest_sha256=sha256(actor_manifest),
                   frozen_d=str(d_path), frozen_d_sha256=d_sha,
                   selected_mc_q=str(q_path), selected_mc_q_sha256=q_sha,
                   reward=config['reward'], gamma=config['gamma'],
                   train_episodes=len(train_ids), validation_episodes=len(validation_ids),
                   d100_source=d100_data),
        expert=dict(manifest=str(expert_manifest_path), manifest_sha256=sha256(expert_manifest_path),
                    train_episodes=50, test_episodes=20,
                    source_manifest_candidate_field=expert_manifest['num_candidates'],
                    candidate_field_note='Inherited K4 field is stale; all 70 NPZ tensors are verified as K32.',
                    observations=sum(row['observations'] for row in expert_data.values()),
                    candidate_actions=32 * sum(row['observations'] for row in expert_data.values()),
                    records=expert_data),
        oracle=dict(anchor_plan=str(plan_path), anchor_plan_sha256=sha256(plan_path),
                    candidate_actions=12 * 32, continuations=12 * 32 * 8,
                    anchors=oracle),
        vgas_paper='https://arxiv.org/html/2602.07399',
        vgas_note='Original EGR has TD anchoring plus signed-difference ranking; planned loss reverses geometry direction and uses softplus.'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps({'asset_audit': str(args.output), 'status': 'verified_except_cup_mc_q',
                      'd100_episodes': len(report['shoes']['d100_source']),
                      'expert_candidates': report['expert']['candidate_actions'],
                      'oracle_continuations': report['oracle']['continuations']}))


if __name__ == '__main__':
    main()
