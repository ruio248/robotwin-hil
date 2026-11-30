"""Final, requirement-sized audit of the offline-Q/Oracle experiment and publication."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ORACLE = ROOT / 'oracle12'
REPORT = REPO / 'stage_report/expert_support/offline_q_oracle_benchmark'
PUBLISH = Path('/hdd/robotwin-hil-worktrees/stage-report-publish')
METHODS = ('sarsa', 'mc', 'td5', 'iql')
SEEDS = (1042, 2042, 3042)
STEPS = (1000, 3000, 5000, 10000)
STREAMS = range(701001, 701009)


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


assert (ROOT / 'D100_SYNC_COMPLETE').is_file()
assert (ORACLE / 'ORACLE_DEVELOPMENT_COMPLETE').is_file()
assert (ORACLE / 'ORACLE_FINAL_COMPLETE').is_file()
checkpoint_audit = read(ROOT / 'checkpoint_audit.json')
assert checkpoint_audit['checkpoint_count'] == len(checkpoint_audit['checkpoints']) == 96
for row in checkpoint_audit['checkpoints']:
    path = REPO / row['checkpoint']
    assert path.is_file() and sha256(path) == row['sha256'], path
assert read(ROOT / 'input_audit.json')['full_checkpoint_rehashed'] is True
for size in (50, 100):
    for method in METHODS:
        for seed in SEEDS:
            folder = ROOT / 'jg_runs' / method / str(size) / str(seed)
            rows = read(folder / 'curve.json')
            assert [row['step'] for row in rows if row['step'] in STEPS] == list(STEPS)
            for step in STEPS:
                assert (folder / f'q_{step}.pt').is_file()

plan = read(ORACLE / 'anchor_plan.json')['anchors']
assert len(plan) == 12
assert sum(row['split'] == 'development' for row in plan) == 8
assert sum(row['split'] == 'final' for row in plan) == 4
assert len({row['scene_seed'] for row in plan}) == 12
total = 0
for row in plan:
    seed, query = row['scene_seed'], row['query_index']
    with np.load(ORACLE / str(seed) / 'pool.npz') as pool:
        assert pool['chunks'].shape == (32, 10, 14)
        prefix_hash = str(pool['prefix_hash'])
        limit = int(pool['step_limit'])
    assert (ORACLE / 'place_dual_shoes/data' / f'{seed}_sft.npz').is_file()
    for stream in STREAMS:
        for candidate in range(32):
            path = ORACLE / str(seed) / 'branches' / str(stream) / f'{candidate}.json'
            result = read(path)
            assert (result['scene_seed'], result['anchor_query'], result['candidate'],
                    result['continuation_seed']) == (seed, query, candidate, stream)
            assert result['split'] == row['split']
            assert result['prefix_hash'] == prefix_hash
            assert result['remaining_step_budget'] == limit - 10 * query
            assert max(result['restoration'].values()) <= 1e-6
            assert bool(result['success']) != bool(result['failure'])
            assert 10 * query < result['final_step'] <= limit
            assert len(result['rewards']) == (result['final_step'] - 10 * query + 9) // 10
            assert all(0 <= reward <= 1 for reward in result['rewards'])
            assert abs(result['discounted_return'] - sum(
                reward * .9 ** i for i, reward in enumerate(result['rewards']))) < 1e-5
            total += 1
assert total == 3072
assert len(list(ORACLE.glob('[0-9]*/branches/*/*.json'))) == 3072

dev = read(ROOT / 'development_evaluation.json')
final = read(ROOT / 'final_evaluation.json')
lock = read(ROOT / 'selection_lock.json')
assert dev['stage'] == 'development' and len(dev['anchors']) == 8
assert final['stage'] == 'final' and len(final['anchors']) == 4
for evaluation, expected_count in ((dev, 8), (final, 4)):
    assert len(evaluation['oracle']) == expected_count
    assert len(evaluation['reliability']) == expected_count
    for anchor in evaluation['anchors']:
        scene = str(anchor['scene_seed'])
        oracle = evaluation['oracle'][scene]
        reliability = evaluation['reliability'][scene]
        for name in ('q_d', 'q_f', 'q_d_first4', 'q_d_second4',
                     'q_f_first4', 'q_f_second4'):
            assert len(oracle[name]) == 32, (scene, name)
        for name in ('return_failure_pearson', 'return_failure_spearman',
                     'return_failure_cross_pearson', 'return_failure_cross_spearman',
                     'return_failure_reverse_cross_pearson',
                     'return_failure_reverse_cross_spearman'):
            value = reliability[name]
            assert value is None or (-1 <= value <= 1), (scene, name, value)
assert len(dev['models']) == 100  # 96 planned checkpoints plus four historical SARSA checkpoints.
assert set(final['models']) == {lock['model_key'], lock['historical_key']}
assert lock['model_key'] in dev['models'] and lock['model_key'] in final['models']
assert lock['selected_development_summary'] == dev['models'][lock['model_key']]['summary']
assert lock['closed_loop_eligible'] == all(lock['improvement_checks'].values())
if lock['closed_loop_eligible']:
    assert (ROOT / 'online/ONLINE_COMPLETE').is_file()
    assert (ROOT / 'online_evaluation.json').is_file()
    online = read(ROOT / 'online_evaluation.json')
    protocol = online['protocol']
    modes = ('native', 'random', 'sarsa_max', 'max', 'min')
    scenes = protocol['scenes']
    assert protocol['modes'] == list(modes)
    assert len(scenes) == len(set(scenes)) == 50
    assert set(online['episodes']) == set(modes)
    for mode in modes:
        records = online['episodes'][mode]
        assert len(records) == 50
        assert [row['scene_seed'] for row in records] == scenes
        assert online['summary'][mode]['successes'] == sum(row['success'] for row in records)
        for scene in scenes:
            assert (ROOT / 'online/place_dual_shoes/records' / mode / f'{scene}.json').is_file()
    for scene in scenes:
        assert (ROOT / 'online/place_dual_shoes/paired_checks' / f'{scene}.json').is_file()
else:
    assert not (ROOT / 'online/ONLINE_COMPLETE').exists()

figure_names = ('learning_curves', 'learned_vs_oracle', 'candidate_ranking',
                'oracle_metrics_vs_steps', 'data_scaling', 'qd_vs_qf')
for index, suffix in enumerate(figure_names, 1):
    for extension in ('.png', '.pdf'):
        name = f'Figure{index}_{suffix}{extension}'
        for folder in (ROOT / 'figures', REPORT):
            path = folder / name
            assert path.is_file() and path.stat().st_size > 1000, path
            assert sha256(path) == sha256(REPORT / name)

required = ('README.md', 'PROTOCOL.md', 'CONFIG.json', 'DATA_SPLIT.json',
            'DATA_SHA256.json',
            'INPUT_AUDIT.json',
            'TRANSITION_EQUIVALENCE.log',
            'ORACLE_PROTOCOL.json', 'ORACLE_RESULTS.json', 'TRAINING_RESULTS.json',
            'CANDIDATE_Q_SCORES.json', 'EVALUATION_SUMMARY.json',
            'CHECKPOINT_AUDIT.json', 'EXECUTION_AUDIT.json',
            'LOCAL_MULTIPLEX_AUDIT.json', 'PRE_MULTIPLEX_ARCHIVE_MANIFEST.json',
            'SELECTION_GATE_AMENDMENT.json', 'TJU_SIM_PILOT_AUDIT.json',
            'JG_SIM_SHARED_SERVER_AUDIT.json',
            'THIRD_WORKER_AUDIT.json', 'THIRD_WORKER_PILOT_GATE.json',
            'PRELIMINARY_FOUR_REPEAT_AUDIT.json')
assert all((REPORT / name).is_file() for name in required)
assert sha256(REPORT / 'TRANSITION_EQUIVALENCE.log') == sha256(ROOT / 'transition_equivalence.log')
data_hashes = read(REPORT / 'DATA_SHA256.json')
assert {key: len(rows) for key, rows in data_hashes.items()} == {
    'd50_train_validation': 50, 'd100_extra': 50,
    'oracle_anchors': 12, 'oracle_candidate_pools': 12,
    'oracle_branches': 3072}
for rows in data_hashes.values():
    for relative, expected_hash in rows.items():
        assert sha256(REPO / relative) == expected_hash, relative
published_oracle = read(REPORT / 'ORACLE_RESULTS.json')
assert published_oracle == dict(development=dev['oracle'],
                                development_reliability=dev['reliability'],
                                final=final['oracle'],
                                final_reliability=final['reliability'])
published_scores = read(REPORT / 'CANDIDATE_Q_SCORES.json')
for split, evaluation in (('development', dev), ('final', final)):
    assert set(published_scores[split]) == set(evaluation['models'])
    for key, model in evaluation['models'].items():
        assert published_scores[split][key] == model['q_scores']
        assert set(model['q_scores']) == set(evaluation['oracle'])
        assert all(len(scores) == 32 for scores in model['q_scores'].values())
published_summary = read(REPORT / 'EVALUATION_SUMMARY.json')
assert published_summary['selection'] == lock
for split, evaluation in (('development', dev), ('final', final)):
    assert published_summary[split] == {
        key: model['summary'] for key, model in evaluation['models'].items()}
if lock['closed_loop_eligible']:
    online = read(ROOT / 'online_evaluation.json')
    assert published_summary['online'] == online['summary']
    assert published_summary['online_paired'] == online['paired']
else:
    assert published_summary['online'] is None
    assert published_summary['online_paired'] is None
assert read(REPORT / 'INPUT_AUDIT.json')['full_checkpoint_rehashed'] is True
assert read(REPORT / 'PRELIMINARY_FOUR_REPEAT_AUDIT.json')['summary']['branch_count'] == 1024
assert read(REPORT / 'EXECUTION_AUDIT.json')['mode'] == 'dual local Ubuntu shared server'
assert read(REPORT / 'TJU_SIM_PILOT_AUDIT.json')['canonical_records_added'] == 0
assert read(REPORT / 'JG_SIM_SHARED_SERVER_AUDIT.json')['canonical_records_added'] == 0
assert read(REPORT / 'THIRD_WORKER_AUDIT.json')['canonical_records_added'] == 0
assert read(REPORT / 'THIRD_WORKER_PILOT_GATE.json')['deployment_allowed'] is False
assert len(list((REPORT / 'curves').glob('**/curve.json'))) == 24
assert (REPORT / 'scripts/verify_complete.py').is_file()
assert (REPORT / 'scripts/tju_sim_pilot/remote_replay.log').is_file()
published = (ROOT / 'GITHUB_REPORT_PUSHED').read_text().strip()
local = subprocess.check_output(['git', '-C', str(PUBLISH), 'rev-parse', 'HEAD'], text=True).strip()
remote = subprocess.check_output(['git', '-C', str(PUBLISH), 'ls-remote', 'origin', 'refs/heads/main'],
                                 text=True).split()[0]
assert published == local == remote
assert (PUBLISH / 'stage_report/expert_support/offline_q_oracle_benchmark/README.md').is_file()
print(json.dumps(dict(status='complete',oracle_branches=total,training_checkpoints=96,
                      figures=6,report=str(REPORT),github_commit=remote),indent=2))
