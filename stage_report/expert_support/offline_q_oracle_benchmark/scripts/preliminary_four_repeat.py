"""Data-quality check after four of eight planned Oracle continuations.

This diagnostic never scores learned Q models or changes model selection.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
ORACLE = ROOT / 'oracle12'
FIRST = (701001, 701002)
SECOND = (701005, 701006)
plan = json.loads((ORACLE / 'anchor_plan.json').read_text())['anchors']
development = [row for row in plan if row['split'] == 'development']
assert len(development) == 8


def correlation(left, right):
    if np.ptp(left) <= 1e-10 or np.ptp(right) <= 1e-10:
        return None
    value = float(spearmanr(left, right).statistic)
    return value if np.isfinite(value) else None


def average(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


rows = []
for anchor in development:
    seed = anchor['scene_seed']
    data = {}
    for stream in FIRST + SECOND:
        records = []
        for candidate in range(32):
            path = ORACLE / str(seed) / 'branches' / str(stream) / f'{candidate}.json'
            record = json.loads(path.read_text())
            assert (record['scene_seed'], record['candidate'], record['continuation_seed'],
                    record['anchor_query']) == (seed, candidate, stream, anchor['query_index'])
            assert max(record['restoration'].values()) <= 1e-6
            assert record['failure'] == int(not record['success'])
            assert abs(record['discounted_return'] - sum(
                reward * .9 ** index for index, reward in enumerate(record['rewards']))) < 1e-5
            records.append(record)
        data[stream] = records

    returns = np.array([[data[stream][i]['discounted_return'] for i in range(32)]
                        for stream in FIRST + SECOND], dtype=np.float64)
    failures = np.array([[data[stream][i]['failure'] for i in range(32)]
                         for stream in FIRST + SECOND], dtype=np.float64)
    q_first, q_second = returns[:2].mean(0), returns[2:].mean(0)
    f_first, f_second = failures[:2].mean(0), failures[2:].mean(0)
    selected = int(np.argmax(q_first))
    rows.append(dict(scene_seed=seed,planned_phase=anchor['planned_phase'],
                     query_index=anchor['query_index'],
                     qd_split_spearman=correlation(q_first, q_second),
                     qf_split_spearman=correlation(f_first, f_second),
                     mean_candidate_return_variance=float(returns.var(axis=0, ddof=1).mean()),
                     mean_candidate_return_standard_error=float(
                         (returns.std(axis=0, ddof=1) / np.sqrt(4)).mean()),
                     qd_first_range=float(np.ptp(q_first)),
                     qd_second_range=float(np.ptp(q_second)),
                     failure_rate_saturated=bool(np.ptp(failures.mean(0)) <= 1e-10),
                     cross_half_selected_gain=float(q_second[selected] - q_second.mean())))

result = dict(created_at=datetime.now().astimezone().isoformat(),
              purpose='four-repeat Oracle collection quality; no Q model selection',
              streams=dict(first=FIRST,second=SECOND),
              anchors=rows,
              summary=dict(anchor_count=len(rows),branch_count=len(rows) * 32 * 4,
                           mean_qd_split_spearman=average(row['qd_split_spearman'] for row in rows),
                           mean_qf_split_spearman=average(row['qf_split_spearman'] for row in rows),
                           mean_candidate_return_variance=average(
                               row['mean_candidate_return_variance'] for row in rows),
                           mean_candidate_return_standard_error=average(
                               row['mean_candidate_return_standard_error'] for row in rows),
                           failure_saturated_anchors=sum(row['failure_rate_saturated'] for row in rows),
                           mean_cross_half_selected_gain=average(
                               row['cross_half_selected_gain'] for row in rows)))
path = ORACLE / 'preliminary_four_repeat_audit.json'
assert not path.exists(), 'Preliminary audit already written; do not overwrite'
path.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result['summary'], indent=2))
