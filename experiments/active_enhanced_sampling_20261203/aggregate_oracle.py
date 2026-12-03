"""Aggregate frozen Oracle comparisons after every shoes phase is complete."""

import argparse
import json
from pathlib import Path

import numpy as np

from .oracle_diagnostics import three_seed_metric_summary
from .run_supervised_egr_phase5_6 import SEEDS, atomic_json, sha256


METRICS = ('qd_spearman', 'qf_spearman', 'failure_selection_gain',
           'max_minus_min_failure', 'learned_q_range', 'action_r2')
SPECS = (
    ('failure_q', 'phase2', 'q', None),
    ('failure_q_fixed10k', 'phase6', 'q', None),
    ('failure_v', 'phase2', 'v', None),
    ('egr_only', 'phase4', 'egr', None),
    ('mc_only_matched', 'phase5', 'mc_control', None),
    ('mc_egr', 'phase5', 'mc_egr', None),
    ('failure_egr', 'phase6', 'failure_egr', None),
    ('dual_no_egr_mc', 'phase7', 'dual_no_egr', 'mc'),
    ('dual_no_egr_failure', 'phase7', 'dual_no_egr', 'failure'),
    ('dual_no_egr_fusion', 'phase7', 'dual_no_egr', 'fusion'),
    ('full_mc', 'phase7', 'full', 'mc'),
    ('full_failure', 'phase7', 'full', 'failure'),
    ('full_fusion', 'phase7', 'full', 'fusion'),
)


def anchor_identity(row):
    return int(row['scene_seed']), int(row['query_index'])


def failure_quartiles(rows):
    """Average true eight-continuation failure rates by within-anchor score rank."""
    defined = []
    per_anchor = {}
    for row in rows:
        scores = np.asarray(row['score_logits'], dtype=float)
        failures = np.asarray(row['oracle_qf'], dtype=float)
        if (scores.shape != (32,) or failures.shape != (32,)
                or not np.isfinite(scores).all() or not np.isfinite(failures).all()
                or np.any((failures < 0) | (failures > 1))):
            raise ValueError('Oracle quartiles require finite K32 scores and failure probabilities')
        key = f'{anchor_identity(row)[0]}:{anchor_identity(row)[1]}'
        if np.ptp(scores) <= 1e-10:
            per_anchor[key] = None
            continue
        order = np.argsort(scores, kind='stable')
        rates = [float(failures[indices].mean()) for indices in np.array_split(order, 4)]
        defined.append(rates)
        per_anchor[key] = rates
    return dict(anchor_count=len(rows), defined_anchors=len(defined),
                low_to_high_mean=np.asarray(defined).mean(axis=0).tolist() if defined else None,
                per_anchor=per_anchor)


def load_result(path, stage, seed, head):
    payload = json.loads(path.read_text())
    if (payload['stage'] != stage or payload['seed'] != seed
            or payload['anchor_count'] != (8 if stage == 'development' else 4)
            or payload['candidate_count'] != 32 or payload['continuation_count'] != 8):
        raise ValueError(f'Incomplete Oracle result: {path}')
    rows = payload['anchors']
    identities = [anchor_identity(row) for row in rows]
    if len(set(identities)) != len(rows):
        raise ValueError(f'Duplicate Oracle anchor: {path}')
    for row in rows:
        if row['split'] != stage:
            raise ValueError(f'Oracle anchor split mismatch: {path}')
    if head is not None:
        rows = [dict(row, metrics=row['metrics'][head],
                     score_logits=row['scores'][head]) for row in rows]
    return dict(path=str(path), sha256=sha256(path),
                checkpoint_sha256=payload['checkpoint_sha256'],
                metrics={metric: payload['summary'][head][metric] if head else payload['summary'][metric]
                         for metric in METRICS}, anchors=rows,
                failure_quartiles=failure_quartiles(rows))


def summarize_method(report, phase, kind, head):
    by_stage = {}
    for stage in ('development', 'final'):
        oracle_root = report / phase / 'oracle'
        if phase != 'phase4':
            oracle_root = oracle_root / kind
        by_seed = {seed: load_result(oracle_root / str(seed) / f'{stage}.json',
                                     stage, seed, head) for seed in SEEDS}
        anchor_sets = {tuple(sorted(anchor_identity(row) for row in record['anchors']))
                       for record in by_seed.values()}
        if len(anchor_sets) != 1:
            raise ValueError(f'{phase}/{kind} seeds did not use the same {stage} anchors')
        by_stage[stage] = dict(
            metrics={metric: three_seed_metric_summary({seed: by_seed[seed]['metrics'][metric]
                                                         for seed in SEEDS}) for metric in METRICS},
            source_results={str(seed): dict(path=by_seed[seed]['path'],
                                            sha256=by_seed[seed]['sha256'],
                                            checkpoint_sha256=by_seed[seed]['checkpoint_sha256'])
                            for seed in SEEDS},
            failure_quartiles={str(seed): by_seed[seed]['failure_quartiles'] for seed in SEEDS},
            per_anchor={str(seed): {f'{anchor_identity(row)[0]}:{anchor_identity(row)[1]}':
                                     {metric: row['metrics'][metric] for metric in METRICS}
                                     for row in by_seed[seed]['anchors']} for seed in SEEDS})
    return by_stage


def paired_difference(first, second, stage, metric):
    pairs = []
    for seed in SEEDS:
        a = first[stage]['per_anchor'][str(seed)]
        b = second[stage]['per_anchor'][str(seed)]
        if set(a) != set(b):
            raise ValueError('Paired Oracle methods use different anchors')
        for anchor in sorted(a):
            x, y = a[anchor][metric], b[anchor][metric]
            if x is None or y is None:
                continue
            if not np.isfinite(x) or not np.isfinite(y):
                raise ValueError('Nonfinite defined Oracle metric')
            pairs.append(dict(seed=seed, anchor=anchor, first=float(x), second=float(y),
                              difference=float(x-y)))
    differences = np.asarray([row['difference'] for row in pairs], dtype=float)
    return dict(common_defined_seed_anchors=len(pairs),
                mean_difference=float(differences.mean()) if len(pairs) else None,
                median_difference=float(np.median(differences)) if len(pairs) else None,
                positive_count=int((differences > 0).sum()),
                negative_count=int((differences < 0).sum()), anchors=pairs)


def run(args):
    report = args.report.resolve()
    required = {phase: json.loads((report / phase / f'{phase.upper()}_COMPLETE.json').read_text())
                for phase in ('phase1', 'phase2', 'phase3', 'phase4', 'phase5', 'phase6', 'phase7')}
    if not all(str(row['status']).startswith('complete_') for row in required.values()):
        raise ValueError('A phase completion gate is missing')
    models = {name: summarize_method(report, phase, kind, head)
              for name, phase, kind, head in SPECS}
    comparisons = {}
    for name, control in (('failure_egr', 'failure_q_fixed10k'),
                          ('mc_egr', 'mc_only_matched'),
                          ('full_fusion', 'dual_no_egr_fusion')):
        comparisons[f'{name}_minus_{control}'] = {
            stage: {metric: paired_difference(models[name], models[control], stage, metric)
                    for metric in ('qd_spearman', 'qf_spearman', 'failure_selection_gain',
                                   'max_minus_min_failure')}
            for stage in ('development', 'final')}
    baseline = json.loads((report / 'MC_Q_ORACLE_BASELINE_METRICS.json').read_text())
    if baseline['anchor_plan_sha256'] != json.loads((report / 'ASSET_MANIFEST.json').read_text())['oracle']['anchor_plan_sha256']:
        raise ValueError('Historical MC baseline Oracle plan changed')
    parity = json.loads((report / 'MC_Q_ORACLE_BASELINE_PARITY.json').read_text())
    if parity['anchor_plan_sha256'] != baseline['anchor_plan_sha256'] or len(parity['anchors']) != 12:
        raise ValueError('Historical MC baseline scores changed')
    baseline_quartiles = {}
    for stage in ('development', 'final'):
        control = json.loads((report / 'phase5/oracle/mc_control/1042' / f'{stage}.json').read_text())
        failures = {anchor_identity(row): row['oracle_qf'] for row in control['anchors']}
        rows = []
        for row in parity['anchors']:
            if row['split'] == stage:
                identity = anchor_identity(row)
                if identity not in failures:
                    raise ValueError('Historical MC baseline and matched control anchors differ')
                rows.append(dict(scene_seed=identity[0], query_index=identity[1],
                                 score_logits=row['scores'], oracle_qf=failures[identity]))
        if len(rows) != (8 if stage == 'development' else 4):
            raise ValueError('Historical MC baseline anchor count changed')
        baseline_quartiles[stage] = failure_quartiles(rows)
    atomic_json(report / 'ORACLE_AGGREGATE.json',
                dict(status='complete_oracle_aggregate',
                     plan_sha256=baseline['anchor_plan_sha256'],
                     historical_mc_q_s10_step5000=baseline,
                     historical_mc_q_s10_quartiles=baseline_quartiles,
                     methods=models, paired_comparisons=comparisons,
                     scope='Shoes offline Oracle only; cup closed-loop result is separate',
                     note='The frozen archive has Q-D returns and binary failure outcomes. Its Q-F label is the mean binary failure rate; no independent third target exists.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
