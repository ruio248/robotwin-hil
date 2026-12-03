"""Scale-independent action diagnostics on frozen Oracle candidate pools."""

import numpy as np


def within_anchor_failure_quartiles(scores_by_anchor, failures_by_anchor):
    """Macro failure rates for ascending score quartiles within each anchor."""
    if len(scores_by_anchor) != len(failures_by_anchor) or not scores_by_anchor:
        raise ValueError('Expected paired nonempty Oracle anchors')
    rates = []
    for scores, failures in zip(scores_by_anchor, failures_by_anchor):
        scores = np.asarray(scores, dtype=float)
        failures = np.asarray(failures, dtype=float)
        if (scores.shape != (32,) or failures.shape != (32, 8)
                or not np.isfinite(scores).all() or not np.isfinite(failures).all()
                or not np.isin(failures, [0, 1]).all()):
            raise ValueError('Oracle quartiles require finite K32 scores and eight binary continuations')
        if np.ptp(scores) <= 1e-10:
            continue
        ordered = np.argsort(scores, kind='stable')
        rates.append([float(failures[part].mean()) for part in np.array_split(ordered, 4)])
    return dict(anchor_count=len(scores_by_anchor), defined_anchors=len(rates),
                failure_rate_by_score_quartile_low_to_high=(
                    np.asarray(rates).mean(axis=0).tolist() if rates else None))


def paired_anchor_metric_difference(first_rows, second_rows, metric):
    """Compare two models only where the same fixed anchor defines a metric."""
    def indexed(rows):
        result = {}
        for row in rows:
            identity = (int(row['scene_seed']), int(row['query_index']))
            if identity in result:
                raise ValueError(f'Duplicate Oracle anchor: {identity}')
            result[identity] = row['metrics'][metric]
        return result

    first, second = indexed(first_rows), indexed(second_rows)
    if not first or set(first) != set(second):
        raise ValueError('Paired Oracle models must cover the same frozen anchors')
    pairs = []
    for seed, query in sorted(first):
        a, b = first[(seed, query)], second[(seed, query)]
        if a is None or b is None or np.isnan(a) or np.isnan(b):
            continue
        if not np.isfinite(a) or not np.isfinite(b):
            raise ValueError('Infinite Oracle metric')
        pairs.append(dict(scene_seed=seed, query_index=query, first=float(a),
                          second=float(b), difference=float(a - b)))
    differences = np.asarray([row['difference'] for row in pairs], dtype=float)
    return dict(metric=metric, common_defined_anchors=len(pairs),
                mean_difference=float(differences.mean()) if len(pairs) else None,
                std_difference=float(differences.std(ddof=1)) if len(pairs) > 1 else None,
                anchors=pairs)


def three_seed_metric_summary(values_by_seed):
    """Report mean and sample SD across the fixed three protocol seeds."""
    values = {int(seed): value for seed, value in values_by_seed.items()}
    if set(values) != {1042, 2042, 3042}:
        raise ValueError('Expected the three protocol seeds')
    defined = []
    for seed in sorted(values):
        value = values[seed]
        if value is None or np.isnan(value):
            continue
        if not np.isfinite(value):
            raise ValueError(f'Infinite model metric for seed {seed}')
        defined.append(float(value))
    return dict(seeds=[1042, 2042, 3042], defined_seeds=len(defined),
                mean=float(np.mean(defined)) if defined else None,
                std=float(np.std(defined, ddof=1)) if len(defined) > 1 else None,
                by_seed={str(seed): values[seed] for seed in sorted(values)})
