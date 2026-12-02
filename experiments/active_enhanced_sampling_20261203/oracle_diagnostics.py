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
