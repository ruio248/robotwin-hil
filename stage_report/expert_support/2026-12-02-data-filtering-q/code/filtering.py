"""Row-aligned stagnation mask and sampling-only filtering utilities."""
import numpy as np


def aligned_mask(dataset, metrics):
    pairs = (('scene_seed', 'seed'), ('start', 'start'), ('end', 'end'),
             ('original', 'original'), ('episode_success', 'success'), ('reward', 'reward'))
    n = len(dataset['reward'])
    for left, right in pairs:
        a, b = np.asarray(dataset[left]), np.asarray(metrics[right])
        if len(a) != n or not np.array_equal(a, b):
            raise ValueError(f'window metric alignment mismatch: {left}/{right}')
    return ((~np.asarray(metrics['success'], dtype=bool))
            & (np.asarray(metrics['start']) >= 200)
            & (np.asarray(metrics['joint_rms']) < .01)
            & (np.asarray(metrics['shoe_max_m']) < .005)
            & (np.asarray(metrics['reward']) >= .95))


def sampling_probabilities(mask, variant):
    mask = np.asarray(mask, dtype=bool)
    if variant == 'baseline':
        weight = np.ones(len(mask), dtype=np.float64)
    elif variant == 'soft':
        weight = np.where(mask, .1, 1.).astype(np.float64)
    elif variant == 'hard':
        weight = (~mask).astype(np.float64)
    else:
        raise ValueError(f'unknown variant: {variant}')
    if not np.isfinite(weight.sum()) or weight.sum() <= 0:
        raise ValueError('empty sampling distribution')
    return weight / weight.sum()


def bootstrap_reference_counts(seed, start, end, done, filtered):
    seed = np.asarray(seed)
    start = np.asarray(start)
    end = np.asarray(end)
    done = np.asarray(done, dtype=bool)
    filtered = np.asarray(filtered, dtype=bool)
    if not all(len(a) == len(seed) for a in (start, end, done, filtered)):
        raise ValueError('bootstrap arrays differ in length')
    lookup = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(seed, start))}
    if len(lookup) != len(seed):
        raise ValueError('duplicate scene/time transition')
    retained_nonterminal = references_filtered = missing = 0
    for i in np.flatnonzero((~filtered) & (~done)):
        retained_nonterminal += 1
        j = lookup.get((int(seed[i]), int(end[i])))
        if j is None:
            missing += 1
        elif filtered[j]:
            references_filtered += 1
    return dict(retained_nonterminal=retained_nonterminal,
                references_filtered=references_filtered,
                missing_reference=missing,
                reference_fraction=(references_filtered / retained_nonterminal
                                    if retained_nonterminal else 0.))
