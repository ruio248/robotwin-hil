"""Normalized expert distances and VGAS-inspired reverse risk ranking."""

import numpy as np
import torch
from torch.nn import functional as F


def normalized_chunk_distance(expert, candidates, action_scale):
    expert = np.asarray(expert, dtype=np.float32)
    candidates = np.asarray(candidates, dtype=np.float32)
    scale = np.asarray(action_scale, dtype=np.float32)
    if expert.ndim != 3 or expert.shape[1:] != (10, 14):
        raise ValueError('Expected expert chunks [states, 10, 14]')
    if candidates.ndim != 4 or candidates.shape[0] != len(expert) or candidates.shape[2:] != (10, 14):
        raise ValueError('Expected candidate chunks [states, candidates, 10, 14]')
    if scale.shape != (14,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Expected positive 14-dimensional action scale')
    diff = (candidates - expert[:, None]) / scale
    distance = np.square(diff).sum(axis=-1).mean(axis=-1)
    if not np.isfinite(distance).all():
        raise ValueError('Non-finite normalized distance')
    return distance


def reverse_geometry_loss(scores, distances, delta):
    """Mean softplus(q_nearer - q_farther) over valid ordered pairs."""
    if scores.shape != distances.shape or scores.ndim != 2:
        raise ValueError('Scores and distances must have equal [batch, candidates] shape')
    if not np.isfinite(delta) or delta < 0:
        raise ValueError('Distance margin must be nonnegative and finite')
    gap = distances[:, :, None] - distances[:, None, :]
    valid = gap > delta
    if not torch.any(valid):
        return scores.sum() * 0
    reversed_score_gap = scores[:, None, :] - scores[:, :, None]
    return F.softplus(reversed_score_gap[valid]).mean()


def training_distance_margin(training_distances):
    """25th percentile of positive within-observation distance differences."""
    positive = []
    for distance in training_distances:
        distance = np.asarray(distance, dtype=np.float32)
        if distance.ndim != 2 or not np.isfinite(distance).all():
            raise ValueError('Expected finite [observations, candidates] distances')
        gaps = distance[:, :, None] - distance[:, None, :]
        positive.append(gaps[gaps > 0])
    if not positive or not any(len(gaps) for gaps in positive):
        raise ValueError('Training cache has no positive distance differences')
    return float(np.quantile(np.concatenate(positive), .25))
