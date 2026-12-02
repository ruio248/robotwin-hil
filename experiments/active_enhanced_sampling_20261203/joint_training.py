"""Shared MC-D critic supervision with optional expert geometry ranking."""

import math

from torch.nn import functional as F

from .geometry import reverse_geometry_loss
from .geometry_training import score_candidate_sets


def mc_egr_loss(model, mc_batch, geometry_batch, delta, lambda_g):
    """Apply both losses to the same action-conditioned Q network."""
    if not math.isfinite(lambda_g) or lambda_g < 0:
        raise ValueError('Geometry loss coefficient must be finite and nonnegative')
    predicted = model(mc_batch['features'], mc_batch['state'], mc_batch['actions'],
                      mc_batch['remaining_time'][:, None])
    mc_loss = F.mse_loss(predicted, mc_batch['mc_return'])
    if lambda_g:
        scores = score_candidate_sets(model, geometry_batch['features'],
                                      geometry_batch['state'], geometry_batch['actions'],
                                      geometry_batch['remaining_time'])
        geometry_loss = reverse_geometry_loss(scores, geometry_batch['distances'], delta)
    else:
        geometry_loss = mc_loss.new_zeros(())
    return dict(total=mc_loss + lambda_g * geometry_loss,
                mc=mc_loss, geometry=geometry_loss)
