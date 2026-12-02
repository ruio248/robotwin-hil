"""Score frozen expert candidate sets with an action-conditioned risk network."""

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import reverse_geometry_loss


def score_candidate_sets(model, features, state, actions, remaining_time):
    """Return [observations, candidates] scores with shared state per pool."""
    if (features.ndim != 2 or features.shape[1] != 1536
            or state.shape != (len(features), 14)
            or actions.ndim != 4 or actions.shape[0] != len(features)
            or actions.shape[2:] != (10, 14)
            or remaining_time.shape != (len(features),)):
        raise ValueError('Expected aligned expert observations and H10 candidate pools')
    count, candidates = actions.shape[:2]
    repeated_features = features[:, None].expand(count, candidates, 1536).reshape(-1, 1536)
    repeated_state = state[:, None].expand(count, candidates, 14).reshape(-1, 14)
    repeated_time = remaining_time[:, None].expand(count, candidates).reshape(-1, 1)
    return model(repeated_features, repeated_state,
                 actions.reshape(-1, 10, 14), repeated_time).reshape(count, candidates)


def train_geometry_step(model, optimizer, batch, delta):
    scores = score_candidate_sets(model, batch['features'], batch['state'],
                                  batch['actions'], batch['remaining_time'])
    loss = reverse_geometry_loss(scores, batch['distances'], delta)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach().cpu())


@torch.no_grad()
def geometry_diagnostics(model, data, delta, batch_size=16):
    if batch_size < 1:
        raise ValueError('Geometry validation batch size must be positive')
    total_loss = total_correct = total_pairs = total_spread = 0.0
    observations = len(data['features'])
    for first in range(0, observations, batch_size):
        batch = {key: value[first:first + batch_size] for key, value in data.items()}
        scores = score_candidate_sets(model, batch['features'], batch['state'],
                                      batch['actions'], batch['remaining_time'])
        distances = batch['distances']
        if scores.shape != distances.shape:
            raise ValueError('Held-out candidate scores and distances do not align')
        valid = distances[:, :, None] - distances[:, None, :] > delta
        gaps = scores[:, :, None] - scores[:, None, :]
        total_loss += float(F.softplus(-gaps[valid]).sum().cpu())
        total_correct += float(((gaps[valid] > 0).float()
                                + .5 * (gaps[valid] == 0).float()).sum().cpu())
        total_pairs += int(valid.sum())
        total_spread += float((scores.max(dim=1).values - scores.min(dim=1).values).sum().cpu())
    if not observations or not total_pairs:
        raise ValueError('Held-out expert cache has no valid geometry pairs')
    return dict(observations=observations, valid_pairs=int(total_pairs),
                loss=total_loss / total_pairs, pairwise_accuracy=total_correct / total_pairs,
                mean_score_spread=total_spread / observations)
