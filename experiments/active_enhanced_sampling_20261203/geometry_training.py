"""Score frozen expert candidate sets with an action-conditioned risk network."""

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
