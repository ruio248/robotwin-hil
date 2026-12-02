import unittest

import numpy as np
import torch

from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ
from experiments.active_enhanced_sampling_20261203.geometry_training import score_candidate_sets


class GeometryTrainingTest(unittest.TestCase):
    def test_scores_repeated_state_with_distinct_actions_and_keeps_gradient(self):
        torch.manual_seed(7)
        norm = {key: np.zeros(14, dtype=np.float32) for key in ('state_mean', 'action_mean')}
        norm.update({key: np.ones(14, dtype=np.float32) for key in ('state_scale', 'action_scale')})
        model = FailureQ(norm)
        features = torch.zeros(2, 1536)
        state = torch.zeros(2, 14)
        time = torch.tensor([1.0, 0.5])
        actions = torch.zeros(2, 3, 10, 14)
        actions[0, 1] = 0.5
        actions[0, 2] = 1.0
        actions[1, 1] = 0.5
        actions[1, 2] = 1.0
        scores = score_candidate_sets(model, features, state, actions, time)
        self.assertEqual(tuple(scores.shape), (2, 3))
        with torch.no_grad():
            expected = model(features[:1].expand(3, -1), state[:1].expand(3, -1),
                             actions[0], time[:1, None].expand(3, -1))
        torch.testing.assert_close(scores[0], expected)
        scores.sum().backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
