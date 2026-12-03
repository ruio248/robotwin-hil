import unittest

import numpy as np
import torch

from experiments.active_enhanced_sampling_20261203.failure_oracle import mask_state_only_selection, score_items


class BatchSensitiveStateModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, features, state, remaining_time):
        return torch.arange(len(features), device=features.device, dtype=torch.float32) * 1e-6


class StateOnlyOracleTest(unittest.TestCase):
    def test_v_has_exactly_one_score_per_anchor_state(self):
        item = dict(chunks=np.zeros((32, 10, 14), dtype=np.float32),
                    features=np.zeros(1536, dtype=np.float32),
                    state=np.zeros(14, dtype=np.float32), time=0.5)
        scores = score_items(BatchSensitiveStateModel(), [item], 'v')[0]
        self.assertEqual(scores.shape, (32,))
        self.assertTrue(np.array_equal(scores, np.full(32, scores[0])))

    def test_state_only_ties_do_not_claim_action_selection_gain(self):
        metrics = dict(random_failure_rate=0.5, failure_selection_gain=0.25,
                       max_minus_min_failure=0.125, max_failure_rate=0.75,
                       min_failure_rate=0.625, qd_spearman=None)
        masked = mask_state_only_selection(metrics)
        self.assertEqual(masked['random_failure_rate'], 0.5)
        self.assertIsNone(masked['qd_spearman'])
        for key in ('failure_selection_gain', 'max_minus_min_failure',
                    'max_failure_rate', 'min_failure_rate'):
            self.assertIsNone(masked[key])


if __name__ == '__main__':
    unittest.main()
