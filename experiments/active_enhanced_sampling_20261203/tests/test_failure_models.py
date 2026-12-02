import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from failure_models import FailureQ, FailureV


class FailureModelTest(unittest.TestCase):
    def test_q_and_state_only_v_output_one_logit_per_executed_chunk(self):
        norm = {key: np.zeros(14, dtype=np.float32) if key.endswith('mean')
                else np.ones(14, dtype=np.float32)
                for key in ('state_mean', 'state_scale', 'action_mean', 'action_scale')}
        q = FailureQ(norm)
        v = FailureV(norm)
        features = torch.zeros(3, 1536)
        state = torch.zeros(3, 14)
        actions = torch.zeros(3, 10, 14)
        remaining_time = torch.ones(3, 1)
        self.assertEqual(q(features, state, actions, remaining_time).shape, (3,))
        self.assertEqual(v(features, state, remaining_time).shape, (3,))
        self.assertEqual(q.net[0].in_features, 1691)
        self.assertEqual(v.net[0].in_features, 1551)


if __name__ == '__main__':
    unittest.main()
