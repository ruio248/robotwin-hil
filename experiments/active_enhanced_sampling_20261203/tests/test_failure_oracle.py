import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ, FailureV
from experiments.active_enhanced_sampling_20261203.failure_oracle import score_items


class FailureOracleTest(unittest.TestCase):
    def test_q_scores_each_candidate_and_v_is_state_only(self):
        norm = {key: np.zeros(14, dtype=np.float32) for key in ('state_mean', 'action_mean')}
        norm.update({key: np.ones(14, dtype=np.float32) for key in ('state_scale', 'action_scale')})
        item = dict(features=np.zeros(1536, dtype=np.float32),
                    state=np.zeros(14, dtype=np.float32), time=.7,
                    chunks=np.zeros((4, 10, 14), dtype=np.float32))
        item['chunks'][1] = 1
        q = score_items(FailureQ(norm).eval(), [item], kind='q')
        v = score_items(FailureV(norm).eval(), [item], kind='v')
        self.assertEqual(q[0].shape, (4,))
        self.assertEqual(v[0].shape, (4,))
        self.assertTrue(np.isfinite(q[0]).all())
        self.assertTrue(np.all(v[0] == v[0][0]))


if __name__ == '__main__':
    unittest.main()
