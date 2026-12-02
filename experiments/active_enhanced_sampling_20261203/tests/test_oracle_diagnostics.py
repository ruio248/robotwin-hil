import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.oracle_diagnostics import within_anchor_failure_quartiles


class OracleDiagnosticsTest(unittest.TestCase):
    def test_quartiles_use_within_anchor_rank_and_exclude_constant_scores(self):
        base = np.arange(32, dtype=float)
        failure = np.repeat((base >= 16).astype(float)[:, None], 8, axis=1)
        result = within_anchor_failure_quartiles(
            [base, 1000 + 10 * base, np.ones(32)],
            [failure, failure, failure])
        self.assertEqual(result['anchor_count'], 3)
        self.assertEqual(result['defined_anchors'], 2)
        self.assertEqual(result['failure_rate_by_score_quartile_low_to_high'],
                         [0.0, 0.0, 1.0, 1.0])


if __name__ == '__main__':
    unittest.main()
