import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle_metrics import score_anchor


class OracleMetricTests(unittest.TestCase):
    def test_failure_gain_and_action_r2(self):
        q = np.array([3., 1., 2.])
        returns = np.array([[3., 3.], [1., 1.], [2., 2.]])
        fails = np.array([[1., 1.], [0., 0.], [0., 1.]])
        row = score_anchor(q, returns, fails)
        self.assertAlmostEqual(row['random_failure_rate'], .5)
        self.assertEqual(row['max_failure_rate'], 1.)
        self.assertEqual(row['min_failure_rate'], 0.)
        self.assertAlmostEqual(row['failure_selection_gain'], .5)
        self.assertAlmostEqual(row['action_r2'], 1.)

    def test_constant_failure_label_is_undefined_correlation(self):
        row = score_anchor(np.array([1., 2.]),
                           np.array([[1., 2.], [2., 3.]]),
                           np.ones((2, 2)))
        self.assertIsNone(row['qf_spearman'])
        self.assertIsNone(row['qf_pearson'])
        self.assertEqual(row['random_failure_rate'], 1.)


if __name__ == '__main__':
    unittest.main()
