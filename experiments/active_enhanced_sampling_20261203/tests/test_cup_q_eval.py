import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.cup_q_eval import select_index


class CupQEvalTest(unittest.TestCase):
    def test_q_extrema_have_fixed_risk_direction(self):
        scores = np.array([4.0, -2.0, 1.0, -2.0], dtype=float)
        self.assertEqual(select_index(scores, 'max'), 0)
        self.assertEqual(select_index(scores, 'min'), 1)
        with self.assertRaises(ValueError):
            select_index(np.array([1.0, np.nan]), 'max')


if __name__ == '__main__':
    unittest.main()
