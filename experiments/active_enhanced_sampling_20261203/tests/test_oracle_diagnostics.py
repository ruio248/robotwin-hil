import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.oracle_diagnostics import (
    paired_anchor_metric_difference, three_seed_metric_summary,
    within_anchor_failure_quartiles)


class OracleDiagnosticsTest(unittest.TestCase):
    def test_three_seed_summary_preserves_undefined_seed_count(self):
        result = three_seed_metric_summary({1042: 0.1, 2042: 0.2, 3042: 0.3})
        self.assertEqual(result['defined_seeds'], 3)
        self.assertAlmostEqual(result['mean'], 0.2)
        self.assertAlmostEqual(result['std'], 0.1)
        partial = three_seed_metric_summary({1042: 0.1, 2042: None, 3042: 0.3})
        self.assertEqual(partial['defined_seeds'], 2)
        with self.assertRaisesRegex(ValueError, 'three protocol seeds'):
            three_seed_metric_summary({1042: 0.1, 2042: 0.2})

    def test_paired_difference_uses_only_common_defined_anchors(self):
        first = [dict(scene_seed=1, query_index=0, metrics={'qd_spearman': 0.8}),
                 dict(scene_seed=2, query_index=1, metrics={'qd_spearman': None}),
                 dict(scene_seed=3, query_index=0, metrics={'qd_spearman': 0.5})]
        second = [dict(scene_seed=3, query_index=0, metrics={'qd_spearman': 0.3}),
                  dict(scene_seed=1, query_index=0, metrics={'qd_spearman': 0.4}),
                  dict(scene_seed=2, query_index=1, metrics={'qd_spearman': 0.2})]
        result = paired_anchor_metric_difference(first, second, 'qd_spearman')
        self.assertEqual(result['common_defined_anchors'], 2)
        self.assertAlmostEqual(result['mean_difference'], 0.3)
        self.assertEqual([row['scene_seed'] for row in result['anchors']], [1, 3])
        with self.assertRaisesRegex(ValueError, 'same frozen anchors'):
            paired_anchor_metric_difference(first[:-1], second, 'qd_spearman')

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
