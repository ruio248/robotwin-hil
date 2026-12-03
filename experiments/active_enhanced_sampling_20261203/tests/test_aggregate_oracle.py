import unittest

from experiments.active_enhanced_sampling_20261203.aggregate_oracle import paired_difference


class AggregateOracleTest(unittest.TestCase):
    def test_paired_correlation_excludes_undefined_anchor_without_zero_imputation(self):
        def method(values):
            return {'development': {'per_anchor': {
                str(seed): {'430001:0': {'qd_spearman': values[0]},
                            '430002:2': {'qd_spearman': values[1]}}
                for seed in (1042, 2042, 3042)}}}
        first = method((.8, None))
        second = method((.2, .9))
        result = paired_difference(first, second, 'development', 'qd_spearman')
        self.assertEqual(result['common_defined_seed_anchors'], 3)
        self.assertAlmostEqual(result['mean_difference'], .6)
        self.assertEqual(result['positive_count'], 3)


if __name__ == '__main__':
    unittest.main()
