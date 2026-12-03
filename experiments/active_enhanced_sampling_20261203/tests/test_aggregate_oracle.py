import unittest
import tempfile
import json
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.aggregate_oracle import (
    METRICS, failure_quartiles, load_result, paired_difference, summarize_method)


class AggregateOracleTest(unittest.TestCase):
    def test_constant_score_anchor_has_undefined_quartile_relation(self):
        rows = [dict(scene_seed=1, query_index=0, score_logits=[0.] * 32,
                     oracle_qf=[.5] * 32)]
        result = failure_quartiles(rows)
        self.assertEqual(result['defined_anchors'], 0)
        self.assertIsNone(result['low_to_high_mean'])

    def test_phase4_paths_and_dual_head_metrics_are_loaded_from_actual_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed in (1042, 2042, 3042):
                for stage, count in (('development', 8), ('final', 4)):
                    rows = [dict(scene_seed=430000 + index, query_index=0, split=stage,
                                 metrics={metric: .25 for metric in METRICS},
                                 score_logits=[float(value) for value in range(32)],
                                 oracle_qf=[value / 32 for value in range(32)])
                            for index in range(count)]
                    payload = dict(stage=stage, seed=seed, anchor_count=count,
                                   candidate_count=32, continuation_count=8,
                                   checkpoint_sha256='fixed',
                                   summary={metric: .25 for metric in METRICS}, anchors=rows)
                    target = root / 'phase4/oracle' / str(seed) / f'{stage}.json'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(payload))
            summary = summarize_method(root, 'phase4', 'egr', None)
            self.assertEqual(summary['final']['metrics']['qd_spearman']['defined_seeds'], 3)
            target = root / 'dual.json'
            rows = [dict(scene_seed=430000 + index, query_index=0, split='development',
                         metrics={'fusion': {metric: .5 for metric in METRICS}},
                         scores={'fusion': [float(value) for value in range(32)]},
                         oracle_qf=[value / 32 for value in range(32)]) for index in range(8)]
            target.write_text(json.dumps(dict(stage='development', seed=1042,
                anchor_count=8, candidate_count=32, continuation_count=8,
                checkpoint_sha256='dual', summary={'fusion': {metric: .5 for metric in METRICS}},
                anchors=rows)))
            dual = load_result(target, 'development', 1042, 'fusion')
            self.assertEqual(dual['metrics']['qd_spearman'], .5)
            self.assertEqual(dual['anchors'][0]['score_logits'], [float(value) for value in range(32)])
            self.assertEqual(dual['failure_quartiles']['defined_anchors'], 8)
            self.assertLess(dual['failure_quartiles']['low_to_high_mean'][0],
                            dual['failure_quartiles']['low_to_high_mean'][-1])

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
