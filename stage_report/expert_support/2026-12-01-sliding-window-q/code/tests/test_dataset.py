import sys
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import build_episode_rows, pack_rows, validate_trace_manifest


class DatasetTests(unittest.TestCase):
    def setUp(self):
        actions = np.arange(16, dtype=np.float32).reshape(4, 4, 1)
        actions[-1, 2:] = -999
        self.archive = dict(steps=np.array([0, 4, 8, 12, 14]),
                            query_features=np.array([[0], [4], [8], [12], [14]], dtype=np.float32),
                            query_state=np.array([[100], [104], [108], [112], [114]], dtype=np.float32),
                            actions=actions, success=np.array(True), limit=np.array(20))
        self.trace = dict(features=np.arange(15, dtype=np.float32)[:, None],
                          state=100 + np.arange(15, dtype=np.float32)[:, None],
                          d_score=np.arange(15, dtype=np.float32) / 20,
                          physical_actions=actions.reshape(-1, 1)[:14],
                          query_actions=actions, length=np.array(14), limit=np.array(20))
        self.original_scores = np.array([0, 4, 8, 12, 14], dtype=np.float32) / 20

    def test_original_rows_preserve_archived_partial_chunk_and_query_rewards(self):
        rows = build_episode_rows(self.archive, self.trace, self.original_scores,
                                  stride=2, horizon=4)
        original = [row for row in rows if row['original']]
        self.assertEqual([row['start'] for row in original], [0, 4, 8, 12])
        np.testing.assert_allclose([row['reward'] for row in original],
                                   [4/20, 8/20, 12/20, 14/20], atol=1e-7)
        np.testing.assert_array_equal(original[-1]['action'][:, 0], [12, 13, -999, -999])
        self.assertTrue(original[-1]['done'])
        self.assertAlmostEqual(original[0]['mc_return'],
                               4/20 + .9*8/20 + .9**2*12/20 + .9**3*14/20)

    def test_new_rows_use_true_intermediate_state_and_full_future_action(self):
        rows = build_episode_rows(self.archive, self.trace, self.original_scores,
                                  stride=2, horizon=4)
        extra = next(row for row in rows if row['start'] == 2)
        self.assertEqual(float(extra['feature'][0]), 2.)
        self.assertEqual(float(extra['next_feature'][0]), 6.)
        np.testing.assert_array_equal(extra['action'][:, 0], [2, 3, 4, 5])
        np.testing.assert_array_equal(extra['next_action'][:, 0], [6, 7, 8, 9])
        self.assertEqual(extra['phase'], 2)
        packed = pack_rows(rows, scene_seed=7)
        self.assertEqual(len(packed['reward']), 7)
        self.assertEqual(packed['action'].shape, (7, 4, 1))
        self.assertEqual(int(packed['next_action_valid'].sum()), 5)

    def test_trace_requires_matching_replay_report(self):
        with tempfile.TemporaryDirectory() as folder:
            trace=Path(folder)/'trace.npz'
            trace.write_bytes(b'verified trace')
            report=dict(trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                        source_sha256='source',discriminator_sha256='d',encoder_sha256='encoder',
                        rgb_exact=True,state_max_abs_error=0,geometry_max_abs_error=0,
                        query_boundaries_checked=3)
            validate_trace_manifest(trace,report,'source','d','encoder')
            report['trace_sha256']='tampered'
            with self.assertRaises(AssertionError):
                validate_trace_manifest(trace,report,'source','d','encoder')


if __name__ == '__main__':
    unittest.main()
