import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from window import make_windows, materialize_window, return_for_start


class WindowTests(unittest.TestCase):
    def test_stride_two_keeps_original_partial_tail_and_crosses_chunk_boundaries(self):
        rows = make_windows(length=14, stride=2, horizon=4)
        self.assertEqual([row.start for row in rows], [0, 2, 4, 6, 8, 10, 12])
        self.assertEqual([row.start for row in rows if row.original], [0, 4, 8, 12])
        self.assertEqual((rows[-1].end, rows[-1].partial, rows[-1].done), (14, True, True))
        self.assertEqual((rows[1].end, rows[1].next_start, rows[1].done), (6, 6, False))

    def test_excludes_new_nonterminal_window_without_complete_next_chunk(self):
        rows = make_windows(length=13, stride=2, horizon=4)
        self.assertEqual([row.start for row in rows], [0, 2, 4, 8, 12])
        self.assertNotIn(6, [row.start for row in rows])
        self.assertEqual((rows[-1].end, rows[-1].partial), (13, True))

    def test_materialization_uses_real_t_plus_h_action_and_reward(self):
        actions = np.arange(16, dtype=np.float32).reshape(4, 4, 1)
        actions[-1, 2:] = -999  # archived but not executed after terminal step 14
        physical = np.concatenate(actions, axis=0)[:14]
        trace = dict(features=np.arange(15, dtype=np.float32)[:, None],
                     state=100 + np.arange(15, dtype=np.float32)[:, None],
                     d_score=np.arange(15, dtype=np.float32) / 20,
                     physical_actions=physical, query_actions=actions,
                     length=14, limit=20)
        extra = next(row for row in make_windows(14, 2, 4) if row.start == 2)
        sample = materialize_window(trace, extra, horizon=4)
        np.testing.assert_array_equal(sample['action'][:, 0], [2, 3, 4, 5])
        np.testing.assert_array_equal(sample['next_action'][:, 0], [6, 7, 8, 9])
        self.assertEqual(float(sample['next_feature'][0]), 6.)
        self.assertAlmostEqual(float(sample['reward']), 6 / 20)
        self.assertFalse(sample['done'])
        terminal = next(row for row in make_windows(14, 2, 4) if row.start == 12)
        tail = materialize_window(trace, terminal, horizon=4)
        np.testing.assert_array_equal(tail['action'][:, 0], [12, 13, -999, -999])
        self.assertTrue(tail['done'])
        self.assertIsNone(tail['next_action'])

    def test_mc_return_advances_by_horizon_and_includes_terminal_partial(self):
        score = np.arange(15, dtype=np.float32)
        self.assertAlmostEqual(return_for_start(2, 14, 4, score, .9), 6 + .9 * 10 + .9**2 * 14)
        self.assertAlmostEqual(return_for_start(12, 14, 4, score, .9), 14)


if __name__ == '__main__':
    unittest.main()
