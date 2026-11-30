"""Archived query features must use the source episode's encoder batch."""
import sys
import unittest
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
REPO = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(REPO / 'experiments/occupancy_cup_20261125'))
sys.path.insert(0, str(REPO / 'outputs/offline_q_oracle_benchmark_20261130/collect50/control'))

import common
import train_occupancy as td
from replay_episode import encode_and_score, source_episode


class ReplayQueryFeatureBatchTest(unittest.TestCase):
    def test_archived_query_rgb_reproduces_archived_features(self):
        _, path, _, _ = source_episode(420000)
        with np.load(path) as stored:
            rgb = stored['rgb'].copy()
            state = np.asarray(stored['query_state'], dtype=np.float32)
            reference = stored['query_features'].copy()
        actual = dict(rgb=rgb, state=state)
        archive = dict(steps=np.arange(len(rgb)), query_features=reference)
        features, _, error, _, _ = encode_and_score(actual, archive, td, common)
        self.assertEqual(features.shape, reference.shape)
        self.assertLessEqual(error, 1e-4)


if __name__ == '__main__':
    unittest.main()
