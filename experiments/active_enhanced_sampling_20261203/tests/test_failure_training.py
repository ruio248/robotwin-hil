import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_failure import summarize_predictions


class FailureTrainingTest(unittest.TestCase):
    def test_auc_bce_and_episode_balancing_are_separate(self):
        labels = np.array([0, 0, 1], dtype=np.float32)
        logits = np.log(np.array([.1, .2, .8]) / (1 - np.array([.1, .2, .8])))
        episodes = np.array([10, 10, 20])
        result = summarize_predictions(logits, labels, episodes)
        losses = -np.log([.9, .8, .8])
        self.assertAlmostEqual(result['state_bce'], np.mean(losses))
        self.assertAlmostEqual(result['episode_balanced_bce'],
                               (np.mean(losses[:2]) + losses[2]) / 2)
        self.assertAlmostEqual(result['state_auc'], 1.0)
        self.assertEqual(result['episodes'], 2)


if __name__ == '__main__':
    unittest.main()
