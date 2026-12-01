import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filtering import aligned_mask, sampling_probabilities, bootstrap_reference_counts


class FilteringTests(unittest.TestCase):
    def test_exact_alignment_and_mask(self):
        dataset = dict(scene_seed=np.array([1, 1, 2]), start=np.array([0, 200, 202]),
                       end=np.array([10, 210, 212]), original=np.array([True, True, False]),
                       episode_success=np.array([True, False, False]),
                       reward=np.array([.1, .95, .99]))
        metrics = dict(seed=dataset['scene_seed'].copy(), start=dataset['start'].copy(),
                       end=dataset['end'].copy(), original=dataset['original'].copy(),
                       success=dataset['episode_success'].copy(), reward=dataset['reward'].copy(),
                       joint_rms=np.array([0., .009, .011]),
                       shoe_max_m=np.array([0., .004, .003]))
        self.assertEqual(aligned_mask(dataset, metrics).tolist(), [False, True, False])
        metrics['start'][1] = 201
        with self.assertRaisesRegex(ValueError, 'start'):
            aligned_mask(dataset, metrics)

    def test_probabilities_apply_weight_once(self):
        mask = np.array([False, True, False])
        np.testing.assert_allclose(sampling_probabilities(mask, 'baseline'), [1/3]*3)
        np.testing.assert_allclose(sampling_probabilities(mask, 'soft'), [1/2.1, .1/2.1, 1/2.1])
        np.testing.assert_allclose(sampling_probabilities(mask, 'hard'), [.5, 0., .5])

    def test_bootstrap_reference_uses_original_timeline(self):
        seed = np.array([7, 7, 7])
        start = np.array([0, 10, 20])
        end = np.array([10, 20, 30])
        done = np.array([False, False, True])
        filtered = np.array([False, True, False])
        result = bootstrap_reference_counts(seed, start, end, done, filtered)
        self.assertEqual(result['retained_nonterminal'], 1)
        self.assertEqual(result['references_filtered'], 1)
        self.assertEqual(result['missing_reference'], 0)


if __name__ == '__main__':
    unittest.main()
