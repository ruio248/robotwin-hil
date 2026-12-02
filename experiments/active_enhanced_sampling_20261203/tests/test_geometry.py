import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import normalized_chunk_distance, reverse_geometry_loss, training_distance_margin


class GeometryTest(unittest.TestCase):
    def test_distance_uses_normalized_joint_scale_and_expert_is_zero(self):
        expert = np.zeros((1, 10, 14), dtype=np.float32)
        candidates = np.zeros((1, 2, 10, 14), dtype=np.float32)
        candidates[0, 1, :, 0] = 2
        scale = np.ones(14, dtype=np.float32)
        scale[0] = 2
        distance = normalized_chunk_distance(expert, candidates, scale)
        self.assertEqual(distance.shape, (1, 2))
        self.assertTrue(np.allclose(distance, [[0., 1.]]))

    def test_farther_candidate_gets_higher_risk_score(self):
        distances = torch.tensor([[0., 1., 2.]])
        correct = torch.tensor([[0., 1., 2.]])
        reversed_scores = torch.tensor([[2., 1., 0.]])
        self.assertLess(reverse_geometry_loss(correct, distances, .25).item(),
                        reverse_geometry_loss(reversed_scores, distances, .25).item())

    def test_margin_uses_only_supplied_training_distances(self):
        train = [np.array([[0., 1., 3.]], dtype=np.float32)]
        heldout = np.array([[0., 1000., 3000.]], dtype=np.float32)
        margin = training_distance_margin(train)
        self.assertGreater(margin, 0.)
        self.assertLess(margin, 3.)
        self.assertEqual(margin, training_distance_margin(train))
        self.assertNotEqual(margin, training_distance_margin([heldout]))


if __name__ == '__main__':
    unittest.main()
