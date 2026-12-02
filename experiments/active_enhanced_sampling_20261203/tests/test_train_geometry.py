import unittest

from experiments.active_enhanced_sampling_20261203.train_geometry import select_geometry_step


class TrainGeometryTest(unittest.TestCase):
    def test_checkpoint_selection_uses_heldout_geometry_loss(self):
        curve = [
            dict(step=1000, train=dict(loss=0.10), validation=dict(loss=0.55)),
            dict(step=3000, train=dict(loss=0.05), validation=dict(loss=0.40)),
            dict(step=5000, train=dict(loss=0.01), validation=dict(loss=0.47)),
        ]
        self.assertEqual(select_geometry_step(curve), 3000)


if __name__ == '__main__':
    unittest.main()
