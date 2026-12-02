import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.cup_physics_metrics import (
    failure_category, low_motion_fraction)


class CupPhysicsMetricsTest(unittest.TestCase):
    def test_low_motion_uses_actual_arm_joint_steps(self):
        joint = np.zeros((4, 14), dtype=float)
        joint[2:, 0] = .02
        result = low_motion_fraction(joint, threshold_mrad=1)
        self.assertAlmostEqual(result, 2 / 3)

    def test_failure_categories_are_geometry_based(self):
        coaster = np.array([[0, 0, 0], [0, 0, 0]], dtype=float)
        cup = np.array([[.2, 0, .1], [.2, 0, .1]], dtype=float)
        self.assertEqual(failure_category(cup, coaster, False)['type'], 'no_lift')
        cup[-1, 2] = -.2
        self.assertEqual(failure_category(cup, coaster, False)['type'], 'off_table')
        cup[-1] = [.1, 0, .15]
        self.assertEqual(failure_category(cup, coaster, False)['type'], 'never_near_target')
        cup[-1] = [.01, 0, .15]
        self.assertEqual(failure_category(cup, coaster, False)['type'], 'near_target_not_success')
        self.assertEqual(failure_category(cup, coaster, True)['type'], 'success')


if __name__ == '__main__':
    unittest.main()
