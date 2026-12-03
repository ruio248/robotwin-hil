import unittest

import numpy as np

from experiments.active_enhanced_sampling_20261203.supervision_data import discounted_returns


class SupervisionDataTest(unittest.TestCase):
    def test_discounted_returns_stop_at_episode_boundary(self):
        rewards = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = discounted_returns(rewards, gamma=.9)
        np.testing.assert_allclose(result, [5.23, 4.7, 3.0], rtol=1e-6)
        self.assertEqual(float(discounted_returns(np.array([4.0]), gamma=.9)[0]), 4.0)


if __name__ == '__main__':
    unittest.main()
