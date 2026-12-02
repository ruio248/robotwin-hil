import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.active_enhanced_sampling_20261203.cup_replay import load_actions


class CupReplayTest(unittest.TestCase):
    def test_only_executed_prefix_is_replayed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / 'q0.npz', absolute_joint_chunk=np.arange(140).reshape(10, 14))
            np.savez(root / 'q1.npz', absolute_joint_chunk=np.arange(140, 280).reshape(10, 14))
            episode = dict(rollout_steps=13, queries=[
                dict(file='q0.npz', executed_actions=10, policy_steps_before_query=0),
                dict(file='q1.npz', executed_actions=3, policy_steps_before_query=10)])
            actions, starts = load_actions(root, episode)
            self.assertEqual(actions.shape, (13, 14))
            self.assertEqual(starts, [0, 10])
            np.testing.assert_array_equal(actions[-1], np.arange(168, 182))
            episode['rollout_steps'] = 14
            with self.assertRaises(ValueError):
                load_actions(root, episode)


if __name__ == '__main__':
    unittest.main()
