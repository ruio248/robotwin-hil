import json
import unittest
from pathlib import Path

import numpy as np

from experiments.active_enhanced_sampling_20261203.cup_reward import load_query_states


class CupRewardTest(unittest.TestCase):
    def test_reached_states_end_at_validated_replay_terminal(self):
        phase1 = (Path(__file__).resolve().parents[3]
                  / 'stage_report/expert_support/2026-12-03-active-enhanced-sampling/phase1')
        batch = phase1 / 'formal/native/batch_00'
        episode = json.loads((batch / 'trace/manifest.json').read_text())['episodes'][0]
        images, states = load_query_states(episode, batch, phase1 / 'replay/native')
        self.assertEqual(states.shape, (len(episode['queries']) + 1, 14))
        self.assertEqual(len(images), 3)
        self.assertTrue(all(len(camera) == len(states) for camera in images))
        with np.load(phase1 / f"replay/native/{episode['scene_seed']}.npz") as replay:
            np.testing.assert_array_equal(states[-1], replay['terminal_state'])


if __name__ == '__main__':
    unittest.main()
