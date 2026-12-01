import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_filter import target_for_batch


class TargetTests(unittest.TestCase):
    def test_filtered_next_row_does_not_change_bellman_target(self):
        batch = dict(reward=torch.tensor([.2, .8]), done=torch.tensor([False, True]),
                     mc_return=torch.tensor([3., 4.]),
                     next_feature=torch.tensor([[1.], [2.]]),
                     next_state=torch.tensor([[3.], [4.]]),
                     next_action=torch.tensor([[5.], [6.]]),
                     next_time=torch.tensor([[.7], [.6]]))
        class Target:
            def __call__(self, feat, state, action, time):
                return feat.flatten() + state.flatten() + action.flatten() + time.flatten()
        ix = torch.tensor([0, 1])
        y = target_for_batch('sarsa', batch, ix, Target())
        self.assertAlmostEqual(float(y[0]), .2 + .9 * (1+3+5+.7), places=5)
        self.assertAlmostEqual(float(y[1]), .8, places=5)
        self.assertEqual(target_for_batch('mc', batch, ix, None).tolist(), [3., 4.])


if __name__ == '__main__':
    unittest.main()
