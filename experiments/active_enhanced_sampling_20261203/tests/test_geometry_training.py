import unittest

import numpy as np
import torch

from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ
from experiments.active_enhanced_sampling_20261203.geometry_training import (
    geometry_diagnostics, score_candidate_sets, train_geometry_step)


class GeometryTrainingTest(unittest.TestCase):
    def test_heldout_geometry_diagnostics_reward_correct_direction(self):
        class ScalarRisk(torch.nn.Module):
            def __init__(self, sign):
                super().__init__()
                self.sign = torch.nn.Parameter(torch.tensor(float(sign)))

            def forward(self, features, state, action, remaining_time):
                return self.sign * action.mean(dim=(1, 2))

        batch = dict(features=torch.zeros(2, 1536), state=torch.zeros(2, 14),
                     actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14)))[None].expand(2, -1, -1, -1),
                     remaining_time=torch.ones(2), distances=torch.tensor([[0., 1.], [0., 1.]]))
        good = geometry_diagnostics(ScalarRisk(1), batch, delta=0.25, batch_size=1)
        bad = geometry_diagnostics(ScalarRisk(-1), batch, delta=0.25, batch_size=1)
        self.assertEqual(good['valid_pairs'], 2)
        self.assertEqual(good['observations'], 2)
        self.assertEqual(good['pairwise_accuracy'], 1.0)
        self.assertEqual(bad['pairwise_accuracy'], 0.0)
        self.assertLess(good['loss'], bad['loss'])

    def test_geometry_update_moves_farther_action_toward_higher_risk(self):
        class ScalarRisk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(-1.0))

            def forward(self, features, state, action, remaining_time):
                return self.scale * action.mean(dim=(1, 2))

        model = ScalarRisk()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        batch = dict(features=torch.zeros(1, 1536), state=torch.zeros(1, 14),
                     actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14)))[None],
                     remaining_time=torch.ones(1), distances=torch.tensor([[0.0, 1.0]]))
        initial = float(model.scale.detach())
        loss = train_geometry_step(model, optimizer, batch, delta=0.25)
        self.assertGreater(loss, 0)
        self.assertGreater(float(model.scale.detach()), initial)

    def test_scores_repeated_state_with_distinct_actions_and_keeps_gradient(self):
        torch.manual_seed(7)
        norm = {key: np.zeros(14, dtype=np.float32) for key in ('state_mean', 'action_mean')}
        norm.update({key: np.ones(14, dtype=np.float32) for key in ('state_scale', 'action_scale')})
        model = FailureQ(norm)
        features = torch.zeros(2, 1536)
        state = torch.zeros(2, 14)
        time = torch.tensor([1.0, 0.5])
        actions = torch.zeros(2, 3, 10, 14)
        actions[0, 1] = 0.5
        actions[0, 2] = 1.0
        actions[1, 1] = 0.5
        actions[1, 2] = 1.0
        scores = score_candidate_sets(model, features, state, actions, time)
        self.assertEqual(tuple(scores.shape), (2, 3))
        with torch.no_grad():
            expected = model(features[:1].expand(3, -1), state[:1].expand(3, -1),
                             actions[0], time[:1, None].expand(3, -1))
        torch.testing.assert_close(scores[0], expected)
        scores.sum().backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
