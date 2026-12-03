import unittest

import torch

from experiments.active_enhanced_sampling_20261203.joint_training import (
    failure_egr_loss, mc_egr_loss)


class JointTrainingTest(unittest.TestCase):
    def test_failure_geometry_uses_executed_labels_and_unlabeled_candidates(self):
        class ScalarRisk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(-1.0))

            def forward(self, features, state, action, remaining_time):
                return self.scale * action.mean(dim=(1, 2))

        model = ScalarRisk()
        executed = dict(features=torch.zeros(2, 1536), state=torch.zeros(2, 14),
                        actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14))),
                        remaining_time=torch.ones(2), failure=torch.tensor([0., 1.]))
        unlabeled_geometry = dict(features=torch.zeros(1, 1536), state=torch.zeros(1, 14),
                                  actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14)))[None],
                                  remaining_time=torch.ones(1), distances=torch.tensor([[0., 1.]]))
        base = failure_egr_loss(model, executed, None, delta=0.25, lambda_g=0)
        joint = failure_egr_loss(model, executed, unlabeled_geometry, delta=0.25, lambda_g=1)
        torch.testing.assert_close(base['total'], base['failure'])
        self.assertGreater(float(joint['total']), float(base['total']))
        joint['total'].backward()
        self.assertTrue(torch.isfinite(model.scale.grad))

    def test_geometry_regularizes_the_same_mc_q_and_zero_weight_is_mc_only(self):
        class ScalarQ(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(-1.0))

            def forward(self, features, state, action, remaining_time):
                return self.scale * action.mean(dim=(1, 2))

        q = ScalarQ()
        mc = dict(features=torch.zeros(2, 1536), state=torch.zeros(2, 14),
                  actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14))),
                  remaining_time=torch.ones(2), mc_return=torch.tensor([0.0, -1.0]))
        geo = dict(features=torch.zeros(1, 1536), state=torch.zeros(1, 14),
                   actions=torch.stack((torch.zeros(10, 14), torch.ones(10, 14)))[None],
                   remaining_time=torch.ones(1), distances=torch.tensor([[0.0, 1.0]]))
        mc_only = mc_egr_loss(q, mc, None, delta=0.25, lambda_g=0)
        joint = mc_egr_loss(q, mc, geo, delta=0.25, lambda_g=1)
        torch.testing.assert_close(mc_only['total'], mc_only['mc'])
        self.assertGreater(float(joint['total']), float(mc_only['total']))
        joint['total'].backward()
        self.assertIsNotNone(q.scale.grad)
        self.assertGreater(float(q.scale.grad), 0.0)


if __name__ == '__main__':
    unittest.main()
