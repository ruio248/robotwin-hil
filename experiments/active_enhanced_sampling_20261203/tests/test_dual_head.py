import unittest

import torch

from experiments.active_enhanced_sampling_20261203.dual_head import DualHead, equal_rank_risk
from experiments.active_enhanced_sampling_20261203.train_dual_head import dual_loss


class DualHeadTest(unittest.TestCase):
    def test_equal_rank_fusion_orients_both_heads_as_risk(self):
        mc = torch.tensor([3., 2., 1.])
        failure = torch.tensor([0., 1., 2.])
        self.assertTrue(torch.allclose(equal_rank_risk(mc, failure),
                                       torch.tensor([0., .5, 1.])))

    def test_full_geometry_reaches_both_independent_heads(self):
        norm = {key: torch.zeros(14) for key in
                ('state_mean', 'state_scale', 'action_mean', 'action_scale')}
        norm['state_scale'].fill_(1.); norm['action_scale'].fill_(1.)
        torch.manual_seed(7)
        model = DualHead(norm)
        executed = dict(features=torch.randn(3, 1536), state=torch.randn(3, 14),
                        actions=torch.randn(3, 10, 14), remaining_time=torch.rand(3),
                        mc_return=torch.rand(3), failure=torch.tensor([0., 1., 0.]))
        geometry = dict(features=torch.randn(2, 1536), state=torch.randn(2, 14),
                        actions=torch.randn(2, 4, 10, 14), remaining_time=torch.rand(2),
                        distances=torch.tensor([[0., 1., 2., 3.], [0., 1., 2., 3.]]))
        plain = dual_loss(model, executed, geometry, .5, False)
        full = dual_loss(model, executed, geometry, .5, True)
        self.assertEqual(float(plain['geometry']), 0.)
        self.assertGreater(float(full['geometry']), 0.)
        full['geometry'].backward()
        for head in (model.mc_head, model.failure_head):
            self.assertIsNotNone(head.weight.grad)
            self.assertGreater(float(head.weight.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
