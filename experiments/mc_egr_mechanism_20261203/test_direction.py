import unittest
import torch
from .train import geometry_objective,losses
from experiments.active_enhanced_sampling_20261203.joint_training import mc_egr_loss
from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ

class DirectionTest(unittest.TestCase):
    def test_two_actions(self):
        d=torch.tensor([[0.,1.]])
        for direction, sign in [('positive',1),('negative',-1)]:
            q=torch.tensor([[0.,0.]],requires_grad=True)
            geometry_objective(q,d,.1,direction).backward()
            self.assertGreater(sign*q.grad[0,0].item(),0)
            self.assertLess(sign*q.grad[0,1].item(),0)

    def test_historical_loss_and_gradient(self):
        torch.manual_seed(42)
        norm={key: torch.ones(14) for key in ('action_scale','state_scale','action_mean','state_mean')}
        model=FailureQ(norm)
        m=dict(features=torch.randn(3,1536),state=torch.randn(3,14),actions=torch.randn(3,10,14),
               remaining_time=torch.rand(3),mc_return=torch.rand(3))
        g=dict(features=m['features'],state=m['state'],actions=torch.randn(3,33,10,14),
               remaining_time=m['remaining_time'],distances=torch.rand(3,33))
        old=mc_egr_loss(model,m,g,.001,.1)
        a,b=losses(model,m,g,.001,'negative')
        self.assertTrue(torch.equal(old['mc'],a) and torch.equal(old['geometry'],b))
        left=torch.autograd.grad(old['total'],tuple(model.parameters()))
        right=torch.autograd.grad(a+.1*b,tuple(model.parameters()))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(left,right)))
