import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reward_audit import compute
from train_sliding import bellman_target, episode_mse
from lock_development_selection import choose


class TrainingTests(unittest.TestCase):
    def test_bellman_uses_t_plus_h_bootstrap_and_terminal_mask(self):
        reward=torch.tensor([.2,.4,.6])
        done=torch.tensor([False,True,False])
        bootstrap=torch.tensor([3.,100.,5.])
        np.testing.assert_allclose(bellman_target(reward,done,bootstrap).numpy(),
                                   [.2+.9*3,.4,.6+.9*5],rtol=1e-6)

    def test_episode_metric_weights_episodes_equally(self):
        value=episode_mse(torch.tensor([1.,1.,1.,9.]),torch.tensor([4,4,4,5]))
        self.assertAlmostEqual(float(value),5.)

    def test_reward_audit_uses_existing_trace_scores(self):
        dataset=dict(original=np.array([True,False]),episode_success=np.array([True,False]),
                     phase=np.array([0,2]),reward=np.array([.1,.8]),
                     action=np.zeros((2,10,14)),state=np.zeros((2,14)))
        trace=dict(d_score=np.array([.1,.3,.8]),physical_actions=np.zeros((12,14)))
        result=compute(dataset,[trace])
        self.assertEqual(result['query_reward']['count'],1)
        self.assertEqual(result['intermediate_reward']['mean'],.8)
        self.assertAlmostEqual(result['adjacent_physical_step_abs_change']['mean'],.35)

    def test_development_selection_uses_10k_relative_mse_only(self):
        models={f'stride2/seed{seed}/step10000':
                {'summary':{'relative_mse':error,'spearman':rho}}
                for seed,error,rho in [(1042,3.,.9),(2042,1.,.2),(3042,2.,.8)]}
        models['stride2/seed1042/step5000']={'summary':{'relative_mse':0.,'spearman':1.}}
        self.assertEqual(choose(models,'stride2'),'stride2/seed2042/step10000')


if __name__=='__main__': unittest.main()
