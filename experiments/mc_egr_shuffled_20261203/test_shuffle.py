import unittest
import numpy as np
import torch
from .design import permutations,audit_permutation
from experiments.mc_egr_mechanism_20261203.train import geometry_objective

class ShuffleTests(unittest.TestCase):
    def test_rowwise_distribution_and_reference(self):
        d=np.tile(np.arange(33,dtype=np.float32),(64,1))
        d[:,2]=d[:,3]
        for name,p in permutations(len(d),17).items():
            row=audit_permutation(d,p,.2)
            self.assertGreater(row['fraction_distance_values_changed'],.8)
            if name=='preserved':self.assertTrue((p[:,0]==0).all())
            else:self.assertGreater(row['expert_label_moved'],50)
    def test_fixed_seeds_and_no_training_rng_draws(self):
        np_before=np.random.get_state(); before=torch.get_rng_state()
        one=permutations(50,231)['full']
        np.testing.assert_array_equal(one,permutations(50,231)['full'])
        self.assertFalse(np.array_equal(one,permutations(50,232)['full']))
        np.testing.assert_array_equal(np_before[1],np.random.get_state()[1])
        self.assertEqual(np_before[2:],np.random.get_state()[2:])
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
    def test_loss_sign_and_gather(self):
        d=torch.arange(33).float()[None,:]
        p=permutations(1,982)['full'].astype(np.int64)
        permuted=torch.gather(d,1,torch.from_numpy(p))
        self.assertTrue(torch.equal(permuted,torch.from_numpy(np.take_along_axis(d.numpy(),p,axis=1))))
        q=torch.zeros_like(d,requires_grad=True)
        grads=[torch.autograd.grad(geometry_objective(q,permuted,.1,s),q)[0] for s in ('positive','negative')]
        torch.testing.assert_close(grads[0],-grads[1])
        self.assertLess(float(grads[0][0,permuted.argmax()]),0)
