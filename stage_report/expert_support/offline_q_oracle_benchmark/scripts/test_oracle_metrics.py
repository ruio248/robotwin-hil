"""Numerical invariants for the benchmark's primary within-anchor metrics."""
import numpy as np

from evaluate_oracle import evaluate_model, oracle_reliability, pairwise


def test_pairwise_ties_have_half_credit_and_remain_in_denominator():
    oracle=np.arange(32,dtype=float)
    returns=np.repeat(oracle[:,None],8,axis=1)
    for prediction,expected in ((oracle,1.),(-oracle,0.),(np.zeros(32),.5)):
        result=pairwise(prediction,oracle,returns)
        assert result['all_pairs']==result['reliable_pairs']==496
        assert result['all_accuracy']==result['reliable_accuracy']==expected
    assert pairwise(np.zeros(32),oracle,returns)['predicted_ties']==496


def test_relative_mse_ignores_same_anchor_score_offset():
    oracle=np.linspace(0,1,32)
    item=dict(anchor=dict(scene_seed=1,split='development',query_index=0),
              returns=np.repeat(oracle[:,None],8,axis=1),
              failures=np.zeros((32,8)),chunks=np.zeros((32,10,14)))
    metrics=evaluate_model([oracle+3],[item])['per_anchor'][0]
    assert abs(metrics['mse']-9)<1e-10
    assert metrics['relative_mse']<1e-20
    assert abs(metrics['state_mean_mse']-9)<1e-10
    assert metrics['decomposition_error']<1e-10


def test_cross_half_oracle_correlations_and_constant_failure_rate():
    candidate=np.arange(32,dtype=float)
    returns=np.column_stack((np.repeat(candidate[:,None],4,axis=1),
                             np.repeat((-candidate)[:,None],4,axis=1)))
    failures=np.column_stack((np.zeros((32,4)),
                              np.repeat((candidate>=16)[:,None],4,axis=1)))
    result=oracle_reliability(dict(returns=returns,failures=failures))
    assert result['return_failure_cross_pearson']>0.8
    assert result['return_failure_cross_spearman']>0.8
    assert result['return_failure_reverse_cross_pearson'] is None
    assert result['return_failure_reverse_cross_spearman'] is None
    assert result['failure_rate_saturated'] is False
    saturated=oracle_reliability(dict(returns=returns,failures=np.ones((32,8))))
    assert saturated['failure_rate_saturated'] is True
    assert saturated['return_failure_pearson'] is None
    assert saturated['return_failure_spearman'] is None


if __name__=='__main__':
    test_pairwise_ties_have_half_credit_and_remain_in_denominator()
    test_relative_mse_ignores_same_anchor_score_offset()
    test_cross_half_oracle_correlations_and_constant_failure_rate()
    print('3 oracle metric invariants passed')
