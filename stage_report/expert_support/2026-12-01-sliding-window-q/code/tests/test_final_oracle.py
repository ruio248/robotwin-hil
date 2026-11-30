import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from finalize_oracle import (METRICS,PER_ANCHOR,validate_locked_selection,
                             summarize_final)


class FinalOracleTests(unittest.TestCase):
    def test_selection_is_development_only_and_exact_10k_rule(self):
        models={}
        for prefix in ('stride10','stride2'):
            for seed,value in ((1042,3.),(2042,1.),(3042,2.)):
                models[f'{prefix}/seed{seed}/step10000']={
                    'summary':dict(relative_mse=value,spearman=.5)}
        dev=dict(stage='development',anchors=[dict(scene_seed=i) for i in range(8)],models=models)
        lock=dict(selection_basis='development_only',development_evaluation_sha256='hash',
            baseline_model_key='stride10/seed2042/step10000',
            sliding_model_key='stride2/seed2042/step10000')
        post=dict(stage='development_only',final_anchors_accessed=False)
        self.assertEqual(validate_locked_selection(dev,lock,post,'hash'),
                         (lock['baseline_model_key'],lock['sliding_model_key']))
        lock['sliding_model_key']='stride2/seed1042/step10000'
        with self.assertRaisesRegex(ValueError,'Selection differs'):
            validate_locked_selection(dev,lock,post,'hash')
        lock['sliding_model_key']='stride2/seed2042/step10000'
        post['final_anchors_accessed']=True
        with self.assertRaisesRegex(ValueError,'Development-only'):
            validate_locked_selection(dev,lock,post,'hash')

    def test_final_results_pair_four_anchors_and_reject_extra_models(self):
        selected=('stride10/seed2042/step10000','stride2/seed2042/step10000')
        anchors=[dict(scene_seed=430010+i,split='final') for i in range(4)]
        def model(value):
            return dict(summary={key:value for key in METRICS},
                per_anchor=[dict(scene_seed=row['scene_seed'],query_index=i,
                    pairwise={'all_accuracy':value},**{key:value for key in PER_ANCHOR})
                    for i,row in enumerate(anchors)],
                q_scores={str(row['scene_seed']):[value]*32 for row in anchors})
        evaluation=dict(stage='final',anchors=anchors,models={selected[0]:model(1.),
                                                              selected[1]:model(2.)})
        result=summarize_final(evaluation,selected,{})
        self.assertEqual(result['summary']['relative_mse']['change'],1.)
        self.assertEqual(len(result['per_anchor']),4)
        evaluation['models']['third']=model(3.)
        with self.assertRaisesRegex(ValueError,'unlocked'):
            summarize_final(evaluation,selected,{})


if __name__=='__main__':unittest.main()
