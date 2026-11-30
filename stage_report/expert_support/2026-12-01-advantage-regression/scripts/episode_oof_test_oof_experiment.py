import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from oof_experiment import advantage_targets, assert_splits, discounted_returns, load_episode, oracle_metrics, source_paths, verify_manifest, lock, oracle_source_manifest, validate_final_lock, episode_folds, assign_oof_targets


class ExperimentTests(unittest.TestCase):
    def test_returns_and_terminal_targets(self):
        reward = torch.tensor([0.2, 0.4, 0.8])
        values = torch.tensor([1.0, 2.0, 3.0, 99.0])
        mc = discounted_returns(reward, 0.9)
        self.assertTrue(torch.allclose(mc, torch.tensor([1.208, 1.12, 0.8])))
        mc_a, td_a = advantage_targets(reward, values, 0.9)
        self.assertTrue(torch.allclose(mc_a, torch.tensor([0.208, -0.88, -2.2])))
        self.assertTrue(torch.allclose(td_a, torch.tensor([1.0, 1.1, -2.2])))

    def test_loader_keeps_reached_terminal_state_and_partial_chunk(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / '1_sft.npz'
            np.savez(path, query_features=np.zeros((3, 1536), np.float32),
                     query_state=np.zeros((3, 14), np.float32),
                     actions=np.ones((2, 10, 14), np.float32),
                     steps=np.array([0, 10, 13]), limit=600, success=True)
            row = load_episode(path, 1)
            self.assertEqual(tuple(row['features'].shape), (3, 1536))
            self.assertEqual(tuple(row['actions'].shape), (2, 10, 14))
            self.assertAlmostEqual(row['time'][-1].item(), 1 - 13 / 600)
            self.assertTrue(row['done'][-1].item())

    def test_split_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            assert_splits([1, 2], [3], [2])

    def test_consolidated_training_root_resolves_all_100_without_oracle_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'split.json').write_text(json.dumps(dict(train=list(range(40)),validation=list(range(40,50)))))
            (root/'extra_train.json').write_text(json.dumps(list(range(50,100))))
            old,train,val,oracle,paths=source_paths(root)
            self.assertEqual(old,root)
            self.assertEqual(len(train),90)
            self.assertEqual(len(val),10)
            self.assertEqual(len(oracle),12)
            self.assertEqual(paths[99],root/'data'/'99_sft.npz')

    def test_oracle_metrics_center_scores_and_reward_failure_direction(self):
        scores = [np.array([3.0, 2.0, 1.0])]
        returns = [np.array([[2., 2.], [1., 1.], [0., 0.]])]
        failures = [np.array([[0., 0.], [1., 1.], [1., 1.]])]
        result = oracle_metrics(scores, returns, failures, ['anchor'])
        self.assertAlmostEqual(result['summary']['relative_mse'], 0.)
        self.assertAlmostEqual(result['summary']['action_r2'], 1.)
        self.assertAlmostEqual(result['summary']['failure_selection_gain'], -2 / 3)
        self.assertLess(result['per_anchor'][0]['q_f_spearman'], 0)

    def test_manifest_rejects_source_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.write_bytes(b'original')
            import hashlib
            expected=hashlib.sha256(b'original').hexdigest()
            (root/'source_manifest.json').write_text(json.dumps({'source_sha256':{str(source):expected}}))
            verify_manifest(root)
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                verify_manifest(root)

    def test_lock_uses_three_seed_dev_mean_and_writes_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);models={}
            import hashlib
            manifest=root/'oracle_development_source_manifest.json';manifest.write_text('{}')
            manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest()
            (root/'2042').mkdir()
            (root/'2042'/'value.pt').write_bytes(b'value')
            value_hash=hashlib.sha256(b'value').hexdigest()
            for method in ('mc','td'):
                (root/'2042'/f'{method}_3000.pt').write_bytes(method.encode())
                advantage_hash=hashlib.sha256(method.encode()).hexdigest()
                for seed in (1042,2042,3042):
                    for step in (1000,3000,5000,10000):
                        rel=(0.1 if step==3000 else 1.0)+(0.01 if seed==2042 else 0.02)
                        models[f'{method}/seed{seed}/step{step}']={'summary':{'relative_mse':rel},
                            'checkpoints':{'value':{'sha256':value_hash},'advantage':{'sha256':advantage_hash}}}
            (root/'development_evaluation.json').write_text(json.dumps({'stage':'development','models':models,
                'oracle_source_manifest_sha256':manifest_hash}))
            selected=lock(root)['selected']
            self.assertEqual(selected['mc'],{'method':'mc','seed':2042,'step':3000})
            with self.assertRaises(FileExistsError):lock(root)

    def test_stage_manifest_hashes_each_branch_and_detects_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);oracle=root/'oracle12';oracle.mkdir()
            anchors=[{'scene_seed':430010,'split':'final','query_index':0}]
            (oracle/'anchor_plan.json').write_text(json.dumps({'anchors':anchors}))
            (oracle/'ORACLE_FINAL_COMPLETE').write_text('done')
            folder=oracle/'430010';(folder/'branches'/'701001').mkdir(parents=True)
            (folder/'pool.npz').write_bytes(b'pool')
            (oracle/'place_dual_shoes'/'data').mkdir(parents=True)
            (oracle/'place_dual_shoes'/'data'/'430010_sft.npz').write_bytes(b'sft')
            (folder/'branches'/'701001'/'0.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'expected 4'):
                oracle_source_manifest(root,'final')

    def test_final_lock_rejects_changed_development_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'development_evaluation.json').write_text('{}')
            (root/'development_lock.json').write_text(json.dumps({'development_evaluation_sha256':'wrong'}))
            with self.assertRaisesRegex(ValueError,'development evaluation hash'):
                validate_final_lock(root,root)

    def test_final_lock_rejects_selected_checkpoint_change_and_oracle_drift(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            checkpoint=root/'1042'/'mc_1000.pt';checkpoint.parent.mkdir();checkpoint.write_bytes(b'original')
            value=root/'1042'/'value.pt';value.write_bytes(b'value')
            dig=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            oracle_manifest={'stage':'development','anchor_count':8,'branch_count':2048,'source_sha256':{}}
            manifest=root/'oracle_development_source_manifest.json';manifest.write_text(json.dumps(oracle_manifest))
            models={'mc/seed1042/step1000':{'checkpoints':{'value':{'sha256':dig(value)},
                'advantage':{'sha256':dig(checkpoint)}}}}
            evaluation=root/'development_evaluation.json';evaluation.write_text(json.dumps({'models':models}))
            locked={'development_evaluation_sha256':dig(evaluation),
                    'development_source_manifest_sha256':dig(manifest),
                    'selected':{'mc':{'method':'mc','seed':1042,'step':1000}},
                    'selected_checkpoint_sha256':{'mc':{'value':dig(value),'advantage':dig(checkpoint)}}}
            (root/'development_lock.json').write_text(json.dumps(locked))
            with patch('oof_experiment.oracle_source_manifest',return_value=oracle_manifest):
                validate_final_lock(root,root)
                checkpoint.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'selected checkpoint hash'):
                    validate_final_lock(root,root)
            with patch('oof_experiment.oracle_source_manifest',return_value={'different':True}):
                with self.assertRaisesRegex(ValueError,'Oracle source drift'):
                    validate_final_lock(root,root)

    def test_five_episode_folds_cover_each_id_once_without_overlap(self):
        ids=list(range(90))
        folds=episode_folds(ids,1042)
        self.assertEqual(len(folds),5)
        self.assertEqual([len(f) for f in folds],[18]*5)
        self.assertEqual(sorted(sum((list(f) for f in folds),[])),ids)
        self.assertEqual(folds,episode_folds(ids,1042))
        self.assertNotEqual(folds,episode_folds(ids,2042))
        for held in folds:
            train=set(ids)-set(held)
            self.assertEqual(len(train),72)
            self.assertFalse(train.intersection(held))

    def test_oof_labels_use_only_episode_held_out_value(self):
        class ConstantValue(torch.nn.Module):
            def __init__(self,value):
                super().__init__();self.value=value
            def forward(self,features,state,time):
                return torch.full((len(features),),self.value)
        folds=[[1],[2],[3],[4],[5]]
        values=[ConstantValue(float(i)) for i in range(1,6)]
        rows=[]
        for seed in range(1,6):
            reward=torch.tensor([0.2,0.4]);row=dict(seed=seed,
                features=torch.zeros((3,1536)),state=torch.zeros((3,14)),
                time=torch.zeros((3,1)),reward=reward)
            row['return']=discounted_returns(reward);rows.append(row)
        assign_oof_targets(values,folds,rows)
        for seed,row in enumerate(rows,1):
            self.assertTrue(torch.allclose(row['mc_target'],row['return']-seed))
            self.assertTrue(torch.allclose(row['td_target'],torch.tensor([0.2-0.1*seed,0.4-seed])))


if __name__ == '__main__':
    unittest.main()
