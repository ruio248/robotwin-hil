import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ, FailureV
from experiments.active_enhanced_sampling_20261203.failure_oracle import (
    score_items, sha256, validate_development_lock, validate_egr_checkpoint,
    validate_supervised_egr_checkpoint, validate_mc_control_checkpoint)


class FailureOracleTest(unittest.TestCase):
    def test_matched_mc_control_requires_exact_seed_split_and_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / 'q.pt'
            checkpoint.write_bytes(b'original mc model')
            script = root / 'train.py'
            script.write_text('original trainer')
            norm = {key: np.ones(14, dtype=np.float32) for key in
                    ('state_mean', 'state_scale', 'action_mean', 'action_scale')}
            d = root / 'd.pt'
            torch.save({'normalization': norm}, d)
            assets = root / 'assets.json'
            assets.write_text(json.dumps({'shoes': {
                'frozen_d': str(d), 'frozen_d_sha256': sha256(d),
                'd100_source': {'1': {'split': 'train'}, '2': {'split': 'validation'}}}}))
            audit = root / 'audit.json'
            audit.write_text(json.dumps({
                'source_training_script': str(script),
                'source_training_script_sha256': sha256(script),
                'checkpoints': [{'seed': 1042, 'checkpoint': str(checkpoint),
                                 'checkpoint_sha256': sha256(checkpoint)}]}))
            saved = dict(method='mc', seed=1042, step=10000,
                         train_ids=[1], validation_ids=[2], normalization=norm)
            validate_mc_control_checkpoint(saved, checkpoint, assets, audit)
            saved['validation_ids'] = [1]
            with self.assertRaises(ValueError):
                validate_mc_control_checkpoint(saved, checkpoint, assets, audit)

    def test_supervised_egr_oracle_binds_frozen_d_and_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            q = root / 'q.pt'
            d = root / 'd.pt'
            q.write_bytes(b'q')
            d.write_bytes(b'd')
            assets = root / 'assets.json'
            assets.write_text(json.dumps({'shoes': {'selected_mc_q': str(q),
                                                     'selected_mc_q_sha256': sha256(q),
                                                     'frozen_d': str(d),
                                                     'frozen_d_sha256': sha256(d)}}))
            cache = root / 'cache.json'
            cache.write_text(json.dumps({'source_asset_manifest_sha256': sha256(assets)}))
            saved = dict(kind='mc_egr', source_hashes=dict(
                asset_manifest=sha256(assets), cache_manifest=sha256(cache),
                normalization_checkpoint=sha256(q), frozen_discriminator=sha256(d)))
            validate_supervised_egr_checkpoint(saved, assets, cache)
            d.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                validate_supervised_egr_checkpoint(saved, assets, cache)

    def test_egr_checkpoint_must_match_cache_and_normalization_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            q = root / 'q.pt'
            q.write_bytes(b'normalization source')
            assets = root / 'assets.json'
            assets.write_text(json.dumps({'shoes': {'selected_mc_q': str(q),
                                                     'selected_mc_q_sha256': sha256(q)}}))
            cache = root / 'cache.json'
            cache.write_text(json.dumps({'source_asset_manifest_sha256': sha256(assets)}))
            saved = {'kind': 'egr_only', 'source_hashes': dict(
                asset_manifest=sha256(assets), cache_manifest=sha256(cache),
                normalization_checkpoint=sha256(q))}
            validate_egr_checkpoint(saved, assets, cache)
            cache.write_text(json.dumps({'source_asset_manifest_sha256': 'wrong'}))
            with self.assertRaisesRegex(ValueError, 'cache'):
                validate_egr_checkpoint(saved, assets, cache)

    def test_final_lock_binds_development_result_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / 'q.pt'
            checkpoint.write_bytes(b'frozen checkpoint')
            saved = dict(kind='q', seed=2042, step=5000)
            expected = dict(kind='q', seed=2042, step=5000,
                            checkpoint_sha256=sha256(checkpoint),
                            anchor_plan_sha256='frozen plan')
            dev = root / 'development.json'
            dev.write_text(json.dumps(dict(expected, stage='development', anchor_count=8)))
            lock = root / 'lock.json'
            lock.write_text(json.dumps(dict(expected, development_result=str(dev),
                                            development_result_sha256=sha256(dev),
                                            selection_rule='minimum validation BCE')))
            validate_development_lock(lock, checkpoint, saved, 'frozen plan')
            checkpoint.write_bytes(b'different checkpoint')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_development_lock(lock, checkpoint, saved, 'frozen plan')
            checkpoint.write_bytes(b'frozen checkpoint')
            dev.write_text(json.dumps(dict(expected, stage='final', anchor_count=4)))
            with self.assertRaisesRegex(ValueError, 'result changed'):
                validate_development_lock(lock, checkpoint, saved, 'frozen plan')

    def test_q_scores_each_candidate_and_v_is_state_only(self):
        norm = {key: np.zeros(14, dtype=np.float32) for key in ('state_mean', 'action_mean')}
        norm.update({key: np.ones(14, dtype=np.float32) for key in ('state_scale', 'action_scale')})
        item = dict(features=np.zeros(1536, dtype=np.float32),
                    state=np.zeros(14, dtype=np.float32), time=.7,
                    chunks=np.zeros((4, 10, 14), dtype=np.float32))
        item['chunks'][1] = 1
        q = score_items(FailureQ(norm).eval(), [item], kind='q')
        v = score_items(FailureV(norm).eval(), [item], kind='v')
        self.assertEqual(q[0].shape, (4,))
        self.assertEqual(v[0].shape, (4,))
        self.assertTrue(np.isfinite(q[0]).all())
        self.assertTrue(np.all(v[0] == v[0][0]))


if __name__ == '__main__':
    unittest.main()
