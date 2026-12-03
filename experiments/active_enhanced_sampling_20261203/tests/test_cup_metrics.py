import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.active_enhanced_sampling_20261203.cup_metrics import (
    attach_physics, load_mode, max_replay_query_error, paired_bootstrap_difference, summarize_success,
    validate_random_pool, validate_q_pool)


class CupMetricsTest(unittest.TestCase):
    def test_replay_error_reads_only_expected_scene_audits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / '5.json').write_text(json.dumps({'scene_seed': 5, 'validated': True,
                                                     'max_query_joint_error': 0.0}))
            (root / 'watch_progress.json').write_text(json.dumps({'batches': 1}))
            self.assertEqual(max_replay_query_error([{'scene_seed': 5}], root), 0.0)

    def test_random_pool_selected_action_matches_executed_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'pools').mkdir()
            (root / 'trace/episodes/e0').mkdir(parents=True)
            actions = np.zeros((32, 10, 14), dtype=np.float32)
            actions[7] = 1
            np.savez(root / 'pools/scene_5_query_000.npz', actions=actions, selected=7,
                     candidate_sha256=__import__('hashlib').sha256(actions.tobytes()).hexdigest(),
                     scene_seed=5, query_index=0)
            np.savez(root / 'trace/episodes/e0/query_0000.npz', absolute_joint_chunk=actions[7])
            episode = dict(scene_seed=5, directory='episodes/e0',
                           queries=[dict(query_index=0, file='query_0000.npz')])
            self.assertEqual(validate_random_pool(root, episode), 1)
            actions[7] = 2
            np.savez(root / 'trace/episodes/e0/query_0000.npz', absolute_joint_chunk=actions[7])
            with self.assertRaises(ValueError):
                validate_random_pool(root, episode)

    def test_q_pool_extremum_and_checkpoint_match_executed_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'pools').mkdir()
            (root / 'trace/episodes/e0').mkdir(parents=True)
            actions = np.arange(32 * 10 * 14, dtype=np.float32).reshape(32, 10, 14)
            scores = np.arange(32, dtype=np.float32)
            np.savez(root / 'pools/scene_5_query_000.npz', actions=actions, scores=scores,
                     selected=31, candidate_sha256=__import__('hashlib').sha256(actions.tobytes()).hexdigest(),
                     checkpoint_sha256='fixed_q', scene_seed=5, query_index=0)
            np.savez(root / 'trace/episodes/e0/query_0000.npz', absolute_joint_chunk=actions[31])
            episode = dict(scene_seed=5, directory='episodes/e0',
                           queries=[dict(query_index=0, file='query_0000.npz')])
            self.assertEqual(validate_q_pool(root, episode, 'max', 'fixed_q'), 1)
            with self.assertRaises(ValueError):
                validate_q_pool(root, episode, 'min', 'fixed_q')
            with self.assertRaises(ValueError):
                validate_q_pool(root, episode, 'max', 'another_q')

    def test_physics_is_used_only_after_replay_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            joint = np.zeros((3, 14), dtype=float)
            cup = np.array([[.2, 0, .1], [.2, 0, .1], [.2, 0, .1]])
            coaster = np.zeros((3, 3))
            np.savez(root / '5.npz', joint=joint, cup=cup, coaster=coaster)
            audit = dict(scene_seed=5, validated=True, original_steps=2,
                         original_success=False)
            (root / '5.json').write_text(json.dumps(audit))
            rows = [dict(scene_seed=5, success=False, rollout_steps=2, queries=1)]
            result = attach_physics(rows, root)
            self.assertEqual(result[0]['failure']['type'], 'no_lift')
            self.assertEqual(result[0]['low_motion_fraction'], 1.0)
            audit['validated'] = False
            (root / '5.json').write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                attach_physics(rows, root)

    def test_four_arm_summary_uses_paired_scene_success(self):
        def rows(successes):
            return [dict(scene_seed=i, success=bool(value), rollout_steps=100,
                         queries=10) for i, value in enumerate(successes)]
        cohorts = {'native': rows([1, 1, 0, 0]),
                   'random': rows([1, 0, 0, 0]),
                   'max': rows([0, 0, 0, 0]),
                   'min': rows([1, 1, 1, 0])}
        result = summarize_success(cohorts, seed=42, replicates=200)
        self.assertEqual(result['success']['min']['count'], 3)
        self.assertAlmostEqual(result['failure_selection_gain_max_vs_random']['estimate'], .25)
        self.assertAlmostEqual(result['min_minus_max_success_gap']['estimate'], .75)
        cohorts['min'][0]['scene_seed'] = 9
        with self.assertRaises(ValueError):
            summarize_success(cohorts)

    def test_loader_rejects_missing_or_wrong_paired_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scenes = [{'scene_seed': i, 'instruction': 'cup'} for i in range(2)]
            batch = root / 'batch_00' / 'trace'
            batch.mkdir(parents=True)
            payload = dict(status='complete', infra_error_episodes=0, d_analysis_ready=True,
                           episodes=[dict(scene_seed=0, instruction='cup', directory='episodes/e0', success=True,
                                          rollout_failed=False, rollout_steps=100,
                                          queries=[{'query_index': 0}])])
            (batch / 'manifest.json').write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_mode(root, scenes, batch_size=2)
            payload['episodes'].append(dict(scene_seed=3, instruction='cup', directory='episodes/e1', success=False,
                                            rollout_failed=False, rollout_steps=500,
                                            queries=[{'query_index': 0}]))
            (batch / 'manifest.json').write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_mode(root, scenes, batch_size=2)
            payload['episodes'][1]['scene_seed'] = 1
            (batch / 'manifest.json').write_text(json.dumps(payload))
            result = load_mode(root, scenes, batch_size=2)
            self.assertEqual([row['success'] for row in result], [True, False])

    def test_paired_bootstrap_preserves_scene_pairing(self):
        a = np.array([1, 1, 0, 0], dtype=float)
        b = np.array([0, 1, 0, 0], dtype=float)
        estimate, low, high = paired_bootstrap_difference(a, b, seed=42, replicates=2000)
        self.assertAlmostEqual(estimate, 0.25)
        self.assertGreaterEqual(low, 0)
        self.assertLessEqual(high, 1)
        zero = paired_bootstrap_difference(a, a, seed=42, replicates=200)
        self.assertEqual(zero, (0.0, 0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
