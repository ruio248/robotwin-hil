import json
import tempfile
import unittest
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.cup_batches import (
    archive_incomplete_trace, batches, complete_batch, make_eval_command,
    random_selection_index)


class CupBatchTest(unittest.TestCase):
    def test_random_selection_is_seeded_by_scene_and_decision(self):
        first = [random_selection_index(500000, i) for i in range(20)]
        second = [random_selection_index(500000, i) for i in range(20)]
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= index < 32 for index in first))
        self.assertGreater(len(set(first)), 1)

    def test_random_mode_uses_candidate_wrapper(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            argv = make_eval_command(root, root / 'scenes.json', 18947, 10, mode='random')
            self.assertTrue(any(str(part).endswith('cup_random_eval.py') for part in argv))

    def test_mc_q_mode_binds_frozen_checkpoint_and_selection_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / 'q_10000.pt'
            selected = root / 'selected.json'
            argv = make_eval_command(root, root / 'scenes.json', 18947, 10,
                                     mode='max', checkpoint=checkpoint, selected=selected)
            self.assertTrue(any(str(part).endswith('cup_q_eval.py') for part in argv))
            self.assertEqual(argv[argv.index('--mode') + 1], 'max')
            self.assertEqual(Path(argv[argv.index('--checkpoint') + 1]), checkpoint)
            self.assertEqual(Path(argv[argv.index('--selected') + 1]), selected)

    def test_failed_attempt_is_preserved_before_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'trace').mkdir()
            (root / 'trace' / 'manifest.json').write_text('{"status":"error"}')
            (root / 'pools').mkdir()
            (root / 'pools' / 'old.npz').write_bytes(b'old candidates')
            archived = archive_incomplete_trace(root)
            self.assertEqual(archived.name, 'trace_failed_00')
            self.assertFalse((root / 'trace').exists())
            self.assertTrue((archived / 'manifest.json').is_file())
            self.assertFalse((root / 'pools').exists())
            self.assertEqual((root / 'pools_failed_00/old.npz').read_bytes(), b'old candidates')

    def test_evaluator_paths_are_absolute_across_runtime_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            argv = make_eval_command(root, root / 'scenes.json', 18947, 10)
            self.assertEqual(Path(argv[argv.index('--scene_manifest') + 1]),
                             (root / 'scenes.json').resolve())
            self.assertEqual(Path(argv[argv.index('--trace_dir') + 1]),
                             (root / 'trace').resolve())

    def test_partition_preserves_all_paired_scene_ids(self):
        scenes = [{'scene_seed': 500000 + i, 'instruction': 'put cup down'} for i in range(100)]
        groups = batches(scenes, size=10)
        self.assertEqual(len(groups), 10)
        self.assertEqual([row['scene_seed'] for group in groups for row in group],
                         [row['scene_seed'] for row in scenes])

    def test_resume_accepts_only_complete_matching_trace(self):
        scenes = [{'scene_seed': 1, 'instruction': 'a'},
                  {'scene_seed': 2, 'instruction': 'b'}]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'trace').mkdir()
            trace = {'status': 'complete', 'infra_error_episodes': 0,
                     'episodes': [{'scene_seed': 1, 'instruction': 'a', 'rollout_failed': False},
                                  {'scene_seed': 2, 'instruction': 'b', 'rollout_failed': False}]}
            path = root / 'trace' / 'manifest.json'
            path.write_text(json.dumps(trace))
            self.assertTrue(complete_batch(root, scenes))
            trace['episodes'][1]['scene_seed'] = 3
            path.write_text(json.dumps(trace))
            self.assertFalse(complete_batch(root, scenes))


if __name__ == '__main__':
    unittest.main()
