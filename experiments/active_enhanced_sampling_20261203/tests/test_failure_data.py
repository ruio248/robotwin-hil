import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from failure_data import load_failure_rows


def write_episode(path, seed, success, steps):
    n = len(steps) - 1
    np.savez_compressed(path, scene_seed=seed, success=success,
                        query_features=np.full((n+1, 1536), seed, dtype=np.float32),
                        query_state=np.full((n+1, 14), seed, dtype=np.float32),
                        actions=np.full((n, 10, 14), seed, dtype=np.float32),
                        steps=np.asarray(steps), limit=600)


class FailureDataTest(unittest.TestCase):
    def test_failure_labels_follow_executed_episode_only(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            success = tmp_path / 'success.npz'
            failure = tmp_path / 'failure.npz'
            write_episode(success, 101, True, [0, 10, 20])
            write_episode(failure, 102, False, [0, 10, 20, 30])
            source = {'shoes': {'d100_source': {
                '101': {'path': str(success), 'sha256': hashlib.sha256(success.read_bytes()).hexdigest(),
                        'split': 'train', 'success': True},
                '102': {'path': str(failure), 'sha256': hashlib.sha256(failure.read_bytes()).hexdigest(),
                        'split': 'validation', 'success': False},
            }}}
            manifest = tmp_path / 'manifest.json'
            manifest.write_text(json.dumps(source))

            train = load_failure_rows(manifest, 'train')
            validation = load_failure_rows(manifest, 'validation')

            self.assertEqual(train['features'].shape, (2, 1536))
            self.assertEqual(train['actions'].shape, (2, 10, 14))
            self.assertEqual(train['failure'].tolist(), [0, 0])
            self.assertEqual(train['episode_ids'].tolist(), [101, 101])
            self.assertEqual(validation['failure'].tolist(), [1, 1, 1])
            self.assertEqual(validation['episode_ids'].tolist(), [102, 102, 102])
            self.assertTrue(np.allclose(train['remaining_time'], [1.0, 1-10/600]))
            with failure.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                load_failure_rows(manifest, 'validation')


if __name__ == '__main__':
    unittest.main()
