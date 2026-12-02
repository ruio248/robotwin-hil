import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_geometry_cache import build_cache
from geometry import training_distance_margin


class GeometryCacheTest(unittest.TestCase):
    def test_cache_preserves_k32_and_locks_margin_from_training_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = {}
            for episode, split, amplitude in ((1, 'train', 1.), (2, 'test', 1000.)):
                source = root / f'{episode}.npz'
                candidates = np.zeros((1, 32, 10, 14), dtype=np.float32)
                candidates[0, :, :, 0] = amplitude * np.arange(32)[:, None]
                np.savez_compressed(source, features=np.zeros((1, 1536), dtype=np.float32),
                                    state=np.zeros((1, 14), dtype=np.float32),
                                    expert_chunks=np.zeros((1, 10, 14), dtype=np.float32),
                                    policy_chunks=candidates,
                                    frame_index=np.array([10]))
                records[str(episode)] = {'split': split, 'path': str(source)}
            manifest = root / 'assets.json'
            manifest.write_text(json.dumps({'expert': {'records': records}}))
            output = root / 'cache'
            report = build_cache(manifest, output, np.ones(14, dtype=np.float32))
            self.assertEqual(report['observations'], 2)
            self.assertEqual(report['policy_candidate_actions'], 64)
            self.assertGreater(report['delta'], 0.)
            with np.load(output / '1.npz') as data:
                self.assertEqual(data['distances'].shape, (1, 33))
                self.assertAlmostEqual(float(data['distances'][0, 0]), 0.)
                self.assertAlmostEqual(float(data['distances'][0, 2]), 1.)
                self.assertAlmostEqual(float(data['remaining_time'][0]), 1 - 10/600)
                self.assertAlmostEqual(report['delta'], training_distance_margin([data['distances']]))
            scale = np.ones(14, dtype=np.float32)
            scale[0] = 2
            build_cache(manifest, output, scale)
            with np.load(output / '1.npz') as data:
                self.assertAlmostEqual(float(data['distances'][0, 2]), .25)


if __name__ == '__main__':
    unittest.main()
