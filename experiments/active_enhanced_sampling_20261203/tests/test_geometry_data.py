import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.active_enhanced_sampling_20261203.geometry_data import load_geometry_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GeometryDataTest(unittest.TestCase):
    def test_expert_reference_precedes_frozen_k32(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.npz'
            cache = root / 'cache.npz'
            expert = np.zeros((2, 10, 14), dtype=np.float32)
            policy = np.ones((2, 32, 10, 14), dtype=np.float32)
            np.savez(source, features=np.zeros((2, 1536), dtype=np.float32),
                     state=np.zeros((2, 14), dtype=np.float32),
                     expert_chunks=expert, policy_chunks=policy)
            distances = np.ones((2, 33), dtype=np.float32)
            distances[:, 0] = 0
            np.savez(cache, distances=distances,
                     remaining_time=np.array([1, .9], dtype=np.float32))
            assets = root / 'assets.json'
            geometry = root / 'geometry.json'
            assets.write_text(json.dumps({'expert': {'records': {'e0': {'split': 'train',
                'path': str(source), 'sha256': digest(source)}}}}))
            geometry.write_text(json.dumps({'source_asset_manifest_sha256': digest(assets),
                'episodes': {'e0': {'split': 'train', 'cache': str(cache),
                                    'cache_sha256': digest(cache)}}}))
            rows = load_geometry_rows(assets, geometry, 'train')
            self.assertEqual(rows['actions'].shape, (2, 33, 10, 14))
            self.assertTrue(np.array_equal(rows['actions'][:, 0], expert))
            self.assertTrue(np.array_equal(rows['actions'][:, 1:], policy))
            self.assertTrue(np.array_equal(rows['distances'][:, 0], np.zeros(2)))


if __name__ == '__main__':
    unittest.main()
