import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.run_geometry_phase3_4 import run


class GeometryPhaseGateTest(unittest.TestCase):
    def test_cache_and_training_wait_for_complete_failure_study(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            phase2 = root / 'phase2.json'
            phase2.write_text(json.dumps({'status': 'running'}))
            args = argparse.Namespace(phase2_pid=None, phase2_complete=phase2,
                                      asset_manifest=root / 'assets.json',
                                      output_root=root / 'models',
                                      report_root=root / 'report')
            with self.assertRaisesRegex(ValueError, 'before complete shoes Failure'):
                run(args)
            self.assertFalse((root / 'report').exists())


if __name__ == '__main__':
    unittest.main()
