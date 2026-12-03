import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.run_supervised_egr_phase5_6 import run


class SupervisedEgrPhaseGateTest(unittest.TestCase):
    def test_mc_egr_waits_for_complete_geometry_study(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            phase4 = root / 'phase4.json'
            phase4.write_text(json.dumps({'status': 'running'}))
            args = argparse.Namespace(phase4_pid=None, phase4_complete=phase4,
                                      asset_manifest=root / 'assets.json',
                                      control_audit=root / 'controls.json',
                                      output_root=root / 'models',
                                      report_root=root / 'report')
            with self.assertRaisesRegex(ValueError, 'before complete EGR-only'):
                run(args)
            self.assertFalse((root / 'models').exists())


if __name__ == '__main__':
    unittest.main()
