import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.run_failure_phase2 import run


class FailurePhase2GateTest(unittest.TestCase):
    def test_training_cannot_start_from_partial_cup_phase1(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            phase1 = root / 'phase1.json'
            phase1.write_text(json.dumps({'status': 'partial_phase1_two_of_four_arms'}))
            args = argparse.Namespace(after_pid=None, phase1=phase1,
                                      manifest=root / 'assets.json',
                                      output_root=root / 'models',
                                      report_root=root / 'report')
            with self.assertRaisesRegex(ValueError, 'before complete cup Phase 1'):
                run(args)
            self.assertFalse((root / 'models').exists())


if __name__ == '__main__':
    unittest.main()
