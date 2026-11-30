import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auto_replay_gate import ready
from replay_episode import CANONICAL_UNITS


class AutoReplayGateTests(unittest.TestCase):
    def test_requires_pipeline_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(ready(Path(directory)/'COMPLETE',lambda _:False))

    def test_requires_every_service_inactive(self):
        with tempfile.TemporaryDirectory() as directory:
            marker=Path(directory)/'COMPLETE';marker.touch()
            self.assertFalse(ready(marker,lambda unit:unit==CANONICAL_UNITS[-1]))
            self.assertTrue(ready(marker,lambda _:False))


if __name__=='__main__':unittest.main()
