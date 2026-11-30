import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_episode import assert_safe_replay, CANONICAL_UNITS


class ReplaySafetyTests(unittest.TestCase):
    def test_unfinished_pipeline_refuses_direct_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            marker=Path(directory)/'EXPERIMENT_PIPELINE_COMPLETE'
            with self.assertRaisesRegex(RuntimeError, 'unfinished'):
                assert_safe_replay(marker,lambda _:False)

    def test_active_canonical_unit_refuses_direct_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            marker=Path(directory)/'EXPERIMENT_PIPELINE_COMPLETE'
            marker.touch()
            with self.assertRaisesRegex(RuntimeError, 'active'):
                assert_safe_replay(marker,lambda unit:unit==CANONICAL_UNITS[1])

    def test_completed_and_inactive_allows_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            marker=Path(directory)/'EXPERIMENT_PIPELINE_COMPLETE'
            marker.touch()
            checked=[]
            assert_safe_replay(marker,lambda unit:checked.append(unit) or False)
            self.assertEqual(tuple(checked),CANONICAL_UNITS)


if __name__=='__main__':unittest.main()
