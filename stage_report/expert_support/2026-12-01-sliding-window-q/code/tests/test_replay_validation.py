import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_validation import (compare_independent_replays, validate_query_boundaries,
                               validate_operational_replay_gate)


class ReplayValidationTests(unittest.TestCase):
    def test_operational_gate_accepts_exact_query_and_double_physics_with_evidence_limit(self):
        row=dict(seed=420000,source_sha256='source',encoder_sha256='encoder',
                 discriminator_sha256='d',query_boundaries_checked=3,rgb_exact=True,
                 state_max_abs_error=0.,geometry_max_abs_error=0.,
                 query_feature_max_abs_error=0.,final_step=20,success=False)
        gate=dict(seed=420000,replay_consistency_gate_passed=True,
                  original_archive_query_checks_passed=True,
                  strict_original_pose_velocity_archive_check_satisfied=False,
                  first_run=row,second_run=row.copy(),
                  comparison=dict(rgb_hashes_exact=True,physical_actions_exact=True,
                                  physics_max_abs_error=0.,feature_max_abs_error=0.,
                                  d_score_max_abs_error=0.))
        result=validate_operational_replay_gate(gate)
        self.assertTrue(result['operational_replay_gate_passed'])
        self.assertFalse(result['direct_original_pose_velocity_check_satisfied'])
        gate['first_run']['rgb_exact']=False
        with self.assertRaisesRegex(ValueError,'archived query'):
            validate_operational_replay_gate(gate)

    def setUp(self):
        self.actual = dict(rgb=np.arange(30, dtype=np.uint8).reshape(10, 3, 1, 1, 1),
                           state=np.arange(20, dtype=np.float32).reshape(10, 2),
                           geometry=np.arange(30, dtype=np.float32).reshape(10, 3),
                           success=True, final_step=9, limit=20)
        indices = np.array([0, 4, 8, 9])
        self.archived = dict(rgb=self.actual['rgb'][indices].copy(),
                             query_state=self.actual['state'][indices].copy(),
                             geometry=self.actual['geometry'][indices].copy(),
                             steps=indices, success=True, limit=20)

    def test_exact_query_boundaries_pass(self):
        result = validate_query_boundaries(self.archived, self.actual)
        self.assertEqual(result['query_boundaries_checked'], 4)
        self.assertEqual(result['state_max_abs_error'], 0.)
        self.assertEqual(result['geometry_max_abs_error'], 0.)

    def test_one_pixel_mismatch_fails(self):
        self.actual['rgb'][4, 0, 0, 0, 0] ^= 1
        with self.assertRaisesRegex(AssertionError, 'RGB'):
            validate_query_boundaries(self.archived, self.actual)

    def test_geometry_mismatch_fails(self):
        self.actual['geometry'][8, 0] += .001
        with self.assertRaisesRegex(AssertionError, 'geometry'):
            validate_query_boundaries(self.archived, self.actual)

    def test_terminal_mismatch_fails(self):
        self.actual['success'] = False
        with self.assertRaisesRegex(AssertionError, 'terminal'):
            validate_query_boundaries(self.archived, self.actual)

    def test_independent_replays_compare_full_physics(self):
        trace = dict(rgb_sha256=np.array(['a', 'b']),
                     state=np.zeros((2, 2)), geometry=np.zeros((2, 3, 3)),
                     object_pose=np.zeros((2, 3, 7)),
                     object_velocity=np.zeros((2, 3, 6)),
                     robot_qpos=np.zeros((2, 14)), robot_qvel=np.zeros((2, 14)),
                     physical_actions=np.zeros((1, 14)),
                     features=np.zeros((2, 1536)), d_score=np.zeros(2),
                     task_stage=np.zeros(2), length=np.array(1),
                     limit=np.array(20), success=np.array(True))
        same = {key: value.copy() for key, value in trace.items()}
        self.assertEqual(compare_independent_replays(trace, same)['physics_max_abs_error'], 0.)
        same['object_pose'][1, 0, 0] += .01
        with self.assertRaisesRegex(AssertionError, 'object_pose'):
            compare_independent_replays(trace, same)


if __name__ == '__main__':
    unittest.main()
