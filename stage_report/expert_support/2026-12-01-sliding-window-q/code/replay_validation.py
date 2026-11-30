"""Pure validation of replayed physical states against archived query states."""
import numpy as np


def validate_query_boundaries(archived: dict, actual: dict) -> dict:
    steps = np.asarray(archived['steps'], dtype=np.int64)
    final_step = int(actual['final_step'])
    assert len(steps) >= 2 and steps[0] == 0 and steps[-1] == final_step
    assert np.all(np.diff(steps) > 0)
    assert int(actual['limit']) == int(archived['limit'])
    assert len(actual['rgb']) == len(actual['state']) == len(actual['geometry']) == final_step + 1
    assert bool(actual['success']) == bool(archived['success']), 'terminal outcome mismatch'
    count = len(steps)
    for name in ('rgb', 'query_state', 'geometry'):
        stored = np.asarray(archived[name])
        observed = np.asarray(actual['state' if name == 'query_state' else name])[steps]
        assert stored.shape == observed.shape and len(stored) == count, name
        assert np.isfinite(stored).all() and np.isfinite(observed).all(), name
        if name == 'rgb':
            assert np.array_equal(observed, stored), 'query RGB mismatch'
        elif name == 'query_state':
            assert np.array_equal(observed, stored), 'query robot state mismatch'
        else:
            error = float(np.max(np.abs(observed - stored)))
            assert error <= 1e-6, f'query geometry mismatch: {error}'
    return dict(query_boundaries_checked=count,
                rgb_exact=True, state_max_abs_error=0.,
                geometry_max_abs_error=float(np.max(np.abs(
                    np.asarray(actual['geometry'])[steps] - np.asarray(archived['geometry'])))),
                final_step=final_step, success=bool(actual['success']))


def compare_independent_replays(first: dict, second: dict) -> dict:
    for key in ('length', 'limit', 'success'):
        assert np.array_equal(first[key], second[key]), f'{key} replay mismatch'
    for key in ('rgb_sha256', 'physical_actions', 'task_stage'):
        assert np.array_equal(first[key], second[key]), f'{key} replay mismatch'
    max_physics_error = 0.
    for key in ('state', 'geometry', 'object_pose', 'object_velocity',
                'robot_qpos', 'robot_qvel'):
        a, b = np.asarray(first[key]), np.asarray(second[key])
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), key
        error = float(np.max(np.abs(a-b)))
        assert error <= 1e-6, f'{key} replay mismatch: {error}'
        max_physics_error = max(max_physics_error, error)
    for key, tolerance in (('features', 1e-4), ('d_score', 1e-5)):
        a, b = np.asarray(first[key]), np.asarray(second[key])
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), key
        error = float(np.max(np.abs(a-b)))
        assert error <= tolerance, f'{key} replay mismatch: {error}'
    return dict(rgb_hashes_exact=True, physical_actions_exact=True,
                physics_max_abs_error=max_physics_error,
                feature_max_abs_error=float(np.max(np.abs(first['features']-second['features']))),
                d_score_max_abs_error=float(np.max(np.abs(first['d_score']-second['d_score']))),
                original_archive_orientation_directly_verified=False,
                original_archive_velocity_directly_verified=False)


def validate_operational_replay_gate(gate: dict) -> dict:
    """Strong recoverability evidence without inventing missing original pose fields."""
    if gate.get('seed') != 420000:
        raise ValueError('wrong D100 replay gate seed')
    if not gate.get('replay_consistency_gate_passed') or not gate.get('original_archive_query_checks_passed'):
        raise ValueError('query archive or repeated replay comparison failed')
    if gate.get('strict_original_pose_velocity_archive_check_satisfied') is not False:
        raise ValueError('original full pose/velocity evidence is misrepresented')
    first,second=gate['first_run'],gate['second_run']
    for key in ('source_sha256','encoder_sha256','discriminator_sha256'):
        if first[key]!=second[key]: raise ValueError(f'{key} differs between replays')
    for row in (first,second):
        if (row['seed']!=420000 or row['query_boundaries_checked']<2 or
                row['rgb_exact'] is not True or row['state_max_abs_error']!=0 or
                row['geometry_max_abs_error']>1e-6 or
                row['query_feature_max_abs_error']>1e-4 or
                row['final_step']<=0 or row['success'] not in (True,False)):
            raise ValueError('archived query boundary comparison is insufficient')
    if first['final_step']!=second['final_step'] or first['success']!=second['success']:
        raise ValueError('terminal state differs between replays')
    c=gate['comparison']
    if (c['rgb_hashes_exact'] is not True or c['physical_actions_exact'] is not True or
            c['physics_max_abs_error']>1e-6 or c['feature_max_abs_error']>1e-4 or
            c['d_score_max_abs_error']>1e-5):
        raise ValueError('independent full physics replay is inconsistent')
    return dict(operational_replay_gate_passed=True,
                source_sha256=first['source_sha256'],
                encoder_sha256=first['encoder_sha256'],
                discriminator_sha256=first['discriminator_sha256'],
                query_boundaries_checked=first['query_boundaries_checked'],
                direct_original_pose_velocity_check_satisfied=False)
