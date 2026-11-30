"""Strict gate for a remote simulation replay against one canonical branch."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORACLE = ROOT.parent / 'oracle12'
reference = json.loads((ORACLE / '430004/branches/701001/0.json').read_text())
remote = json.loads((ROOT / 'remote_430004_701001_0.json').read_text())


def max_abs(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        return max((max_abs(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, list):
        assert len(left) == len(right)
        return max((max_abs(a, b) for a, b in zip(left, right)), default=0.0)
    return abs(float(left) - float(right))


checks = {
    'same_prefix_hash': reference['prefix_hash'] == remote['prefix_hash'],
    'same_first_post_rgb': reference['first_post_candidate']['rgb_sha256']
                           == remote['first_post_candidate']['rgb_sha256'],
    'same_outcome': (reference['success'], reference['final_step'])
                    == (remote['success'], remote['final_step']),
}
for name, left, right, tolerance in (
    ('first_post_state', reference['first_post_candidate']['robot_state'],
     remote['first_post_candidate']['robot_state'], 1e-6),
    ('first_post_physics', reference['first_post_candidate']['physics'],
     remote['first_post_candidate']['physics'], 1e-6),
    ('query_actions', reference['query_actions'], remote['query_actions'], 1e-6),
    ('rewards', reference['rewards'], remote['rewards'], 1e-5),
    ('discounted_return', reference['discounted_return'], remote['discounted_return'], 1e-5),
):
    try:
        error = max_abs(left, right)
    except (AssertionError, TypeError, ValueError):
        error = None
    checks[name] = error is not None and error <= tolerance
    checks[name + '_max_abs_error'] = error

result = {'canonical': str(ORACLE / '430004/branches/701001/0.json'),
          'remote': str(ROOT / 'remote_430004_701001_0.json'),
          'checks': checks,
          'strict_replay_pass': all(value for key, value in checks.items()
                                    if not key.endswith('_max_abs_error'))}
(ROOT / 'remote_replay_audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
if not result['strict_replay_pass']:
    raise SystemExit(1)
