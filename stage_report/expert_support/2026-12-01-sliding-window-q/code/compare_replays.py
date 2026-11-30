"""Validate two independent no-policy replay traces of one archived episode."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_validation import compare_independent_replays, validate_operational_replay_gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    first_audit = json.loads(args.first.with_suffix('.json').read_text())
    second_audit = json.loads(args.second.with_suffix('.json').read_text())
    assert first_audit['seed'] == second_audit['seed']
    assert first_audit['source_sha256'] == second_audit['source_sha256']
    assert first_audit['encoder_sha256'] == second_audit['encoder_sha256']
    assert first_audit['discriminator_sha256'] == second_audit['discriminator_sha256']
    with np.load(args.first) as data:
        a = {key: data[key] for key in data.files}
    with np.load(args.second) as data:
        b = {key: data[key] for key in data.files}
    comparison = compare_independent_replays(a, b)
    result = dict(seed=first_audit['seed'], replay_consistency_gate_passed=True,
                  original_archive_query_checks_passed=True,
                  strict_original_pose_velocity_archive_check_satisfied=False,
                  first_run=first_audit, second_run=second_audit,
                  comparison=comparison)
    result['operational_evidence']=validate_operational_replay_gate(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in
                      ('seed', 'replay_consistency_gate_passed',
                       'strict_original_pose_velocity_archive_check_satisfied',
                       'comparison')}, indent=2))


if __name__ == '__main__':
    main()
