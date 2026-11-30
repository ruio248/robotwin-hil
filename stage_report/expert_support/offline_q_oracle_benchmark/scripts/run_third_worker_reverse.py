"""Collect disjoint late development anchors with the validated low-memory scorer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
ORACLE = ROOT / 'oracle12'
CTL = ORACLE / 'control'
PYTHON = '/hdd/miniconda3/envs/robotwin_hil/bin/python'
MANIFEST = ROOT / 'third_worker_reverse_manifest.json'


def read(path):
    return json.loads(path.read_text())


def record(seed, stream, candidate):
    return ORACLE / str(seed) / 'branches' / str(stream) / f'{candidate}.json'


def save(rows):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(rows, indent=2) + '\n')
    temp.replace(MANIFEST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    plan = [row for row in read(ORACLE / 'anchor_plan.json')['anchors']
            if row['split'] == 'development']
    assert len(plan) == 8
    assignments = [(stream, index) for stream in (701004, 701008)
                   for index in (7, 6, 5)]
    print('third worker assignments:',
          [(stream, plan[index]['scene_seed']) for stream, index in assignments], flush=True)
    if args.plan_only:
        return

    gate = read(ROOT / 'third_worker_close_before_score_gate.json')
    assert gate['status'] == 'passed_isolated_pilot' and len(gate['cases']) == 3
    assert gate.get('deployment_allowed') is True, 'Three-client collection is disabled after the RGB restoration failure'
    assert all(case['action_arrays_exact'] and case['canonical_reward_arrays_exact']
               and case['canonical_return_exact'] and case['canonical_outcome_exact']
               and case['restoration_max'] == 0 for case in gate['cases'])
    assert (ORACLE / 'ANCHOR_TRAJECTORIES_COMPLETE').is_file()
    rows = read(MANIFEST) if MANIFEST.is_file() else []
    ours = {(row['scene_seed'], row['stream'], row['candidate']) for row in rows}
    assert len(ours) == len(rows)

    env = dict(os.environ)
    env.pop('ORACLE_RECORD_ROOT', None)
    env.update(ORACLE_QUERY_ONLY_UPDATES='1', ORACLE_QUERY_ONLY_OBSERVATIONS='1',
               ORACLE_MULTIPLEX='1', ORACLE_POLICY_HOST='127.0.0.1',
               ORACLE_POLICY_PORT='19330', SUPPORT_FIXED_FLOW='1',
               MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES='0')
    env.pop('ORACLE_SAVE_ACTIONS', None)

    for stream, index in assignments:
        seed = plan[index]['scene_seed']
        query = plan[index]['query_index']
        predecessor = plan[index - 1]['scene_seed']
        for begin in (31, 23, 15, 7):
            batch = list(range(begin, begin - 8, -1))
            # The two original clients traverse anchors in forward order.
            # Leave an entire anchor as a safety gap before their progress.
            predecessor_records = list((ORACLE / str(predecessor) / 'branches' /
                                        str(stream)).glob('*.json'))
            foreign = [candidate for candidate in range(32)
                       if record(seed, stream, candidate).is_file()
                       and (seed, stream, candidate) not in ours]
            if predecessor_records or foreign:
                print('stop before overlap:', stream, seed,
                      'predecessor_records=', len(predecessor_records),
                      'foreign=', foreign, flush=True)
                break
            pending = [candidate for candidate in batch
                       if not record(seed, stream, candidate).is_file()]
            if not pending:
                continue
            command = [PYTHON, '-u', str(CTL / 'branch_close_before_score_pilot.py'),
                       str(seed), str(query), str(stream), *map(str, pending)]
            print('collect', stream, seed, pending, flush=True)
            subprocess.run(command, cwd=ROOT.parents[1], env=env, check=True)
            for candidate in pending:
                path = record(seed, stream, candidate)
                result = read(path)
                assert (result['scene_seed'], result['anchor_query'],
                        result['continuation_seed'], result['candidate']) == (
                            seed, query, stream, candidate)
                assert result['split'] == 'development'
                assert max(result['restoration'].values()) <= 1e-6
                assert bool(result['success']) != bool(result['failure'])
                assert len(result['rewards']) >= 1
                assert abs(result['discounted_return'] - sum(
                    reward * .9 ** i for i, reward in enumerate(result['rewards']))) < 1e-5
                rows.append(dict(scene_seed=seed, stream=stream, candidate=candidate,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                ours.add((seed, stream, candidate))
            save(rows)
            print('third worker verified records', len(rows), flush=True)
    print('third worker complete; verified records', len(rows), flush=True)


if __name__ == '__main__':
    main()
