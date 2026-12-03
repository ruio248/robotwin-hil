"""Audit all final deliverables before declaring the experiment complete."""

import argparse
import json
from pathlib import Path

from .aggregate_oracle import SPECS
from .cup_batches import batches, complete_batch
from .run_supervised_egr_phase5_6 import SEEDS, atomic_json, sha256


PHASE_STATUSES = dict(
    phase1='complete_phase1',
    phase2='complete_phase2_failure_q_v',
    phase3='complete_phase3_geometry_cache',
    phase4='complete_phase4_egr_only',
    phase5='complete_phase5_mc_egr_and_matched_control',
    phase6='complete_phase6_failure_egr',
    phase7='complete_phase7_dual_head_and_full',
)


def verify(args):
    report = args.report.resolve()
    checks = {}
    assets = json.loads((report / 'ASSET_MANIFEST.json').read_text())
    phase = {}
    for name, status in PHASE_STATUSES.items():
        path = report / name / f'{name.upper()}_COMPLETE.json'
        payload = json.loads(path.read_text())
        if payload['status'] != status:
            raise ValueError(f'{name} status mismatch')
        phase[name] = payload
    checks['seven_phases'] = dict(status='verified', files=len(phase))
    scenes = json.loads((report / 'CUP_SCENES_PROPOSED.json').read_text())['episodes']
    groups = batches(scenes)
    if phase['phase1']['episodes_per_arm'] != 100:
        raise ValueError('Cup Phase 1 has wrong cohort size')
    cup = {}
    for mode in ('native', 'random', 'max', 'min'):
        root = report / 'phase1/formal' / mode
        if not all(complete_batch(root / f'batch_{index:02d}', group)
                   for index, group in enumerate(groups)):
            raise ValueError(f'Cup {mode} has incomplete paired batches')
        summary = json.loads((report / 'phase1' / f'{mode.upper()}_SUMMARY.json').read_text())
        reward = json.loads((report / 'phase1' / f'{mode.upper()}_REWARD.json').read_text())
        if (summary['episodes'] != 100 or reward['episodes'] != 100
                or summary['total_queries'] != reward['total_queries']
                or summary['max_replay_query_joint_error'] > 1e-4):
            raise ValueError(f'Cup {mode} summary, D reward, or physical replay invalid')
        cup[mode] = dict(success=summary['success_count'], queries=summary['total_queries'],
                         summary_sha256=sha256(report / 'phase1' / f'{mode.upper()}_SUMMARY.json'),
                         reward_sha256=sha256(report / 'phase1' / f'{mode.upper()}_REWARD.json'))
    checks['cup_four_arm_closed_loop'] = cup
    plan_sha = assets['oracle']['anchor_plan_sha256']
    oracle_count = 0
    for _, part, kind, head in SPECS:
        oracle_root = report / part / 'oracle'
        if part != 'phase4':
            oracle_root /= kind
        for seed in SEEDS:
            for stage, expected in (('development', 8), ('final', 4)):
                path = oracle_root / str(seed) / f'{stage}.json'
                payload = json.loads(path.read_text())
                if (payload['stage'] != stage or payload['anchor_count'] != expected
                        or payload['anchor_plan_sha256'] != plan_sha
                        or payload['candidate_count'] != 32
                        or payload['continuation_count'] != 8
                        or len(payload['anchors']) != expected):
                    raise ValueError(f'Oracle result incomplete: {path}')
                if head is not None and head not in payload['summary']:
                    raise ValueError(f'Dual head missing from Oracle result: {path}')
                oracle_count += 1
    if oracle_count != 78:
        raise ValueError(f'Expected 78 method/head Oracle references, got {oracle_count}')
    checks['shoes_oracle'] = dict(status='verified', method_head_stage_seed_references=oracle_count,
                                  unique_evaluations=54, anchor_plan_sha256=plan_sha)
    aggregate = json.loads((report / 'ORACLE_AGGREGATE.json').read_text())
    if (aggregate['status'] != 'complete_oracle_aggregate'
            or set(aggregate['methods']) != {name for name, *_ in SPECS}):
        raise ValueError('Oracle aggregate incomplete')
    checks['oracle_aggregate'] = sha256(report / 'ORACLE_AGGREGATE.json')
    checkpoints = json.loads((report / 'CHECKPOINT_MANIFEST.json').read_text())
    if (checkpoints['status'] != 'all_selected_checkpoints_verified'
            or checkpoints['total_checkpoints'] != 29
            or len(checkpoints['selected_checkpoints']) != 29):
        raise ValueError('Checkpoint manifest incomplete')
    for row in checkpoints['selected_checkpoints']:
        if sha256(row['checkpoint']) != row['sha256']:
            raise ValueError(f'Checkpoint changed: {row["checkpoint"]}')
    checks['checkpoints'] = len(checkpoints['selected_checkpoints'])
    resources = json.loads((report / 'RESOURCE_MANIFEST.json').read_text())
    if (resources['status'] != 'measured_resources_complete'
            or resources['new_training_environment_interactions'] != 0
            or resources['cup_formal_episodes'] != 400):
        raise ValueError('Resource accounting incomplete')
    checks['resources'] = sha256(report / 'RESOURCE_MANIFEST.json')
    for relative in ('TABLES.md', 'REPORT.md',
                     'figures/01_cup_success.png', 'figures/02_shoes_oracle_ranking.png',
                     'figures/03_full_vs_dual_anchor.png', 'figures/04_training_gpu_hours.png'):
        path = report / relative
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing final deliverable: {path}')
    report_text = (report / 'REPORT.md').read_text()
    headings = ('## Methods and frozen assets', '## Cup closed-loop results',
                '## Shoes Oracle results', '## Answers to the nine research questions',
                '## Costs', '## Limitations', '## Reproducibility')
    if (any(heading not in report_text for heading in headings)
            or any(f'\n{index}. ' not in report_text for index in range(1, 10))
            or any(marker in report_text for marker in ('TODO', 'TBD', 'PENDING'))):
        raise ValueError('Final report is missing required analysis or contains placeholders')
    checks['report_and_figures'] = 'verified'
    atomic_json(report / 'COMPLETION_AUDIT.json',
                dict(status='all_local_deliverables_verified', checks=checks,
                     note='GitHub publication must be checked separately after pushing the branch.'))
    print(json.dumps(dict(status='all_local_deliverables_verified', checks=list(checks))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    verify(parser.parse_args())
