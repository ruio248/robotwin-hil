"""Count source data and measured resource use from completed run artifacts."""

import argparse
import json
from pathlib import Path

from .cup_batches import batches, complete_batch
from .render_tables import training_costs
from .run_supervised_egr_phase5_6 import atomic_json


def cup_batch_wall_hours(phase1, mode):
    scenes = json.loads((phase1.parent / 'CUP_SCENES_PROPOSED.json').read_text())['episodes']
    groups = batches(scenes)
    rows = []
    for index in range(10):
        folder = phase1 / 'formal' / mode / f'batch_{index:02d}'
        start = folder / 'command.json'
        end = folder / 'trace/manifest.json'
        if not complete_batch(folder, groups[index]):
            raise ValueError(f'Cup batch incomplete: {folder}')
        duration = end.stat().st_mtime - start.stat().st_mtime
        if duration <= 0:
            raise ValueError(f'Invalid cup batch timestamps: {folder}')
        rows.append(dict(batch=index, hours=duration/3600,
                         command=str(start), trace_manifest=str(end)))
    return dict(total_hours=sum(row['hours'] for row in rows), batches=rows,
                method='filesystem command-write to final-manifest-write time; actor startup and replay excluded')


def oracle_wall_seconds(report):
    files = sorted(path for path in report.glob('phase*/oracle/**/[df]*.json')
                   if path.name in ('development.json', 'final.json'))
    rows = []
    for path in files:
        payload = json.loads(path.read_text())
        elapsed = payload.get('elapsed_seconds')
        if elapsed is None or elapsed < 0:
            raise ValueError(f'Missing Oracle timing: {path}')
        rows.append(dict(path=str(path), seconds=elapsed, device='cpu'))
    if len(rows) != 54:
        raise ValueError(f'Expected 54 new Oracle stage evaluations, got {len(rows)}')
    return dict(total_seconds=sum(row['seconds'] for row in rows), records=rows)


def run(args):
    report = args.report.resolve()
    assets = json.loads((report / 'ASSET_MANIFEST.json').read_text())
    phase1_dir = report / 'phase1'
    phase1 = json.loads((phase1_dir / 'PHASE1_COMPLETE.json').read_text())
    phase7 = json.loads((report / 'phase7/PHASE7_COMPLETE.json').read_text())
    if phase1['status'] != 'complete_phase1' or phase7['status'] != 'complete_phase7_dual_head_and_full':
        raise ValueError('Full experiment is incomplete')
    summaries = {mode: json.loads((phase1_dir / f'{mode.upper()}_SUMMARY.json').read_text())
                 for mode in ('native', 'random', 'max', 'min')}
    cup_wall = {mode: cup_batch_wall_hours(phase1_dir, mode) for mode in summaries}
    training = training_costs(report)
    if len(training) != 21:
        raise ValueError('Missing trained model records')
    oracle_time = oracle_wall_seconds(report)
    atomic_json(report / 'RESOURCE_MANIFEST.json',
                dict(status='measured_resources_complete',
                     source_data=dict(shoes_expert_episodes=assets['expert']['train_episodes']
                                      + assets['expert']['test_episodes'],
                                      shoes_expert_train=assets['expert']['train_episodes'],
                                      shoes_expert_heldout=assets['expert']['test_episodes'],
                                      shoes_sft_rollouts=assets['shoes']['train_episodes']
                                      + assets['shoes']['validation_episodes'],
                                      shoes_expert_candidate_actions=assets['expert']['candidate_actions'],
                                      shoes_oracle_candidate_actions=assets['oracle']['candidate_actions'],
                                      shoes_oracle_saved_continuations=assets['oracle']['continuations']),
                     new_training_environment_interactions=0,
                     cup_formal_episodes=400,
                     cup_formal_physical_steps=sum(row['total_physical_steps'] for row in summaries.values()),
                     cup_formal_candidate_actions={mode: row.get('candidate_actions', 0)
                                                   for mode, row in summaries.items()},
                     cup_batch_gpu_occupied_wall_hours=cup_wall,
                     new_model_training_gpu_hours=sum(row['gpu_hours'] for row in training),
                     training_model_records=training,
                     new_oracle_cpu_wall_seconds=oracle_time,
                     archived_expert_candidate_generation_gpu_hours=None,
                     note='Cup timing is GPU-occupied batch wall time inferred from artifact timestamps, not GPU utilization. Historical expert candidate generation was not timed; no value is fabricated. Oracle scripts score on CPU.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
