"""Propose 100 paired cup evaluation scenes without expert or policy rollout.

The output is only a candidate scene manifest. The simulator setup preflight
must validate all scenes before the formal four-arm evaluation starts.
"""

import argparse
import json
from pathlib import Path


def prepare(existing_path, output_path, count=100, first_seed=500000):
    existing = json.loads(Path(existing_path).read_text())
    if existing['task'] != 'place_empty_cup':
        raise ValueError('Existing scene reference is not the cup task')
    old_seeds = {int(row['scene_seed']) for row in existing['episodes']}
    old_instructions = [row['instruction'] for row in existing['episodes']]
    if not old_instructions or not all(isinstance(text, str) and text for text in old_instructions):
        raise ValueError('Existing cup prompts are missing')
    seeds = list(range(first_seed, first_seed + count))
    if count != 100 or len(set(seeds)) != 100 or old_seeds.intersection(seeds):
        raise ValueError('Expected 100 new scenes disjoint from existing cup evaluation')
    payload = dict(format_version=1, task='place_empty_cup', task_config='demo_clean',
                   instruction_type='seen', seed=first_seed // 100000 - 1,
                   expert_check=False, status='pending_simulator_setup_preflight',
                   instruction_rule='cycle the 50 previously screened seen prompts, paired identically across four arms',
                   episodes=[dict(scene_seed=seed,
                                  instruction=old_instructions[index % len(old_instructions)])
                             for index, seed in enumerate(seeds)])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(output_path)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--existing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-seed', type=int, default=500000)
    args = parser.parse_args()
    result = prepare(args.existing, args.output, first_seed=args.first_seed)
    print(json.dumps(dict(status=result['status'], scenes=len(result['episodes']),
                          first_seed=result['episodes'][0]['scene_seed'])))
