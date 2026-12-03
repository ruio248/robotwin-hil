"""Summarize one complete cup evaluation arm after its physical replays are audited."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .cup_batches import random_selection_index
from .cup_metrics import (attach_physics, load_mode, max_replay_query_error,
                          validate_random_pool, validate_q_pool)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(scenes_path, formal_root, replay_root, mode, checkpoint_sha256=None):
    if mode not in ('native', 'random', 'max', 'min'):
        raise ValueError('Unknown formal cup arm')
    if mode in ('max', 'min') and not checkpoint_sha256:
        raise ValueError('MC Q cup arms require the selected checkpoint SHA-256')
    scenes_path = Path(scenes_path)
    scenes = json.loads(scenes_path.read_text())['episodes']
    if len(scenes) != 100 or len({int(s['scene_seed']) for s in scenes}) != 100:
        raise ValueError('Formal cup cohort must have 100 unique scenes')
    rows = load_mode(formal_root, scenes)
    if [row['scene_seed'] for row in rows] != [int(s['scene_seed']) for s in scenes]:
        raise ValueError('Formal cup cohort order differs from frozen scenes')
    rows = attach_physics(rows, replay_root)
    trace_hashes = [sha256(Path(formal_root) / f'batch_{i:02d}' / 'trace/manifest.json')
                    for i in range(10)]
    output = dict(status=f'complete_{mode}_arm_only', task='place_empty_cup',
                  scene_manifest_sha256=sha256(scenes_path),
                  trace_manifest_sha256=trace_hashes,
                  episodes=len(rows), success_count=sum(row['success'] for row in rows),
                  success_rate=float(np.mean([row['success'] for row in rows])),
                  total_physical_steps=sum(row['rollout_steps'] for row in rows),
                  mean_physical_steps=float(np.mean([row['rollout_steps'] for row in rows])),
                  total_queries=sum(row['queries'] for row in rows),
                  mean_queries=float(np.mean([row['queries'] for row in rows])),
                  mean_low_motion_fraction=float(np.mean([row['low_motion_fraction'] for row in rows])),
                  geometric_failure_proxy_counts=dict(Counter(row['failure']['type'] for row in rows)),
                  geometric_stage_counts=dict(Counter(row['failure']['stage'] for row in rows)),
                  max_replay_query_joint_error=max_replay_query_error(rows, replay_root))
    if mode != 'native':
        pool_hashes = set()
        noise_hashes = set()
        selected = Counter()
        q_spreads = []
        pools = 0
        for batch_index in range(10):
            batch_root = Path(formal_root) / f'batch_{batch_index:02d}'
            manifest = json.loads((batch_root / 'trace/manifest.json').read_text())
            for episode in manifest['episodes']:
                pools += (validate_random_pool(batch_root, episode) if mode == 'random'
                          else validate_q_pool(batch_root, episode, mode, checkpoint_sha256))
                seed = int(episode['scene_seed'])
                for query in episode['queries']:
                    index = int(query['query_index'])
                    with np.load(batch_root / 'pools' / f'scene_{seed}_query_{index:03d}.npz') as pool:
                        actions = np.asarray(pool['actions'])
                        candidate_hash = str(pool['candidate_sha256'])
                        microbatch_hashes = [str(value) for value in pool['noise_sha256']]
                        chosen = int(pool['selected'])
                        if mode != 'random':
                            q_spreads.append(float(np.ptp(pool['scores'])))
                    if ((mode == 'random' and chosen != random_selection_index(seed, index))
                            or len(microbatch_hashes) != 8
                            or len(set(microbatch_hashes)) != 8
                            or len(np.unique(actions.reshape(32, -1), axis=0)) != 32):
                        raise ValueError(f'Random candidate diversity failed: {seed}/{index}')
                    pool_hashes.add(candidate_hash)
                    noise_hashes.update(microbatch_hashes)
                    selected[chosen] += 1
        if pools != output['total_queries'] or len(pool_hashes) != pools or len(noise_hashes) != 8 * pools:
            raise ValueError('Candidate pool count or uniqueness audit failed')
        output.update(candidate_pools=pools, candidate_actions=32 * pools,
                      unique_candidate_pool_hashes=len(pool_hashes),
                      unique_noise_microbatch_hashes=len(noise_hashes),
                      selected_index_counts={str(i): selected[i] for i in range(32)})
        if mode == 'random':
            output['selection'] = 'uniformly selected from 32 frozen SFT candidates per query'
        else:
            output.update(selection=f'{mode} frozen cup MC Q risk among 32 SFT candidates per query',
                          checkpoint_sha256=checkpoint_sha256,
                          candidate_q_spread=dict(mean=float(np.mean(q_spreads)),
                                                  median=float(np.median(q_spreads)),
                                                  p05=float(np.quantile(q_spreads, .05)),
                                                  p95=float(np.quantile(q_spreads, .95))))
    else:
        output['selection'] = 'one frozen SFT actor sample per query'
    output['limitations'] = [
        'Fresh seeds passed setup and observation preflight but no expert-success screen.',
        'Three smoke seeds overlap the formal cohort but were independently reset; smoke runs are excluded.',
        'Failure categories are geometric proxies, not expert-script labels.',
    ]
    output['scene_results'] = [dict(scene_seed=row['scene_seed'], success=row['success'],
                                    rollout_steps=row['rollout_steps'], queries=row['queries'],
                                    low_motion_fraction=row['low_motion_fraction'],
                                    failure_proxy=row['failure']['type'],
                                    failure_stage=row['failure']['stage']) for row in rows]
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--formal-root', type=Path, required=True)
    parser.add_argument('--replay-root', type=Path, required=True)
    parser.add_argument('--mode', choices=('native', 'random', 'max', 'min'), required=True)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.scenes, args.formal_root, args.replay_root,
                       args.mode, checkpoint_sha256=args.checkpoint_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps({key: result[key] for key in ('episodes', 'success_count', 'total_queries')}))
