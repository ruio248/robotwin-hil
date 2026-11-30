"""Reconstruct true physical-step observations from archived absolute actions.

Run only through run_replay_gate.sh after canonical Oracle/online jobs stop.
No policy client or policy server is used. A failed comparison writes no cache.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from replay_validation import validate_query_boundaries


REPO = Path('/hdd/robotwin-hil-worktrees/dagger-audit')
BASE = REPO / 'outputs/offline_q_oracle_benchmark_20261130'
OLD = REPO / 'outputs/failure_shoes_20261129/place_dual_shoes'
NEW = BASE / 'collect50/place_dual_shoes'
OUT = REPO / 'outputs/sliding_window_q_learning_20261130'
TASK = 'place_dual_shoes'
HORIZON = 10
CANONICAL_UNITS = (
    'resample-oracle12-dual-development-20261130.service',
    'resample-finish-after-dev-dual-20261130.service',
    'oracle-local-multiplex-pilot-20261130.service',
)


def assert_safe_replay(pipeline_marker, is_active):
    """Refuse both direct and scripted replay while canonical simulation may run."""
    if not Path(pipeline_marker).is_file():
        raise RuntimeError('canonical Oracle and conditional online pipeline is unfinished')
    for unit in CANONICAL_UNITS:
        if is_active(unit):
            raise RuntimeError(f'canonical simulation or policy service is active: {unit}')


def canonical_unit_active(unit):
    result = subprocess.run(('systemctl', '--user', 'is-active', '--quiet', unit),
                            check=False)
    return result.returncode == 0


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_episode(seed):
    for folder in (OLD, NEW):
        path = folder / 'data' / f'{seed}_sft.npz'
        if path.is_file():
            screened = json.loads((folder / 'screened.json').read_text())['episodes']
            rows = [i for i, row in enumerate(screened) if row['scene_seed'] == seed]
            assert len(rows) == 1
            return folder, path, rows[0], screened[rows[0]]['instruction']
    raise FileNotFoundError(f'No archived SFT episode for scene {seed}')


def capture(seed, archive, index, prompt):
    sys.path.insert(0, str(NEW.parent / 'control'))
    import common as original_common
    ev, _, args = original_common.setup(TASK)
    sys.path.insert(0, str(BASE / 'oracle12/control'))
    from physics_audit import snapshot
    sys.path.insert(0, str(REPO / 'experiments/occupancy_cup_20261125'))
    import train_occupancy as td

    def observe(env):
        ob = env.get_obs()
        converted = ev.robotwin_obs_to_xpolicylab(
            ob, task_env=env, instruction=prompt, env_idx=0, frequency=50)
        rgb = np.stack([converted['vision'][key]['color'] for key in td.CAMERAS])
        state = np.concatenate([converted['state'][key] for key in td.STATE])
        physics = snapshot(env)
        return rgb, state, physics

    length = int(archive['steps'][-1])
    query_actions = archive['actions'].copy()
    physical_actions = query_actions.reshape(-1, 14)[:length].copy()
    assert physical_actions.shape == (length, 14)
    env = ev.class_decorator(TASK)
    env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **args)
    scene = env.scene
    rgb_frames, states, physics = [], [], []
    try:
        env.set_instruction(instruction=prompt)
        assert int(env.step_lim) == int(archive['limit'])
        for step in range(length + 1):
            rgb, state, physical = observe(env)
            assert int(physical['task_step']) == step
            rgb_frames.append(rgb)
            states.append(state)
            physics.append(physical)
            if step == length:
                break
            assert not ev.is_episode_end(env), f'episode ended before archived step {length}'
            env.take_action(physical_actions[step], action_type='qpos')
            ended = ev.is_episode_end(env)
            assert ended == (step + 1 == length), (step + 1, length, ended)
        actual = dict(rgb=np.stack(rgb_frames), state=np.stack(states),
                      geometry=np.stack([row['object_pose'][:, :3] for row in physics]),
                      success=bool(env.eval_success), final_step=int(env.take_action_cnt),
                      limit=int(env.step_lim))
        audit = validate_query_boundaries(archive, actual)
        audit['object_orientation_direct_archive_check'] = False
        audit['object_velocity_direct_archive_check'] = False
        return actual, physics, physical_actions, query_actions, audit, td, original_common
    finally:
        env.scene = scene
        ev.safe_close_env(env, clear_cache=True)


def encode_and_score(actual, archive, td, original_common):
    torch.set_num_threads(3)
    td.DEVICE = 'cuda'
    encoder_path = original_common.SPECS[TASK]['encoder']
    encoder = td.load_encoder(encoder_path, 'imagenet', td.DEVICE)
    images = actual['rgb']
    feature_blocks = []
    for start in range(0, len(images), 16):
        block = images[start:start + 16]
        feature_blocks.append(td.encode_views(encoder,
                              [list(block[:, camera]) for camera in range(3)], td.DEVICE))
    features = np.concatenate(feature_blocks).astype(np.float32)
    # The source episode encoded every query frame in one batch. CUDA kernels
    # can yield different values for the same RGB under a different batch size.
    query_steps = archive['steps']
    query_images = images[query_steps]
    query_features = td.encode_views(encoder,
                        [list(query_images[:, camera]) for camera in range(3)], td.DEVICE)
    features[query_steps] = query_features.astype(np.float32)
    del encoder
    torch.cuda.empty_cache()
    query_error = float(np.max(np.abs(features[query_steps] - archive['query_features'])))
    assert query_error <= 1e-4, f'query encoder feature mismatch: {query_error}'
    d_path = OLD / 'models/d.pt'
    saved = torch.load(d_path, map_location='cpu', weights_only=False)
    disc = td.mlp(1550).cuda().eval()
    disc.load_state_dict(saved['model'])
    disc.requires_grad_(False)
    values = []
    with torch.inference_mode():
        for start in range(0, len(features), 512):
            f = td.tensor(features[start:start + 512])
            s = td.tensor(actual['state'][start:start + 512])
            values.append(disc(td.state_input(f, s, saved['normalization']))
                          .flatten().sigmoid().cpu().numpy())
    scores = np.concatenate(values).astype(np.float32)
    assert len(scores) == len(features) and np.isfinite(scores).all()
    return features, scores, query_error, digest(encoder_path), digest(d_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--gate', action='store_true', help='write into isolated gate cache')
    args = parser.parse_args()
    assert_safe_replay(BASE / 'EXPERIMENT_PIPELINE_COMPLETE', canonical_unit_active)
    folder, path, index, prompt = source_episode(args.seed)
    with np.load(path) as data:
        archive = {key: data[key].copy() for key in data.files}
    actual, physics, physical_actions, query_actions, audit, td, original_common = capture(
        args.seed, archive, index, prompt)
    features, scores, query_error, encoder_hash, d_hash = encode_and_score(
        actual, archive, td, original_common)
    length = int(actual['final_step'])
    rgb_hashes = np.array([hashlib.sha256(frame.tobytes()).hexdigest()
                           for frame in actual['rgb']], dtype='U64')
    target = OUT / ('gate' if args.gate else 'physical_trace') / f'{args.seed}_{args.run_id}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, features=features, state=actual['state'],
        d_score=scores, physical_actions=physical_actions,
        query_actions=query_actions, rgb_sha256=rgb_hashes,
        geometry=actual['geometry'],
        object_pose=np.stack([row['object_pose'] for row in physics]),
        object_velocity=np.stack([row['object_velocity'] for row in physics]),
        robot_qpos=np.stack([row['robot_qpos'] for row in physics]),
        robot_qvel=np.stack([row['robot_qvel'] for row in physics]),
        task_stage=np.array([row['task_stage'] for row in physics]),
        length=length, limit=int(actual['limit']), success=bool(actual['success']),
        steps=archive['steps'], source_sha256=digest(path),
        encoder_sha256=encoder_hash, discriminator_sha256=d_hash)
    tmp.replace(target)
    report = dict(seed=args.seed, source=str(path), source_sha256=digest(path),
                  run_id=args.run_id, trace=str(target), trace_sha256=digest(target),
                  encoder_sha256=encoder_hash, discriminator_sha256=d_hash,
                  query_feature_max_abs_error=query_error,
                  **audit)
    target.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
