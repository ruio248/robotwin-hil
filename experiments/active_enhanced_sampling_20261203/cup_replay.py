"""Replay archived cup actions to audit physical motion and terminal state."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


RUNTIME = Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/place_empty_cup_3epoch_20261122/eval_runtime')
STATE = ('left_arm_joint_state', 'left_ee_joint_state',
         'right_arm_joint_state', 'right_ee_joint_state')


def load_actions(episode_dir, episode):
    chunks, starts = [], []
    for query in episode['queries']:
        start = int(query['policy_steps_before_query'])
        count = int(query['executed_actions'])
        with np.load(Path(episode_dir) / query['file']) as archive:
            chunk = np.asarray(archive['absolute_joint_chunk'], dtype=np.float32)
        if chunk.shape != (10, 14) or not 1 <= count <= 10 or not np.isfinite(chunk).all():
            raise ValueError('Invalid archived H10 absolute-joint chunk')
        if start != sum(len(part) for part in chunks):
            raise ValueError('Archived query step boundary is inconsistent')
        chunks.append(chunk[:count])
        starts.append(start)
    actions = np.concatenate(chunks) if chunks else np.empty((0, 14), dtype=np.float32)
    if len(actions) != int(episode['rollout_steps']):
        raise ValueError('Executed actions differ from official rollout length')
    return actions, starts


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(args):
    os.chdir(RUNTIME)
    sys.path[:0] = [str(RUNTIME / 'scripts'), str(RUNTIME), str(RUNTIME / 'XPolicyLab'),
                    '/hdd/robotwin-hil-worktrees/dagger-audit/robotwin_hil/overlay/scripts']
    import eval_fixed100 as ev
    config = dict(task_name='place_empty_cup', task_config='demo_clean',
                  policy_name='Pi_05', protocol='ws', host='127.0.0.1', port=0)
    settings, _ = ev.load_task_args(config)
    settings.update(eval_mode=True, eval_video_log=False, save_data=False,
                    render_freq=0, eval_instruction='seen')
    scenes = json.loads(args.scenes.read_text())['episodes']
    expected = {(int(row['scene_seed']), row['instruction']) for row in scenes}
    args.output.mkdir(parents=True, exist_ok=True)
    replayed = 0
    env = ev.class_decorator('place_empty_cup')
    for batch in sorted(args.mode_root.glob('batch_*/trace/manifest.json')):
        trace = json.loads(batch.read_text())
        if trace['status'] != 'complete' or trace.get('infra_error_episodes'):
            continue
        for episode in trace['episodes']:
            seed = int(episode['scene_seed'])
            if (seed, episode['instruction']) not in expected:
                raise ValueError(f'Scene is outside frozen cup cohort: {seed}')
            target = args.output / f'{seed}.npz'
            audit_path = args.output / f'{seed}.json'
            source_dir = batch.parent / episode['directory']
            source_digest = sha256(source_dir / episode['queries'][0]['file'])
            if audit_path.is_file() and target.is_file():
                prior = json.loads(audit_path.read_text())
                if prior.get('validated') and prior.get('first_query_sha256') == source_digest:
                    continue
            actions, starts = load_actions(source_dir, episode)
            try:
                env.setup_demo(now_ep_num=int(episode['official_episode_index']),
                               seed=seed, is_test=True, **settings)
                env.set_instruction(instruction=episode['instruction'])
                joint, cup, coaster, stages = [], [], [], []
                query_max_error = []
                def capture():
                    left = env.robot.get_left_arm_jointState()
                    right = env.robot.get_right_arm_jointState()
                    joint.append(np.asarray(left + right, dtype=np.float32))
                    cup.append(np.asarray(env.cup.get_pose().p, dtype=np.float32))
                    coaster.append(np.asarray(env.coaster.get_pose().p, dtype=np.float32))
                    stages.append(int(env.current_stage_id))
                for step in range(len(actions) + 1):
                    capture()
                    if step in starts:
                        query = episode['queries'][starts.index(step)]
                        with np.load(source_dir / query['file']) as archive:
                            stored = np.concatenate([archive['state_' + key] for key in STATE])
                        observed = ev.robotwin_obs_to_xpolicylab(
                            env.get_obs(), task_env=env, instruction=episode['instruction'],
                            env_idx=0, frequency=50)
                        current = np.concatenate([observed['state'][key] for key in STATE])
                        query_max_error.append(float(np.max(np.abs(stored - current))))
                    if step < len(actions):
                        env.take_action(actions[step], action_type='qpos')
                terminal = ev.robotwin_obs_to_xpolicylab(
                    env.get_obs(), task_env=env, instruction=episode['instruction'],
                    env_idx=0, frequency=50)
                validated = (int(env.take_action_cnt) == len(actions)
                             and bool(env.eval_success) == bool(episode['success'])
                             and max(query_max_error, default=float('inf')) <= 1e-4)
                audit = dict(scene_seed=seed, validated=bool(validated),
                             first_query_sha256=source_digest,
                             max_query_joint_error=max(query_max_error, default=None),
                             replay_steps=int(env.take_action_cnt),
                             original_steps=int(episode['rollout_steps']),
                             replay_success=bool(env.eval_success),
                             original_success=bool(episode['success']))
                if not validated:
                    raise RuntimeError(f'Cup replay diverged: {audit}')
                arrays = dict(joint=np.stack(joint), cup=np.stack(cup),
                              coaster=np.stack(coaster), stage=np.asarray(stages),
                              terminal_state=np.concatenate([terminal['state'][key] for key in STATE]))
                arrays.update({f'terminal_rgb_{key}': value['color']
                               for key, value in terminal['vision'].items() if 'color' in value})
                temporary = target.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, **arrays)
                temporary.replace(target)
                audit_path.write_text(json.dumps(audit, indent=2) + '\n')
                replayed += 1
                print(json.dumps(dict(seed=seed, validated=True, steps=len(actions))), flush=True)
            finally:
                ev.safe_close_env(env, clear_cache=(replayed % 10 == 0))
    print(json.dumps(dict(new_replays=replayed)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--mode-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parsed = parser.parse_args()
    parsed.scenes = parsed.scenes.resolve()
    parsed.mode_root = parsed.mode_root.resolve()
    parsed.output = parsed.output.resolve()
    run(parsed)
