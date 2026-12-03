"""Score actual reached cup states with the frozen MC-training discriminator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .cup_metrics import attach_physics, load_mode


SUPPORT = Path('/hdd/robotwin-hil-worktrees/dagger-audit/experiments/support_three_tasks_20261123')
SOURCE_CODE = Path('/hdd/robotwin-hil-worktrees/dagger-audit/experiments/occupancy_cup_20261125')
STATE = ('left_arm_joint_state', 'left_ee_joint_state',
         'right_arm_joint_state', 'right_ee_joint_state')
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_query_states(episode, batch_root, replay_root):
    seed = int(episode['scene_seed'])
    folder = batch_root / 'trace' / episode['directory']
    images = {camera: [] for camera in CAMERAS}
    states = []
    for query in episode['queries']:
        with np.load(folder / query['file']) as source:
            states.append(np.concatenate([source['state_' + key] for key in STATE]))
            for camera in CAMERAS:
                images[camera].append(source['rgb_' + camera])
    with np.load(replay_root / f'{seed}.npz') as replay:
        states.append(np.asarray(replay['terminal_state']))
        for camera in CAMERAS:
            images[camera].append(np.asarray(replay['terminal_rgb_' + camera]))
    state = np.asarray(states, dtype=np.float32)
    if state.shape != (len(episode['queries']) + 1, 14) or not np.isfinite(state).all():
        raise ValueError(f'Cup D reward state sequence invalid: {seed}')
    return [images[camera] for camera in CAMERAS], state


def score_episode(encoder, discriminator, normalization, episode,
                  batch_root, replay_root, device):
    sys.path.insert(0, str(SUPPORT))
    from score_outcomes import encode_views
    images, state = load_query_states(episode, batch_root, replay_root)
    features = encode_views(encoder, images, device)
    if features.shape != (len(state), 1536):
        raise ValueError('Cup frozen encoder output shape changed')
    state = torch.as_tensor(state, device=device)
    feat = torch.as_tensor(features, device=device)
    state_mean = torch.as_tensor(normalization['state_mean'], device=device)
    state_scale = torch.as_tensor(normalization['state_scale'], device=device)
    with torch.inference_mode():
        logits = discriminator(torch.cat((feat, (state - state_mean) / state_scale), dim=1)).flatten()
        raw = F.softplus(-logits)[1:].cpu().numpy().astype(float)
    clipped = np.minimum(raw, 5.)
    if len(clipped) != len(episode['queries']) or not np.isfinite(clipped).all():
        raise ValueError('Cup D rewards do not align with executed queries')
    discount = np.power(.9, np.arange(len(clipped)))
    return dict(scene_seed=int(episode['scene_seed']), success=bool(episode['success']),
                queries=len(clipped), raw_rewards=raw.tolist(), rewards=clipped.tolist(),
                cumulative_reward=float(clipped.sum()),
                mean_reward=float(clipped.mean()),
                discounted_cumulative_reward=float(np.dot(discount, clipped)),
                cap_fraction=float(np.mean(raw >= 5.)))


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    training = json.loads(args.training_record.read_text())
    selected = training['selected']
    d_path = Path(training['frozen_discriminator'])
    if sha256(d_path) != selected['source_hashes']['discriminator']:
        raise ValueError('Cup frozen D differs from selected MC Q training')
    if sha256(args.scenes) != selected['source_hashes']['formal_scenes']:
        raise ValueError('Cup reward scene manifest differs from MC Q selection lock')
    sys.path.insert(0, str(SOURCE_CODE))
    from train_occupancy import SPEC, mlp
    sys.path.insert(0, str(SUPPORT))
    from score_outcomes import load_encoder
    if sha256(SPEC['encoder']) != selected['source_hashes']['encoder']:
        raise ValueError('Cup frozen encoder differs from selected MC Q training')
    encoder = load_encoder(SPEC['encoder'], 'imagenet', device)
    payload = torch.load(d_path, map_location='cpu', weights_only=False)
    discriminator = mlp(1550).to(device).eval()
    discriminator.load_state_dict(payload['model'])
    discriminator.requires_grad_(False)
    scenes = json.loads(args.scenes.read_text())['episodes']
    rows = attach_physics(load_mode(args.formal_root, scenes), args.replay_root)
    details = []
    index = 0
    for batch_number in range(10):
        batch_root = args.formal_root / f'batch_{batch_number:02d}'
        manifest = json.loads((batch_root / 'trace/manifest.json').read_text())
        for episode in manifest['episodes']:
            if int(episode['scene_seed']) != rows[index]['scene_seed']:
                raise ValueError('Cup reward episode order differs from validated formal cohort')
            details.append(score_episode(encoder, discriminator, payload['normalization'],
                                         episode, batch_root, args.replay_root, device))
            index += 1
    if index != 100:
        raise ValueError('Cup reward analysis requires exactly 100 validated episodes')
    all_rewards = [reward for row in details for reward in row['rewards']]
    report = dict(task='place_empty_cup', episodes=100,
                  scene_manifest_sha256=sha256(args.scenes),
                  discriminator_sha256=sha256(d_path),
                  encoder_sha256=sha256(SPEC['encoder']),
                  reward='min(softplus(-D(s_next)), 5)', gamma=.9,
                  total_queries=sum(row['queries'] for row in details),
                  mean_episode_cumulative_reward=float(np.mean([row['cumulative_reward'] for row in details])),
                  mean_episode_discounted_cumulative_reward=float(np.mean([row['discounted_cumulative_reward'] for row in details])),
                  mean_reward_per_query=float(np.mean(all_rewards)),
                  mean_episode_mean_reward=float(np.mean([row['mean_reward'] for row in details])),
                  mean_cap_fraction=float(np.mean([row['cap_fraction'] for row in details])),
                  scene_results=details)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps({key: report[key] for key in ('episodes', 'total_queries',
                                                   'mean_episode_cumulative_reward')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--formal-root', type=Path, required=True)
    parser.add_argument('--replay-root', type=Path, required=True)
    parser.add_argument('--training-record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for name in ('scenes', 'formal_root', 'replay_root', 'training_record', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
