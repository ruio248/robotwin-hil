"""Select a frozen cup MC Q extremum from 32 fixed-flow SFT candidates."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch


SOURCE_CODE = Path('/hdd/robotwin-hil-worktrees/dagger-audit/experiments/occupancy_cup_20261125')
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
STATE = ('left_arm_joint_state', 'left_ee_joint_state',
         'right_arm_joint_state', 'right_ee_joint_state')


def select_index(scores, mode):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected a finite candidate risk vector')
    if mode == 'max':
        return int(np.argmax(scores))
    if mode == 'min':
        return int(np.argmin(scores))
    raise ValueError(f'Unknown cup MC Q selection mode: {mode}')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--pools', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--mode', choices=('max', 'min'), required=True)
    args, eval_argv = parser.parse_known_args()
    selected = json.loads(args.selected.read_text())
    if (selected['method'] != 'mc' or selected['task'] != 'place_empty_cup'
            or selected['checkpoint_sha256'] != sha256(args.checkpoint)):
        raise ValueError('Cup MC Q selection lock does not match the checkpoint')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if (checkpoint['method'] != 'mc' or checkpoint['task'] != 'place_empty_cup'
            or checkpoint['step'] != selected['step']
            or checkpoint['source_hashes'] != selected['source_hashes']):
        raise ValueError('Cup MC Q checkpoint metadata differs from selection lock')
    sys.path.insert(0, str(SOURCE_CODE))
    from train_occupancy import SPEC, critic, qscore
    from score_outcomes import encode_views, load_encoder
    if sha256(SPEC['encoder']) != selected['source_hashes']['encoder']:
        raise ValueError('Cup image encoder differs from MC training')
    torch.set_num_threads(4)
    model = critic(checkpoint['normalization']).eval()
    model.load_state_dict(checkpoint['model'])
    encoder = load_encoder(SPEC['encoder'], 'imagenet', 'cuda')
    args.pools.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.evaluator.parent))
    spec = importlib.util.spec_from_file_location('eval_fixed100_mc_q', args.evaluator)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from client_server.ws.model_client import WsModelClient
    original_call = WsModelClient.call
    current = {}

    def intercepted_call(client, func_name=None, obs=None, **kwargs):
        if func_name == 'prepare_case':
            current.clear()
            current.update(seed=int(obs['seed']), decision=0)
        elif func_name == 'update_obs':
            current['obs'] = obs
        elif func_name == 'get_action':
            observation = current['obs']
            seed, decision = current['seed'], current['decision']
            actions, noise_hashes = [], []
            for first in range(0, 32, 4):
                response = original_call(client, func_name='get_fixed_candidates',
                                         obs=[seed, decision, first, 4, 'sha256'])
                if len(response['actions']) != 4:
                    raise ValueError('Fixed cup actor returned fewer than four actions')
                actions.extend(response['actions'])
                noise_hashes.append(response['noise_sha256'])
            state = observation['state']
            source = {'joint_action': dict(
                left_arm=state['left_arm_joint_state'],
                left_gripper=float(state['left_ee_joint_state'][0]),
                right_arm=state['right_arm_joint_state'],
                right_gripper=float(state['right_ee_joint_state'][0]))}
            physical = np.stack([module.absolute_joint_chunk_from_response(
                module.normalize_action_chunk(chunk), source, 'joint') for chunk in actions])
            if physical.shape != (32, 10, 14) or not np.isfinite(physical).all():
                raise ValueError('Cup MC Q expected 32 finite H10 joint chunks')
            features = encode_views(encoder, [[observation['vision'][cam]['color']]
                                             for cam in CAMERAS], 'cuda')
            joint = np.concatenate([state[key] for key in STATE])
            if decision >= 50:
                raise ValueError('Cup query index exceeds the 500-step budget')
            with torch.inference_mode():
                scores = qscore(model,
                                torch.as_tensor(features, dtype=torch.float32, device='cuda').expand(32, -1),
                                torch.as_tensor(joint, dtype=torch.float32, device='cuda').expand(32, -1),
                                torch.as_tensor(physical, dtype=torch.float32, device='cuda'),
                                torch.full((32, 1), 1 - 10 * decision / 500, device='cuda')).cpu().numpy()
            if scores.shape != (32,):
                raise ValueError('Cup MC Q did not return one score per candidate')
            chosen = select_index(scores, args.mode)
            filename = args.pools / f'scene_{seed}_query_{decision:03d}.npz'
            action_hash = hashlib.sha256(physical.tobytes()).hexdigest()
            if filename.is_file():
                with np.load(filename) as previous:
                    if (str(previous['candidate_sha256']) != action_hash
                            or int(previous['selected']) != chosen
                            or not np.allclose(previous['scores'], scores, atol=1e-5, rtol=0)):
                        raise RuntimeError(f'Cup MC Q candidate pool changed on retry: {filename}')
            else:
                temporary = filename.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, actions=physical, scores=scores,
                                        selected=chosen, candidate_sha256=action_hash,
                                        noise_sha256=np.asarray(noise_hashes),
                                        scene_seed=seed, query_index=decision,
                                        checkpoint_sha256=selected['checkpoint_sha256'])
                temporary.replace(filename)
            current['decision'] += 1
            return actions[chosen]
        return original_call(client, func_name=func_name, obs=obs, **kwargs)

    WsModelClient.call = intercepted_call
    sys.argv = [str(args.evaluator), *eval_argv]
    from test_render import Sapien_TEST
    Sapien_TEST()
    parsed = module.parse_args()
    if parsed['task_name'] != 'place_empty_cup' or parsed.get('eval_batch'):
        raise ValueError('Cup MC Q wrapper requires single-process cup evaluation')
    module.main(parsed)


if __name__ == '__main__':
    main()
