"""Intercept official cup evaluation to sample one fixed K32 SFT candidate."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from cup_batches import random_selection_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--pools', type=Path, required=True)
    args, eval_argv = parser.parse_known_args()
    args.pools.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.evaluator.parent))
    spec = importlib.util.spec_from_file_location('eval_fixed100_random', args.evaluator)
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
                    raise ValueError('Fixed candidate server returned fewer than four actions')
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
                raise ValueError(f'Expected finite K32 H10 joint actions, got {physical.shape}')
            selected = random_selection_index(seed, decision)
            filename = args.pools / f'scene_{seed}_query_{decision:03d}.npz'
            digest = hashlib.sha256(physical.tobytes()).hexdigest()
            if filename.is_file():
                with np.load(filename) as previous:
                    if (str(previous['candidate_sha256']) != digest or
                            int(previous['selected']) != selected):
                        raise RuntimeError(f'Candidate pool changed on retry: {filename}')
            else:
                temporary = filename.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, actions=physical, selected=selected,
                                        candidate_sha256=digest, noise_sha256=np.asarray(noise_hashes),
                                        scene_seed=seed, query_index=decision)
                temporary.replace(filename)
            current['decision'] += 1
            return actions[selected]
        return original_call(client, func_name=func_name, obs=obs, **kwargs)

    WsModelClient.call = intercepted_call
    sys.argv = [str(args.evaluator), *eval_argv]
    from test_render import Sapien_TEST
    Sapien_TEST()
    parsed = module.parse_args()
    if parsed['task_name'] != 'place_empty_cup' or parsed.get('eval_batch'):
        raise ValueError('Random cup wrapper requires single-process cup evaluation')
    module.main(parsed)


if __name__ == '__main__':
    main()
