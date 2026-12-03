"""Instrument the official Shoes evaluator. Each get_action is selected at its live state."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from common import AUDIT, BASE, EVAL, MODES, Q_HASH, TASK, assets, read
from cup_batches import random_selection_index
from cup_q_eval import select_index
from score_outcomes import encode_views, load_encoder

sys.path.insert(0, str(BASE / 'stage_report/expert_support/offline_q_oracle_benchmark/scripts'))
from train_offline_q import Q

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
STATE = ('left_arm_joint_state', 'left_ee_joint_state', 'right_arm_joint_state', 'right_ee_joint_state')

def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)

@torch.inference_mode()
def score(model, features, joint, chunks, steps, limit):
    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device='cuda')
    scores = model(tensor(features).expand(32, -1), tensor(joint).expand(32, -1),
                   tensor(chunks), tensor([[1 - steps / limit]]).expand(32, 1)).cpu().numpy()
    assert scores.shape == (32,) and np.isfinite(scores).all()
    return scores

def load_historical_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert (ck['method'], ck['seed'], ck['step']) == ('mc', 2042, 5000)
    assert (len(ck['train_ids']), len(ck['validation_ids'])) == (90, 10)
    model = Q(ck['normalization']).cuda().eval()
    model.load_state_dict(ck['model'])
    return model, Q_HASH


class Recorder:
    def __init__(self, folder, mode, ev, model_loader=load_historical_model, initial_pool=None):
        self.folder, self.mode, self.ev = folder, mode, ev
        self.seeds = {row['scene_seed'] for row in read(folder / 'scenes.json')['episodes']}
        path, _, spec = assets()
        self.encoder = load_encoder(spec['encoder'], 'imagenet', 'cuda')
        self.model = None
        if mode in ('max', 'min'):
            self.model, self.checkpoint_hash = model_loader(path)
        self.initial_pool = initial_pool

    def begin(self, seed):
        self.seed = seed
        self.features, self.state, self.joints, self.poses, self.opened = [], [], [], [], []
        self.initial_hash = None
        self.images = [[] for _ in CAMERAS]

    def capture_physics(self):
        env = self.env
        self.joints.append(np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState()).copy())
        poses = [actor.get_pose() for actor in (env.left_shoe, env.right_shoe, env.shoe_box)]
        self.poses.append(np.stack([np.r_[pose.p, pose.q] for pose in poses]))
        self.opened.append([env.is_left_gripper_open(), env.is_right_gripper_open()])

    def attach(self, env):
        self.env = env
        original = env.take_action

        def take_action(*args, **kwargs):
            if not self.joints:
                self.capture_physics()
            result = original(*args, **kwargs)
            self.capture_physics()
            if self.ev.is_episode_end(env):
                terminal = self.ev.robotwin_obs_to_xpolicylab(env.get_obs(), task_env=env,
                    instruction=env.get_instruction(), env_idx=0, frequency=50)
                self.encode(terminal)
                save(self.folder / 'reached' / f'{self.seed}.npz',
                     features=encode_views(self.encoder, self.images, 'cuda'), state=self.state, joint=self.joints, pose=self.poses,
                     grippers_open=self.opened, initial_observation=self.initial_hash,
                     success=bool(env.eval_success), steps=int(env.take_action_cnt),
                     limit=int(env.step_lim), shoe_id=int(env.shoe_id))
            return result
        env.take_action = take_action
        return env

    def encode(self, obs):
        images = [obs['vision'][cam]['color'] for cam in CAMERAS]
        for history, image in zip(self.images, images):
            history.append(np.asarray(image).copy())
        joint = np.concatenate([obs['state'][key] for key in STATE])
        if not self.features:
            h = hashlib.sha256()
            for array in [*images, joint]:
                h.update(np.ascontiguousarray(array).tobytes())
            self.initial_hash = h.hexdigest()
        feat = encode_views(self.encoder, [[im] for im in images], 'cuda')[0]
        assert feat.shape == (1536,) and joint.shape == (14,) and np.isfinite(feat).all()
        self.features.append(feat)
        self.state.append(joint)
        return feat, joint

    def get_action(self, client, call):
        index = len(self.features)
        assert int(self.env.take_action_cnt) == 10 * index and self.env.step_lim == 600
        feat, joint = self.encode(self.obs)
        if self.mode == 'native':
            return call(client, func_name='get_action')
        actions, noise = [], []
        for first in range(0, 32, 4):
            block = call(client, func_name='get_fixed_candidates', obs=[self.seed, index, first, 4, 'sha256'])
            assert len(block['actions']) == 4
            actions.extend(block['actions'])
            noise.append(block['noise_sha256'])
        source = {'joint_action': dict(left_arm=joint[:6], left_gripper=joint[6],
                                        right_arm=joint[7:13], right_gripper=joint[13])}
        chunks = np.stack([self.ev.absolute_joint_chunk_from_response(
            self.ev.normalize_action_chunk(a), source, 'joint') for a in actions])
        assert chunks.shape == (32, 10, 14) and np.isfinite(chunks).all()
        extra = {}
        if index == 0 and self.initial_pool is not None:
            original = self.initial_pool(self.seed, self.initial_hash, noise)
            extra['first_live_pool_max_abs_error'] = float(np.max(np.abs(original - chunks)))
            extra['first_live_pool_sha256'] = hashlib.sha256(chunks.tobytes()).hexdigest()
            chunks = original
            actions = chunks.tolist()
        if self.model is None:
            pick = random_selection_index(self.seed, index)
        else:
            scores = score(self.model, feat, joint, chunks, self.env.take_action_cnt, self.env.step_lim)
            pick = select_index(scores, self.mode)
            extra.update(scores=scores, checkpoint_sha256=self.checkpoint_hash)
        save(self.folder / 'pools' / f'scene_{self.seed}_query_{index:03d}.npz',
             scene_seed=self.seed, query_index=index, actions=chunks, selected=pick,
             candidate_sha256=hashlib.sha256(chunks.tobytes()).hexdigest(), noise_sha256=noise, **extra)
        return actions[pick]

def main(model_loader=load_historical_model, initial_pool=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    args, argv = parser.parse_known_args()
    sys.path[:0] = list(map(str, (EVAL / 'scripts', EVAL, EVAL / 'XPolicyLab', AUDIT / 'robotwin_hil/overlay/scripts')))
    import eval_fixed100 as ev
    from client_server.ws.model_client import WsModelClient
    torch.set_num_threads(3)
    recorder = Recorder(args.folder, args.mode, ev, model_loader, initial_pool)
    create = ev.class_decorator
    ev.class_decorator = lambda task: recorder.attach(create(task))
    call = WsModelClient.call
    def intercept(client, func_name=None, obs=None, **kwargs):
        if func_name == 'prepare_case':
            assert int(obs['seed']) in recorder.seeds
            recorder.begin(int(obs['seed']))
        elif func_name == 'reset' and args.mode == 'native':
            result = call(client, func_name=func_name, obs=obs, **kwargs)
            seed = 20261129 + recorder.seed
            assert call(client, func_name='set_native_seed', obs=seed) == seed
            return result
        elif func_name == 'update_obs':
            recorder.obs = obs
        elif func_name == 'get_action':
            return recorder.get_action(client, call)
        return call(client, func_name=func_name, obs=obs, **kwargs)
    WsModelClient.call = intercept
    sys.argv = [str(EVAL / 'scripts/eval_fixed100.py'), *argv]
    opts = ev.parse_args()
    assert opts['task_name'] == TASK and not opts['eval_batch']
    ev.main(opts)

if __name__ == '__main__':
    main()
