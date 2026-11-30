"""Replay one predeclared anchor and run specified K32 candidate continuations."""
from config import *
from physics_audit import snapshot, verify
import torch
import train_occupancy as td
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)
def trace(label):
    if os.environ.get('ORACLE_DIAG_STAGES') == '1':
        print(f'[BRANCH-STAGE] {label}', flush=True)

seed, query_index, stream, *candidates = map(int, sys.argv[1:])
if Path(os.environ.get('ORACLE_RECORD_ROOT',str(OUT))).resolve() == OUT.resolve():
    assert os.environ.get('ORACLE_QUERY_ONLY_UPDATES') == '1'
    assert os.environ.get('ORACLE_QUERY_ONLY_OBSERVATIONS') == '1'
entry = next(row for row in plan if row['scene_seed'] == seed)
assert query_index == entry['query_index'] and stream in streams
ev, cfg, args = setup(task)
trace('task setup')
screened = read(source/'screened.json')['episodes']
scene = next(row for row in screened if row['scene_seed'] == seed)
assert entry['official_episode_index'] == screened.index(scene)
prompt = scene['instruction']
with np.load(source/'data'/f'{seed}_sft.npz') as z:
    assert query_index < len(z['actions'])
    prefix = z['actions'][:query_index].copy()
    archived_rgb = z['rgb'][query_index].copy()
    archived_state = z['query_state'][query_index].copy()
    archived_hash = str(z['history_hash'][query_index])
    expected = {key:z[key][query_index].copy() for key in
                ('object_pose','object_velocity','robot_qpos','robot_qvel',
                 'task_step','task_stage','step_limit')}
assert int(expected['task_step']) == 10*query_index

torch.set_num_threads(3)
encoder = td.load_encoder(SPECS[task]['encoder'], 'imagenet', 'cuda')
def features(images):
    blocks=[]
    for start in range(0,len(images),8):
        part=images[start:start+8]
        blocks.append(td.encode_views(encoder,[list(part[:,i]) for i in range(3)],'cuda'))
    return np.concatenate(blocks,axis=0)
payload = torch.load(previous/'models'/'d.pt', map_location='cpu', weights_only=False)
d = td.mlp(1550).cuda().eval()
d.load_state_dict(payload['model'])
d.requires_grad_(False)
trace('discriminator loaded')
client = ev.build_policy_client(cfg)
trace('policy client built')

def observe(env):
    ob = env.get_obs()
    obs = ev.robotwin_obs_to_xpolicylab(ob, task_env=env,
                                        instruction=prompt, env_idx=0, frequency=50)
    rgb = np.stack([obs['vision'][key]['color'] for key in td.CAMERAS])
    state = np.concatenate([obs['state'][key] for key in td.STATE])
    return ob, obs, rgb, state

def joint(action, ob):
    return ev.absolute_joint_chunk_from_response(ev.normalize_action_chunk(action), ob, 'joint')

def run(candidate):
    result = record(seed,stream,candidate)
    if result.exists():
        return
    multiplex = os.environ.get('ORACLE_MULTIPLEX') == '1'
    branch_key = f'{seed}/{query_index}/{stream}/{candidate}/{os.getpid()}'
    stream_started = False
    env = ev.class_decorator(task)
    trace('environment object built')
    env.setup_demo(now_ep_num=entry['official_episode_index'], seed=seed, is_test=True, **args)
    trace('environment setup_demo finished')
    try:
        env.set_instruction(instruction=prompt)
        trace('instruction set')
        ev.prepare_policy_case(client,task,seed,prompt,'joint')
        trace('prepare policy case finished')
        ev.reset_policy(client)
        trace('policy reset finished')
        history = hashlib.sha256(prompt.encode())
        reached_rgb, reached_state = [], []
        capture_actions = (os.environ.get('ORACLE_SAVE_ACTIONS') == '1' or
                           (seed, stream, candidate) == (430004, 701001, 0))
        validation_actions = [] if capture_actions else None
        first_post_candidate = None
        fixed_noise_repeat_gap = None
        native_seed_repeat_gap = None
        anchor_pool_repeat_gap = None
        audit = None
        for t in range(env.step_lim):
            if t == 0: trace('physics loop entered')
            observe_step = (t <= 10*query_index or t % 10 == 0 or
                            os.environ.get('ORACLE_QUERY_ONLY_OBSERVATIONS') != '1')
            ob, obs, rgb, state = observe(env) if observe_step else (None,None,None,None)
            if t == 0: trace('first observation ready')
            if capture_actions and t == 10*(query_index+1):
                physical=snapshot(env)
                first_post_candidate=dict(
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    robot_state=np.asarray(state).tolist(),
                    physics={key:value.tolist() if isinstance(value,np.ndarray) else value
                             for key,value in physical.items()})
            if t <= 10*query_index:
                history.update(rgb.tobytes());history.update(state.tobytes())
            if observe_step and (t % 10 == 0 or os.environ.get('ORACLE_QUERY_ONLY_UPDATES') != '1'):
                client.call(func_name='update_obs',obs=obs)
            if t % 10 == 0:
                if t < 10*query_index:
                    action = prefix[t//10]
                elif t == 10*query_index:
                    if not np.array_equal(rgb,archived_rgb) or not np.array_equal(state,archived_state):
                        raise AssertionError('archived anchor observation mismatch')
                    if history.hexdigest() != archived_hash:
                        raise AssertionError('observation history mismatch')
                    audit = verify(snapshot(env),expected)
                    pool = OUT/str(seed)/'pool.npz'
                    if not pool.exists():
                        chunks = []
                        for first in range(0,32,4):
                            block = client.call(
                                func_name=('oracle_fixed_candidates_at_obs' if multiplex else 'get_fixed_candidates'),
                                obs=[obs,[seed,query_index,first,4]] if multiplex else [seed,query_index,first,4])
                            chunks.extend(joint(a,ob) for a in block)
                        chunks = np.stack(chunks)
                        assert chunks.shape == (32,10,14) and np.isfinite(chunks).all()
                        pool.parent.mkdir(parents=True,exist_ok=True)
                        tmp = pool.with_suffix('.tmp.npz')
                        np.savez_compressed(tmp,chunks=chunks,anchor_rgb=rgb,anchor_state=state,
                                            prefix_hash=history.hexdigest(),
                                            **{key:np.asarray(value) for key,value in expected.items()})
                        tmp.replace(pool)
                    with np.load(pool) as z:
                        assert np.array_equal(z['anchor_rgb'],rgb)
                        assert np.array_equal(z['anchor_state'],state)
                        assert str(z['prefix_hash']) == history.hexdigest()
                        assert len(z['chunks']) == 32
                        action = z['chunks'][candidate]
                        if os.environ.get('ORACLE_VALIDATE_POOL') == '1':
                            regenerated=np.stack([joint(a,ob) for a in client.call(
                                func_name=('oracle_fixed_candidates_at_obs' if multiplex else 'get_fixed_candidates'),
                                obs=[obs,[seed,query_index,0,2]] if multiplex else [seed,query_index,0,2])])
                            anchor_pool_repeat_gap=float(np.max(np.abs(regenerated-z['chunks'][:2])))
                    if client.call(func_name=('oracle_start_stream' if multiplex else 'set_native_seed'),
                                   obs=[branch_key,stream] if multiplex else stream) != stream:
                        raise AssertionError('native continuation seed mismatch')
                    stream_started = multiplex
                else:
                    reached_rgb.append(rgb); reached_state.append(state)
                    if (t == 10*(query_index+1) and
                            os.environ.get('ORACLE_REPEAT_FIXED_DIAG') == '1'):
                        request=[seed,query_index,0,2]
                        first=np.stack([joint(a,ob) for a in client.call(func_name='get_fixed_candidates',obs=request)])
                        second=np.stack([joint(a,ob) for a in client.call(func_name='get_fixed_candidates',obs=request)])
                        fixed_noise_repeat_gap=float(np.max(np.abs(first-second)))
                    if (t == 10*(query_index+1) and
                            os.environ.get('ORACLE_NATIVE_REPEAT_DIAG') == '1'):
                        client.call(func_name='set_native_seed',obs=stream)
                        first_native=joint(client.call(func_name='get_action'),ob)
                        client.call(func_name='set_native_seed',obs=stream)
                        second_native=joint(client.call(func_name='get_action'),ob)
                        native_seed_repeat_gap=float(np.max(np.abs(first_native-second_native)))
                        client.call(func_name='set_native_seed',obs=stream)
                    action = joint(client.call(func_name=('oracle_native_action_at_obs' if multiplex else 'get_action'),
                                               obs=[obs,branch_key] if multiplex else None),ob)
                if validation_actions is not None:
                    validation_actions.append(np.asarray(action,dtype=np.float32).tolist())
            env.take_action(action[t%10],action_type='qpos')
            if ev.is_episode_end(env):
                break
        assert audit is not None and (env.eval_success or env.take_action_cnt == env.step_lim)
        _,_,rgb,state = observe(env)
        reached_rgb.append(rgb); reached_state.append(state)
        with torch.inference_mode():
            x = td.state_input(td.tensor(features(np.stack(reached_rgb))),
                               td.tensor(np.stack(reached_state)),payload['normalization'])
            rewards = d(x).flatten().sigmoid().cpu().numpy()
        assert len(rewards) == (t+1-10*query_index+9)//10
        value = float(rewards @ (.9**np.arange(len(rewards))))
        ev.notify_trial_end(client,task,seed,bool(env.eval_success))
        result_payload=dict(scene_seed=seed,anchor_query=query_index,planned_phase=entry['planned_phase'],
                          split=entry['split'],candidate=candidate,continuation_seed=stream,
                          prefix_hash=history.hexdigest(),restoration=audit,
                          remaining_step_budget=int(expected['step_limit'])-10*query_index,
                          success=bool(env.eval_success),failure=int(not env.eval_success),
                          final_step=t+1,rewards=rewards.tolist(),discounted_return=value)
        if validation_actions is not None:
            result_payload['query_actions']=validation_actions
            result_payload['first_post_candidate']=first_post_candidate
        if fixed_noise_repeat_gap is not None:
            result_payload['fixed_noise_repeat_gap']=fixed_noise_repeat_gap
        if native_seed_repeat_gap is not None:
            result_payload['native_seed_repeat_gap']=native_seed_repeat_gap
        if anchor_pool_repeat_gap is not None:
            result_payload['anchor_pool_repeat_gap']=anchor_pool_repeat_gap
        write(result,result_payload)
    finally:
        if stream_started:
            client.call(func_name='oracle_end_stream',obs=branch_key)
        ev.safe_close_env(env,clear_cache=True)

try:
    for candidate in candidates:
        run(candidate)
finally:
    ev.close_policy_client(client)
