from common import *
import numpy as np
import torch
import train_occupancy as td
from coverage_benchmark.collect_matched_pairs_recoverable import _StepTap

task,stage,index=sys.argv[1:4]
idx=int(index)
folder=OUT/task
spec=SPECS[task]
H=spec['horizon']
torch.set_num_threads(3)
ev,cfg,args=setup(task)
split=read(folder/'scenes.json')
assert digest(folder/'scenes.json')==(folder/'scenes.sha256').read_text().strip()
row=(read(folder/'screened.json')['episodes'] if stage=='collect' else split['evaluation'])[idx]
seed=row['scene_seed']
prompt=row['instruction']
encoder=td.load_encoder(spec['encoder'],'r3m' if task=='click_alarmclock' else 'imagenet',td.DEVICE)
def features(images):
    return td.encode_views(encoder,[list(images[:,i]) for i in range(3)],td.DEVICE)
def unpack(obs):
    return (np.stack([obs['vision'][c]['color'] for c in td.CAMERAS]),
            np.concatenate([obs['state'][c] for c in td.STATE]))
def converted(env,ob):
    return ev.robotwin_obs_to_xpolicylab(ob,task_env=env,instruction=prompt,env_idx=0,frequency=50)
def weights():
    root=folder/'models'
    q=torch.load(root/'q.pt',weights_only=False)
    model=td.ChunkCoverageCritic(q['normalization'],horizon=H)
    model.net[0]=torch.nn.Linear(model.net[0].in_features+1,256)
    model.load_state_dict(q['model'])
    old=torch.load(root/'old_q.pt',weights_only=False)
    old_model=td.ChunkCoverageCritic(old['normalization'],horizon=H)
    old_model.net[0]=torch.nn.Linear(old_model.net[0].in_features+1,256)
    old_model.load_state_dict(old['model'])
    d=torch.load(root/'d.pt',weights_only=False)
    disc=td.mlp(1550)
    disc.load_state_dict(d['model'])
    return model.cuda().eval(),disc.cuda().eval(),d['normalization'],old_model.cuda().eval()
def hashed(*arrays):
    h=hashlib.sha256(prompt.encode())
    for a in arrays:h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
def save_npz(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(path)
def choose(mode,number,ob,obs,rgb,state,steps,limit,rng):
    ident=hashed(rgb,state)
    cache=folder/'candidates'/str(seed)/f'{number}_{ident}.npz'
    reused=cache.exists()
    if reused:
        with np.load(cache) as z:
            chunks=z['chunks'];noise=z['noise'].tolist()
    else:
        chunks=[];noise=[];blocks=[]
        for start in range(0,32,4):
            res=client.call(func_name='get_fixed_candidates',obs=[seed,number,start,4,'sha256'])
            block=np.stack([np.random.Generator(np.random.PCG64([20261127,seed,number,i])).standard_normal(tuple(res['noise_shape']),dtype=np.float32) for i in range(start,start+4)])
            assert hashlib.sha256(block.tobytes()).hexdigest()==res['noise_sha256']
            blocks.append(block)
            noise.append(res['noise_sha256'])
            chunks.extend(ev.absolute_joint_chunk_from_response(ev.normalize_action_chunk(a),ob,'joint') for a in res['actions'])
        noise_file=folder/'noise'/str(seed)/f'{number}.npz'
        if noise_file.exists():
            with np.load(noise_file) as z: assert np.array_equal(z['noise'],np.concatenate(blocks))
        else:save_npz(noise_file,noise=np.concatenate(blocks))
        chunks=np.stack(chunks)
        assert chunks.shape==(32,H,14) and np.isfinite(chunks).all()
        save_npz(cache,chunks=chunks,noise=noise)
    f=features(rgb[None])
    with torch.inference_mode():
        scorer=old_q if mode=='sarsa_max' else q
        scores=td.qscore(scorer,td.tensor(f).expand(32,-1),td.tensor(state).expand(32,-1),td.tensor(chunks),td.tensor([[1-steps/limit]]).expand(32,1)).cpu().numpy()
    assert scores.shape==(32,) and np.isfinite(scores).all()
    pick=int(rng.integers(32) if mode=='random' else scores.argmin() if mode=='min' else scores.argmax())
    return chunks[pick],dict(query=number,steps=steps,obs=ident,noise=noise,candidates=hashlib.sha256(chunks.tobytes()).hexdigest(),cache_hit=reused,index=pick,scores=scores.tolist())
class ExpertReplayFailure(RuntimeError):
    pass

def run(mode, env=None):
    collecting=stage=='collect'
    path=folder/'data'/f'{seed}_{mode}.npz' if collecting else folder/'records'/mode/f'{seed}.json'
    if path.exists():return
    if env is None:
        env=ev.class_decorator(task)
    env.setup_demo(now_ep_num=idx,seed=seed,is_test=True,**args)
    scene=env.scene
    try:
        env.set_instruction(instruction=prompt)
        limit=int(env.step_lim)
        actions=[];query_rgb=[];query_state=[];at=[];decisions=[];geometry=[]
        def positions():
            return np.array([actor.get_pose().p for actor in (env.left_shoe,env.right_shoe,env.shoe_box)])
        rng=np.random.default_rng([42,seed])
        steps=0
        if mode=='expert':
            env.play_once()
            planned=bool(env.plan_success)
            succeeded=bool(env.check_success())
            if not (planned and succeeded):
                raise ExpertReplayFailure(f'seed={seed} plan_success={planned} check_success={succeeded}')
        else:
            ev.prepare_policy_case(client,task,seed,prompt,'joint')
            ev.reset_policy(client)
            if collecting or mode=='native':
                assert client.call(func_name='set_native_seed',obs=20261129+seed)==20261129+seed
            while not ev.is_episode_end(env):
                ob=env.get_obs()
                obs=converted(env,ob)
                rgb,state=unpack(obs)
                query_rgb.append(rgb);query_state.append(state);at.append(steps);geometry.append(positions())
                client.call(func_name='update_obs',obs=obs)
                if collecting or mode=='native':
                    chunk=ev.absolute_joint_chunk_from_response(ev.normalize_action_chunk(client.call(func_name='get_action')),ob,'joint')
                else:
                    chunk,decision=choose(mode,len(at)-1,ob,obs,rgb,state,steps,limit,rng)
                    decisions.append(decision)
                assert chunk.shape==(H,14) and np.isfinite(chunk).all()
                actions.append(chunk)
                for j,a in enumerate(chunk):
                    env.take_action(a,action_type='qpos')
                    steps+=1
                    if ev.is_episode_end(env):break
                    if collecting and j+1<H:
                        client.call(func_name='update_obs',obs=converted(env,env.get_obs()))
            assert steps==env.take_action_cnt and (env.eval_success or steps==limit)
            rgb,state=unpack(converted(env,env.get_obs()))
            query_rgb.append(rgb);query_state.append(state);at.append(steps);geometry.append(positions())
        if mode!='expert':ev.notify_trial_end(client,task,seed,bool(env.eval_success))
        if collecting:
            values=dict(rgb=np.stack(query_rgb),query_features=features(np.stack(query_rgb)),query_state=query_state,steps=at,actions=actions,geometry=geometry,success=bool(env.eval_success),limit=limit,terminated=bool(env.eval_success),truncated=not bool(env.eval_success),policy_seed=20261129+seed,scene_seed=seed)
            save_npz(path,**values)
        else:
            reached=features(np.stack(query_rgb[1:]))
            with torch.inference_mode():
                raw=d(td.state_input(td.tensor(reached),td.tensor(np.stack(query_state[1:])),norm)).sigmoid().flatten().cpu().numpy()
            assert np.isfinite(raw).all()
            values_file=folder/'reached'/mode/f'{seed}.npz'
            save_npz(values_file,features=reached,state=np.stack(query_state[1:]),steps=at[1:],geometry=np.stack(geometry))
            write(path,dict(reached_sha256=digest(values_file),scene_seed=seed,instruction=prompt,
                            initial_observation=hashed(query_rgb[0],query_state[0]),
                            success=bool(env.eval_success),steps=steps,limit=limit,
                            reason='success' if env.eval_success else 'step_limit',
                            decisions=decisions,raw=raw.tolist(),reward=raw.clip(max=5).tolist(),service=service))
            progress(f'{task}/{mode}/{seed}')
    finally:
        env.scene=scene
        ev.safe_close_env(env,clear_cache=True)
service=os.environ['SARSA_SERVICE']
client=ev.build_policy_client(cfg)
try:
    if stage=='eval': q,d,norm,old_q=weights()
    for mode in (('sft',) if stage=='collect' else MODES):run(mode)
    if stage=='eval':
        all_records=[read(folder/'records'/m/f'{seed}.json') for m in MODES]
        assert len({r['initial_observation'] for r in all_records})==1, 'Initial observations differ across modes'
        trio=[read(folder/'records'/m/f'{seed}.json') for m in ('random','sarsa_max','max','min')]
        assert all(r['service']==service and r['instruction']==prompt for r in trio)
        by_query={};by_observation={}
        for r in trio:
            for decision in r['decisions']:
                j=decision['query'];key=(j,decision['obs'])
                assert by_query.setdefault(j,decision['noise'])==decision['noise']
                assert by_observation.setdefault(key,decision['candidates'])==decision['candidates']
        first_observations=[r['decisions'][0]['obs'] for r in trio]
        first_candidates=[r['decisions'][0]['candidates'] for r in trio]
        assert len(set(first_observations))==1 and len(set(first_candidates))==1
        assert first_observations[0]==all_records[0]['initial_observation']
        write(folder/'paired_checks'/f'{seed}.json',dict(service=service,scene_seed=seed,
              initial_observation=first_observations[0],initial_candidates=first_candidates,
              queries=[len(r['decisions']) for r in trio]))

finally:
    ev.close_policy_client(client)
