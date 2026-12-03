"""Scene screening and H50 actor / executed-prefix-10 rollouts."""
import argparse
import hashlib
import random
import time
import numpy as np
import torch
from torchvision.models import resnet18
from settings import *
from train_offline_q import Q, mlp
from encode_matched_pairs_r3m import image_tensor

CAMERAS = ('cam_head','cam_left_wrist','cam_right_wrist')
STATE = ('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')

def screen(ev, cohort, first, count):
    cfg = config(ev)
    for seed in range(first, first+count):
        path = ROOT/'screen'/cohort/f'{seed}.json'
        if path.exists():
            continue
        env = ev.class_decorator(TASK)
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
            assert env.step_lim == 400
            arm = 'left' if env.alarm.get_pose().p[0]<0 else 'right'
            ident = int(env.alarmclock_id)
            random.seed(seed)
            np.random.seed(seed)
            info = {'info':{'{A}':f'046_alarm-clock/base{ident}','{a}':arm}}
            prompt = str(ev.build_instruction(cfg,info,'seen',100))
            if not prompt or prompt==TASK or '{' in prompt or '/base' in prompt:
                raise ValueError(f'invalid instruction {prompt}')
            row = dict(seed=seed, stable=True, instruction=prompt, arm=arm, model_id=ident)
        except ev.UnStableError as exc:
            row = dict(seed=seed,stable=False,reason=str(exc))
        finally:
            ev.safe_close_env(env,clear_cache=True)
        write(path,row)

class Scorer:
    def __init__(self, formal):
        self.encoder = resnet18(weights=None)
        self.encoder.fc = torch.nn.Identity()
        state = torch.load(ENC,map_location='cpu',weights_only=True)
        self.encoder.load_state_dict({k:v for k,v in state.items() if not k.startswith('fc.')})
        self.encoder.cuda().eval()
        self.q = self.d = None
        if formal:
            lock = read(ROOT/'frozen_models.json')
            if sha(QFILE)!=lock['q_sha256'] or sha(ROOT/'models/d.pt')!=lock['d_sha256']:
                raise ValueError('model hash mismatch')
            payload = torch.load(QFILE,map_location='cpu',weights_only=False)
            assert (payload['method'],payload['seed'],payload['step'])==('mc',2042,5000)
            self.q = Q(payload['normalization']).cuda().eval()
            self.q.load_state_dict(payload['model'])
            d = torch.load(ROOT/'models/d.pt',map_location='cpu',weights_only=False)
            self.d = mlp(1550).cuda().eval()
            self.d.load_state_dict(d['model'])
            self.mu = d['normalization']['state_mean'].cuda()
            self.scale = d['normalization']['state_scale'].cuda()

    @torch.inference_mode()
    def encode(self,images):
        pixels = torch.stack([image_tensor(im) for im in images]).cuda()
        features = self.encoder(pixels).reshape(1,1536)
        return features

    @torch.inference_mode()
    def score(self,feat,joint,chunks,step):
        num = len(chunks)
        t = lambda a: torch.as_tensor(a,dtype=torch.float32,device='cuda')
        scores = self.q(feat.expand(num,-1), t(joint).expand(num,-1), t(chunks),
                        t([[1-step/400]]).expand(num,1)).cpu().numpy()
        if scores.shape!=(num,) or not np.isfinite(scores).all():
            raise ValueError('invalid Q scores')
        return scores

    @torch.inference_mode()
    def rewards(self,features,states):
        f = torch.as_tensor(np.stack(features[1:]),device='cuda')
        s = torch.as_tensor(np.stack(states[1:]),device='cuda',dtype=torch.float32)
        return self.d(torch.cat((f,(s-self.mu)/self.scale),1)).flatten().sigmoid().cpu().numpy()

def geom(env,arm):
    button = np.asarray(env.alarm.get_contact_point(0)[:3])
    wrist = getattr(env.robot,arm+'_ee').global_pose.p
    contacts = env.get_gripper_actor_contact_position('046_alarm-clock')
    near_contact = any(np.all(np.abs(np.asarray(p)-button)<.03) for p in contacts)
    closed = bool(env.check_arm_function())
    return [float(np.linalg.norm(wrist-button)),bool(contacts),near_contact,closed]

def run_one(ev,client,model,cohort,mode,row):
    seed = row['seed']
    folder = ROOT/cohort/mode/str(seed)
    marker = folder/'episode.json'
    if marker.exists():
        assert read(marker)['trajectory_sha256']==sha(folder/'trajectory.npz')
        return
    folder.mkdir(parents=True,exist_ok=True)
    cfg = config(ev)
    env = ev.class_decorator(TASK)
    started = time.monotonic()
    try:
        env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**cfg)
        arm = 'left' if env.alarm.get_pose().p[0]<0 else 'right'
        assert int(env.alarmclock_id)==row['model_id'] and arm==row['arm'] and env.step_lim==400
        prompt = row['instruction']
        env.set_instruction(instruction=prompt)
        ev.prepare_policy_case(client,TASK,seed,prompt,'joint')
        ev.reset_policy(client)
        if mode=='native':
            assert client.call(func_name='set_native_seed',obs=20261129+seed)==20261129+seed
        steps,chosen,pools,logits,records,features,states,motion,geometry = [],[],[],[],[],[],[],[],[]
        obs = env.get_obs()
        def unpack(obs):
            return ev.robotwin_obs_to_xpolicylab(obs,task_env=env,instruction=prompt,env_idx=0,frequency=50)
        def record_obs(x):
            images = [np.asarray(x['vision'][c]['color']) for c in CAMERAS]
            if not all(a.dtype==np.uint8 and a.ndim==3 and a.shape[-1]==3 and a.std()>2 for a in images):
                raise ValueError('invalid camera image')
            state = np.concatenate([x['state'][k] for k in STATE]).astype(np.float32)
            assert state.shape==(14,) and np.isfinite(state).all()
            feat = model.encode(images)
            h = hashlib.sha256()
            for a in [*images,state]:
                h.update(np.ascontiguousarray(a).tobytes())
            features.append(feat[0].cpu().numpy())
            states.append(state)
            steps.append(int(env.take_action_cnt))
            return state,feat,h.hexdigest()
        def pose():
            return np.array(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState())
        motion.append(pose())
        geometry.append(geom(env,arm))
        while not ev.is_episode_end(env):
            index = len(records)
            assert env.take_action_cnt==10*index
            x = unpack(obs)
            joint,feat,obs_hash = record_obs(x)
            client.call(func_name='update_obs',obs=x)
            noise=[]
            if mode=='native':
                raw = [client.call(func_name='get_action')]
            else:
                raw=[]
                for i in range(0,32,4):
                    block = client.call(func_name='get_fixed_candidates',obs=[seed,index,i,4,'sha256'])
                    assert len(block['actions'])==4
                    raw.extend(block['actions'])
                    noise.append(block['noise_sha256'])
            chunks=[]
            for response in raw:
                full = ev.normalize_action_chunk(response)
                assert len(full)==50, f'actor emitted {len(full)} steps'
                chunks.append(ev.absolute_joint_chunk_from_response(full[:10],obs,'joint'))
            chunks=np.stack(chunks).astype(np.float32)
            assert chunks.shape==(len(raw),10,14) and np.isfinite(chunks).all()
            if model.q is not None:
                scores=model.score(feat,joint,chunks,steps[-1])
                logits.append(scores)
            if mode=='random':
                pick=int(np.random.default_rng([20261203,seed,index]).integers(32))
            elif mode in ('max','min'):
                pick=int(scores.argmax() if mode=='max' else scores.argmin())
            else:
                pick=0
            if len(chunks)>1:
                pools.append(chunks)
            chosen.append(chunks[pick])
            records.append(dict(query=index,start=steps[-1],pick=pick,obs=obs_hash,
                                pool_hash=hashlib.sha256(chunks.tobytes()).hexdigest(),noise=noise))
            for j,action in enumerate(chunks[pick]):
                env.take_action(action,action_type='qpos')
                motion.append(pose())
                geometry.append(geom(env,arm))
                if ev.is_episode_end(env):
                    break
                obs=env.get_obs()
                if j<9:
                    client.call(func_name='update_obs',obs=unpack(obs))
        record_obs(unpack(env.get_obs()))
        n=len(chosen)
        success=bool(env.eval_success)
        assert n>0 and (success or steps[-1]==400) and 0<steps[-1]-steps[-2]<=10
        assert steps[:-1]==list(range(0,10*n,10)) and len(motion)==steps[-1]+1
        ev.notify_trial_end(client,TASK,seed,success)
        arrays=dict(query_features=np.stack(features),query_state=np.stack(states),steps=steps,
                    actions=np.stack(chosen),success=success,limit=400,joint=motion,geometry=geometry)
        if pools:
            arrays['pools']=np.stack(pools)
        meta=dict(task=TASK,cohort=cohort,mode=mode,host=socket.gethostname(),backend=BACKEND,
                  scene=row,success=success,steps=steps[-1],queries=n,decisions=records)
        if model.d is not None:
            rewards=model.rewards(features,states)
            assert np.isfinite(rewards).all() and len(rewards)==n
            arrays.update(rewards=rewards,scores=np.stack(logits))
            meta['discounted_return']=float(rewards.astype(float)@(.9**np.arange(n)))
        g=np.asarray(geometry)
        joints=np.asarray(motion)[:,[0,1,2,3,4,5,7,8,9,10,11,12]]
        meta.update(min_wrist_button_distance_m=float(g[:,0].min()),any_clock_contact=bool(g[:,1].any()),
                    any_button_zone_contact=bool(g[:,2].any()),low_motion_fraction=float(
                        (np.sqrt(np.mean(np.diff(joints,axis=0)**2,axis=1))<.01).mean()))
        meta['outcome']='success' if success else ('no_clock_contact' if not g[:,1].any() else
            'contact_outside_button' if not g[:,2].any() else 'button_zone_contact_without_success')
        tmp=folder/'trajectory.tmp.npz'
        np.savez_compressed(tmp,**arrays)
        tmp.replace(folder/'trajectory.npz')
        meta.update(trajectory_sha256=sha(folder/'trajectory.npz'),seconds=time.monotonic()-started)
        write(marker,meta)
        print('committed',cohort,mode,seed,success,n,flush=True)
    finally:
        ev.safe_close_env(env,clear_cache=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('screen','run'))
    p.add_argument('cohort',choices=(*START,'smoke'))
    p.add_argument('mode',choices=MODES)
    p.add_argument('items',type=int,nargs='+')
    args=p.parse_args()
    torch.set_num_threads(3)
    ev=sim()
    if args.phase=='screen':
        screen(ev,args.cohort,*args.items)
    else:
        client=ev.build_policy_client(dict(protocol='ws',host='127.0.0.1',port=PORT,xpolicylab_root=str(ACTOR/'XPolicyLab')))
        try:
            model=Scorer(args.cohort!='development')
            rows={r['seed']:r for r in read(ROOT/'scenes.json')['development' if args.cohort=='smoke' else args.cohort]}
            for seed in args.items:
                run_one(ev,client,model,args.cohort,args.mode,rows[seed])
        finally:
            ev.close_policy_client(client)
