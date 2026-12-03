"""Run one or more frozen scenes through the official H10 per-physical-step evaluation loop."""
import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18
from settings import *
from selection import select

CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')
STATE=('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')

class Scores:
    def __init__(self):
        sys.path.insert(0,str(PRIOR/'parity'))
        from encode_matched_pairs_r3m import image_tensor
        from experiments.active_enhanced_sampling_20261203.failure_models import FailureQ, mlp
        self.transform=image_tensor
        self.encoder=resnet18(weights=None)
        self.encoder.fc=torch.nn.Identity()
        weights=torch.load(ENCODER,map_location='cpu',weights_only=True)
        self.encoder.load_state_dict({k:v for k,v in weights.items() if not k.startswith('fc.')})
        self.encoder.cuda().eval()
        lock=read(REPORT/'CHECKPOINT_MANIFEST.json')['egr']
        assert digest(lock['path'])==EGR_SHA
        ck=torch.load(lock['path'],map_location='cpu',weights_only=False)
        self.q=FailureQ(ck['normalization']).cuda().eval()
        self.q.load_state_dict(ck['model'])
        ck=torch.load(DISC,map_location='cpu',weights_only=False)
        self.disc=mlp(1550).eval()
        self.disc.load_state_dict(ck['model'])
        self.norm=ck['normalization']

    @torch.inference_mode()
    def features(self,images):
        encoded=[]
        for group in zip(*images):
            rows=[]
            for i in range(0,len(group),32):
                tensor=torch.stack([self.transform(im) for im in group[i:i+32]]).cuda()
                rows.append(self.encoder(tensor).float().cpu())
            encoded.append(torch.cat(rows))
        return torch.cat(encoded,dim=1)

    @torch.inference_mode()
    def evaluate(self,f,state,chunks,step):
        n=len(chunks)
        def t(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
        v=self.q(f.cuda().expand(n,-1),t(state).expand(n,-1),t(chunks),t([[1-step/600]]).expand(n,1))
        return v.detach().cpu().numpy()

    @torch.inference_mode()
    def rewards(self,images,states):
        feats=self.features(images)
        scaled=(torch.as_tensor(np.stack(states),dtype=torch.float32)-self.norm['state_mean'])/self.norm['state_scale']
        reward=self.disc(torch.cat([feats[1:],scaled[1:]],dim=1)).flatten().sigmoid().cpu().numpy()
        assert np.isfinite(reward).all()
        return feats.numpy(),reward

def unpack_obs(ev,env,obs,instruction):
    x=ev.robotwin_obs_to_xpolicylab(obs,task_env=env,instruction=instruction,env_idx=0,frequency=50)
    images=[np.asarray(x['vision'][c]['color']).copy() for c in CAMERAS]
    assert all(im.dtype==np.uint8 and im.ndim==3 and im.shape[-1]==3 and im.std()>2 for im in images)
    state=np.concatenate([x['state'][k] for k in STATE])
    assert state.shape==(14,) and np.isfinite(state).all()
    return x,images,state

def physics(env):
    shoes=(env.left_shoe,env.right_shoe)
    pose=[np.r_[p.p,p.q] for p in (a.get_pose() for a in (*shoes,env.shoe_box))]
    joint=np.asarray(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState()).copy()
    opened=[env.is_left_gripper_open(),env.is_right_gripper_open()]
    touch=[False,False]
    for contact in env.scene.get_contacts():
        left,right=(body.entity for body in contact.bodies)
        for j,shoe in enumerate(shoes):
            if ((left==shoe.actor and right.name in env.robot.gripper_name) or
                (right==shoe.actor and left.name in env.robot.gripper_name)) and len(contact.points):
                touch[j]=True
    wrists=np.array([env.robot.left_ee.global_pose.p,env.robot.right_ee.global_pose.p])
    return joint,pose,opened,touch,wrists

def save_video(path,images):
    frames=[np.concatenate(three,axis=1) for three in images]
    h,w,_=frames[0].shape
    subprocess.run(['/usr/bin/ffmpeg','-nostdin','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{w}x{h}','-r','5','-i','pipe:0','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)],
        input=b''.join(im.tobytes() for im in frames),check=True)

def run_one(ev,model,client,mode,seed,cohort,backend):
    dest=ROOT/cohort/mode/str(seed)
    if (dest/'episode.json').is_file():return
    dest.mkdir(parents=True,exist_ok=True)
    scene_rows=read(REPORT/'SCENE_MANIFEST.json')['episodes']
    indexed={r['scene_seed']:(i,r) for i,r in enumerate(scene_rows)}
    smoke=cohort=='smoke'
    if smoke:assert seed in SMOKE_SEEDS and seed not in indexed
    idx,row=(SMOKE_SEEDS.index(seed),None) if smoke else indexed[seed]
    started=time.monotonic()
    env=ev.class_decorator('place_dual_shoes')
    cfg=scene_config(ev)
    try:
        env.setup_demo(now_ep_num=idx%10,seed=seed,is_test=True,**cfg)
        assert int(env.step_lim)==600
        if smoke:
            from importlib.util import module_from_spec,spec_from_file_location
            generator=Path.home()/'robotwin_hil/RoboTwin/description/utils/generate_episode_instructions.py'
            assert digest(generator)==digest(RUNTIME/'description/utils/generate_episode_instructions.py')
            spec=spec_from_file_location('shoes_smoke_instructions',generator)
            module=module_from_spec(spec)
            spec.loader.exec_module(module)
            ev.generate_episode_descriptions=module.generate_episode_descriptions
            info={'info':{'{A}':f'041_shoe/base{env.shoe_id}','{B}':'007_shoe-box/base0'}}
            random.seed(seed);np.random.seed(seed)
            instruction=ev.build_instruction(cfg,info,'seen',100)
            assert instruction and instruction!='place_dual_shoes' and '{' not in instruction
        else:
            assert env.shoe_id==row['shoe_id']
            instruction=row['instruction']
        env.set_instruction(instruction=instruction)
        ev.prepare_policy_case(client,'place_dual_shoes',seed,instruction,'joint')
        ev.reset_policy(client)
        if mode=='native':
            native_seed=20261129+seed
            assert client.call(func_name='set_native_seed',obs=native_seed)==native_seed
        images=[];states=[];executed=[];records=[];qs=[];noise=[];chosen=[];poses=[physics(env)]
        obs=env.get_obs()
        while not ev.is_episode_end(env):
            idxq=len(records);step=len(executed)
            assert step==10*idxq==env.take_action_cnt
            x,im,joint=unpack_obs(ev,env,obs,instruction)
            images.append(im);states.append(joint)
            client.call(func_name='update_obs',obs=x)
            t=time.monotonic()
            if mode=='native':
                actions=[client.call(func_name='get_action')]
                seeds=[]
            else:
                actions=[];seeds=[]
                for i in range(0,32,4):
                    block=client.call(func_name='get_fixed_candidates',obs=[seed,idxq,i,4,'sha256'])
                    actions.extend(block['actions']);seeds.append(block['noise_sha256'])
                assert len(actions)==32 and len(seeds)==8
            actor_s=time.monotonic()-t;t=time.monotonic()
            parsed=[ev.normalize_action_chunk(v) for v in actions]
            chunks=np.stack([ev.absolute_joint_chunk_from_response(v,obs,'joint') for v in parsed])
            assert chunks.shape==(len(actions),10,14) and np.isfinite(chunks).all()
            scores=model.evaluate(model.features([im]),joint,chunks,step)
            assert np.isfinite(scores).all()
            if mode=='native':pick,rank=0,1
            else:
                assert np.max(np.ptp(chunks,axis=0))>0
                pick,rank=select(scores,mode,seed,idxq)
            q_s=time.monotonic()-t
            qlist=scores.tolist()
            h=hashlib.sha256()
            for a in [*im,joint]:h.update(np.ascontiguousarray(a).tobytes())
            record=dict(decision=idxq,start=step,observation_sha256=h.hexdigest(),observation_row=idxq,
                pool_sha256=hashlib.sha256(chunks.tobytes()).hexdigest(),index=pick,rank=rank,
                q_selected=qlist[pick],q_mean=float(scores.mean()),q_std=float(scores.std()),q_range=float(np.ptp(scores)),
                candidate_max_action_range=float(np.ptp(chunks,axis=0).max()),actor_seconds=actor_s,scoring_seconds=q_s)
            qs.append(scores);chosen.append(chunks[pick]);noise.append(seeds)
            for i,action in enumerate(parsed[pick]):
                flat,kind=ev.xpolicylab_action_to_robotwin(action,action_type='joint',current_observation=obs)
                assert kind=='qpos' and np.array_equal(flat,chunks[pick,i])
                env.take_action(flat,action_type=kind)
                executed.append(flat.copy());poses.append(physics(env))
                if ev.is_episode_end(env):break
                obs=env.get_obs()
                if i+1<len(parsed[pick]):
                    x=ev.robotwin_obs_to_xpolicylab(obs,task_env=env,instruction=instruction,env_idx=0,frequency=50)
                    client.call(func_name='update_obs',obs=x)
            record['steps']=len(executed)-step
            records.append(record)
            if idxq%10==0:print(mode,seed,'decision',idxq,'steps',len(executed),flush=True)
        success=bool(env.eval_success)
        assert len(executed)==env.take_action_cnt and (success or env.take_action_cnt==600)
        terminal=env.get_obs()
        _,im,joint=unpack_obs(ev,env,terminal,instruction)
        images.append(im);states.append(joint)
        ev.notify_trial_end(client,'place_dual_shoes',seed,success)
        features,reward=model.rewards(images,states)
        assert len(reward)==len(records)
        for rec,val in zip(records,reward):rec['reward']=float(val)
        arrays=dict(states=np.stack(states),reached_features=features,executed=np.stack(executed),chunks=np.stack(chosen),
            scores=np.stack(qs),noise=np.array(noise),rewards=reward,**dict(zip(('joint','pose','opened','contact','wrists'),map(np.asarray,zip(*poses)))))
        assert all(np.isfinite(a).all() for k,a in arrays.items() if k!='noise')
        for i,cam in enumerate(CAMERAS):arrays[cam]=np.stack([group[i] for group in images])
        tmp=dest/'trajectory.tmp.npz'
        np.savez_compressed(tmp,**arrays);tmp.replace(dest/'trajectory.npz')
        if seed in VIDEO_SEEDS or (smoke and seed==SMOKE_SEEDS[0]):save_video(dest/'views.mp4',images)
        write(dest/'episode.json',dict(cohort=cohort,host='JG',backend=backend,mode=mode,seed=seed,shoe_id=int(env.shoe_id),
            instruction=instruction,limit=600,success=success,steps=len(executed),decisions=records,
            discounted_return=float(reward.astype(float)@(.9**np.arange(len(reward)))),total_reward=float(reward.sum(dtype=float)),
            mean_reward=float(reward.mean()),max_reward=float(reward.max()),wall_seconds=time.monotonic()-started,trajectory_sha256=digest(dest/'trajectory.npz')))
        print('COMMITTED',cohort,mode,seed,success,len(executed),flush=True)
    finally:ev.safe_close_env(env,clear_cache=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=('smoke','formal'))
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('seeds',type=int,nargs='+')
    args=parser.parse_args()
    backend=read(ROOT/'control/backend.json')['backend']
    torch.set_num_threads(3)
    ev=load_sim(backend)
    client=ev.build_policy_client(dict(protocol='ws',host='127.0.0.1',port=PORT,xpolicylab_root=str(ACTOR/'XPolicyLab')))
    try:
        model=Scores()
        for seed in args.seeds:run_one(ev,model,client,args.mode,seed,args.cohort,backend)
    finally:ev.close_policy_client(client)
