"""Trajectory diagnostics fixed before formal outcomes are read. Distances use SI units."""
from collections import Counter
from statistics import NormalDist
import numpy as np

JOINTS=(0,1,2,3,4,5,7,8,9,10,11,12)
STAGES=('approach','gripper_contact','lift','transport','placement','release','success')
MODES=('native','random','max','min','top4','top8')
PAIRS=(('top8','random'),('max','random'),('top4','random'),('min','random'),('top4','max'),('top8','max'))

def wilson(values):
    n=len(values);p=float(np.mean(values));z=NormalDist().inv_cdf(.975)
    scale=1+z*z/n
    mid=(p+z*z/(2*n))/scale
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return [max(0.,mid-width),min(1.,mid+width)]

def paired(x,y):
    delta=np.asarray(x,dtype=float)-np.asarray(y,dtype=float)
    draws=np.random.default_rng(42).integers(len(delta),size=(10000,len(delta)))
    return dict(estimate=float(delta.mean()),ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
        first_only=int((delta>0).sum()),second_only=int((delta<0).sum()),ties=int((delta==0).sum()))

def longest(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    return int(np.max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),initial=0))

def describe(e,a):
    pose=a['pose']; joint=a['joint']; contact=a['contact'].astype(bool)
    shoes=pose[:,:2]; xyz=shoes[:,:,:3]; quat=shoes[:,:,3:].copy()
    quat*=np.where(quat[:,:,:1]<0,-1.,1.)
    aligned=(np.abs(quat-np.array([.5,.5,-.5,-.5]))<.07).all(axis=2)
    delta=xyz[:,:,:2]-np.array([[0.,-.17],[0.,-.09]])
    xy=(np.abs(delta)<.05).all(axis=2)
    z_ok=np.abs(xyz[:,:,2]-(pose[:,2:3,2]+.01))<.03
    placed=xy&z_ok&aligned
    at_height=xyz[:,:,2]-xyz[:1,:,2]>.04
    lifted=np.maximum.accumulate(at_height,axis=0)
    moved=np.linalg.norm(xyz[:,:,:2]-xyz[:1,:,:2],axis=2)>.05
    carried=lifted&moved
    stage=np.full(len(joint),'approach',dtype='<U24')
    stage[contact.any(1)]='gripper_contact'
    stage[at_height.any(1)]='lift'
    stage[(carried&at_height).any(1)]='transport'
    stage[(xy&lifted).any(1)]='placement'
    stage[(placed&a['opened']).any(1)]='release'
    if e['success']:stage[-1]='success'
    arm_speed=np.sqrt(np.square(np.diff(joint[:,JOINTS],axis=0)).mean(axis=1))
    slow=arm_speed<.001
    count=e['steps']; lifted_count=int(lifted[-1].sum())
    displacement=np.linalg.norm(np.diff(xyz,axis=0),axis=2).max(axis=1)
    no_effect=(arm_speed>.005)&(displacement<.001)&(~contact[1:].any(1))
    # Falling below the initial support height and dropping before the target are proxies.
    off=(xyz[:,:,2]<xyz[:1,:,2]-.10).any(axis=0)
    released_after_lift=lifted&(~at_height)&(~xy)&(~contact)
    dropped=bool((released_after_lift[1:]&~released_after_lift[:-1]).any())
    if e['success']:kind='success'
    elif off.any():kind='below_initial_support'
    elif not contact.any() and lifted_count==0:kind='no_gripper_contact_or_lift'
    elif lifted_count<2:kind=('contact_without_lift','only_one_shoe_lifted')[lifted_count]
    elif dropped and not xy[-1].all():kind='post_lift_drop_away_from_target'
    elif not xy[-1].all():kind='placement_xy'
    elif not aligned[-1].all():kind='placement_orientation'
    elif not z_ok[-1].all():kind='placement_height'
    elif not a['opened'][-1].all():kind='gripper_release'
    else:kind='other'
    flags=dict(stagnation_50=longest(slow)>=50,unproductive_motion_50=longest(no_effect)>=50,
        below_support=bool(off.any()),drop_proxy=dropped,progressed_failure=bool(not e['success'] and lifted_count and not off.any()))
    rewards=a['rewards'].astype(float);returns=np.empty_like(rewards)
    g=0.
    for i in range(len(rewards)-1,-1,-1):
        g=rewards[i]+.9*g;returns[i]=g
    assert abs(returns[0]-e['discounted_return'])<1e-8
    rows=[]
    for i,r in enumerate(e['decisions']):
        start=r['start'];stop=start+r['steps']
        rows.append(dict(**r,stage=str(stage[stop]),completion_fraction=stop/count,limit_fraction=stop/600,
            reached_discounted_future=float(returns[i]),q_minus_realized=float(r['q_selected']-returns[i]),
            mean_arm_motion=float(arm_speed[start:stop].mean()),low_motion=float(slow[start:stop].mean()),
            lifted=int(lifted[stop].sum()),placed=int(placed[stop].sum()),any_contact=bool(contact[start+1:stop+1].any()),
            stage_by_step=dict(Counter(map(str,stage[start+1:stop+1])))))
    info={k:v for k,v in e.items() if k!='decisions'}
    info.update(n_decisions=len(rows),low_motion=float(slow.mean()),longest_stagnation=longest(slow),
        mean_arm_motion=float(arm_speed.mean()),unproductive_fraction=float(no_effect.mean()),
        contacted_count=int(contact.any(axis=0).sum()),lifted_count=lifted_count,
        placed_any=bool(placed.any()),at_target_end=int(placed[-1].sum()),terminal_both_open=bool(a['opened'][-1].all()),
        final_xy_error_m=float(np.linalg.norm(delta[-1],axis=1).mean()),failure=kind,flags=flags,
        seconds_actor=sum(r['actor_seconds'] for r in rows),seconds_scoring=sum(r['scoring_seconds'] for r in rows))
    return info,rows
