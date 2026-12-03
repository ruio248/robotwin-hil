"""Audit completed rollouts against the fixed protocol and report paired effects."""
from collections import Counter
import numpy as np
from settings import *

def paired(x,y,ix):
    d=np.asarray(x,dtype=float)-np.asarray(y,dtype=float)
    lo,hi=np.percentile(d[ix].mean(axis=1),[2.5,97.5])
    return dict(difference=float(d.mean()),ci95=[float(lo),float(hi)],positive=int((d>0).sum()),negative=int((d<0).sum()))

def main():
    seeds=[r['seed'] for r in read(ROOT/'scenes.json')['formal']]
    assert len(set(seeds))==100
    rows={m:[] for m in MODES}
    base={}
    observations={}
    for mode in MODES:
        for seed in seeds:
            folder=ROOT/'formal'/mode/str(seed)
            rec=read(folder/'episode.json')
            assert rec['host']==socket.gethostname() and rec['scene']['seed']==seed and sha(folder/'trajectory.npz')==rec['trajectory_sha256']
            with np.load(folder/'trajectory.npz') as z:
                decisions=rec['decisions']
                assert np.array_equal(z['steps'][:-1],np.arange(len(decisions))*10)
                assert rec['success']==bool(z['success']) and np.isclose(rec['discounted_return'],z['rewards'].astype(float)@(.9**np.arange(len(decisions))))
                if mode!='native':
                    assert z['pools'].shape==(len(decisions),32,10,14) and z['scores'].shape==(len(decisions),32)
                    for i,r in enumerate(decisions):
                        expected=(int(np.random.default_rng([20261203,seed,i]).integers(32)) if mode=='random'
                                  else int(z['scores'][i].argmax() if mode=='max' else z['scores'][i].argmin()))
                        assert expected==r['pick'] and np.array_equal(z['pools'][i,expected],z['actions'][i])
                    first=decisions[0]
                    key=(first['obs'],first['pool_hash'],tuple(first['noise']))
                    if mode=='random':
                        base[seed]=key
                    else:
                        observations[mode,seed]=key==base[seed]
            rows[mode].append({k:rec[k] for k in ('success','steps','queries','discounted_return','low_motion_fraction',
                'min_wrist_button_distance_m','any_clock_contact','any_button_zone_contact','outcome')} | {'scene_seed':seed})
    ix=np.random.default_rng(42).integers(0,100,size=(10000,100))
    successes={m:np.array([r['success'] for r in group],dtype=float) for m,group in rows.items()}
    result={}
    for m,group in rows.items():
        result[m]=dict(successes=int(successes[m].sum()),episodes=100,**{k:float(np.mean([r[k] for r in group])) for k in
            ('discounted_return','steps','queries','low_motion_fraction','min_wrist_button_distance_m','any_clock_contact','any_button_zone_contact')},
            outcomes=dict(Counter(r['outcome'] for r in group)))
    effects={}
    for name,a,b in [('max_minus_native_failure','max','native'),('max_minus_random_failure','max','random'),
                     ('min_minus_random_success','min','random'),('min_minus_max_success','min','max')]:
        x,y=successes[a],successes[b]
        if name.endswith('failure'): x,y=1-x,1-y
        effects[name]=paired(x,y,ix)
    summary=dict(host=socket.gethostname(),backend=BACKEND,groups=result,effects=effects,
                 first_observation_and_pool_match={m:sum(observations[m,s] for s in seeds) for m in ('max','min')},
                 models=read(ROOT/'frozen_models.json'))
    report=ROOT/'report'
    write(report/'summary.json',summary); write(report/'episodes.json',rows)
    lines=['# Click Alarmclock MC Q S10 closed-loop evaluation','',
           f'All 400 formal episodes ran on {socket.gethostname()}. The frozen H50 Actor executed its first ten actions before replanning in every arm. The 100 development rollouts were collected separately. High Q predicts higher discounted failure-discriminator return.','',
           '| Selection | Success | Mean discounted return | Mean steps | Low-motion fraction | Button-zone contact |',
           '|---|---:|---:|---:|---:|---:|']
    for m,r in result.items():
        lines.append(f"| {m} | {r['successes']}/100 | {r['discounted_return']:.3f} | {r['steps']:.1f} | {r['low_motion_fraction']:.3f} | {r['any_button_zone_contact']:.2f} |")
    lines+=['','| Paired difference | Estimate (pp) | 95% CI (pp) | Scenes positive / negative |',
            '|---|---:|---:|---:|']
    for name,v in effects.items():
        lo,hi=v['ci95']
        lines.append(f"| {name} | {100*v['difference']:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {v['positive']} / {v['negative']} |")
    lines+=['',f"First-query observation, pool and noise matched Random in {summary['first_observation_and_pool_match']['max']}/100 Max scenes and {summary['first_observation_and_pool_match']['min']}/100 Min scenes.",
            '','Intervals use 10,000 paired scene bootstrap replicates. Per-scene outcomes, motion and task progress accompany the aggregate in episodes.json.']
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completed.json',dict(host=socket.gethostname(),summary_sha256=sha(report/'summary.json'),formal_episodes=400))
if __name__=='__main__': main()
