"""Serial, resumable JG gate, smoke, and full trajectory evaluator."""
import fcntl
import shutil
import subprocess
import sys
import time
from collections import Counter
import numpy as np
from selection import check,select
from server import reachable
from settings import *

HERE=Path(__file__).resolve().parent

def local_gate():
    gate=read(REPORT/'CROSS_MACHINE_GATE.json')
    backend=read(ROOT/'control/backend.json')['backend']
    rows=[]
    for seed in (620000,620001,620002):
        capture=ROOT/'parity'/f'{backend}_{seed}_check.json'
        row=read(capture)
        assert row['state_max_abs']<=1e-6 and min(row['camera_std'])>8
        rows.append(row)
    with np.load(ROOT/'parity'/f'{backend}_620000_check.npz') as a,np.load(ROOT/'parity'/f'{backend}_620000_repeat.npz') as b:
        repeated=all(np.array_equal(a[k],b[k]) for k in a.files)
        assert repeated,'Independent simulator resets produced inconsistent initial observations'
    logs=[ROOT/'logs'/f'probe_{backend}.log']+list((ROOT/'logs').glob(f'probe_{backend}_*.log'))
    assert all('[error]' not in p.read_text(errors='replace').lower() for p in logs)
    cross_pass=gate['original_protocol']['comparable'] and all(r['rgb_max_abs']==0 for r in rows)
    modes=MODES[2:] if cross_pass else MODES
    gate.update(decision='A' if cross_pass else 'B',ubuntu_reference_only=not cross_pass,
        local_backend=backend,local_scene_checks=rows,repeat_identical=repeated,renderer_logs={p.name:digest(p) for p in logs},
        uniform_sampler_test=check(),selection_score_direction='raw Q, descending top-K, stable ties in input order')
    write(REPORT/'CROSS_MACHINE_GATE.json',gate)
    return modes

def audit_episode(cohort,mode,seed):
    p=ROOT/cohort/mode/str(seed)
    e=read(p/'episode.json')
    assert (e['seed'],e['mode'],e['cohort'],e['host'])==(seed,mode,cohort,'JG')
    assert digest(p/'trajectory.npz')==e['trajectory_sha256']
    with np.load(p/'trajectory.npz',allow_pickle=False) as a:
        n=len(e['decisions']); count=e['steps']
        assert n==(count+9)//10 and (e['success'] or count==600)
        assert a['states'].shape==(n+1,14) and a['reached_features'].shape==(n+1,1536)
        assert a['executed'].shape==(count,14) and a['pose'].shape==(count+1,3,7)
        assert np.allclose(a['rewards'],[d['reward'] for d in e['decisions']],atol=0,rtol=0)
        assert abs(float(a['rewards'].astype(float)@(.9**np.arange(n)))-e['discounted_return'])<1e-8
        for i,rec in enumerate(e['decisions']):
            assert rec['decision']==i and rec['start']==10*i and rec['steps']==min(10,count-10*i)
            val=a['scores'][i]
            if mode!='native':
                assert len(val)==32 and select(val,mode,seed,i)==(rec['index'],rec['rank'])
            assert np.array_equal(a['executed'][10*i:10*i+rec['steps']],a['chunks'][i,:rec['steps']])
        return e

def smoke_check(modes):
    ranks={m:Counter() for m in modes}
    provenance=[]
    for seed in SMOKE_SEEDS:
        eps=[audit_episode('smoke',m,seed) for m in modes]
        assert len({e['decisions'][0]['observation_sha256'] for e in eps})==1
        assert len({e['decisions'][0]['pool_sha256'] for e in eps if e['mode']!='native'})==1
        for e in eps:
            ranks[e['mode']].update(d['rank'] for d in e['decisions'])
            provenance.append(dict(mode=e['mode'],seed=seed,official_success=e['success'],steps=e['steps'],
                decisions=len(e['decisions']),instruction=e['instruction'],trajectory_sha256=e['trajectory_sha256'],
                max_candidate_action_range=max(r['candidate_max_action_range'] for r in e['decisions'])))
    for m,k in [('top4',4),('top8',8)]:
        assert set(ranks[m])==set(range(1,k+1))
    write(REPORT/'SMOKE.json',dict(episodes=len(SMOKE_SEEDS)*len(modes),seeds=SMOKE_SEEDS,separate_from_formal=True,
        ranks={m:dict(r) for m,r in ranks.items()},selection_simulation=check(),trials=provenance,initial_observations_and_pools_match=True))

def batch(cohort,mode,seeds):
    todo=[s for s in seeds if not (ROOT/cohort/mode/str(s)/'episode.json').is_file()]
    if todo:
        if not reachable():raise RuntimeError('JG frozen actor service is unavailable')
        if shutil.disk_usage(ROOT).free<2*1024**3:raise RuntimeError('JG experiment disk low')
        log=ROOT/'logs'/f'{cohort}_{mode}_{todo[0]}_{time.time_ns()}.log'
        print('START',cohort,mode,todo,flush=True)
        with log.open('w') as f:
            p=subprocess.run([SIM,'-u',HERE/'rollout.py',cohort,mode,*map(str,todo)],cwd=ROOT,env=sim_env(),stdout=f,stderr=subprocess.STDOUT)
        if p.returncode or '[error]' in log.read_text(errors='replace').lower():
            # Never include partially written episodes or a worker with renderer errors.
            if '[error]' in log.read_text(errors='replace').lower():
                for seed in todo:
                    q=ROOT/cohort/mode/str(seed)
                    if q.exists():q.rename(q.with_name(f'{seed}.infra_{time.time_ns()}'))
            raise RuntimeError(f'Worker failed ({p.returncode}), inspect {log}')
    for seed in seeds:audit_episode(cohort,mode,seed)

def main():
    modes=local_gate()
    for mode in modes:batch('smoke',mode,SMOKE_SEEDS)
    smoke_check(modes)
    rows=read(REPORT/'SCENE_MANIFEST.json')['episodes']
    seeds=[r['scene_seed'] for r in rows]
    for i in range(0,len(seeds),3):
        for mode in modes:batch('formal',mode,seeds[i:i+3])
    write(ROOT/'evaluation_complete.json',dict(modes=modes,episodes=100*len(modes),smoke=len(SMOKE_SEEDS)*len(modes)))
    subprocess.run([SIM,HERE/'report.py'],check=True,env=sim_env())

if __name__=='__main__':
    with (ROOT/'control/driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
