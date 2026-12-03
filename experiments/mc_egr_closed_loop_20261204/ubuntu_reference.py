"""Read-only historical Ubuntu snapshot. Run on Ubuntu; stdout is the only output."""
import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from statistics import NormalDist

base=Path('/hdd/robotwin-hil-worktrees/shoes-mc-s10-closed-loop-20261203')
out=base/'outputs/shoes_mc_s10_closed_loop_20261203'
scene=base/'stage_report/expert_support/2026-12-03-shoes-mc-s10-closed-loop/scenes.json'
import hashlib
assert hashlib.sha256(scene.read_bytes()).hexdigest()=='80969d548148d8aed9e1fbc781d959da33f5612d61a9ab8473c1aae75d826fba'
frozen={r['scene_seed']:r for r in json.loads(scene.read_text())['episodes']}
groups={};obs={}
for mode in ('native','random','max','min'):
    rows={}
    for manifest in sorted((out/mode).glob('batch_[0-9][0-9]/trace/manifest.json')):
        for e in json.loads(manifest.read_text())['episodes']:
            seed=e['scene_seed']
            if not e.get('counted_in_official_result') or e.get('exception') or e.get('rollout_failed'):continue
            assert seed in frozen and seed not in rows and e['instruction']==frozen[seed]['instruction']
            reached=manifest.parents[1]/'reached'/f'{seed}.npz'
            if not reached.exists():continue
            with np.load(reached) as a:
                assert int(a['steps'])==e['rollout_steps'] and bool(a['success'])==e['success']
                assert int(a['limit'])==600 and int(a['shoe_id'])==frozen[seed]['shoe_id']
            rows[seed]=int(e['success'])
    vals=list(rows.values());n=len(vals);s=sum(vals);z=NormalDist().inv_cdf(.975)
    if n:
        p=s/n;mid=(p+z*z/(2*n))/(1+z*z/n);rad=z*(p*(1-p)/n+z*z/(4*n*n))**.5/(1+z*z/n)
        ci=[max(0,mid-rad),min(1,mid+rad)]
    else:ci=None
    groups[mode]=dict(n=n,success=s,ci95=ci,scene_success=rows);obs[mode]=rows
contrast=None
if len(obs['max'])==len(obs['random'])==100:
    d=np.array([obs['random'][s]-obs['max'][s] for s in sorted(frozen)])
    draws=np.random.default_rng(42).integers(100,size=(10000,100))
    contrast=dict(estimate=float(d.mean()),ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist())
print(json.dumps(dict(observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),host='Ubuntu',
    groups=groups,historical_max_vs_random=contrast),indent=2))
