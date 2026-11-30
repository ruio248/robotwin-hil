"""Summarize five paired 50-scene closed-loop modes with scene-level intervals."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
ONLINE=ROOT/'online'
assert (ONLINE/'ONLINE_COMPLETE').is_file()
protocol=json.loads((ONLINE/'online_protocol.json').read_text())
scenes=protocol['scenes']
modes=protocol['modes']
assert len(scenes)==len(set(scenes))==50
assert modes==['native','random','sarsa_max','max','min']
rng=np.random.default_rng(20261130)

def interval(values):
    values=np.asarray(values,dtype=float)
    draws=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    return [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]

rows={}
for mode in modes:
    group=[]
    for seed in scenes:
        record=json.loads((ONLINE/'place_dual_shoes'/'records'/mode/f'{seed}.json').read_text())
        assert record['scene_seed']==seed and record['service']=='offline_q_improved_20261130'
        raw=np.asarray(record['raw'],dtype=float)
        assert len(raw)>=5 and np.isfinite(raw).all() and np.all((raw>=0)&(raw<=1))
        reached=ONLINE/'place_dual_shoes'/'reached'/mode/f'{seed}.npz'
        with np.load(reached) as z:
            geometry=z['geometry']
            assert len(geometry)==len(raw)+1
        height=geometry[:,:2,2]-geometry[0,:2,2]
        lifted=(height.max(0)>.04).tolist()
        failure_mode=('success' if record['success'] else
                      'neither_shoe_lifted' if not any(lifted) else
                      'one_shoe_lifted' if not all(lifted) else 'both_lifted_but_failed')
        group.append(dict(scene_seed=seed,success=bool(record['success']),
                          discounted_return=float(raw@(.9**np.arange(len(raw)))),
                          first5_mean_reward=float(raw[:5].mean()),
                          failure_mode=failure_mode,steps=record['steps']))
    rows[mode]=group

summary={}
for mode,group in rows.items():
    success=np.array([r['success'] for r in group],dtype=float)
    ret=np.array([r['discounted_return'] for r in group])
    first5=np.array([r['first5_mean_reward'] for r in group])
    summary[mode]=dict(successes=int(success.sum()),episodes=len(group),
                       success_rate=float(success.mean()),success_ci95=interval(success),
                       discounted_return_mean=float(ret.mean()),return_ci95=interval(ret),
                       first5_reward_mean=float(first5.mean()),first5_ci95=interval(first5),
                       failure_modes={name:sum(r['failure_mode']==name for r in group)
                                      for name in sorted(set(r['failure_mode'] for r in group))})

paired={}
for mode in ('random','sarsa_max','max','min'):
    a=np.array([r['success'] for r in rows[mode]],dtype=int)
    b=np.array([r['success'] for r in rows['native']],dtype=int)
    paired[mode]=dict(success_rate_change_vs_native=float((a-b).mean()),
                      paired_change_ci95=interval(a-b),
                      native_success_to_failure=int(((b==1)&(a==0)).sum()),
                      native_failure_to_success=int(((b==0)&(a==1)).sum()))
old=np.array([r['success'] for r in rows['sarsa_max']],dtype=int)
new=np.array([r['success'] for r in rows['max']],dtype=int)
paired['improved_max_vs_sarsa_max']=dict(success_rate_change=float((new-old).mean()),
    paired_change_ci95=interval(new-old),sarsa_success_to_improved_failure=int(((old==1)&(new==0)).sum()),
    sarsa_failure_to_improved_success=int(((old==0)&(new==1)).sum()))
result=dict(protocol=protocol,summary=summary,paired=paired,episodes=rows,
            interval_method='10,000 scene-level bootstrap resamples, RNG seed 20261130')
(ROOT/'online_evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Independent 50-scene closed-loop verification','',
       'All five modes were rerun with the same frozen SFT checkpoint, scene list, task budget and fixed candidate noise rule. The selected Q model was locked before these rollouts. Confidence intervals resample scenes, not query states.','',
       '| Method | Success | 95% CI | Discounted D return | First-5 reward |',
       '| --- | ---: | ---: | ---: | ---: |']
labels={'native':'Native SFT','random':'Random K32','sarsa_max':'Historical SARSA Max-Q',
        'max':'Improved Max-Q','min':'Improved Min-Q'}
for mode in modes:
    s=summary[mode]
    lines.append(f'| {labels[mode]} | {s["successes"]}/50 ({s["success_rate"]:.1%}) | '
                 f'{s["success_ci95"][0]:.1%}–{s["success_ci95"][1]:.1%} | '
                 f'{s["discounted_return_mean"]:.3f} | {s["first5_reward_mean"]:.3f} |')
lines+=['','## Paired scene changes versus Native SFT','']
for mode in ('random','sarsa_max','max','min'):
    p=paired[mode]
    lines.append(f'- {labels[mode]}: success→failure {p["native_success_to_failure"]}, '
                 f'failure→success {p["native_failure_to_success"]}; '
                 f'paired success-rate difference {p["success_rate_change_vs_native"]:+.1%}.')
lines+=['','Failure-mode categories use maximum shoe lift above its initial height: '
         'neither lifted, only one lifted, or both lifted but the task still failed. '
         'This is a descriptive geometry summary, not a causal diagnosis.']
(ROOT/'ONLINE_RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
