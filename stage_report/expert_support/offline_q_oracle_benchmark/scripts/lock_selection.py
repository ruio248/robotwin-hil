"""Lock one Q configuration using validation and development Oracle only."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
evaluation=json.loads((ROOT/'development_evaluation.json').read_text())
assert evaluation['stage']=='development' and len(evaluation['anchors'])==8
models=evaluation['models']
seeds=(1042,2042,3042)
steps=(1000,3000,5000,10000)
methods=('sarsa','mc','td5','iql')
rows=[]
for size in (50,100):
    for method in methods:
        curves={seed:json.loads((ROOT/'jg_runs'/method/str(size)/str(seed)/'curve.json').read_text())
                for seed in seeds}
        val={step:float(np.mean([next(x for x in curves[seed] if x['step']==step)
                                 ['validation']['mc_mse'] for seed in seeds])) for step in steps}
        step=min(steps,key=lambda x:val[x])
        seed=min(seeds,key=lambda s:next(x for x in curves[s] if x['step']==step)
                 ['validation']['mc_mse'])
        keys=[f'{method}/D{size}/seed{s}/step{step}' for s in seeds]
        assert all(key in models for key in keys), f'Missing development Oracle scores: {keys}'
        def mean_metric(metric):
            vals=[models[key]['summary'][metric] for key in keys]
            return float(np.mean(vals)) if all(v is not None for v in vals) else None
        rows.append(dict(method=method,data_size=size,checkpoint_step=step,
                         selected_seed=seed,model_key=f'{method}/D{size}/seed{seed}/step{step}',
                         validation_mse_mean=val[step],
                         relative_mse_mean=mean_metric('relative_mse'),
                         spearman_mean=mean_metric('spearman'),
                         selection_gain_mean=mean_metric('selection_gain'),
                         oracle_mse_mean=mean_metric('oracle_mse')))
assert all(row['relative_mse_mean'] is not None for row in rows)
winner=min(rows,key=lambda row:(row['relative_mse_mean'],
                                -row['spearman_mean'] if row['spearman_mean'] is not None else float('inf'),
                                -row['selection_gain_mean'] if row['selection_gain_mean'] is not None else float('inf')))
old=json.loads((ROOT.parent/'failure_shoes_20261129'/'place_dual_shoes'/'models'/'training.json').read_text())
historical=min(old['q_curve'],key=lambda row:row['validation']['mc_rmse'])
historical_key=f'historical_sarsa/step{historical["step"]}'
assert historical_key in models
baseline=models[historical_key]['summary']
selected_summary=models[winner['model_key']]['summary']
improves=dict(relative_mse=selected_summary['relative_mse'] < baseline['relative_mse'],
              spearman=selected_summary['spearman'] is not None and baseline['spearman'] is not None
                       and selected_summary['spearman'] > baseline['spearman'],
              selection_gain=selected_summary['selection_gain'] is not None
                       and selected_summary['selection_gain'] > 0)
lock=dict(selection_rule='Within each method/data cell, choose step by mean validation MC MSE across three seeds; choose its lowest-validation-MSE seed. Across cells, minimize development relative Oracle MSE, tie-break by higher within-anchor Spearman and selection gain. Final anchors unseen.',
          model_key=winner['model_key'],historical_key=historical_key,
          selected=winner,all_cells=rows,historical_baseline=baseline,
          selected_development_summary=selected_summary,
          improvement_gate='Locked seed must beat historical SARSA on development relative MSE and Spearman, and have positive selection gain versus uniform candidates.',
          improvement_checks=improves,closed_loop_eligible=all(improves.values()))
path=ROOT/'selection_lock.json'
assert not path.exists(), 'Selection already locked; do not overwrite after final Oracle'
path.write_text(json.dumps(lock,indent=2)+'\n')
print(json.dumps(dict(model_key=winner['model_key'],historical_key=historical_key,
                      improvement_checks=improves,closed_loop_eligible=all(improves.values())),indent=2))
