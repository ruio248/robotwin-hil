"""Summarize the fixed-step matrix and render the eight predeclared figure families."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def mean_std(values):
    a=np.asarray(values,dtype=float)
    return dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.)


def run(output):
    out=Path(output);fig=out/'figures';fig.mkdir(exist_ok=True)
    audit=json.loads((out/'DATA_AUDIT.json').read_text())
    dev=json.loads((out/'DEVELOPMENT_RESULTS.json').read_text())
    final=json.loads((out/'FINAL_RESULTS.json').read_text())
    lock=json.loads((out/'SELECTION_LOCK.json').read_text())
    groups=[]
    for method in ('sarsa','mc'):
      for stride in (10,2):
       for variant in ('baseline','soft','hard'):
        members=[r for r in dev['models'] if (r['method'],r['stride'],r['variant'],r['step'])==
                 (method,stride,variant,10000)]
        if len(members)!=3:raise ValueError('missing fixed-step seed')
        metrics=('relative_mse','action_r2','qd_spearman','qf_spearman',
                 'max_failure_rate','min_failure_rate','random_failure_rate',
                 'failure_selection_gain','reliable_pair_accuracy')
        metrics_out={key:mean_std([r['summary'][key] for r in members
                                  if r['summary'][key] is not None]) for key in metrics}
        metrics_out['validation_mc_mse']=mean_std([r['validation']['mc_mse'] for r in members])
        metrics_out['validation_episode_mean_mse']=mean_std(
            [r['validation']['episode_mean_mse'] for r in members])
        groups.append(dict(method=method,stride=stride,variant=variant,
                           model_keys=[r['key'] for r in members],metrics=metrics_out))
    final_by_key={r['key']:r for r in final['models']}
    selections=[]
    for row in lock['selected']:
        if row['model_key'] not in final_by_key:raise ValueError('locked model missing final score')
        m=final_by_key[row['model_key']]
        selections.append(dict(**row,final_summary=m['summary']))
    reliability_keys=('oracle_qd_qf_pearson','oracle_qd_qf_spearman',
        'oracle_qd_halves_spearman','oracle_qf_halves_spearman',
        'first_qd_second_qf_spearman','second_qd_first_qf_spearman')
    reliability={}
    for stage,source in [('development',dev),('final',final)]:
        anchor_rows=source['models'][0]['anchors']
        reliability[stage]={key:dict(mean=(float(np.mean(vals)) if vals else None),
            defined_anchors=len(vals)) for key in reliability_keys
            for vals in [[a['metrics'][key] for a in anchor_rows if a['metrics'][key] is not None]]}
    result=dict(fixed_10k=groups,development_selection_final=selections,
                final_anchor_status='historical diagnostic; previously viewed',
                oracle_reliability=reliability)
    (out/'GROUP_SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
    labels=[f"{r['method'][:2].upper()} S{r['stride']} {r['variant'][0].upper()}" for r in groups]
    x=np.arange(len(groups))
    def save(name):
        plt.tight_layout();plt.savefig(fig/name,dpi=180);plt.close()
    # 1. Actual retained rows and expected soft sampling weight.
    f,ax=plt.subplots(figsize=(10,4))
    for si,stride in enumerate((10,2)):
        d=audit['strides'][str(stride)]['groups']
        vals=[d[v]['sampled_rows'] for v in ('baseline','soft','hard')]
        ax.bar(np.arange(3)+si*4,vals,label=f'Stride {stride}')
    ax.set_xticks([0,1,2,4,5,6],['Base','Soft','Hard']*2);ax.set_ylabel('Rows with nonzero sampling probability')
    ax.legend();save('01_filtering_distribution.png')
    # 2. Validation and original-query train MC error curves.
    f,axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
    for i,method in enumerate(('sarsa','mc')):
      for j,stride in enumerate((10,2)):
        ax=axes[i,j]
        for variant in ('baseline','soft','hard'):
          rows=[r for r in dev['models'] if (r['method'],r['stride'],r['variant'])==(method,stride,variant)]
          val=[np.mean([r['validation']['mc_mse'] for r in rows if r['step']==step]) for step in (1000,3000,5000,10000)]
          train=[np.mean([r['train_original']['mc_mse'] for r in rows if r['step']==step]) for step in (1000,3000,5000,10000)]
          ax.plot((1000,3000,5000,10000),val,marker='o',label=variant+' val')
          ax.plot((1000,3000,5000,10000),train,linestyle=':',alpha=.6)
        ax.set_title(f'{method.upper()} Stride {stride}');ax.set_ylabel('MC MSE');ax.legend(fontsize=7)
    save('02_train_validation_mc_mse.png')
    # 3-6. Paired fixed-step group summaries.
    for filename,keys,title in [
        ('03_relative_mse_action_r2.png',('relative_mse','action_r2'),'Oracle error and action R²'),
        ('04_qd_qf_spearman.png',('qd_spearman','qf_spearman'),'Within-anchor rank correlation'),
        ('05_failure_rates.png',('max_failure_rate','min_failure_rate','random_failure_rate'),'Empirical failure rate'),
        ('06_failure_selection_gain.png',('failure_selection_gain',),'Failure selection gain')]:
        f,axes=plt.subplots(len(keys),1,figsize=(12,3.5*len(keys)),squeeze=False)
        for ax,key in zip(axes[:,0],keys):
            vals=[g['metrics'][key]['mean'] for g in groups]
            errs=[g['metrics'][key]['std'] for g in groups]
            ax.bar(x,vals,yerr=errs,capsize=2);ax.set_xticks(x,labels,rotation=50,ha='right',fontsize=8)
            ax.set_ylabel(key);ax.grid(axis='y',alpha=.2)
        f.suptitle(title);save(filename)
    # 7. A fixed middle development anchor; no anchor selection by outcomes.
    selected=next(r for r in lock['selected'] if (r['method'],r['stride'],r['variant'],r['criterion'])==
                  ('sarsa',2,'hard','failure_selection_gain'))
    model=next(r for r in dev['models'] if r['key']==selected['model_key'])
    anchor=next(r for r in model['anchors'] if r['scene_seed']==430004)
    q=np.asarray(anchor['candidates']['q_learned']);oracle=np.asarray(anchor['candidates']['oracle_qd'])
    order=np.argsort(oracle)
    f,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].scatter(oracle,q,s=18);axes[0].set(xlabel='Oracle Q-D',ylabel='Learned Q')
    axes[1].plot(oracle[order],label='Oracle Q-D');axes[1].plot(q[order],label='Learned Q')
    axes[1].legend();axes[1].set_xlabel('Candidates sorted by Oracle Q-D')
    f.suptitle('Development anchor 430004, SARSA S2 Hard, gain-selected');save('07_anchor_scatter_ranking.png')
    # 8. Per-anchor fixed-step gain and seed stability.
    anchors=[r['scene_seed'] for r in dev['models'][0]['anchors']]
    heat=np.array([[np.mean([next(a['metrics']['failure_selection_gain'] for a in m['anchors']
                                if a['scene_seed']==seed) for m in dev['models']
                                if m['key'] in g['model_keys']]) for seed in anchors] for g in groups])
    f,ax=plt.subplots(figsize=(12,6));im=ax.imshow(heat,aspect='auto',cmap='coolwarm',vmin=-.5,vmax=.5)
    ax.set_yticks(x,labels);ax.set_xticks(np.arange(len(anchors)),anchors,rotation=45)
    ax.set_title('Mean gain across three seeds, step 10k, by development anchor')
    f.colorbar(im,ax=ax,label='Failure selection gain');save('08_anchor_seed_stability.png')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
