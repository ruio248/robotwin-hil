"""Render archived Advantage and discriminator ablation figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / 'stage_report/expert_support/2026-12-02-advantage-learning'
B = ROOT / 'stage_report/expert_support/2026-12-02-discriminator-stride'
SEEDS = (1042, 2042, 3042)
GROUPS = ('mc_s10', 'mc_s2', 'td_s10', 'td_s2')
dev = json.loads((A/'development_full_metrics.json').read_text())
final = json.loads((A/'final_full_metrics.json').read_text())
lock = json.loads((A/'selection_lock.json').read_text())


def save(folder, name, ylabel, labels, values, error=None):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(np.arange(len(labels)), values, yerr=error, capsize=4)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    fig.savefig(folder/'figures'/name, dpi=180)
    plt.close(fig)


def group_values(dataset, metric):
    values = []
    errors = []
    for group in GROUPS:
        step = lock['groups'][group]['selected_step']
        x = [dataset['models'][f'{group}_seed{seed}_step{step}']['summary'][metric] for seed in SEEDS]
        values.append(np.mean(x))
        errors.append(np.std(x))
    return values, errors


v = dev['value']
save(A, '01_value_mse.png', 'MC MSE', ['Train', 'OOF', 'Validation'],
     [v['train_mse'],v['oof_mse'],v['validation_mse']])
save(A, '02_label_variance.png', 'Label variance',
     ['Return S10','MC Adv S10','TD Adv S10','Return S2','MC Adv S2','TD Adv S2'],
     [dev['labels'][stride][label]['variance'] for stride in ('s10','s2')
      for label in ('mc_return','mc_advantage','td_advantage')])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, stride in zip(axes, ('s10', 's2')):
    for label in ('mc_return', 'mc_advantage', 'td_advantage'):
        ax.plot((0, 5, 25, 50, 75, 95, 100),
                dev['labels'][stride][label]['quantiles'], marker='o', label=label)
    ax.set(xlabel='Percentile', title=stride)
    ax.grid(alpha=.25)
axes[0].set_ylabel('Training label')
axes[1].legend()
fig.tight_layout()
fig.savefig(A/'figures/02_label_distributions.png', dpi=180)
plt.close(fig)
for index,metric,ylabel in [
    (4,'relative_mse','Relative Oracle MSE'),(5,'action_r2_macro','Action R² macro'),
    (6,'qd_spearman','Q-D Spearman macro'),(7,'qf_spearman','Q-F Spearman macro'),
    (8,'range_ratio','Learned / Oracle range'),
    (10,'failure_selection_gain','Failure selection gain'),
    (11,'max_minus_min_failure','Max minus Min failure rate')]:
    x,e = group_values(dev, metric)
    save(A,f'{index:02d}_{metric}_development.png',ylabel,GROUPS,x,e)
    x,e = group_values(final, metric)
    save(A,f'{index:02d}_{metric}_final.png',ylabel,GROUPS,x,e)
fig,ax=plt.subplots(figsize=(8,4.8))
for group in GROUPS:
    values=[]
    for step in (1000,3000,5000,10000):
        values.append(np.mean([dev['models'][f'{group}_seed{seed}_step{step}']['summary']['failure_selection_gain'] for seed in SEEDS]))
    ax.plot((1000,3000,5000,10000),values,marker='o',label=group)
for stride in ('s10', 's2'):
    values = [np.mean([dev['baselines'][f'mc_{stride}_seed{seed}_step{step}']['summary']['failure_selection_gain']
                       for seed in SEEDS]) for step in (1000,3000,5000,10000)]
    ax.plot((1000,3000,5000,10000), values, marker='x', linestyle='--', label=f'MC Q {stride}')
ax.set(xlabel='Training steps',ylabel='Development failure selection gain')
ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(A/'figures/03_training_curve.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for metric in ('random_failure_rate','max_failure_rate','min_failure_rate'):
    x,_=group_values(final,metric);ax.plot(GROUPS,x,marker='o',label=metric)
ax.set(ylabel='Failure rate');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(A/'figures/09_failure_rates.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for group in GROUPS:
    step=lock['groups'][group]['selected_step']
    q=np.mean([[item['oracle_qf'] for item in final['models'][f'{group}_seed{seed}_step{step}']['summary']['quantiles']] for seed in SEEDS],axis=0)
    ax.plot((1,2,3,4),q,marker='o',label=group)
ax.set(xlabel='Score quartile, low to high',ylabel='Oracle failure rate',xticks=(1,2,3,4));ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(A/'figures/12_score_quantiles.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for group in GROUPS:
    step=lock['groups'][group]['selected_step']
    y=[final['models'][f'{group}_seed{seed}_step{step}']['summary']['failure_selection_gain'] for seed in SEEDS]
    ax.plot(SEEDS,y,marker='o',label=group)
ax.set(xlabel='Seed',ylabel='Final failure selection gain');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(A/'figures/13_seed_stability.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
for ax,group in zip(axes.flat,GROUPS):
    step=lock['groups'][group]['selected_step']
    rows=[final['models'][f'{group}_seed{seed}_step{step}']['anchors'] for seed in SEEDS]
    anchor_ids=[row['anchor'] for row in rows[0]]
    matrix=np.array([[item['metrics']['max_minus_min_failure'] for item in row] for row in rows])
    image=ax.imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    ax.set(title=group,xticks=range(len(anchor_ids)),xticklabels=anchor_ids,
           yticks=range(len(SEEDS)),yticklabels=SEEDS)
    for i in range(len(SEEDS)):
        for j in range(len(anchor_ids)):
            ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=8)
fig.supxlabel('Historical Final anchor')
fig.supylabel('Seed')
fig.colorbar(image,ax=axes.ravel().tolist(),shrink=.8,label='Max minus Min failure rate')
fig.subplots_adjust(left=.08,right=.88,bottom=.1,top=.92,wspace=.15,hspace=.3)
fig.savefig(A/'figures/14_anchor_seed_direction.png',dpi=180)
plt.close(fig)

d={seed:{name:json.loads((ROOT/f'results/d_stride_seed{seed}/{name}').read_text())
         for name in ('d_stride10_metrics.json','d_stride2_metrics.json','early_intermediate_evaluation.json','stagnation_evaluation.json')}
   for seed in SEEDS}
save(B,'01_sample_counts.png','Training states',['Stride10','Stride2'],
     [d[1042]['d_stride10_metrics.json']['train_rows'],d[1042]['d_stride2_metrics.json']['train_rows']])
for number,metric in [(2,'bce'),(3,'auc')]:
    fig,ax=plt.subplots(figsize=(8,4.8))
    for stride in (10,2):
        for split in ('train','validation'):
            curves=[d[seed][f'd_stride{stride}_metrics.json']['curve'] for seed in SEEDS]
            steps=[row['step'] for row in curves[0]]
            y=np.mean([[row[split][metric] for row in curve] for curve in curves],axis=0)
            ax.plot(steps,y,marker='o',label=f'Stride{stride} {split}')
    ax.set(xlabel='Training steps',ylabel=metric.upper(),xscale='log');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(B/f'figures/{number:02d}_{metric}_curves.png',dpi=180);plt.close(fig)
for number,key,group in [(4,'state_auc','validation'),(5,'prefix_100_episode_auc','validation'),
                         (6,'state_auc','heldout'),(8,'saturation_fraction','heldout')]:
    labels=[];values=[];errors=[]
    for name in ('old','str10','str2'):
        labels.append(name)
        kind='intermediate' if group=='heldout' else 'query'
        x=[d[seed]['early_intermediate_evaluation.json'][name][group][kind][key] for seed in SEEDS]
        values.append(np.mean(x));errors.append(np.std(x))
    save(B,f'{number:02d}_{key}_{group}.png',key,labels,values,errors)
fig, ax = plt.subplots(figsize=(8, 4.8))
for name in ('old', 'str10', 'str2'):
    keys = ('prefix_1_episode_auc', 'prefix_50_episode_auc',
            'prefix_100_episode_auc', 'prefix_200_episode_auc', 'state_auc')
    values = [np.mean([d[seed]['early_intermediate_evaluation.json'][name]['validation']['query'][key]
                       for seed in SEEDS]) for key in keys]
    ax.plot(('Initial', '50', '100', '200', 'Full state'), values, marker='o', label=name)
ax.set(xlabel='Physical step prefix', ylabel='Validation AUC')
ax.legend();ax.grid(alpha=.25);fig.tight_layout()
fig.savefig(B/'figures/05_early_full_auc.png', dpi=180)
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for name in ('old','str10','str2'):
    curves=[d[seed]['stagnation_evaluation.json'][name]['time_curve'] for seed in SEEDS]
    for outcome in ('success','failure'):
        data = np.array([[row[outcome]['mean'] if row[outcome]['mean'] is not None else np.nan
                          for row in curve] for curve in curves], dtype=float)
        y=np.divide(np.nansum(data, axis=0), np.sum(np.isfinite(data), axis=0),
                    out=np.full(data.shape[1], np.nan), where=np.sum(np.isfinite(data), axis=0)>0)
        ax.plot(range(0,600,50),y,label=f'{name} {outcome}')
ax.set(xlabel='Physical step',ylabel='Mean D score');ax.legend(ncol=2);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(B/'figures/07_score_time_curve.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for name in ('old','str10','str2'):
    q=np.mean([d[seed]['early_intermediate_evaluation.json'][name]['heldout']['query']['score_quantiles'] for seed in SEEDS],axis=0)
    mid=np.mean([d[seed]['early_intermediate_evaluation.json'][name]['heldout']['intermediate']['score_quantiles'] for seed in SEEDS],axis=0)
    ax.plot((0,1,5,25,50,75,95,99,100),q,label=f'{name} query')
    ax.plot((0,1,5,25,50,75,95,99,100),mid,linestyle='--',label=f'{name} intermediate')
ax.set(xlabel='Percentile',ylabel='D score');ax.legend(ncol=2);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(B/'figures/09_query_intermediate_scores.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for name in ('old','str10','str2'):
    high=np.mean([d[seed]['stagnation_evaluation.json'][name]['high_motion']['mean'] for seed in SEEDS])
    low=np.mean([d[seed]['stagnation_evaluation.json'][name]['low_motion']['mean'] for seed in SEEDS])
    ax.plot(('high motion','low motion'),(high,low),marker='o',label=name)
ax.set(ylabel='Mean D score');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(B/'figures/10_motion_scores.png',dpi=180);plt.close(fig)
