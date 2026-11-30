"""Figures 2–6 from measured development/final Oracle and D50/D100 Q checkpoints."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
METHODS=('sarsa','mc','td5','iql')
LABEL={'sarsa':'SARSA','mc':'MC','td5':'5-step TD','iql':'IQL-style'}
SEEDS=(1042,2042,3042)
STEPS=(1000,3000,5000,10000)
data=json.loads((ROOT/'development_evaluation.json').read_text())
assert data['stage']=='development' and len(data['anchors'])==8
final_data=json.loads((ROOT/'final_evaluation.json').read_text())
assert final_data['stage']=='final' and len(final_data['anchors'])==4
models=data['models']


def model_key(method,size,seed,step):
    return f'{method}/D{size}/seed{seed}/step{step}'


def chosen(method,size):
    curves=[json.loads((ROOT/'jg_runs'/method/str(size)/str(seed)/'curve.json').read_text())
            for seed in SEEDS]
    means={step:np.mean([next(row for row in c if row['step']==step)
                         ['validation']['mc_mse'] for c in curves]) for step in STEPS}
    step=min(means,key=means.get)
    errors=[next(row for row in c if row['step']==step)['validation']['mc_mse'] for c in curves]
    seed=SEEDS[int(np.argmin(errors))]
    return step,seed,means[step]


for method in METHODS:
    for size in (50,100):
        step,seed,_=chosen(method,size)
        assert all(model_key(method,size,s,step) in models for s in SEEDS)


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=180)
    fig.savefig(OUT/f'{name}.pdf')
    plt.close(fig)


# Figure 2: one validation-selected seed per method and data size.
fig,axes=plt.subplots(2,4,figsize=(17,8),layout='constrained')
anchors=data['anchors']
colors=plt.get_cmap('tab10')
for row,size in enumerate((50,100)):
    for col,method in enumerate(METHODS):
        step,seed,_=chosen(method,size)
        m=models[model_key(method,size,seed,step)]
        ax=axes[row,col]
        for index,anchor in enumerate(anchors):
            scene=str(anchor['scene_seed'])
            x=data['oracle'][scene]['q_d']
            y=m['q_scores'][scene]
            ax.scatter(x,y,s=12,alpha=.65,color=colors(index),
                       label=scene if row==0 and col==0 else None)
        low=min(ax.get_xlim()[0],ax.get_ylim()[0]);high=max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([low,high],[low,high],color='gray',ls='--',lw=1)
        ax.set_title(f'{LABEL[method]} · D{size} · {step//1000}k · seed {seed}')
        ax.set_xlabel('Oracle Q-D');ax.set_ylabel('Learned Q');ax.grid(alpha=.2)
axes[0,0].legend(title='scene seed',fontsize=7,loc='best')
fig.suptitle('Learned Q versus empirical Oracle Q-D · validation-selected checkpoints')
save(fig,'Figure2_learned_vs_oracle')


# Figure 3: all twelve anchors, same Oracle-sorted candidate order.
lock=json.loads((ROOT/'selection_lock.json').read_text())
selected_cell=lock['selected']
method=selected_cell['method']
size=selected_cell['data_size']
step=selected_cell['checkpoint_step']
seed=selected_cell['selected_seed']
assert lock['model_key']==model_key(method,size,seed,step)
selected=models[lock['model_key']]
selected_final=final_data['models'][lock['model_key']]
all_anchors=[('development',anchor,data,selected) for anchor in anchors]
all_anchors += [('final',anchor,final_data,selected_final) for anchor in final_data['anchors']]
fig,axes=plt.subplots(12,2,figsize=(12,30),layout='constrained')
for row,(split,anchor,stage_data,stage_model) in enumerate(all_anchors):
    scene=str(anchor['scene_seed'])
    oracle=np.asarray(stage_data['oracle'][scene]['q_d'])
    learned=np.asarray(stage_model['q_scores'][scene])
    order=np.argsort(oracle,kind='stable')
    for col,center in enumerate((False,True)):
        ax=axes[row,col]
        a=oracle-oracle.mean() if center else oracle
        b=learned-learned.mean() if center else learned
        ax.plot(np.arange(32),a[order],label='Oracle Q-D',lw=2)
        ax.plot(np.arange(32),b[order],label='Learned Q',lw=1.5)
        ax.set_title(f'{scene} · {split} · query {anchor["query_index"]} · '+('centered' if center else 'raw'))
        ax.set_xlabel('candidate rank under Oracle Q-D');ax.grid(alpha=.2)
axes[0,0].legend()
fig.suptitle(f'Within-anchor candidate ranking · locked {LABEL[method]} D{size}, {step//1000}k, seed {seed}')
save(fig,'Figure3_candidate_ranking')


# Figure 4: Oracle metrics as a function of Q training updates, for both datasets.
metric_spec=(('oracle_mse','Oracle MSE ↓'),('relative_mse','Relative MSE ↓'),
             ('spearman','Within-state Spearman ↑'),('selection_regret','Selection regret ↓'))
fig,axes=plt.subplots(2,4,figsize=(20,9),layout='constrained')
for row,size in enumerate((50,100)):
    for col,(key,title) in enumerate(metric_spec):
        ax=axes[row,col]
        for method in METHODS:
            vals=np.asarray([[models[model_key(method,size,seed,step)]['summary'][key]
                              for step in STEPS] for seed in SEEDS],dtype=float)
            line,=ax.plot(STEPS,np.nanmean(vals,axis=0),marker='o',label=LABEL[method])
            ax.fill_between(STEPS,np.nanmin(vals,axis=0),np.nanmax(vals,axis=0),
                            color=line.get_color(),alpha=.15)
        ax.set_title(f'D{size} · {title}')
        ax.set_xlabel('Q updates');ax.grid(alpha=.2)
        ax.set_xticks(STEPS);ax.set_xticklabels(('1k','3k','5k','10k'))
axes[0,0].legend()
fig.suptitle('Development Oracle metrics versus Q training steps · three training seeds')
save(fig,'Figure4_oracle_metrics_vs_steps')


# Figure 5: data scaling at the checkpoint chosen by validation MC MSE.
metric_spec=(('mc_mse','Validation MC MSE ↓'),('oracle_mse','Oracle MSE ↓'),
             ('relative_mse','Relative MSE ↓'),('spearman','Within-state Spearman ↑'),
             ('selection_gain','Selection gain ↑'))
fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
for ax,(key,title) in zip(axes.flat,metric_spec):
    for method in METHODS:
        vals=[]
        for size in (50,100):
            step,_,val=chosen(method,size)
            if key=='mc_mse':
                values=[next(row for row in json.loads(
                    (ROOT/'jg_runs'/method/str(size)/str(seed)/'curve.json').read_text())
                    if row['step']==step)['validation']['mc_mse'] for seed in SEEDS]
            else:
                values=[models[model_key(method,size,seed,step)]['summary'][key]
                        for seed in SEEDS]
            vals.append(values)
        arr=np.asarray(vals,dtype=float)
        line,=ax.plot((50,100),np.nanmean(arr,axis=1),marker='o',label=LABEL[method])
        ax.fill_between((50,100),np.nanmin(arr,axis=1),np.nanmax(arr,axis=1),
                        color=line.get_color(),alpha=.15)
    ax.set_title(title);ax.set_xticks((50,100));ax.set_xlabel('Autonomous SFT episodes')
    ax.grid(alpha=.2)
axes[0,0].legend();axes.flat[-1].axis('off')
fig.suptitle('D50 versus D100 · validation-selected step, three training seeds')
save(fig,'Figure5_data_scaling')


# Figure 6: return and failure oracles from all twelve anchors, with cross-half check.
fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
all_oracle_anchors=[('development',anchor,data) for anchor in anchors]
all_oracle_anchors += [('final',anchor,final_data) for anchor in final_data['anchors']]
all_colors=plt.get_cmap('tab20')
for index,(split,anchor,stage_data) in enumerate(all_oracle_anchors):
    scene=str(anchor['scene_seed'])
    o=stage_data['oracle'][scene]
    marker='o' if split=='development' else '^'
    axes[0].scatter(o['q_d'],o['q_f'],s=16,alpha=.6,color=all_colors(index),
                    marker=marker,label=f'{scene} ({split})')
    axes[1].scatter(o['q_d_first4'],o['q_f_second4'],s=16,alpha=.6,
                    color=all_colors(index),marker=marker)
    axes[2].scatter(o['q_d_second4'],o['q_f_first4'],s=16,alpha=.6,
                    color=all_colors(index),marker=marker)
for ax,title in zip(axes,('Same eight continuations',
                          'Q-D first four vs Q-F second four',
                          'Q-D second four vs Q-F first four')):
    ax.set_title(title);ax.set_xlabel('Oracle Q-D');ax.set_ylabel('Empirical failure probability')
    ax.set_ylim(-.05,1.05);ax.grid(alpha=.2)
axes[0].legend(title='scene seed',fontsize=7)
fig.suptitle('Discriminator return versus observed failure risk · all twelve anchors')
save(fig,'Figure6_qd_vs_qf')
print('Wrote Figures 2–6 to',OUT)
