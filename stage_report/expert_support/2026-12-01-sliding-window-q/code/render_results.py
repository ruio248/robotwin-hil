"""Render only observed sliding-Q results; refuse missing experiment artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dataset import BASE, OUT


def read(path): return json.loads(path.read_text())


def curves(stride):
    return [read(OUT/'training'/f'stride{stride}'/str(seed)/'curve.json')
            for seed in (1042,2042,3042)]


def plot_line(path,x,y,labels,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(6,4))
    for values,label in zip(y,labels): ax.plot(x,values,marker='o',label=label)
    ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)


def main():
    required=[OUT/'datasets/d100_stride2_statistics.json',OUT/'datasets/d100_stride2.npz',
              OUT/'REWARD_AUDIT.json',
              OUT/'oracle_development_evaluation.json',OUT/'oracle_selection_lock.json']
    for seed in (1042,2042,3042):
        required.append(OUT/'training/stride2'/str(seed)/'curve.json')
    absent=[str(path) for path in required if not path.is_file()]
    if absent: raise FileNotFoundError('Missing real data; no plots made: '+', '.join(absent))
    stats=read(required[0]); oracle=read(required[3]); lock=read(required[4])
    trials=curves(2)
    baseline=[read(BASE/'jg_runs/sarsa/100'/str(seed)/'curve.json')
              for seed in (1042,2042,3042)]
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,4))
    ax.bar(['Stride 10','Stride 2'],[stats['original_query_transitions'],stats['training_transitions']])
    ax.set_ylabel('Training transitions');fig.tight_layout()
    fig.savefig(figdir/'transition_count.png',dpi=180);plt.close(fig)
    steps=[row['step'] for row in trials[0]]
    plot_line(figdir/'train_validation_mc_mse.png',steps,
              [np.mean([[row[metric]['mc_mse'] for row in trial] for trial in trials],axis=0)
               for metric in ('train_original','train_all','validation')] +
              [np.mean([[row[metric]['mc_mse'] for row in trial] for trial in baseline],axis=0)
               for metric in ('train','validation')],
              ['Sliding train original queries','Sliding train all windows',
               'Sliding fixed validation','Baseline train original queries',
               'Baseline fixed validation'],
              'Q updates','MC MSE')
    names=[f'stride{stride}/seed{seed}/step10000' for stride in (10,2)
           for seed in (1042,2042,3042)]
    models=oracle['models']
    if not all(name in models for name in names): raise ValueError('Oracle is missing step10k models')
    for key,filename,ylabel in [('oracle_mse','oracle_mse.png','Absolute Oracle Q MSE'),
                                ('relative_mse','relative_oracle_mse.png','Relative Oracle Q MSE'),
                                ('spearman','oracle_spearman.png','Per-anchor Spearman')]:
        y=[[models[f'stride{stride}/seed{seed}/step10000']['summary'][key]
            for seed in (1042,2042,3042)] for stride in (10,2)]
        fig,ax=plt.subplots(figsize=(6,4))
        for i,values in enumerate(y):
            ax.scatter(np.full(3,i)+np.array([-.08,0,.08]),values,color=('tab:blue','tab:orange')[i])
        ax.plot([0,1],[np.mean(y[0]),np.mean(y[1])],marker='o',color='black')
        ax.set_xticks([0,1],['Stride 10','Stride 2']);ax.set_ylabel(ylabel);ax.grid(alpha=.25)
        fig.tight_layout();fig.savefig(figdir/filename,dpi=180);plt.close(fig)
    model=models[lock['sliding_model_key']]
    oracle_data=read(OUT/'oracle_development_evaluation.json')
    # Candidate values are taken from the same frozen Oracle continuation files.
    sys_path=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130')
    import sys
    sys.path.insert(0,str(sys_path))
    from evaluate_oracle import load_anchor
    items=[load_anchor(anchor) for anchor in oracle_data['anchors']]
    fig,ax=plt.subplots(figsize=(6,4))
    for item in items:
        seed=str(item['anchor']['scene_seed'])
        ax.scatter(item['returns'].mean(1),model['q_scores'][seed],s=12,label=seed)
    ax.set_xlabel('Oracle Q-D');ax.set_ylabel('Learned Q');ax.legend(fontsize=7)
    ax.set_title(lock['sliding_model_key'])
    fig.tight_layout();fig.savefig(figdir/'learned_vs_oracle_scatter.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(len(items),1,figsize=(9,max(4,2*len(items))),sharex=True)
    for ax,item in zip(np.atleast_1d(axes),items):
        seed=str(item['anchor']['scene_seed'])
        order=np.argsort(item['returns'].mean(1))
        ax.plot(np.arange(32),item['returns'].mean(1)[order],label='Oracle Q-D')
        ax.plot(np.arange(32),np.asarray(model['q_scores'][seed])[order],label='Learned Q')
        ax.set_title(seed);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[-1].set_xlabel('Candidates ordered by Oracle Q-D')
    fig.tight_layout();fig.savefig(figdir/'intra_state_candidate_ranking.png',dpi=180);plt.close(fig)
    with np.load(OUT/'datasets/d100_stride2.npz') as source:
        values=source['reward']; original=source['original']
    fig,ax=plt.subplots(figsize=(6,4))
    bins=np.linspace(0,1,41)
    ax.hist(values[original],bins=bins,density=True,alpha=.55,label='Original query rows')
    ax.hist(values[~original],bins=bins,density=True,alpha=.55,label='New intermediate rows')
    ax.set_xlabel('Frozen D score at reached state');ax.set_ylabel('Density')
    ax.legend();fig.tight_layout()
    fig.savefig(figdir/'d_score_query_vs_intermediate.png',dpi=180);plt.close(fig)
    print(f'Rendered eight figures under {figdir}')


if __name__=='__main__': main()
