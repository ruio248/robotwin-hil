"""Figure 1: measured train/validation MC MSE across methods and data sizes."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
METHODS=('sarsa','mc','td5','iql')
LABELS={'sarsa':'SARSA','mc':'MC regression','td5':'5-step TD','iql':'IQL-style τ=0.5'}
SEEDS=(1042,2042,3042)

available=[]
for size in (50,100):
    if all((ROOT/'jg_runs'/method/str(size)/str(seed)/'curve.json').is_file()
           for method in METHODS for seed in SEEDS):
        available.append(size)
assert available
fig,axes=plt.subplots(2,len(available),figsize=(7*len(available),8),squeeze=False,
                      sharex='col',layout='constrained')
for column,size in enumerate(available):
    for method in METHODS:
        curves=[json.loads((ROOT/'jg_runs'/method/str(size)/str(seed)/'curve.json').read_text())
                for seed in SEEDS]
        steps=np.array([row['step'] for row in curves[0]])
        assert all([row['step'] for row in curve]==steps.tolist() for curve in curves)
        for row,split in enumerate(('train','validation')):
            values=np.array([[point[split]['mc_mse'] for point in curve] for curve in curves])
            mean=values.mean(0)
            line,=axes[row,column].plot(steps,mean,marker='o',label=LABELS[method])
            axes[row,column].fill_between(steps,values.min(0),values.max(0),
                                          color=line.get_color(),alpha=.15)
    for row,split in enumerate(('train','validation')):
        ax=axes[row,column]
        ax.set_title(f'D{size} · {split.capitalize()} MC MSE')
        if split=='train':
            ax.set_yscale('log')
        ax.set_ylabel('MC MSE' + (' (log scale)' if split=='train' else ''))
        ax.grid(alpha=.25)
        ax.set_xticks((1000,3000,5000,10000))
        ax.set_xticklabels(('1k','3k','5k','10k'))
    axes[1,column].set_xlabel('Q updates')
axes[0,0].legend(loc='best',fontsize=9)
fig.suptitle('Offline Q learning curves · three training seeds, min–max band')
out=ROOT/'figures'
out.mkdir(exist_ok=True)
fig.savefig(out/'Figure1_learning_curves.png',dpi=180)
fig.savefig(out/'Figure1_learning_curves.pdf')
print(out/'Figure1_learning_curves.png')
