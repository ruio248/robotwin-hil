"""Standalone, same-host scientific plots from completed trajectories."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from report import LABEL

def figures(stats,cohorts,pairs,trend,stages,oracle,report):
    paths=report/'figures';paths.mkdir(exist_ok=True)
    modes=list(stats); color=dict(zip(modes,['#617180','#37668c','#be622e','#28816c','#ad8050','#695e92']))
    def axes(title,ylabel,figsize=(8.1,4.4)):
        fig,ax=plt.subplots(figsize=figsize,layout='constrained')
        ax.set(title=title,ylabel=ylabel);ax.grid(axis='y',alpha=.18);return fig,ax
    def finish(fig,name):
        fig.savefig(paths/f'{name}.png',dpi=165);plt.close(fig)
    def labels(ax,order):ax.set_xticks(range(len(order)),[LABEL[m] for m in order],rotation=17,ha='right')
    fig,ax=axes('JG · Closed-loop task success (100 paired scenes per method)','Success rate (%)')
    for x,m in enumerate(modes):
        v=100*stats[m]['rate'];lo,hi=np.array(stats[m]['ci95'])*100
        ax.errorbar(x,v,yerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='o',color=color[m],capsize=4)
    ax.set_ylim(0,100);labels(ax,modes);finish(fig,'01_success')
    policy=['max','min','top4','top8']
    fig,ax=axes('JG · Failure-rate difference versus Random-32','Failure selection gain (pp)')
    for x,m in enumerate(policy):
        p=pairs[m+'_vs_random'];v=100*p['estimate'];lo,hi=np.array(p['ci95'])*100
        ax.errorbar(x,v,yerr=[[max(v-lo,0)],[max(hi-v,0)]],fmt='o',color=color[m],capsize=4)
    ax.axhline(0,color='gray',linewidth=.8);labels(ax,policy);finish(fig,'02_closed_fsg')
    fig,ax=axes('JG · Failure selection across candidate set sizes','Failure selection gain (pp)')
    xs=[1,4,8];methods=['max','top4','top8'];values=[100*pairs[m+'_vs_random']['estimate'] for m in methods]
    ax.plot(xs,values,'o-',color=color['top8']);ax.axhline(0,color='gray',linewidth=.8)
    ax.set(xticks=xs,xlabel='Size of highest-Q set');finish(fig,'03_fsg_by_k')
    fig,ax=axes('JG · Paired outcomes relative to Random-32','Discordant scene count')
    x=np.arange(len(policy))
    ax.bar(x-.19,[pairs[m+'_vs_random']['first_only'] for m in policy],width=.38,label='Method failed, Random succeeded',color='#bd6a45')
    ax.bar(x+.19,[pairs[m+'_vs_random']['second_only'] for m in policy],width=.38,label='Method succeeded, Random failed',color='#477d91')
    labels(ax,policy);ax.legend();finish(fig,'04_paired_transitions')
    fig,ax=axes('JG · Realized discounted discriminator returns','Discounted return')
    ax.boxplot([[e['discounted_return'] for e in cohorts[m]] for m in modes],positions=range(len(modes)),showfliers=True)
    labels(ax,modes);finish(fig,'05_returns')
    fig,axs=plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
    keys=['q_selected','q_range','reward','q_minus_realized','mean_arm_motion','lifted']
    yl=['Selected Q','Candidate Q range','Reached-state reward','Selected Q − realized return','Arm joint RMS (rad)','Shoes lifted so far']
    for ax,k,title in zip(axs.flat,keys,yl):
        for m in modes:
            if m=='native' and k=='q_range':continue
            xx=sorted(map(int,trend[m]));ax.plot([.1+.2*i for i in xx],[trend[m][str(i)][k] for i in xx],'.-',label=LABEL[m],color=color[m])
        ax.set(xlabel='Fraction of actual episode length',ylabel=title);ax.grid(alpha=.15)
    axs[0,0].legend(fontsize=7);fig.suptitle('JG · Within-episode progress quintiles');finish(fig,'06_trajectory')
    fig,ax=axes('JG · Low-motion frames per episode','Low-motion fraction (%)')
    ax.boxplot([[100*e['low_motion'] for e in cohorts[m]] for m in modes],positions=range(len(modes)));labels(ax,modes);finish(fig,'07_motion')
    def stacked(name,series,items,title,ylabel):
        fig,ax=axes(title,ylabel,(10,5.2));outer=np.zeros(len(modes))
        for i,key in enumerate(items):
            vals=np.array([series[m].get(key,0) for m in modes],dtype=float)
            ax.bar(range(len(modes)),vals,bottom=outer,label=key.replace('_',' '),color=plt.cm.tab20(i%20));outer+=vals
        labels(ax,modes);ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=8)
        finish(fig,name)
    fails={m:stats[m]['failure_types'] for m in modes}
    stacked('08_failure_modes',fails,sorted(set().union(*(v.keys() for v in fails.values()))),'JG · Terminal failure type','Failed episodes')
    sts={m:{k:100*v/sum(stages[m].values()) for k,v in stages[m].items()} for m in modes}
    stacked('09_task_stages',sts,['approach','gripper_contact','lift','transport','placement','release','success'],'JG · Stage at reached decision states','Share of decisions (%)')
    fig,ax=axes('Offline oracle versus same-host JG closed loop','Failure selection gain (pp)')
    x=np.arange(3);width=.25
    for off,key,name,c in [(-1,'development','Development oracle','#8eaaa9'),(0,'final','Historical Final oracle','#547975'),(1,'closed','JG closed loop','#a45435')]:
        vals=[100*(pairs[m+'_vs_random']['estimate'] if key=='closed' else oracle[m][key]) for m in methods]
        ax.bar(x+off*width,vals,width,label=name,color=c)
    ax.axhline(0,color='gray',linewidth=.8);labels(ax,methods);ax.legend();finish(fig,'10_oracle_vs_closed')
