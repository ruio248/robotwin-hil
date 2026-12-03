"""Build the independent report from immutable measurements. Run from the repo root."""
import math
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import MODELS,OLD,REPORT,ROOT,SEEDS,data,save,sha

METHODS=['historical_5k','matched_mc']+[f'{direction}_{w:g}' for direction in ('negative','positive') for w in (.01,.1,.5,1.)]
META={'historical_5k':'Historical MC 5k','matched_mc':'Matched MC 10k',**{m:('EGR−' if m.startswith('negative') else 'EGR+')+' λ='+m.split('_')[1] for m in METHODS[2:]}}
SPLITS=('development','final')
TITLE=('Development · 8 anchors','Historical Final · 4 anchors')
COL={'positive':'#007c83','negative':'#ab4c26','matched_mc':'#404b56'}
M4=('qd_spearman','qf_spearman','failure_selection_gain','max_minus_min_failure')
def mean(values):
    a=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(a)) if a else None

def svalue(v,n=3):return 'NaN' if v is None else f'{v:.{n}f}'

def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def run():
    summ=data(REPORT/'ORACLE_SUMMARY.json')
    prim={(r['method'],r['split']):r['metrics'] for r in summ if r['step']==(5000 if r['method']=='historical_5k' else 10000)}
    def value(m,s,k):return prim[m,s][k]['mean']
    def cell(m,s,k,scale=1):
        item=prim[m,s][k]; v=item['mean']; sd=item['std']
        return svalue(v*scale if v is not None else None)+((' ± '+svalue(scale*sd)) if sd is not None else '')
    models=data(REPORT/'CHECKPOINT_MANIFEST.json')
    curves=data(REPORT/'FIT_AND_GRADIENTS.json')
    geom=data(REPORT/'GEOMETRY_SUMMARY.json')
    clock=data(REPORT/'TIME_ALIGNMENT.json')
    src=data(REPORT/'EXPERT_SOURCE_ROWS.json')
    gate=data(REPORT/'PHASE6_GATE.json')
    figdir=REPORT/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    images=[]
    def fig(name,title,draw,panels=2):
        f,axs=plt.subplots(1,panels,figsize=(5.1*panels,3.6),squeeze=False)
        draw(axs[0]);f.suptitle(title);f.tight_layout();f.savefig(figdir/(name+'.png'),bbox_inches='tight');plt.close(f);images.append((name,title))
    def line(ax,x,y,label,color=None):
        ax.plot(x,y,'o-',label=label,color=color,markersize=4);ax.grid(axis='y',alpha=.18)
    core=['matched_mc','negative_0.1','positive_0.1']
    def directions(axs):
        for ax,s,t in zip(axs,SPLITS,TITLE):
            x=np.arange(3); ax.bar(x-.17,[100*value(m,s,'failure_selection_gain') for m in core],.34,label='FSG')
            ax.bar(x+.17,[100*value(m,s,'max_minus_min_failure') for m in core],.34,label='Max−Min')
            ax.axhline(0,lw=.6,color='black');ax.set(xticks=x,xticklabels=['MC','EGR−','EGR+'],ylabel='Percentage points',title=t);ax.legend()
    fig('01_direction','Direction ablation at λ=0.1',directions)
    def weights(axs,metrics):
        for ax,s,t in zip(axs,SPLITS,TITLE):
            for d in ('negative','positive'):
                for k in metrics:
                    vals=[value('matched_mc',s,k)]+[value(f'{d}_{v:g}',s,k) for v in (.01,.1,.5,1.)]
                    ax.plot(range(5),[100*x if k=='failure_selection_gain' else x for x in vals],marker='o',color=COL[d],linestyle='--' if k=='qd_spearman' else '-',label=('EGR−' if d=='negative' else 'EGR+')+' '+{'failure_selection_gain':'FSG','qd_spearman':'Q-D','qf_spearman':'Q-F'}[k])
            ax.set(xticks=range(5),xticklabels=['0','.01','.1','.5','1'],xlabel='Geometry weight',title=t,ylabel='Percentage points' if len(metrics)==1 else 'Within-anchor Spearman ρ');ax.legend()
    fig('02_weight_fsg','Failure selection across the fixed grid',lambda a:weights(a,['failure_selection_gain']))
    fig('03_weight_rho','Ranking by geometry weight',lambda a:weights(a,['qd_spearman','qf_spearman']))
    steps=[1000,3000,5000,10000]
    def diag(axs,source,measures):
        for ax,(title,fn) in zip(axs,measures):
            for m in core:
                y=[mean([fn(r) for r in source if r['method']==m and r['step']==st]) for st in steps]
                if any(v is not None for v in y):line(ax,steps,y,META[m],COL[m.split('_')[0] if m!='matched_mc' else m])
            ax.set(xlabel='Training step',title=title);ax.legend()
    fig('04_mc_fit','MC return fitting error',lambda a:diag(a,curves,[('Training RMSE',lambda r:r['train']['mc_rmse']),('Validation RMSE',lambda r:r['validation']['mc_rmse'])]))
    fig('05_geometry','Geometry learned on 20 held-out expert episodes',lambda a:diag(a,geom,[('Raw Q: farther action ranked higher',lambda r:r['stages']['all']['raw_far_higher_accuracy']),('Q vs. expert distance (ρ)',lambda r:r['stages']['all']['rho'])]))
    def cosine(axs):
        for ax,d in zip(axs,('negative','positive')):
            for v in (.01,.1,.5,1.):
                line(ax,steps,[mean([r['gradient']['cosine'] for r in curves if r['method']==f'{d}_{v:g}' and r['step']==st]) for st in steps],f'λ={v:g}')
            ax.set(title=d.capitalize(),xlabel='Training step',ylabel='Gradient cosine');ax.axhline(0,color='black',lw=.6);ax.legend()
    fig('06_gradients','MC and geometry gradients on the same fixed diagnostic batch',cosine)
    def selection_plot(axs,keys,labels,ytitle):
        for ax,s,t in zip(axs,SPLITS,TITLE):
            for m in core:line(ax,labels,[100*value(m,s,k) for k in keys],META[m])
            ax.set(title=t,ylabel=ytitle);ax.legend()
    tk=['bottom1_gain','bottom4_gain','bottom8_gain','top8_gain','top4_gain','top1_gain']
    fig('07_topk','Failure selection across ranks',lambda a:selection_plot(a,tk,['B1','B4','B8','T8','T4','T1'],'Gain over random (pp)'))
    fig('08_quartiles','Observed failure by candidate Q quartile',lambda a:selection_plot(a,[f'quartile{i}' for i in range(1,5)],['Lowest','Q2','Q3','Highest'],'Empirical failure (%)'))
    primary=[e for e in models if e['step']==(5000 if e['method']=='historical_5k' else 10000)]
    detailed={}
    for e in primary:
        detailed[e['method'],e['seed']]=data(REPORT/'scores'/e['method']/str(e['seed'])/f"{e['step']}.json")['anchors']
    def heat(axs):
        for ax,s,t in zip(axs,SPLITS,TITLE):
            base=[r for r in detailed['matched_mc',2042] if r['split']==s];ms=METHODS[2:]
            def gain(m,seed,sid):return next(r['failure_selection_gain'] for r in detailed[m,seed] if r['scene_seed']==sid)
            mat=np.array([[100*mean([gain(m,z,b['scene_seed'])-gain('matched_mc',z,b['scene_seed']) for z in SEEDS]) for b in base] for m in ms])
            im=ax.imshow(mat,vmin=-100,vmax=100,cmap='RdBu_r',aspect='auto');ax.set(yticks=range(len(ms)),yticklabels=[META[m] for m in ms],xticks=range(len(base)),xticklabels=[str(r['scene_seed']) for r in base],title=t);ax.tick_params(axis='x',rotation=45);ax.figure.colorbar(im,ax=ax,label='Δ FSG (pp)')
    fig('09_anchor','Paired FSG difference from matched MC',heat)
    def splitplot(axs):
        for ax,s,t in zip(axs,SPLITS,TITLE):
            for m in core:line(ax,['First 4','Last 4'],[100*value(m,s,f'half{i}_top1_gain') for i in (1,2)],META[m])
            ax.set(title=t,ylabel='Fixed-selection FSG (pp)');ax.legend()
    fig('10_split','Continuation split-half stability',splitplot)
    def timings(axs):
        for ax,sp in zip(axs,('train','test')):
            o=[r for r in clock['observations'] if r['split']==sp]
            ax.scatter([r['expert_displacement'] for r in o],[r['candidate_displacement'] for r in o],alpha=.7,s=14)
            ax.set(xlabel='Expert H10 displacement (joint rad, L2)',ylabel='K32 mean displacement (joint rad, L2)',title=f'{sp.capitalize()} · {len(o)} episodes')
    fig('11_time','Action displacement in native index units',timings)
    text=['# Shoes MC + EGR tables','Each checkpoint was fixed before scoring. Correlations are averaged within split after computing them separately for each anchor. Error bars in tables use the sample standard deviation across training seeds.']
    for sp,title in zip(SPLITS,TITLE):
        text.extend(['## '+title,table(['Model','ρ Q-D','ρ Q-F','FSG (pp)','Max−Min (pp)'],[[META[m],*[cell(m,sp,k,100 if k in M4[2:] else 1) for k in M4]] for m in METHODS]),
            '### Top and bottom selection gains (percentage points)',table(['Model',*tk],[[META[m],*[cell(m,sp,k,100) for k in tk]] for m in METHODS]),
            '### Sensitivity and quartile failure',table(['Model','Q SD','Range','Range / target SD','Centered variance','Action R²','Action gradient','ρ(‖Δa‖, abs ΔQ)','Quartile 1','Quartile 2','Quartile 3','Quartile 4'],[[META[m],*[cell(m,sp,k) for k in ('q_std','learned_q_range','spread_fixed_scale','q_variance','action_r2','action_gradient_norm','action_distance_abs_q_difference','quartile1','quartile2','quartile3','quartile4')]] for m in METHODS]),
            '### Fixed learned selection by continuation half',table(['Model','FSG 1','FSG 2','Max−Min 1','Max−Min 2','Top4 1','Top4 2','Top8 1','Top8 2'],[[META[m],*[cell(m,sp,f'half{i}_{k}',100) for k in ('top1_gain','max_minus_min','top4_gain','top8_gain') for i in (1,2)]] for m in METHODS])])
        text.extend(['### Split-half oracle reliability',table(['QD halves','QF halves','QD1 vs QF2','QD2 vs QF1'],[[cell('matched_mc',sp,k) for k in ('oracle_qd_halves_spearman','oracle_qf_halves_spearman','first_qd_second_qf_spearman','second_qd_first_qf_spearman')]]),
            '### Cross-fitted oracle gains',table(['Selection','Evaluation','Select half 1 / evaluate 2','Select half 2 / evaluate 1'],[[x,y,*[cell('matched_mc',sp,f'cross{side}_{x}_{y}_top1_gain') for side in ('12','21')]] for x in ('QD','QF') for y in ('QD','QF')])])
    (REPORT/'TABLES.md').write_text('\n\n'.join(text)+'\n')
    for p in (ROOT/'logs').glob('*.log'):
        dest=REPORT/'logs'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
    runs=[data(p) for p in MODELS.glob('*/*/complete.json')]
    save(REPORT/'RESOURCE_MANIFEST.json',dict(completed_training_runs=len(runs),training_gpu_hours=sum(r['gpu_wall_seconds'] for r in runs)/3600,training_gpu_hour_definition='sum of active per-run elapsed training and checkpoint diagnostic time on one dedicated GPU',training_environment_interactions=0,oracle_new_rollouts=0,reused_oracle_branches=3072,offline_analysis=data(REPORT/'ANALYSIS_COST.json'),source_sync=dict(archive_payload_bytes=296172012,archive_rsync_sent=296453708,archive_rsync_received=61576,archive_sync_approx_seconds=185,render_sync_sent=27950292,render_sync_received=7767,encoder_payload_bytes=(ROOT/'parity/resnet18-f37072fd.pth').stat().st_size,small_source_probe_transfers_unmetered=True),formal_closed_loop_episodes=gate['official_episodes'],parity_probe_seconds=sum(v['seconds'] for v in gate['processes'].values())))
    report=['# Shoes MC Q + EGR mechanism study','Fixed 10,000-step results on 8 development and 4 historical final scenes. The 5k historical reference uses seed 2042 only. Positive raw Q denotes higher discounted discriminator failure tendency. FSG uses observed continuation failures.','[中文研究结论](研究结论.md) · [Protocol](PROTOCOL.md) · [Full quantitative tables](TABLES.md) · [Per-anchor and candidate scores](scores/) · [Resource use](RESOURCE_MANIFEST.json)']
    for sp,title in zip(SPLITS,TITLE):
        report+=['## '+title,table(['Model','ρ Q-D','ρ Q-F','FSG (pp)','Max−Min (pp)'],[[META[m],*[cell(m,sp,k,100 if k in M4[2:] else 1) for k in M4]] for m in METHODS])]
    report+=['## Interpretation']
    for m in core[1:]:
        fits=[r for r in curves if r['method']==m and r['step']==10000]
        base=[r for r in curves if r['method']=='matched_mc' and r['step']==10000]
        stages=[r['stages'] for r in geom if r['method']==m and r['step']==10000]
        report += [f"{META[m]} yields development / final FSG {100*value(m,'development','failure_selection_gain'):.1f} / {100*value(m,'final','failure_selection_gain'):.1f} pp. Holdout expert Q–distance ρ is {mean([r['all']['rho'] for r in stages]):.3f}. The val−train RMSE gap is {mean([r['gap_rmse'] for r in fits]):.3f} versus {mean([r['gap_rmse'] for r in base]):.3f} for matched MC. Fixed-batch gradient cosine at 10k is {mean([r['gradient']['cosine'] for r in fits]):.3f}."]
    def delta(m,s):return 100*(value(m,s,'failure_selection_gain')-value('matched_mc',s,'failure_selection_gain'))
    report += ['Across the registered grid, the following are changes in FSG relative to matched MC. The four historical final scenes are descriptive only.',table(['Weight','EGR− dev / final Δ (pp)','EGR+ dev / final Δ (pp)'],[[str(v),*[f"{delta(f'{d}_{v:g}','development'):+.1f} / {delta(f'{d}_{v:g}','final'):+.1f}" for d in ('negative','positive')]] for v in (.01,.1,.5,1.)])]
    for sp in SPLITS:
        m='negative_0.1'; samples=[r for r in detailed[m,2042] if r['split']==sp]
        report += [f"{sp.capitalize()} EGR− λ=.1 ranks an extreme with FSG {100*value(m,sp,'top1_gain'):+.1f} pp, top four {100*value(m,sp,'top4_gain'):+.1f} and top eight {100*value(m,sp,'top8_gain'):+.1f}. First/second continuation halves give {100*value(m,sp,'half1_top1_gain'):+.1f} / {100*value(m,sp,'half2_top1_gain'):+.1f} pp for identical selected actions. {sum(not r['qf_constant'] for r in samples)}/{len(samples)} anchors have a defined Q-F correlation."]
    anchor_rows=[]
    for e in primary:
        for a in detailed[e['method'],e['seed']]:
            anchor_rows.append([META[e['method']],e['seed'],a['split'],a['scene_seed'],svalue(a['qd_spearman']),svalue(a['qf_spearman']),svalue(100*a['failure_selection_gain'],1),svalue(100*a['max_minus_min_failure'],1)])
    (REPORT/'ANCHORS.md').write_text('# Fixed-step results by anchor and training seed\n\n'+table(['Method','Seed','Split','Scene','ρ Q-D','ρ Q-F','FSG (pp)','Max−Min (pp)'],anchor_rows)+'\n')
    report+=['## Stability of improvement', '[Individual scenes and training seeds](ANCHORS.md)']
    for m in core[1:]:
        for sp in SPLITS:
            positives=0; seed_gains=[]; by_scene=defaultdict(list)
            for seed in SEEDS:
                b={r['scene_seed']:r for r in detailed['matched_mc',seed] if r['split']==sp}
                v=[]
                for row in detailed[m,seed]:
                    if row['split']==sp:
                        gain=row['failure_selection_gain']-b[row['scene_seed']]['failure_selection_gain']
                        by_scene[row['scene_seed']].append(gain);v.append(gain)
                seed_gains.append(mean(v))
            positives=sum(mean(v)>0 for v in by_scene.values())
            report += [f"{META[m]}, {sp}: FSG exceeds its seed-matched control on {positives}/{len(by_scene)} scenes after averaging over training seeds. The split-level change is positive for {sum(v>0 for v in seed_gains)}/3 seeds. Candidate Q spread is {value(m,sp,'learned_q_range'):.3f} vs {value('matched_mc',sp,'learned_q_range'):.3f} for matched MC; Q-F ρ is {value(m,sp,'qf_spearman'):.3f} vs {value('matched_mc',sp,'qf_spearman'):.3f}."]
    report+=['The direction ablation tests a signed geometry objective. Neither it nor a change in spread identifies a causal regularization mechanism. The data measure expert geometry on expert states and real label ordering on rollout states. The expert action at the Oracle rollout states was not observed. Different training seeds share those same scenes.','## Physical time audit',clock['raw_and_cache'],clock['physics'],clock['blocker'],clock['gripper'],clock['remaining_time'],f"Verified source-to-cache alignment for {clock['full_expert_H10_windows']} full H10 windows. Conditional aligned experiments cannot quantify a time-alignment effect with these inputs.",'## Closed-loop comparison',gate['disposition']+'. Official JG episodes: '+str(gate['official_episodes'])+'. See [cross-machine measurements](PHASE6_GATE.json). Trajectory-level transfer requires comparable closed-loop outcomes.','## Figures']
    report += [f'![{title}](figures/{name}.png)' for name,title in images]
    report+=['## Reproduction','See [commands and data layout](REPRODUCE.md), [checkpoint hashes](CHECKPOINT_MANIFEST.json), [gradient diagnostics](FIT_AND_GRADIENTS.json), and [stage-stratified expert ranks](GEOMETRY_SUMMARY.json).']
    (REPORT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('Independent report and 11 measured figures written.',flush=True)

if __name__=='__main__':
    run()
