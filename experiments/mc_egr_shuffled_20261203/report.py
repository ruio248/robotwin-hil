"""Build tables and figures directly from the registered fixed-step evaluations."""
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analysis import *

NAMES=dict(historical_5k='历史 MC 5k',matched_mc='Matched MC 10k',**{'negative_0.1':'真实 EGR−','positive_0.1':'真实 EGR+','full_negative':'完全打乱 EGR−','full_positive':'完全打乱 EGR+','preserved_negative':'保留专家 EGR−','preserved_positive':'保留专家 EGR+'})
SHORT=('MC 5k','MC 10k','True −','True +','Full −','Full +','Keep −','Keep +')
DS=('Development','Historical Final')
COLORS=['#687783','#374c5d','#b44b20','#18658b','#e09d59','#65a4c6','#967029','#406a94']
def fmt(x,f=1,nd=3):
    return 'NaN' if x is None else f'{x*f:.{nd}f}'
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def cell(item,f=1):
    return fmt(item['mean'],f)+(' ± '+fmt(item['std'],f) if item['std'] is not None else '')
def describe(values):
    a=[x for x in values if x is not None]
    return fmt(avg(a))+(' ± '+fmt(float(np.std(a,ddof=1))) if len(a)>1 else '')
def report():
    summa={(r['method'],r['split']):r['metrics'] for r in data(REPORT/'ORACLE_SUMMARY.json')}
    seedd=data(REPORT/'PER_SEED.json')
    fits=data(REPORT/'FIT_AND_GRADIENTS.json')['checkpoints']
    pairs=data(REPORT/'PAIRED.json')
    def subset(m,step=None):return [r for r in fits if r['method']==m and r['step']==(PRIMARY(m) if step is None else step)]
    def meas(m,sp,k):return summa[m,sp][k]['mean']
    def delta(a,b,sp,k):return pairs[a+'__'+b][sp]['mean'][k]
    t1=table(['模型','Dev ρ(Q,D)','Dev ρ(Q,F)','Dev FSG','Dev Max−Min','Final ρ(Q,D)','Final ρ(Q,F)','Final FSG','Final Max−Min'],[[NAMES[m],*[cell(summa[m,sp][k],100 if k in ('top1_gain','max_minus_min') else 1) for sp in SPLITS for k in MAIN]] for m in METHODS])
    tables=['# 量化结果','## 表 1　固定 checkpoint 主结果','FSG 和 Max−Min 单位为百分点。先在各场景内计算，再对场景等权平均，最后对训练 seed 计算均值 ± 样本标准差。历史 5k 只有一个 seed。常数标签的相关性记为 NaN，宏平均只使用有定义的场景。',t1]
    for sp,title in zip(SPLITS,DS):
        tables+=['## 表 2　'+title+' 排序选择增益（百分点）',table(['模型',*TOP],[[NAMES[m],*[cell(summa[m,sp][k],100) for k in TOP]] for m in METHODS])]
        for i in (1,2):
            tables+=['## 表 3　'+title+f' 第 {i} 个四续跑组',table(['模型','FSG@1','FSG@4','FSG@8','Max−Min','ρ(Q,D)','ρ(Q,F)'],[[NAMES[m],*[cell(summa[m,sp][f'half{i}_{k}'],1 if 'spearman' in k else 100) for k in HK]] for m in METHODS])]
        tables+=['## 表 4　'+title+' 配对差值','两行同一 seed、同一 anchor 逐项相减。LOAO 范围来自每次剔除一个真实场景，不能当作置信区间。',
            table(['方法 A 减 B','Δρ(Q,D)','Δρ(Q,F)','ΔFSG@1','ΔFSG@4','ΔFSG@8','ΔMax−Min','ΔFSG@1 LOAO 范围'],[[NAMES[a]+' − '+NAMES[b],*[fmt(delta(a,b,sp,k),1 if 'spearman' in k else 100) for k in ('qd_spearman','qf_spearman','top1_gain','top4_gain','top8_gain','max_minus_min')], ' / '.join(fmt(fn(v['top1_gain'] for v in pairs[a+'__'+b][sp]['leave_one_out'].values()),100) for fn in (min,max))] for a,b in comparisons()])]
        tables+=['### '+title+' 动作敏感性与分位失败率',table(['模型','Q SD','Q 极差','标准化极差','动作中心方差','动作梯度范数','Action R²','最低四分位','Q2','Q3','最高四分位'],[[NAMES[m],*[cell(summa[m,sp][k]) for k in SENS]] for m in METHODS])]
    tables+=['## MC 拟合与验证校准','预测值分箱使用预先固定的训练 MC target 十分位切点。校准斜率来自在验证集用预测值回归真实回报。分箱误差是按样本数加权的预测均值与目标均值绝对差。分箱样本数、两种均值及校准截距保存在 FIT_AND_GRADIENTS.json。',
        table(['模型','训练 RMSE','验证 RMSE','验证−训练','验证 bias','验证校准斜率','验证分箱误差'],[[NAMES[m],*[describe([fn(r) for r in subset(m)]) for fn in (lambda r:r['train']['rmse'],lambda r:r['validation']['rmse'],lambda r:r['gap_rmse'],lambda r:r['validation']['bias'],lambda r:r['validation']['slope'],lambda r:r['validation']['weighted_bin_absolute_error'])]] for m in METHODS]),
        '## 留出 20 条专家轨迹的真实几何','每个 observation 内先算排名/正确率，再在同一轨迹内平均，最后对 20 条轨迹等权平均。专家排名从 1（最低原始 Q）到 33（最高原始 Q）。原始方向正确率为更远者具有更大 Q，分数平局记 0.5。最后两列按训练方向计正确，MC-only 没有训练方向。',
        table(['模型','Q–距离 ρ','专家升序排名','所有 pair 原始正确率','SFT–SFT 原始正确率','专家–SFT 原始正确率','SFT–SFT 方向正确率','专家–SFT 方向正确率'],[[NAMES[m],*[describe([r['true_geometry'][k] for r in subset(m)]) for k in ('rho','expert_rank','raw_all','raw_candidates_only','raw_expert_vs_candidates','aligned_candidates_only','aligned_expert_vs_candidates')]] for m in METHODS]),
        '## 固定 minibatch 梯度随训练变化','梯度范数在同一组共享参数上计算。assigned 使用实际训练标签。最后一列仅将同一批动作换回真实标签再计算 cosine。',
        table(['模型','步数','MC norm','Geometry norm','0.1 × Geometry norm','MC/assigned cosine','MC/true cosine'],[[NAMES[m],st,*[describe([r['gradient_assigned'][k] for r in subset(m,st)]) for k in ('mc_grad_norm','geometry_grad_norm','weighted_geometry_grad_norm','cosine')],describe([r['gradient_true']['cosine'] for r in subset(m,st)])] for m in METHODS[2:] for st in STEPS])]
    (REPORT/'TABLES.md').write_text('\n\n'.join(tables)+'\n')
    anchor_doc=['# 逐 seed、逐场景与 leave-one-anchor-out','## 固定主结果按训练 seed',table(['模型','seed','集合','ρ(Q,D)','ρ(Q,F)','FSG@1','FSG@4','FSG@8','Max−Min'],[[NAMES[x['method']],x['seed'],x['split'],*[fmt(x['metrics'][k],1 if 'spearman' in k else 100) for k in ('qd_spearman','qf_spearman','top1_gain','top4_gain','top8_gain','max_minus_min')]] for x in seedd])]
    keys=('qd_spearman','qf_spearman','top1_gain','top4_gain','top8_gain','max_minus_min')
    def line(d):return [fmt(d[k],1 if 'spearman' in k else 100) for k in keys]
    headers=['ρ(Q,D)','ρ(Q,F)','FSG@1','FSG@4','FSG@8','Max−Min']
    primary=data(REPORT/'CHECKPOINT_MANIFEST.json')
    rawrows=[]
    for c in primary:
        if c['step']!=PRIMARY(c['method']):continue
        f=REPORT/'scores'/c['method']/str(c['seed'])/f"{c['step']}.json"
        for r in data(f)['anchors']:rawrows.append([NAMES[c['method']],c['seed'],r['split'],r['scene_seed'],*line(r)])
    anchor_doc+=['## 各模型逐场景结果',table(['模型','seed','集合','场景',*headers],rawrows)]
    for a,b in comparisons():
        anchor_doc+=['## '+NAMES[a]+' 减 '+NAMES[b]]
        for sp in SPLITS:
            p=pairs[a+'__'+b][sp]
            anchor_doc+=[table(['集合','seed','场景',*headers],[[sp,x['seed'],x['scene'],*line(x['delta'])] for x in p['pairs']]),
                         table(['集合','剔除的场景',*headers],[[sp,s,*line(v)] for s,v in p['leave_one_out'].items()])]
    (REPORT/'ANCHORS.md').write_text('\n\n'.join(anchor_doc)+'\n')
    img=REPORT/'figures';img.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    images=[]
    def panels(name,title,draw,labels=DS):
        fig,axs=plt.subplots(1,len(labels),figsize=(6*len(labels),4.1),squeeze=False,layout='constrained')
        for i,(ax,lab) in enumerate(zip(axs[0],labels)):
            draw(ax,i);ax.set_title(lab);ax.grid(axis='y',alpha=.18)
        fig.suptitle(title);fig.savefig(img/(name+'.png'),dpi=145);plt.close(fig);images.append((name,title))
    def bar(ax,vals,ylabel):
        ax.bar(range(8),vals,color=COLORS);ax.set_xticks(range(8),SHORT,rotation=30,ha='right');ax.set_ylabel(ylabel);ax.axhline(0,color='#53646a',lw=.6)
    def multi(ax,metrics,labels,i,ylabel,factor=1):
        for j,k in enumerate(metrics):
            ax.plot(range(8),[meas(m,SPLITS[i],k)*factor for m in METHODS],marker=('o','s','^')[j%3],label=labels[j])
        ax.set_xticks(range(8),SHORT,rotation=30,ha='right');ax.set_ylabel(ylabel);ax.legend();ax.axhline(0,lw=.6,color='gray')
    def across_seeds(ax,i,k,factor,ylabel):
        bar(ax,[factor*meas(m,SPLITS[i],k) for m in METHODS],ylabel)
        for j,m in enumerate(METHODS):
            items=[r['metrics'][k] for r in seedd if r['method']==m and r['split']==SPLITS[i]]
            off=np.linspace(-.12,.12,len(items)) if len(items)>1 else np.zeros(1)
            ax.scatter(j+off,[factor*v for v in items],s=16,facecolor='white',edgecolor='#222831',linewidth=.8,zorder=3)
    panels('01_fsg','Failure selection gain over random · dots are training seeds',lambda ax,i:across_seeds(ax,i,'top1_gain',100,'FSG (pp)'))
    panels('02_correlations','Within-anchor raw Q ranking',lambda ax,i:multi(ax,MAIN[:2],['Q-D','Q-F'],i,'Spearman ρ'))
    panels('03_topk','Top-K failure selection',lambda ax,i:multi(ax,['top1_gain','top4_gain','top8_gain'],['K=1','K=4','K=8'],i,'Gain (pp)',100))
    heat_limit=max(1.,max(100*abs(v['top1_gain']) for a,b in comparisons() if a in ('negative_0.1','positive_0.1') for sp in SPLITS for v in pairs[a+'__'+b][sp]['per_anchor'].values()))
    def heat(ax,i):
        sp=SPLITS[i];pairs4=[(a,b) for a,b in comparisons() if a.startswith('negative_') or a.startswith('positive_')]
        scenes=list(next(iter(pairs.values()))[sp]['per_anchor'])
        matrix=[[100*pairs[a+'__'+b][sp]['per_anchor'][sid]['top1_gain'] for sid in scenes] for a,b in pairs4]
        im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-heat_limit,vmax=heat_limit);ax.set_xticks(range(len(scenes)),scenes,rotation=45,ha='right')
        ax.set_yticks(range(len(matrix)),[SHORT[METHODS.index(a)]+' − '+SHORT[METHODS.index(b)] for a,b in pairs4]);ax.figure.colorbar(im,ax=ax,label='Δ FSG (pp)')
    panels('04_anchor','Paired FSG differences by scene',heat)
    panels('05_halves','Same learned actions in two continuation halves',lambda ax,i:multi(ax,['half1_top1_gain','half2_top1_gain'],['First four','Last four'],i,'FSG (pp)',100))
    def geo(m,k):return avg([r['true_geometry'][k] for r in subset(m)])
    panels('06_expert_rank','Rank of the expert action on true holdout geometry',lambda ax,i:bar(ax,[geo(m,'expert_rank') for m in METHODS],'Ascending raw Q rank (1–33)'),['20 held-out expert episodes'])
    panels('07_geometry','True pairwise geometry on expert holdout states',lambda ax,i:bar(ax,[geo(m,('raw_candidates_only','raw_expert_vs_candidates')[i]) for m in METHODS],'Fraction ranked farther = higher Q'),['Candidate vs candidate','Expert vs candidate'])
    def curve(ax,idx,gradient=False):
        for j,m in enumerate(METHODS):
            if gradient and (j<2 or ((idx==0)!=(m in ('negative_0.1','full_negative','preserved_negative')))):continue
            sts=[5000] if m=='historical_5k' else STEPS
            vals=[avg([r['gradient_assigned']['cosine'] if gradient else r[('train','validation')[idx]]['rmse'] for r in subset(m,st)]) for st in sts]
            ax.plot(sts,vals,marker='o',markersize=3,color=COLORS[j],label=SHORT[j])
        ax.set(xlabel='Training step',ylabel='Gradient cosine' if gradient else 'MC return RMSE');ax.legend(fontsize=7,ncol=2)
    panels('08_rmse','MC fitting across checkpoints',lambda ax,i:curve(ax,i),['Train','Validation'])
    panels('09_gradient','Assigned geometry versus MC gradient',lambda ax,i:curve(ax,i,True),['Negative direction','Positive direction'])
    panels('10_spread','Within-state Q range normalized by fixed train-return SD',lambda ax,i:across_seeds(ax,i,'spread_fixed_scale',1,'Q range / target SD'))
    runs=[data(p) for p in ROOT.glob('*/training/*/*/complete.json')];assert len(runs)==12
    logdir=REPORT/'logs';logdir.mkdir(exist_ok=True)
    for p in (ROOT/'logs').glob('*.log'):shutil.copyfile(p,logdir/p.name)
    audit=data(REPORT/'ANALYSIS_AUDIT.json')
    save(REPORT/'RESOURCE_MANIFEST.json',dict(host=socket.gethostname(),gpu=torch.cuda.get_device_name(),new_training_runs=len(runs),new_checkpoints=48,
        training_gpu_hours=sum(r['gpu_wall_seconds'] for r in runs)/3600,training_gpu_hours_definition='sum of 12 logged job durations for training and checkpoint diagnostics, one GPU',
        analysis_seconds=audit['seconds'],scored_checkpoints=audit['checkpoints'],new_actor_calls=0,new_environment_rollouts=0,new_oracle_anchors=0,
        reused_continuations=3072,training_episodes=90,validation_episodes=10,shuffle_bytes=sum(p.stat().st_size for p in (REPORT/'permutations').glob('*.npy'))))
    lines=['# Shoes MC Q 与打乱专家距离的离线消融','[研究结论](研究结论.md) · [四张主表与机制诊断](TABLES.md) · [逐 seed、逐场景和逐一剔除](ANCHORS.md)','## 固定 10k 主结果',t1,
        '## 实验口径','历史 MC 5k 只作单 seed 参照。其余七种方法各有 3 个训练 seed。真实 EGR 与 MC-only 权重直接复用，12 次新训练固定 λ=0.1，每次仅改变训练集专家 observation 内的距离标签。全打乱和保留专家两种方法在每个 seed 内的候选相对次序使用同一随机源耦合，EGR− 和 EGR+ 的标签完全相同。每个新模型的留出几何诊断均取原始真实距离。','12 个 Oracle 场景共享 384 个固定动作、3,072 条历史续跑。各 half 使用相同的 learned-Q 排序。Q-D 是判别器折扣回报，Q-F 是经验失败率。数值越大的原始 Q 表示预计累计失败倾向越高。两个集合各自宏平均，未用 Final 选择模型。','## 图表']
    lines += [f'![{title}](figures/{name}.png)' for name,title in images]
    lines+=['## 可复现材料','[运行命令](REPRODUCE.md) · [排列和校验哈希](SHUFFLE_MANIFEST.json) · [checkpoint 清单](CHECKPOINT_MANIFEST.json) · [逐候选原始分数](scores/) · [训练日志](logs/) · [拟合、校准和梯度](FIT_AND_GRADIENTS.json) · [配对差值](PAIRED.json) · [资源统计](RESOURCE_MANIFEST.json)']
    (REPORT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
    print('Wrote ten measured figures, tables, diagnostic files and report.',flush=True)
if __name__=='__main__':report()
