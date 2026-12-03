"""Render the pre-registered primary comparison, all secondary contrasts, and behavioral evidence."""
from report import LABEL,CN,avg,table,delta_str
from settings import *
from metrics import STAGES
import numpy as np

def documents(stats,cohorts,pairs,stages,by_stage,oracle,resources):
    modes=list(stats)
    def fmt(x):return f'{x:.3f}'
    def success_row(m,s):
        return [LABEL.get(m,m),s['success'],s['failure'],f"{100*s['rate']:.1f}%",f"[{100*s['ci95'][0]:.1f}, {100*s['ci95'][1]:.1f}]"]
    main=table(['JG 方法','成功','失败','成功率','Wilson 95% CI (%)'],[success_row(m,s) for m,s in stats.items()])
    contrast=table(['同机比较','差值，pp [paired 95% CI]','仅第一组发生','仅第二组发生','一致场景'],
        [[f"{LABEL[a]} − {LABEL[b]}（{typ}）",delta_str(pairs[key]),pairs[key]['first_only'],pairs[key]['second_only'],pairs[key]['ties']]
         for a,b,typ,key in [(a,b,'失败率',a+'_vs_'+b) for a,b in [('top8','random'),('max','random'),('top4','random'),('min','random'),('top4','max'),('top8','max')]]
         +[('min',b,'成功率','min_minus_'+b+'_success') for b in ('max','random')]])
    behavior=table(['方法','实际折扣 G₀','非折扣和','每决策均值','每轨迹最大奖励均值','平均步数','低运动占比','两鞋抬起','至少一鞋曾就位','末端平均 XY 偏差 (m)'],
        [[LABEL[m],*[fmt(s[k]) for k in ('discounted_return','total_reward','mean_reward','max_reward','steps')],f"{100*s['low_motion']:.1f}%",s['both_lifted'],s['any_placed'],fmt(s['final_xy_error_m'])] for m,s in stats.items()])
    kinds=sorted(set().union(*[s['failure_types'] for s in stats.values()]))
    fails=table(['失败类别',*[LABEL[m] for m in modes]],[[CN.get(k,k),*[stats[m]['failure_types'].get(k,0) for m in modes]] for k in kinds])
    proxy=table(['方法','有抬升且未跌出支撑高度的失败','连续低运动 ≥50 步','连续空动作代理 ≥50 步','跌落高度代理','失败类型熵 (nat)'],
        [[LABEL[m],*[s['flags'][k] for k in ('progressed_failure','stagnation_50','unproductive_motion_50','below_support')],fmt(s['failure_entropy_nats'])] for m,s in stats.items()])
    means=table(['阶段','定义',*[LABEL[m] for m in modes]],[[s,t,*[(fmt(by_stage[m][s]['mean_reward'])+f" (n={by_stage[m][s]['visiting_episodes']})") if s in by_stage[m] else '—' for m in modes]] for s,t in zip(STAGES,
        ['未达更高阶段','手指与鞋发生物理接触','鞋较初始高度上升超过 4 cm','已抬升，水平位移超过 5 cm','抬过的鞋到达目标 XY','鞋姿达标且同侧夹爪打开','官方任务成功'])])
    ref=read(REPORT/'UBUNTU_REFERENCE.json') if (REPORT/'UBUNTU_REFERENCE.json').exists() else {}
    ubrows=[]
    for m,v in ref.get('groups',{}).items():
        if v['n']:
            ubrows.append([{'native':'Native SFT','random':'Random-32','max':'Historical MC Q Max','min':'Historical MC Q Min'}[m],v['n'],v['success'],v['n']-v['success'],f"{100*v['success']/v['n']:.1f}%",f"[{100*v['ci95'][0]:.1f}, {100*v['ci95'][1]:.1f}]"])
    ubuntu=table(['Ubuntu 独立参考','已归档 n/100','成功','失败','当前成功率','Wilson 95% CI (%)'],ubrows) if ubrows else '尚无可核验的 Ubuntu 正式结果。'
    ubmax=ref.get('historical_max_vs_random')
    historical_observed=delta_str(ubmax) if ubmax else '等待 Ubuntu 两组完整 100 场景'
    otable=table(['方法','Dev Oracle FSG (pp)','Final Oracle FSG (pp)','实际部署 seed 2042 Dev/Final (pp)','闭环 FSG (pp) 与配对区间','闭环机器'],
        [[LABEL.get(m,'Historical MC Q Max'),f"{100*oracle[m]['development']:.2f}",f"{100*oracle[m]['final']:.2f}",' / '.join(f'{100*v:.2f}' for v in (oracle[m].get('locked_seed2042',oracle[m])[k] for k in ('development','final'))),
        historical_observed if m=='historical' else delta_str(pairs[m+'_vs_random']),'Ubuntu 独立参考' if m=='historical' else 'JG'] for m in ('historical','max','top4','top8')])
    tables=['# Shoes EGR− 闭环结果表','## JG 主实验',main,contrast,behavior,proxy,fails,'## 实际到达阶段的平均失败判别器奖励',means,
        '每格先在一条轨迹访问该阶段的决策上取平均，再对访问该阶段的轨迹等权平均。n 为访问轨迹数。','## 独立 Ubuntu 参考',ubuntu,
        '参考快照时间为 '+str(ref.get('observed_at','未取得'))+'。只有条目完整且核验成功的场景计入。','## 固定 Oracle 与闭环',otable]
    (REPORT/'TABLES.md').write_text('\n\n'.join(tables)+'\n')
    def verdict(p):
        lo,hi=p['ci95']
        if lo>0:return '配对区间全部高于零'
        if hi<0:return '配对区间全部低于零'
        return '配对区间包含零'
    def state(m):return f"{LABEL[m]} 相对 Random-32 的失败率差为 {delta_str(pairs[m+'_vs_random'])} pp，{verdict(pairs[m+'_vs_random'])}。"
    full=read(REPORT/'TRAJECTORY_ANALYSIS.json');trend=full['progress_quintiles']
    arg=trend['max'];r0=arg['0']['q_minus_realized'];r1=arg['4']['q_minus_realized']
    first=stats['max'];refstat=stats['random'];top=stats['top8']
    discussions=['# Shoes EGR− 的整条轨迹闭环表现',state('top8'),'## 1. 失败选择与双向引导',
        state('max')+state('top4')+f"Min−Max 的成功率差为 {delta_str(pairs['min_minus_max_success'])} pp，{verdict(pairs['min_minus_max_success'])}。Min 相对 Random 的成功率差为 {delta_str(pairs['min_minus_random_success'])} pp。",
        '## 2. Top-K 与 Max 的稳定性',f"Top-4 和 Top-8 相对 Max 的失败率差分别为 {delta_str(pairs['top4_vs_max'])} 和 {delta_str(pairs['top8_vs_max'])} pp。Top-8 相对 Random 的 100 对场景中，仅 Top-8 失败 {pairs['top8_vs_random']['first_only']} 次，仅 Random 失败 {pairs['top8_vs_random']['second_only']} 次。每个场景、每种方法只有一条正式轨迹，因此可估计场景间配对不确定性，单场景内的策略随机方差仍未知。",
        '## 3. 极值误差和行为退化',f"Max 在轨迹首、末五分段的选中 Q 减实际剩余折扣回报分别为 {r0:.3f}、{r1:.3f}。对应的候选 Q 极差从 {arg['0']['q_range']:.3f} 到 {arg['4']['q_range']:.3f}。Q 的 MC 训练和这次持续干预采用不同后续策略，各决策只有一次真实续跑，预测与实际回报的偏差同时含有策略分布变化和续跑噪声。单靠这个差值不能识别极值估计误差的因果累积。",
        f"低运动步比例在 Max、Top-8、Random 分别为 {first['low_motion']:.1%}、{top['low_motion']:.1%}、{refstat['low_motion']:.1%}，两鞋均抬起分别有 {first['both_lifted']}、{top['both_lifted']}、{refstat['both_lifted']} 条。终端几何、动作停滞与抬升后落下的计数见[完整表格](TABLES.md)。",
        '## 4. 潜在可恢复状态与 DAgger',f"有鞋抬升且全程未跌破支撑高度的失败轨迹，Max、Top-4、Top-8、Random 分别有 {first['flags']['progressed_failure']}、{stats['top4']['flags']['progressed_failure']}、{top['flags']['progressed_failure']}、{refstat['flags']['progressed_failure']} 条。"]
    if pairs['top8_vs_random']['ci95'][0]>0 and top['flags']['progressed_failure']>refstat['flags']['progressed_failure'] and top['flags']['stagnation_50']<=refstat['flags']['stagnation_50']:
        discussions.append('预注册的 Top-8 在增加失败访问的同时也增加了有抬升进度的失败，且长期停滞次数未增加。这使它适合进入小规模专家恢复验证。专家能否恢复，以及每单位标注能提升多少性能，仍需独立的 DAgger 数据效率实验。')
    else:
        discussions.append('结合预注册主指标、操作进度和停滞代理，本轮没有同时确认 Top-8 能稳定增加失败、增加有抬升进度的失败并控制长停滞。现阶段无法从这些闭环轨迹确定哪种采样策略最能提高 DAgger 数据效率。应先检验代表性分歧状态是否能被专家恢复。')
    discussions+=['## 5. 局部 Oracle 是否转化为闭环效果',otable,
        f"开发集的 Oracle 排序为 Max > Top-4 > Top-8；Final 的排序为 Top-8 > Max > Top-4。JG 闭环三组的点估计分别为 Max {100*pairs['max_vs_random']['estimate']:+.1f}、Top-4 {100*pairs['top4_vs_random']['estimate']:+.1f}、Top-8 {100*pairs['top8_vs_random']['estimate']:+.1f} pp。局部评价共享 12 个固定锚点，闭环则在 100 个新场景反复选择、沿各自到达的状态继续。两者的差异不能识别轨迹分叉后的单个动作反事实。此轮没有 matched MC-only Top-K 对照，EGR 训练项的独立贡献仍未分离。"]
    (REPORT/'研究结论.md').write_text('\n\n'.join(discussions)+'\n')
    base=['# JG Shoes MC Q + EGR− 闭环评估','[研究结论](研究结论.md) · [结果表](TABLES.md) · [方法和复现](REPRODUCE.md)',
        state('top8'),main,'## 同场景配对结果',contrast,'## 轨迹行为和判别器回报',behavior,proxy,
        '## 实验成本',f"JG 共完成 {resources['formal_episodes']} 条正式轨迹，{resources['formal_environment_steps']:,} 次环境动作，另有 {resources['smoke_episodes']} 条独立 smoke。正式轨迹累计占用单 GPU {resources['formal_gpu_episode_hours']:.2f} 小时。Actor 推理与通信共 {resources['formal_actor_seconds']/3600:.2f} 小时，在线编码与 Q 评分共 {resources['formal_scoring_seconds']/3600:.2f} 小时。本轮新增训练交互为 0。",
        '## 图表']+[f'![{p.stem}](figures/{p.name})' for p in sorted((REPORT/'figures').glob('*.png'))]+['[预先选定的三组配对场景视频](videos/) · [逐 episode、决策、候选评分和执行动作](raw/) · [配对场景与区间](PAIRED.json)',
        '## Ubuntu 独立参考',ubuntu]
    (REPORT/'REPORT.md').write_text('\n\n'.join(base)+'\n')
