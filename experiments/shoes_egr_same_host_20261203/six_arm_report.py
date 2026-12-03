"""Statistics for the paired six-arm Ubuntu study. Input rows have been audited together."""
from collections import Counter
from pathlib import Path
import numpy as np
from settings import ARM_SPECS,EGR_SHA,HISTORY,REPORT,OUT,read,write
from report import compare

LABEL={'native':'Native SFT','random':'Random-32','max':'历史 MC Max','min':'历史 MC Min','egr_max':'EGR− Max','egr_min':'EGR− Min'}
def estimate(rows):
    success=np.asarray([r['success'] for r in rows],dtype=float)
    zero=np.zeros(len(rows)); steps=np.asarray([r['rollout_steps'] for r in rows])
    qcount=sum(r['queries'] for r in rows)
    spreads=[x for r in rows for x in r['candidate_q_spreads']]
    mean=lambda values:float(np.mean(values))
    return dict(episodes=len(rows),success_count=int(success.sum()),success=compare(success,zero),
                discounted_return=compare([r['discounted_return'] for r in rows],zero),
                reward_per_decision=sum(sum(r['rewards']) for r in rows)/qcount,decision_count=qcount,
                mean_episode_steps=mean(steps),mean_low_motion_fraction=mean([r['low_motion_fraction'] for r in rows]),
                q_spread_per_decision=mean(spreads) if spreads else None,
                stage_counts={k:sum(int(r['geometry'][k]) for r in rows) for k in ('any_placed','both_placed','terminal_both_xy','terminal_both_aligned')},
                lifted_both=sum(r['geometry']['lift_count']==2 for r in rows),
                terminal_placed_mean=mean([r['geometry']['terminal_placed'] for r in rows]),
                failure_modes=dict(Counter(r['failure'] for r in rows if not r['success'])),
                initial_observation_matches=sum(r['initial_observation_match'] for r in rows),
                initial_pool_matches=sum(r['initial_candidate_pool_match'] is True for r in rows) if any(r['initial_candidate_pool_match'] is not None for r in rows) else None)

def summarize(rows):
    ids=[r['scene_seed'] for r in rows['native']]
    assert len(set(ids))==len(ids) and all([r['scene_seed'] for r in group]==ids for group in rows.values())
    out={k:estimate(group) for k,group in rows.items()}
    vectors={k:np.asarray([r['success'] for r in group],dtype=float) for k,group in rows.items()}
    pairs={}
    for name,first,second in [('EGR Max 失败率减 Random','random','egr_max'),('EGR Min 成功率减 Random','egr_min','random'),
          ('EGR Min−Max 成功率差','egr_min','egr_max'),('EGR Max 失败率减历史 MC Max','max','egr_max'),
          ('EGR Min 成功率减历史 MC Min','egr_min','min'),('历史 MC Max 失败率减 Random','random','max'),
          ('历史 MC Min 成功率减 Random','min','random'),('历史 MC Min−Max 成功率差','min','max')]:
        pairs[name]=compare(vectors[first],vectors[second])
    risk={}
    for mode in ('max','min'):
        for field in ('discounted_return','low_motion_fraction','rollout_steps'):
            risk[f'egr_{mode}_minus_mc_{mode}_{field}']=compare([r[field] for r in rows['egr_'+mode]],[r[field] for r in rows[mode]])
    return dict(arms=out,paired_contrasts=pairs,paired_secondary=risk,paired_scenes=len(ids))

def export(rows,checks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assert len(rows)==6 and all(len(v)==100 for v in rows.values()) and len(checks)==10
    results=summarize(rows)
    results['batch_checks']=checks
    results['new_formal_episodes']=200
    results['new_simulator_action_steps']=sum(r['rollout_steps'] for k in ('egr_max','egr_min') for r in rows[k])
    results['evaluation_wall_hours']=sum(read(OUT/m/f'batch_{i:02d}/timing.json')['seconds'] for m in ('max','min') for i in range(10))/3600
    for sp in ('development','final'):
        old=read(HISTORY/f'phase5/oracle/mc_egr/2042/{sp}.json')
        assert old['checkpoint_sha256']==EGR_SHA
        results[f'oracle_{sp}']={k:old['summary'][k] for k in ('failure_selection_gain','max_minus_min_failure','random_failure_rate','min_failure_rate')}
    write(REPORT/'episodes.json',rows);write(REPORT/'summary.json',results)
    fig,ax=plt.subplots(figsize=(8.4,4.2))
    order=list(LABEL); rates=[results['arms'][k]['success'] for k in order]
    y=np.array([r['estimate'] for r in rates])*100
    ci=np.array([r['ci95'] for r in rates]).T*100
    ax.bar(range(6),y,color=['#607484','#607484','#397293','#397293','#a44f2f','#a44f2f'])
    ax.errorbar(range(6),y,yerr=[y-ci[0],ci[1]-y],fmt='none',ecolor='#252b30',capsize=4)
    ax.set(xticks=range(6),xticklabels=['Native','Random-32','MC Max','MC Min','EGR− Max','EGR− Min'],ylabel='Official success rate (%)',ylim=(0,101),title='Shoes closed-loop evaluation on 100 shared Ubuntu scenes')
    fig.tight_layout();fig.savefig(REPORT/'success_rates.png',dpi=160);plt.close(fig)
    def ci_text(v,mult=1):
        return f"{v['estimate']*mult:.2f} [{v['ci95'][0]*mult:.2f}, {v['ci95'][1]*mult:.2f}]"
    lines=['# Shoes 同机六组闭环测评','Ubuntu RTX 4090 上每组 100 回合，六组共享相同场景与指令。每帧候选选择的初始观测、首池、噪声、被选动作和官方执行轨迹均按场景审核。所有区间使用 10,000 次按场景重采样的百分位 bootstrap，seed 42。','![六组成功率](success_rates.png)',
           '| 策略 | 成功数 | 成功率与 95% CI（%） | 实际折扣回报与 95% CI | 每次决策平均判别器奖励 | 平均 Q 极差 | 平均动作步数 | 低运动步占比 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,arm in results['arms'].items():
        spread=arm['q_spread_per_decision']
        lines.append(f"| {LABEL[k]} | {arm['success_count']}/100 | {ci_text(arm['success'],100)} | {ci_text(arm['discounted_return'])} | {arm['reward_per_decision']:.4f} | {format(spread,'.4f') if spread is not None else '未打分'} | {arm['mean_episode_steps']:.1f} | {arm['mean_low_motion_fraction']:.1%} |")
    lines+=['','## 同场景配对差值','','| 比较 | 差值及配对 95% CI（百分点） |','|---|---:|']
    for name,v in results['paired_contrasts'].items():lines.append(f'| {name} | {ci_text(v,100)} |')
    lines+=['','## 动作进展与失败类型','','| 观察项 | '+' | '.join(LABEL.values())+' |','|---|'+'---:|'*6]
    def append(label,fn):lines.append('| '+label+' | '+' | '.join(str(fn(results['arms'][m])) for m in LABEL)+' |')
    append('两鞋都抬起',lambda a:a['lifted_both'])
    for k,label in [('any_placed','曾有一鞋就位'),('both_placed','曾双鞋就位'),('terminal_both_xy','终点双鞋平面位置达标')]:
        append(label,lambda a:a['stage_counts'][k])
    for category in sorted(set().union(*(v['failure_modes'] for v in results['arms'].values()))):
        append(category,lambda a:a['failure_modes'].get(category,0))
    lines+=['','## 局部选择与轨迹结果','']
    for label,key in [('EGR Max 失败率减 Random','failure_selection_gain'),('EGR Min−Max 成功率差','max_minus_min_failure'),('EGR Min 成功率减 Random',None)]:
        values=[results['oracle_'+s] for s in ('development','final')]
        vals=[100*(v[key] if key else v['random_failure_rate']-v['min_failure_rate']) for v in values]
        c=results['paired_contrasts'][label];lo,hi=c['ci95']
        verdict=('配对区间支持正向差异' if lo>0 else '配对区间支持负向差异' if hi<0 else '配对区间包含零，未能确认轨迹级差异')
        lines.append(f"- {label}。锁定 seed 2042 的 Development 与 Historical Final 局部 Oracle 分别为 {vals[0]:+.2f} 和 {vals[1]:+.2f} 个百分点。同机闭环为 {ci_text(c,100)} 个百分点。{verdict}。")
    lines+=['','每次决策的判别器奖励为实际到达状态上的 sigmoid(D)，折扣因子为 0.9。失败分类、低运动判据和几何进度沿用历史 Shoes 测评。每决策奖励和 Q 极差按决策数加权，低运动比例和回报先逐轨迹计算再取均值。','',
        '[协议](protocol.json) · [逐场景动作统计和实际奖励](episodes.json) · [配对统计、耗时和批次校验](summary.json)']
    (REPORT/'REPORT.md').write_text('\n'.join(lines)+'\n')
