"""Audit the complete 600-episode local comparison and export measured reports."""
import gzip
import json
import re
import shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from metrics import describe, paired, wilson, STAGES, PAIRS
from run import audit_episode, smoke_check
from settings import *

LABEL={'native':'Native SFT','random':'Random-32','max':'EGR− Max','min':'EGR− Min','top4':'EGR− Top-4','top8':'EGR− Top-8'}
CN={'success':'成功','no_gripper_contact_or_lift':'未接触或抬起','contact_without_lift':'接触后未抬起','only_one_shoe_lifted':'仅抬起一鞋',
    'post_lift_drop_away_from_target':'抬起后在目标外落下','placement_xy':'平放位置偏差','placement_orientation':'朝向未达标','placement_height':'高度未达标',
    'gripper_release':'松爪未达标','below_initial_support':'物体低于支撑面代理','other':'其他失败'}
def avg(vals):
    return float(np.mean(vals)) if len(vals) else None

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])

def delta_str(r):
    return f"{100*r['estimate']:+.1f} [{100*r['ci95'][0]:+.1f}, {100*r['ci95'][1]:+.1f}]"

def get_oracle():
    p=SOURCE/'stage_report/expert_support/2026-12-03-mc-egr-shuffled/ORACLE_SUMMARY.json'
    if not p.is_file():p=Path('/ssd_data/mc_egr_shuffled_20261203/source')/p.relative_to(SOURCE)
    data=read(p);result={}
    for m,key,k in [('historical','historical_5k',1),('max','negative_0.1',1),('top4','negative_0.1',4),('top8','negative_0.1',8)]:
        result[m]={r['split']:r['metrics'][f'top{k}_gain']['mean'] for r in data if r['method']==key}
    ps=read(p.with_name('PER_SEED.json'))
    for m,k in [('max',1),('top4',4),('top8',8)]:
        result[m]['locked_seed2042']={r['split']:r['metrics'][f'top{k}_gain'] for r in ps if r['method']=='negative_0.1' and r['seed']==2042}
    return result

def report():
    complete=read(ROOT/'evaluation_complete.json')
    modes=complete['modes']
    if 'random' not in modes:raise ValueError('The historical gate observed for this run requires JG local controls.')
    smoke_check(modes)
    scenes=read(REPORT/'SCENE_MANIFEST.json')['episodes'];seeds=[r['scene_seed'] for r in scenes]
    assert len(seeds)==len(set(seeds))==100 and complete['episodes']==100*len(modes)
    cohorts={};stats={};trend={};stages={};rank_tables={};init_obs={};initial_pools={};shared_noise={}
    rawdir=REPORT/'raw';rawdir.mkdir(exist_ok=True);video=REPORT/'videos';video.mkdir(exist_ok=True)
    trajectories=[];timings=[];pairs={};by_stage={}
    for m in modes:
        eps=[];progress=defaultdict(list);phases=defaultdict(list);rank_counts=Counter();result_rows=[]
        with gzip.open(rawdir/f'{m}_decisions.jsonl.gz','wt',encoding='utf-8') as out:
            for scene in scenes:
                seed=scene['scene_seed'];p=ROOT/'formal'/m/str(seed)
                e=audit_episode('formal',m,seed)
                assert e['instruction']==scene['instruction'] and e['shoe_id']==scene['shoe_id']
                h=e['decisions'][0]['observation_sha256'];assert init_obs.setdefault(seed,h)==h
                if m!='native':
                    h=e['decisions'][0]['pool_sha256'];assert initial_pools.setdefault(seed,h)==h
                with np.load(p/'trajectory.npz',allow_pickle=False) as a:
                    info,rows=describe(e,a)
                    for i,row in enumerate(rows):
                        scores=a['scores'][i].tolist();chosen=a['executed'][row['start']:row['start']+row['steps']].tolist()
                        noise=a['noise'][i].tolist()
                        if m!='native':
                            assert shared_noise.setdefault((seed,i),noise)==noise
                        rank_counts[row['rank']]+=1
                        out.write(json.dumps(dict(**row,seed=seed,mode=m,success=e['success'],scores=scores,executed=chosen,noise_sha256=noise,
                            proposed_selected_chunk=a['chunks'][i].tolist(),observation_file=str(p/'trajectory.npz')),separators=(',',':'))+'\n')
                    # Aggregate within each episode first, then equally across episodes that visit the bin.
                    for b in range(5):
                        part=[row for row in rows if min(4,int((row['start']/e['steps'])*5))==b]
                        if part:progress[b].append({k:avg([r[k] for r in part]) for k in ('q_selected','q_range','reward','mean_arm_motion','low_motion','lifted','placed','q_minus_realized')})
                    for stage in STAGES:
                        part=[r['reward'] for r in rows if r['stage']==stage]
                        if part:phases[stage].append(avg(part))
                    result_rows.extend(r['stage'] for r in rows)
                eps.append(info)
                trajectories.append(dict(method=m,seed=seed,trajectory=str(p/'trajectory.npz'),sha256=e['trajectory_sha256']))
                if seed in VIDEO_SEEDS:shutil.copyfile(p/'views.mp4',video/f'{seed}_{m}.mp4')
        cohorts[m]=eps
        metrics=('discounted_return','mean_reward','total_reward','max_reward','steps','low_motion','mean_arm_motion','longest_stagnation','final_xy_error_m','at_target_end','unproductive_fraction')
        s={k:avg([v[k] for v in eps]) for k in metrics};bits=[v['success'] for v in eps]
        failures=Counter(v['failure'] for v in eps if not v['success']);counts=np.array(list(failures.values()),dtype=float)
        frac=counts/counts.sum() if len(counts) else counts
        s.update(success=int(sum(bits)),failure=len(eps)-sum(bits),rate=avg(bits),ci95=wilson(bits),failure_types=dict(failures),
            failure_entropy_nats=float(-(frac*np.log(frac)).sum()),flags={k:sum(e['flags'][k] for e in eps) for k in eps[0]['flags']},
            both_lifted=sum(e['lifted_count']==2 for e in eps),any_placed=sum(e['placed_any'] for e in eps),
            decisions=sum(e['n_decisions'] for e in eps),interactions=sum(e['steps'] for e in eps),
            actor_seconds=sum(e['seconds_actor'] for e in eps),score_seconds=sum(e['seconds_scoring'] for e in eps))
        stats[m]=s
        trend[m]={str(b):{k:avg([item[k] for item in recs]) for k in recs[0]} for b,recs in progress.items()}
        stages[m]=dict(Counter(result_rows))
        by_stage[m]={s:dict(visiting_episodes=len(v),mean_reward=avg(v)) for s,v in phases.items()}
        rank_tables[m]=dict(rank_counts)
    for first,second in PAIRS:
        x=np.asarray([not a['success'] for a in cohorts[first]],int);y=np.asarray([not a['success'] for a in cohorts[second]],int)
        pairs[f'{first}_vs_{second}']=dict(paired(x,y),quantity='failure rate difference',discordant_seeds_first=[s for s,d in zip(seeds,x-y) if d>0],
            discordant_seeds_second=[s for s,d in zip(seeds,x-y) if d<0],paired_scenes=100)
    for second in ('max','random'):
        pairs[f'min_minus_{second}_success']=dict(paired([int(e['success']) for e in cohorts['min']],[int(e['success']) for e in cohorts[second]]),quantity='success rate difference')
    write(rawdir/'episodes.json',cohorts);write(rawdir/'trajectory_manifest.json',trajectories)
    write(REPORT/'PAIRED.json',pairs);write(REPORT/'TRAJECTORY_ANALYSIS.json',dict(progress_quintiles=trend,modes=stats,stage_counts=stages,reward_by_stage=by_stage,rank_counts=rank_tables))
    oracle=get_oracle();write(REPORT/'ORACLE_REFERENCE.json',oracle)
    resources=read(REPORT/'RESOURCE_MANIFEST.json')
    smoke=[read(p) for p in (ROOT/'smoke').glob('*/*/episode.json') if p.parent.name.isdigit()]
    wall=lambda rows:sum(e['wall_seconds'] for e in rows)/3600
    resources.update(formal_episodes=sum(map(len,cohorts.values())),smoke_episodes=len(smoke),formal_environment_steps=sum(s['interactions'] for s in stats.values()),
        smoke_environment_steps=sum(e['steps'] for e in smoke),formal_gpu_episode_hours=wall([e for rows in cohorts.values() for e in rows]),
        smoke_gpu_episode_hours=wall(smoke),gpu_hours_definition='one JG GPU multiplied by measured serial per-episode wall time, setup through artifact write; actor serving and simulator overlap',
        formal_actor_seconds=sum(s['actor_seconds'] for s in stats.values()),formal_scoring_seconds=sum(s['score_seconds'] for s in stats.values()))
    ledger=[]
    for log in sorted((ROOT/'logs').glob('*.log')):
        match=re.fullmatch(r'(formal|smoke)_([a-z0-9]+)_(\d+)_(\d+)\.log',log.name)
        if match is None:continue
        start=int(match[4])/1e9
        body=log.read_text(errors='replace')
        stop=log.stat().st_mtime
        ledger.append(dict(log=log.name,sha256=digest(log),cohort=match[1],mode=match[2],start_unix=start,
            end_unix=stop,wall_s=max(0.,stop-start),committed_episodes=body.count('COMMITTED ')))
    resources['worker_wall_ledger']=ledger
    resources['formal_gpu_worker_hours']=sum(x['wall_s'] for x in ledger if x['cohort']=='formal')/3600
    resources['smoke_gpu_worker_hours_including_debug']=sum(x['wall_s'] for x in ledger if x['cohort']=='smoke')/3600
    resources['worker_hours_definition']='serial one-GPU worker wall time from per-worker dispatch timestamp to final log write, including worker startup and failed/retried attempts'
    write(REPORT/'RESOURCE_MANIFEST.json',resources)
    from figures import figures
    figures(stats,cohorts,pairs,trend,stages,oracle,REPORT)
    from discussion import documents
    documents(stats,cohorts,pairs,stages,by_stage,oracle,resources)
    write(ROOT/'published_artifacts_ready.json',dict(episodes=resources['formal_episodes'],figures=10,decision_files=len(modes),videos=len(list(video.glob('*.mp4')))))
    from server import release_completed_actor
    release_completed_actor()

if __name__=='__main__':report()
