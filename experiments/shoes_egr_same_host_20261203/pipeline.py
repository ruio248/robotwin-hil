"""Wait for the historical run, evaluate the locked EGR policy, audit and publish."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from settings import (ARM_SPECS,BASELINE,BRANCH,HERE,OLD_OUT,OLD_REPORT,OUT,PORT,REPO,REPORT,
                      TASK,assets,digest,preflight,read,update,write)
from cup_batches import batches
from run import evaluate_batch, ready
from report import audit
from six_arm_report import export

def git(*args, timeout=180):
    return subprocess.run(['git','-C',str(REPO),*map(str,args)],capture_output=True,text=True,check=True,timeout=timeout).stdout.strip()

def publish(files,message):
    if git('branch','--show-current')!=BRANCH:
        raise RuntimeError('Current worktree is not on its dedicated publication branch')
    assert git('remote','get-url','origin') in ('git@github.com:ruio248/robotwin-hil.git','https://github.com/ruio248/robotwin-hil.git')
    paths=[str(f.relative_to(REPO)) for f in files]
    git('add','--',*paths)
    if git('diff','--cached','--name-only','--',*paths):
        git('commit','--only','-m',message,'--',*paths)
    git('push','origin',f'HEAD:refs/heads/{BRANCH}')
    head=git('rev-parse','HEAD')
    assert git('ls-remote','origin',f'refs/heads/{BRANCH}').split()[0]==head
    return head

def wait_for_reference():
    update('waiting_for_400_reference_episodes',baseline_dir=str(OLD_OUT))
    expected=('REPORT.md','summary.json','episodes.json')
    while not all((OLD_REPORT/f).is_file() for f in expected):
        time.sleep(30)
    s=read(OLD_REPORT/'summary.json')
    assert all(s['success'][m]['episodes']==100 for m in ('native','random','max','min'))
    assert all(read(OLD_OUT/'batch_checks'/f'{i:02d}.json')['verified_episodes']==40 for i in range(10))
    dest=REPO/OLD_REPORT.relative_to(BASELINE)
    files=[]
    for name in expected:
        temp=dest/(name+'.tmp')
        shutil.copyfile(OLD_REPORT/name,temp)
        path=dest/name;temp.replace(path);files.append(path)
    return files

def check_batch(i):
    rows=audit([i],arms=ARM_SPECS,diagnostics=True)
    ng=sum(len(v) for v in rows.values())
    assert ng==60
    record=dict(batch=i,episodes=ng,decisions=sum(r['queries'] for v in rows.values() for r in v),
                scene_seeds=[r['scene_seed'] for r in rows['native']],
                official_manifests={m:digest(path/f'batch_{i:02d}/trace/manifest.json') for m,(path,_,_) in ARM_SPECS.items()})
    write(OUT/'batch_checks'/f'{i:02d}.json',record)
    return rows,record

def start_actor():
    _,_,spec=assets()
    original=REPO/'stage_report/expert_support/offline_q_oracle_benchmark/scripts/oracle12/server.py'
    loader=importlib.util.spec_from_file_location('fixed_shoes_actor',original)
    server=importlib.util.module_from_spec(loader);loader.loader.exec_module(server)
    os.environ['SUPPORT_FIXED_FLOW']='1'
    return server.start_server(TASK,dict(spec,port=PORT),OUT)

def run():
    preflight()
    source=read(OLD_REPORT/'scenes.json')
    groups=batches(source['episodes'])
    old_files=wait_for_reference()
    if not (OUT/'baseline_published.json').exists():
        try:
            rev=publish(old_files,'Publish the 400 audited Ubuntu historical Shoes rollouts')
            write(OUT/'baseline_published.json',dict(commit=rev))
        except (OSError,subprocess.SubprocessError) as exc:
            print('Will retry publication with the final report:',repr(exc),flush=True)
    actor=None
    try:
        for i,group in enumerate(groups):
            for m in ('max','min'):
                folder=OUT/m/f'batch_{i:02d}'
                timing=folder/'timing.json'
                if ready(folder,group):
                    if not timing.is_file():
                        elapsed=(folder/'trace/manifest.json').stat().st_mtime-(folder/'command.json').stat().st_mtime
                        write(timing,dict(seconds=max(0,elapsed),source='completed-file timestamps'))
                    continue
                update('evaluating',arm='egr_'+m,batch=i,scenes=[x['scene_seed'] for x in group])
                if actor is None: actor=start_actor()
                started=time.monotonic()
                evaluate_batch(m,i,group,folder,source,port=PORT,entry=HERE/'evaluate_egr.py',
                               protocol=REPORT/'protocol.json',setting='shoes_egr_negative_620000')
                write(timing,dict(seconds=time.monotonic()-started,source='evaluation elapsed wall clock'))
            if not (OUT/'batch_checks'/f'{i:02d}.json').exists():
                update('auditing_six_arm_batch',batch=i)
                check_batch(i)
    finally:
        if actor is not None and actor.poll() is None:
            os.killpg(actor.pid,signal.SIGTERM)
            actor.wait(timeout=60)
    update('verifying_600_episodes')
    cohorts={m:[] for m in ARM_SPECS}; checks=[]
    for i in range(10):
        rows,check=check_batch(i);checks.append(check)
        for m in cohorts:cohorts[m].extend(rows[m])
    export(cohorts,checks)
    targets=[REPORT/f for f in ('REPORT.md','summary.json','episodes.json','success_rates.png','protocol.json')]
    update('publishing_verified_results')
    rev=publish(old_files+targets,'Publish the verified six-arm same-host Shoes closed-loop results')
    update('published',commit=rev,verified_scenes=100,verified_episodes=600,
           url=f'https://github.com/ruio248/robotwin-hil/tree/{rev}/{REPORT.relative_to(REPO)}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); REPORT.mkdir(parents=True,exist_ok=True)
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.preflight_only:
            preflight()
        elif not (OUT/'progress.json').exists() or read(OUT/'progress.json')['phase']!='published':
            try:
                run()
            except BaseException as exc:
                phase=read(OUT/'progress.json') if (OUT/'progress.json').exists() else {}
                update('interrupted',last_phase=phase.get('phase'),error=repr(exc))
                raise
