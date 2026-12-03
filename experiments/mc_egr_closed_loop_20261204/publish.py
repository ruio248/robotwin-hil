"""Local delivery step: wait for the JG producer, refresh read-only references, publish audited artifacts."""
import json
import os
import subprocess
import time
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
REL='stage_report/expert_support/2026-12-04-mc-egr-closed-loop'
CODE='experiments/mc_egr_closed_loop_20261204'
JG='/ssd_data/mc_egr_closed_loop_20261204'
BRANCH='codex/jg-mc-egr-closed-loop-20261204'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ClearAllForwardings=yes']
HOP=[*SSH,'-J','ubuntu','JG']
def cmd(args,**kwargs):
    return subprocess.run(args,cwd=BASE,check=True,**kwargs)
def git(*args):
    return cmd(['git',*args],stdout=subprocess.PIPE,text=True).stdout.strip()
def deliver():
    assert git('branch','--show-current')==BRANCH
    report=BASE/REL
    while True:
        result=subprocess.run([*HOP,'test -f '+JG+'/published_artifacts_ready.json'])
        if result.returncode==0:break
        if result.returncode not in (1,255):raise RuntimeError(f'JG artifact check exited {result.returncode}')
        time.sleep(60)
    ref=report/'UBUNTU_REFERENCE.json'
    temp=ref.with_suffix('.snapshot')
    with (BASE/CODE/'ubuntu_reference.py').open('rb') as source,temp.open('wb') as out:
        cmd([*SSH,'ubuntu','/hdd/miniconda3/envs/robotwin_hil/bin/python -'],stdin=source,stdout=out)
    snap=json.loads(temp.read_text());assert len(snap['groups'])==4
    temp.replace(ref)
    transport='ssh -J ubuntu -o BatchMode=yes -o ClearAllForwardings=yes'
    cmd(['rsync','-rt','-e',transport,str(ref),f'JG:{JG}/source/{REL}/'])
    cmd([*HOP,f'cd {JG}/source/{CODE} && /home/ruihao/robotwin_hil/conda/bin/python -u report.py'])
    cmd(['rsync','-rtz','-e',transport,f'JG:{JG}/source/{REL}/',str(report)+'/'])
    raw=report/'raw'
    eps=json.loads((raw/'episodes.json').read_text())
    assert len(eps)==6 and all(len(v)==100 for v in eps.values())
    assert len(list((report/'figures').glob('*.png')))==10 and len(list((report/'videos').glob('*.mp4')))==18
    assert len(list(raw.glob('*_decisions.jsonl.gz')))==6
    for required in ('REPORT.md','研究结论.md','SMOKE.json','PAIRED.json','TRAJECTORY_ANALYSIS.json'):
        assert (report/required).stat().st_size>50
    git('add','--sparse','--',REL)
    git('add','-f','--sparse','--',*(str(f.relative_to(BASE)) for f in [*raw.glob('*.gz'),*(report/'videos').glob('*.mp4'),*(report/'figures').glob('*.png')]))
    git('diff','--cached','--check')
    if git('diff','--cached','--name-only'):
        git('commit','-m','Publish 600 audited JG Shoes EGR closed-loop episodes')
    git('push','origin',f'HEAD:refs/heads/{BRANCH}')
    rev=git('rev-parse','HEAD')
    assert git('ls-remote','--heads','origin',f'refs/heads/{BRANCH}').split()[0]==rev
    print('Published verified JG closed-loop results',rev,flush=True)

if __name__=='__main__':deliver()
