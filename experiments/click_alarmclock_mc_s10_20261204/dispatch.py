"""Ubuntu coordinator for first available GPU, single-host execution and report publication."""
import fcntl
import shlex
import shutil
import subprocess
import time
from settings import ROOT,HERE,write,read,sha

BRANCH='codex/click-alarmclock-mc-s10-20261204'
REPO=ROOT/'publication'
REPORT=REPO/'stage_report/expert_support/2026-12-04-click-alarmclock-mc-s10'
UNIT='click-alarmclock-mcq-s10-worker'
HOSTS={'ubuntu':('/hdd','/hdd/miniconda3/envs/robotwin_hil/bin/python'),
       'JG':('/ssd_data','/home/ruihao/robotwin_hil/conda/bin/python')}

def remote(host,argv,check=True):
    cmd=list(map(str,argv))
    if host=='JG':
        cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','JG',shlex.join(cmd)]
    return subprocess.run(cmd,capture_output=True,text=True,check=check,timeout=180)

def base(host):
    from pathlib import Path
    return Path(HOSTS[host][0])/ROOT.name

def file(host,name):
    import json
    result=remote(host,['cat',base(host)/name],check=False)
    if result.returncode==1: return None
    result.check_returncode()
    return json.loads(result.stdout)

def probe(host):
    import json
    return json.loads(remote(host,[HOSTS[host][1],base(host)/'source/run.py','--probe']).stdout)

def report_status(state,**kwargs):
    write(ROOT/'queue.json',dict(state=state,timestamp=time.time(),**kwargs))

def launch(host):
    root=base(host)
    remote(host,['systemctl','--user','reset-failed',UNIT],check=False)
    return remote(host,['systemd-run','--user','--collect','--unit='+UNIT,'--property=TimeoutStopSec=60',
        '--working-directory='+str(root/'source'), HOSTS[host][1],'-u',root/'source/run.py'])

def publish(host):
    expected=file(host,'completed.json')
    assert expected and expected['formal_episodes']==400
    REPORT.mkdir(parents=True,exist_ok=True)
    def copy(name,dest):
        src=base(host)/name
        if host=='JG':
            subprocess.run(['rsync','-a','JG:'+str(src),str(dest)],check=True)
        else: shutil.copyfile(src,dest)
    for name in ['REPORT.md','summary.json','episodes.json']:
        copy('report/'+name,REPORT/name)
    assert sha(REPORT/'summary.json')==expected['summary_sha256']
    for name in ['protocol_lock.json','scenes.json','split.json','discriminator.json','frozen_models.json']:
        copy(name,REPORT/name)
    copy('weights/mc/100/2042/curve.json', REPORT/'mc_curve.json')
    git=lambda *args:subprocess.check_output(['git','-C',str(REPO),*map(str,args)],text=True).strip()
    assert git('branch','--show-current')==BRANCH
    code=REPO/'experiments'/ROOT.name
    assert all((code/f.name).read_bytes()==f.read_bytes() for f in HERE.glob('*.py'))
    git('add','--',REPORT.relative_to(REPO),code.relative_to(REPO))
    if git('diff','--cached','--name-only'):
        git('commit','-m','Publish verified click-alarmclock MC Q S10 closed-loop experiment')
    rev=git('rev-parse','HEAD')
    git('push','origin','HEAD:refs/heads/'+BRANCH)
    assert git('ls-remote','--heads','origin',BRANCH).split()[0]==rev
    write(ROOT/'published.json',dict(commit=rev,host=host,url=
            f'https://github.com/ruio248/robotwin-hil/tree/{rev}/'+str(REPORT.relative_to(REPO))))

def dispatch():
    import json
    claim=ROOT/'assigned.json'
    while not (ROOT/'published.json').is_file():
        if claim.exists():
            host=read(claim)['host']
            if file(host,'completed.json'):
                report_status('publishing',host=host)
                publish(host)
                report_status('published',**read(ROOT/'published.json'))
                break
            unit=remote(host,['systemctl','--user','is-active',UNIT],check=False).stdout.strip()
            if unit in ('active','activating','deactivating'):
                report_status('running',host=host,progress=file(host,'progress.json'))
            else:
                previous=file(host,'progress.json')
                attempts=read(claim)['attempts']
                if attempts>=3:
                    report_status('needs_diagnosis',host=host,progress=previous,attempts=attempts)
                elif probe(host)['available']:
                    launch(host)
                    write(claim,dict(host=host,attempts=attempts+1,assigned=time.time()))
                    report_status('resumed',host=host)
                else:
                    report_status('waiting_to_resume',host=host,progress=previous)
        else:
            seen={}
            for host in HOSTS:
                try: seen[host]=probe(host)
                except (OSError,subprocess.SubprocessError,ValueError) as e: seen[host]={'error':str(e)}
            report_status('waiting_for_gpu',observed=seen)
            for host in HOSTS:
                if seen[host].get('available') and probe(host)['available']:
                    # A single coordinator and durable assignment prevent two workers from running on different hosts.
                    write(claim,dict(host=host,attempts=0,assigned=time.time()))
                    launch(host)
                    write(claim,dict(host=host,attempts=1,assigned=time.time()))
                    break
        time.sleep(45)

if __name__=='__main__':
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (ROOT/'published.json').exists():
            try: dispatch()
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                report_status('retrying_connection_or_publication',error=str(exc))
                time.sleep(45)
