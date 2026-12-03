"""Finish an already dispatched run and resume transient process failures by method and scene."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from settings import *
from server import reachable

HERE=Path(__file__).resolve().parent

def current_driver():
    file=ROOT/'control/driver.pid'
    if not file.exists():return False
    proc=Path('/proc')/file.read_text().strip()
    try:
        return (proc/'cwd').resolve()==HERE and any(Path(os.fsdecode(arg)).name=='run.py' for arg in (proc/'cmdline').read_bytes().split(b'\0') if arg)
    except (OSError,ValueError):
        return False

def launch(entry,label,interpreter):
    with (ROOT/'logs'/f'{label}.log').open('a') as out:
        p=subprocess.Popen([interpreter,'-u',HERE/entry],cwd=HERE,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid

def main():
    status=ROOT/'control/supervision.json'
    attempts=0
    while not (ROOT/'published_artifacts_ready.json').exists():
        if current_driver():time.sleep(30);continue
        logs=list((ROOT/'logs').glob('formal_*.log'))+list((ROOT/'logs').glob('smoke_*.log'))
        last=max(logs,key=lambda p:p.stat().st_mtime) if logs else ROOT/'logs/driver.log'
        def tail(p):
            with p.open('rb') as stream:
                stream.seek(max(0,p.stat().st_size-8000))
                return stream.read().decode(errors='replace')
        reason=(tail(last)+'\n'+tail(ROOT/'logs/driver.log')).lower()
        transient=any(k in reason for k in ('connection reset','connection refused','connectionclosed','timed out','timeout','broken pipe','out of memory','worker failed (-9)','worker failed (-11)'))
        if not transient or attempts==3:
            write(status,dict(state='needs_diagnosis',attempts=attempts,log=str(last),last_update=time.time()))
            return
        attempts+=1
        if not reachable():
            launch('server.py','actor_service',sys.executable)
            for _ in range(180):
                if reachable():break
                time.sleep(1)
        write(status,dict(state='resuming',attempts=attempts,log=str(last),last_update=time.time()))
        pid=launch('run.py','driver',SIM)
        (ROOT/'control/driver.pid').write_text(str(pid))
        time.sleep(15)
    write(status,dict(state='completed',attempts=attempts,last_update=time.time()))

if __name__=='__main__':
    with (ROOT/'control/supervision.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
