"""Serial, resumable driver for the registered Shoes EGR mechanism experiment."""
import fcntl
import subprocess
import sys
import time

from .common import GRID, MODELS, REPORT, ROOT, SEEDS, SOURCE, data, save, tag

def invoke(label, module, *args):
    print(label,flush=True)
    cmd=[sys.executable,'-u','-m',module,*map(str,args)]
    with (ROOT/'logs'/f'{label}.log').open('a') as output:
        subprocess.run(cmd,cwd=SOURCE,stdout=output,stderr=subprocess.STDOUT,check=True)

def run():
    prefix='experiments.mc_egr_mechanism_20261203.'
    invoke('direction_tests','unittest',prefix+'test_direction')
    if not (REPORT/'CONFIG_MANIFEST.json').is_file():
        invoke('phase0',prefix+'freeze')
    for direction,weight in GRID:
        for seed in SEEDS:
            invoke(f'{tag(direction,weight)}_{seed}',prefix+'train',direction,weight,seed)
    invoke('phase3_time',prefix+'time_audit')
    if data(REPORT/'TIME_ALIGNMENT.json')['reconstruction_available']:
        for direction in ('negative','positive'):
            for seed in SEEDS:
                invoke(f'{tag(direction,.1,True)}_{seed}',prefix+'train',direction,.1,seed,'--aligned')
    invoke('phase4_5',prefix+'analyze')
    invoke('phase6_gate',prefix+'cross_machine')
    invoke('report',prefix+'report')
    save(ROOT/'offline_complete.json',dict(completed_unix=time.time(),report=str(REPORT/'REPORT.md')))

if __name__=='__main__':
    (ROOT/'logs').mkdir(exist_ok=True,parents=True)
    with (ROOT/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
