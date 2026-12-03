"""Serial resumable study. Every registered training precedes new Oracle scoring."""
import fcntl
import subprocess
import sys
import time
from .design import ROOT, REPORT, SOURCE, KINDS, DIRECTIONS, SEEDS, data,save,sha,freeze,permfile
from experiments.mc_egr_mechanism_20261203.train import train

def fit(kind,direction,seed):
    manifest=data(REPORT/'SHUFFLE_MANIFEST.json')
    p=permfile(kind,seed)
    assert sha(p)==manifest['permutations'][f'{kind}_{seed}']['sha256']
    train(direction,.1,seed,distance_permutation=p,output_root=ROOT/kind)

def run():
    ROOT.mkdir(exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (ROOT/'logs/tests.log').open('w') as f:
            subprocess.run([sys.executable,'-m','unittest','experiments.mc_egr_shuffled_20261203.test_shuffle','experiments.mc_egr_mechanism_20261203.test_direction'],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=SOURCE)
        freeze()
        for kind in KINDS:
            for direction in DIRECTIONS:
                for seed in SEEDS:
                    key=f'{kind}_{direction}_{seed}'
                    print(key,flush=True)
                    with (ROOT/'logs'/f'{key}.log').open('a') as f:
                        subprocess.run([sys.executable,'-u','-m',__package__+'.run',kind,direction,str(seed)],cwd=SOURCE,stdout=f,stderr=subprocess.STDOUT,check=True)
        save(ROOT/'training_completed.json',dict(runs=12,checkpoints=48,at=time.time()))
        from .analysis import analyze
        analyze()
        from .report import report
        report()
        save(ROOT/'completed.json',dict(at=time.time(),report=str(REPORT/'REPORT.md')))
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:fit(sys.argv[1],sys.argv[2],int(sys.argv[3]))
