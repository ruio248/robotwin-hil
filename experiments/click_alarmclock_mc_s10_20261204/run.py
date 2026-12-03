"""Resumable same-host experiment. Existing user jobs take precedence."""
import argparse
import fcntl
import signal
import subprocess
import time
from settings import *

def busy():
    def command(*args):
        return subprocess.check_output(['nvidia-smi',*args],text=True).strip()
    pids=command('--query-compute-apps=pid','--format=csv,noheader,nounits')
    memory=int(command('--query-gpu=memory.used','--format=csv,noheader,nounits').splitlines()[0])
    if JG:
        base=Path('/ssd_data/mc_egr_closed_loop_20261204/control')
        locks=[base/'driver.lock',base/'supervision.lock']
    else:
        base=Path('/hdd/robotwin-hil-worktrees')
        locks=[base/'shoes-mc-s10-closed-loop-20261203/outputs/shoes_mc_s10_closed_loop_20261203/experiment.lock',
               base/'shoes-egr-same-host-20261203/outputs/shoes_egr_same_host_20261203/pipeline.lock']
    locked=[]
    for path in locks:
        if path.is_file():
            with path.open('r') as f:
                try: fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError: locked.append(path.name)
    ready=(ROOT/'assets_ready.json').is_file()
    return dict(available=ready and not pids and memory<1600 and not locked,
                ready=ready,host=socket.gethostname(),gpu_pids=pids.splitlines(),memory_mib=memory,locks=locked)

def status(phase,**fields):
    write(ROOT/'progress.json',dict(phase=phase,host=socket.gethostname(),updated=time.time(),**fields))

def command(script,args,log):
    with (ROOT/'logs'/log).open('a') as out:
        subprocess.run([str(SIM),'-u',str(script),*map(str,args)],cwd=HERE,env=sim_env(),check=True,
                       stdout=out,stderr=subprocess.STDOUT)

def open_port():
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex(('127.0.0.1',PORT))==0

def start_actor():
    if open_port(): raise RuntimeError(f'port {PORT} is already bound')
    policy=ROOT/'control/policy.yml'
    policy.write_text(f'policy_name: Pi_05_RobotTwin\ntask_name: {TASK}\naction_type: joint\nenv_cfg_type: aloha_agilex\ntrain_config_name: {CONFIG}\nrepo_id: {ASSET}\nmodel_path: {CK}\nlora: false\nhost: 127.0.0.1\nport: {PORT}\nprotocol: ws\n')
    paths=[ACTOR,ACTOR/'XPolicyLab',SRC]
    if not JG: paths.append(ACTOR_PKG/'src')
    env=dict(os.environ,ROBOTWIN_ROOT=str(ACTOR),CUDA_VISIBLE_DEVICES='0',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.65',MUJOCO_GL='egl',
             PYTHONPATH=os.pathsep.join(map(str,paths)))
    with (ROOT/'logs/server.log').open('a') as out:
        proc=subprocess.Popen([str(ACTOR_PY),'-u',str(DEPS/'serve_fixed_noise.py'),'Pi_05_RobotTwin',
                  str(ACTOR/'XPolicyLab/setup_policy_server.py'),'--config_path',str(policy)],
                  cwd=ACTOR,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(600):
            if proc.poll() is not None: raise RuntimeError(f'actor exited {proc.returncode}')
            if open_port(): return proc
            time.sleep(1)
        raise TimeoutError('actor startup timed out')
    except BaseException:
        stop_actor(proc)
        raise

def stop_actor(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()

def scenes():
    file=ROOT/'scenes.json'
    if file.exists(): return read(file)
    data={}
    for cohort,first in START.items():
        selected=[]
        seed=first
        while len(selected)<100:
            count=min(5,100-len(selected))
            status('screening',cohort=cohort,accepted=len(selected),next_seed=seed)
            command(HERE/'rollout.py',['screen',cohort,'native',seed,count],f'screen_{cohort}.log')
            for s in range(seed,seed+count):
                row=read(ROOT/'screen'/cohort/f'{s}.json')
                if row['stable']: selected.append(row)
            seed+=count
            if seed>=first+5000: raise RuntimeError('exhausted planned seed range')
        data[cohort]=selected
    assert len({r['seed'] for v in data.values() for r in v})==200
    write(file,data)
    return data

def batches(cohort, mode, rows):
    for i in range(0,len(rows),4):
        ids=[r['seed'] for r in rows[i:i+4] if not (ROOT/cohort/mode/str(r['seed'])/'episode.json').exists()]
        if ids:
            status('rollout',cohort=cohort,mode=mode,active_seeds=ids)
            command(HERE/'rollout.py',['run',cohort,mode,*ids],f'{cohort}_{mode}.log')

def run():
    for key in ['control','logs']: (ROOT/key).mkdir(exist_ok=True)
    status('checking_assets')
    pinned=assets()
    write(ROOT/'protocol_lock.json',dict(task=TASK,host=socket.gethostname(),assets=pinned,
        source={f.name:sha(f) for f in sorted(HERE.glob('*.py'))},actor_horizon=50,executed_prefix=10,
        training_stride=10,test_decision_interval=10,formal_per_arm=100,formal_arms=MODES,
        development_native=100,development_formal_seed_starts=START,encoder='ImageNet ResNet18, frozen',
        reward='sigmoid(failure discriminator at reached state)',gamma=.9,q_seed=2042,q_step=5000,backend=BACKEND))
    rows=scenes()
    actor=None
    try:
        if not (ROOT/'frozen_models.json').exists():
            actor=start_actor()
            batches('development','native',rows['development'])
            stop_actor(actor); actor=None
            status('training_D_and_MC_Q')
            command(HERE/'fit.py',[],'fit.log')
        actor=start_actor()
        for m in MODES:
            batches('smoke',m,rows['development'][:1])
        for i in range(0,100,4):
            for m in MODES: batches('formal',m,rows['formal'][i:i+4])
    finally: stop_actor(actor)
    status('auditing')
    command(HERE/'summarize.py',[],'audit.log')
    status('complete',episodes=400)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    if args.probe: print(json.dumps(busy()))
    else:
        ROOT.mkdir(exist_ok=True)
        with (ROOT/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (ROOT/'completed.json').is_file():
                try:
                    fresh=busy()
                    while not fresh['available']:
                        status('waiting_for_gpu',observed=fresh)
                        time.sleep(45)
                        fresh=busy()
                    run()
                except BaseException as exc:
                    last=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
                    status('error',error=repr(exc),last=last)
                    raise
