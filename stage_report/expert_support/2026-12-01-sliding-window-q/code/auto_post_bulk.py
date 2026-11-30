"""After verified D100 replay, build Stride2, train on JG, evaluate development."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from auto_replay_gate import ready
from dataset import BASE, OUT, digest
from replay_episode import canonical_unit_active
from verify_local_bulk import verify as verify_bulk

CODE=Path(__file__).resolve().parent
GATE_UNIT='resample-sliding-operational-after-main-20261130.service'
JG_UNIT='resample-sliding-sarsa-20261130.service'
JG_OUT='/ssd_data/resample_sliding_q_20261130'
JG_PYTHON='/home/ruihao/train_critic/.venv/bin/python3'


def command(name,args):
    folder=OUT/'post_bulk_logs';folder.mkdir(exist_ok=True)
    log=folder/f'{name}.log'
    print(f'[{name}] running: {args}; log={log}',flush=True)
    with log.open('w') as stream:
        result=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=False)
    if result.returncode!=0:
        raise RuntimeError(f'{name} failed with exit {result.returncode}; inspect {log}')


def service_active(unit):
    return subprocess.run(('systemctl','--user','is-active','--quiet',unit),check=False).returncode==0


def ensure_dataset():
    source=OUT/'datasets/d100_stride2.npz'
    stats_file=OUT/'datasets/d100_stride2_statistics.json'
    if source.is_file() and stats_file.is_file():
        stats=json.loads(stats_file.read_text())
        if stats['dataset_sha256']==digest(source) and stats['training_transitions']==18536:
            print('Verified cached Stride2 dataset; skipping rebuild.',flush=True)
            return
    command('build_stride2',(sys.executable,str(CODE/'dataset.py'),'--stride','2'))


def ensure_parity():
    parity=OUT/'datasets/d100_stride2_original_parity.json'
    if parity.is_file():
        row=json.loads(parity.read_text())
        if row['parity_passed'] and row['dataset_sha256']==digest(OUT/'datasets/d100_stride2.npz'):
            print('Verified original-query parity; skipping repeat.',flush=True)
            return
    command('stride10_parity',(sys.executable,str(CODE/'validate_stride10_parity.py')))


def ensure_reward_audit():
    source=OUT/'REWARD_AUDIT.json'
    if source.is_file():
        row=json.loads(source.read_text())
        if row['source_dataset_sha256']==digest(OUT/'datasets/d100_stride2.npz'):
            print('Verified frozen-D reward audit; skipping repeat.',flush=True)
            return
    command('reward_audit',(sys.executable,str(CODE/'reward_audit.py')))


def remote(args, *, capture=True):
    result=subprocess.run(('ssh','-o','BatchMode=yes','JG',*args),
                          check=False,text=True,capture_output=capture)
    if result.returncode!=0:
        raise RuntimeError(f'JG command failed: {args}; {result.stderr or result.stdout}')
    return result.stdout.strip() if capture else ''


def ensure_handoff():
    # `test -f` is allowed to fail while the dataset has not yet been transferred.
    present=subprocess.run(('ssh','-o','BatchMode=yes','JG','test','-f',
                            f'{JG_OUT}/HANDOFF_VERIFIED.json'),check=False).returncode==0
    if present:
        remote((f'SLIDING_BASE=/ssd_data/resample_offline_q_20261130',
                f'SLIDING_OLD=/ssd_data/resample_offline_q_20261130',
                f'SLIDING_OUT={JG_OUT}',f'SLIDING_REPO={JG_OUT}',
                JG_PYTHON,f'{JG_OUT}/code/verify_jg_bundle.py'))
        print('Verified existing JG dataset handoff.',flush=True)
        return
    command('handoff_jg',('bash',str(CODE/'handoff_jg_verified_data.sh')))


def ensure_jg_training():
    complete=f'{JG_OUT}/TRAINING_COMPLETE.json'
    if subprocess.run(('ssh','-o','BatchMode=yes','JG','test','-f',complete),check=False).returncode==0:
        remote((f'SLIDING_BASE=/ssd_data/resample_offline_q_20261130',
                f'SLIDING_OLD=/ssd_data/resample_offline_q_20261130',
                f'SLIDING_OUT={JG_OUT}',f'SLIDING_REPO={JG_OUT}',
                JG_PYTHON,f'{JG_OUT}/code/verify_jg_training.py'))
        return
    attempt=OUT/'JG_TRAINING_ATTEMPT.json'
    active=subprocess.run(('ssh','-o','BatchMode=yes','JG','systemctl','--user',
                           'is-active','--quiet',JG_UNIT),check=False).returncode==0
    if not attempt.exists():
        if active: raise RuntimeError('JG training unit active without local attempt record')
        attempt.write_text(json.dumps(dict(started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            unit=JG_UNIT,dataset_sha256=json.loads((OUT/'datasets/d100_stride2_statistics.json').read_text())['dataset_sha256']))+'\n')
        remote(('systemd-run','--user',f'--unit={JG_UNIT[:-8]}','--property=Restart=no',
                '--property=TimeoutStartSec=infinity','--collect','/bin/bash',
                f'{JG_OUT}/code/run_jg_3seeds_after_gate.sh'))
    elif not active:
        raise RuntimeError('Prior JG training attempt stopped without completion; inspect remote logs')
    while True:
        if subprocess.run(('ssh','-o','BatchMode=yes','JG','test','-f',complete),check=False).returncode==0:
            remote((f'SLIDING_BASE=/ssd_data/resample_offline_q_20261130',
                    f'SLIDING_OLD=/ssd_data/resample_offline_q_20261130',
                    f'SLIDING_OUT={JG_OUT}',f'SLIDING_REPO={JG_OUT}',
                    JG_PYTHON,f'{JG_OUT}/code/verify_jg_training.py'))
            return
        active=subprocess.run(('ssh','-o','BatchMode=yes','JG','systemctl','--user',
                               'is-active','--quiet',JG_UNIT),check=False).returncode==0
        if not active: raise RuntimeError('JG training unit ended without TRAINING_COMPLETE.json')
        print('JG Stride2 three-seed training in progress.',flush=True)
        time.sleep(30)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'auto_post_bulk.lock').open('a') as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('post-bulk worker already running')
        if (OUT/'POST_BULK_COMPLETE.json').is_file():
            print('Post-bulk experiment already complete.',flush=True);return
        marker=BASE/'EXPERIMENT_PIPELINE_COMPLETE'
        while not ready(marker,canonical_unit_active):
            print('Waiting for canonical pipeline and services to finish.',flush=True)
            time.sleep(30)
        bulk=OUT/'BULK_REPLAY_COMPLETE.json'
        while not bulk.is_file():
            if not service_active(GATE_UNIT):
                raise RuntimeError('gate/bulk watcher stopped before verified 90-episode replay')
            print('Waiting for 90 verified archived-action replays.',flush=True)
            time.sleep(30)
        result=verify_bulk()
        (OUT/'BULK_REPLAY_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
        ensure_dataset();ensure_parity();ensure_reward_audit()
        ensure_handoff();ensure_jg_training()
        (OUT/'training/stride2').mkdir(parents=True,exist_ok=True)
        command('pull_jg_checkpoints',('rsync','-a',
            f'JG:{JG_OUT}/training/stride2/',str(OUT/'training/stride2/')+'/'))
        command('pull_jg_complete',('rsync','-a',f'JG:{JG_OUT}/TRAINING_COMPLETE.json',str(OUT/'TRAINING_COMPLETE.json')))
        command('verify_local_training',(sys.executable,str(CODE/'verify_jg_training.py')))
        command('oracle_development',(sys.executable,str(CODE/'evaluate_oracle_sliding.py'),
                                      '--stage','development'))
        command('lock_development',(sys.executable,str(CODE/'lock_development_selection.py')))
        command('phase_diagnostics',(sys.executable,str(CODE/'analyze_q_phase.py')))
        command('summary',(sys.executable,str(CODE/'summarize_development.py')))
        command('figures',(sys.executable,str(CODE/'render_results.py')))
        result=dict(stage='development_only',replayed_episodes=90,
            dataset_sha256=digest(OUT/'datasets/d100_stride2.npz'),
            training_complete_sha256=digest(OUT/'TRAINING_COMPLETE.json'),
            training_results_sha256=digest(OUT/'TRAINING_RESULTS.json'),
            oracle_results_sha256=digest(OUT/'ORACLE_RESULTS.json'),
            phase_diagnostics_sha256=digest(OUT/'PHASE_DIAGNOSTICS.json'),
            final_anchors_accessed=False)
        (OUT/'POST_BULK_COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
