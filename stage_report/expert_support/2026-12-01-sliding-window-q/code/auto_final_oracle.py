"""Run the sealed final Oracle comparison only after post-bulk development lock."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from auto_replay_gate import ready
from dataset import BASE, OUT, digest
from replay_episode import canonical_unit_active

POST_UNIT='resample-sliding-post-bulk-20261130.service'
CODE=Path(__file__).resolve().parent


def post_service_active():
    return subprocess.run(('systemctl','--user','is-active','--quiet',POST_UNIT),
                          check=False).returncode==0


def validate_existing_complete(path):
    row=json.loads(path.read_text())
    if row['stage']!='final' or row['anchor_count']!=4 or row['selection_basis']!='development_only':
        raise ValueError('Final completion marker is invalid')
    if row['final_results_sha256']!=digest(OUT/'FINAL_ORACLE_RESULTS.json'):
        raise ValueError('Final result hash changed')
    if row['final_report_sha256']!=digest(OUT/'FINAL_REPORT.md'):
        raise ValueError('Final report hash changed')
    for item in row['figures'].values():
        if digest(Path(item['path']))!=item['sha256']:
            raise ValueError('Final figure hash changed')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'auto_final_oracle.lock').open('a') as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Final Oracle watcher already running')
        complete=OUT/'FINAL_ORACLE_COMPLETE.json'
        if complete.is_file():
            validate_existing_complete(complete)
            print('Verified existing final Oracle result; no rerun.',flush=True)
            return
        while not ready(BASE/'EXPERIMENT_PIPELINE_COMPLETE',canonical_unit_active):
            print('Waiting for canonical experiment completion.',flush=True)
            time.sleep(30)
        post=OUT/'POST_BULK_COMPLETE.json'
        while not post.is_file():
            if not post_service_active():
                raise RuntimeError('Post-bulk development worker ended without completion')
            print('Waiting for verified Stride2 training and development selection lock.',flush=True)
            time.sleep(30)
        if not (BASE/'oracle12/ORACLE_FINAL_COMPLETE').is_file():
            raise RuntimeError('Frozen final Oracle benchmark is incomplete')
        attempt=OUT/'FINAL_ORACLE_ATTEMPT.json'
        if attempt.exists():
            raise RuntimeError('Prior final Oracle attempt stopped; inspect logs before any rerun')
        attempt.write_text(json.dumps(dict(started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            post_bulk_sha256=digest(post)))+'\n')
        log=OUT/'final_oracle.log'
        with log.open('w') as handle:
            result=subprocess.run((sys.executable,'-u',str(CODE/'finalize_oracle.py')),
                                  stdout=handle,stderr=subprocess.STDOUT,check=False)
        if result.returncode!=0 or not complete.is_file():
            raise RuntimeError(f'Final Oracle failed with exit {result.returncode}; inspect {log}')
        validate_existing_complete(complete)
        print(f'Final Oracle comparison complete: {complete}',flush=True)


if __name__=='__main__':main()
