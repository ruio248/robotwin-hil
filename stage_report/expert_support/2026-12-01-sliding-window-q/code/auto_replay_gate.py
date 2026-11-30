"""After canonical completion, run strict gate then resumable D100 action replay."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from replay_episode import BASE, OUT, CANONICAL_UNITS, canonical_unit_active
from replay_validation import validate_operational_replay_gate


def ready(marker, is_active):
    return Path(marker).is_file() and not any(is_active(unit) for unit in CANONICAL_UNITS)


def main():
    gate=OUT/'gate'
    gate.mkdir(parents=True,exist_ok=True)
    lock=gate/'auto_gate.lock'
    with lock.open('a') as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('single-episode gate watcher is already running')
        completed=gate/'420000_comparison.json'
        attempted=gate/'auto_gate_attempt.json'
        marker=BASE/'EXPERIMENT_PIPELINE_COMPLETE'
        while not ready(marker,canonical_unit_active):
            print('Waiting for canonical pipeline marker and all three services inactive.',flush=True)
            time.sleep(30)
        if not completed.exists():
            if attempted.exists():
                raise RuntimeError('Previous gate attempt was interrupted or failed; manual review required')
            attempted.write_text(json.dumps(dict(started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                marker=str(marker),services=list(CANONICAL_UNITS)))+'\n')
            script=Path(__file__).resolve().parent/'run_replay_gate.sh'
            with (gate/'auto_gate.log').open('w') as log:
                result=subprocess.run(('bash',str(script)),stdout=log,stderr=subprocess.STDOUT,check=False)
            if result.returncode==0:
                if not completed.is_file(): raise RuntimeError('gate script returned success without comparison JSON')
                print(f'Single-episode gate complete: {completed}',flush=True)
            elif result.returncode==2:
                attempted.unlink()
                raise RuntimeError('gate readiness changed before replay; inspect auto_gate.log and restart watcher')
            else:
                raise RuntimeError(f'gate failed with exit {result.returncode}; inspect auto_gate.log; no automatic retry')
        gate_result=json.loads(completed.read_text())
        evidence=validate_operational_replay_gate(gate_result)
        if gate_result.get('operational_evidence')!=evidence:
            raise RuntimeError('gate operational evidence record missing or stale')
        print(f'Operational replay evidence passed: {evidence}; original full pose/velocity remains unarchived.',flush=True)
        bulk=OUT/'BULK_REPLAY_COMPLETE.json'
        if bulk.exists():
            print(f'Bulk action replay already complete: {bulk}',flush=True)
            return
        bulk_attempt=OUT/'bulk_replay_attempt.json'
        if bulk_attempt.exists():
            raise RuntimeError('Prior bulk replay stopped; inspect logs and resume deliberately')
        bulk_attempt.write_text(json.dumps(dict(started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            gate=str(completed),evidence=evidence))+'\n')
        with (OUT/'bulk_replay_auto.log').open('w') as log:
            result=subprocess.run((sys.executable,'-u',str(Path(__file__).resolve().parent/'run_bulk_replay.py')),
                                  stdout=log,stderr=subprocess.STDOUT,check=False)
        if result.returncode!=0 or not bulk.is_file():
            raise RuntimeError(f'Bulk replay stopped with exit {result.returncode}; inspect bulk_replay_auto.log')
        print(f'Verified 90 archived-action replays: {bulk}. Dataset build and training remain separate.',flush=True)


if __name__=='__main__': main()
