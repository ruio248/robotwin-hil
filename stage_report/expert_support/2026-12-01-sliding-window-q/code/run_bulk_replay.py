"""Replay D100 archived actions after strict operational double-replay evidence."""
import json
import subprocess
import sys
from pathlib import Path

from dataset import OUT, digest
from replay_validation import validate_operational_replay_gate

CODE=Path(__file__).resolve().parent
BASE=Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130')
UNITS=('resample-oracle12-dual-development-20261130.service',
       'resample-finish-after-dev-dual-20261130.service',
       'oracle-local-multiplex-pilot-20261130.service')


def trace_record(seed,source,target,report,gate):
    if not (report['source_sha256']==digest(source) and
            report['trace_sha256']==digest(target) and
            report['discriminator_sha256']==gate['first_run']['discriminator_sha256'] and
            report['encoder_sha256']==gate['first_run']['encoder_sha256'] and
            report['rgb_exact'] and report['state_max_abs_error']==0 and
            report['geometry_max_abs_error']<=1e-6 and
            report['seed']==seed):
        raise ValueError(f'Invalid replay cache for seed {seed}')
    return dict(scene_seed=seed,source_sha256=report['source_sha256'],
                trace_sha256=report['trace_sha256'])


def safe_to_run():
    if not (BASE/'EXPERIMENT_PIPELINE_COMPLETE').is_file():
        raise RuntimeError('canonical Oracle and conditional online pipeline is still active')
    for unit in UNITS:
        result=subprocess.run(['systemctl','--user','is-active','--quiet',unit],check=False)
        if result.returncode==0: raise RuntimeError(f'active canonical service: {unit}')


def main():
    safe_to_run()
    audit=json.loads((OUT/'DATA_AUDIT.json').read_text())
    gate=json.loads((OUT/'gate/420000_comparison.json').read_text())
    evidence=validate_operational_replay_gate(gate)
    if gate.get('operational_evidence')!=evidence:
        raise RuntimeError('gate operational evidence record missing or stale')
    if gate['first_run']['source_sha256']!=audit['episodes']['420000']['sha256']:
        raise RuntimeError('gate source does not match audited D100 episode')
    for row in (gate['first_run'],gate['second_run']):
        trace=Path(row['trace'])
        if not trace.is_file() or digest(trace)!=row['trace_sha256']:
            raise RuntimeError('gate replay trace hash changed')
    ids=audit['splits']['d100_train']
    (OUT/'physical_trace').mkdir(parents=True,exist_ok=True)
    verified=[]
    for index,seed in enumerate(ids,1):
        safe_to_run()
        source=Path('/hdd/robotwin-hil-worktrees/dagger-audit')/audit['episodes'][str(seed)]['path']
        assert digest(source)==audit['episodes'][str(seed)]['sha256']
        target=OUT/'physical_trace'/f'{seed}_full.npz'
        report=target.with_suffix('.json')
        if target.is_file() and report.is_file():
            existing=json.loads(report.read_text())
            try: record=trace_record(seed,source,target,existing,gate)
            except (ValueError,KeyError): pass
            else:
                print(f'[{index}/{len(ids)}] cached {seed}',flush=True)
                verified.append(record)
                continue
        print(f'[{index}/{len(ids)}] replay {seed}',flush=True)
        with (OUT/'physical_trace'/f'{seed}_full.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(CODE/'replay_episode.py'),
                            '--seed',str(seed),'--run-id','full'],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads(report.read_text())
        verified.append(trace_record(seed,source,target,result,gate))
    manifest=dict(episodes=len(verified),source_audit_sha256=digest(OUT/'DATA_AUDIT.json'),
        gate_sha256=digest(OUT/'gate/420000_comparison.json'),
        operational_evidence=evidence,traces=verified,
        direct_original_pose_velocity_check_satisfied=False)
    (OUT/'BULK_REPLAY_COMPLETE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Replayed and verified {len(ids)} D100 training episodes',flush=True)


if __name__=='__main__': main()
