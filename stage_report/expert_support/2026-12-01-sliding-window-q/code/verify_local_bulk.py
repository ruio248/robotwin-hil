"""Verify 90 archived-action replay caches before constructing any sliding rows."""
import json

from dataset import OUT, REPO, digest, validate_trace_manifest
from replay_validation import validate_operational_replay_gate


def verify():
    audit_file=OUT/'DATA_AUDIT.json'
    gate_file=OUT/'gate/420000_comparison.json'
    bulk_file=OUT/'BULK_REPLAY_COMPLETE.json'
    audit=json.loads(audit_file.read_text())
    gate=json.loads(gate_file.read_text())
    bulk=json.loads(bulk_file.read_text())
    evidence=validate_operational_replay_gate(gate)
    if gate.get('operational_evidence')!=evidence:
        raise ValueError('Gate evidence record differs from strict validation')
    ids=audit['splits']['d100_train']
    if len(ids)!=90 or bulk['episodes']!=90 or len(bulk['traces'])!=90:
        raise ValueError('Incomplete D100 training replay')
    if [row['scene_seed'] for row in bulk['traces']]!=ids:
        raise ValueError('Replayed scene order differs from frozen split')
    if bulk['source_audit_sha256']!=digest(audit_file) or bulk['gate_sha256']!=digest(gate_file):
        raise ValueError('Replay evidence source hashes differ')
    if bulk['operational_evidence']!=evidence or bulk['direct_original_pose_velocity_check_satisfied'] is not False:
        raise ValueError('Replay evidence limitation is misstated')
    for row in bulk['traces']:
        seed=row['scene_seed']
        source=REPO/audit['episodes'][str(seed)]['path']
        if row['source_sha256']!=audit['episodes'][str(seed)]['sha256'] or digest(source)!=row['source_sha256']:
            raise ValueError(f'Source archive hash differs: {seed}')
        trace=OUT/'physical_trace'/f'{seed}_full.npz'
        report=json.loads(trace.with_suffix('.json').read_text())
        validate_trace_manifest(trace,report,row['source_sha256'],
            evidence['discriminator_sha256'],evidence['encoder_sha256'])
        if (digest(trace)!=row['trace_sha256'] or report['seed']!=seed or
                report['final_step']!=audit['episodes'][str(seed)]['physical_action_steps'] or
                bool(report['success'])!=audit['episodes'][str(seed)]['success']):
            raise ValueError(f'Replay cache mismatches frozen episode: {seed}')
    return dict(replay_manifest_sha256=digest(bulk_file),gate_sha256=digest(gate_file),
                verified_episodes=90,source_audit_sha256=digest(audit_file),
                original_full_pose_velocity_directly_verified=False)


def main():
    result=verify()
    target=OUT/'BULK_REPLAY_VALIDATION.json'
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
