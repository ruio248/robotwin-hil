"""Verify immutable JG baseline and, later, all gated sliding training inputs."""
import argparse
import json
from pathlib import Path

from dataset import BASE, OUT, digest
from replay_validation import validate_operational_replay_gate

HERE=Path(__file__).resolve().parent


def verify_baseline(base,manifest):
    frozen=manifest['frozen_sha256']
    for name,expected in frozen.items():
        path=base/name
        if not path.is_file() or digest(path)!=expected:
            raise ValueError(f'Frozen baseline file mismatch: {path}')
    for seed,expected in manifest['source_npz_sha256'].items():
        path=base/'data'/f'{seed}_sft.npz'
        if not path.is_file() or digest(path)!=expected:
            raise ValueError(f'Baseline source archive mismatch: {path}')
    if len(manifest['training_scene_ids'])!=90 or len(manifest['validation_scene_ids'])!=10:
        raise ValueError('Unexpected split size')
    if len(manifest['source_npz_sha256'])!=100:
        raise ValueError('Incomplete source hash manifest')


def verify_sliding(out,manifest):
    audit=out/'DATA_AUDIT.json'
    gate=json.loads((out/'gate/420000_comparison.json').read_text())
    evidence=validate_operational_replay_gate(gate)
    if gate.get('operational_evidence')!=evidence:
        raise ValueError('Gate operational evidence record missing or stale')
    bulk=json.loads((out/'BULK_REPLAY_COMPLETE.json').read_text())
    stats=json.loads((out/'datasets/d100_stride2_statistics.json').read_text())
    parity=json.loads((out/'datasets/d100_stride2_original_parity.json').read_text())
    reward=json.loads((out/'REWARD_AUDIT.json').read_text())
    data=out/'datasets/d100_stride2.npz'
    if bulk['episodes']!=90 or len(bulk['traces'])!=90:
        raise ValueError('Incomplete bulk replay')
    if bulk['source_audit_sha256']!=digest(audit):
        raise ValueError('Source audit hash changed')
    if bulk['gate_sha256']!=digest(out/'gate/420000_comparison.json'):
        raise ValueError('Bulk replay gate hash changed')
    if bulk['operational_evidence']!=evidence:
        raise ValueError('Bulk replay operational evidence changed')
    if [row['scene_seed'] for row in bulk['traces']]!=manifest['training_scene_ids']:
        raise ValueError('Bulk replay seed order changed')
    if any(row['source_sha256']!=manifest['source_npz_sha256'][str(row['scene_seed'])]
           for row in bulk['traces']):
        raise ValueError('Bulk replay source hash changed')
    if not parity['parity_passed'] or parity['episodes']!=90 or parity['original_rows']!=3861:
        raise ValueError('Historical query parity missing')
    if stats['training_transitions']!=18536 or stats['original_query_transitions']!=3861:
        raise ValueError('Unexpected verified Stride2 count')
    if [row['scene_seed'] for row in stats['episode_stats']]!=manifest['training_scene_ids']:
        raise ValueError('Sliding dataset split/order changed')
    if stats['dataset_sha256']!=digest(data) or reward['source_dataset_sha256']!=stats['dataset_sha256']:
        raise ValueError('Dataset or reward audit hash mismatch')
    if parity.get('dataset_sha256')!=stats['dataset_sha256']:
        raise ValueError('Historical query parity applies to another dataset')
    return dict(dataset_sha256=stats['dataset_sha256'],training_transitions=18536,
                gate_sha256=bulk['gate_sha256'],bulk_manifest_sha256=digest(out/'BULK_REPLAY_COMPLETE.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--sliding-only',action='store_true')
    args=p.parse_args()
    if args.baseline_only and args.sliding_only:
        p.error('Select one verification mode')
    manifest=json.loads((HERE/'JG_BASELINE_MANIFEST.json').read_text())
    if not args.sliding_only:
        verify_baseline(BASE,manifest)
        print('JG frozen baseline and 100 source archives match committed SHA-256 manifest.',flush=True)
    if not args.baseline_only:
        result=verify_sliding(OUT,manifest)
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
