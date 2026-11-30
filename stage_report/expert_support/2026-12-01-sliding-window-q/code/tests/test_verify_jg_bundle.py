import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataset import digest
from replay_validation import validate_operational_replay_gate
from verify_jg_bundle import verify_baseline, verify_sliding


class JGBundleTests(unittest.TestCase):
    def test_baseline_and_sliding_hash_gates(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'base';out=root/'sliding'
            (base/'data').mkdir(parents=True);(base/'models').mkdir()
            ids=list(range(100));train=ids[:90];validation=ids[90:]
            frozen={}
            for name in ('train_offline_q.py','models/d.pt','split.json','extra_train.json'):
                path=base/name;path.write_bytes(name.encode());frozen[name]=digest(path)
            source={}
            for seed in ids:
                path=base/'data'/f'{seed}_sft.npz';path.write_bytes(str(seed).encode())
                source[str(seed)]=digest(path)
            manifest=dict(frozen_sha256=frozen,source_npz_sha256=source,
                          training_scene_ids=train,validation_scene_ids=validation)
            verify_baseline(base,manifest)
            (base/'models/d.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Frozen baseline'):
                verify_baseline(base,manifest)
            (base/'models/d.pt').write_bytes(b'models/d.pt')
            (out/'gate').mkdir(parents=True);(out/'datasets').mkdir()
            def write(name,value):
                path=out/name;path.write_text(json.dumps(value));return path
            replay=dict(seed=420000,source_sha256=source['0'],encoder_sha256='encoder',
                        discriminator_sha256='d',query_boundaries_checked=3,rgb_exact=True,
                        state_max_abs_error=0.,geometry_max_abs_error=0.,
                        query_feature_max_abs_error=0.,final_step=20,success=False)
            gate_payload=dict(seed=420000,replay_consistency_gate_passed=True,
                original_archive_query_checks_passed=True,
                strict_original_pose_velocity_archive_check_satisfied=False,
                first_run=replay,second_run=replay.copy(),
                comparison=dict(rgb_hashes_exact=True,physical_actions_exact=True,
                    physics_max_abs_error=0.,feature_max_abs_error=0.,d_score_max_abs_error=0.))
            gate_payload['operational_evidence']=validate_operational_replay_gate(gate_payload)
            gate=write('gate/420000_comparison.json',gate_payload)
            audit=out/'DATA_AUDIT.json';audit.write_bytes(b'original source audit')
            traces=[dict(scene_seed=seed,source_sha256=source[str(seed)],trace_sha256='x') for seed in train]
            write('BULK_REPLAY_COMPLETE.json',dict(episodes=90,traces=traces,
                 source_audit_sha256=digest(audit),gate_sha256=digest(gate),
                 operational_evidence=validate_operational_replay_gate(gate_payload)))
            data=out/'datasets/d100_stride2.npz';data.write_bytes(b'verified dataset')
            write('datasets/d100_stride2_statistics.json',dict(training_transitions=18536,
                  original_query_transitions=3861,dataset_sha256=digest(data),
                  episode_stats=[dict(scene_seed=seed) for seed in train]))
            write('datasets/d100_stride2_original_parity.json',dict(parity_passed=True,
                  episodes=90,original_rows=3861,dataset_sha256=digest(data)))
            write('REWARD_AUDIT.json',dict(source_dataset_sha256=digest(data)))
            self.assertEqual(verify_sliding(out,manifest)['training_transitions'],18536)
            parity_path=out/'datasets/d100_stride2_original_parity.json'
            parity=json.loads(parity_path.read_text());parity['dataset_sha256']='stale'
            parity_path.write_text(json.dumps(parity))
            with self.assertRaisesRegex(ValueError,'parity applies to another dataset'):
                verify_sliding(out,manifest)
            parity['dataset_sha256']=digest(data);parity_path.write_text(json.dumps(parity))
            data.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'Dataset or reward audit'):
                verify_sliding(out,manifest)


if __name__=='__main__':unittest.main()
