import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_q_phase as phase
import summarize_development as summary
from dataset import digest


class PhaseDiagnosticsTests(unittest.TestCase):
    def test_phase_statistics_count_and_error(self):
        data = dict(phase=np.array([0, 0, 2, 4, 6, 8], dtype=np.int8),
                    reward=np.array([1, 3, 2, 4, 6, 8], dtype=np.float32),
                    mc_return=np.array([2, 4, 4, 8, 12, 16], dtype=np.float32),
                    original=np.array([True, True, False, False, False, False]))
        q = np.array([1, 3, 2, 4, 6, 8], dtype=np.float32)
        result = phase.phase_statistics(data, q)
        self.assertEqual(list(result), ['0', '2', '4', '6', '8'])
        self.assertEqual(result['0']['count'], 2)
        self.assertAlmostEqual(result['0']['mc_mse'], 1.)
        self.assertAlmostEqual(result['4']['mc_rmse'], 4.)
        self.assertAlmostEqual(result['0']['reward_mean'], 2.)
        self.assertAlmostEqual(result['8']['q_mean'], 8.)

    def test_phase_statistics_rejects_missing_or_nonfinite_phase(self):
        data = dict(phase=np.array([0, 2, 4, 6]), reward=np.ones(4),
                    mc_return=np.ones(4), original=np.array([1, 0, 0, 0], dtype=bool))
        with self.assertRaises(ValueError):
            phase.phase_statistics(data, np.ones(4))
        data['phase'] = np.array([0, 2, 4, 6, 8])
        data['reward'] = np.ones(5)
        data['mc_return'] = np.ones(5)
        data['original'] = np.array([1, 0, 0, 0, 0], dtype=bool)
        with self.assertRaises(ValueError):
            phase.phase_statistics(data, np.array([1, 1, np.nan, 1, 1]))

    def test_locked_checkpoint_checks_development_and_dataset_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/'datasets').mkdir()
            (out/'training/stride2/1042').mkdir(parents=True)
            dataset = out/'datasets/d100_stride2.npz'
            dataset.write_bytes(b'data')
            checkpoint = out/'training/stride2/1042/q_10000.pt'
            checkpoint.write_bytes(b'model')
            development = dict(stage='development', anchors=[{}]*8,
                models={f'stride2/seed{seed}/step10000': dict(
                    summary=dict(relative_mse=float(seed), spearman=.1),
                    checkpoint_sha256=digest(checkpoint)) for seed in (1042, 2042, 3042)})
            dev_path = out/'oracle_development_evaluation.json'
            dev_path.write_text(json.dumps(development))
            lock = dict(selection_basis='development_only',
                sliding_model_key='stride2/seed1042/step10000',
                development_evaluation_sha256=digest(dev_path))
            (out/'oracle_selection_lock.json').write_text(json.dumps(lock))
            stats = dict(stride=2, training_transitions=18536,
                         original_query_transitions=3861, dataset_sha256=digest(dataset))
            (out/'datasets/d100_stride2_statistics.json').write_text(json.dumps(stats))
            (out/'TRAINING_COMPLETE.json').write_text(json.dumps(
                dict(dataset_sha256=digest(dataset), seeds=[1042, 2042, 3042])))
            with patch.object(phase, 'OUT', out):
                self.assertEqual(phase.locked_checkpoint(), ('stride2/seed1042/step10000', checkpoint))
                lock['sliding_model_key'] = 'stride2/seed2042/step10000'
                (out/'oracle_selection_lock.json').write_text(json.dumps(lock))
                with self.assertRaises(ValueError):
                    phase.locked_checkpoint()

    def test_summary_rejects_stale_or_incomplete_phase_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/'datasets').mkdir()
            (out/'training/stride2/1042').mkdir(parents=True)
            (out/'datasets/d100_stride2.npz').write_bytes(b'data')
            checkpoint = out/'training/stride2/1042/q_10000.pt'
            checkpoint.write_bytes(b'model')
            (out/'oracle_development_evaluation.json').write_text('{}')
            (out/'oracle_selection_lock.json').write_text(json.dumps(
                dict(sliding_model_key='stride2/seed1042/step10000')))
            row = dict(count=1,mc_mse=1.,mc_rmse=1.,mc_return_mean=1.,
                       reward_mean=1.,reward_std=0.,q_mean=1.,q_std=0.)
            report = dict(stage='development_locked',model_key='stride2/seed1042/step10000',
                selection_lock_sha256=digest(out/'oracle_selection_lock.json'),
                development_evaluation_sha256=digest(out/'oracle_development_evaluation.json'),
                dataset_sha256=digest(out/'datasets/d100_stride2.npz'),
                checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                count=18536,original_query_count=3861,
                phase={str(k):dict(row) for k in (0,2,4,6,8)})
            report['phase']['0']['count']=18532
            path=out/'PHASE_DIAGNOSTICS.json'
            path.write_text(json.dumps(report))
            with patch.object(summary,'OUT',out):
                self.assertEqual(summary.validated_phase_diagnostics()['count'],18536)
                report['phase']['2']['count']=0
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    summary.validated_phase_diagnostics()


if __name__ == '__main__':
    unittest.main()
