import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify_local_bulk
import verify_jg_training


class PostBulkGateTests(unittest.TestCase):
    def test_incomplete_bulk_manifest_rejected_before_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            (out/'gate').mkdir()
            (out/'DATA_AUDIT.json').write_text(json.dumps(dict(splits={'d100_train':[420000]})))
            (out/'gate/420000_comparison.json').write_text('{}')
            (out/'BULK_REPLAY_COMPLETE.json').write_text('{}')
            with patch.object(verify_local_bulk,'OUT',out):
                with self.assertRaises((KeyError,ValueError)):
                    verify_local_bulk.verify()

    def test_training_completion_requires_all_four_valid_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder);target=out/'training/stride2/1042';target.mkdir(parents=True)
            stats={'dataset_sha256':'data'}
            curve=[dict(step=step,validation={'mc_mse':1.}) for step in (1000,3000,5000,10000)]
            (target/'curve.json').write_text(json.dumps(curve))
            (target/'training_manifest.json').write_text(json.dumps(dict(seed=1042,stride=2,
                updates=10000,train_dataset_sha256='data')))
            for step in (1000,3000,5000,10000):
                torch.save(dict(seed=1042,stride=2,step=step,method='sarsa_style',
                    dataset_sha256='data',model={'weight':torch.tensor([1.])}),target/f'q_{step}.pt')
            with patch.object(verify_jg_training,'OUT',out):
                self.assertEqual(len(verify_jg_training.verify_seed(1042,stats)['checkpoints_sha256']),4)
                (target/'q_3000.pt').unlink()
                with self.assertRaises(FileNotFoundError):
                    verify_jg_training.verify_seed(1042,stats)


if __name__=='__main__':unittest.main()
