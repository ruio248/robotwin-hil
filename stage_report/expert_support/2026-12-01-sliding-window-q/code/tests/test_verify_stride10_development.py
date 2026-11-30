import json
import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataset import digest
from verify_stride10_development import expected_keys, verify_snapshot


class BaselineVerificationTests(unittest.TestCase):
    def test_exact_development_snapshot_and_final_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'development_evaluation.json'
            anchors=[dict(scene_seed=430000+i) for i in range(8)]
            paths={};models={}
            for key in expected_keys():
                local=key.replace('sarsa/D100/','stride10/')
                path=root/(local.replace('/','_')+'.pt');path.write_bytes(local.encode())
                paths[local]=path
                models[key]=dict(checkpoint=str(path),
                    q_scores={str(row['scene_seed']):[0.]*32 for row in anchors},
                    summary=dict(relative_mse=1.,spearman=.5))
            original=dict(stage='development',anchors=anchors,models=models)
            source.write_text(json.dumps(original))
            snapshot=dict(stage='development',source_sha256=digest(source),anchor_count=8,
                          models=copy.deepcopy(models))
            self.assertEqual(len(verify_snapshot(snapshot,original,source,paths)),12)
            snapshot['stage']='final'
            with self.assertRaisesRegex(ValueError,'Only development'):
                verify_snapshot(snapshot,original,source,paths)
            snapshot['stage']='development';snapshot['models'][next(iter(models))]['summary']['relative_mse']=9.
            with self.assertRaisesRegex(ValueError,'Historical values differ'):
                verify_snapshot(snapshot,original,source,paths)


if __name__=='__main__':unittest.main()
