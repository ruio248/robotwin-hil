import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import auto_final_oracle
from dataset import digest


class FinalWatcherTests(unittest.TestCase):
    def test_existing_completion_requires_result_and_figure_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            results=out/'FINAL_ORACLE_RESULTS.json';results.write_text('{}')
            report=out/'FINAL_REPORT.md';report.write_text('# Verified report\n')
            figure=out/'final.png';figure.write_bytes(b'real plotted bytes')
            complete=out/'FINAL_ORACLE_COMPLETE.json'
            row=dict(stage='final',anchor_count=4,selection_basis='development_only',
                     final_results_sha256=digest(results),
                     final_report_sha256=digest(report),
                     figures={'final.png':dict(path=str(figure),sha256=digest(figure))})
            complete.write_text(json.dumps(row))
            with patch.object(auto_final_oracle,'OUT',out):
                auto_final_oracle.validate_existing_complete(complete)
                figure.write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError,'figure hash'):
                    auto_final_oracle.validate_existing_complete(complete)


if __name__=='__main__':unittest.main()
