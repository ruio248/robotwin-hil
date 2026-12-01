import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lock_selection import select


class SelectionTests(unittest.TestCase):
    def test_relative_error_and_failure_gain_choose_independently(self):
        rows=[dict(seed=1,step=1000,summary=dict(relative_mse=.1,qd_spearman=.2,
                  failure_selection_gain=-.1)),
              dict(seed=2,step=3000,summary=dict(relative_mse=.2,qd_spearman=.3,
                  failure_selection_gain=.4))]
        self.assertIs(select(rows,'relative_mse'),rows[0])
        self.assertIs(select(rows,'failure_selection_gain'),rows[1])


if __name__=='__main__':unittest.main()
