"""Critical source and checkpoint-selection invariants for the cup MC control."""

import json
import unittest
from pathlib import Path

from experiments.active_enhanced_sampling_20261203.cup_mc_training import (
    select_checkpoint_step, validate_training_sources)


class CupMcTrainingTest(unittest.TestCase):
    def test_archived_training_split_cannot_touch_formal_scenes(self):
        base = Path('/hdd/robotwin-hil-worktrees/dagger-audit/outputs')
        formal = Path(__file__).resolve().parents[3] / 'stage_report/expert_support/2026-12-03-active-enhanced-sampling/CUP_SCENES_PROPOSED.json'
        source = validate_training_sources(
            base / 'occupancy_cup_20261125/collect/trace/manifest.json',
            base / 'occupancy_cup_paired_td_20261125/training.json', formal)
        self.assertEqual(len(source['train_ids']), 16)
        self.assertEqual(len(source['validation_ids']), 4)
        self.assertEqual(len(source['source_ids']), 20)
        self.assertTrue(set(source['train_ids']).isdisjoint(source['formal_ids']))
        self.assertTrue(set(source['validation_ids']).isdisjoint(source['formal_ids']))

    def test_selection_uses_only_validation_mc_rmse(self):
        curve = [
            {'step': 1000, 'validation': {'mc_rmse': 3.0}, 'train': {'mc_rmse': 0.1}},
            {'step': 3000, 'validation': {'mc_rmse': 2.0}, 'train': {'mc_rmse': 0.2}},
            {'step': 5000, 'validation': {'mc_rmse': 2.0}, 'train': {'mc_rmse': 0.01}},
        ]
        self.assertEqual(select_checkpoint_step(curve), 3000)
        with self.assertRaises(ValueError):
            select_checkpoint_step([])


if __name__ == '__main__':
    unittest.main()
