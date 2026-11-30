# Sliding Window Q acceptance checklist

This checklist records the completed execution and verification gates.

## Before simulator use

- [x] Inventory 100 source NPZ files and hash each one (`DATA_AUDIT.json`).
- [x] Verify all 24 historical D50/D100 SARSA checkpoints on the fixed 10-episode Stride10 validation set (`STRIDE10_PARITY.json`).
- [x] Freeze and independently recompute the 12-checkpoint D100 Stride10 **development-only** Oracle baseline (`stride10_baseline_development.json` and `stride10_baseline_verification.json`); numerical difference is zero with the canonical four-thread CPU setting.
- [x] Establish independent worktree/output and freeze SFT, D, encoder, normalization, reward, Q architecture, split and Oracle files.
- [x] Verify no D100 original rollout full-pose/velocity snapshot is available in the source directories. Oracle 430xxx snapshots refer to different trajectories.
- [x] Unit-test H10 window boundaries, partial terminal handling, `t+10` bootstrap, reward source, and direct replay safety.
- [x] Wait for canonical `EXPERIMENT_PIPELINE_COMPLETE` and all three canonical user services inactive. The benchmark's final verifier passed before the marker was written.

## Single-episode exact replay gate

- [x] Automatic gate replayed D100 seed `420000` twice using archived executed absolute actions and no policy client.
- [x] Each run matched **all 22 archived query** RGB/state exactly, object positions exactly, final step/outcome exactly, and query features exactly.
- [x] The two new runs agreed on full object pose/velocity, robot qpos/qvel, task stage, RGB hash, features and frozen D scores; their trace hashes matched.
- [x] Inspected `gate/420000_comparison.json`, both per-run reports and logs. The first attempt stopped at a query-feature batch-size mismatch; the failed log is preserved as `gate/420000_gate1_failed_batch.log`. After the source batch-size fix (`257a5c4`), the full two-run gate passed. No failed trace was used for training.
- [x] Recorded the original archive's missing orientation/velocity direct-check limit; no direct original full-pose equivalence is claimed.
- [x] Operational evidence criteria in `PROTOCOL.md` passed before the watcher started the 90 archived D100 action replays. The bulk replay completed and passed its independent verifier.

## Dataset and frozen reward

- [x] Verify all 90 D100 training traces against archived query boundaries; cache each trace with hashes and its replay report.
- [x] Run `verify_local_bulk.py`; it must rehash the 90 sources, full traces and reports before the independent `auto_post_bulk.py` worker is allowed to construct data or contact JG.
- [x] Build Stride2 windows using real physical-step observations and physically executed actions only. Confirm exact count against the action-only structural bound (expected 18,536 if all traces pass).
- [x] Independently compare all 3,861 original query rows against `train_offline_q.load_data`: source/next observations, actions, time, reward, MC return and terminal mask (`validate_stride10_parity.py`).
- [x] Inspect `REWARD_AUDIT.json`: query/new intermediate and success/failure D scores, adjacent-step changes, phase counts, action distributions. No D retraining or reward change.

## Fixed-budget Q and evaluation

- [x] Verify that `auto_post_bulk.py` invokes `handoff_jg_verified_data.sh` only after all local gates pass. The handoff transfers only the dataset and source/gate/bulk/parity/reward/statistics manifests to `/ssd_data/resample_sliding_q_20261130`; JG verifies baseline and sliding bundle hashes before writing `HANDOFF_VERIFIED.json`. Training begins only after this verified handoff.
- [x] Keep JG's existing frozen baseline at `/ssd_data/resample_offline_q_20261130` read only. Do not use TJU or Ubuntu's canonical Oracle GPU.
- [x] Train seeds 1042/2042/3042 for 10,000 updates with 1k/3k/5k/10k checkpoints and per-seed logs/manifests. No extra rollout.
- [x] Require JG's `TRAINING_COMPLETE.json` to validate all 12 checkpoints, curves and source dataset hashes; pull those artifacts to Ubuntu and verify them again before Oracle scoring.
- [x] Compare original-query train MC MSE, all-window train MC MSE, fixed 10-episode validation MC MSE/RMSE and episode-balanced validation MC MSE against existing D100 Stride10.
- [x] Read the original Oracle development K32 pools and 8 continuation streams per candidate; cache all Q predictions and checkpoint/pool hashes.
- [x] Require the frozen Stride10 development baseline's source SHA and exact candidate/metric parity before scoring Stride2 checkpoints. Do not read final anchors to choose checkpoints.
- [x] Lock one 10k baseline and one 10k sliding checkpoint **using development only**, by relative Oracle Q MSE with Spearman tie-break.
- [x] Require `POST_BULK_COMPLETE.json` and revalidate development lock/data/checkpoint hashes before any final-anchor read.
- [x] Evaluate exactly the two locked models on the untouched four final anchors (K32, eight continuations per candidate). Report absolute/relative Oracle MSE, per-anchor Spearman, pairwise ranking, gain/regret and Q ranges; write `FINAL_ORACLE_RESULTS.json`, `FINAL_REPORT.md`, four hashed figures and `FINAL_ORACLE_COMPLETE.json`.
- [x] Do not use final anchors for model selection or run optional Stride5/1/FQE until the primary comparison is reviewed.
- [x] Render eight figures from actual results and publish the report, JSON evidence and reproducible code. Clearly mark any unrun Stride5/1/FQE controls.

The new windows crossing native SFT query boundaries are SARSA-style augmentation, not unbiased samples of the original policy's full-chunk distribution.
