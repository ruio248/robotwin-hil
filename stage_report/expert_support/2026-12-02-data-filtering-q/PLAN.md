# Data Filtering for Offline Q Learning Implementation Plan

**Goal:** Test whether downweighting verified stagnant failure windows improves within-state Q-D/Q-F ranking and failure selection on the frozen dual-shoes Oracle benchmark.

**Architecture:** Use the existing D100 Stride2 transition archive and the row-aligned stagnation metrics. Derive Stride10 from the original-query rows, keeping all transition fields intact. Train only sampling variants on JG; reuse protocol-matched baselines. Score all checkpoints against the frozen Oracle archive, lock selections on development anchors, then run historical final diagnostics.

**Tech stack:** Python 3.10, NumPy, PyTorch, SciPy, JG CUDA, Git stage reports.

## 1. Audit and mask

- Verify every window metric row equals the training archive in `scene_seed`, `start`, `end`, `original`, `episode_success`, `reward` and count.
- Require exactly 5,656 stagnant Stride2 rows and 12,880 retained rows. Derive Stride10 original-query rows and independently compare its 3,861 rows to the old loader parity record.
- Compute group counts, time bins, outcomes, terminal removals, bootstrap references, reward/MC distributions, episode counts, sampling ESS and expected draws.
- Test alignment and Bellman-preserving sampling invariants before implementation.

## 2. Training matrix

- Reuse all protocol-matched S10 SARSA/MC and S2 SARSA baselines; train the absent S2 MC baseline.
- Train Soft and Hard variants for both strides and methods, seeds 1042/2042/3042; 10,000 updates and checkpoints 1k/3k/5k/10k.
- Change sampling indices only. Keep complete unfiltered transition tensors for Bellman targets and original MC return. Record sampled row counts and hashes.
- Keep frozen SFT/D/encoder, Q architecture, normalization, optimizer, validation and Oracle files unchanged.

## 3. Oracle evaluation

- Read fixed 12 anchors, 32 candidate chunks, eight returns/failure indicators each; hash source pools and branch records.
- Evaluate each checkpoint on development only first. Record validation MC MSE, Q-D errors and Action R², within-anchor Q-D/Q-F correlations, reliable ranking, and failure-selection metrics.
- Report all seeds. Lock two selections separately on development relative MSE and development failure-selection gain. Score final anchors only after both locks exist; call them historical diagnostics.
- Test metric formulas, anchor-level averaging and lock/final isolation.

## 4. Reporting and publication

- Render the eight requested figure families from archived numerical results.
- Write a report addressing the six research questions with source hashes and limitations, including policy inconsistency of cross-query sliding windows and label/future-motion selection bias.
- Verify manifests, figures and candidate-level scores; publish code and compact evidence under a new `stage_report/expert_support/2026-12-01-data-filtering-q/` directory. Do not publish raw rollouts or retrain a discriminator.
