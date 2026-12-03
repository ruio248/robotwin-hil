# Active Enhanced Sampling Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Complete the supplied seven-phase serial experiment, preserve all negative results, and publish the full report and compact evidence archive to GitHub.

**Architecture:** Phase 1 is a `place_empty_cup` closed-loop comparison using one verified existing MC Q S10 checkpoint. Phases 2–7 use the frozen `place_dual_shoes` D100, expert K32 cache, and twelve historical Oracle anchors. New models share the original Q input and train/validation split. Every expensive operation writes resumable episode or checkpoint records before downstream analysis.

**Tech Stack:** Python, PyTorch, NumPy, frozen Pi_05/Pi_05_RobotTwin policy servers, RobotWin simulator, existing Oracle and expert archives, Git.

---

## 0. Asset lock and protocol

1. Create `stage_report/expert_support/2026-12-03-active-enhanced-sampling/ASSET_MANIFEST.json` with exact paths, SHA-256, task, input shape, reward and output sign for every actor, critic, discriminator, normalization, D100 source, expert K32 cache, and Oracle record. Reject any mismatched task or model type.
2. Record the source plan hash and a `PROTOCOL.md` covering fixed seeds, candidate count 32, H10, training budgets, losses and weights, selection rules, runtime setup, and the cup/shoes task separation. Read the original VGAS paper's equations 13–17 and cite the paper; label this experiment's reverse geometric loss as a different objective.
3. Implement a lightweight asset verifier under `experiments/active_enhanced_sampling_20261203/verify_assets.py`. Run it before simulation or training and retain its JSON output.

## 1. Cup closed-loop evaluation

1. Verify the supplied cup MC Q S10 checkpoint against its training record. If none exists, record the missing asset and wait for the user's pending checkpoint-path/permission reply before dependent execution. Never relabel a SARSA or TD checkpoint as MC.
2. Adapt the existing cup K32 evaluator in `experiments/active_enhanced_sampling_20261203/cup_online.py` to load that frozen critic, retain its original normalization and reward direction, and create a fixed 100-scene test manifest disjoint from all cup training/validation scenes. Native, Random-32, Max, and Min share those scenes and the same frozen actor. Candidate noise is deterministic and independent by scene/query/candidate.
3. Run 3–5 smoke episodes for each group; inspect action shape, critic sign, all 32 scores, reward trace, and scene resets. Then execute 100 episodes per group with per-episode atomic outputs and resume support. No new training data are taken from these rollouts.
4. Compute success, paired scene bootstrap intervals, failure selection gain, Min−Max success gap, D reward, Q spread, motion, length, and failure stage/type from the raw traces. Validate all 400 unique mode/scene records before entering Phase 2.

## 2. Shoes Failure Q and state-only Failure V

1. Read the unchanged D100 90/10 split and `success` flags from the archived executed SFT episodes. Build query-level H10 state/action/label tensors without assigning labels to counterfactual actions. Unit-check that every row's label matches its source episode and that validation episodes are disjoint.
2. Train three seeded Failure Q and Failure V networks for 10k updates with the original MC Q architecture and optimizer, sigmoid/BCE supervision, fixed checkpoints, and resumable logs. Select steps on shoes validation data only. Archive per-seed train/validation BCE, AUC, calibration, and action-versus-state diagnostic.
3. Score the fixed 12 Oracle anchors without changing candidate actions or outcomes; save all raw scores. Phase 3 starts after these records are complete.

## 3. Expert geometry cache

1. Verify the pre-existing `outputs/support_three_tasks_20261123/matched_sft_k32/place_dual_shoes` archive: 50 training and 20 held-out expert episodes, H10, 32 policy candidates per observation, exact frozen SFT checkpoint, source hashes, and preserved K4 prefix. Reuse it if valid; do not call the expert or simulation.
2. Compute normalized H10 action distances, distance quantiles, candidate diversity, and action-space consistency. Lock one episode-disjoint train/validation split and the training-only 25th-percentile positive distance margin. Save a content-addressed geometry cache and manifest.

## 4. Reverse geometric ranking only

1. Implement the specified `softplus(q_j-q_i)` loss for pairs with `d_i-d_j>delta`, where larger score means higher risk. Add a sign test using synthetic candidate distances and a test ensuring the expert action has zero distance.
2. Train three 10k-step seeds with fixed checkpoint schedule and logs. State clearly that these are geometric risk scores, not Bellman Q. Evaluate all checkpoints on the frozen Oracle and lock a Development-only selection.

## 5. MC Q plus geometry

1. Reuse the frozen D100 MC targets and original Q normalization. Fix `lambda_g` and supervised/geometry batch ratio from training-set loss scales before Oracle evaluation. Apply ranking directly to the MC Q output.
2. Train three 10k-step seeds and a matching-protocol MC-only control if the historical baseline differs. Keep all checkpoints and validation curves. Score the unchanged Oracle anchors and lock Development selection.

## 6. Failure Q plus geometry

1. Reuse Phase 2 failure labels and Phase 3 geometry cache. Apply the geometric ranking loss to Failure Q logits, with the same pair sampler, margin, and geometry coefficient as Phase 5.
2. Train three 10k-step seeds, evaluate frozen Oracle candidates, and preserve validation calibration and selection records.

## 7. Dual-head and full model

1. Train a shared-backbone MC-D + Failure Q control with two independent heads, 10k steps and three seeds. Lock `lambda_f`, `lambda_g`, and batch ratios using training data only.
2. Train the full model with geometry loss averaged over both heads, matching all other settings. Save raw MC and failure logits plus fixed equal-weight within-pool rank fusion for each Oracle candidate.
3. Evaluate every head, fusion score, and the dual-head control on the same Oracle records. Do not run closed-loop evaluation for any new model.

## 8. Final comparison and publication

1. Implement `evaluate_oracle.py` and `report.py` to produce both requested tables: macro within-anchor Spearman with NaN for undefined anchors, common-anchor paired comparisons, mean ± standard deviation across three seeds, failure selection gain, Max−Min, score quartiles, Q spread, and Action R² where meaningful. Keep both Development and Historical Final analyses; never select with Final.
2. Audit the nine research questions, all phase gates, data provenance, GPU hours, candidate counts, and zero added training-environment interactions. Keep raw score and checkpoint manifests, plots, code, and a report in the independent archive.
3. Run verification on every artifact, commit the archive and reproducible code, push to `origin/main`, and confirm the remote commit hash.
