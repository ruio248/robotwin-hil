# Sliding Window Q Learning: `place_dual_shoes`

Status: **pending exact replay gate and real training**. Fill from generated JSON only; this template has no outcome claims.

## Frozen protocol and provenance

- SFT: original H10 checkpoint 4999; no new autonomous rollout.
- Visual encoder: original frozen ImageNet ResNet18.
- Reward: original frozen failure discriminator sigmoid score at the true reached state.
- Q: original 3-layer width-256 MLP, normalization, AdamW 1e-4, batch 256, gamma 0.9, EMA 0.005, gradient clip 1.0.
- Offline data: D100 90 training episodes; fixed original 10 validation episodes, query Stride 10.
- Oracle: original frozen K32 benchmark and continuation streams; development anchors for selection, final anchors only after lock.
- Raw archives, D, encoder, datasets and model checkpoints: record SHA-256 in the respective JSON outputs.
- Stride10 development Oracle baseline: use the frozen 12-checkpoint snapshot and its zero-difference verification against the canonical evaluator. Keep final anchors sealed until development-only selection is locked.

## P0 data audit and evidence limit

Report source inventory from `DATA_AUDIT.json`: source NPZ files contain only query-boundary RGB, robot state and object positions. Intermediate physical-step states require deterministic replay of archived executed actions. The original archives do not contain object quaternion or velocity; direct original full-pose/velocity matching is impossible. The two-run gate checks full pose/velocity agreement between the new replays and exact query RGB/state against the archive. State this limitation explicitly even if gate passes.

## Results to insert after execution

| Metric | Original Stride 10 | Sliding Stride 2 |
|---|---:|---:|
| Training transitions | `DATA_AUDIT.json` | `d100_stride2_statistics.json` |
| Success/failure transition count | original D100 archive | `d100_stride2_statistics.json` |
| Original-query train MC MSE, 3 seeds | canonical curves | sliding curves |
| Full-slide train MC MSE, 3 seeds | not applicable | sliding curves |
| Fixed validation MC MSE/RMSE, 3 seeds | canonical curves | sliding curves |
| Episode-balanced validation MC MSE | canonical curves | sliding curves |
| Development Oracle absolute/relative MSE, Spearman, ranking, regret/gain | `oracle_development_evaluation.json` | same file |
| Final Oracle metrics after development-only model lock | `oracle_final_evaluation.json` | same file |

Use the identical step checkpoint for paired model comparisons. Include per-seed values and the paired difference. The 10k update budget is fixed for the primary result.

## Reward and phase diagnostics

Summarize original query versus new intermediate D score, success versus failure, adjacent physical-step score change, and each phase `t mod 10` from `REWARD_AUDIT.json`. That audit already contains action distribution by phase. `PHASE_DIAGNOSTICS.json` and `DEVELOPMENT_REPORT.md` report transition count, frozen reward distribution, locked Stride2 Q prediction and MC error for phases 0/2/4/6/8. These phase MC errors are on the training windows and must not be presented as independent validation. The phase diagnostic runs only after the 10k checkpoint is locked by development Oracle; its SHA-256 is included in `POST_BULK_COMPLETE.json`. If the intermediate distribution shifts, describe the observed direction and magnitude without changing D or the reward definition.

## Figures

Run `render_results.py` only after real artifacts exist. It produces transition count, train/validation curves, Oracle absolute MSE, Oracle relative MSE, Oracle Spearman, candidate scatter, within-anchor ranking and D-score distribution. The figure filenames and source JSON hashes should be listed here.

## Interpretation

Answer whether Stride 2 improves validation MSE, Oracle relative MSE, and same-state candidate ranking, using actual results. State that windows spanning native query boundaries form SARSA-style off-policy augmentation and are not unbiased samples of the original policy's full-chunk action distribution. Describe any additional Stride 5/1 or FQE controls separately, or mark them unrun.
