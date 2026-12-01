# Sliding-window SARSA Q on fixed dual-shoes rollouts

This experiment tests whether reusing intermediate physical states from the existing D100 rollout archive improves action-value learning. The SFT policy, occupancy discriminator, frozen image encoder, reward, Q architecture, training budget, split, and 3,072-branch Oracle benchmark were held fixed. No new policy rollout or Oracle continuation was collected.

## Data and replay gate

The 90 D100 training episodes were replayed from their archived executed actions to recover the physical-step observations absent from the original query-level files. Before bulk replay, seed `420000` was replayed twice: both runs matched all 22 archived query RGB, robot state, object positions, features, final step and outcome; the two reconstructed full traces had identical hashes. All 90 bulk replay reports and source/trace hashes passed the independent verifier. The original archive did not store full object orientation or velocity, so direct comparison of those fields against the original is impossible; the two new replays agreed on them.

Stride 2 yields **18,536** training transitions: **3,861** original query transitions plus **14,675** intermediate windows. All original rows matched the Stride 10 loader; reward and MC-return maximum absolute differences were `4.2e-7` and `4.8e-6`, respectively. The frozen discriminator reward was recomputed on true intermediate observations. See [replay evidence](BULK_REPLAY_VALIDATION.json), [dataset statistics](datasets/d100_stride2_statistics.json), [query parity](datasets/d100_stride2_original_parity.json), and [reward audit](REWARD_AUDIT.json).

Three seeds (`1042`, `2042`, `3042`) each ran **10,000** Q updates on JG, with checkpoints at 1k, 3k, 5k and 10k. The comparison uses the existing Stride 10 models at the same seeds and update counts. Both selected models are seed `2042`, step `10000`, locked by **development-only** relative Oracle MSE. The four final anchors were read only after this lock. See [training curves and metrics](TRAINING_RESULTS.json), [development report](DEVELOPMENT_REPORT.md), and [selection lock](oracle_selection_lock.json).

## Final Oracle result

The final set contains four anchors, 32 candidates per anchor, and eight existing continuations per candidate. Lower relative MSE is better; higher Spearman, reliable-pair accuracy and selection gain are better.

| Metric | Stride 10 | Stride 2 | Change |
|---|---:|---:|---:|
| Relative Oracle MSE | 0.099274 | 0.098981 | −0.000293 |
| Candidate Spearman | 0.235 | 0.084 | −0.151 |
| Reliable-pair accuracy | 0.699 | 0.509 | −0.190 |
| Oracle selection gain | 0.164 | 0.076 | −0.088 |
| Selected empirical failure rate | 0.844 | 0.844 | 0 |

The small relative-MSE improvement did **not** improve candidate ranking or failure selection. On final anchor `430013`, Spearman changed from `0.445` to `−0.427` and selection gain from `0.266` to `−0.341`. Development relative MSE was also slightly worse for Stride 2 at all three seeds. These results do not support sliding-window reuse as a solution to the current risk-ranking problem. With only four final anchors, the per-anchor results matter more than a small aggregate MSE difference.

The selected failure rate is the empirical outcome of selecting one candidate per final anchor using the reused Oracle branches; it is **not** a new closed-loop rollout success rate. The earlier 50-scene closed-loop results belong to the [offline Q and Oracle benchmark](../offline_q_oracle_benchmark/README.md).

## Post-hoc failure-tail diagnostic

A [read-only analysis of the 90 verified physical traces](stagnation_diagnostic/README.md) found that 5,656 failure windows beginning after step 200 were both low-motion and high-D (`D≥0.95`), or 30.5% of all Stride2 windows. The early 200-step low-motion rate was 7.4% in both success and failure episodes; it rose to 73.4% and 79.9% in the two later failure bins. This supports a substantial failed-episode stagnation imbalance, but does not establish that it caused the Oracle ranking decrease. The [per-window metrics](stagnation_diagnostic/window_metrics.npz), [hashed-source summary](stagnation_diagnostic/summary.json), and [diagnostic script](stagnation_diagnostic.py) are archived with the report.

## Figures and reproducibility

![Training and validation MC error](figures/train_validation_mc_mse.png)
![Development Oracle Spearman](figures/oracle_spearman.png)
![Final candidate ranking](final_figures/candidate_ranking.png)

[Final report](FINAL_REPORT.md), [complete final metrics](FINAL_ORACLE_RESULTS.json), [candidate-level final scores](oracle_final_evaluation.json), and [hash-checked completion marker](FINAL_ORACLE_COMPLETE.json) provide the numerical record. The [protocol](code/PROTOCOL.md), [scripts](code/), and [tests](code/tests/) are included. The local dataset, full physical traces and model checkpoints are omitted from GitHub because they are large; their SHA-256 provenance is recorded in the manifests.

New windows that cross native SFT query boundaries are SARSA-style augmentation. They are not unbiased samples of the original policy's full-chunk action distribution. Optional Stride 5, Stride 1 and FQE controls were not run.
