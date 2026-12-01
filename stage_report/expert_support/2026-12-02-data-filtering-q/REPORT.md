# Data Filtering for Offline Q Learning — dual shoes

## Question and protocol

This diagnostic ablation asks whether downweighting stagnant, high-D windows in the existing D100 rollouts improves within-state action ranking. The mask is fixed from the prior physical-trace diagnostic:

```python
(~episode_success) & (start >= 200) & (joint_rms < 0.01) &
(shoe_max_m < 0.005) & (reward >= 0.95)
```

It marks **5,656/18,536** Stride2 rows (Hard retains 12,880) and **1,174/3,861** original Stride10 rows (Hard retains 2,687). The row-alignment check matched seed, start, end, reward, success, and original-query flag exactly. The original Stride10 rows also passed the prior loader parity audit. No Oracle branch, candidate action, simulator rollout, D, encoder, reward, architecture, normalization, or validation episode was changed.

The matrix is SARSA and MC × Stride10 and Stride2 × Baseline, Soft (stagnant sampling weight 0.1), and Hard (weight 0). All variants use 10,000 updates, batch 256, AdamW 1e-4 / weight decay 1e-4, three seeds 1042/2042/3042, and checkpoints at 1k/3k/5k/10k. Existing S10 SARSA/MC and S2 SARSA baseline checkpoints were reused; S2 MC baseline was trained with the fixed protocol. Only the index sampling distribution changes. Soft sampling does not also multiply the loss by a weight. The original complete transition tensors supply next state/action and MC return even when a neighboring row has zero sampling probability.

Hard filtering removes 35 terminal rows in each stride. Of the retained nonterminal rows, **144/2,632** (S10) and **677/12,811** (S2) point to a filtered next training row; their original next state/action is retained for SARSA bootstrap. Another 209 S2 rows have a valid stored next action but no separately sampled successor window near the end of an episode. None was relabeled terminal. Soft sampling has ESS 2,914/3,861 (S10) and 13,975/18,536 (S2); actual stagnant-draw frequency in one complete S10 Soft run was 4.20%, matching the planned 4.19%.

## Fixed 10k Development comparison

Entries are means of three seeds, with seed standard deviation shown for failure gain. Correlations are computed per anchor before macro averaging. Higher Q-D/Q-F Spearman and failure gain are better; lower MC and relative MSE are better.

| Method | Stride | Sampling | Val MC MSE | Relative Oracle MSE | Q-D Spearman | Q-F Spearman | Failure gain |
|---|---:|---|---:|---:|---:|---:|---:|
| SARSA | 10 | baseline | 3.959 | 0.29521 | 0.045 | -0.015 | 0.029 ± 0.059 |
| SARSA | 10 | soft | 4.064 | 0.29524 | 0.014 | -0.059 | 0.024 ± 0.070 |
| SARSA | 10 | hard | 4.313 | 0.29511 | 0.016 | -0.067 | 0.013 ± 0.059 |
| SARSA | 2 | baseline | 4.223 | 0.29550 | -0.030 | -0.109 | 0.029 ± 0.050 |
| SARSA | 2 | soft | 4.528 | 0.29546 | -0.078 | -0.119 | 0.013 ± 0.024 |
| SARSA | 2 | hard | 5.092 | 0.29566 | -0.077 | -0.124 | 0.003 ± 0.027 |
| MC | 10 | baseline | 4.421 | 0.29437 | 0.036 | -0.003 | 0.034 ± 0.016 |
| MC | 10 | soft | 4.166 | 0.29477 | 0.068 | -0.056 | 0.008 ± 0.018 |
| MC | 10 | hard | 4.411 | 0.29451 | 0.050 | -0.067 | -0.002 ± 0.033 |
| MC | 2 | baseline | 4.129 | 0.29436 | 0.045 | -0.045 | 0.076 ± 0.024 |
| MC | 2 | soft | 4.113 | 0.29512 | 0.038 | -0.026 | 0.029 ± 0.033 |
| MC | 2 | hard | 4.470 | 0.29441 | 0.005 | -0.056 | 0.019 ± 0.087 |

The relative MSE changes are tiny and do not track failure selection. For example, S10 SARSA Hard has a slightly lower relative MSE than baseline, while its failure gain is lower. MC S10 Soft reduces validation MC MSE, yet its Q-F Spearman and failure gain decline.

## Development-locked historical Final diagnostic

Two model-selection rules were committed before reading the four historical Final anchors: smallest Development relative MSE and largest Development failure gain, each over three seeds × four fixed checkpoints within a method/stride/sampling group. The table reports Final failure gain for the two separately locked choices.

| Method | Stride | Sampling | RelMSE-selected | Gain-selected |
|---|---:|---|---:|---:|
| SARSA | 10 | baseline | -0.080 | -0.080 |
| SARSA | 10 | soft | -0.080 | +0.076 |
| SARSA | 10 | hard | -0.049 | +0.076 |
| SARSA | 2 | baseline | +0.045 | +0.045 |
| SARSA | 2 | soft | +0.076 | +0.076 |
| SARSA | 2 | hard | -0.080 | +0.076 |
| MC | 10 | baseline | +0.076 | +0.076 |
| MC | 10 | soft | +0.076 | +0.045 |
| MC | 10 | hard | +0.045 | +0.045 |
| MC | 2 | baseline | -0.080 | +0.076 |
| MC | 2 | soft | +0.045 | +0.076 |
| MC | 2 | hard | +0.076 | +0.076 |

At the fair fixed 10k step, MC S2 Hard has mean Final gain **+0.0658** versus its baseline **−0.0280**. This reversal relative to Development is driven by anchor **430012**: its three-seed mean gain changes from −0.214 to +0.161. Anchor 430010 is unchanged (+0.102), while Q-F is constant across candidates on 430013 and 430014, making their failure gain exactly zero. These four previously viewed Final anchors cannot support a fresh generalization claim.

## Oracle reliability and interpretation

All 12 fixed anchors, 32 candidate chunks per anchor, and eight saved continuation returns/failure indicators per candidate were reused. Three of the 12 anchors have constant empirical Q-F across candidates; their Q-F correlation is undefined, but they remain in failure-rate/gain averages. On the eight Development anchors, Oracle Q-D versus Q-F Spearman using all eight continuations is 0.535 over seven defined anchors. Cross-half Q-D versus opposite-half Q-F Spearman is only 0.044/0.093. The Q-D first-four versus second-four ranking Spearman is 0.347. This limits how confidently small apparent selection changes can be interpreted.

The empirical Oracle uses the same eight continuation outcomes to identify and evaluate high-return candidates, so its best-of-32 Q-D selection gain is optimistically biased. Learned Q scores were fixed before these outcomes were read. Failure gain is `Q_F(argmax Q_learned) − mean_i Q_F(A_i)`; it is not a closed-loop task success measurement.

## Answers to the six questions

1. **Does stagnant data hurt action ranking?** The data imbalance is real, but this filtering ablation does not establish that it caused the ranking problem. No fixed-step Development group gained consistent Q-F ordering or failure selection from filtering.
2. **Is Hard better than Soft?** Neither dominates across method and stride. S2 SARSA Hard is worse than Soft on Development failure gain; MC S2 Hard is also worse than its baseline there.
3. **Does the effect differ for SARSA and MC?** The numerical changes differ, but neither algorithm has a stable positive filtering effect across seeds and anchors.
4. **Does filtered Stride2 beat Stride10?** No robust advantage appears in the Development comparison. MC S2 baseline remains the strongest of its method by fixed-step Development failure gain.
5. **Does relative MSE improvement convert to failure gain?** No. The two metrics disagree in several cells and use different model selections.
6. **Is improvement stable across anchors and seeds?** No. Final MC S2 Hard improvement is concentrated in one historical anchor; Development seed standard deviations and per-anchor signs vary.

Filtering uses final success labels and future window motion, so this is a diagnostic change to the training distribution, not an unbiased estimator of the original policy Q. Stride2 windows cross native SFT query boundaries and retain the prior SARSA-style policy-consistency limitation. These results do not justify selecting a filtering configuration for the next Advantage experiment solely on this benchmark.

## Evidence

See `DATA_AUDIT.json`, `BASELINE_AUDIT.json`, `ORACLE_ASSET_AUDIT.json`, `TRAINING_COMPLETE.json`, `DEVELOPMENT_RESULTS.json.gz`, `SELECTION_LOCK.json`, `FINAL_RESULTS.json.gz`, `GROUP_SUMMARY.json`, `figures/`, and the archived scripts. The full transition dataset and Q checkpoint tensors remain local; this report includes their SHA-256 provenance and every candidate-level prediction/Oracle label.

Figures: [filtering distribution](figures/01_filtering_distribution.png),
[train/validation curves](figures/02_train_validation_mc_mse.png),
[relative MSE and Action R²](figures/03_relative_mse_action_r2.png),
[Q-D/Q-F Spearman](figures/04_qd_qf_spearman.png),
[Max/Min/Random failure rates](figures/05_failure_rates.png),
[failure selection gain](figures/06_failure_selection_gain.png),
[one-anchor candidate scatter and ranking](figures/07_anchor_scatter_ranking.png), and
[per-anchor/seed stability](figures/08_anchor_seed_stability.png).
