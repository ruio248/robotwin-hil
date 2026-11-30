# Four-continuation Oracle Q-D vs Q-F audit (`place_dual_shoes`)

This is a read-only diagnostic of the **eight predeclared development anchors**. It uses exactly 32 frozen candidate chunks and four existing continuation rollouts per anchor: **1,024 branch records**. No new rollout, model update, input edit, or protocol change was made. The other four planned continuation streams and the four final anchors are outside this analysis.

![Eight development anchors](qd_vs_qf_8_anchors.png)

## Inputs and definitions

The original local audit at `outputs/offline_q_oracle_benchmark_20261130/oracle12/preliminary_four_repeat_audit.json` defines Group 1 as continuation seeds **701001, 701002** and Group 2 as **701005, 701006**. The raw branch records are not uploaded with this report. The exact source record paths and SHA-256 fingerprint are in [results.json](results.json).

For each anchor and candidate \(i\), the four real continuations produce discounted discriminator returns \(R_{ig}\) and terminal failure indicators \(F_{ig}\in\{0,1\}\). We compute

\[
\widehat Q_D(i)=\frac14\sum_{g=1}^4 R_{ig},\qquad
\widehat Q_F(i)=\frac14\sum_{g=1}^4 F_{ig}.
\]

Pearson and Spearman correlate the two resulting **32-candidate vectors separately within each anchor**. The two cross-group checks correlate \(\widehat Q_D\) from one two-stream group with \(\widehat Q_F\) from the other. Means below are unweighted arithmetic means across anchors with defined correlations; an undefined anchor is excluded from that mean and counted explicitly. Positive correlation means higher discriminator return accompanies higher empirical failure rate, which is the direction expected for a failure-aware reward.

## Results

Each table cell reports **Pearson / Spearman**. The last two columns use independent continuation groups, so they do not share the same branch outcomes across the Q-D and Q-F vectors.

| Anchor | Phase | Four-stream combined | Group 1 Q-D vs Group 2 Q-F | Group 2 Q-D vs Group 1 Q-F |
| --- | --- | ---: | ---: | ---: |
| 430002 | initial | +0.449 / +0.420 | −0.049 / −0.029 | +0.049 / +0.004 |
| 430003 | early | +0.370 / +0.320 | +0.065 / +0.070 | +0.208 / +0.245 |
| 430004 | middle | +0.500 / +0.521 | −0.170 / −0.205 | +0.026 / −0.011 |
| 430005 | late | +0.919 / +0.854 | −0.088 / −0.078 | −0.074 / −0.083 |
| 430006 | initial | +0.149 / +0.204 | −0.115 / −0.165 | **undefined** (Group 1 Q-F constant) |
| 430007 | early | +0.972 / +0.932 | +0.229 / +0.318 | +0.328 / +0.322 |
| 430008 | middle | **undefined** (Q-F constant) | **undefined** | **undefined** |
| 430009 | late | +0.240 / +0.168 | −0.029 / −0.010 | −0.196 / −0.224 |
| **Mean over defined anchors** | | **+0.514 / +0.488 (n=7)** | **−0.023 / −0.014 (n=7)** | **+0.057 / +0.042 (n=6)** |

At anchor **430008**, all 32 candidates failed in all four continuations. Its empirical Q-F vector is identically 1, so both correlation coefficients are mathematically undefined. At **430006**, Group 1's Q-F vector is constant, which additionally makes the Group 2 Q-D vs Group 1 Q-F comparison undefined. These are reported as undefined, never imputed as zero.

The historical pilot scene **100002** used 32 candidates and four continuations (`701001`–`701004`). Recomputing the same candidate-mean Pearson/Spearman statistics directly from its 128 original branch records gives **0.980853 / 0.956629**, matching the rounded **0.981 / 0.957**. The new eight-anchor combined mean is **0.514 / 0.488**. The pilot was one selected scene; it does not represent the range across the independently predeclared development anchors.

The combined correlations are materially higher than the two cross-group means. Since combined Q-D and Q-F reuse the same four outcomes, shared continuation noise can contribute to the combined correlation. The cross-group checks provide weaker evidence for a stable candidate-level relationship at only two continuations per group. In particular, anchor 430005 is strongly correlated after combining groups but has slightly negative correlations in both cross-group directions. These data support a **heterogeneous, currently noisy relationship**, not a reliable general claim that high Q-D ranks failure-prone candidates in every state. The planned eight continuations per candidate should be assessed before making the final Oracle conclusion.

## Reproduce

Use the local experiment records and the fixed historical pilot archive:

```bash
/hdd/miniconda3/envs/robotwin_hil/bin/python analyze.py \
  --oracle-root /hdd/robotwin-hil-worktrees/dagger-audit/outputs/offline_q_oracle_benchmark_20261130/oracle12 \
  --historical-root /hdd/robotwin-hil-worktrees/dagger-audit/outputs/oracle_shoes_20261129
```

The script validates the eight anchor IDs, all 1,024 branch identities, restoration errors, failure labels, and recomputed discounted returns. It then writes [results.json](results.json), [PNG](qd_vs_qf_8_anchors.png), and [PDF](qd_vs_qf_8_anchors.pdf) only into this report directory. `results.json` contains every candidate's combined and group-wise Q-D/Q-F estimates, correlation values, defined-anchor counts, and source fingerprints.
