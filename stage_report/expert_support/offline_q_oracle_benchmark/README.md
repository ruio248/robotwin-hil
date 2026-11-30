# Offline Q and Oracle benchmark: interim results

**Status at 2026-11-30 13:06 CST: in progress.** The Q-training matrix is complete. The canonical Oracle has 1,210 of 3,072 planned branch records; all 1,210 are from development anchors. Model selection, the four final anchors, and conditional closed-loop testing have not run. This [timestamped snapshot](INTERIM_STATUS.json) does not claim an improved Q or an online success-rate change. The [protocol](PROTOCOL.md) fixes the task, data splits, reward, continuation seeds, and selection rule.

The task is `place_dual_shoes`, with the original frozen H10 SFT checkpoint 4999, native Flow, ImageNet ResNet18 features, and the existing frozen failure discriminator. Reward is `sigmoid(D(s_next))` at each reached action-query state, discounted by 0.9 per H10 chunk. Q takes the full H10 × 14 candidate chunk. The [SFT checkpoint manifest](SFT_CHECKPOINT_HASH.json), [Oracle protocol](ORACLE_PROTOCOL.json), and [anchor plan](ANCHOR_PLAN.json) record the frozen inputs and 8-development/4-final split.

## Completed offline Q training

SARSA, Monte Carlo regression, 5-step TD, and IQL-style policy evaluation (expectile 0.5) were each trained on D50 and D100 with three seeds. D100 adds 50 new autonomous SFT rollouts to the original 40 training rollouts; the original 10 validation rollouts remain fixed. All 24 runs reached 10,000 updates and saved 1k, 3k, 5k, and 10k checkpoints: **96 audited checkpoints**. Actor, discriminator, encoder, and normalization were frozen.

| Method | Data | Best step by mean validation MC MSE | Query-weighted validation MC MSE ↓ | Episode-balanced validation MC MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| SARSA | 50 | 3k | 4.620 | 4.386 |
| MC regression | 50 | 3k | 6.533 | 6.235 |
| 5-step TD | 50 | 1k | 5.883 | 6.096 |
| IQL-style τ=0.5 | 50 | 3k | 5.063 | 4.570 |
| SARSA | 100 | 5k | 3.591 | 3.412 |
| MC regression | 100 | 5k | 4.380 | 4.149 |
| 5-step TD | 100 | 10k | 3.889 | 3.538 |
| IQL-style τ=0.5 | 100 | 5k | 3.964 | 3.789 |

Each value averages the three training seeds at that method/data cell's validation-selected step. These are errors on held-out **SFT trajectories**. They do not measure same-state K32 candidate ranking or Oracle selection gain, and the D50/D100 differences are descriptive until the independent Oracle analysis. See [Figure 1](Figure1_learning_curves.png) ([PDF](Figure1_learning_curves.pdf)), the 24 files in `curves/`, [checkpoint audit](CHECKPOINT_AUDIT.json), [input audit](INPUT_AUDIT.json), and [training code](scripts/train_offline_q.py).

## Four-repeat Oracle collection-quality check

Before Q model scores are evaluated, streams 701001, 701002, 701005, and 701006 completed for all eight development anchors: 8 anchors × 32 fixed candidates × 4 streams = **1,024 valid branches**. They form two independent two-repeat noise halves. The [full audit](PRELIMINARY_FOUR_REPEAT_AUDIT.json) and [analysis code](scripts/preliminary_four_repeat.py) report:

| Diagnostic across eight anchors | Preliminary value |
| --- | ---: |
| Mean within-anchor Q-D split-half Spearman | 0.250 |
| Mean within-anchor Q-F split-half Spearman, where defined | 0.034 |
| Mean candidate return variance | 0.664 |
| Mean candidate return standard error | 0.319 |
| Anchors with constant candidate failure rate | 1/8 |
| Mean cross-half Oracle-selected return gain vs uniform | 0.241 |

The low split-half ranking correlations mean the empirical Oracle is noisy at two repeats per half. The last gain is an **Oracle data-quality diagnostic**, not a learned-Q result. One anchor has all candidates failing; it is retained and flagged, as predeclared. The planned eight repeats per candidate must finish before judging learned Q, and further repeats may be needed if the 4-vs-4 split remains unstable.

## Collection provenance and remaining work

The canonical collection uses two Ubuntu simulation clients sharing one persistent policy server. Six serial/concurrent same-server replay checks matched all actions, rewards, returns, and outcomes exactly; see [local multiplex audit](LOCAL_MULTIPLEX_AUDIT.json). Earlier records from a different policy-server process were archived rather than pooled. JG branch collection failed its cross-machine action-equivalence gate. An isolated TJU simulator pilot failed exact archived-anchor observation matching **before** executing a candidate, contributing zero canonical branches; see [TJU pilot audit](TJU_SIM_PILOT_AUDIT.json). Idle remote GPUs therefore do not yet provide valid Oracle records. The protocol details these decisions and the [query-step replay](QUERY_STEP_REPRODUCIBILITY.json).

The remaining sequence is: finish all eight development streams; compute Oracle Q-D/Q-F reliability and all 96 learned-Q checkpoint metrics; lock the model using development data only; collect four untouched final anchors; generate Figures 2–6; run the 50-scene closed-loop comparison **only if** the documented development improvement gate passes; then publish the final report. The [selection-gate amendment](SELECTION_GATE_AMENDMENT.json) was recorded before any development model score or final-anchor result existed. This interim snapshot will be replaced by the final report, while its negative and noisy findings remain documented.
