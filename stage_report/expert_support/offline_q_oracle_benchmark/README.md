# Offline Q and Oracle benchmark: training snapshot

**Status on 2026-11-30: Oracle branch collection is in progress.** This snapshot reports the completed Q training only. It does not identify a winning Q method or claim a closed-loop improvement. The final report will replace this page after the development and final Oracle evaluations.

The experiment uses `place_dual_shoes`, the frozen H10 SFT checkpoint 4999, and the frozen failure discriminator. Four Q methods (SARSA, MC regression, 5-step TD, and IQL-style with expectile 0.5) were each trained on D50 and D100 with three random seeds and checkpoints at 1k, 3k, 5k, and 10k updates: **24 runs and 96 audited checkpoints**. D100 adds 50 independent autonomous rollouts while retaining the original validation scenes. The full design and replay checks are in [PROTOCOL.md](PROTOCOL.md).

| Method | D50 best validation step | D50 MC MSE | D100 best validation step | D100 MC MSE |
| --- | ---: | ---: | ---: | ---: |
| SARSA | 3k | 4.620 | 5k | 3.591 |
| MC regression | 3k | 6.533 | 5k | 4.380 |
| 5-step TD | 1k | 5.883 | 10k | 3.889 |
| IQL-style τ=0.5 | 3k | 5.063 | 5k | 3.964 |

Each MSE is the mean across three seeds at the step selected by mean validation MC MSE. These values measure return prediction on held-out SFT trajectories; they do **not** establish candidate ranking, Oracle selection gain, or online success. Those results require the independent K32 Oracle branches. The training curves show each seed's range: [Figure 1](Figure1_learning_curves.png) ([PDF](Figure1_learning_curves.pdf)). The underlying 24 curves, [checkpoint audit](CHECKPOINT_AUDIT.json), [input audit](INPUT_AUDIT.json), and [training code](scripts/train_offline_q.py) are included.

The canonical Oracle uses 12 independent anchors, 32 fixed candidates per anchor, and eight native SFT continuation streams per candidate. JG cross-GPU replay failed the predeclared action-equivalence gate, so JG branch data are excluded from the canonical Oracle. A second local policy server exceeded 4090 memory during checkpoint loading. The serial Ubuntu collector continues with exact anchor-state verification. Six final figures and the conditional 50-scene closed-loop comparison will be reported when their prerequisites are complete.
