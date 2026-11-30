# D100 Advantage Regression: MC, TD and episode held-out value

The original SFT policy, failure discriminator, ImageNet ResNet18 features, reward and 3,072 Oracle continuations were frozen. Ubuntu continued its 50-scene online evaluation while JG trained these offline models. No new simulation was run for this comparison.

Each seed (1042, 2042, 3042) trained identical action-conditioned MC/TD advantage networks for 10k updates on 90 D100 episodes. The first version trained one V on all 90 episodes for 10k updates. The second trained five V models on 72 episodes each for 10k updates per fold and generated every training label using the model that held its episode out. The first V and the five-model mean, respectively, were used at inference. Thus the OOF version uses five times as many V updates; it is a label-quality diagnostic, not a compute-matched ablation. The fixed validation set has 10 episodes. Model step and seed were locked using only eight development Oracle anchors.

| Model | Development relative MSE | Final relative MSE | Final action R² | Final Q-D Spearman | Final Q-F Spearman | Final failure gain |
|---|---:|---:|---:|---:|---:|---:|
| Adv MC, same-data V | 0.2948 | 0.1015 | -0.0003 | -0.0639 | -0.0805 | -0.0801 |
| Adv TD, same-data V | 0.2947 | 0.1015 | -0.0008 | -0.1981 | -0.2207 | -0.0801 |
| Adv MC, OOF V | 0.2925 | 0.1002 | 0.0122 | 0.1825 | -0.0102 | 0.0762 |
| Adv TD, OOF V | 0.2931 | 0.1010 | 0.0042 | 0.0092 | -0.3209 | -0.0488 |
| Original MC Q | 0.2942 | 0.0987 | 0.0267 | 0.2837 | 0.0523 | 0.0762 |
| Historical SARSA Q | 0.2964 | 0.1017 | -0.0022 | -0.1564 | -0.1563 | 0.0762 |

## Locked checkpoints and fixed validation

| Advantage model | Selected checkpoint | Validation MC MSE |
|---|---|---:|
| Adv MC, same-data V | `mc/seed3042/step5000` | 4.1120 |
| Adv TD, same-data V | `td/seed3042/step1000` | 4.1327 |
| Adv MC, OOF V | `mc/seed3042/step1000` | 6.7831 |
| Adv TD, OOF V | `td/seed2042/step1000` | 4.2324 |

Failure gain is the selected candidate’s empirical failure probability minus the uniform candidate average. Positive values mean more failures. Action R² uses within-anchor centered Oracle Q-D variance; the original and historical Q rows were recomputed with the same definition from their saved candidate scores. Q-F correlations are averaged only across anchors with nonconstant empirical failure probability.

The same-data V fits its training returns almost exactly and leaves little action residual. The OOF V increases same-state candidate score range, but the final action R² remains small; its MC version has a positive failure gain on these four anchors without exceeding the original MC Q on final Q-D Spearman. The OOF TD version does not show consistent benefit. Validation return MSE alone would miss this weak action ranking.

**Protocol limit:** The final comparison is retrospective. All four final anchor records were inspected for shape diagnostics before Advantage lock; existing benchmark final results were already visible. No trained Advantage model was scored on final until the development-only locks were written. Two final anchors have constant Q-F, so only two contribute to Q-F correlation. No Advantage model has undergone a new online closed-loop evaluation.

The 90 training episodes and 10 validation episodes are distinct from the 12 Oracle anchors. All Oracle branches and pools were reused; source hashes, selected checkpoint hashes, full candidate scores, training curves, and selection locks are in `evidence/`. Checkpoints stay on Ubuntu and JG; `JG_TRAINING_COMPLETE.json` lists their SHA-256 values. Scripts are in `scripts/`.

![Final action R²](figures/final_action_r2.png)

![Final failure selection gain](figures/final_failure_gain.png)
