# Advantage Learning on frozen D100 rollouts

## Result

The five-fold V achieved train MC MSE **0.014**, out-of-fold MC MSE **9.80**, and independent validation MC MSE **3.32**. The large OOF error shows that its residual labels still contain substantial value-prediction noise. On Stride10, label variance is **13.00** for MC return, **9.37** for MC Advantage, and **2.08** for TD Advantage. Lower overall label variance does not establish lower same-state action-ranking noise.

The table gives three-seed means at the Development-locked step. Failure selection gain and Max−Min are failure-rate differences; positive values mean the highest-score action fails more often than the reference.

| Model | Locked step | Development gain | Development Max−Min | Historical Final gain | Historical Final Max−Min | Final Q-D Spearman | Final Q-F Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| MC Advantage, Stride10 | 5k | +0.0654 | 0.0000 | +0.0345 | 0.0000 | 0.1585 | −0.0156 |
| MC Advantage, Stride2 | 3k | +0.0758 | +0.0208 | +0.0241 | 0.0000 | 0.1299 | −0.1272 |
| TD Advantage, Stride10 | 1k | +0.0654 | +0.0365 | −0.0176 | +0.0104 | 0.0860 | −0.0024 |
| TD Advantage, Stride2 | 5k | +0.0811 | +0.0625 | +0.0137 | 0.0000 | 0.0634 | −0.1358 |
| Direct MC Q, Stride10, fixed 10k | 10k | — | — | +0.0658 | +0.1250 | 0.2876 | +0.0282 |
| Direct MC Q, Stride2, fixed 10k | 10k | — | — | −0.0280 | −0.0625 | 0.1742 | −0.1536 |

No Advantage group produces a stable positive Max−Min difference on Historical Final. MC Advantage is stronger than TD Advantage on this retrospective split, while the direct Stride10 MC Q baseline has the highest Final Q-D Spearman and failure selection gain among the rows above. Stride2 does not show a stable complementarity with Advantage. Per-seed and per-anchor results, including negative outcomes, are in `development_full_metrics.json` and `final_full_metrics.json`.

Direct Q−V passed the frozen-baseline sanity check for all three seeds and both strides. Stable candidate order, Max/Min indices, score range, and beta-one softmax weights matched Q exactly. This confirms that subtracting a state-only value at inference cannot improve same-state ranking by itself. The direct residual-trained models are separate networks and can change ranking.

## Interpretation and limits

The OOF V prevents each training transition's own episode from fitting its value label. Its OOF MC MSE is much larger than its independent validation MSE, and the variance reduction is largest for TD residuals. Neither observation is evidence of better action supervision. Across methods, Final Q-F Spearman is near zero or negative. The four Historical Final anchors have already been viewed by earlier studies, and two have constant empirical Q-F, leaving only two anchors for Final Q-F correlation. These results support an unresolved action-ranking problem, not a positive Advantage claim.

The Development lock gives priority to mean failure selection gain and uses Max−Min as a tie-break. The selected steps therefore do not require positive Max−Min in every seed. The `selection_lock.json` file preserves this decision. The saved Oracle branches contain eight continuations per candidate. Split-half reliability and the original Oracle's estimation noise are documented in the earlier [data-filtering report](../2026-12-02-data-filtering-q/REPORT.md). No new closed-loop rollout was performed.

The archived figures show V error, label variance, training curves, relative MSE, Action R², Q-D/Q-F Spearman, range ratio, Max/Min/Random failure rates, selection gain, directional gain, score quartiles, and seed stability. The complete metric JSON includes candidate-level predictions and outcomes, Pearson correlations, reliable-pair accuracy, top/bottom failure rates, split-half metrics, and both Action R² averaging conventions.
