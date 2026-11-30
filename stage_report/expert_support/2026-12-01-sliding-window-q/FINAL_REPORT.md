# Sliding Window Q: final Oracle comparison

Models were selected using development anchors only. Final anchors were accessed only after the lock.
The original D100 archive lacks full object orientation/velocity; reconstructed intermediate states passed the operational replay gate but cannot be directly compared to unarchived fields.

| Metric | Stride 10 | Stride 2 | Stride 2 − Stride 10 |
|---|---:|---:|---:|
| oracle_mse | 1.726603 | 1.497166 | -0.229437 |
| relative_mse | 0.099274 | 0.098981 | -0.000293 |
| state_mean_mse | 1.627329 | 1.398185 | -0.229144 |
| spearman | 0.235062 | 0.084402 | -0.150660 |
| selection_gain | 0.163920 | 0.075623 | -0.088297 |
| selection_regret | 0.251157 | 0.339454 | 0.088297 |
| reliable_pair_accuracy | 0.699227 | 0.509474 | -0.189753 |
| selected_failure_rate | 0.843750 | 0.843750 | 0.000000 |

Final anchors: 4; candidates per anchor: 32; continuations per candidate: 8.

| Final seed | Relative MSE Δ | Spearman Δ | Selection gain Δ |
|---|---:|---:|---:|
| 430010 | 0.000069 | 0.166056 | 0.135143 |
| 430012 | -0.003513 | -0.016496 | 0.000000 |
| 430013 | 0.002588 | -0.872067 | -0.607392 |
| 430014 | -0.000317 | 0.119868 | 0.119062 |

The development-locked Stride2 Q phase 0/2/4/6/8 training-window diagnostics are in `DEVELOPMENT_REPORT.md` and `PHASE_DIAGNOSTICS.json`.
The phase reward and action distribution audit is in `REWARD_AUDIT.json`.

![Final relative Oracle MSE](final_figures/relative_mse.png)
![Final Spearman](final_figures/spearman.png)
![Final candidate scores](final_figures/candidate_scatter.png)
![Final candidate ranking](final_figures/candidate_ranking.png)

See `FINAL_ORACLE_RESULTS.json` for every metric and SHA-256 provenance.
