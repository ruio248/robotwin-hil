# Offline Q learning and Oracle benchmark

Task: `place_dual_shoes`, frozen H10 SFT and failure discriminator. All 24 Q trainings, 12 independent Oracle anchors, and six data-derived figures are included.

Anchor labels `initial`, `early`, `middle`, and `late` are preassigned query-time strata (steps 0, 40, 80, and 120), not environment task-stage labels. The archived task-stage field is 0 at every anchor; see `PROTOCOL.md` for the physical shoe-height check.

## Figures

| Figure | Evidence |
| --- | --- |
| [1](Figure1_learning_curves.png) | Train and validation MC MSE over updates, with three-seed variation |
| [2](Figure2_learned_vs_oracle.png) | Learned Q versus development Oracle Q-D |
| [3](Figure3_candidate_ranking.png) | Oracle-sorted K32 candidates, raw and centered, on all 12 anchors |
| [4](Figure4_oracle_metrics_vs_steps.png) | Oracle error, ranking and regret across checkpoints |
| [5](Figure5_data_scaling.png) | D50 versus D100 with fixed validation-selected checkpoints |
| [6](Figure6_qd_vs_qf.png) | Oracle Q-D versus empirical failure, including independent noise halves on all 12 anchors |

An [independent four-continuation Q-D/Q-F audit](https://github.com/ruio248/robotwin-hil/tree/01655132102c2039d3e06ade9b059d72499a71f0/stage_report/expert_support/2026-11-30-oracle-qd-qf-four-repeat) uses 1,024 predeclared development branches for an early diagnostic. Its two-by-two cross-group correlations are not used for model selection; Figure 6 and the Oracle tables below use all eight planned continuations per candidate.

The first four continuations per candidate were checked separately for split-noise ranking, return variance, and failure-rate saturation before the full eight-repeat analysis; see `PRELIMINARY_FOUR_REPEAT_AUDIT.json`.

The D50 reward, return, next-index and terminal tensors were rechecked against the historical SARSA entry point; see `TRANSITION_EQUIVALENCE.log`. The frozen SFT checkpoint was fully rehashed; see `INPUT_AUDIT.json`.

## Development Oracle comparison

| Method | Data | Selected step | Val MC MSE | Oracle MSE | Relative MSE | Spearman | Selection gain | Regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sarsa | 50 | 3000 | 4.620 | 2.724 | 0.295 | -0.012 | 0.022 | 0.854 |
| mc | 50 | 3000 | 6.533 | 6.207 | 0.295 | 0.059 | 0.159 | 0.717 |
| td5 | 50 | 1000 | 5.883 | 5.170 | 0.294 | 0.078 | 0.047 | 0.829 |
| iql | 50 | 3000 | 5.063 | 2.221 | 0.295 | 0.016 | -0.000 | 0.876 |
| sarsa | 100 | 5000 | 3.591 | 1.464 | 0.295 | 0.010 | 0.089 | 0.787 |
| mc | 100 | 5000 | 4.380 | 1.802 | 0.294 | 0.081 | 0.093 | 0.783 |
| td5 | 100 | 10000 | 3.889 | 1.491 | 0.295 | 0.034 | 0.060 | 0.816 |
| iql | 100 | 5000 | 3.964 | 1.912 | 0.295 | 0.008 | 0.129 | 0.747 |

## Locked final Oracle

- Selected model: `mc/D100/seed2042/step5000`; historical comparison: `historical_sarsa/step3000`.
- Relative MSE: selected 0.099, historical 0.102.
- Within-anchor Spearman: selected 0.284, historical -0.156.
- Selection gain: selected 0.191, historical -0.010.

## Eight research questions

Model-comparison values below are descriptive for eight development anchors. D50 and D100 share these anchors; the bootstrap resamples anchors rather than candidates or query states. Oracle reliability uses all twelve development and final anchors.

1. **When is SARSA closest to Oracle?** D50: 1000 updates, mean relative Oracle MSE 0.294; D100: 1000 updates, mean relative Oracle MSE 0.294.
2. **Does MC beat SARSA?** Relative MSE: D50: mc 0.295, sarsa 0.295; D100: mc 0.294, sarsa 0.295.
3. **Does 5-step TD help?** Relative MSE: D50: td5 0.294, sarsa 0.295; D100: td5 0.295, sarsa 0.295.
4. **Does IQL-style help?** Validation MSE: D50: iql 5.063, sarsa 4.620; D100: iql 3.964, sarsa 3.591; relative Oracle MSE: D50: iql 0.295, sarsa 0.295; D100: iql 0.295, sarsa 0.295.
5. **Does D100 improve generalization?** sarsa: relative MSE D100−D50 +0.000 (paired 95% scene bootstrap [-0.001, +0.001]); Spearman -0.012→0.010; mc: relative MSE D100−D50 -0.001 (paired 95% scene bootstrap [-0.002, +0.001]); Spearman 0.059→0.081; td5: relative MSE D100−D50 +0.001 (paired 95% scene bootstrap [-0.001, +0.002]); Spearman 0.078→0.034; iql: relative MSE D100−D50 -0.000 (paired 95% scene bootstrap [-0.003, +0.001]); Spearman 0.016→0.008.
6. **Does validation MSE track relative Oracle MSE?** Across all 96 checkpoints, Spearman correlation is 0.001; checkpoints and anchors are shared, so this is a descriptive association rather than an independent-sample significance test.
7. **Does candidate ranking produce return gain?** The locked model has development selection gain 0.175; independent final gain 0.191 versus historical -0.010. The same Q-selected candidates measured on independent second-half continuation noise give gain 0.135.
8. **Are the two Oracles and noise halves consistent?** Mean within-anchor first-four versus second-four Oracle Q-D Spearman is 0.330; first-half Q-D versus independent second-half Q-F Pearson/Spearman is 0.128/0.101 (9 defined anchors); second-half Q-D versus first-half Q-F is 0.168/0.153 (8 defined anchors). Failure rates are constant across candidates on 3/12 anchors.

## Independent closed loop

# Independent 50-scene closed-loop verification

All five modes were rerun with the same frozen SFT checkpoint, scene list, task budget and fixed candidate noise rule. The selected Q model was locked before these rollouts. Confidence intervals resample scenes, not query states.

| Method | Success | 95% CI | Discounted D return | First-5 reward |
| --- | ---: | ---: | ---: | ---: |
| Native SFT | 25/50 (50.0%) | 36.0%–64.0% | 3.094 | 0.265 |
| Random K32 | 23/50 (46.0%) | 32.0%–60.0% | 3.004 | 0.255 |
| Historical SARSA Max-Q | 23/50 (46.0%) | 32.0%–60.0% | 2.912 | 0.265 |
| Improved Max-Q | 22/50 (44.0%) | 30.0%–58.0% | 3.292 | 0.279 |
| Improved Min-Q | 26/50 (52.0%) | 38.0%–66.0% | 2.853 | 0.242 |

## Paired scene changes versus Native SFT

- Random K32: success→failure 6, failure→success 4; paired success-rate difference -4.0%.
- Historical SARSA Max-Q: success→failure 8, failure→success 6; paired success-rate difference -4.0%.
- Improved Max-Q: success→failure 7, failure→success 4; paired success-rate difference -6.0%.
- Improved Min-Q: success→failure 3, failure→success 4; paired success-rate difference +2.0%.

Failure-mode categories use maximum shoe lift above its initial height: neither lifted, only one lifted, or both lifted but the task still failed. This is a descriptive geometry summary, not a causal diagnosis.


## Replay repeatability

A same-seed full-step replay restored the anchor and first post-candidate physical state and RGB exactly, but its first native Flow chunk differed by 0.001761 in maximum absolute joint value; the discounted return differed by 0.710. Within one server, repeated explicit-noise inference and repeated native inference after resetting the same seed both had zero action difference. This does not identify the source of cross-process variation; see `FLOW_REPLAY_DIAGNOSTIC.json`. In one independently repeated query-step-observation branch, the Ubuntu simulator using a TJU policy server matched all 60 action chunks, all rewards, and the terminal outcome exactly. The 92 earlier full-step records were archived and excluded from the canonical Oracle; see `QUERY_STEP_REPRODUCIBILITY.json` and `FULLSTEP_ARCHIVE_MANIFEST.json`.

## Selection-gate amendment

Before development model scores and before any final-anchor evaluation, the conditional closed-loop gate was corrected to assess the actual locked training seed instead of its three-seed cell mean. Two single-stream K32 return vectors from one development anchor had already been inspected for collection integrity. See `SELECTION_GATE_AMENDMENT.json` for the timestamp and exact rule change.

## Parallel Ubuntu collection

Two local simulation clients shared one persistent policy server with atomic observation/inference calls and isolated native Flow RNG streams. Six complete same-server serial/concurrent comparisons matched all recorded actions, rewards, returns, and outcomes exactly. A separate cross-restart replay differed, so the 84 earlier branch records were archived and excluded. The canonical Oracle was collected under the persistent shared server; see `LOCAL_MULTIPLEX_AUDIT.json` and `PRE_MULTIPLEX_ARCHIVE_MANIFEST.json`.

## Third Ubuntu simulator gate

Three isolated branches reproduced the original actions, rewards, returns, and terminal outcomes exactly when the simulator was closed before full-batch reward scoring. A subsequent three-client collection attempt failed the exact archived anchor RGB check during concurrent rendering, with OIDN errors. It stopped before candidate execution and added zero canonical records. The two-client Ubuntu collection continued; see `THIRD_WORKER_AUDIT.json` and `THIRD_WORKER_PILOT_GATE.json`.

## JG cross-machine validation

The JG policy server reproduced its own independent 600-step run exactly, including all query actions and rewards. The same scene, candidate, and noise stream differed from Ubuntu by 0.008806 in the first native chunk (maximum absolute joint value), above the predeclared 0.005 gate. The JG trajectories were therefore excluded from the canonical Oracle. See `JG_REPEAT_DIAGNOSTIC.json` and `EXECUTION_AUDIT.json`.

## JG simulator with the shared Ubuntu policy server

An isolated JG simulator connected to the same persistent Ubuntu policy server. At the archived middle anchor, its 14-dimensional robot state matched exactly, but RGB differed (mean absolute pixel difference 6.717, maximum 159). The strict anchor check rejected the branch before candidate execution; zero JG simulator records entered the canonical Oracle. The JG renderer also reported OIDN errors, but their causal role is not established. See `JG_SIM_SHARED_SERVER_AUDIT.json`.

## TJU simulator validation

A separate TJU simulator pilot used the packed Ubuntu Python environment, matching evaluator script, and the same persistent Ubuntu policy server. It failed the strict anchor-observation restoration check before candidate execution, so it produced zero branch records and no TJU simulator output was pooled with the canonical Oracle. The differing GPU driver version is a possible cause, not an established diagnosis. See `TJU_SIM_PILOT_AUDIT.json`.

## Evidence

See `PROTOCOL.md`, the JSON result files, `DATA_SHA256.json`, `CHECKPOINT_AUDIT.json`, `EXECUTION_AUDIT.json`, `JG_SIM_SHARED_SERVER_AUDIT.json`, `THIRD_WORKER_AUDIT.json`, `TJU_SIM_PILOT_AUDIT.json`, the replay diagnostics and archive manifest, six figures, 24 files in `curves/`, and `scripts/` for code. Raw rollouts and 96 Q checkpoints remain in the local `outputs/offline_q_oracle_benchmark_20261130/` directory; they are excluded from the compact Git report.
