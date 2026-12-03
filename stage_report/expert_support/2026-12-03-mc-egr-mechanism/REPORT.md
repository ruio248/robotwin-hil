# Shoes MC Q + EGR mechanism study

Fixed 10,000-step results on 8 development and 4 historical final scenes. The 5k historical reference uses seed 2042 only. Positive raw Q denotes higher discounted discriminator failure tendency. FSG uses observed continuation failures.

[中文研究结论](研究结论.md) · [Protocol](PROTOCOL.md) · [Full quantitative tables](TABLES.md) · [Per-anchor and candidate scores](scores/) · [Resource use](RESOURCE_MANIFEST.json)

## Development · 8 anchors

| Model | ρ Q-D | ρ Q-F | FSG (pp) | Max−Min (pp) |
| --- | --- | --- | --- | --- |
| Historical MC 5k | 0.088 | 0.005 | 8.105 | 6.250 |
| Matched MC 10k | 0.036 ± 0.139 | -0.003 ± 0.058 | 3.418 ± 1.562 | 2.604 ± 1.804 |
| EGR− λ=0.01 | 0.096 ± 0.085 | -0.012 ± 0.036 | 7.585 ± 2.387 | 1.042 ± 8.018 |
| EGR− λ=0.1 | 0.002 ± 0.034 | 0.059 ± 0.046 | 14.355 ± 5.634 | 9.375 ± 8.119 |
| EGR− λ=0.5 | -0.104 ± 0.037 | 0.050 ± 0.020 | 8.105 ± 0.000 | 3.125 ± 0.000 |
| EGR− λ=1 | -0.145 ± 0.008 | 0.016 ± 0.040 | 3.939 ± 2.387 | -3.125 ± 4.134 |
| EGR+ λ=0.01 | 0.136 ± 0.019 | 0.006 ± 0.013 | 6.022 ± 3.608 | 0.521 ± 5.023 |
| EGR+ λ=0.1 | 0.142 ± 0.003 | -0.026 ± 0.045 | 4.980 ± 1.562 | -1.042 ± 3.253 |
| EGR+ λ=0.5 | 0.047 ± 0.009 | -0.059 ± 0.018 | 4.460 ± 0.902 | -2.604 ± 1.804 |
| EGR+ λ=1 | 0.054 ± 0.033 | -0.051 ± 0.036 | 3.939 ± 0.902 | -3.125 ± 1.562 |

## Historical Final · 4 anchors

| Model | ρ Q-D | ρ Q-F | FSG (pp) | Max−Min (pp) |
| --- | --- | --- | --- | --- |
| Historical MC 5k | 0.284 | 0.052 | 7.617 | 12.500 |
| Matched MC 10k | 0.288 ± 0.004 | 0.028 ± 0.026 | 6.576 ± 1.804 | 12.500 ± 0.000 |
| EGR− λ=0.01 | 0.279 ± 0.025 | 0.043 ± 0.017 | 6.576 ± 1.804 | 9.375 ± 5.413 |
| EGR− λ=0.1 | 0.284 ± 0.010 | 0.360 ± 0.012 | 4.492 ± 0.000 | 1.042 ± 7.217 |
| EGR− λ=0.5 | 0.184 ± 0.156 | 0.238 ± 0.220 | 0.326 ± 7.217 | 1.042 ± 14.434 |
| EGR− λ=1 | 0.168 ± 0.151 | 0.227 ± 0.218 | 4.492 ± 0.000 | -3.125 ± 0.000 |
| EGR+ λ=0.01 | 0.271 ± 0.013 | -0.002 ± 0.038 | 4.492 ± 0.000 | 7.292 ± 6.505 |
| EGR+ λ=0.1 | -0.016 ± 0.169 | -0.300 ± 0.120 | -5.924 ± 1.804 | -6.250 ± 8.268 |
| EGR+ λ=0.5 | -0.217 ± 0.025 | -0.361 ± 0.007 | -0.716 ± 7.217 | -5.208 ± 7.217 |
| EGR+ λ=1 | -0.172 ± 0.123 | -0.351 ± 0.011 | -0.716 ± 7.217 | -8.333 ± 4.774 |

## Interpretation

EGR− λ=0.1 yields development / final FSG 14.4 / 4.5 pp. Holdout expert Q–distance ρ is -0.051. The val−train RMSE gap is 1.983 versus 2.006 for matched MC. Fixed-batch gradient cosine at 10k is -0.104.

EGR+ λ=0.1 yields development / final FSG 5.0 / -5.9 pp. Holdout expert Q–distance ρ is 0.049. The val−train RMSE gap is 2.002 versus 2.006 for matched MC. Fixed-batch gradient cosine at 10k is 0.030.

Across the registered grid, the following are changes in FSG relative to matched MC. The four historical final scenes are descriptive only.

| Weight | EGR− dev / final Δ (pp) | EGR+ dev / final Δ (pp) |
| --- | --- | --- |
| 0.01 | +4.2 / +0.0 | +2.6 / -2.1 |
| 0.1 | +10.9 / -2.1 | +1.6 / -12.5 |
| 0.5 | +4.7 / -6.2 | +1.0 / -7.3 |
| 1.0 | +0.5 / -2.1 | +0.5 / -7.3 |

Development EGR− λ=.1 ranks an extreme with FSG +14.4 pp, top four +6.7 and top eight +3.9. First/second continuation halves give +14.9 / +13.8 pp for identical selected actions. 7/8 anchors have a defined Q-F correlation.

Final EGR− λ=.1 ranks an extreme with FSG +4.5 pp, top four +4.2 and top eight +4.8. First/second continuation halves give -1.4 / +10.4 pp for identical selected actions. 2/4 anchors have a defined Q-F correlation.

## Stability of improvement

[Individual scenes and training seeds](ANCHORS.md)

EGR− λ=0.1, development: FSG exceeds its seed-matched control on 5/8 scenes after averaging over training seeds. The split-level change is positive for 3/3 seeds. Candidate Q spread is 0.086 vs 0.059 for matched MC; Q-F ρ is 0.059 vs -0.003.

EGR− λ=0.1, final: FSG exceeds its seed-matched control on 1/4 scenes after averaging over training seeds. The split-level change is positive for 0/3 seeds. Candidate Q spread is 0.084 vs 0.045 for matched MC; Q-F ρ is 0.360 vs 0.028.

EGR+ λ=0.1, development: FSG exceeds its seed-matched control on 1/8 scenes after averaging over training seeds. The split-level change is positive for 2/3 seeds. Candidate Q spread is 0.194 vs 0.059 for matched MC; Q-F ρ is -0.026 vs -0.003.

EGR+ λ=0.1, final: FSG exceeds its seed-matched control on 0/4 scenes after averaging over training seeds. The split-level change is positive for 0/3 seeds. Candidate Q spread is 0.111 vs 0.045 for matched MC; Q-F ρ is -0.300 vs 0.028.

The direction ablation tests a signed geometry objective. Neither it nor a change in spread identifies a causal regularization mechanism. The data measure expert geometry on expert states and real label ordering on rollout states. The expert action at the Oracle rollout states was not observed. Different training seeds share those same scenes.

## Physical time audit

RGB and robot state share sample i; the HDF5 action is the next sampled absolute joint/gripper state. Cached index i starts a ten-action window at i. Tail checks are recorded separately.

Default simulation dt 1/250 s. Expert collector takes images at primitive boundaries and every 15 physics iterations within a primitive. HDF5 frequency copies save_freq. Rollout absolute qpos targets are TOPP planned with 1/250-s sampling; each target advances a path-dependent number of physics steps and may terminate early.

Per-candidate executed substep clocks are absent for the 32 unexecuted chunks. Nominal parquet timestamps and the policy observation frequency cannot identify a shared physical interval. Dense expert arm plans omit a synchronized joint, gripper and camera clock. Resampling them to 0.2 s would impose an unsupported target duration.

Both representations include left and right gripper aperture in indices 6 and 13. Intermediate values and switches occur in the source. A binary switch or linear command interpolation cannot be inferred from frame boundaries.

Expert proxy counts sampled frame indices against the 600-target SFT budget. It mixes units. Original proxy preserved in every arm.

Verified source-to-cache alignment for 1553 full H10 windows. Conditional aligned experiments cannot quantify a time-alignment effect with these inputs.

## Closed-loop comparison

cross-machine comparability has not passed; formal episodes withheld. Official JG episodes: 0. See [cross-machine measurements](PHASE6_GATE.json). Trajectory-level transfer requires comparable closed-loop outcomes.

## Figures

![Direction ablation at λ=0.1](figures/01_direction.png)

![Failure selection across the fixed grid](figures/02_weight_fsg.png)

![Ranking by geometry weight](figures/03_weight_rho.png)

![MC return fitting error](figures/04_mc_fit.png)

![Geometry learned on 20 held-out expert episodes](figures/05_geometry.png)

![MC and geometry gradients on the same fixed diagnostic batch](figures/06_gradients.png)

![Failure selection across ranks](figures/07_topk.png)

![Observed failure by candidate Q quartile](figures/08_quartiles.png)

![Paired FSG difference from matched MC](figures/09_anchor.png)

![Continuation split-half stability](figures/10_split.png)

![Action displacement in native index units](figures/11_time.png)

## Reproduction

See [commands and data layout](REPRODUCE.md), [checkpoint hashes](CHECKPOINT_MANIFEST.json), [gradient diagnostics](FIT_AND_GRADIENTS.json), and [stage-stratified expert ranks](GEOMETRY_SUMMARY.json).
