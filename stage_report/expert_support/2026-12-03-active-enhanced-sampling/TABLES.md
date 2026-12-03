# Active Enhanced Sampling numerical tables

All shoes Oracle rows use the same 8 Development and 4 previously viewed Historical Final anchors. Three-seed cells show mean ± sample standard deviation; the parenthesized count is the number of defined seeds. NaN denotes an undefined correlation and is never zero-imputed.

The frozen Oracle archive contains D-return and binary failure outcomes. Its historical `Q-F` name refers to the mean binary failure rate; it is the same target as `Fail`, not an independent third target.

Failure selection gain (FSG) is failure(argmax raw score) minus mean candidate failure. Positive FSG means the highest-scoring action fails more often. For MC-return heads, where larger scores are intended as better, positive FSG is adverse for max-score action selection. For failure and geometry-risk heads, where larger scores mean riskier, positive FSG indicates high-risk identification; a safety selector would choose the minimum-risk action. Values across opposite score orientations must not be called a common success improvement.

## Cup closed-loop success

| Arm | Success / 100 |
| --- | ---: |
| native | 72 / 100 |
| random | 72 / 100 |
| max | 71 / 100 |
| min | 76 / 100 |

Cup paired success differences and reward comparisons are preserved in `phase1/PHASE1_COMPLETE.json`.

## Table 1: Oracle correlations

| Method | Development ρ(Q-D) | Development ρ(Fail) | Final ρ(Q-D) | Final ρ(Fail) |
| --- | ---: | ---: | ---: | ---: |
| Historical MC Q S10 (step 5000) | +0.088 | +0.005 | +0.284 | +0.052 |
| Matched MC only (step 10000) | +0.036 ± +0.139 (3/3) | -0.003 ± +0.058 (3/3) | +0.288 ± +0.004 (3/3) | +0.028 ± +0.026 (3/3) |
| Failure Q | +0.112 ± +0.050 (3/3) | +0.081 ± +0.088 (3/3) | +0.215 ± +0.034 (3/3) | +0.282 ± +0.108 (3/3) |
| Failure Q fixed 10k control | +0.089 ± +0.029 (3/3) | +0.090 ± +0.043 (3/3) | +0.152 ± +0.119 (3/3) | +0.280 ± +0.079 (3/3) |
| Failure V | NaN ± NaN (0/3) | NaN ± NaN (0/3) | NaN ± NaN (0/3) | NaN ± NaN (0/3) |
| EGR only | +0.035 ± +0.007 (3/3) | -0.017 ± +0.011 (3/3) | -0.178 ± +0.078 (3/3) | -0.211 ± +0.114 (3/3) |
| MC Q + EGR | +0.002 ± +0.034 (3/3) | +0.060 ± +0.047 (3/3) | +0.284 ± +0.010 (3/3) | +0.360 ± +0.012 (3/3) |
| Failure Q + EGR | -0.079 ± +0.032 (3/3) | -0.041 ± +0.014 (3/3) | +0.218 ± +0.096 (3/3) | -0.075 ± +0.112 (3/3) |
| Dual, MC head | +0.116 ± +0.076 (3/3) | +0.011 ± +0.037 (3/3) | +0.143 ± +0.224 (3/3) | -0.079 ± +0.182 (3/3) |
| Dual, Failure head | -0.056 ± +0.085 (3/3) | +0.024 ± +0.062 (3/3) | +0.129 ± +0.131 (3/3) | +0.052 ± +0.011 (3/3) |
| Dual, rank fusion | -0.120 ± +0.032 (3/3) | +0.041 ± +0.086 (3/3) | -0.040 ± +0.173 (3/3) | +0.043 ± +0.176 (3/3) |
| Full, MC head | -0.092 ± +0.024 (3/3) | -0.030 ± +0.031 (3/3) | +0.210 ± +0.143 (3/3) | -0.107 ± +0.202 (3/3) |
| Full, Failure head | +0.054 ± +0.006 (3/3) | -0.009 ± +0.009 (3/3) | -0.119 ± +0.166 (3/3) | -0.194 ± +0.239 (3/3) |
| Full, rank fusion | +0.014 ± +0.043 (3/3) | +0.005 ± +0.019 (3/3) | -0.096 ± +0.074 (3/3) | +0.015 ± +0.079 (3/3) |

## Table 2: Local candidate selection

| Method | Development FSG | Development Max−Min | Final FSG | Final Max−Min |
| --- | ---: | ---: | ---: | ---: |
| Historical MC Q S10 (step 5000) | +0.081 | +0.062 | +0.076 | +0.125 |
| Matched MC only (step 10000) | +0.034 ± +0.016 (3/3) | +0.026 ± +0.018 (3/3) | +0.066 ± +0.018 (3/3) | +0.125 ± +0.000 (3/3) |
| Failure Q | +0.039 ± +0.024 (3/3) | +0.052 ± +0.055 (3/3) | +0.045 ± +0.031 (3/3) | +0.094 ± +0.083 (3/3) |
| Failure Q fixed 10k control | +0.050 ± +0.041 (3/3) | +0.062 ± +0.027 (3/3) | +0.045 ± +0.031 (3/3) | +0.104 ± +0.048 (3/3) |
| Failure V | NaN ± NaN (0/3) | NaN ± NaN (0/3) | NaN ± NaN (0/3) | NaN ± NaN (0/3) |
| EGR only | +0.045 ± +0.009 (3/3) | -0.005 ± +0.033 (3/3) | -0.028 ± +0.090 (3/3) | -0.031 ± +0.083 (3/3) |
| MC Q + EGR | +0.144 ± +0.056 (3/3) | +0.094 ± +0.081 (3/3) | +0.045 ± +0.000 (3/3) | +0.010 ± +0.072 (3/3) |
| Failure Q + EGR | +0.039 ± +0.009 (3/3) | +0.016 ± +0.041 (3/3) | +0.076 ± +0.000 (3/3) | +0.094 ± +0.083 (3/3) |
| Dual, MC head | +0.050 ± +0.056 (3/3) | -0.026 ± +0.079 (3/3) | +0.024 ± +0.090 (3/3) | +0.010 ± +0.126 (3/3) |
| Dual, Failure head | +0.003 ± +0.016 (3/3) | -0.099 ± +0.009 (3/3) | +0.014 ± +0.062 (3/3) | +0.000 ± +0.094 (3/3) |
| Dual, rank fusion | +0.034 ± +0.041 (3/3) | -0.005 ± +0.033 (3/3) | -0.028 ± +0.036 (3/3) | -0.021 ± +0.079 (3/3) |
| Full, MC head | +0.029 ± +0.036 (3/3) | +0.016 ± +0.027 (3/3) | +0.024 ± +0.065 (3/3) | -0.031 ± +0.054 (3/3) |
| Full, Failure head | +0.024 ± +0.033 (3/3) | +0.021 ± +0.033 (3/3) | +0.035 ± +0.072 (3/3) | +0.031 ± +0.125 (3/3) |
| Full, rank fusion | +0.039 ± +0.045 (3/3) | +0.021 ± +0.045 (3/3) | +0.076 ± +0.000 (3/3) | +0.031 ± +0.031 (3/3) |

## Action spread and calibration diagnostics

| Method | Development score spread | Development Action R² | Final score spread | Final Action R² |
| --- | ---: | ---: | ---: | ---: |
| Historical MC Q S10 (step 5000) | +0.068 | +0.007 | +0.056 | +0.010 |
| Matched MC only (step 10000) | +0.059 ± +0.006 (3/3) | +0.000 ± +0.011 (3/3) | +0.045 ± +0.007 (3/3) | +0.011 ± +0.008 (3/3) |
| Failure Q | +0.063 ± +0.020 (3/3) | -0.010 ± +0.009 (3/3) | +0.066 ± +0.022 (3/3) | -0.003 ± +0.012 (3/3) |
| Failure Q fixed 10k control | +0.108 ± +0.044 (3/3) | -0.032 ± +0.032 (3/3) | +0.146 ± +0.095 (3/3) | -0.068 ± +0.097 (3/3) |
| Failure V | +0.000 ± +0.000 (3/3) | +0.000 ± +0.000 (3/3) | +0.000 ± +0.000 (3/3) | +0.000 ± +0.000 (3/3) |
| EGR only | +2.138 ± +1.458 (3/3) | -11.584 ± +10.508 (3/3) | +2.274 ± +0.976 (3/3) | -27.385 ± +21.101 (3/3) |
| MC Q + EGR | +0.086 ± +0.003 (3/3) | -0.028 ± +0.009 (3/3) | +0.084 ± +0.035 (3/3) | -0.041 ± +0.062 (3/3) |
| Failure Q + EGR | +3.566 ± +0.288 (3/3) | -14.677 ± +2.630 (3/3) | +6.604 ± +2.312 (3/3) | -683.539 ± +452.055 (3/3) |
| Dual, MC head | +0.045 ± +0.010 (3/3) | +0.001 ± +0.006 (3/3) | +0.040 ± +0.014 (3/3) | -0.002 ± +0.001 (3/3) |
| Dual, Failure head | +0.196 ± +0.031 (3/3) | -0.082 ± +0.007 (3/3) | +0.193 ± +0.073 (3/3) | -0.174 ± +0.137 (3/3) |
| Dual, rank fusion | +0.573 ± +0.039 (3/3) | -1.117 ± +0.173 (3/3) | +0.371 ± +0.185 (3/3) | -0.320 ± +0.456 (3/3) |
| Full, MC head | +0.109 ± +0.019 (3/3) | -0.050 ± +0.016 (3/3) | +0.092 ± +0.049 (3/3) | -0.073 ± +0.092 (3/3) |
| Full, Failure head | +1.263 ± +0.154 (3/3) | -1.659 ± +0.101 (3/3) | +2.548 ± +0.166 (3/3) | -92.196 ± +19.266 (3/3) |
| Full, rank fusion | +0.379 ± +0.049 (3/3) | -0.260 ± +0.064 (3/3) | +0.554 ± +0.039 (3/3) | -0.930 ± +0.110 (3/3) |

Score spread is in each model head’s own units. Action R² compares raw scores to Oracle D-return and is interpretable only for MC-return heads; its values for failure logits, geometry risk, and rank fusion are archived numerical diagnostics, not cross-method performance measures. Use rank-based diagnostics across output scales.

## Paired comparisons

| Comparison | Split | Metric | Common defined seed × anchors | Mean Δ | Positive | Negative |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| failure_egr_minus_failure_q_fixed10k | development | qd_spearman | 24 | -0.169 | 10 | 14 |
| failure_egr_minus_failure_q_fixed10k | development | qf_spearman | 21 | -0.132 | 4 | 17 |
| failure_egr_minus_failure_q_fixed10k | development | failure_selection_gain | 24 | -0.010 | 2 | 4 |
| failure_egr_minus_failure_q_fixed10k | development | max_minus_min_failure | 24 | -0.047 | 4 | 5 |
| failure_egr_minus_failure_q_fixed10k | final | qd_spearman | 12 | +0.066 | 7 | 5 |
| failure_egr_minus_failure_q_fixed10k | final | qf_spearman | 6 | -0.355 | 0 | 6 |
| failure_egr_minus_failure_q_fixed10k | final | failure_selection_gain | 12 | +0.031 | 2 | 0 |
| failure_egr_minus_failure_q_fixed10k | final | max_minus_min_failure | 12 | -0.010 | 2 | 2 |
| mc_egr_minus_mc_only_matched | development | qd_spearman | 24 | -0.034 | 17 | 7 |
| mc_egr_minus_mc_only_matched | development | qf_spearman | 21 | +0.062 | 13 | 8 |
| mc_egr_minus_mc_only_matched | development | failure_selection_gain | 24 | +0.109 | 8 | 1 |
| mc_egr_minus_mc_only_matched | development | max_minus_min_failure | 24 | +0.068 | 6 | 7 |
| mc_egr_minus_mc_only_matched | final | qd_spearman | 12 | -0.004 | 7 | 5 |
| mc_egr_minus_mc_only_matched | final | qf_spearman | 6 | +0.332 | 5 | 1 |
| mc_egr_minus_mc_only_matched | final | failure_selection_gain | 12 | -0.021 | 1 | 3 |
| mc_egr_minus_mc_only_matched | final | max_minus_min_failure | 12 | -0.115 | 0 | 5 |
| full_fusion_minus_dual_no_egr_fusion | development | qd_spearman | 24 | +0.134 | 12 | 12 |
| full_fusion_minus_dual_no_egr_fusion | development | qf_spearman | 21 | -0.036 | 8 | 13 |
| full_fusion_minus_dual_no_egr_fusion | development | failure_selection_gain | 24 | +0.005 | 4 | 5 |
| full_fusion_minus_dual_no_egr_fusion | development | max_minus_min_failure | 24 | +0.026 | 6 | 5 |
| full_fusion_minus_dual_no_egr_fusion | final | qd_spearman | 12 | -0.056 | 6 | 6 |
| full_fusion_minus_dual_no_egr_fusion | final | qf_spearman | 6 | -0.027 | 4 | 2 |
| full_fusion_minus_dual_no_egr_fusion | final | failure_selection_gain | 12 | +0.104 | 4 | 1 |
| full_fusion_minus_dual_no_egr_fusion | final | max_minus_min_failure | 12 | +0.052 | 3 | 1 |

## Candidate score quartiles versus true failure

Each anchor is ranked by the method score and split into four groups of eight candidates. Cells are mean eight-continuation failure rates, first within anchor and then across defined anchors and seeds. A constant-score anchor is excluded from this rank diagnostic. MC return heads score larger as better, while failure and geometry risk heads score larger as riskier.

| Method | Split | Defined seed × anchors | Q1 low score | Q2 | Q3 | Q4 high score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Historical MC Q S10 (step 5000) | development | 8 | +0.748 | +0.740 | +0.738 | +0.762 |
| Historical MC Q S10 (step 5000) | final | 4 | +0.746 | +0.758 | +0.781 | +0.785 |
| Matched MC only (step 10000) | development | 24 | +0.752 | +0.740 | +0.740 | +0.757 |
| Matched MC only (step 10000) | final | 12 | +0.740 | +0.764 | +0.779 | +0.788 |
| Failure Q | development | 24 | +0.743 | +0.740 | +0.737 | +0.768 |
| Failure Q | final | 12 | +0.719 | +0.759 | +0.783 | +0.810 |
| Failure Q fixed 10k control | development | 24 | +0.744 | +0.742 | +0.745 | +0.758 |
| Failure Q fixed 10k control | final | 12 | +0.717 | +0.749 | +0.798 | +0.806 |
| Failure V | development | 0 | NaN | NaN | NaN | NaN |
| Failure V | final | 0 | NaN | NaN | NaN | NaN |
| EGR only | development | 24 | +0.767 | +0.727 | +0.737 | +0.757 |
| EGR only | final | 12 | +0.794 | +0.781 | +0.740 | +0.755 |
| MC Q + EGR | development | 24 | +0.749 | +0.732 | +0.721 | +0.786 |
| MC Q + EGR | final | 12 | +0.703 | +0.755 | +0.797 | +0.815 |
| Failure Q + EGR | development | 24 | +0.771 | +0.723 | +0.738 | +0.757 |
| Failure Q + EGR | final | 12 | +0.758 | +0.773 | +0.775 | +0.764 |
| Dual, MC head | development | 24 | +0.754 | +0.739 | +0.734 | +0.762 |
| Dual, MC head | final | 12 | +0.762 | +0.764 | +0.760 | +0.784 |
| Dual, Failure head | development | 24 | +0.766 | +0.736 | +0.734 | +0.753 |
| Dual, Failure head | final | 12 | +0.737 | +0.757 | +0.788 | +0.789 |
| Dual, rank fusion | development | 24 | +0.755 | +0.730 | +0.744 | +0.759 |
| Dual, rank fusion | final | 12 | +0.749 | +0.788 | +0.766 | +0.768 |
| Full, MC head | development | 24 | +0.761 | +0.729 | +0.747 | +0.751 |
| Full, MC head | final | 12 | +0.779 | +0.762 | +0.753 | +0.777 |
| Full, Failure head | development | 24 | +0.759 | +0.737 | +0.738 | +0.755 |
| Full, Failure head | final | 12 | +0.785 | +0.796 | +0.734 | +0.755 |
| Full, rank fusion | development | 24 | +0.752 | +0.725 | +0.762 | +0.749 |
| Full, rank fusion | final | 12 | +0.773 | +0.781 | +0.751 | +0.764 |

## Training GPU time

| Phase | Method | Seed | GPU hours |
| --- | --- | ---: | ---: |
| phase2 | q | 1042 | 0.002 |
| phase2 | q | 2042 | 0.002 |
| phase2 | q | 3042 | 0.002 |
| phase2 | v | 1042 | 0.002 |
| phase2 | v | 2042 | 0.002 |
| phase2 | v | 3042 | 0.002 |
| phase4 | egr_only | 1042 | 0.003 |
| phase4 | egr_only | 2042 | 0.003 |
| phase4 | egr_only | 3042 | 0.003 |
| phase5 | mc_egr | 1042 | 0.004 |
| phase5 | mc_egr | 2042 | 0.004 |
| phase5 | mc_egr | 3042 | 0.004 |
| phase6 | failure_egr | 1042 | 0.004 |
| phase6 | failure_egr | 2042 | 0.004 |
| phase6 | failure_egr | 3042 | 0.004 |
| phase7 | dual_no_egr | 1042 | 0.003 |
| phase7 | dual_no_egr | 2042 | 0.003 |
| phase7 | dual_no_egr | 3042 | 0.003 |
| phase7 | full | 1042 | 0.007 |
| phase7 | full | 2042 | 0.006 |
| phase7 | full | 3042 | 0.007 |

Total measured model training GPU hours: 0.073.

These are training wall times while the run owned a GPU, not a hardware energy measurement. Oracle inference and cup closed-loop evaluation costs are reported separately in the full report.
