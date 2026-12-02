# Independent D Stride Ablation

## Result

Denser state sampling increased the 40-episode D training set from **1,721** native nonterminal query states to **8,576** nonterminal physical states. The 10 validation episodes contribute the same **409** native query states to both groups. Each pair uses the same seed and training configuration.

| Seed | D-Str10 selected step | D-Str10 balanced validation BCE | D-Str2 selected step | D-Str2 balanced validation BCE |
|---:|---:|---:|---:|---:|
| 1042 | 50 | 0.500 | 50 | 0.582 |
| 2042 | 50 | 0.552 | 50 | 0.520 |
| 3042 | 50 | 0.499 | 50 | 0.505 |

D-Str2 has lower selected validation BCE in one of three seed pairs. All six selected checkpoints are at step 50. The historical old D selected step 100 and had validation BCE 0.636 and state AUC 0.842. The historical fit script sets seed 1042, though the checkpoint omits seed metadata. The new D-Str10/D-Str2 pairs provide the controlled comparison.

At fixed steps, the three-seed mean unweighted validation BCE is 0.635 versus 0.661 at step 50 and 0.588 versus 0.630 at step 100 for D-Str10 versus D-Str2. At step 10k it is 2.613 versus 2.369, showing severe overfitting in both groups. Checkpoint selection uses the historical class-and-episode balanced BCE recorded in `training/*/weighted_selection.json`. The full equal-step curves are archived.

| Model | Validation state AUC | First 50 steps episode AUC | First 100 steps episode AUC | First 200 steps episode AUC | Held-out intermediate state AUC |
|---|---:|---:|---:|---:|---:|
| Old D | 0.842 | 0.560 | 0.720 | 0.720 | 0.786 |
| D-Str10, three-seed mean | 0.842 | 0.600 | 0.733 | 0.733 | 0.797 |
| D-Str2, three-seed mean | 0.838 | 0.627 | 0.693 | 0.720 | 0.800 |

The held-out intermediate AUC difference between new groups is about **+0.003** for D-Str2. It is small relative to seed variation and does not coincide with a consistent early-failure improvement. The first-100-step episode AUC is lower for D-Str2. Full per-seed AUC, BCE, score quantiles, and episode-balanced BCE are in `training/*/early_intermediate_evaluation.json`.

At the selected checkpoints, the three-seed mean native-query train BCE is **0.250** for D-Str10 and **0.231** for D-Str2; train AUC is **0.981** in both groups. Validation state BCE is **0.635** and **0.661**, so the validation-minus-train BCE gaps are **0.385** and **0.430**, respectively. The historical old D has train BCE **0.116**, train AUC **0.999**, validation state BCE **0.818**, and gap **0.702**. These unweighted state BCE values differ from the class-and-episode balanced BCE used for checkpoint selection; both are saved in the archive.

On the motion-audited physical traces, all three D variants score failed late low-motion windows highly. The three-seed mean score in those windows is **0.970** for old D, **0.952** for D-Str10, and **0.960** for D-Str2. The corresponding probability-saturation fractions are **0.387**, **0.000**, and **0.000**. Both new selected step-50 models reduce late saturation in this diagnostic. The early and held-out AUC results do not show a broad Stride2 improvement. The full high/low-motion statistics, adjacent-state changes, and physical-time curves are in `training/*/stagnation_evaluation.json`.

## Interpretation and limits

This ablation does not establish that Stride2 state supervision improves D generalization or early failure discrimination. It suggests that denser sampling can change score calibration in failed late stationary states. Initial-state AUC is retained as a scene-source-bias diagnostic. The 50 held-out episodes are independent of both D training groups, although they are part of the separate Q training archive. No new D reward was mixed with the frozen old-D Advantage labels or the old Oracle Q-D.

The evidence does not yet justify using D-Str2 as the reward for a new Q/Advantage experiment. Such an experiment would need a newly defined reward target and corresponding Oracle continuation-state evidence. The figures show state counts, BCE/AUC curves, initial/early/full AUC, score time curves, query/intermediate score distributions, motion groups, and saturation.
