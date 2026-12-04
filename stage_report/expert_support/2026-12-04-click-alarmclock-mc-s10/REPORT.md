# Click Alarmclock MC Q S10 closed-loop evaluation

All 400 formal episodes ran on ruio-System-Product-Name. The frozen H50 Actor executed its first ten actions before replanning in every arm. The 100 development rollouts were collected separately. High Q predicts higher discounted failure-discriminator return.

| Selection | Success | Mean discounted return | Mean steps | Low-motion fraction | Button-zone contact |
|---|---:|---:|---:|---:|---:|
| native | 89/100 | 0.323 | 104.3 | 0.524 | 0.90 |
| random | 94/100 | 0.234 | 88.5 | 0.519 | 0.94 |
| max | 93/100 | 0.294 | 90.3 | 0.499 | 0.93 |
| min | 92/100 | 0.268 | 96.0 | 0.540 | 0.92 |

| Paired difference | Estimate (pp) | 95% CI (pp) | Scenes positive / negative |
|---|---:|---:|---:|
| max_minus_native_failure | -4.0 | [-9.0, +0.0] | 1 / 5 |
| max_minus_random_failure | +1.0 | [-2.0, +5.0] | 2 / 1 |
| min_minus_random_success | -2.0 | [-5.0, +0.0] | 0 / 2 |
| min_minus_max_success | -1.0 | [-5.0, +2.0] | 1 / 2 |

First-query observation, pool and noise matched Random in 100/100 Max scenes and 100/100 Min scenes.

Intervals use 10,000 paired scene bootstrap replicates. Per-scene outcomes, motion and task progress accompany the aggregate in episodes.json.
