# Sliding Window Q: development results

The Stride2 model for phase diagnostics was selected using development Oracle anchors only.
Final Oracle anchors were not used for selection or this report.

## Fixed validation and development Oracle

| Seed | Stride10 10k validation MC MSE | Stride2 10k validation MC MSE | Change | Stride10 development relative MSE | Stride2 development relative MSE | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1042 | 3.679999 | 4.482818 | 0.802818 | 0.295192 | 0.295773 | 0.000581 |
| 2042 | 4.134387 | 4.131528 | -0.002858 | 0.295009 | 0.295137 | 0.000127 |
| 3042 | 4.061117 | 4.055107 | -0.006010 | 0.295425 | 0.295579 | 0.000153 |

## Development-locked Stride2 Q by query phase

Model: `stride2/seed2042/step10000`. These MC errors are measured on the **training** Stride2 windows; they are a distribution diagnostic, not independent validation.
The frozen reward is read from the verified dataset. Action distribution by phase is already in `REWARD_AUDIT.json`.

| Phase (t mod 10) | Windows | MC RMSE | MC MSE | Mean reward | Reward SD | Mean Q | Q SD | Mean MC return |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3861 | 0.516255 | 0.266519 | 0.621449 | 0.421770 | 5.748685 | 3.829349 | 5.438880 |
| 2 | 3676 | 0.505249 | 0.255276 | 0.627051 | 0.417856 | 5.956312 | 3.757049 | 5.706022 |
| 4 | 3672 | 0.510346 | 0.260453 | 0.630493 | 0.417560 | 5.959316 | 3.748176 | 5.731063 |
| 6 | 3665 | 0.489173 | 0.239290 | 0.630929 | 0.417586 | 5.958886 | 3.749171 | 5.737208 |
| 8 | 3662 | 0.496667 | 0.246678 | 0.631292 | 0.417525 | 5.958474 | 3.757984 | 5.743676 |

Original query train MC MSE: 0.266519; extra window train MC MSE: 0.250434.

Phase source SHA-256: `781a8a0cc89a09ac9a97fa91a5ab5e5edbedd434452179517581d301476ebe74`.
The underlying D100 archive lacks original full pose/velocity; replay evidence and its limit are documented in the gate report.
