# Active Enhanced Sampling serial experiment protocol

The user confirmed that Phase 1 evaluates `place_empty_cup`, while Phases 2–7 use `place_dual_shoes`. Their results will be reported separately. No cup success rate will be attributed to a shoes model, and no shoes Oracle score will be attributed to a cup model.

## Frozen assets

The authoritative local paths, hashes, and checks are in `ASSET_MANIFEST.json`. The shoes control is the locked `mc/D100/seed2042/step5000` checkpoint, not an arbitrary MC file. Shoes uses 90 D100 training and 10 original validation episodes, the old failure discriminator reward `sigmoid(D(s_next))`, H10, discount 0.9 per query transition, and the exact twelve archived Oracle candidate pools (8 Development, 4 Historical Final). Those pools have 32 candidates each and eight continuation outcomes per candidate. The shoes expert cache has 50 training and 20 held-out episodes with 32 SFT candidates per observation. Its source `num_candidates` manifest field was inherited as `4`; every K32 NPZ tensor and its preserved K4 prefix were checked directly. The original frozen actor checkpoint matches the cache record.

The cup actor and three historical cup Q checkpoints are identified in the manifest. Their training records describe SARSA or TD learning. None will be silently relabeled as MC Q S10. Phase 1 will use a separately verified cup MC Q S10 checkpoint once its path is resolved. Before formal evaluation, every group gets 3–5 smoke episodes. Formal evaluation uses the same 100 independent cup scenes across Native, Random-32, MC Q Max, and MC Q Min; only this existing MC Q is evaluated closed loop. Rollout records cannot become training data for later phases.

The shoes expert archive samples one H10 chunk per ten source-video frames at 15 fps, while the simulator's policy makes one H10 decision per ten physical steps at 50 Hz. For the critic's remaining-budget input, expert query index will be mapped to `1 − frame_index/600`, matching query indices rather than elapsed seconds. This is a fixed proxy and its timing mismatch will be reported as a limitation. The geometric distance itself uses normalized joint actions and does not use this time feature.

## Geometry objective and paper relationship

[VGAS, Xu et al., IJCAI 2026](https://arxiv.org/html/2602.07399), equations 13–17, defines original Explicit Geometric Regularization (EGR) as a TD-anchored geometric value surface plus pairwise squared-error matching of signed Q differences. Its higher-value direction favors proximity to an expert action. This experiment instead tests a **VGAS-inspired reverse geometric risk ranking**: if normalized action distance `d_i` exceeds `d_j` by a training-set margin `δ`, minimize `softplus(q_j−q_i)` so the farther candidate receives a higher risk score. EGR-only scores are geometric risk priors, not Bellman Q or measured failure probabilities. The comparison will never call this a direct VGAS reproduction.

## Fixed comparisons and limits

All new shoes models use three fixed seeds (1042, 2042, 3042), 10,000 updates, and frozen assets. Hyperparameters, geometry margin, loss weights, batch ratios, and checkpoint selection will be locked from training/validation data before evaluating Historical Final. Failure labels attach only to executed chunks in their source trajectory. Oracle candidates are not relabeled from rollout outcomes except through the existing eight saved continuations. Constant-label anchors retain selection metrics but have undefined Spearman marked as NaN. Correlations are first computed per anchor then macro averaged. Paired model comparisons use common defined anchors.

Historical Final was viewed by previous studies; it is a retrospective held-out split rather than a fresh blind test. New models receive offline Oracle evaluation only. The new training environment-interaction count is zero. All phases preserve raw negative results and keep checkpoint and source hashes for reconstruction.
