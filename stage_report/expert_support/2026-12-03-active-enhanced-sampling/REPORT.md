# Active Enhanced Sampling: Advantage Learning and Discriminator Stride Ablation

**Status: PENDING full Phase 1–7 results and final local audit.** This report is an in-progress research record. Its numerical conclusions will be locked after all queued jobs complete.

## Methods and frozen assets

The [protocol](PROTOCOL.md) and [asset manifest](ASSET_MANIFEST.json) define two separate tasks. Phase 1 tests `place_empty_cup` in the simulator; Phases 2–7 study `place_dual_shoes` with offline Oracle evaluation. Cup success rates cannot be attributed to the shoes models, and shoes Oracle scores cannot establish cup closed-loop performance.

The cup comparison uses the same 100 fresh scene seeds and prompts in four arms: native actor action, one uniformly selected action from a frozen K32 actor pool, the maximum cup MC Q S10 score, and the minimum cup MC Q S10 score. Each arm uses H10 action chunks, a frozen actor, a frozen critic where applicable, and three smoke episodes before formal evaluation. The cup critic was trained on 16 historical SFT rollouts with four separate historical validation rollouts after the user explicitly authorized a new checkpoint. The 100 formal scenes never enter training or checkpoint selection. The [cup training record](phase1/CUP_MC_TRAINING.json) contains the selected checkpoint hash and the full curve. Its high held-out MC error and the historical discriminator's visual-source and saturation concerns matter when interpreting the closed-loop result.

The shoes experiment reuses 100 executed D100 SFT rollouts: 90 training and ten validation episodes, yielding 3,861 and 409 H10 chunks. Failure labels are the final outcome of each executed trajectory and attach only to its executed chunks. The frozen expert archive contains 50 training and 20 held-out episodes, 1,553 expert observations, and 49,696 cached K32 policy candidate actions. The original Oracle has 12 anchors, each with 32 fixed actions and eight saved continuations: eight Development anchors and four Historical Final anchors. It is not a new blind test because earlier studies inspected the Final split.

The historical MC Q S10 shoe checkpoint and three 10k matched MC-only controls use the frozen shoes discriminator reward and the same D100 split. The [direct target parity audit](MC_EGR_MATCHED_TARGET_AUDIT.json) checked all 4,270 D100 chunks against the historical trainer: features, states, actions, remaining-time input, and immediate sigmoid-D rewards agree exactly; MC returns differ by no more than `5.73e-6` due to float32 accumulation order. MC-only and MC+EGR use the same 256-wide three-block action-conditioned network, AdamW `1e-4`, weight decay `1e-4`, batch 256, and gradient clipping at 1.

The shoes sequence is Failure Q/V, expert geometry cache, EGR-only, MC+EGR, Failure+EGR, and a shared-backbone dual-head study with and without EGR. All new models train for 10,000 steps with seeds 1042, 2042, and 3042. Failure Q uses validation-BCE checkpoint selection for its primary Phase 2 result; an additional fixed 10k Failure Q Oracle control supports a matched Phase 6 comparison. The EGR-only checkpoint uses held-out expert geometry for preselection. Phase 5–7 joint models use fixed step 10k checkpoints. Development evaluation and a checkpoint-specific lock precede each Historical Final evaluation.

EGR here is a VGAS-inspired **reverse geometric risk ranking**, not the original VGAS objective. It raises risk for actions farther from the frozen expert action under normalized joint-action distance. The geometry cache adds the expert reference to the 32 cached policy candidates, and its margin comes only from training expert distances. For an MC return head, risk is the negative return; for a Failure head, risk is the pre-sigmoid failure logit. Full Model averages geometric losses on both heads. Its inference fusion assigns equal weight to within-pool ranks of negative MC return and failure logit.

## Cup closed-loop results

PENDING Min formal evaluation, physical replay, discriminator reward scoring, and the four-arm paired result lock. The already verified native, random, and maximum-Q arms have success counts of 72/100, 72/100, and 71/100. Max minus Native is −1 percentage point with an interim paired-bootstrap 95% interval of approximately [−7, +5] percentage points. These values do not yet answer the four-arm Phase 1 question.

## Shoes Oracle results

PENDING Phases 2–7. The pre-existing historical MC Q S10 baseline is recorded in [baseline metrics](MC_Q_ORACLE_BASELINE_METRICS.json) and its [candidate-score parity audit](MC_Q_ORACLE_BASELINE_PARITY.json). Its Development macro Spearman correlations are 0.088 with discriminator return and 0.005 with empirical failure rate; Historical Final values are 0.284 and 0.052. The full [numerical tables](TABLES.md) and [Oracle aggregate](ORACLE_AGGREGATE.json) will provide three-seed comparisons, defined-anchor counts, paired differences, candidate score spread, Action R², selection gain, and failure rate by within-anchor score quartile.

The archive's historical `Q-F` name denotes the mean of eight binary failure outcomes per candidate. It is the empirical failure-rate target; there is no independent third target to justify separate `Q-F` and `Fail` correlation claims. Undefined Spearman values remain undefined. Failure selection gain here measures whether a score identifies high-failure candidates within the saved K32 set; it is not a measured closed-loop success gain.

## Answers to the nine research questions

1. PENDING Phase 1 cup four-arm result.
2. PENDING Failure Q/V and true-failure Oracle analysis.
3. PENDING EGR-only Oracle analysis.
4. PENDING MC+EGR versus matched MC-only paired analysis.
5. PENDING Failure+EGR versus fixed-step Failure Q paired analysis.
6. PENDING score-spread versus ranking-accuracy analysis.
7. PENDING reward, failure-label, and geometry complementarity analysis.
8. PENDING Full Model versus dual-head no-EGR analysis.
9. PENDING offline improvement and interaction-cost synthesis.

## Costs

PENDING [resource manifest](RESOURCE_MANIFEST.json). New shoes model training uses zero new simulator interactions. The cup experiment adds 400 formal policy episodes for evaluation, plus separate smoke episodes. The resource manifest will report source trajectory and candidate counts, model-training GPU-occupied wall time, cup batch GPU-occupied wall time, and CPU Oracle scoring time. Historical expert candidate-generation GPU time was not logged and will remain unknown rather than estimated without evidence.

## Limitations

Cup formal scene seeds passed simulator setup and observation preflight but did not undergo an expert-success screen. Three smoke seeds overlap the formal cohort, though each formal episode was independently reset and smoke outcomes are excluded. The inherited evaluator writes an inaccurate `expert_screen_policy` field for these scenes; the authoritative scene manifest has `expert_check=false`. Physical failure stages are geometry-based proxies because the simulator's stage ID does not distinguish cup stages in these traces.

The shoes Oracle has only eight Development and four previously viewed Historical Final anchors. Some anchors have constant empirical failure rates, making their failure correlation undefined. Each candidate's empirical failure rate is based on eight saved continuations and is noisy. Expert archive video frames and online policy decision steps have different physical time bases; expert remaining-time input is a fixed query-index proxy. EGR-only is a geometric prior, not a learned Bellman Q or an observed failure probability. No Phase 2–7 model receives a closed-loop success claim.

## Reproducibility

The experiment code is in [`experiments/active_enhanced_sampling_20261203`](../../../experiments/active_enhanced_sampling_20261203), and frozen sources and hashes are listed in the asset and phase manifests. PENDING final [checkpoint manifest](CHECKPOINT_MANIFEST.json), [completion audit](COMPLETION_AUDIT.json), numerical tables, raw Oracle scores, and figures. Large checkpoint tensors remain at the hashed local paths in the checkpoint manifest.
