# Active Enhanced Sampling — in progress

The experiment is serial. [Protocol](PROTOCOL.md) and [asset manifest](ASSET_MANIFEST.json) document the frozen input assets and the cup/shoes task split. Phase 0 verified the shoes D100, expert K32, selected MC Q, and twelve Oracle candidate pools. The cup MC Q S10 checkpoint path is pending; existing cup Q checkpoints are SARSA or TD and are recorded distinctly in the manifest.

Phase 1 has completed and replay-validated the 100-scene [Native](phase1/NATIVE_SUMMARY.json) and [Random-32](phase1/RANDOM_SUMMARY.json) arms. Both succeeded on 72/100 scenes. Their [paired interim comparison](phase1/NATIVE_RANDOM_INTERIM.json) has Random minus Native success rate 0.00 with paired bootstrap 95% CI [−0.06, 0.06]. These are two of the four required arms and do not establish the MC Q closed-loop result. Max and Min await the cup MC Q S10 checkpoint; Phase 2–7 training has not started. The implementation plan is in `docs/plans/2026-12-03-active-enhanced-sampling.md`.

The 100 paired cup scenes passed simulator setup and observation preflight. The [preflight summary](CUP_SCENE_PREFLIGHT_SUMMARY.json) records the checks and limitations. No expert-success screen was run on these seeds. The two completed policy arms used fresh resets; three smoke seeds overlap the formal cohort but smoke results are excluded.
