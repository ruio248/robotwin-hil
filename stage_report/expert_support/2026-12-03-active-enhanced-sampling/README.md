# Active Enhanced Sampling — in progress

The experiment is serial. [Protocol](PROTOCOL.md) and [asset manifest](ASSET_MANIFEST.json) document the frozen input assets and the cup/shoes task split. Phase 0 verified the shoes D100, expert K32, selected MC Q, and twelve Oracle candidate pools. The cup MC Q S10 checkpoint path is pending; existing cup Q checkpoints are SARSA or TD and are recorded distinctly in the manifest.

No Phase 1 formal rollout or Phase 2–7 training result is claimed by this preliminary audit. The implementation plan is in `docs/plans/2026-12-03-active-enhanced-sampling.md`.

For Phase 1 preparation, 100 proposed paired cup scenes passed simulator setup and observation preflight. The [preflight summary](CUP_SCENE_PREFLIGHT_SUMMARY.json) records the checks and limitations; no expert success screen or policy rollout was run.
