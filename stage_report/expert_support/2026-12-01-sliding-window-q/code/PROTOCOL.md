# Sliding Window Q Learning Protocol

Task `place_dual_shoes`; source D50/D100 from the frozen H10 SFT checkpoint 4999. This experiment changes only the offline transition construction. The source split, ImageNet ResNet18, failure discriminator checkpoint, normalization, sigmoid reward, Q architecture, H10 action representation, and gamma 0.9 are fixed.

## Source audit

`audit.py` inventories the 40 original training episodes, 50 added autonomous training episodes, and 10 fixed validation episodes. The 100 source NPZ archives contain RGB, features, robot state and object positions only at query boundaries (`0,10,20,…` plus terminal step). They contain H10 absolute joint chunks; the final archived chunk can contain actions never executed after termination. They have no intermediate physical-step RGB/state and no original object quaternion or velocity archive. `DATA_AUDIT.json` records exact source hashes, outcomes, lengths, and action-only window count upper bounds. These bounds are not usable training sample counts before replay succeeds.

`audit_stride10.py` reruns the historical D50 transition equivalence check and evaluates all 24 existing D50/D100 SARSA checkpoints on the original 10-episode nonoverlapping validation set with the frozen D on CPU. Its output `STRIDE10_PARITY.json` must pass before any sliding training.

## Replay gate

`run_replay_gate.sh` refuses to launch until the canonical Oracle and conditional online pipeline has completed and its user services have stopped. It launches two independent replays of one archived D100 episode with the exact original scene seed, screened episode index, task config, instruction and archived absolute joint actions. It never connects to or starts a policy server.

Each replay captures a real simulator observation at every physical action step. At every archived query boundary it demands byte-exact RGB and robot state, object positions within `1e-6`, and exact final step, task limit and success/failure. It then runs the original frozen ResNet18 and D, verifies query features within `1e-4`, and caches the physical-step feature/state/D score trace. The two runs must additionally agree on RGB hashes, actions, full object poses and velocities, robot qpos/qvel, task stage, features and D scores.

**Evidence limit:** the source archives store object positions, not orientation or velocity. Independent replay agreement on full poses/velocities plus exact archived query RGB/state/positions is strong evidence, but it is not a direct comparison of full pose/velocity against the original archive. Reports must keep `strict_original_pose_velocity_archive_check_satisfied=false`.

Operational recoverability requires every archived query RGB and 14-D robot state to match exactly, three object positions within `1e-6`, terminal step/outcome exactly, frozen query features within `1e-4`, and two independent full replays to agree on RGB hashes, actions, object pose/velocity and robot qpos/qvel within `1e-6` (features within `1e-4`, D score within `1e-5`). Source, encoder and D hashes must match. This is sufficient to reconstruct intermediate observations for this offline augmentation, while the unarchived original orientation/velocity remains an explicit limitation. Failure of any criterion stops automatic bulk replay and training. The user already authorized the full experiment, so no duplicate permission file is required.

## Window construction

For stride `b∈{10,5,2,1}`, original query rows are always retained, including the historical partial terminal chunk representation. An extra row starts at a nonquery multiple of `b`, uses exactly H10 actions physically executed from `t` through `t+9`, and reaches the real simulator state at `t+10`. It is admitted only if it reaches terminal at `t+10` or has a full physically executed bootstrap chunk beginning at `t+10`. A missing next chunk in a nonterminal state is never labeled terminal. No window crosses an episode boundary and no unexecuted padded tail action becomes a new sliding window. The score is the unchanged frozen `sigmoid(D(s_{t+10}))`.

The slide row may concatenate the end of one native SFT chunk with the beginning of the next. It is an offline SARSA-style augmentation, not an unbiased sample from the original single-query policy chunk distribution. This limitation is retained in all comparisons.

## Training and evaluation

First compare existing D100 Stride 10 SARSA checkpoints with Stride 2 using the same 10k gradient update budget, 3 seeds and 1k/3k/5k/10k checkpoints. Use the original 10 validation episodes at Stride 10 for primary validation. Report original-query and full-slide train MC MSE separately. Development Oracle anchors may guide method comparison; the four final Oracle anchors remain sealed until selection is locked. Additional Stride 5/1 and FQE controls follow only after the Stride 2 test and their own data gates.

`validate_stride10_parity.py` must compare every original query row in the new Stride 2 dataset against the original Q loader before training. The development-only Oracle lock compares the 10k checkpoints by relative Oracle Q MSE with Spearman as tie-break; final anchors are read only after that lock exists.

`auto_post_bulk.py` is a separate worker. It waits until the canonical pipeline and all three services are finished, then requires `BULK_REPLAY_COMPLETE.json` and independently rehashes all 90 source archives, traces and replay reports. Only then does it build Stride2, run historical query parity and frozen-D reward audits, hand off the exact SHA-256 allowlist to JG, run the three fixed-budget SARSA seeds there, pull the checkpoints back and evaluate the fixed validation/development Oracle. It stops on the first failed gate and leaves stage logs. It does not read final Oracle anchors or launch new rollouts.

`auto_final_oracle.py` independently waits for `POST_BULK_COMPLETE.json`. `finalize_oracle.py` verifies the development-only selection lock, unchanged dataset/training/development hashes, unchanged selected checkpoint hashes, original Oracle final completion marker and anchor-plan hash. It evaluates exactly the frozen Stride10/Stride2 pair on four final anchors, with 32 candidates and eight continuation rollouts each, using the original benchmark scoring code. It writes paired final metrics, four real figures and a concise report. Final anchors never enter checkpoint selection. Stride5/1 and FQE remain unrun pending the primary comparison.
