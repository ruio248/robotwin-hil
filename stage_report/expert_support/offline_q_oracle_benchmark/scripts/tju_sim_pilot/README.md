# TJU remote simulation replay gate

The canonical Oracle records are being collected by two Ubuntu simulator clients
against one persistent Ubuntu policy server. The TJU GPU0 simulator is an
independent acceleration candidate; its results are **not** part of the
canonical 3,072 records unless a strict replay gate passes.

## Frozen inputs

- Task: `place_dual_shoes`, H10, scene 430004, query 8, candidate 0,
  continuation seed 701001.
- Source anchor archive, candidate pool, failure discriminator, and ImageNet
  ResNet18 encoder are copied from the Ubuntu run. Source archive and encoder
  SHA-256 values were checked after transfer.
- The remote simulator uses the TJU `eval_runtime` whose `eval_fixed100.py`
  and `place_dual_shoes.py` hashes match Ubuntu. It uses a packed copy of the
  Ubuntu `robotwin_hil` Python environment.
- Policy inference goes through an SSH reverse tunnel to the same persistent
  Ubuntu server on port 19330. The remote host does not start a new policy
  server for this pilot.
- Remote records use `ORACLE_RECORD_ROOT` under the pilot directory, separate
  from canonical Oracle data.

## Acceptance gate

`run_replay.sh` waits for `transfer_env.sh`, runs one remote continuation, and
calls `compare_replay.py` against the existing Ubuntu record. The gate requires
matching prefix hash, first post-candidate RGB hash, terminal outcome/step,
and action chunks. State and physics snapshots must agree within `1e-6`;
rewards and return must agree within `1e-5`.

This single-branch gate is only a first check. If it passes, test several
additional anchors and simultaneous remote/local clients before scheduling
remote production branches. If it fails, retain the diagnostic and exclude
TJU outputs from the canonical Oracle.

The first attempt to add a third Ubuntu simulator client reached 24.1/24.6 GB
GPU memory and produced a CUDA OOM. It was stopped before writing any branch
record. One existing worker reported an anchor mismatch during the overlap,
then succeeded on retry after the third client exited. The two-client Ubuntu
configuration remains the production path.

## Result

The transferred environment archive and key evaluator script matched Ubuntu
SHA-256 values. The remote environment imported SAPIEN, PyTorch, torchvision,
Pygame, and Warp, with CUDA available. `curobo` was supplied from the same
Ubuntu editable source tree. The remote policy tunnel connected successfully.

At physical step 80, the remote simulator did not reproduce the archived
anchor observation. `branch.py` raised `archived anchor observation mismatch`
before executing candidate 0. No remote branch record was written. The
strict gate failed, so no TJU simulator output is pooled with the canonical
Oracle. See `pilot_audit.json` and `remote_replay.log` for evidence. The GPU
driver versions differ (Ubuntu 570.211.01, TJU 535.183.01), but this trial
does not establish which runtime difference caused the observation mismatch.
