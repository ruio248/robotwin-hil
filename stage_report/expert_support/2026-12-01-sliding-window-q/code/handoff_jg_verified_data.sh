#!/usr/bin/env bash
# Manual handoff after exact replay, dataset construction and audits.
set -euo pipefail

local_out=/hdd/robotwin-hil-worktrees/dagger-audit/outputs/sliding_window_q_learning_20261130
code=/hdd/robotwin-hil-worktrees/sliding-window-q-20261130/experiments/sliding_window_q_learning
remote_out=/ssd_data/resample_sliding_q_20261130
remote_base=/ssd_data/resample_offline_q_20261130
local_python=/hdd/miniconda3/envs/robotwin_hil/bin/python
remote_python=/home/ruihao/train_critic/.venv/bin/python3

files=(
  DATA_AUDIT.json
  gate/420000_comparison.json
  BULK_REPLAY_COMPLETE.json
  datasets/d100_stride2.npz
  datasets/d100_stride2_statistics.json
  datasets/d100_stride2_original_parity.json
  REWARD_AUDIT.json
)

# Check the exact local bundle before sending a byte.
"$local_python" "$code/verify_jg_bundle.py" --sliding-only
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(
  cd "$local_out"
  sha256sum "${files[@]}" >"$temporary/MANIFEST.sha256"
  sha256sum -c "$temporary/MANIFEST.sha256"
)
bundle_id=$(sha256sum "$temporary/MANIFEST.sha256" | cut -c1-16)
remote_stage="$remote_out/incoming/$bundle_id"

# Refuse to overwrite an earlier verified dataset, even if its name matches.
ssh -o BatchMode=yes JG "test ! -e '$remote_out/datasets/d100_stride2.npz'"

tar -cf - -C "$local_out" "${files[@]}" -C "$temporary" MANIFEST.sha256 |
  ssh -o BatchMode=yes JG "mkdir -p '$remote_stage'; tar -xf - -C '$remote_stage'"

ssh -o BatchMode=yes JG bash -s -- "$remote_stage" "$remote_out" "$remote_base" "$remote_python" <<'REMOTE'
set -euo pipefail
stage=$1
out=$2
base=$3
python=$4
cd "$stage"
sha256sum -c MANIFEST.sha256
SLIDING_BASE="$base" SLIDING_OLD="$base" SLIDING_OUT="$stage" SLIDING_REPO="$stage" \
  "$python" "$out/code/verify_jg_bundle.py"
test ! -e "$out/datasets/d100_stride2.npz"
mkdir -p "$out/gate" "$out/datasets"
cp --parents $(awk '{print $2}' MANIFEST.sha256) "$out"
cp MANIFEST.sha256 "$out/MANIFEST.sha256"
cd "$out"
sha256sum -c MANIFEST.sha256
SLIDING_BASE="$base" SLIDING_OLD="$base" SLIDING_OUT="$out" SLIDING_REPO="$out" \
  "$python" "$out/code/verify_jg_bundle.py"
printf '{"verified":true,"bundle":"%s"}\n' "$(basename "$stage")" >HANDOFF_VERIFIED.tmp
mv HANDOFF_VERIFIED.tmp HANDOFF_VERIFIED.json
echo "JG sliding dataset handoff verified; training remains manual."
REMOTE
