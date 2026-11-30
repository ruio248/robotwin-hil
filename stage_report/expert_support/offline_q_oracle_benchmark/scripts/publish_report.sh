#!/usr/bin/env bash
set -euo pipefail

repo=/hdd/robotwin-hil-worktrees/dagger-audit
base=$repo/outputs/offline_q_oracle_benchmark_20261130
source=$repo/stage_report/expert_support/offline_q_oracle_benchmark
publish=/hdd/robotwin-hil-worktrees/stage-report-publish
relative=stage_report/expert_support/offline_q_oracle_benchmark

test -f "$base/oracle12/ORACLE_DEVELOPMENT_COMPLETE"
test -f "$base/oracle12/ORACLE_FINAL_COMPLETE"
test -f "$base/selection_lock.json"
test -f "$source/README.md"
test -f "$source/ORACLE_RESULTS.json"
test -f "$source/EVALUATION_SUMMARY.json"
for figure in {1..6}; do
  compgen -G "$source/Figure${figure}_*.png" >/dev/null
  compgen -G "$source/Figure${figure}_*.pdf" >/dev/null
done

test -z "$(git -C "$publish" status --porcelain)"
test "$(git -C "$publish" branch --show-current)" = codex/offline-q-oracle-report-20261130
git -C "$publish" fetch origin main
git -C "$publish" rebase origin/main
mkdir -p "$publish/stage_report/expert_support"
rsync -a --delete "$source/" "$publish/$relative/"
git -C "$publish" add -- "$relative"
git -C "$publish" diff --cached --check
if ! git -C "$publish" diff --cached --quiet; then
  git -C "$publish" commit -m "Report offline Q and Oracle benchmark on dual shoes"
fi
git -C "$publish" push origin HEAD:main
git -C "$publish" rev-parse HEAD >"$base/GITHUB_REPORT_PUSHED"
