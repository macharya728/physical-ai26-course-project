#!/usr/bin/env bash
# Compare rollout logs of ONE policy with the dataset that policy was trained on.
#   reports/data_quality/compare_rollout.sh <baseline|position|lighting|language|combined> <log.jsonl> [more logs]
# Give the dataset the checkpoint was TRAINED on. Output: results/<dataset>/rollout/<log name>/
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 2 ] || { sed -n 2,4p reports/data_quality/compare_rollout.sh; exit 2; }
ds=$1; shift
case $ds in baseline|position|lighting|language|combined) ;; *) echo "unknown dataset: $ds" >&2; exit 2 ;; esac
s=${STORES:-stores}/franka_cup_stacking_v2_$ds
S=my_specs/cup_stacking
for log in "$@"; do
  out=${OUT:-reports/data_quality/results}/$ds/rollout/$(basename "$log" .jsonl)
  mkdir -p "$out"
  uv run --no-sync python scripts/store.py compare --store "$s" --format text --rollout-log "$log" \
    --spec $S/object_pose.ttl $S/image_augmentation.ttl $S/object_property.ttl > "$out/compare.txt" ||
    { cat "$out/compare.txt"; echo "compare could not be made for $log" >&2; exit 1; }
  cp "$log" "$out/"; cp "$s"/figures/compare/*.png "$out/"
  for q in run_outcomes_by_cell failed_runs_not_covered; do
    uv run --no-sync python scripts/store.py query --store "$s" --query-file queries/$q.rq --format csv > "$out/$q.csv"
  done
  cat "$out/compare.txt"; echo "Saved to $out/"
done
