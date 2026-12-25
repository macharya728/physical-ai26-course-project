#!/usr/bin/env bash
# ingest + verify + query for all five datasets; results/<dataset>/ holds each dataset's evidence.
# Setup once: uv sync --frozen --package data-verification   (or the full environment: make install-gen)
# verify exits 1 when a spec is not met. That is a finding, not a crash; exit codes are recorded.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPECS=(my_specs/cup_stacking/object_pose.ttl my_specs/cup_stacking/image_augmentation.ttl my_specs/cup_stacking/object_property.ttl)
store() { uv run --no-sync python scripts/store.py "$@"; }
one() {
  local name=franka_cup_stacking_v2_$1 out=reports/data_quality/results/$1
  local s=stores/$name rc=0
  mkdir -p "$out/figures"
  store ingest --dataset "datasets/Remy0903/$name" --task HCIS-CupStacking-SingleArm-v0 > "$out/ingest.txt"
  store verify --store "$s" --spec "${SPECS[@]}" --format text > "$out/verify.txt" || rc=$?
  # --json is not used: it crashes for the lighting axis (see README.md). The CSVs below hold the same counts.
  [ "$(grep -c '^RESULT' "$out/verify.txt")" = 3 ] || { echo "$1: verify FAILED TO RUN" >&2; return 1; }
  cp "$s"/figures/*.png "$out/figures/"
  mkdir -p "$out/findings"; cp "$s"/findings/*.ttl "$out/findings/"
  store explore --store "$s" > "$out/explore.txt"
  for q in episodes cell_counts uncovered_cells findings; do
    store query --store "$s" --query-file "queries/$q.rq" --format csv > "$out/$q.csv"
  done
  store query --store "$s" --format csv --query-text 'SELECT ?i ?j ?n WHERE { ?c a cp:LightingCell ; cp:cellI ?i ; cp:cellJ ?j ; cp:episodeCount ?n } ORDER BY ?j ?i' > "$out/lighting_cells.csv"
  store query --store "$s" --format csv --query-text 'SELECT ?phrase ?n WHERE { ?r cp:phrase ?phrase ; cp:episodeCount ?n } ORDER BY ?phrase' > "$out/references.csv"
  echo "$1: verify exit code $rc"
}
pids=(); for d in baseline position lighting language combined; do one "$d" & pids+=($!); done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done; exit $fail
