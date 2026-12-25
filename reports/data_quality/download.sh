#!/usr/bin/env bash
# Download meta/ and data/ (no videos, about 20 MB in total) of the five datasets, pinned to the analysed revisions.
set -euo pipefail
cd "$(dirname "$0")/../.."
while read -r name sha; do
  repo="Remy0903/franka_cup_stacking_v2_$name"; out="datasets/$repo"
  curl --retry 5 --retry-all-errors -sSf "https://huggingface.co/api/datasets/$repo/revision/$sha" |
    python3 -c 'import json,sys; [print(s["rfilename"]) for s in json.load(sys.stdin)["siblings"]]' |
    grep -E '^(meta|data)/' | while read -r f; do
      mkdir -p "$out/$(dirname "$f")"
      curl --retry 5 --retry-all-errors -sSfL "https://huggingface.co/datasets/$repo/resolve/$sha/$f" -o "$out/$f.part"
      # Keep an identical file untouched: a new timestamp alone makes the tool treat the store as outdated.
      if cmp -s "$out/$f.part" "$out/$f"; then rm "$out/$f.part"; else mv "$out/$f.part" "$out/$f"; fi
    done
  echo "ok $repo @ $sha"
done <<'R'
baseline f55a71811699b9a34a79f3557083934feaf9beaa
position 46d0b5118d7c4c82e58812dd84275af28b3888ce
lighting ed993701529c7a07e4e3bba3a872df047860ead4
language 15009735158d8dd3bfc51f43981c5bf07a609a39
combined 1fdccd0b62986bd1109d7e155c11055783f9611c
R
