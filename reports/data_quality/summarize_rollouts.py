#!/usr/bin/env python3
"""Table of all rollout comparisons made by compare_rollout.sh, with 95% Wilson intervals.

    uv run --no-sync python reports/data_quality/summarize_rollouts.py [results directory]

Writes tables/rollout_summary.csv (or <results directory>/rollout_summary.csv when a directory is given).
Warns when the logs differ in eval file or seed, because success rates are then not comparable.
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
target = root / "rollout_summary.csv" if len(sys.argv) > 1 else HERE / "tables/rollout_summary.csv"


def rate(k, n):
    if n == 0:
        return "no runs"
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.0f}% [{100 * max(0, mid - half):.0f}, {100 * min(1, mid + half):.0f}]"


rows, setups = [], set()
for report in sorted(root.glob("*/rollout/*/compare.txt")):
    log = next(report.parent.glob("*.jsonl"))
    header = json.loads(log.read_text().splitlines()[0])
    setups.add((header.get("eval_sha256"), header.get("seed")))
    text = report.read_text()
    row = [report.parents[2].name, log.stem, header.get("checkpoint"), header.get("seed")]
    parts = {m[1]: m[2] for m in re.finditer(r"^Spec    : (\w+).*?\n(.*?)(?=^=====|\Z)", text, re.S | re.M)}
    parts["all axes"] = text.split("COMBINED (all spec files together)")[1]
    total = re.search(r"^Runs    : (\d+) finished, (\d+) succeeded", text, re.M)
    row.append(rate(int(total[2]), int(total[1])))
    for axis in ("object_pose", "image_augmentation", "object_property", "all axes"):
        m = re.search(r"success (\d+)/(\d+) in distribution vs (\d+)/(\d+) outside", parts[axis])
        a, b, c, d = map(int, m.groups())
        assert b + d == int(total[1]) and a + c == int(total[2]), (report, axis)
        row += [rate(a, b), rate(c, d)]
    rows.append(row)
if not rows:
    sys.exit("No rollout comparisons yet. Run compare_rollout.sh with a real log first.")
if len(setups) > 1:
    print(f"WARNING: {len(setups)} different eval file/seed combinations; success rates are not directly comparable.", file=sys.stderr)
with open(target, "w", newline="") as f:
    csv.writer(f).writerows([["trained on", "log", "checkpoint", "seed", "all runs", *(f"{a}: {b}" for a in ("position", "lighting", "wording", "all axes") for b in ("covered", "not covered"))], *rows])
print(target.read_text())
