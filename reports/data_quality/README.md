# Data verification: cup stacking

| Path | Content |
|---|---|
| `section4_data_quality.md` | Section 4 of the report |
| `message_to_teammates.md` | What to collect next, and notes for training and rollout |
| `../../my_specs/cup_stacking/` | The three filled specs, with reasons for the values |
| `results/<dataset>/` | `verify.txt` (report), `findings/`, `figures/`, and query results as CSV |
| `tables/`, `figures/` | Cross-dataset tables and figures |

## Reproduce

From the repository root:

```bash
uv sync --frozen --package data-verification   # verification only; "make install-gen" (full environment) also works
reports/data_quality/download.sh               # meta/ and data/ only, pinned revisions, no videos
reports/data_quality/run_verification.sh       # ingest, verify, query
uv run --no-sync python reports/data_quality/analyze.py
```

`verify exit code 1` means that at least one spec is not met. This is expected for all five datasets.

## Compare a rollout

```bash
reports/data_quality/compare_rollout.sh <dataset the policy was trained on> outputs/rollout/<timestamp>.jsonl
```

This writes `results/<dataset>/rollout/<timestamp>/`. Take the numbers for section 4.6 from the `COMBINED` block at the end of `compare.txt`. Running `run_verification.sh` again removes comparisons from the store, but not from `results/`.

## Known issues in the course code (not changed)

- `store.py verify --json` crashes with `Decimal is not JSON serializable` when the lighting spec is included. The scripts use SPARQL queries instead.
- `tests/test_rollout_comparison.py::test_rollout_writes_log_after_each_reset` fails: it looks for a line that `scripts/rollout.py` no longer contains. The other 123 verification tests pass.
