# Issues found in the course code

We did not change any of these. Commit examined: `60e3e6e`.

| # | Issue | How to see it | Effect on our work |
|---|---|---|---|
| 1 | `store.py verify --json` and `compare --json` crash with `TypeError: Object of type Decimal is not JSON serializable` when the lighting spec is given | `verify --store … --spec image_augmentation.ttl --json x.json`. `to_dict()` in `data_verification/verify.py` uses `asdict`, which keeps the lighting ranges as `Decimal`. The position and wording specs are not affected. | None: we read the counts with SPARQL queries. |
| 2 | `tests/test_rollout_comparison.py::test_rollout_writes_log_after_each_reset` fails with `ValueError: substring not found` | It searches `scripts/rollout.py` for `obs_dict, _ = env.reset()` followed by `needs_reset = True`. Commit `46249f8` moved the reset into `reset_rollout_round(...)`. | None: by reading the code, start conditions are still recorded after the reset and before the first step. The test text is outdated. |
| 3 | The "dataset changed" check uses file size and modification time, not content | Downloading identical files again makes `verify` and `compare` stop with "changed after it entered the store" | Run `run_verification.sh` again. Our `download.sh` leaves identical files untouched. |
| 4 | Datasets and rollout logs record cup positions at different moments: datasets after 5 skipped steps, logs right after the reset | The blue cup still slides about 4 mm after the first recorded frame | Small. It only matters within a few millimetres of a cell border. The course guide mentions the slide and considers it negligible. |
