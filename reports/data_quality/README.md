# Data verification: cup stacking

This folder holds the data verification of the five `Remy0903/franka_cup_stacking_v2_*` datasets and Section 4 of the report.

| Path | Content |
|---|---|
| `section4_data_quality.md` | Section 4, ready for the group report |
| `../../my_specs/cup_stacking/*.ttl` | The three filled specs, with reasons for the values |
| `results/<dataset>/` | Evidence per dataset: `verify.txt`, `findings/`, `figures/`, query results as CSV |
| `tables/` | Cross-dataset tables behind every number in Section 4 |
| `figures/` | `fig1` and `fig3` are used in Section 4; `fig2` (start conditions as scatter plots) is spare |
| `video_check/` | Last frame of all 250 episodes, and frame sequences of episodes 0 and 24 |
| `course_code_issues.md` | Problems found in the course code |
| `message_to_teammates.md` | Detailed recording request (not sent) |

## Reproduce

You need [uv](https://docs.astral.sh/uv/) and an internet connection; no GPU, Isaac Sim or ffmpeg. Run from the repository root:

```bash
uv sync --frozen --package data-verification   # installs the verification tool only
reports/data_quality/download.sh               # tables and metadata at pinned revisions, no videos
reports/data_quality/run_verification.sh       # ingest, verify, query (about 20 s)
uv run --no-sync python reports/data_quality/analyze.py        # tables, fig1, fig2 (about 40 s)
uv run --no-sync --with pillow python reports/data_quality/check_report.py   # checks specs, numbers and links
```

`verify exit code 1` means that a spec is not met. This is expected for all five datasets. Keep `--no-sync`: plain `uv run` installs the full training environment.

Camera frames are read directly from Hugging Face, without downloading whole videos:

```bash
V="uv run --no-sync --with av,pillow python reports/data_quality/inspect_videos.py"
$V figure                  # figures/fig3_camera_frames.jpg
$V pixels                  # tables/camera_images.csv
$V finals combined front   # last frame of all 50 episodes
$V strip combined 0 24     # frame sequences of single episodes
```

## Compare rollouts, when logs are available

```bash
reports/data_quality/compare_rollout.sh <dataset the policy was trained on> outputs/rollout/<timestamp>.jsonl
uv run --no-sync python reports/data_quality/summarize_rollouts.py
```

The first command saves the official comparison in `results/<dataset>/rollout/<timestamp>/`. The second writes `tables/rollout_summary.csv`: success inside and outside coverage per axis, with 95 % intervals. It warns when logs used different evaluation files or seeds. Both were tested with a synthetic log, which is not stored here.
