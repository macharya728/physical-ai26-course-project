# How the cup-stacking datasets were collected

A scripted Franka arm (no teleoperation) picks up the blue cup and stacks it on the pink cup in Isaac Sim. We recorded five datasets of 50 successful episodes. They differ only in what changes from one episode to the next, so that the effect of each factor can be compared.

Datasets on Hugging Face (public): `Remy0903/franka_cup_stacking_v2_<variant>`

## 1. What each dataset varies

| Variant | Cup positions | Lighting | Instruction |
|---|---|---|---|
| `baseline` | default | default | default |
| `position` | **wide** | default | default |
| `lighting` | default | **wide** | default |
| `language` | default | default | **mixed** |
| `combined` | **wide** | **wide** | **mixed** |

| Factor | Default | Wide / mixed |
|---|---|---|
| Blue cup (x, y), m | center (8.95, 6.52), ±0.05 | center (8.90, 6.48), ±0.10 |
| Pink cup (x, y), m | (9.07, 6.43) plus 0.02 to 0.05 | center (9.10, 6.48), ±0.10 |
| Light intensity | 4500–5500 | 2500–8000 |
| Color temperature | 5300–5900 K | 3000–6500 K |
| Instruction by name / by color | 99% / 1% | 50% / 50% |

- The wide ranges are those of `eval/cup_stacking_eval.py`.
- Cups that would start less than 11 cm apart are placed again.
- By name: "pick up the blue cup and place it on the pink cup." By color: "pick up the blue object and place it on the pink object."
- In every variant, the gripper's rotation about the vertical axis also varies by up to ±0.15 rad (about 9°) per episode.
- **Not varied:** camera positions, the arm's start pose, and the cups themselves.

## 2. How one demonstration works

| Phase | Action | Longest duration (steps at 60 Hz) |
|---|---|---|
| 0 | Move above the blue cup, gripper open | 160 |
| 1 | Move down to the cup | 140 * |
| 2 | Close the gripper | 20 |
| 3 | Lift the cup | 100 |
| 4 | Move above the pink cup | 200 * |
| 5 | Lower the cup onto the pink cup | 70 * |
| 6 | Open the gripper with the hand held still | 25 |
| 7 | Move up and away | 80 |

\* Ends early once the hand is within 8 mm of its target. An episode takes about 10 seconds.

**When an episode is saved:** only if, at the end of the motion, the blue cup is within 2 cm of the pink cup in x and in y, and 8–10 cm higher. This is the check used in the evaluation. Failed attempts are discarded.

**Changes from the original script** (they apply to every new cup-stacking recording, with or without `--variant`):

- The save check was 5 cm in x and y, without a height check.
- Phases 1, 4 and 5 may take longer, but end early when the target is reached.
- The gripper now opens before the hand moves away (phase 6 is new).

## 3. What is recorded

LeRobot format, 60 frames per second:

- Front and wrist camera, 640 × 480
- Joint positions (7 arm joints and 2 fingers)
- Action: 7 absolute joint targets and the gripper command
- The instruction, the cup start positions and the light settings, for data verification

| Variant | Saved / attempted | Frames | Instructions, by name / by color |
|---|---|---|---|
| `baseline` | 50 / 50 | 30,453 | 49 / 1 |
| `position` | 50 / 52 | 31,815 | 49 / 1 |
| `lighting` | 50 / 50 | 30,453 | 49 / 1 |
| `language` | 50 / 50 | 30,453 | 28 / 22 |
| `combined` | 50 / 52 | 31,815 | 27 / 23 |

**The five datasets contain 100 distinct motions, not 250.** All were recorded with seed 100, so `baseline`, `lighting` and `language` share the same 50 motions, and `position` and `combined` share another 50. This is intended: only the chosen factor differs. To collect new motions, use a new seed.

## 4. Record a dataset

In the simulator shell, from the repository root:

```bash
python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --variant combined \
    --num_demos 50 --seed 100 --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id local/cup-v2-combined \
    --dataset_file ./outputs/cup-v2-combined.hdf5
```

Change `--variant`, `--seed` and the two output names for another dataset. Without `--variant`, the default ranges are used.

## 5. Where the settings are

| File | Content |
|---|---|
| [`collection_variants.py`](../packages/simulator/src/simulator/datagen/collection_variants.py) | The variants and their ranges |
| [`cup_stacking_env_cfg.py`](../packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py) | The scene and the default ranges (unchanged) |
| [`cup_stacking.py`](../packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py) | The scripted motion and the save check |
| [`generate.py`](../scripts/datagen/generate.py) | The recording program |

All recorder options are described in [`docs/data_collection.md`](../docs/data_collection.md).

## 6. Second round: cup-v3

400 new episodes, not mixed with the 250 above. Every episode varies both cup positions, the lighting and the instruction (50% / 50%).

| Variant | Saved / attempted | Frames | Seed | Content |
|---|---|---|---|---|
| `v3_core` | 240 / 246 | 164,961 | 2000 | both cups within ±13 cm |
| `v3_far` | 80 / 81 | 56,434 | 12000 | blue cup only on the side far from the arm (y offset +4.5 to +13 cm) |
| `v3_recovery` | 80 / 82 | 55,359 | 22000 | as `v3_core`, with a random arm start pose (±0.05 rad per joint) and sideways pushes |

- Light intensity 2000–9000, color temperature 2700–7000 K.
- Pushes are executed but not recorded: the dataset keeps the state machine's own action, which leads back to the right path.
- The gripper's rotation is fixed, because the cups are round.
- The arm lifts the cup higher before moving sideways, lowers it slowly over the last 3 cm, and almost stops before it opens the gripper.
- Each dataset fell a few episodes short in its first run and was filled up with `--resume` and the seed plus 1000.
- The three parts were merged with `lerobot_edit_dataset` (`--operation.type merge`): episodes 0–239 core, 240–319 far, 320–399 recovery.

Record a part with the command of section 4 and, for example, `--variant v3_core --num_demos 240 --seed 2000`.
