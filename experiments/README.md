# Cup stacking: datasets, SmolVLA training and rollout results

Five datasets that differ only in what is varied during recording, one SmolVLA model fine-tuned on each, and the rollout of every model on the same 50 evaluation episodes.

## 1. Datasets

Five datasets of 50 successful episodes: `baseline`, `position`, `lighting`, `language` and `combined`. Ranges, demonstration steps, save check and recording command: **[How the datasets were collected](data_collection.md)**.

## 2. Training

| | |
|---|---|
| Policy | SmolVLA (`--policy.type=smolvla`), fine-tuned from `lerobot/smolvla_base`; the vision-language part stays frozen |
| Dataset | One model per dataset, never mixed |
| Steps / batch size / seed | 20,000 / 64 / 1000 |
| Optimizer | AdamW, learning rate 1e-4 decaying to 2.5e-6, gradient clipping 10 |
| Action chunk | 50 |
| Image augmentation | none |
| Final loss | 0.001–0.002 for all five |
| Time | about 3 hours per model on an RTX 5090 |

Full configuration of the `combined` run: [`smolvla_train_config.json`](smolvla_train_config.json) (local paths shortened). The other four differ only in the dataset and the output names. `lerobot/smolvla_base` expects other cameras and 6 joints, so we trained from a local copy whose `config.json` lists our inputs and outputs (`input_features` and `output_features` in that file). The checkpoints are not in this repository.

## 3. Rollout results

`eval/cup_stacking_eval.py` (unchanged), 50 rounds, seed 42, `--policy_action_horizon=8`. All five models got the same 50 episodes.

| Trained on | Success | Rollout log |
|---|---|---|
| `combined` | **13/50 (26%)** | [log](rollouts/smolvla-combined.jsonl) |
| `position` | 3/50 (6%) | [log](rollouts/smolvla-position.jsonl) |
| `language` | 2/50 (4%) | [log](rollouts/smolvla-language.jsonl) |
| `lighting` | 0/50 (0%) | [log](rollouts/smolvla-lighting.jsonl) |
| `baseline` | 0/50 (0%) | [log](rollouts/smolvla-baseline.jsonl) |

The logs do not record the action horizon: it was 8 actions per inference in all five. With SmolVLA's default of 50, `baseline` also got 0/50 (log not included).

### Reading the results

- `combined` is better than every other dataset (against `position`: Fisher's exact test, two-sided, p ≈ 0.012, not corrected for multiple comparisons).
- The other four cannot be ranked: 0 to 3 successes out of 50 may be chance.
- The final training loss does not predict the success rate.

Limits: the evaluation varies all three factors at once, over the same ranges as `combined`, which favors that dataset. Each model was trained once, with one seed. An episode counts as a success as soon as the cup is in place, often before the gripper has let go.

## 4. Second iteration: cup-v3

400 new episodes with wider ranges, extra episodes with the blue cup on the far side, and recovery motions: **[How cup-v3 was collected](data_collection.md#6-second-round-cup-v3)**. One SmolVLA model was trained on all 400, with the settings of section 2 except 40,000 steps and a learning rate decay over all 40,000. The final loss was 0.002, and training took about 5.5 hours.

- Dataset: [`Remy0903/franka_cup_stacking_v3_all`](https://huggingface.co/datasets/Remy0903/franka_cup_stacking_v3_all)
- Model: [`Remy0903/smolvla_franka_cup_stacking_v3_all`](https://huggingface.co/Remy0903/smolvla_franka_cup_stacking_v3_all)

### Public evaluation

`eval/cup_stacking_eval.py` (unchanged), 50 rounds, seed 42, the same 50 episodes as in section 3:

| Trained on | 8 actions per inference | 25 actions per inference |
|---|---|---|
| **cup-v3** | not run | **50/50 (100%)** [log](rollouts/smolvla-v3-h25.jsonl) |
| `combined` | 13/50 (26%) | 24/50 (48%) [log](rollouts/smolvla-combined-h25.jsonl) |
| `position` | 3/50 (6%) | 17/50 (34%) [log](rollouts/smolvla-position-h25.jsonl) |
| `language` | 2/50 (4%) | 1/50 (2%) [log](rollouts/smolvla-language-h25.jsonl) |
| `lighting` | 0/50 (0%) | 0/50 (0%) [log](rollouts/smolvla-lighting-h25.jsonl) |
| `baseline` | 0/50 (0%) | 0/50 (0%) [log](rollouts/smolvla-baseline-h25.jsonl) |

At 25 actions per inference, cup-v3 succeeded in all 26 episodes that `combined` failed and lost none.

### Choosing the actions per inference

100 rounds, seed 7, the same 100 episodes in every row:

| Trained on | Actions per inference | Success | Rollout log |
|---|---|---|---|
| cup-v3 | 8 | 82/100 | [log](rollouts/smolvla-v3-h8-seed7.jsonl) |
| cup-v3 | 16 | 99/100 | [log](rollouts/smolvla-v3-h16-seed7.jsonl) |
| cup-v3 | 25 | 100/100 | [log](rollouts/smolvla-v3-h25-seed7.jsonl) |
| `combined` | 8 | 24/100 | [log](rollouts/smolvla-combined-h8-seed7.jsonl) |

With 8 actions, 14 of the 18 failures held the blue cup above the pink cup until time ran out.

### Wider cup positions

[`eval/cup_stacking_eval_wide.py`](../eval/cup_stacking_eval_wide.py) places both cups within ±13 cm instead of ±10 cm. 100 rounds, seed 11, 25 actions per inference: **96/100** ([log](rollouts/smolvla-v3-h25-wide-seed11.jsonl)). All 4 failures had the blue cup on the far side.

### Limits

- Data amount, position range, demonstrated motion and training steps changed together, so their effects cannot be separated.
- cup-v3 was designed after seeing the seed 42 results of `combined`.
- The ±13 cm range equals the training range, so positions beyond the training data are not tested.
- In 49 of the 50 public episodes the gripper had not yet let go when the episode ended, so stability after release is not tested.
- One training run, one seed.

The logs do not record the actions per inference; it is the `h8`, `h16` or `h25` in the file name. `diagnostics` in the newer logs says how far each episode got ([`stacking_diagnostics.py`](../packages/simulator/src/simulator/utils/stacking_diagnostics.py)).
