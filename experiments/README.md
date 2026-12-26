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
