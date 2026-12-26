# 4. Data Quality Analysis

Before training, we checked which start conditions of the public evaluation our five demonstration datasets cover. Coverage shows where data is missing. It does not by itself predict the success rate.

## 4.1 Datasets

All datasets were recorded in Isaac Sim with the scripted state machine for `HCIS-CupStacking-SingleArm-v0` (LeRobot v3.0, 60 fps, front and wrist cameras at 640 × 480). Each dataset widens one randomization factor of the default recording setup, or all three.

| Dataset | Varied factor | Episodes | Frames |
|---|---|---|---|
| baseline | none (default ranges) | 50 | 30,453 |
| position | cup start positions, ±10 cm | 50 | 31,815 |
| lighting | light intensity and color temperature | 50 | 30,453 |
| language | instruction wording, by name or by color | 50 | 30,453 |
| combined | all three | 50 | 31,815 |

All datasets passed our integrity checks: counts match the metadata, frames are contiguous, no values are missing, and object colors never change. In all 250 episodes, the last recorded state satisfies the evaluation's geometric success condition. We also viewed the last front-camera frame of every episode, and each one shows the blue cup on the pink cup with the gripper released (Figure 4.2).

## 4.2 Specification design

We follow the three generalization axes of the course tool and wrote one Turtle specification per axis, which the tool checks with SHACL rules. The ranges and phrases are exactly those of the public evaluation file, `eval/cup_stacking_eval.py`.

| Axis | Required range | Cells | Minimum |
|---|---|---|---|
| Object Poses | blue cup x 8.8–9.0 m, pink cup x 9.0–9.2 m, both y 6.38–6.58 m | 3 × 3 per cup | 3 episodes per cell |
| Image Augmentations | light intensity 2500–8000, 3000–6500 K | 3 × 3 | 3 episodes per cell |
| Object Properties | "blue/pink cup" and "blue/pink object" | 2 wordings | 10 episodes per wording |

The evaluation file fixes the ranges, but the grid and the minimums are our choice. A 3 × 3 grid with 3 episodes per cell needs at least 27 episodes, which is realistic with 50. The evaluation uses both wordings equally often, so 10 per wording flags only a clear imbalance.

## 4.3 Coverage results

| Dataset | Blue cup cells | Pink cup cells | Lighting cells | Wordings (name / color episodes) | Evaluation conditions covered on all axes |
|---|---|---|---|---|---|
| baseline | 3/9 | 1/9 | 1/9 | 1/2 (49 / 1) | 0.2 % |
| position | 8/9 | 8/9 | 1/9 | 1/2 (49 / 1) | 4.5 % |
| lighting | 3/9 | 1/9 | **9/9** | 1/2 (49 / 1) | 1.8 % |
| language | 3/9 | 1/9 | 1/9 | **2/2** (28 / 22) | 0.4 % |
| combined | 8/9 | 8/9 | **9/9** | **2/2** (27 / 23) | 82.1 % |

Bold: requirement met. The last column is the share of 200,000 start conditions, drawn from the public evaluation ranges, that fall in covered cells on every axis. It is a coverage estimate, not a success rate.

![Episodes per cell for every dataset](figures/fig1_coverage_all_datasets.png)

*Figure 4.1. Episodes per cell of the public evaluation range.*

- **The default ranges cover little of the evaluation.** All 50 baseline pink cup starts fall in one cell, and 48 of 50 episodes share one lighting cell.
- **Varying one factor closes the gap on that axis only.** Because a condition must be covered on all axes at once, only the combined dataset covers most of the evaluation.
- **The light change is visible mainly in the front camera.** Between lighting and baseline, first frames differ by 5.8 gray levels on average in the front view, but only by 1.5 in the wrist view. Re-rendering the same light already gives 0.8 and 1.1.

![Camera frames](figures/fig3_camera_frames.jpg)

*Figure 4.2. Top and middle: baseline episode 0 in the front (cropped) and wrist cameras. Bottom: lighting extremes in the lighting dataset (intensity, color temperature).*

**Sensitivity.** The combined dataset's coverage is broad but thin. With a minimum of 5 instead of 3, its position coverage drops from 8/9 to 4/9 (blue) and 6/9 (pink). The baseline has gaps at every grid size and minimum that we tried.

## 4.4 Missing coverage and recommended data

Position and combined miss the same two cells, and each cell needs one more episode:

| Cup | x (m) | y (m) | Episodes | Needed |
|---|---|---|---|---|
| blue | 8.933–9.000 | 6.513–6.580 | 2 | 1 |
| pink | 9.000–9.067 | 6.447–6.513 | 2 | 1 |

The blue cup gap is a border effect: one more episode started there, but was recorded 1 mm outside the range. The pink cup gap remains with a 5 mm tolerance. Such gaps are expected from random sampling: 50 random episodes meet all three grid requirements only about 8 % of the time.

The other datasets would need at least 22 (position) or 24 (baseline, lighting, language) more episodes to meet all requirements. We do not recommend this, because they are our single-factor controls.

**Recommendation.** We propose extending the combined dataset, with a new random seed:

1. Three episodes targeted at each missing cell, which brings both cells to 5.
2. If time allows, about 50 more over the full evaluation ranges. This gives about an 87 % chance of at least 5 episodes in every position and lighting cell.

## 4.5 Duplicate trajectories

All five datasets were recorded with seed 100. Comparing the actions and joint states of every episode shows only two groups:

| Group | Episodes | Distinct trajectories |
|---|---|---|
| baseline, lighting, language | 150 | 50 |
| position, combined | 100 | 50 |
| all five | 250 | 100 |

Within the first group, cup positions are also identical. This has three consequences:

- **The comparison is controlled.** Differences between policies trained within one group cannot come from different robot motions.
- **Pooling adds little motion data.** All five sets together contain 100 distinct demonstrations, not 250. If episodes are split at random after pooling, copies of the same motion can land in both training and validation data.
- **ACT and Diffusion Policy ignore the instruction.** For them, language is effectively a second copy of baseline, with the same states, actions and lighting. Lighting is baseline with changed images, so it can teach robustness to light but no new motions. Any difference between baseline and language policies then reflects training randomness. Testing the wording axis needs a language-conditioned policy.

## 4.6 Comparison with rollouts

No checkpoint or rollout log from our group was available when this section was written, so we report no success rates. The planned analysis places each rollout episode in our cells and compares success inside and outside the covered conditions.

At 50 evaluation episodes, we expect about 41 fully covered runs for the combined dataset, but only about two or fewer for each of the others. Success should therefore be compared per axis, and with confidence intervals.

## 4.7 Limitations

- Each axis is checked separately. The combined dataset contains only 33 of the 81 combinations of blue cup cell and lighting cell.
- The tool does not check cup orientation or trajectory quality. We viewed complete sequences for only a few episodes.
- Wording is a weak test in this task, because "blue cup" already contains the color word.
- The private evaluation uses other positions, so covering the public range may not be enough.

## 4.8 Conclusions

The recordings are valid, but the default setup covers almost none of the public evaluation conditions. The combined dataset is the best training candidate by coverage: it meets the lighting and wording requirements and is one episode short in two position cells. Whether better coverage leads to higher success still has to be shown by rollouts.
