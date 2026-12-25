# 4. Data Quality Analysis

We checked five demonstration datasets for `HCIS-CupStacking-SingleArm-v0` before training. The question was which start conditions of the public evaluation each dataset covers. Coverage is a diagnostic: it shows where data is missing, and it does not by itself predict the success rate.

## 4.1 Datasets and integrity

Each dataset has 50 successful scripted demonstrations in LeRobot v3.0 format at 60 fps. Relative to the baseline, each one widens the randomization of one factor, or of all three (`combined`).

| Dataset | Varied factor | Episodes | Frames |
|---|---|---|---|
| baseline | none (default recording ranges) | 50 | 30,453 |
| position | cup start positions, ±10 cm | 50 | 31,815 |
| lighting | light intensity and color temperature | 50 | 30,453 |
| language | instruction wording, by name or by color | 50 | 30,453 |
| combined | all three | 50 | 31,815 |

All five datasets passed our integrity checks. Episode and frame counts match the metadata, and frame indices are contiguous. No position, light or color value is missing or non-finite, and the object colors never change. In all 250 episodes, the last frame satisfies the geometric success condition of the evaluation.

**The datasets are paired, not independent.** All were recorded with seed 100. Baseline, lighting and language contain exactly the same robot trajectories and cup positions; so do position and combined. The five datasets therefore hold 100 distinct trajectories, not 250. This makes the comparison controlled, because only the intended factor changes within a group. It also means that pooling the datasets would mostly repeat motions.

## 4.2 Coverage requirements

We wrote one specification per axis (Turtle, checked with SHACL rules by the course verification tool).

| Axis | Factor | Required range | Cells | Minimum |
|---|---|---|---|---|
| Object Poses | blue cup start | x 8.8–9.0 m, y 6.38–6.58 m | 3 × 3 | 3 episodes per cell |
| Object Poses | pink cup start | x 9.0–9.2 m, y 6.38–6.58 m | 3 × 3 | 3 episodes per cell |
| Image Augmentations | light | intensity 2500–8000, 3000–6500 K | 3 × 3 | 3 episodes per cell |
| Object Properties | wording | "blue/pink cup" and "blue/pink object" | 2 | 10 episodes per wording |

The ranges are exactly those of the public evaluation file `eval/cup_stacking_eval.py`. A 3 × 3 grid with 3 episodes per cell needs at least 27 well-spread episodes, which is realistic for 50. The evaluation uses both wordings equally often, so a minimum of 10 flags only a clearly under-represented wording.

## 4.3 Results

| Dataset | Blue cup cells | Pink cup cells | Lighting cells | Wordings (name / color episodes) |
|---|---|---|---|---|
| baseline | 3/9 | 1/9 | 1/9 | 1/2 (49 / 1) |
| position | 8/9 | 8/9 | 1/9 | 1/2 (49 / 1) |
| lighting | 3/9 | 1/9 | **9/9** | 1/2 (49 / 1) |
| language | 3/9 | 1/9 | 1/9 | **2/2** (28 / 22) |
| combined | 8/9 | 8/9 | **9/9** | **2/2** (27 / 23) |

Bold: requirement met.

![Episodes per cell for every dataset](figures/fig1_coverage_all_datasets.png)

*Figure 4.1. Episodes per cell of the public evaluation range.*

![Start conditions of each episode](figures/fig2_start_conditions.png)

*Figure 4.2. Start conditions of each episode against the public evaluation range.*

**The default recording ranges cover little of the evaluation.** In the baseline, all 50 pink cup starts fall in the central cell. The blue cup never starts in the left or bottom third of its range, and 48 of 50 episodes share one lighting cell.

**Each variation closes the gap on its own axis only.** Lighting and language meet their own requirement in full. Position and combined miss two position cells, each with 2 episodes instead of 3:

- blue cup, x 8.933–9.000, y 6.513–6.580;
- pink cup, x 9.000–9.067, y 6.447–6.513.

**Coverage must hold on all axes at once.** We drew 200,000 start conditions from the public evaluation ranges and counted how many fall in covered cells. These are coverage shares, not success rates.

| Dataset | Position | Lighting | Wording | All axes |
|---|---|---|---|---|
| baseline | 3.7 % | 11.1 % | 50.1 % | 0.2 % |
| position | 82.1 % | 11.1 % | 50.1 % | 4.5 % |
| lighting | 3.7 % | 100 % | 50.1 % | 1.8 % |
| language | 3.7 % | 11.1 % | 100 % | 0.4 % |
| combined | 82.1 % | 100 % | 100 % | 82.1 % |

Only the combined dataset covers most public evaluation conditions on every axis.

**Sensitivity.** The ranking does not depend on our thresholds, but the exact counts do.

- With a minimum of 5 instead of 3, the position dataset drops to 4/9 (blue) and 6/9 (pink), and lighting drops to 6/9. The coverage is broad but thin.
- The recorded cups still slide about 4 mm (blue) and 1 mm (pink) while settling. This probably explains the few episodes that lie up to 4 mm outside the range and are not counted. With a 5 mm tolerance, the blue cup gap closes (9/9) and the pink cup gap remains (8/9).

## 4.4 Missing demonstrations

The single-factor datasets are experimental controls, so we leave their other axes unfilled. Additional data should go to the combined dataset.

| Priority | Episodes | Condition | Purpose |
|---|---|---|---|
| A | 3 | blue cup in x 8.933–9.000, y 6.513–6.580 | closes the first gap; reaches 5 in that cell |
| B | 3 | pink cup in x 9.000–9.067, y 6.447–6.513 | closes the second gap; reaches 5 in that cell |
| C | about 50 | full evaluation ranges on all axes | about 88 % chance that every position and lighting cell has at least 5 |

New episodes need a new seed. Seed 100 with unchanged ranges would reproduce the existing layouts.

## 4.5 Limitations

- The axes are checked separately. The combined dataset contains 33 of the 81 combinations of blue cup cell and lighting cell, so most combinations are unseen.
- Orientation and trajectory quality are not checked.
- For cup stacking, the wording axis is a weak test, because "blue cup" already contains the color word.
- Policies that ignore the instruction, such as ACT and Diffusion Policy, get no new information from the language dataset. Its states, actions, cup positions and lighting equal the baseline's.
- The private evaluation uses other positions, so covering the public range may not be enough.
- We did not review the videos.

## 4.6 Comparison with rollouts

*To be completed when rollout logs are available. No success rates have been measured for this section.*

| Trained on | Runs | Success, covered conditions | Success, uncovered conditions |
|---|---|---|---|
| baseline | pending | pending | pending |
| position | pending | pending | pending |
| lighting | pending | pending | pending |
| language | pending | pending | pending |
| combined | pending | pending | pending |
