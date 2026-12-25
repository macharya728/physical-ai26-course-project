# Messages to teammates

## Data collection

Hi! I verified your five cup stacking datasets. The files are all fine: 50 episodes each, valid LeRobot v3, and every episode ends with the cup stacked. `lighting` and `language` fully cover their own evaluation range. `position` and `combined` each miss two position cells by one episode.

Could you record these on top of **`combined`**, with its lighting (2500–8000, 3000–6500 K) and 50/50 wording?

| Batch | Saved episodes | Blue cup start (m) | Pink cup start (m) |
|---|---|---|---|
| A | 3 | x 8.945–8.985, y 6.520–6.570 | full range: x 9.0–9.2, y 6.38–6.58 |
| B | 3 | full range: x 8.8–9.0, y 6.38–6.58 | x 9.010–9.055, y 6.457–6.503 |
| C (if there is time) | about 50 | full range | full range |

If your `init_state.pos` values are still the repository's (blue 8.95, 6.52; pink 9.07, 6.43), the `pose_ranges` offsets are:

- A: blue x (-0.005, 0.035), y (0.0, 0.05); pink x (-0.07, 0.13), y (-0.05, 0.15)
- B: blue x (-0.15, 0.05), y (-0.14, 0.06); pink x (-0.060, -0.015), y (0.027, 0.073)

Please:

1. **Use a new seed for each batch** (for example 101, 102, 103). All five sets used seed 100, so repeating it with the same ranges gives the same layouts again.
2. Publish the result under a new name and keep `v2_combined` unchanged, so earlier results stay comparable.
3. Send me the modified task config you recorded with. The dataset cards say "modified copy", and I need the exact ranges for the report.

A and B can't be one batch: with both cups in those cells they are usually closer than the 11 cm minimum.

## Training and rollout

- **Don't merge the five sets to get 250 episodes.** `baseline`, `lighting` and `language` contain identical trajectories, and so do `position` and `combined`. There are only 100 distinct ones.
- **Which policy are you training?** ACT and Diffusion Policy ignore the instruction, so for them `language` is effectively `baseline` again. Testing the language axis needs a language-conditioned policy such as SmolVLA.
- Please evaluate every policy with the same `--seed` (42 is the default) and the same `--eval_rounds`, so all policies face the same start conditions.
- After each rollout, send me `outputs/rollout/<timestamp>.jsonl` and tell me which dataset the checkpoint was trained on.
