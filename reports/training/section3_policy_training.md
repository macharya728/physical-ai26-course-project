# 3. Policy Training

## 3.1 Model architecture

We trained Action Chunking with Transformers (ACT) from LeRobot. At each inference the policy takes the 9-dimensional joint state and the front and wrist camera images and predicts a chunk of 100 actions, each with 8 dimensions (7 joint position targets and the gripper). Images are encoded by a ResNet-18 pretrained on ImageNet. The transformer uses a model dimension of 512, 8 attention heads, 4 encoder layers and 1 decoder layer, and is trained with a conditional variational autoencoder (KL weight 10). ACT does not use the task instruction. We did not modify the architecture.

## 3.2 Training procedure

We trained two policies with identical settings, changing only the dataset:

| | act_cup_baseline | act_cup_combined |
|---|---|---|
| Dataset | franka_cup_stacking_v2_baseline | franka_cup_stacking_v2_combined |
| Episodes / frames | 50 / 30,453 | 50 / 31,815 |
| Approximate epochs | 26.3 | 25.1 |
| Training time (RTX 4090) | 2 h 10 min | 2 h 11 min |

| Hyperparameter | Value |
|---|---|
| Training steps | 100,000 |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate (policy and backbone) | 1e-5 |
| Weight decay | 1e-4 |
| Gradient clipping norm | 10 |
| Chunk size / executed action steps | 100 / 100 |
| Observation steps | 1 |
| Image augmentation | off |
| Seed | 1000 |

Using the same settings and seed means that differences in rollout performance can be attributed mainly to the training data, within the variation of a single training run per dataset.

# Training curves (for Section 4, policy results)

Figure: training loss of both policies (logarithmic scale, logged every 200 steps).

Both losses fall quickly in the first 10,000 steps and then decrease slowly, without spikes or divergence. The curves are still declining slightly at 100,000 steps. The combined policy ends a little higher (about 0.028) than the baseline policy (about 0.024). This is consistent with the combined data containing more varied cup positions, lighting and wording, which is harder to fit. The loss is measured on training data only, so it says nothing about generalization or task success. A lower loss for the baseline policy does not mean it is the better policy; this is decided by the rollouts.
