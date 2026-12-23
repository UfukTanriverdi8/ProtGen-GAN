# Critic Backbone Grid

- Run date: 2026-12-23, on MN5 (job 50439639). Report written 2026-12-23.
- Question: Which training configuration keeps the critic backbone alive, and does a live critic learn to separate real from fake sequences?
- Status: Answered for 9 configurations with 3 seeds each. The backbone survives only when it trains at a learning rate of 1e-6 or lower. Those critics barely change and do not learn. No configuration gave a critic that is alive and separates real from fake.

## Short answer

The learning rate decides how fast the critic backbone collapses. At 2e-4 the score std collapses after 25 to 50 batches. At 5e-5 it takes 50 to 125 batches. At 1e-5 it takes 100 to 290 batches. At 1e-6 and 1e-7 the backbone stays alive for the whole run. Warmup, training only the top layers, and gradient clipping do not reliably prevent the collapse. Only 10 of 27 runs ended with a living backbone, and 9 of those 10 had a backbone rate of 1e-6 or lower.

The living critics do not learn. Nine of the ten moved their weights by 0.1% or less. On new seeded fakes, the ten critics scored the real sequence higher in 42% to 59% of pairs, which is near chance. A linear classifier on the frozen starting features reaches an AUC of 0.60 to 0.64 on the same kind of fakes. In this grid, the critics that moved enough to learn broke their backbone, and the critics that kept it alive did not learn.

## Background

The two earlier reports found that the critic collapses when its ProtBERT starts to train (`docs/investigations/unfreeze-diagnostic-2026-12.md`). They also found that the collapsed backbone gives every token the same vector (`docs/investigations/critic-collapse-inspection-2026-12.md`). This grid tests whether any training setting keeps the backbone alive.

The critic loss rewards a higher score for real sequences. So a working critic scores a real sequence above a fake one in more than 50% of pairs. This report calls that share "real scored above fake".

## Design

One SLURM array job on MN5 ran 9 configurations with 3 seeds each (89, 90, 91), so 27 runs. The script is `slurms/investigations/critic_backbone_grid.sh`. All 27 runs finished with exit code 0, and no log shows an error. The runs started about 20 minutes after submission.

Every run uses the critic-only setup of the unfreeze diagnostic. The generator never trains, so only the critic changes. Epoch 1 trains only the critic head. The critic backbone starts to train at the start of epoch 2, except in the `nofreeze` configuration. The head keeps the learning rate 5e-5 in all configurations. Each run trains 4 epochs of 263 batches. One batch has 4 critic optimizer steps. Other settings match the unfreeze diagnostic: `lambda_gp` 5, `lambda_kl` 0.05, batch size 8, 30 evaluation sequences, holdout 200.

The reference is the `critic-only` arm of the unfreeze diagnostic (same seeds, learning rate 5e-5). The new code with default flags gives bit-identical head weights to the old code after one epoch, so the old runs are a valid reference. This report reads only their first 4 epochs.

Measures used below:
- Batches to collapse. The number of batches from the unfreeze of the backbone to the first logged row with a train real score std below 0.001. Logged rows are 25 batches apart.
- Token spread. How different the residue tokens inside one sequence are at a given layer. A value of 0 means all tokens share one vector. The starting model has 0.81 at layer 30.
- Attention evenness. A value of 1.0 means every token gets the same attention weight. The starting model has 0.34 at layer 25.
- Real scored above fake. The share of real-fake pairs in which the real sequence gets the higher score. The probe set has 100 real, 100 seeded fake and 100 blind fake sequences from the starting generator. Because the generator never trains in this grid, the seeded fakes match the fakes seen in training. With 100 sequences per group, one value has a standard error of about 0.04.

At the end of each run, the script `investigations/critic_collapse/inspect_critic_checkpoints.py` inspected the final critic on MN5. The token spread, the attention evenness and the weight change come from that inspection.

## Results by configuration

| Arm | What changes | Batches to collapse by score std (seeds 89, 90, 91) | Token spread at layer 30 (seeds 89, 90, 91) | Real scored above seeded fake (seeds 89, 90, 91) |
|---|---|---|---|---|
| old-critic-only | reference: 5e-5, no other change (unfreeze diagnostic, first 4 epochs) | 50, 125, 125 | not measured | not measured |
| bb1e-6 | backbone learning rate 1e-6 | never, never, never | 0.81, 0.81, 0.82 | 0.42, 0.56, 0.42 |
| bb1e-7 | backbone learning rate 1e-7 | never, never, never | 0.82, 0.82, 0.82 | 0.44, 0.55, 0.42 |
| warmup1000 | 5e-5 with a linear warmup over 1000 critic steps | 338, never, 100 | 0.00, 0.61, 0.00 | 0.47, 0.59, 0.47 |
| bb2e-4 | backbone learning rate 2e-4 | 25, 25, 50 | 0.00, 0.00, 0.00 | 0.46, 0.51, 0.51 |
| top4 | only the top 4 layers train | 576, 338, 100 | 0.25, 0.00, 0.00 | 0.51, 0.52, 0.45 |
| top8 | only the top 8 layers train | 175, 75, 25 | 0.02, 0.00, 0.00 | 0.52, 0.52, 0.47 |
| clip1 | gradient clipping at 1.0 | never, never, never | 0.00, 0.00, 0.00 | 0.57, 0.57, 0.50 |
| gentle | 1e-6, warmup over 1000 steps, clipping at 1.0 | never, never, never | 0.83, 0.81, 0.76 | 0.44, 0.58, 0.45 |
| nofreeze | backbone trains from the first epoch | 225, 313, 363 | 0.00, 0.00, 0.00 | 0.50, 0.50, 0.53 |

The numbers for the old reference runs come from W&B. The inspection ran only for the new runs. A full row for each of the 27 runs is at the end of this report.

## Findings

### The learning rate sets how fast the backbone collapses

The collapse time falls as the learning rate rises.

| Backbone learning rate | Batches to collapse (3 seeds) | Source |
|---|---|---|
| 2e-4 | 25, 25, 50 | `bb2e-4` |
| 5e-5 | 50, 125, 125 | old `critic-only` |
| 1e-5 | 125, 288, 100 | `lowlr` arm of the unfreeze diagnostic (all critic parameters at 1e-5) |
| 1e-6 | never | `bb1e-6` |
| 1e-7 | never | `bb1e-7` |

The `nofreeze` configuration trains the backbone at 1e-5 in epoch 1 and at 5e-5 from epoch 2. Seed 89 collapsed after 225 batches, inside epoch 1. Seeds 90 and 91 collapsed after 313 and 363 batches, which is 50 and 100 batches after the rate rose to 5e-5. The threshold lies between 1e-6 and 1e-5. We did not test rates in between.

### Warmup, top layers and clipping do not prevent the collapse

- Warmup over 1000 steps with a final rate of 5e-5 saved one of three runs (seed 90). The other two collapsed after 338 and 100 batches. The survivor moved its weights by 0.8%. The two that collapsed moved theirs by 0.9% and 0.4%.
- Training only the top layers delayed the collapse in three of six runs. These were `top4` with 576 and 338 batches and `top8` with 175 batches, against 50 to 125 in the reference. The trained layers still collapsed. The token spread at layer 30 is 0.02 or lower in five of the six runs and 0.25 in the other. The lower layers stay healthy because they never train.
- Clipping the critic gradient at norm 1.0 did not help. In epoch 2 the pre-clip gradient norms of `clip1` are 293 to 3195, so every step is clipped. The optimizer (Adam) rescales gradients, so clipping to a fixed norm likely changes little. We did not test this reason.

### The score std rule misses one failure

The `clip1` runs never pass the rule that a collapse means a score std below 0.001. Their score std in epoch 4 is 0.11 to 0.31. The inspection shows that their backbone has collapsed anyway. The token spread is 0.00 from layer 17 on and the attention evenness is 1.0. A small amount of variation still reaches the CLS vector (0.001 to 0.11 at layer 30). The score std alone cannot show this failure. The inspection can.

### Critics with a living backbone do not learn

Ten runs ended with a living backbone, which means a token spread above 0.5 at layer 30. These are all six `bb1e-6` and `bb1e-7` runs, all three `gentle` runs, and `warmup1000` seed 90. The nine runs with a backbone rate of 1e-6 or lower moved their weights by at most 0.1%. Across the ten runs, real was scored above seeded fake in 42% to 59% of pairs, with a mean of 49%.

Seed 90 is slightly above chance in all four living configurations (56%, 55%, 58% and 59%). The other six living runs of the `bb1e-6`, `bb1e-7` and `gentle` configurations are below 50% (42% to 45%). In the three configurations without warmup, seed 90 also has a larger training gap in epoch 4 (0.05 to 0.39). This is one seed with a small effect, within about two standard errors of chance.

The frozen starting features do better than these critics. A linear classifier on them separates real from seeded fakes with an AUC of 0.60 to 0.64 (pooling test in the previous report). The critic head, trained with the Wasserstein loss, did not reach that level in any run.

### The gradient is large when the backbone trains

In epoch 1, with the backbone frozen, the critic gradient norm is 1.7 to 1.8. In epoch 2, the living critics have gradient norms of 439 to 5387, even at a backbone rate of 1e-7. The median over the collapsed runs is 0.1 in epoch 4. The `gentle` critics have large scores (std 0.7 to 1.2 in epoch 4). The scores do not relate to real or fake (real above seeded fake: 44%, 58%, 45%). We did not test why.

## What this report does not show

- Each configuration has 3 seeds and 4 epochs. We do not know whether a living critic learns in later epochs, or whether rates of 1e-6 and 1e-7 learn given far longer.
- Rates between 1e-6 and 1e-5 are untested. This is where the threshold lies.
- The probe has 100 sequences per group, so the "real scored above fake" values have a standard error of about 0.04.
- The inspection covers only the final checkpoint. We do not know how the backbone collapsed over time in each run.
- The probe fakes come from the starting generator. In this grid the generator never trains, so seeded fakes match the training fakes. The blind fakes do not match them.
- The `nofreeze` configuration mixes two rates (1e-5 and 5e-5).

## Next steps

These ideas are untested.

- Test backbone rates between 1e-6 and 1e-5, for example 2e-6, 3e-6 and 5e-6. Train for more epochs. This shows whether a critic can learn in that range without collapsing.
- Keep the backbone frozen and improve the head. A linear head on the mean of the residue vectors, trained with the Wasserstein loss, can be tested on cached features in minutes. The target is the 0.60 to 0.64 that a linear classifier reaches.
- Let the backbone learn through small adapters (low-rank updates, called LoRA) and keep the original weights fixed.

## Files

- `investigations/critic_backbone_grid/analyze_critic_grid.py` builds the tables. Its output is in `investigations/critic_backbone_grid/results/runs.csv`.
- The 27 inspection results (JSON and log) are in `investigations/critic_backbone_grid/results/inspection/`.
- All 27 runs are in W&B (project `protgen-gan`, tag `critic-backbone-grid`).

## All runs

One row for each run. The task number is the MN5 array task. The last three rows are the old reference runs. Largest weight change is the largest relative change of any block, from the starting weights.

| Task | Arm | Seed | W&B run | Batches to collapse | Score std, epoch 4 | Token spread, layer 17 | Token spread, layer 30 | Attention evenness, layer 25 | Real above seeded fake | Real above blind fake | Largest weight change | Critic gradient norm, epoch 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | bb1e-6 | 89 | `h0aisvw0` | never | 0.0201 | 0.93 | 0.81 | 0.33 | 0.42 | 0.31 | 0.05% | 994.3 |
| 10 | bb1e-6 | 90 | `h6xeec2e` | never | 0.2354 | 0.93 | 0.81 | 0.33 | 0.56 | 0.64 | 0.07% | 492.2 |
| 19 | bb1e-6 | 91 | `tzjdcfjt` | never | 0.0412 | 0.93 | 0.82 | 0.36 | 0.42 | 0.35 | 0.06% | 439.3 |
| 2 | bb1e-7 | 89 | `959891ts` | never | 0.0181 | 0.93 | 0.82 | 0.34 | 0.44 | 0.38 | 0.01% | 497.5 |
| 11 | bb1e-7 | 90 | `js9ro1xa` | never | 0.2127 | 0.93 | 0.82 | 0.34 | 0.55 | 0.62 | 0.01% | 1197.0 |
| 20 | bb1e-7 | 91 | `0cwjsxw0` | never | 0.0334 | 0.93 | 0.82 | 0.34 | 0.42 | 0.35 | 0.00% | 608.9 |
| 3 | warmup1000 | 89 | `pnfotx9q` | 338 | 0.0000 | 0.37 | 0.00 | 1.00 | 0.47 | 0.33 | 0.86% | 625.6 |
| 12 | warmup1000 | 90 | `khl79u3s` | never | 0.0227 | 0.93 | 0.61 | 0.35 | 0.59 | 0.62 | 0.75% | 841.8 |
| 21 | warmup1000 | 91 | `9ntbenx9` | 100 | 0.0000 | 0.93 | 0.00 | 1.00 | 0.47 | 0.47 | 0.39% | 0.7 |
| 4 | bb2e-4 | 89 | `yqy7yvgv` | 25 | 0.0000 | 0.00 | 0.00 | 1.00 | 0.46 | 0.49 | 1.46% | 0.0 |
| 13 | bb2e-4 | 90 | `2awm0kk9` | 25 | 0.0000 | 0.00 | 0.00 | 1.00 | 0.51 | 0.52 | 2.00% | 0.0 |
| 22 | bb2e-4 | 91 | `g84a856i` | 50 | 0.0000 | 0.00 | 0.00 | 1.00 | 0.51 | 0.54 | 2.62% | 0.0 |
| 5 | top4 | 89 | `j6ikvjte` | 576 | 0.0009 | 0.93 | 0.25 | 0.34 | 0.51 | 0.59 | 1.35% | 62.0 |
| 14 | top4 | 90 | `xg6bayzb` | 338 | 0.0026 | 0.93 | 0.00 | 0.34 | 0.52 | 0.53 | 1.71% | 3.1 |
| 23 | top4 | 91 | `9triv86m` | 100 | 0.0001 | 0.93 | 0.00 | 0.34 | 0.45 | 0.41 | 1.14% | 0.2 |
| 6 | top8 | 89 | `o8mjis33` | 175 | 0.0009 | 0.93 | 0.02 | 0.28 | 0.52 | 0.46 | 0.85% | 5.1 |
| 15 | top8 | 90 | `j782f4yg` | 75 | 0.0001 | 0.93 | 0.00 | 0.87 | 0.52 | 0.45 | 1.47% | 4.6 |
| 24 | top8 | 91 | `6c6zj8yp` | 25 | 0.0000 | 0.93 | 0.00 | 0.99 | 0.47 | 0.41 | 1.54% | 3.9 |
| 7 | clip1 | 89 | `hkdshetn` | never | 0.3148 | 0.00 | 0.00 | 1.00 | 0.57 | 0.73 | 2.11% | 3194.7 |
| 16 | clip1 | 90 | `ahyixq8t` | never | 0.1100 | 0.00 | 0.00 | 1.00 | 0.57 | 0.74 | 2.08% | 292.9 |
| 25 | clip1 | 91 | `tt1aaiq7` | never | 0.1274 | 0.00 | 0.00 | 1.00 | 0.50 | 0.49 | 2.63% | 633.8 |
| 8 | gentle | 89 | `96iyr15j` | never | 0.6786 | 0.93 | 0.83 | 0.33 | 0.44 | 0.46 | 0.06% | 3616.5 |
| 17 | gentle | 90 | `em5fo7sv` | never | 1.1595 | 0.93 | 0.81 | 0.33 | 0.58 | 0.82 | 0.06% | 2603.5 |
| 26 | gentle | 91 | `jsxzkmkq` | never | 0.8544 | 0.93 | 0.76 | 0.36 | 0.45 | 0.38 | 0.06% | 5387.2 |
| 9 | nofreeze | 89 | `449tpw6y` | 225 | 0.0000 | 0.81 | 0.00 | 1.00 | 0.50 | 0.55 | 0.42% | 0.2 |
| 18 | nofreeze | 90 | `p0l77dce` | 313 | 0.0000 | 0.00 | 0.00 | 1.00 | 0.50 | 0.49 | 1.31% | 0.0 |
| 27 | nofreeze | 91 | `4zifhuqz` | 363 | 0.0000 | 0.00 | 0.00 | 1.00 | 0.53 | 0.57 | 1.38% | 9.4 |
| old | old-critic-only | 89 | `2hlix0rm` | 50 | 0.0000 | - | - | - | - | - | - | - |
| old | old-critic-only | 90 | `2bv72jjl` | 125 | 0.0000 | - | - | - | - | - | - | - |
| old | old-critic-only | 91 | `q7ir4dv4` | 125 | 0.0000 | - | - | - | - | - | - | - |
