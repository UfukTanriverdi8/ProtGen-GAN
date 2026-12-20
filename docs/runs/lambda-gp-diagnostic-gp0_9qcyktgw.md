# lambda-gp-diagnostic-gp0 (9qcyktgw)

**Date:** 2026-08-21
**Script:** 10p_train.py
**wandb:** https://wandb.ai/ufuktanriverdi1-hacettepe-university/protgen-gan/runs/9qcyktgw

Arm lambda_gp=0 (SLURM array task 1) of `slurms/investigations/lambda_gp_diagnostic.sh`, seeded mode, MN5. Tags: `lambda-gp-diagnostic`, `seeded`. State: finished, 4305 steps (8 epochs of 538 steps), runtime 16014 s. The wandb `created_at` field (2026-12-20) is the sync time; the run's own `_timestamp` corresponds to 2026-08-21.

## Config

Read from the wandb run config (query_wandb_tool). It matched the SLURM script, so no backfill was needed.

| Param | Value |
|---|---|
| n_critic | 4 |
| lr_gen | 5e-6 |
| lr_critic | 5e-5 |
| lambda_kl | 0.05 |
| lambda_gp | 0 |
| temperature | 1.0 |
| n_epochs | 8 |
| max_train_seqs | not present in wandb config |

Other config fields: batch_size 8, eval_batch_size 4, num_eval_sequences 30, holdout_size 200, holdout_eval_fakes false, loss_log_every 25, seed 89, wd_critic 0.01, wd_gen 0.01.

## Final-epoch metrics

Last logged value per metric. Epoch-end eval values are at step 4304 (tag `end`).

| Metric | Value |
|---|---|
| kl_loss | 0.1243 (step 4302) |
| gen_grad_norm | 1.199 (step 4303) |
| gen_max_prob | not logged |
| gen_entropy | not logged |
| unique_ratio | 1.0 |
| plddt (logged as `plddt_score`) | 0.7671 |
| scAccuracy | 0.4169 |
| progres | 0.9126 |
| pairwise_tm | 0.8151 |
| generator_loss | 0.0736 |
| critic_loss_epoch_avg | -2.13e-7 |
| critic_loss_step | -4.79e-7 (step 4279) |
| train_real_score_mean / std | -0.08742 / 2.17e-5 |
| train_fake_score_mean / std | -0.08742 / 2.22e-5 |
| holdout_real_score_mean / std | -0.08658 / 1.64e-5 (step 4305) |
| holdout_fake_score_std | not logged (holdout_eval_fakes false) |

## Per-epoch trend

Epoch-end evaluation points: step 3 (first logged point, before training updates), then steps 538, 1076, 1614, 2152, 2690, 3228, 3766, 4304 (end of epochs 1-8). These eval metrics are complete (9 logged points each).

- plddt: 0.739 → 0.744 → 0.758 → 0.746 → 0.740 → 0.739 → 0.730 → 0.723 → 0.767
- scAccuracy: 0.400 → 0.391 → 0.387 → 0.391 → 0.385 → 0.383 → 0.371 → 0.396 → 0.417
- progres: 0.913 → 0.896 → 0.919 → 0.921 → 0.914 → 0.888 → 0.911 → 0.919 → 0.913
- pairwise_tm: 0.790 → 0.764 → 0.782 → 0.781 → 0.764 → 0.737 → 0.710 → 0.774 → 0.815
- unique_ratio: 1.0 at all 9 points
- generator_loss: -0.0141 → 0.0077 → 0.1141 → 0.0903 → 0.2333 → 0.1368 → 0.0519 → 0.0740 → 0.0736
- critic_loss_epoch_avg: 1.13e-3 → -3.25e-3 → -3.12e-4 → -2.39e-5 → -3.08e-7 → -2.25e-5 → 1.27e-7 → 7.30e-6 → -2.13e-7
- holdout_real_score_mean (17 points, every ~270 steps, steps 4 to 4305): 0.0146 → -0.0059 → -0.0206 → -0.159 → -0.0874 → -0.0869 → -0.219 → -0.229 → -0.229 → -0.0422 → -0.0444 → -0.0481 → -0.0501 → -0.0453 → -0.0766 → -0.0672 → -0.0866
- holdout_real_score_std (same 17 points): 1.34e-3 → 1.15e-2 → 3.55e-2 → 2.9e-4 → 1.2e-5 → 9.4e-6 → 1.1e-5 → 9.0e-6 → 1.1e-5 → 1.4e-5 → 1.3e-5 → 1.2e-5 → 1.1e-5 → 1.4e-5 → 7.8e-6 → 1.2e-5 → 1.6e-5
- train_real_score_std (88 points, every ~51 steps): rises 1.7e-3 (step 0) → 2.9e-2 (step 513) → 5.2e-2 (step 540) → 2.3e-2 (step 591) → 2.5e-5 (step 642); from step 642 through step 4279 it stays between 5e-6 and 1.7e-3 (typically 1e-5 to 7e-5)
- train_fake_score_std: same shape; 1.4e-3 (step 0) → 2.3e-2 (step 513) → 3.8e-2 (step 540) → 2.2e-2 (step 591) → 2.6e-5 (step 642); between 6e-6 and 1.5e-3 afterwards
- train_real_score_mean and train_fake_score_mean: both slide from about +0.014 (step 0) to about -0.016/-0.027 (step 513), read +0.085/+0.075 at step 591, then move together as a single constant level that changes in steps (see anomaly timeline). Plateau levels: -0.162 (steps 642-898), -0.067 to -0.088 (949-1589), -0.221 to -0.237 (1616-2358), -0.042 to -0.055 (2409-3383), -0.040 to -0.046 (3434-3537), -0.113 to -0.127 (3588-3690), -0.065 to -0.077 (3741-4228), -0.0874 (4279)
- gen_grad_norm: exactly 0 on every sampled point from step 2 to step 537 (epoch 1 frozen), then roughly 0.3 to 1.6 per sampled point through epochs 2-8 (excursions listed below). Approximate per-epoch ranges of sampled points: epoch 2 0.33-9.97, epoch 3 0.26-2.85, epoch 4 0.38-1.45, epoch 5 0.36-1.45, epoch 6 0.43-3.83, epoch 7 0.48-1.59, epoch 8 0.41-2.15
- kl_loss: roughly 0.0015-0.023 in epoch 1 (typical 0.003-0.008); roughly 0.016-0.17 in epoch 2 (typical 0.03-0.08); roughly 0.016-0.21 in epochs 3-5 (typical 0.05-0.12); max sampled value 0.346 (step 3216) and 0.372 (step 3439) in epochs 6-7; epoch 8 roughly 0.034-0.19. Final 0.124.

Not logged in this run: gen_max_prob, gen_entropy, holdout_fake_score_std.

## Anomaly timeline

Coverage note. The history tool caps responses at 500 rows. `critic_loss_step`, `train_*_score_*`, `holdout_*`, and all epoch-end eval metrics were retrieved complete (88, 88, 17, and 9 points). `kl_loss` and `gen_grad_norm` log far more often (every generator batch, roughly 2000+ points each) and were retrieved as a single 500-row min/max-bucketed sample covering steps 1-4302 and 2-4303, so intermediate points between sampled steps were not inspected and "sustained for 2 points" for these two metrics is judged on consecutive sampled points only. Min/max bucketing keeps in-bucket extremes, so large peaks are retained in the sample. No NaN or Infinity values were reported for any metric (non_finite_counts empty on every call). Nothing diverged or exploded.

- gen_grad_norm, departure from exact zero at the end of the epoch 1 freeze. Band: exactly 0 on all sampled points steps 2-537. Onset step 548 (9.97, the first sampled nonzero value, 10 steps after the epoch 1 boundary at step 538). Peak 9.97 at step 548 in the sample. Following sampled points: 1.59 (556), 1.72 (558), 1.55 (562), 1.40 (564), 1.12 (566), then 0.63 (576), 0.74 (582), 0.51 (584). Resolved to the 0.3-1.5 range by about step 576.
- kl_loss, level shift after unfreeze. Band during epoch 1: about 0.0015-0.013 (isolated 0.0229 at step 397, single point). Onset step 547 (0.0199), 555 (0.0606), 557 (0.0717), then 0.029-0.037 over steps 561-583. Not resolved: the series never returns to the epoch 1 band. It stays at about 0.02-0.08 through step 1000 and about 0.03-0.2 afterwards, with the final value 0.124 at step 4302. Isolated single-point excursions to 0.346 (step 3216, neighbors 0.067 and 0.085) and 0.372 (step 3439, neighbors 0.129 and 0.106) did not persist across consecutive sampled points. A gen_grad_norm of 3.83 at step 3217 coincides with the first of these.
- Critic train score std rises in epoch 1, then collapses. Band at step 0: train_real_score_std 1.7e-3, train_fake_score_std 1.4e-3. Both rise nearly monotonically over steps 0-513 (real 0.029, fake 0.023), peak at step 540 (real 0.0517, fake 0.0378), 0.0226/0.0224 at step 591, then drop by three orders of magnitude to 2.5e-5/2.6e-5 at step 642. The drop occurred between logged steps 591 and 642 (no logged points between them). Unresolved as of the final logged step: values stay between about 5e-6 and 1.7e-3 until step 4279 (2.2e-5). Holdout real score std shows the same pattern: 0.0355 at step 539, 2.9e-4 at step 810, 1.2e-5 at step 1077, 1.6e-5 at step 4305.
- Critic real and fake score means converge to the same constant. At step 642 train_real_score_mean = -0.162112 and train_fake_score_mean = -0.162113 (difference 6.6e-7); the two stay within about 1e-5 of each other at every logged point from step 642 to step 4279. Before the drop they read +0.085 (real) and +0.075 (fake) at step 591. Holdout real score mean matches the train means at the same levels (for example -0.159 at step 810, -0.229 at step 2153, -0.0866 at step 4305).
- Critic score level shifts (both means move together, std stays ~1e-5 to 1e-3). Unresolved level changes at: step 949 (-0.171 at 898 → -0.067 at 949, drifting to -0.0876 by 1051; train std rises to 9.8e-4 at 949); step 1616 (-0.083 at 1589 → -0.221 at 1616, the first logged point of epoch 3; std 4.2e-4 at 1589 and 1.15e-3 at 1616); step 2409 (-0.218 at 2358 → -0.043 at 2409, after std 1.7e-3 at 2307 and 2.7e-4 at 2358); step 3434 (-0.055 at 3383 → -0.040 at 3434); step 3588 (-0.046 at 3537 → -0.113 at 3588, std 5.8e-4, then -0.127 at 3639 and -0.113 at 3690); step 3741 (-0.077); step 4279 (-0.068 at 4228 → -0.087). Each new level held until the next shift; none returned to the pre-shift level.
- critic_loss_step, epoch 1 band then collapse to near zero. Band over steps 0-513: -0.0002 to -0.0102 with a trend toward more negative values; peak magnitude -0.0130 at step 540 (-0.0105 at step 591). At step 642 it is -6.7e-7. Through step 744 it stays within about 2e-6 of zero; steps 795-1051 are elevated to 1e-5 to 3.7e-5 (six consecutive points; 3.7e-5 at step 795, 3.6e-5 at step 898); resolved to within about 7e-6 of zero by step 1129 (2.8e-7). After that the series stays within about 1e-5 of zero (final -4.8e-7 at step 4279), with single-point excursions -2.07e-4 (step 2307) and +7.4e-5 (step 1589) that did not persist across consecutive logged points.
- critic_loss_epoch_avg: -3.25e-3 for epoch 1, -3.12e-4 for epoch 2, -2.4e-5 for epoch 3, and between -2.3e-5 and +7.3e-6 for epochs 4-8; final -2.13e-7.

No other metric (pairwise_tm, plddt, scAccuracy, progres, unique_ratio, generator_loss) was logged densely enough for the anomaly scan; they have only 9 logged points each (see per-epoch trend).

## Verdict

The run completed all 8 epochs (4305 steps) with lambda_gp=0 and produced no NaN or Infinity values and no divergence in any logged metric. gen_grad_norm was exactly 0 through step 537 (epoch 1 freeze) and 0.3 to about 1.6 per sampled point afterwards, with isolated excursions to 9.97 (step 548), 3.83 (step 3217) and 2.89 (step 772). kl_loss moved from about 0.003-0.008 in epoch 1 to about 0.03-0.2 after the unfreeze and ended at 0.124. The critic's score std fell from 0.0517 (step 540) to 2.5e-5 (step 642) and stayed between about 5e-6 and 1.7e-3 until the end, real and fake train score means were equal to within about 1e-5 from step 642 onward, and critic_loss_step stayed within about 1e-5 of zero from step 1129 onward (final critic_loss_epoch_avg -2.1e-7). The shared score level moved in discrete jumps between about -0.04 and -0.23 over the run. Eval metrics ended at plddt 0.767, scAccuracy 0.417, progres 0.913, pairwise_tm 0.815 and unique_ratio 1.0, against epoch-end values at baseline of 0.739, 0.400, 0.913, 0.790 and 1.0; plddt ranged 0.723-0.767 and pairwise_tm 0.710-0.815 across the nine points. gen_max_prob and gen_entropy were not logged, so the confidence-inflation diagnostic could not be evaluated for this run. kl_loss and gen_grad_norm were read from a 500-row bucketed sample rather than every logged point.
