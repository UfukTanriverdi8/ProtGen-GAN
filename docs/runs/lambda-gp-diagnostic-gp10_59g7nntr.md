# lambda-gp-diagnostic-gp10 (59g7nntr)

**Date:** 2026-08-21
**Script:** 10p_train.py
**wandb:** https://wandb.ai/ufuktanriverdi1-hacettepe-university/protgen-gan/runs/59g7nntr

SLURM array task 4 of `slurms/investigations/lambda_gp_diagnostic.sh` (MN5, seeded mode, tags `lambda-gp-diagnostic`, `seeded`). Investigation context: `docs/investigations/critic-saturation-diagnostic-2026-08.md`. wandb state `finished`, runtime 15818 s, last global step 4305. The wandb `created_at` field reads 2026-12-20 because it reflects the offline sync; the run's last logged `_timestamp` falls on 2026-08-21.

## Config

Read from wandb run config via `query_wandb_tool` (populated; it matches the values in the SLURM script). `get_run_history_tool` did not surface config in these calls.

| Param | Value |
|---|---|
| n_critic | 4 |
| lambda_gp | 10 |
| lr_gen | 5e-6 |
| lr_critic | 5e-5 |
| lambda_kl | 0.05 |
| temperature | 1.0 |
| n_epochs | 8 |
| max_train_seqs | not present in wandb config (flag not passed in the SLURM script; default applies) |

Other config values: batch_size 8, eval_batch_size 4, num_eval_sequences 30, holdout_size 200, holdout_eval_fakes false, loss_log_every 25, seed 89, wd_gen 0.01, wd_critic 0.01.

## Final-epoch metrics

Last logged value per metric (epoch 8, `tag: end`).

| Metric | Value |
|---|---|
| kl_loss | 0.1114 (step 4302) |
| gen_grad_norm | 1.1036 (step 4303) |
| gen_max_prob | not logged in this run |
| gen_entropy | not logged in this run |
| unique_ratio | 1.0 |
| plddt (`plddt_score`) | 0.7652 |
| scAccuracy | 0.4114 |
| progres | 0.9162 |
| pairwise_tm | 0.8113 |
| critic_loss_epoch_avg | 9.99984 |
| critic_loss_step | 9.99988 (step 4279) |
| generator_loss | 0.00389 |
| train_real_score_std | 1.745e-05 (step 4279) |
| train_fake_score_std | 1.819e-05 (step 4279) |
| train_real_score_mean / train_fake_score_mean | -0.004652 / -0.004653 |
| holdout_real_score_std | 7.118e-06 (step 4305) |
| holdout_real_score_mean | -0.005976 (step 4305) |
| holdout_fake_score_std | not logged (config `holdout_eval_fakes` is false) |

## Per-epoch trend

Data coverage. `critic_loss_step`, `train_*_score_std` (88 points each), `holdout_*` (17 points), and all eval metrics (9 points) were pulled exactly, with every logged row returned. `kl_loss` and `gen_grad_norm` have 2096 logged rows each, and the tool returns at most 500 rows per call. The full-range pull of those two is therefore a bucketed sample (about 24% of rows). Steps 530-640 and 820-990 were pulled as exact windows for both metrics. The ranges quoted below for those two metrics outside those windows are approximate and come from sampled rows.

The nine eval-metric points sit at steps 3, 538, 1076, 1614, 2152, 2690, 3228, 3766 and 4304, which is spacing of 538 steps per epoch. I read step 3 as the pre-training baseline and the next eight as the ends of epochs 1-8. `gen_grad_norm` is exactly 0 through step 537, which fits epoch 1 running with the generator frozen.

Eval metrics (30 eval sequences each, baseline then epochs 1-8):
- plddt_score: 0.739 → 0.744 → 0.751 → 0.752 → 0.732 → 0.772 → 0.751 → 0.756 → 0.765
- scAccuracy: 0.400 → 0.391 → 0.389 → 0.397 → 0.389 → 0.398 → 0.370 → 0.397 → 0.411
- progres: 0.913 → 0.896 → 0.918 → 0.919 → 0.914 → 0.888 → 0.910 → 0.914 → 0.916
- pairwise_tm: 0.790 → 0.764 → 0.765 → 0.764 → 0.749 → 0.769 → 0.713 → 0.802 → 0.811
- unique_ratio: 1.0 at all nine points

Loss metrics (same nine points):
- critic_loss_epoch_avg: 9.939 → 9.943 → 19.169 → 9.99998 → 9.99996 → 9.99996 → 9.99994 → 9.99993 → 9.99984
- generator_loss: -0.0150 → -0.0772 → -0.0169 → -0.0062 → -0.0055 → -0.0050 → -0.0047 → -0.0035 → +0.0039

critic_loss_step (88 logged points, roughly every 51 steps): between 8.88 and 9.94 through step 540 (last pre-switch value 9.12 at step 540), then 9.99996 at step 591 and between 9.9996 and 9.99999 at every logged point from 591 to 4279.

train_real_score_std at the logged point nearest each epoch end (steps 540, 1078, 1616, 2154, 2692, 3230, 3768, 4279): 0.0457 → 2.64e-6 → 1.75e-6 → 4.00e-6 → 2.28e-6 → 2.28e-6 → 6.79e-6 → 1.75e-5. The step 0 value is 0.00192 and it climbs steadily to 0.0457 by step 540.

train_fake_score_std at the same steps: 0.0474 → 1.80e-6 → 1.19e-6 → 3.85e-6 → 2.32e-6 → 2.81e-6 → 8.64e-6 → 1.82e-5. The step 0 value is 0.00142.

holdout_real_score_std (17 points, baseline, mid and end per epoch; step 4 baseline then steps 272, 539, 810, 1077, 1348, 1615, 1886, 2153, 2424, 2691, 2962, 3229, 3500, 3767, 4038, 4305): 0.00161 → 0.0186 → 0.0258 → 2.83e-6 → 2.02e-6 → 2.81e-6 → 1.90e-6 → 2.63e-6 → 3.82e-6 → 1.90e-6 → 2.51e-6 → 2.82e-6 → 2.47e-6 → 3.10e-6 → 3.76e-6 → 3.84e-6 → 7.12e-6.

holdout_real_score_mean (same 17 points): 0.0156 → 0.0807 → 0.1040 → 0.00920 → 0.00971 → 0.00972 → 0.00973 → 0.00973 → 0.00972 → 0.00970 → 0.00966 → 0.00958 → 0.00932 → 0.00874 → 0.00696 → 0.00170 → -0.00598.

kl_loss (approximate, sampled): about 0.002-0.011 in epoch 1; about 0.03-0.08 typical in epoch 2 after the step ~545 rise; about 0.05-0.09 in epoch 3; about 0.05-0.11 in epoch 4; about 0.07-0.12 in epochs 5-7; about 0.08-0.14 in epoch 8.

gen_grad_norm (approximate, sampled): exactly 0 through step 537; 2-10 over steps 542-576; then about 0.3-1.3 typical for the rest of epoch 2 and for epoch 3; about 0.5-1.2 in epochs 4-8, with the upper end of that band more often visited in later epochs. Sampled maximum after step 1000 is 1.79 (step 2528).

## Anomaly timeline

Built from the raw logged series. For `kl_loss` and `gen_grad_norm` the scan used the exact windows (530-640, 820-990) plus the sampled full-range pull; sustained events are only confirmed where both neighbouring points are in hand. Isolated high points in the sampled series outside the exact windows could not be checked for a second consecutive elevated point and are listed at the end.

- gen_grad_norm, unfreeze onset: held exactly 0 for every logged point through step 537. Step 542 is 2.53, and values stay at 1.9-10 over steps 542-574 (peak 9.97 at step 556, 9.87 at step 558, 8.16 at step 548). Step 576 is 1.97, step 578 is 0.77. Resolved to the 0.3-1.3 band by step 578.
- kl_loss, unfreeze rise: the epoch-1 band was about 0.002-0.011 (step 530 is 0.0115). Values rise from 0.0072 (step 543) to 0.0162 (step 545), 0.0215 (step 547), 0.0449 (step 551), 0.0587 (step 555), and reach 0.1008 at step 559 (peak within this onset window). From step 560 to 640 it stays at about 0.02-0.08. It does not return to the epoch-1 band. It is still elevated at the final logged step (0.1114 at step 4302), and the sampled series drifts upward from about 0.05 (epoch 2-3) to about 0.1 (epochs 5-8).
- gen_grad_norm, short spike at steps 836-838: the band over the preceding points was about 0.3-1.3. Step 832 is 3.18, step 834 is 0.68, step 836 is 4.34, step 838 is 14.76 (peak, and the largest value in the run), step 840 is 0.43. Resolved by step 840.
- kl_loss, matching short spike at steps 835-837: the band over the preceding points was about 0.02-0.09. Step 835 is 0.290, step 837 is 0.693 (peak, and the largest value in the run), step 839 is 0.0265. Resolved by step 839.
- critic_loss_step, switch to a pinned value: values were 8.88-9.94 through step 540 (9.12 at step 540). The first logged point after that is step 591 at 9.99996, and every logged point through step 4279 lies between 9.9996 and 9.99999. Onset is between steps 540 and 591 (logging interval is about 51 steps, so the exact step is not resolvable). It is still at about 10.0 at the final logged step (9.99988).
- critic_loss_epoch_avg, single-epoch excursion: 9.939 and 9.943 at steps 3 and 538, then 19.169 at step 1076 (the only epoch with a value off 10.0), then 9.99998 at step 1614. Peak is the step 1076 value and it is resolved at step 1614. The logged `critic_loss_step` points inside that epoch (steps 591 through 1051, and 1078) all read about 9.99998, so the within-epoch source of the 19.17 average is not visible in the logged per-step series.
- train_real_score_std and train_fake_score_std, collapse: both were rising through epoch 1 (real 0.0019 at step 0 to 0.0457 at step 540; fake 0.0014 to 0.0474). At step 591 they read 2.16e-4 (real) and 2.16e-4 (fake), and by step 642 they read 2.67e-6 (real) and 3.16e-6 (fake). They stay at about 1e-6 to 4e-6 through step 3434. holdout_real_score_std shows the same collapse between its points at step 539 (0.0258) and step 810 (2.83e-6).
- train_real_score_std and train_fake_score_std, mid-epoch-2 bump: from the 2-3e-6 band, values reach 4.7e-6 (real) and 4.4e-6 (fake) at step 795, peak at step 847 (1.49e-5 real, 1.66e-5 fake), 1.2e-5 and 1.3e-5 at step 898, 7.4e-6 and 5.3e-6 at step 949, and are back at 2.7e-6 and 2.4e-6 by step 1000. Resolved by step 1000.
- train_real_score_std and train_fake_score_std, late rise: from the 2-4e-6 band, values reach 5.4e-6 and 4.8e-6 at step 3485, 1.05e-5 and 1.27e-5 at step 3870, 1.86e-5 and 1.76e-5 at step 4075, and peak at step 4228 (3.68e-5 real, 3.54e-5 fake). At the last logged point (step 4279) they read 1.75e-5 and 1.82e-5. Still elevated relative to the 2-4e-6 band at the final logged step.
- holdout_real_score_mean, late decline: it held 0.0092-0.0097 from step 810 through step 2962, then fell: 0.00932 (step 3229), 0.00874 (step 3500), 0.00696 (step 3767), 0.00170 (step 4038), -0.00598 (step 4305). It crosses zero and is still declining at the final logged step. holdout_real_score_std rises over the same stretch from about 3e-6 to 7.12e-6 at step 4305.

Isolated high points in the sampled `kl_loss` series that could not be tested for a second consecutive point: 0.172 (step 2032), 0.171 (step 2527), 0.186 (step 3000), 0.264 (step 3140), 0.193 (step 3326), 0.197 (step 3737), 0.218 (step 3881). Isolated single-point highs in the exact windows (not sustained): kl_loss 0.277 at step 848, 0.183 at step 892, 0.186 at step 972; gen_grad_norm 1.91 at step 849, 2.22 at step 893, 1.91 at step 932, 3.86 at step 973.

The nine eval-metric points (plddt, scAccuracy, progres, pairwise_tm, unique_ratio) are fewer than the 10-point baseline the scan requires, so no anomaly call was made on them. Their movements are in the trend lines above. No NaN or infinite values were reported by any pull (`non_finite_counts` empty).

## Verdict

The run completed all 8 epochs. In the logged series `critic_loss_step` sits at 8.88-9.94 through step 540, then reads 9.9996-9.99999 at every logged point from step 591 to the end (final epoch average 9.99984), and the train and holdout score std values fall from about 0.02-0.05 to the 1e-6 range between steps 540 and 810. After the unfreeze at about step 540, `gen_grad_norm` rose from 0 to as high as 9.97 and settled to about 0.3-1.3, `kl_loss` rose from about 0.004 to about 0.05 and then about 0.1, and a short joint spike hit `gen_grad_norm` (14.76) and `kl_loss` (0.693) at steps 836-838 and resolved within two points. Eval metrics moved little across the nine points: plddt 0.739 → 0.765, scAccuracy 0.400 → 0.411, progres 0.913 → 0.916, unique_ratio 1.0 throughout, pairwise_tm 0.790 → 0.811. `gen_max_prob` and `gen_entropy` were not logged, so the confidence-inflation pattern from `docs/GENERATOR_GRADIENT_FIX.md` cannot be assessed for this run from those two metrics. Late in the run (steps 3485-4305) train score std values rose from about 2e-6 to 1.8e-5, with a peak of 3.7e-5 at step 4228, and `holdout_real_score_mean` fell from 0.0097 to -0.0060, both still moving at the last logged point.
