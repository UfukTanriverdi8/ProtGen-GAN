# lambda-gp-diagnostic-gp1 (v7y1ms9a)

**Date:** 2026-08-21 (trained on MN5; last logged timestamp falls on this date, run synced to wandb afterwards)
**Script:** 10p_train.py (seeded mode)
**wandb:** https://wandb.ai/ufuktanriverdi1-hacettepe-university/protgen-gan/runs/v7y1ms9a

Context: lambda_gp=1 arm (SLURM array task 3 of `slurms/investigations/lambda_gp_diagnostic.sh`) of the lambda_gp diagnostic described in `docs/investigations/critic-saturation-diagnostic-2026-08.md`. Tags: `lambda-gp-diagnostic`, `seeded`. State: finished, 4306 history rows (steps 0-4305), runtime 15818 s.

## Config

Read from the wandb run config (query_wandb_tool); it contained run-specific keys, so no backfill from the SLURM script was needed. The SLURM script values match.

| Param | Value |
|---|---|
| n_critic | 4 |
| lambda_gp | 1 |
| lambda_kl | 0.05 |
| lr_gen | 5e-6 |
| lr_critic | 5e-5 |
| temperature | 1.0 |
| n_epochs | 8 |
| max_train_seqs | not present in wandb config |

Other config keys: batch_size 8, eval_batch_size 4, num_eval_sequences 30, holdout_size 200, holdout_eval_fakes false, loss_log_every 25, seed 89, wd_gen 0.01, wd_critic 0.01.

## Final-epoch metrics

Last logged value per metric (epoch 8 / "end" tag unless a step is given).

| Metric | Value |
|---|---|
| kl_loss | 0.13397 (step 4302, last per-batch log) |
| gen_grad_norm | 1.0664 (step 4303, last per-batch log) |
| gen_max_prob | not logged in this run |
| gen_entropy | not logged in this run |
| unique_ratio | 1 |
| plddt (key `plddt_score`) | 0.77317 |
| scAccuracy | 0.39630 |
| progres | 0.91380 |
| pairwise_tm | 0.80362 |
| critic_loss_epoch_avg | 0.99998 |
| critic_loss_step | 0.99999 (step 4279, last logged) |
| generator_loss | -0.01501 |
| train_real_score_std / train_fake_score_std | 8.50e-6 / 8.90e-6 (step 4279) |
| holdout_real_score_std | 8.01e-6 (step 4305) |
| holdout_fake_score_std | not logged (holdout_eval_fakes is false) |
| train_real_score_mean / train_fake_score_mean | 0.019594 / 0.019593 (summary) |
| holdout_real_score_mean | 0.019430 (summary) |

## Per-epoch trend

Epoch-level metrics (logged once per epoch plus one earlier point). E0 is the first logged point (step 3, before epoch 1 training completes); E1..E8 are steps 538, 1076, 1614, 2152, 2690, 3228, 3766, 4304. The E0 label is inferred from position.

- plddt: 0.739 → 0.744 → 0.762 → 0.744 → 0.731 → 0.719 → 0.756 → 0.775 → 0.773 (E0-E8)
- scAccuracy: 0.400 → 0.391 → 0.402 → 0.389 → 0.369 → 0.376 → 0.380 → 0.406 → 0.396 (E0-E8)
- progres: 0.913 → 0.896 → 0.920 → 0.917 → 0.914 → 0.870 → 0.908 → 0.907 → 0.914 (E0-E8)
- pairwise_tm: 0.790 → 0.764 → 0.780 → 0.762 → 0.744 → 0.721 → 0.704 → 0.806 → 0.804 (E0-E8)
- unique_ratio: 1 at all 9 points
- critic_loss_epoch_avg: 0.9950 → 0.9888 → 1.1300 → 1.0102 → 0.99990 → 0.99834 → 1.0065 → 0.99999 → 0.99998 (E0-E8)
- generator_loss: -0.0147 → -0.0653 → -0.0201 → -0.0179 → -0.0275 → -0.1417 → -0.1561 → -0.0154 → -0.0150 (E0-E8)

Per-step metrics (values read from the raw series; ranges are read off the logged points, not computed means):

- critic_loss_step (88 points, every ~51 steps): 0.907-0.995 over steps 0-513; 0.9287 at step 540; 0.99993 at step 591; 0.9965-0.99998 over steps 591-2512; 0.9946 → 0.9953 → 0.9705 → 0.9918 → 0.9866 → 1.0079 → 0.9550 at steps 2563, 2614, 2665, 2692, 2743, 2794, 2845; 0.99999 at step 2896; 0.99998-0.999998 over steps 2896-4279.
- train_real_score_std / train_fake_score_std at the first point after each epoch boundary (steps 0, 540, 1078, 1616, 2154, 2692, 3230, 3768, 4279): real 1.8e-3 → 4.0e-2 → 5.2e-5 → 5.2e-5 → 7.5e-5 → 2.8e-3 → 3.9e-6 → 5.1e-6 → 8.5e-6; fake 1.4e-3 → 4.0e-2 → 6.9e-5 → 5.7e-5 → 9.5e-5 → 2.1e-3 → 3.0e-6 → 6.5e-6 → 8.9e-6.
- holdout_real_score_std at epoch-end tags (steps 4, 539, 1077, 1615, 2153, 2691, 3229, 3767, 4305): 1.48e-3 → 2.19e-2 → 1.81e-4 → 1.49e-5 → 4.43e-5 → 2.15e-3 → 3.46e-6 → 5.17e-6 → 8.01e-6. Mid-epoch tags (steps 272, 810, 1348, 1886, 2424, 2962, 3500, 4038): 1.46e-2, 1.54e-4, 2.48e-4, 1.66e-5, 1.38e-4, 3.90e-6, 3.41e-6, 4.71e-6.
- kl_loss (per generator batch, 2096 points): about 0.002-0.011 over steps 0-530; about 0.02-0.07 over steps 555-700; about 0.04-0.07 over steps 800-950; about 0.05-0.13 from step 960 to 1500; about 0.03-0.15 with isolated higher single points from step 1500 to the end (final 0.134).
- gen_grad_norm (per generator batch, 2096 points): exactly 0 through step 537; 1.7-5.8 over steps 542-552; about 0.3-0.8 over steps 562-700; about 0.4-1.3 from step 700 to the end, with isolated single-point spikes (listed in the anomaly section); final 1.066.

## Anomaly timeline

Built from the full-resolution series. gen_grad_norm was pulled at full resolution for steps 536-4305 (steps 0-537 are all exactly 0 in the earlier sampled pull). kl_loss was pulled at full resolution for steps 480-4305; steps 0-479 come from a sampled (min/max bucketed, ~1 in 4 rows) pull. critic_loss_step, train/holdout score std, and the epoch-level metrics are complete as logged. gen_max_prob, gen_entropy and holdout_fake_score_std have no logged points (0 rows returned).

- critic_loss_step, level shift to ~1.0: prior band 0.907-0.995 (steps 0-513), 0.9287 at step 540. Onset at step 591 (0.99993), pinned at 0.9965-0.99998 through step 2512. Not followed by a return to the earlier band.
- train_real_score_std / train_fake_score_std, first drop: prior values rising 0.0018 → 0.040 (steps 0-540). Onset step 591 (real 2.5e-5, fake 7.5e-5), floor about 1.2e-5 to 1.9e-5 around steps 1667-1820, stays below 4e-4 through step 2358. Same step (591) as the critic_loss_step shift. holdout_real_score_std shows the same drop: 2.19e-2 (step 539) → 1.54e-4 (step 810) → 1.5e-5 (step 1615).
- critic_loss_epoch_avg, epoch averages above the pinned ~1.0 band: 1.1300 at E2 (step 1076), 1.0102 at E3 (step 1614), 1.0065 at E6 (step 3228). The logged critic_loss_step values inside those epochs stay at 0.9965-0.99998 except for the steps 2563-2845 excursion (inside E5/E6), so the epoch-average excess at E2 and E3 is not localised by the every-25-batch step log.
- critic_loss_step excursion, steps 2563-2845: prior band about 0.9965-0.99998 (steps 591-2512). Onset step 2563 (0.9946), peak deviations at step 2665 (0.9705), step 2794 (1.0079, above the band) and step 2845 (0.9550, lowest value of the run after step 540), resolved at step 2896 (0.99999), where it re-pins near 1.0 through step 4279.
- train_real_score_std / train_fake_score_std, rise and second drop: onset about step 2409 (real 3.6e-4, fake 3.6e-4, prior band 1e-5 to 3e-4), rising through step 2614 (1.6e-3 / 2.0e-3), step 2743 (6.0e-3 / 6.2e-3), peak at step 2794 (real 0.0520, fake 0.0489), step 2845 (0.0374 / 0.0372), then drop at step 2896 (4.3e-6 / 4.2e-6). Floor over steps 2896-3400 is about 2.8e-6 to 4.8e-6; rises slowly to 8.5e-6 / 8.9e-6 at step 4279. Not back to the earlier 1e-5 to 3e-4 band at any point; still near the 1e-6 scale at the final logged step. holdout_real_score_std follows: 4.43e-5 (step 2153), 1.38e-4 (step 2424), 2.15e-3 (step 2691), 3.9e-6 (step 2962), 8.0e-6 (step 4305).
- gen_grad_norm, unfreeze transient: exactly 0 through step 537 (epoch 1, generator frozen). Onset step 542 (1.92), peak step 550 (5.84), 4.18 at step 552, 0.69 at step 554, 1.96 at step 556, resolved by step 562 (0.51) into a 0.3-0.8 band.
- gen_grad_norm, cluster at steps 2775-2851: prior band about 0.4-1.4 (steps 2700-2770, with isolated 2.4 values at steps 2732 and 2749). Onset step 2775 (1.56), then 5.57 at step 2777, 2.85 / 2.83 / 1.65 / 2.53 at steps 2787-2793, 3.47 at step 2816, 2.31 at step 2830, peak step 2840 (14.96), 1.52 / 2.09 / 4.46 at steps 2842 / 2844 / 2847. Resolved by step 2853 (1.09) and 0.92 at step 2855; the 1.0-1.3 values at steps 2796-2812 sit above the earlier 0.4-1.0 level. This window overlaps the critic_loss_step excursion and the score-std peak above.
- kl_loss, level shift at epoch 2 start: prior band 0.002-0.013 (steps 0-543). Onset step 547 (0.0204; followed by 0.0196, 0.0159, 0.0182, 0.0486 at steps 549-555). Reaches about 0.02-0.07 by steps 555-700, about 0.05-0.13 by step 960, and never returns to the earlier band. Still elevated as of the final logged step (0.134 at step 4302).
- kl_loss, intermittent excursions at steps 2815-2915: 0.452 at step 2815, 0.178 / 0.190 at steps 2821 / 2823, 0.256 at step 2831, 0.264 at step 2843, 0.414 at step 2880, 0.207 / 0.194 / 0.197 at steps 2886 / 2894 / 2901, 0.246 at step 2905, 0.388 at step 2915, against a surrounding 0.06-0.15 band. Returns to the 0.04-0.2 band from step 2917.
- Single-point spikes (not sustained, fewer than 2 consecutive logged points, listed for completeness): gen_grad_norm 11.27 at step 721 (neighbours 0.43 and 0.54), 3.97 at step 809, 4.80 at step 1265, 3.21 at step 2008, 3.64 at step 2325, 3.72 at step 2507, 3.77 at step 2916, 3.11 at step 3841, 3.01 at step 3961; kl_loss 0.529 at step 808 (neighbours 0.031 and 0.040), 0.317 at step 1863, 0.457 at step 2324, 0.340 at step 2350, 0.285 at step 3004, 0.397 at step 3265, 0.379 at step 3979.
- No NaN or non-finite values in any series (non_finite_counts empty). No metric stopped updating before the final step; unique_ratio stayed at 1 at all 9 points.

## Verdict

The run completed 8 epochs (4305 steps, 15818 s) at lambda_gp=1. critic_loss_step moved from 0.907-0.995 (steps 0-513) to about 0.9999 at step 591, stayed in 0.9965-0.99998 through step 2512, left that band between steps 2563 and 2845 (lowest 0.955, highest 1.0079), and has been at 0.99998-0.999998 from step 2896 to the final logged step; the pinned value equals the configured lambda_gp of 1. train_real_score_std and train_fake_score_std fell from 0.040 at step 540 to 2.5e-5 / 7.5e-5 at step 591, rose to 0.052 / 0.049 at step 2794, and dropped to about 4e-6 at step 2896, ending at 8.5e-6 / 8.9e-6; holdout_real_score_std tracked the same shape (final 8.0e-6), and the final train_real_score_mean and train_fake_score_mean are 0.019594 and 0.019593. gen_grad_norm was exactly 0 through step 537, then 0.3-1.3 typically with a cluster of spikes at steps 2775-2851 (peak 14.96 at step 2840) that overlaps the critic_loss_step excursion. kl_loss rose from about 0.005 to a 0.05-0.15 band from epoch 2 onward (final 0.134). Final plddt 0.773, scAccuracy 0.396, progres 0.914, pairwise_tm 0.804 against 0.739, 0.400, 0.913, 0.790 at the first logged point, with plddt dipping to 0.719 at E5 and pairwise_tm to 0.704 at E6; unique_ratio was 1 at every point. gen_max_prob and gen_entropy were not logged, so the confidence-inflation check described in docs/GENERATOR_GRADIENT_FIX.md cannot be applied to this run, and holdout_fake_score_std was not logged because holdout_eval_fakes was false.
