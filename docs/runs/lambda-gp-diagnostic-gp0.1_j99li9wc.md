# lambda-gp-diagnostic-gp0.1 (j99li9wc)

**Date:** 2026-08-21 (training date per the launching task; the wandb record shows `created_at` 2026-12-20T21:08:45Z, which is when the offline run was synced)
**Script:** 10p_train.py
**wandb:** https://wandb.ai/ufuktanriverdi1-hacettepe-university/protgen-gan/runs/j99li9wc

SLURM array task 2 of `slurms/investigations/lambda_gp_diagnostic.sh` (lambda_gp list `0 0.1 1 10`). Context: `docs/investigations/critic-saturation-diagnostic-2026-08.md`. Seeded mode, 8 epochs, 4305 global steps logged, run state `finished`. wandb tags: `lambda-gp-diagnostic`, `seeded`.

## Config

Read from the wandb run config (query_wandb_tool); it matches the SLURM script.

| Param | Value |
|---|---|
| n_critic | 4 |
| lambda_gp | 0.1 |
| lr_gen | 5e-6 |
| lr_critic | 5e-5 |
| lambda_kl | 0.05 |
| temperature | 1.0 |
| n_epochs | 8 |
| max_train_seqs | not in the wandb config and not passed by the SLURM script (full dataset) |

Other values in the wandb config: batch_size 8, eval_batch_size 4, num_eval_sequences 30, holdout_size 200, holdout_eval_fakes false, loss_log_every 25, seed 89, wd_critic 0.01, wd_gen 0.01.

## Final-epoch metrics

Last logged value per metric. Step in parentheses.

| Metric | Value |
|---|---|
| kl_loss | 0.11340 (step 4302) |
| gen_grad_norm | 0.9355 (step 4303) |
| gen_max_prob | not logged |
| gen_entropy | not logged |
| unique_ratio | 1.0 (step 4304) |
| plddt (logged as `plddt_score`) | 0.7507 (step 4304) |
| scAccuracy | 0.4078 (step 4304) |
| progres | 0.9180 (step 4304) |
| pairwise_tm | 0.8135 (step 4304) |
| critic_loss_epoch_avg | 0.10000012 (step 4304) |
| critic_loss_step | 0.10000586 (step 4279) |
| generator_loss | 0.03000 (step 4304) |
| train_real_score_std | 3.78e-5 (step 4279) |
| train_fake_score_std | 2.94e-5 (step 4279) |
| holdout_real_score_mean | 0.2631 (step 4305) |
| holdout_real_score_std | 1.02e-5 (step 4305) |
| holdout_fake_score_std | not logged (holdout_eval_fakes false) |

The wandb run summary object is empty on the synced record; values above come from history.

## Per-epoch trend

Data coverage: `kl_loss` (about 2150 points) and `gen_grad_norm` (about 2150 points) were read at full resolution, in step windows (gen_grad_norm steps 2-4303 exact; kl_loss steps 1-3000 exact; kl_loss steps 3001-4305 returned 500 of 635 points, so about 21% of points in that window were not seen). `critic_loss_step`, `train_*_score_std` (88 points each), the `holdout_*` metrics (17 points, baseline/mid/end tags), and the per-epoch metrics (9 points) were read exhaustively. The first point of each per-epoch series (step 3, or step 4 for holdout) is the pre-training baseline; the next eight are the end of epochs 1-8 (steps 538, 1076, 1614, 2152, 2690, 3228, 3766, 4304). Epoch 1 trains only the critic head (both ProtBERTs frozen).

Per-epoch metrics, baseline then epochs 1-8:
- plddt_score: 0.7392 → 0.7444 → 0.7633 → 0.7544 → 0.7465 → 0.7427 → 0.7337 → 0.7828 → 0.7507
- scAccuracy: 0.4001 → 0.3911 → 0.4089 → 0.3975 → 0.3946 → 0.3870 → 0.3777 → 0.4067 → 0.4078
- progres: 0.9127 → 0.8958 → 0.9205 → 0.9127 → 0.9070 → 0.8798 → 0.9077 → 0.9100 → 0.9180
- pairwise_tm: 0.7905 → 0.7640 → 0.7814 → 0.7713 → 0.7640 → 0.7378 → 0.6998 → 0.8086 → 0.8135
- unique_ratio: 1.0 at all nine points
- critic_loss_epoch_avg: 0.10052 → 0.11962 → 0.09945 → 0.09990 → 0.09999 → 0.09999992 → 0.09999987 → 0.09999995 → 0.10000012
- generator_loss: -0.01417 → 0.01471 → -0.00978 → -0.14953 → 0.10789 → 0.11229 → 0.10316 → 0.06574 → 0.03000

Holdout metrics, tags in order (baseline, then mid and end of each epoch 1-8; steps 4, 272, 539, 810, 1077, 1348, 1615, 1886, 2153, 2424, 2691, 2962, 3229, 3500, 3767, 4038, 4305):
- holdout_real_score_mean: 0.0147 → -0.0200 → -0.0187 → 0.0062 → 0.0727 → 0.2082 → 0.0508 → -0.1067 → -0.1063 → -0.1075 → -0.1077 → -0.1073 → -0.0795 → -0.0558 → -0.0517 → -0.0603 → 0.2631
- holdout_real_score_std: 1.36e-3 → 1.53e-2 → 2.41e-2 → 3.98e-5 → 8.44e-5 → 2.35e-5 → 3.93e-4 → 8.97e-6 → 8.41e-6 → 7.95e-6 → 8.45e-6 → 9.83e-6 → 9.43e-6 → 9.77e-6 → 8.36e-6 → 8.56e-6 → 1.02e-5

Step-level metrics, sampled every 25 critic batches (about every 51 global steps):
- critic_loss_step: 0.1005 at step 0, 0.081-0.100 over steps 0-540 (minimum 0.0808 at step 309, 0.0871 at step 540), then 0.09999625 at step 591 and 0.0999-0.1002 for every point from step 693 to 4279. Largest deviation from 0.1 after step 591: 0.09914 at step 642 (-8.6e-4).
- train_real_score_std: 1.7e-3 (step 0) → 8.3e-3 (155) → 2.2e-2 (309) → 2.3e-2 (513) → 3.2e-2 (540) → 1.3e-5 (591) → 3.0e-2 (642) → 2.9e-5 (693) → 1e-5 to 6e-5 (744-847) → 5.2e-3 (1051 peak) → 7.8e-6 (1180) → about 1e-5 to 1e-4 for most points through 4279, with the episodes listed in the anomaly timeline. train_fake_score_std tracks it within a few percent at every point.
- gen_grad_norm: exactly 0 for every logged point through step 537 (epoch 1). First nonzero value at step 542. After the transient in the anomaly timeline, values read off the raw series run about 0.26-1.2 in epoch 2, 0.28-2.6 in epoch 3, 0.28-1.8 in epoch 4 (excluding single spikes listed below), and about 0.25-1.8 in epochs 5-8, with the central mass moving from about 0.5-0.7 in steps 564-1100 to about 0.7-1.1 after step 2000.
- kl_loss: about 0.0015-0.016 through epoch 1 (single point 0.0229 at step 397), about 0.02-0.06 right after step 547, about 0.04-0.12 in steps 1000-2000, and about 0.05-0.15 from step 2000 to the end. Last value 0.1134.

## Anomaly timeline

Items marked "single point" did not meet the 2-consecutive-points rule and are listed for completeness.

- gen_grad_norm, unfreeze transient: baseline was exactly 0 for every logged point through step 537. Onset step 542 (1.41), then 2.03 (544), 4.64 (546), 2.74 (548), first peak 48.89 (550), 0.86 (552), 2.28 (554), 0.88 (556), 11.28 (558), overall peak 50.37 (step 560), 1.90 (562). Back inside a 0.3-1.1 band at step 564 (0.66).
- gen_grad_norm, steps 1626-1630 (borderline, 2 points): 1.56 (1626) and 6.04 (1628) against a preceding band of about 0.3-1.3; 0.85 at step 1630.
- gen_grad_norm, single-point spikes (neighbors in band): 5.66 (631), 2.35 (670), 2.76 (772), 2.51 (1026), 2.58 (1454), 2.48 (1507), 2.51 (1576), 2.89 (1654), 4.43 (1705), 5.01 (2554), 7.00 (2761, largest after the transient), 2.19 (2704), 3.42 (3499), 2.57 (4042), 2.01 (4050), 3.21 (4101).
- kl_loss, level shift at unfreeze: epoch 1 band about 0.0015-0.016. Onset step 545-547 (0.0109, then 0.0223 at 547, 0.0216, 0.0172, 0.0184), 0.0558 at step 555, then 0.02-0.08 through step 1000, drifting to about 0.05-0.15 by step 2000. It never returned to the epoch 1 band; still elevated at the final logged point (0.1134 at step 4302).
- kl_loss, single-point spikes: 0.2066 (896), 0.1797 (1148), 0.2801 (1506), 0.3075 (1536), 0.3785 (1897), 0.2726 (1972), 0.2925 (2250), 0.4189 (2750, largest in the run), 0.2915 (2760), 0.3399 (3259), 0.3284 (3371), 0.2876 (3498), 0.2966 (3672), 0.2830 (4100). Steps 3001-4305 are partly unseen (see coverage note).
- train_real_score_std / train_fake_score_std, collapse: rising monotone-ish from 1.7e-3 to 3.2e-2 (real) and 1.4e-3 to 2.6e-2 (fake) over steps 0-540. Onset between step 540 and step 591 (real 3.24e-2 → 1.29e-5, fake 2.62e-2 → 1.36e-5). One-point rebound at step 642 (real 2.98e-2, fake 2.94e-2, with critic_loss_step 0.09914), back to 2.9e-5 at step 693 and 1e-5 to 6e-5 through step 847. Not resolved in the sense of recovering to the pre-collapse level (about 1e-2 to 3e-2).
- train_*_score_std, episode A: onset step 898 (real 2.06e-4, fake 1.64e-4, against about 1.4e-5 to 6.5e-5 over steps 744-847), 949 (6.0e-4 / 4.8e-4), 1000 (1.30e-3 / 1.39e-3), peak step 1051 (real 5.19e-3, fake 5.10e-3), 1078 (2.69e-3 / 2.70e-3), 1129 (9.3e-4 / 9.5e-4). Resolved by step 1180 (7.8e-6 / 1.28e-5). critic_loss_step over this window stayed within 4.6e-4 of 0.1 (minimum 0.099537 at step 1051).
- train_*_score_std, episode B: onset step 1538 (real 1.34e-3, fake 1.69e-3, against about 1.8e-5 to 3.8e-5 at steps 1436-1487), 1589 (1.05e-3 / 1.02e-3), peak step 1616 (real 9.18e-3, fake 9.24e-3). Resolved by step 1667 (5.2e-5 / 5.0e-5) and back at about 1.2e-5 by step 1718. critic_loss_step 0.100238 at step 1538 and 0.100047 at step 1616.
- train_*_score_std, episode C: onset step 4075 (real 1.12e-4, fake 1.12e-4, against about 6e-6 to 2.3e-5 at steps 3921-4023), 4126 (4.55e-4 / 4.53e-4), 4177 (3.58e-4 / 3.58e-4), peak step 4228 (real 3.93e-3, fake 3.95e-3). 4279 (3.78e-5 / 2.94e-5) is the last logged point and is back within the 1e-5 to 1e-4 range seen between episodes. critic_loss_step at step 4228 was 0.0999928.
- train_*_score_std, single points: 1.0e-4 at 1385, 5.9e-5 at 2794, 1.2e-4 at 2896, 1.2e-4 at 3050, 3.6e-4 at 3819 (real and fake alike).
- holdout_real_score_std: 2.41e-2 at step 539, 3.98e-5 at step 810 (collapse between the two tags, consistent with the train series). Single-point rise to 3.93e-4 at step 1615, aligned with train episode B. From step 1886 onward 7.95e-6 to 1.02e-5 at every tag.
- holdout_real_score_mean: -0.0187 at step 539, rising to 0.0062 (810), 0.0727 (1077), 0.2082 (1348), then falling to 0.0508 (1615) and -0.1067 (1886). Held at -0.1063 to -0.1077 for five tags (steps 1886-2962), then -0.0795 (3229), -0.0558 (3500), -0.0517 (3767), -0.0603 (4038). Final tag, step 4305: +0.2631, a jump of +0.323 from the previous tag, with holdout_real_score_std 1.02e-5 at the same tag. This is the last logged point, so it is unresolved as of the final step.
- critic_loss_step, regime change (not a departure above the band): values of 0.081-0.100 through step 540, then pinned at 0.1000 (within 1e-3, and within 3e-4 for all points except step 642) from step 591 to the end. No NaN or non-finite values were reported for any metric.
- critic_loss_epoch_avg at the end of epoch 1 (step 538) is 0.11962, above every critic_loss_step value logged in that epoch (all at or below 0.1005). The logged data does not explain the difference.
- generator_loss (9 per-epoch points only, no raw scan possible): -0.0098 (1076) → -0.1495 (1614) → +0.1079 (2152), then 0.1123, 0.1032, 0.0657, 0.0300.

## Verdict

Over 4305 steps the run held unique_ratio at 1.0 and moved plddt_score between 0.7337 and 0.7828 (0.7507 at the end), scAccuracy between 0.3777 and 0.4089 (0.4078 at the end) and progres between 0.8798 and 0.9205 (0.9180 at the end), with no monotone trend in any of them. The critic loss left the 0.081-0.100 range after epoch 1 and sat at 0.1000, equal to the configured lambda_gp of 0.1, from step 591 to the end, while train and holdout score std fell from about 2-3e-2 to about 1e-5 (train: 3.24e-2 at step 540, 1.29e-5 at step 591; holdout: 2.41e-2 at step 539, 3.98e-5 at step 810). Three episodes of train score std rising to 4e-3 to 9e-3 (peaks at steps 1051, 1616 and 4228) each returned to the 1e-5 to 1e-4 range, with critic_loss_step staying within 5e-4 of 0.1 throughout. gen_grad_norm was exactly 0 in epoch 1, spiked to 50.37 within 20 steps of the generator unfreezing at step 542, settled by step 564, and afterwards stayed mostly between about 0.3 and 1.8 with isolated single-point spikes up to 7.00. kl_loss rose about tenfold at unfreezing (about 0.004 to about 0.04) and kept drifting to about 0.1 by the end of the run. holdout_real_score_mean was -0.107 for five consecutive tags and ended at +0.2631 on the last tag with std 1.02e-5. gen_max_prob and gen_entropy were not logged in this run, so the confidence-inflation check cannot be made from it. holdout_fake_score_std was not logged (holdout_eval_fakes false).
