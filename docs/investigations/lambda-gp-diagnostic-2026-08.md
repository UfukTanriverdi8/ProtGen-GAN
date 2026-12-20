# lambda_gp Diagnostic

**Started:** 2026-08-21
**Question:** Does the gradient penalty weight `lambda_gp` cause the critic to collapse, or does the critic collapse at every value of `lambda_gp`?
**Status:** Answered for four values, with one run each. The cause of the collapse is still unknown. Report written 2026-12-21.

## Design

Every earlier run in this repo used `lambda_gp=5`. In all of them `critic_loss` stayed at about 5.000 and the critic stopped reacting to its input. The earlier investigation (`docs/investigations/critic-saturation-diagnostic-2026-08.md`) showed that this is a real collapse. It also showed that the value 5.000 equals `lambda_gp`. It did not test whether `lambda_gp` causes the collapse. This investigation tests that.

We ran four arms of one SLURM array job on MN5 (job 44893327, script `slurms/investigations/lambda_gp_diagnostic.sh`). The arms use `lambda_gp` values 0, 0.1, 1, and 10. We did not re-run the value 5. Its data comes from run `19y835y0` in the earlier investigation. `lambda_gp=0` turns the gradient penalty off completely. The script comments warned that this arm can diverge. It did not.

All four arms used `10p_train.py` (seeded mode) with the same configuration. Each arm took about 4 hours and 25 minutes, and all four tasks finished with exit code 0.

| Parameter | Value |
|---|---|
| n_critic | 4 |
| lambda_kl | 0.05 |
| lr_gen | 5e-6 |
| lr_critic | 5e-5 |
| temperature | 1.0 |
| n_epochs | 8 (538 steps each, 4305 steps in total) |
| batch_size | 8 |
| num_eval_sequences | 30 |
| holdout_size | 200 |
| loss_log_every | 25 |
| seed | 89 |

Epoch 1 trains only the critic head, and both ProtBERT models stay frozen. At about step 538 they unfreeze, which means that they start to train. Several results below depend on this point.

Four terms appear often. The score std is the standard deviation of the critic scores in a batch, and it measures how much the critic scores differ between sequences. The held-out sequences are 200 real sequences that the critic never trains on. The KL anchor is a penalty that keeps the generator close to the original model. The notation 1e-5 means 0.00001.

The step logs record one point about every 51 steps. An event that starts and ends between two logged points does not appear in them.

## Runs involved

| Run | lambda_gp | W&B run id | File |
|---|---|---|---|
| lambda-gp-diagnostic-gp0 | 0 | `9qcyktgw` | `docs/runs/lambda-gp-diagnostic-gp0_9qcyktgw.md` |
| lambda-gp-diagnostic-gp0.1 | 0.1 | `j99li9wc` | `docs/runs/lambda-gp-diagnostic-gp0.1_j99li9wc.md` |
| lambda-gp-diagnostic-gp1 | 1 | `v7y1ms9a` | `docs/runs/lambda-gp-diagnostic-gp1_v7y1ms9a.md` |
| lambda-gp-diagnostic-gp10 | 10 | `59g7nntr` | `docs/runs/lambda-gp-diagnostic-gp10_59g7nntr.md` |

## Findings

### Where critic_loss ends

In every arm, `critic_loss` ends at the value of `lambda_gp`. A critic that gives the same score to every input has zero gradient with respect to its input. The gradient penalty then equals 1, because it measures the squared gap between the gradient size and 1. The loss is `lambda_gp` times 1, plus a score term near 0.

| lambda_gp | Final `critic_loss_epoch_avg` | Last `critic_loss_step` (step 4279) |
|---|---|---|
| 0 | -2.13e-7 | -4.79e-7 |
| 0.1 | 0.10000012 | 0.10000586 |
| 1 | 0.99998 | 0.99999 |
| 10 | 9.99984 | 9.99988 |

Before the collapse, in epoch 1, the loss sat in a band below the final value. At `lambda_gp=10` it ranged from 8.88 to 9.94. After step 591 it stayed within 0.001 of the final value in the three arms with a penalty, apart from the episode in the `lambda_gp=1` arm described below.

### The critic collapses at every value

The score std rises in epoch 1 in all four arms. It reaches 0.03 to 0.05 at step 540, which is the end of epoch 1. It then drops by three or more orders of magnitude within about 100 steps.

| lambda_gp | Train real score std at step 540 | First logged step below 0.001 | Std at that step |
|---|---|---|---|
| 0 | 0.0517 | 642 | 2.5e-5 |
| 0.1 | 0.0324 | 591 | 1.3e-5 |
| 1 | 0.040 | 591 | 2.5e-5 |
| 10 | 0.0457 | 591 | 2.2e-4 |

The `lambda_gp=0.1` arm shows one rebound to 0.0298 at step 642. It was back at 2.9e-5 at step 693. The train fake score std follows the real score std closely in every arm.

The held-out sequences show the same drop. By step 810 the held-out real score std was below 0.0003 in every arm. This rules out memorization of the training data as the cause.

After the drop, the real and fake score means are almost equal. At the end of the `lambda_gp=0` arm both are -0.08742. In the `lambda_gp=1` arm they are 0.019594 and 0.019593. In the `lambda_gp=10` arm they are -0.004652 and -0.004653.

### The collapse starts soon after the unfreeze

The drop happens between the first two logged points after step 538 in three arms. In the `lambda_gp=0` arm it happens one logged point later, between steps 591 and 642. The logging interval is about 51 steps, so the exact step is not known.

The earlier investigation placed the collapse of the `lambda_gp=5` run `19y835y0` at epoch 4 to 5. The sweep report also found that the onset varied between runs with the same settings. It ranged from epoch 2 to epoch 9. All four arms here collapsed within about 100 steps of the unfreeze. We did not re-check the raw data of run `19y835y0`, so this difference is unexplained.

### The generator

The generator gradient (`gen_grad_norm`) is exactly 0 through step 537 in every arm, because the generator is frozen. It spikes when the generator unfreezes. It then settles to a band of about 0.3 to 1.5. The collapse did not remove the generator gradient.

| lambda_gp | Peak `gen_grad_norm` after unfreeze | Final `gen_grad_norm` | Final `kl_loss` |
|---|---|---|---|
| 0 | 9.97 (step 548) | 1.199 | 0.1243 |
| 0.1 | 50.37 (step 560) | 0.9355 | 0.1134 |
| 1 | 5.84 (step 550) | 1.0664 | 0.1340 |
| 10 | 9.97 (step 556) | 1.1036 | 0.1114 |

In the `lambda_gp=0` and `lambda_gp=10` arms, `gen_grad_norm` was read from a sample of the points. The peaks there are the highest sampled values.

`kl_loss` rises from about 0.004 in epoch 1 to about 0.1 and never returns. The final values are close in all four arms. The generator gradient mixes two parts, the signal from the critic and the pull of the KL anchor. The logs do not separate them. After the collapse the critic signal carries no information, so the KL anchor probably supplies most of the gradient. We did not measure this.

### What differs between the arms

The arms differ after the collapse. We cannot tell whether these differences are real or caused by random variation, because each arm has one run.

- `lambda_gp=0`: The shared score level of real and fake sequences hops between about -0.04 and -0.23. The score std stays below 0.0017.
- `lambda_gp=0.1`: The train score std rose to between 0.004 and 0.009 three times, with peaks at steps 1051, 1616, and 4228. Each time it returned to the 1e-5 range. The held-out real score mean sat at -0.107 for five tags and ended at +0.2631 on the last tag.
- `lambda_gp=1`: One large episode ran from step 2409 to step 2896. The train score std rose to 0.052 at step 2794. `critic_loss_step` ranged from 0.955 to 1.0079, and `gen_grad_norm` peaked at 14.96 at step 2840. `kl_loss` reached 0.452 at step 2815. The critic then collapsed again, with a std near 4e-6.
- `lambda_gp=10`: This arm stayed the flattest. The score std stayed between 1e-6 and 4e-6 until step 3434. A short joint spike hit `gen_grad_norm` (14.76) and `kl_loss` (0.693) at steps 836 to 838. Late in the run the held-out real score mean fell from 0.0097 to -0.0060, and it was still falling at the last point.

Three epoch averages do not match the logged step values. In the `lambda_gp=10` arm the epoch 2 average of `critic_loss` is 19.169, but every logged step in that epoch is about 9.99998. In the `lambda_gp=0.1` arm the epoch 1 average is 0.1196, above every logged step value (all at or below 0.1005). In the `lambda_gp=1` arm the averages for epochs 2, 3, and 6 (1.1300, 1.0102, 1.0065) are above the band. A short event between logged points can explain each case. We did not test that.

### Structure metrics

The structure metrics do not separate the arms. The first row below is the first eval point at step 3, before training. The other rows are the final values.

| lambda_gp | plddt | scAccuracy | progres | pairwise_tm |
|---|---|---|---|---|
| Step 3 | 0.739 | 0.400 | 0.913 | 0.790 |
| 0 | 0.767 | 0.417 | 0.913 | 0.815 |
| 0.1 | 0.751 | 0.408 | 0.918 | 0.814 |
| 1 | 0.773 | 0.396 | 0.914 | 0.804 |
| 10 | 0.765 | 0.411 | 0.916 | 0.811 |

`unique_ratio` is 1.0 at every eval point in every arm. Within one run, plddt moved by 0.04 to 0.06 between epochs. Each eval uses 30 sequences. The differences between arms are inside this noise.

## Answer

No. `lambda_gp` does not cause the critic collapse. The critic collapsed at 0, 0.1, 1, and 10. In every arm the loss ends at the value of `lambda_gp`, because a constant critic pays that exact penalty. Removing the penalty did not prevent the collapse, and changing `lambda_gp` is not a fix.

The collapse starts within about 100 steps after the unfreeze in all four arms. This timing is the strongest lead in the data. The data does not show whether the critic unfreezing, the generator unfreezing, or both cause it.

After the collapse the critic carries no information, but the generator still receives a gradient of 0.3 to 1.5. The KL anchor probably supplies it. This supports the earlier finding that the critic-derived part of the `lambda_kl` sweep evidence is weak.

The answer is partial for two reasons. The cause of the collapse is unknown. The timing differs from the `lambda_gp=5` run, and we cannot explain that difference yet.

## Limits of this evidence

- Every arm has one run and the same seed (89). Differences between arms can come from random variation.
- Each eval uses 30 sequences, so the structure metrics are noisy.
- `gen_max_prob` and `gen_entropy` were not logged in any arm. The confidence-inflation check in `docs/GENERATOR_GRADIENT_FIX.md` cannot be applied.
- `holdout_fake_score_std` was not logged, because `holdout_eval_fakes` was off. We cannot check real and fake symmetry on held-out data.
- The `kl_loss` and `gen_grad_norm` series come from samples in part. The `lambda_gp=0` and `lambda_gp=10` run docs list which windows were read in full.
- The first eval point (step 3) is read as a baseline from its position only. The tag was not confirmed in the `lambda_gp=1` and `lambda_gp=10` runs.

## Next steps

- Compare the collapse step of run `19y835y0` (`lambda_gp=5`) with these arms, using its raw history. This explains the epoch 4 to 5 onset in the earlier report.
- Log the generator gradient from the critic loss and from the KL anchor separately. This shows which part supplies the gradient after the collapse.
- Run one arm that keeps the critic ProtBERT frozen after epoch 1, and see whether the collapse still appears.
- Run one arm that unfreezes the critic with a lower `lr_critic`.
- Run the bare gradient-flow-only baseline (`docs/TODO.md` item 24).
- Repeat the runs with at least two more seeds. Set `--holdout_eval_fakes` and make sure that `gen_max_prob` and `gen_entropy` are logged.
