# Unfreeze Diagnostic

- Run date: 2026-12-21, on MN5 (job 50369370). Report written 2026-12-22.
- Question: What makes the critic collapse after the unfreeze at the start of epoch 2?
- Status: Answered with 3 seeds for each setup. The trigger is the unfreeze of the critic. The reason that the critic collapses is still unknown.

## Short answer

The critic collapses when its ProtBERT starts to train. No other change that we tested is needed for the collapse. It still happens when the generator never trains, when the gradient penalty is off, and when the KL anchor is off. It does not happen when the critic ProtBERT stays frozen. No setup improved the structure scores of the generated proteins.

## Background

The GAN has two models. The generator writes protein sequences. The critic gives each sequence a score, and the generator uses the scores to improve. Each model has a ProtBERT part (a protein language model). The critic also has a small output head.

In every earlier run, both ProtBERT parts stay frozen in epoch 1. Frozen means that their weights do not change, and only the critic head trains. At the start of epoch 2, both ProtBERT parts unfreeze. At the same time, the learning rate (LR) of the critic rises from 1e-5 to 5e-5. Shortly after that, the critic gives nearly the same score to every sequence. We call this the collapse. A collapsed critic cannot teach the generator.

Two more terms appear in the setup names. The gradient penalty (weight `lambda_gp`) is a term in the critic loss. The KL anchor (weight `lambda_kl`) is a term in the generator loss that pulls the generator toward the original model.

## Design

One SLURM array job on MN5 ran the test. The script is `slurms/investigations/unfreeze_diagnostic.sh`. It has 9 setups (called arms) and 3 seeds (89, 90, 91), so it has 27 runs. A seed fixes the random numbers, so runs with the same seed start the same way. Each run took 3 h 46 min to 4 h 29 min, and all 27 runs finished with exit code 0.

The first submission (job 50352817) failed after about one minute. A temporary file system error on MN5 caused it, before any of our code ran. The script now retries a run that fails in its first 5 minutes. The second submission ran without errors.

The arms separate the changes that happen at the start of epoch 2.

| Arm | Critic ProtBERT unfreezes | Generator ProtBERT unfreezes | Critic LR after epoch 1 | Other change |
|---|---|---|---|---|
| base | epoch 2 | epoch 2 | 5e-5 | none |
| critic-only | epoch 2 | never | 5e-5 | none |
| gen-only | never | epoch 2 | 5e-5 | none |
| none | never | never | 5e-5 | none |
| staged-gen | epoch 2 | epoch 4 | 5e-5 | none |
| staged-crit | epoch 4 | epoch 2 | 5e-5 | none |
| lowlr | epoch 2 | epoch 2 | 1e-5 | none |
| base-kl0 | epoch 2 | epoch 2 | 5e-5 | `lambda_kl` 0 |
| base-gp0 | epoch 2 | epoch 2 | 5e-5 | `lambda_gp` 0 |

All other settings match the `lambda_gp` diagnostic. The script is `10p_train.py`, with `lambda_gp` 5 (except base-gp0), `lambda_kl` 0.05 (except base-kl0), n_critic 4, lr_gen 5e-6, and lr_critic 5e-5. Each run has 8 epochs of 263 batches, with a batch size of 8, 30 evaluation sequences for each epoch, and a holdout of 200.

Two new measurements split the generator gradient, before clipping, into two parts. The first part comes from the critic (`gen_grad_norm_adv`). The second part comes from the KL anchor (`gen_grad_norm_kl`). The training script logs both every 25 batches.

The older `lambda_gp` report counted steps (538 for each epoch) and logged about every 51 steps. This report counts batches (263 for each epoch). One old step is about half a batch.

Three more terms appear below.

- The score std is the standard deviation of the critic scores in a batch. It shows whether the critic still tells sequences apart.
- The holdout gap is the mean critic score of held-out real sequences minus the mean score of generated sequences. A critic that works has a clearly positive gap.
- Batches to collapse counts the batches from the critic unfreeze to the first logged row with a train real score std below 0.001. Logged rows are 25 batches apart, so every value has a resolution of 25.

## Results by arm

| Arm | What changes | Batches to collapse (3 seeds) | Holdout gap at end (3 seeds) | KL loss, epoch 8 (mean) | pLDDT end (mean) |
|---|---|---|---|---|---|
| base | both unfreeze at epoch 2 | 150, 50, 25 | 0.000, 0.000, 0.000 | 0.105 | 0.739 |
| critic-only | critic unfreezes, generator never | 50, 125, 125 | 0.000, 0.000, 0.000 | 0.005 | 0.740 |
| gen-only | generator unfreezes, critic never | never, never, never | 0.068, 0.050, 0.099 | 0.310 | 0.750 |
| none | neither unfreezes | never, never, never | 0.018, 0.073, 0.023 | 0.005 | 0.740 |
| staged-gen | critic at epoch 2, generator at epoch 4 | 50, 125, 125 | 0.000, 0.000, 0.000 | 0.096 | 0.757 |
| staged-crit | generator at epoch 2, critic at epoch 4 | 75, 200, 125 | 0.000, 0.195, 0.014 | 0.245 | 0.739 |
| lowlr | as base, critic LR stays 1e-5 | 125, 288, 100 | 0.003, 0.001, 0.004 | 0.113 | 0.759 |
| base-kl0 | as base, KL anchor off | 100, 50, 50 | 0.001, 0.006, 0.000 | - | 0.597 |
| base-gp0 | as base, gradient penalty off | 50, 75, 50 | 0.000, 0.000, 0.000 | 0.108 | 0.752 |

The KL loss is not logged for base-kl0, because that arm has no KL term. The KL loss of 0.005 in critic-only and none is the small gap between the frozen generator and the frozen reference model.

## Findings

### The unfreeze of the critic triggers the collapse

Seven arms unfreeze the critic ProtBERT, and all of them collapse. The first row below a score std of 0.001 comes 25 to 288 batches after the unfreeze. Two arms never unfreeze the critic ProtBERT (gen-only and none). None of their 6 runs collapses. In epochs 5 to 8, their score std stays between 0.02 and 0.15, and in base it is about 0.0001. Their holdout gap stays between 0.02 and 0.10, and in base it is 0.000.

The staged-crit arm separates the unfreeze from the jump in LR. Its critic trains at 5e-5 with a frozen ProtBERT during epochs 2 and 3. In epoch 2, its median score std is 0.02 to 0.05, the same as in gen-only. It collapses 75 to 200 batches after the critic ProtBERT unfreezes in epoch 4. The jump in LR alone does not collapse the critic. The unfreeze does.

### The generator is not needed

The critic-only arm never trains the generator. Its critic collapses after 50, 125 and 125 batches, and the base range is 25 to 150. The staged-gen arm unfreezes the generator two epochs after the critic. Its critic collapses at the same batches as in critic-only. The critic collapses against a generator that does not change.

### Seed spread

The three base seeds collapse after 25, 50 and 150 batches. A difference of one or two logged rows between arms is inside this spread. The timing in base-gp0 (50, 75, 50) and in base-kl0 (100, 50, 50) does not differ from base. The lowlr arm collapses after 125, 288 and 100 batches. That is later in two of three seeds, but its range overlaps the range of base. In lowlr seed 91, the score std rises above 0.001 again in later epochs, so that collapse is looser.

### The gradient penalty and the KL anchor are not needed

The base-gp0 arm collapses like base. Its critic loss stays at 0, which is the value of `lambda_gp` in that arm. The base-kl0 arm also collapses like base. The earlier `lambda_gp` report found that `lambda_gp` does not matter. This round shows the same for `lambda_kl`.

The earlier report said that a critic loss pinned at `lambda_gp` shows a collapse. This round shows that the loss alone is not enough. In the frozen-critic arms, the loss also ends near 5 (4.7 to 5.1), and in one seed of none it ends at 9.7. A head on a frozen ProtBERT already gives nearly constant scores, with a score std of about 0.02. The score std and the holdout gap separate the two cases better than the loss.

### After the collapse, the KL anchor moves the generator

In base, the critic part of the generator gradient is 0.0000 to 0.0012 times the KL part in epochs 5 to 8, in every seed. The KL part stays at about 0.8 to 0.9. After the collapse, only the KL anchor moves the generator. It pulls the generator back to the reference model. This answers the open question from the `lambda_gp` report.

In gen-only, the critic stays frozen and the generator trains. There the critic part is 1.4 to 6.7 times the KL part. The generator drifts about three times further from the reference. Its KL loss is 0.23 to 0.44, and in base it is about 0.10.

### The structure scores do not move

Four scores measure the structure of the generated proteins. The pLDDT is the confidence of the ESMFold structure prediction, from 0 to 1. The scAccuracy is how well a sequence survives a round trip through structure prediction and redesign. The progres score is the similarity to a reference DNMT structure. The pairwise TM score measures how much the generated structures differ from each other.

Without base-kl0, the final pLDDT ranges from 0.731 to 0.776. The scAccuracy ranges from 0.381 to 0.417, the progres score from 0.877 to 0.913, and the pairwise TM from 0.740 to 0.815. Across these 24 runs, the pLDDT changes between the first and the last evaluation. The standard deviation of that change is 0.018, and the range is -0.037 to +0.025.

The none and critic-only arms never train the generator. Their pLDDT still changes by -0.028 to +0.006, so that spread is sampling noise. The starting pLDDT also differs by seed (0.739, 0.740, 0.768), because each evaluation uses only 30 sequences. No arm differs from the noise. This includes gen-only, where the critic gives the generator a large gradient.

### Turning off the KL anchor hurts the generator

In base-kl0, nothing holds the generator near the reference after the critic dies. The critic gradient in epoch 2 is small (0.012, 0.003 and almost 0 in the three seeds), so the cause of the drift is unclear. Seed 90 ends with pLDDT 0.363, progres 0.522 and pairwise TM 0.290. That generator is wrecked. Seed 89 ends at pLDDT 0.716 (down 0.024, inside the noise). Seed 91 ends at 0.712 (down 0.056, outside the noise). The KL anchor keeps the generator stable after the collapse, but it does not cause the collapse and does not stop it.

### The critic in staged-crit collapses less completely

In staged-crit, the generator trains for two epochs before the critic unfreezes. The holdout gap at the end is 0.000, 0.195 and 0.014 in the three seeds. In seed 90, the median score std falls to between 0.0002 and 0.001 in epochs 5 to 7. It then rises to 0.19 in epoch 8, so that critic comes back to life late in the run. In seed 91, the median score std in epochs 5 to 8 is 0.0009, which is near the threshold. The KL loss is higher than in base. The mean is 0.245, and one seed has 0.49.

## What this report does not show

- Each arm has only 3 seeds, so a difference of one logged row is not real.
- The collapse batch has a resolution of 25 batches.
- Each evaluation uses 30 generated sequences, and each run has only 9 evaluations.
- The earlier `lambda_gp=5` run `19y835y0` collapsed late, at about step 1820. All three base seeds here collapsed within 150 batches of the unfreeze. We did not reproduce the late collapse, and we do not know why it differed.
- We do not know why the critic ProtBERT collapses when it trains. We know that it collapses against a fixed generator, with and without the penalty, with and without the anchor, and at two learning rates.
- The holdout evaluation uses blind fakes (fully masked), and the critic trains on seeded fakes (90% masked). The holdout gap measures a different task from the training task. The score std and the critic loss show the same collapse, so the conclusions stand. See `docs/investigations/critic-collapse-inspection-2026-12.md`.
- This report counts epochs from 1. The flags `--critic_unfreeze_epoch` and `--gen_unfreeze_epoch` count from 0, so "epoch 2" is index 1.

## Ideas to test next

The checkpoint inspection that this list first proposed is done. It is in `docs/investigations/critic-collapse-inspection-2026-12.md`, and it shows that the critic backbone is the part that breaks. We did not test the ideas below.

- Unfreeze the critic ProtBERT from the first batch with `--critic_unfreeze_epoch 0`. We expect an early collapse, because the collapse followed the unfreeze by a similar number of batches in staged-crit, where the head had three epochs of warmup.
- The critic ProtBERT starts to train at the full LR, with empty Adam state and no warmup. A long warmup, or a backbone LR far below 1e-5, can show whether the first updates cause the collapse.
- Unfreeze only the top layers of the critic ProtBERT. Test whether the collapse still happens.
- Keep the critic ProtBERT frozen for the whole run, as in gen-only, and use the head as the critic. This critic stays alive and has a small positive holdout gap. It gives the generator a large gradient, but it did not improve the structure scores. A live critic alone is not enough.
- Adam rescales gradients, so a tiny and steady critic gradient can still move the generator. This can explain the drift in base-kl0. Log the size of the generator update at each step to test it.

## Runs involved

All 27 runs are synced to W&B (project `protgen-gan`, tag `unfreeze-diagnostic`). This batch has no per-run files in `docs/runs/`. The table below holds the numbers for each run. The script `investigations/unfreeze_diagnostic/analyze_unfreeze.py` builds it, and the output is saved in `investigations/unfreeze_diagnostic/results/runs.csv`.

| Task | Arm | Seed | W&B run | Batches to collapse | Score std, epochs 5 to 8 | Holdout real-fake gap, end | pLDDT start to end | scAccuracy end | progres end | pairwise TM end |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | base | 89 | `o5i6pddk` | 150 | 8.5e-05 | 2.5e-04 | 0.739 to 0.737 | 0.396 | 0.899 | 0.765 |
| 2 | critic-only | 89 | `2hlix0rm` | 50 | 2.8e-05 | 3.5e-05 | 0.739 to 0.735 | 0.388 | 0.888 | 0.740 |
| 3 | gen-only | 89 | `d2y6ht2u` | never | 0.0231 | 0.0678 | 0.739 to 0.760 | 0.395 | 0.913 | 0.783 |
| 4 | none | 89 | `0qrs9alf` | never | 0.0269 | 0.0182 | 0.739 to 0.735 | 0.388 | 0.888 | 0.740 |
| 5 | staged-gen | 89 | `rrgyrdxr` | 50 | 3.0e-05 | 2.7e-05 | 0.739 to 0.741 | 0.399 | 0.902 | 0.761 |
| 6 | staged-crit | 89 | `gv0mfeu4` | 75 | 1.3e-05 | 2.8e-05 | 0.739 to 0.738 | 0.396 | 0.902 | 0.747 |
| 7 | lowlr | 89 | `980ah83k` | 125 | 8.2e-05 | 0.0031 | 0.739 to 0.746 | 0.387 | 0.909 | 0.776 |
| 8 | base-kl0 | 89 | `rjhvginh` | 100 | 9.9e-05 | 8.2e-04 | 0.739 to 0.715 | 0.333 | 0.912 | 0.717 |
| 9 | base-gp0 | 89 | `06zo7bs3` | 50 | 1.5e-05 | 4.3e-06 | 0.739 to 0.760 | 0.395 | 0.898 | 0.755 |
| 10 | base | 90 | `wwmowgzr` | 50 | 3.4e-05 | 1.7e-04 | 0.740 to 0.732 | 0.396 | 0.891 | 0.785 |
| 11 | critic-only | 90 | `2bv72jjl` | 125 | 5.9e-06 | 8.0e-06 | 0.740 to 0.746 | 0.398 | 0.902 | 0.815 |
| 12 | gen-only | 90 | `ycxrn17k` | never | 0.1419 | 0.0495 | 0.740 to 0.753 | 0.417 | 0.893 | 0.797 |
| 13 | none | 90 | `6mhu0jpp` | never | 0.1516 | 0.0725 | 0.740 to 0.746 | 0.398 | 0.902 | 0.815 |
| 14 | staged-gen | 90 | `8rhl2j1y` | 125 | 3.0e-05 | 2.4e-05 | 0.740 to 0.762 | 0.398 | 0.911 | 0.802 |
| 15 | staged-crit | 90 | `rn8i5o72` | 200 | 9.5e-04 | 0.1948 | 0.740 to 0.738 | 0.401 | 0.900 | 0.786 |
| 16 | lowlr | 90 | `mw0zunmd` | 288 | 5.0e-05 | 6.7e-04 | 0.740 to 0.754 | 0.402 | 0.892 | 0.786 |
| 17 | base-kl0 | 90 | `vuynyrxq` | 50 | 3.3e-04 | 0.0064 | 0.740 to 0.363 | 0.382 | 0.522 | 0.290 |
| 18 | base-gp0 | 90 | `vmatnlu8` | 75 | 2.1e-05 | 1.1e-05 | 0.740 to 0.765 | 0.399 | 0.892 | 0.791 |
| 19 | base | 91 | `fttfkkk7` | 25 | 3.5e-05 | 1.0e-05 | 0.768 to 0.748 | 0.405 | 0.900 | 0.779 |
| 20 | critic-only | 91 | `q7ir4dv4` | 125 | 2.7e-05 | 7.9e-06 | 0.768 to 0.740 | 0.393 | 0.905 | 0.776 |
| 21 | gen-only | 91 | `5wkz0qov` | never | 0.0219 | 0.0986 | 0.768 to 0.737 | 0.389 | 0.902 | 0.756 |
| 22 | none | 91 | `5vlvrq2a` | never | 0.0247 | 0.0227 | 0.768 to 0.740 | 0.393 | 0.905 | 0.776 |
| 23 | staged-gen | 91 | `98kpri3a` | 125 | 4.2e-06 | 1.6e-06 | 0.768 to 0.768 | 0.398 | 0.899 | 0.775 |
| 24 | staged-crit | 91 | `egph5q7n` | 125 | 9.4e-04 | 0.0138 | 0.768 to 0.741 | 0.381 | 0.877 | 0.762 |
| 25 | lowlr | 91 | `og4lnjxs` | 100 | 0.0017 | 0.0040 | 0.768 to 0.776 | 0.408 | 0.907 | 0.780 |
| 26 | base-kl0 | 91 | `f1eh578v` | 50 | 4.1e-06 | 2.5e-06 | 0.768 to 0.712 | 0.375 | 0.895 | 0.739 |
| 27 | base-gp0 | 91 | `3l5oehl5` | 50 | 1.7e-05 | 5.2e-06 | 0.768 to 0.731 | 0.392 | 0.897 | 0.766 |
