# Critic Collapse Inspection

- Run date: 2026-12-22. Report written 2026-12-23.
- Question: Where in the critic does the collapse happen, and does the choice to read the CLS vector play a role?
- Status: Answered. The collapse sits in the ProtBERT backbone of the critic. The CLS choice has little effect. We do not know which training step starts the collapse.

## Short answer

In the collapsed critic, all residues in a sequence have the same vector by layer 5. The CLS vector is identical for every sequence from layer 24 on. The head still works, but it receives the same input every time, so it gives the same score. The weights moved only 0.2% to 2.4% from the start, and this small change was enough to break the backbone.

The choice to read the CLS vector is not the cause. Before any GAN training, the CLS vector separates real from fake sequences almost as well as the mean of the residue vectors. After the collapse, the mean of the residue vectors is also identical for every sequence. Mean pooling does not prevent it.

## Background

The previous report (`docs/investigations/unfreeze-diagnostic-2026-12.md`) found that the critic collapses when its ProtBERT starts to train. It left two questions open. One is whether the critic summarizes sequences poorly from the start. The other is where in the critic the signal disappears. Two analyses in this report answer them.

The critic has three parts. The backbone is ProtBERT, with 30 transformer layers that give each token a vector. The critic keeps only the vector at position 0, called the CLS vector. The head is a small network of four linear layers with ReLU between them. It turns the CLS vector into one score.

Two kinds of fake sequences appear below. Seeded fakes have 90% of the residues of a real sequence masked, and the generator fills them in. The critic trains on these. Blind fakes have all residues masked. The holdout evaluation in `10p_train.py` uses these.

## Design

### Analysis A: CLS vector or mean of residue vectors

This analysis uses the ProtBERT as it is before GAN training (`dynamic-finetuned-protbert`). It does no training. The script samples three groups of 1000 sequences from `data/dnmt_full.txt`. The first group is real. The second group provides seeds for seeded fakes. The third group provides the lengths of blind fakes. The starting generator fills the masks with the same loop as training (fill rate 0.1, temperature 1.0).

For each sequence, the script builds four summaries: the CLS vector, the mean of the residue vectors, the amino acid composition, and the length. It measures two things.

- Spread between real sequences. This shows how much a summary differs from sequence to sequence.
- Separation of real from fake. A logistic regression (a simple linear classifier) tries to tell real from fake on 70% of the data. The score is the AUC on the other 30%. An AUC of 0.5 means no signal, and 1.0 means perfect separation. The script repeats this on 5 random splits. A control with shuffled labels checks that the classifier does not invent signal.

### Analysis B: checkpoint inspection

This analysis opens three saved critics. All three are from the unfreeze diagnostic, at the end of epoch 8.

- `base` seed 89. Both ProtBERT parts unfroze at epoch 2, and the critic collapsed.
- `gen-only` seed 89. The critic ProtBERT stayed frozen, and the critic did not collapse.
- `staged-crit` seed 90. The critic ProtBERT unfroze at epoch 4. It collapsed, and the score std rose again in epoch 8.

The probe set has 600 sequences: 200 real, 200 seeded fakes and 200 blind fakes. The fakes come from the starting generator. Every critic sees the same 600 sequences as plain tokens, with the model in evaluation mode. The script measures four things.

- Relative spread. This is the mean distance of the vectors to their centroid (the average vector), divided by the mean length of the vectors. A value of 0 means all vectors are identical. A value near 1 means the vectors are very different from each other. The script computes it for the CLS vector between sequences, and for the residue tokens inside one sequence (called token spread).
- Attention evenness. This is the entropy of the attention weights, divided by the entropy of perfectly even attention. A value of 1.0 means every token gets the same weight.
- Head activity. For each ReLU layer of the head, the share of units that switch on for at least one probe sequence.
- Weight change. This is the size of the difference between the weights of the critic and the starting weights, divided by the size of the starting weights.

Layers and blocks use two numbering systems. In the activation tables, layer 0 is the embedding output. Layer N is the output of the Nth transformer layer, for N from 1 to 30. In the weight tables, blocks are numbered 0 to 29 as in the code. The output of block k is layer k+1.

A layer-restore test puts the starting weights back into part of the collapsed critic. It then measures the spread on the first 100 real sequences. This shows which blocks cause the collapse.

## Results of analysis A

The CLS vector and the mean of the residue vectors both carry a strong length signal. A linear model reads the length from them with an R2 of 0.77 and 0.73. The CLS vector has more effective dimensions (17.2 against 10.4). Effective dimensions tell how many directions carry the variation.

| Summary | Mean cosine between sequences | Relative spread | Effective dimensions | R2 of length |
|---|---|---|---|---|
| CLS vector | 0.845 | 0.388 | 17.2 | 0.77 |
| mean of residue vectors | 0.754 | 0.469 | 10.4 | 0.73 |
| amino acid composition | 0.928 | 0.261 | 5.0 | 0.12 |

Real and seeded fake sequences are hard to separate with any summary. Real and blind fake sequences are easy to separate.

| Summary | Real vs seeded fake | Real vs blind fake |
|---|---|---|
| CLS vector | 0.603 +- 0.013 | 0.957 +- 0.004 |
| Mean of residue vectors | 0.638 +- 0.019 | 0.971 +- 0.007 |
| Amino acid composition (20 numbers) | 0.594 +- 0.006 | 0.804 +- 0.015 |
| Length only (1 number) | 0.511 +- 0.014 | 0.485 +- 0.014 |
| Control: shuffled labels, mean vectors | 0.506 +- 0.010 | 0.464 +- 0.056 |

The mean of the residue vectors separates seeded fakes slightly better than the CLS vector (0.638 against 0.603). The gap is about two standard deviations. Both summaries separate blind fakes well (0.957 and 0.971). Length alone separates nothing (0.51), and the shuffled-label control stays near 0.5.

## Results of analysis B

### The backbone loses all differences between tokens

In the starting model, the residue tokens inside a sequence have clearly different vectors. In the collapsed `base` critic, this spread falls from 0.81 to 0.07 at layer 5, and it is 0.000 from layer 17 on. At the same time, attention becomes even in every layer from layer 4 on. Even attention averages all tokens, so the tokens become more alike in the next layer. This effect is called over-smoothing.

| Layer | Token spread, start | Token spread, collapsed | CLS spread, start | CLS spread, collapsed | Attention evenness, start | Attention evenness, collapsed |
|---|---|---|---|---|---|---|
| 1 | 0.94 | 0.88 | 0.07 | 0.07 | 0.83 | 0.83 |
| 3 | 0.91 | 0.67 | 0.07 | 0.15 | 0.45 | 0.72 |
| 4 | 0.83 | 0.50 | 0.07 | 0.24 | 0.53 | 0.96 |
| 5 | 0.81 | 0.07 | 0.15 | 0.14 | 0.26 | 0.99 |
| 6 | 0.98 | 0.02 | 0.05 | 0.04 | 0.22 | 0.97 |
| 10 | 0.96 | 0.01 | 0.11 | 0.04 | 0.30 | 1.00 |
| 17 | 0.93 | 0.00 | 0.15 | 0.07 | 0.53 | 1.00 |
| 24 | 0.89 | 0.00 | 0.18 | 0.00 | 0.36 | 1.00 |
| 30 | 0.81 | 0.00 | 0.35 | 0.00 | 0.34 | 1.00 |

The CLS spread between sequences also falls to 0.000 from layer 24 on. From layer 7 on, the spread of the mean of the residue vectors equals the CLS spread to three digits in every layer. This agrees with all tokens sharing one vector. The CLS vector is not special in the collapsed critic.

### The head still works

| Critic | Head units that ever switch on (ReLU layers 1 / 2 / 3) | Mean score, real sequences | Score std, real sequences | Real scored above seeded fake | Real scored above blind fake |
|---|---|---|---|---|---|
| base seed 89 (collapsed) | 0.59 / 0.45 / 0.50 | -0.37820 | 0.00000 | 0.489 | 0.495 |
| staged-crit seed 90 (collapsed, then partly active) | 0.37 / 0.62 / 0.70 | +0.01071 | 0.03198 | 0.519 | 0.550 |
| gen-only seed 89 (backbone frozen) | 0.71 / 0.43 / 0.44 | +0.13798 | 0.02605 | 0.476 | 0.318 |

The `base` critic gives the score -0.37820 to every one of the 600 probe sequences, with a std of 0.00000. Between 45% and 59% of the head units still switch on, so the head is not dead. It receives the same input every time. The last two columns give the share of real-fake pairs in which the real sequence gets the higher score. The critic loss rewards a higher score for real sequences, so a working critic is above 0.5. The `staged-crit` critic has a score std of 0.032, but its scores are close to chance (0.52 and 0.55). The `gen-only` critic is alive. It is at chance on seeded fakes (0.48). On blind fakes it scores real above fake in only 32% of pairs, so it prefers the fakes. The probe fakes come from the starting generator, and this critic trained against a generator that kept changing.

### The weights barely moved

The relative weight change of the collapsed `base` critic is between 0.2% and 2.4% for every block. Block 0 changed most (2.4%). By parameter type, the bias of the value projection changed most (2.6%). The weights of the value projection changed by 1.5% and the weights of the attention output by 1.3%. The weights of the query and key projections changed by 0.7%. The `gen-only` critic has a weight change of exactly 0 in every block, which confirms that its backbone stayed frozen. No weights are NaN.

### Several groups of blocks can erase the signal

| Starting weights put back into | base seed 89: CLS spread | base seed 89: token spread | staged-crit seed 90: CLS spread | staged-crit seed 90: token spread |
|---|---|---|---|---|
| Nothing restored | 0.000 | 0.000 | 0.076 | 0.000 |
| Embeddings only | 0.000 | 0.000 | 0.067 | 0.000 |
| Block 0 only | 0.000 | 0.000 | 0.027 | 0.000 |
| Blocks 0 to 24 | 0.004 | 0.001 | 0.338 | 0.552 |
| Blocks 25 to 29 | 0.000 | 0.000 | 0.001 | 0.000 |
| Blocks 5 to 29 | 0.004 | 0.000 | 0.294 | 0.049 |
| Blocks 1 to 29 | 0.243 | 0.530 | 0.369 | 0.807 |
| Everything (the starting model) | 0.380 | 0.811 | 0.380 | 0.811 |

For `base`, putting the starting weights back into one block or one group of blocks does not revive the critic. This holds for blocks 0 to 24 and for blocks 5 to 29. Two groups can each erase the signal when the rest of the model is healthy. These are blocks 0 to 4 with the embeddings, and blocks 25 to 29. Only blocks 1 to 29 bring back about two thirds of the spread. The CLS spread rises to 0.243 (start: 0.380), and the token spread to 0.530 (start: 0.811).

For `staged-crit`, restoring blocks 1 to 29 brings back almost the full starting spread (0.369 and 0.807). In this critic, blocks 0 to 4 do most of the damage. The saved backbone is still over-smoothed. The tokens inside a sequence have a spread of 0.00 from layer 20 on, and attention is even in nearly every layer.

## What the two analyses show together

1. The critic starts with a usable but weak signal. A linear classifier separates real from seeded fakes with an AUC of 0.60 to 0.64. The CLS vector costs a little against mean pooling and has no sign of being the main problem.
2. Training the critic ProtBERT at these settings destroys the signal in the backbone. The change in the weights is small. In the broken state all tokens have the same vector, attention is even, and the head gets a constant input. A small change in the weights is enough to reach this state, and the `base` critic stayed in it for seven epochs.
3. The damage is spread over the early and the late blocks. The restore test does not say whether a fix that changes only the top or only the bottom of the network works. We have not tested one.
4. The `base` critic did not recover. In `staged-crit`, the score std came back, but real sequences score above fakes in only 52% and 55% of pairs, which is close to chance.

## Other findings

- The holdout evaluation in `10p_train.py` uses blind fakes (`generate_fake_sequences` in `val_metrics.py`). The critic trains on seeded fakes. So the holdout gap measures a different task from the training task. The conclusions of the unfreeze diagnostic still stand, because the training loss and the score std showed the same collapse. The holdout gap is a weaker measure than that report suggests.
- The critic update in `10p_train.py` does not clip gradients. The generator update clips at norm 1.0. We did not test whether clipping the critic gradient matters.

## What this report does not show

- Each critic has one seed. The layer-restore test covers two critics.
- We only have the checkpoints from the end of epoch 8. We do not know at which batch the backbone broke or whether the break was sudden or slow. The training curves say that the score std collapses within about 25 to 150 batches of the unfreeze.
- The probe fakes come from the starting generator. At epoch 8 the generator had changed. The generator update passes soft embeddings through the critic, and this test used plain tokens.
- The relative spread has one weakness. If all vectors share one very large part, the spread looks small even when small differences remain. The vector norms in the early layers are similar to the starting model. So this does not explain the drop, but we did not rule it out for every layer.
- We do not know why the weights move to the broken state. Our ideas are a learning rate that is too high, the missing warmup, and the missing gradient clipping. None of them is tested.

## Next step

The grid of training configurations ran on MN5 on 2026-12-23. It tested learning rates, warmup, training only the top layers, and gradient clipping for the critic backbone. See `docs/investigations/critic-backbone-grid-2026-12.md`. The backbone survived only at a learning rate of 1e-6 or lower, and those critics did not learn.

## Files

- `investigations/critic_collapse/check_cls_vs_mean_pooling.py` runs analysis A. Results are in `investigations/critic_collapse/results/cls_vs_mean_pooling.json` and `.log`.
- `investigations/critic_collapse/inspect_critic_checkpoints.py` runs analysis B. Results are in `investigations/critic_collapse/results/inspect_critic_checkpoints.json` and `.log`.
- The three critic checkpoints were copied from MN5 (`/gpfs/projects/etur29/ufuk/gan-checkpoints/unfreeze-diag-<arm>-s<seed>/epoch_8/`) to `/media/ubuntu/8TB/ufuk/protgen-gan/inspect-ckpts/` on Anzu. They are not in the repository.
- Both scripts must run from the repository root with a free GPU pinned inline. The commands are in the header of each script.
