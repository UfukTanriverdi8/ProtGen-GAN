# protgen-gan - Entire History

Reconstructed from the meeting logs, code commits, and documentation of the project.  
Last Updated: 24 December 2026

This document records every major architectural decision, what each phase taught, and every significant bug discovered. It is written as a research narrative because the reasons for each change and their consequences matter more than the list of changes.

The project does not yet have a formal published name. "protgen-gan" is the working codename.

## Background and Motivation

This project is developed at Hacettepe University BioDataSciLab under Prof. Tunca Doğan, started in the summer of 2024 as a TUBITAK STAR internship and continued as voluntary research. The goal is to generate functional artificial protein sequences that mimic the DNMT family (DNA methyltransferases), enzymes that catalyse cytosine methylation and whose misregulation is linked to cancer and developmental disorders.

The core idea was to combine a fine-tuned protein language model with a GAN-like adversarial architecture, in which a critic pushes the generator toward sequences that look like real DNMT proteins. The alternatives were designing proteins by hand or sampling directly from a pretrained model.

The project was presented as a poster at ISMB/ECCB 2025 in Liverpool and at HIBIT 2025 in Istanbul. A TUBITAK 2224-B grant supported conference attendance. The Karaca Lab in İzmir served as an external collaborator, providing the DNA-SAM distance metric and the 7 Å threshold used as the final functional filter.

## Phase 1: ProtBERT Fine-tuning (September - October 2024)

The backbone chosen for the whole project was ProtBERT, a masked protein language model based on the BERT architecture pretrained on general protein datasets. The decision was to fine-tune it in two successive stages before using it in the GAN.

Stage 1: Broad enzyme pre-training. ProtBERT was fine-tuned on a large-scale enzyme dataset of approximately 600,000 sequences derived from EC 2.1.1 transferases (methyltransferase-like enzymes broadly), filtered by mean ± 2×std over sequence lengths to remove outliers. The intent was to give the model a strong methyltransferase context before narrowing to the specific target family.

Stage 2: DNMT specialization. The stage 1 checkpoint was then further fine-tuned on approximately 50,000 sequences corresponding to EC 2.1.1.37 (DNA cytosine-5-methyltransferase), sourced from UniProtKB/Swiss-Prot entries annotated with the IPR001525 domain.

Fixed vs dynamic masking. ProtBERT's original pretraining used a fixed 15% masking rate. During fine-tuning, a dynamic masking scheme was tested alongside it: at each training step the mask fraction was sampled from a mixture of Beta(6,6) and Beta(8,2) distributions, yielding an expected masking rate of approximately 58%. The dynamic scheme produced similar performance to fixed masking but was chosen because it better matched de novo generation, where the model would later need to fill in heavily masked sequences.

Both stages ran for 300 epochs each. Checkpoints were selected based on F1, accuracy, and loss: epoch 200 from the fixed-mask run and epoch 260 from the dynamic-mask run were used to seed stage 2, and after stage 2 evaluation the epoch 300 dynamic-mask checkpoint was selected as the GAN backbone.

### Fine-tuning details (verified from scripts, checkpoints and W&B, 2026-12-24)

The GAN backbone `dynamic-finetuned-protbert` is bit-identical (same sha256) to `saved-final-300` in `/media/ubuntu/8TB/ufuk/protgen-gan/protbert_finetune_checkpoints/dynamic/` on Anzu. That checkpoint is the final stage 2 model of the dynamic-mask run. The fine-tuning code is outside this repository.

| | Stage 1 | Stage 2 |
|---|---|---|
| Start | `Rostlab/prot_bert` | stage 1 checkpoint at epoch 260 (`saved-260`) |
| Data | about 600k EC 2.1.1 sequences, `/home/ufuk/protgen/data/mt_data/` | `data/new_dnmt/`: 47,378 train and 5,264 validation sequences |
| Epochs | 300 | 300 |
| Batch size | 8 | 32 |
| Learning rate | 5e-5 (Trainer default), linear decay to about 0 (1.3e-8 at the end) | 8e-6, linear decay to 0 |
| Precision | fp16 | fp16 |
| Masking | dynamic, see below | dynamic, see below |
| Where it ran | Anzu and MN5 | MN5 |
| Script | `/home/ufuk/protgen/dynamic_masked_training/finetune_dynamic_masking.py` | `mn5_28_09_2025_backup/finetuning/resume_dynamic_masked_run.py` with `dynamic_masked_run.sh` (backup folder on the 8 TB disk) |
| W&B run (project `ProtBERT Fine Tuning`) | `dynamic-masked-run` (`s5xcv9wh`) | `new-dynamic-run` (`8gww9p3f`) |

The masking code is `dynamic_masked_training/dynamic_data_collator.py`. For every batch it draws one masking rate: with probability 0.75 from Beta(6,6) (mean 0.5), otherwise from Beta(8,2) (mean 0.8), so the mean is about 0.575. It subclasses the Hugging Face `DataCollatorForLanguageModeling`, which never masks special tokens and computes the loss only at masked residues. So the `[CLS]` position (position 0) never received a direct training signal in either stage. The critic reads exactly that position (see `docs/investigations/critic-collapse-inspection-2026-12.md`).

`dnmt_full.txt` (52,642 sequences), the real data of the GAN, is the stage 2 train and validation sets together. The earlier `old_dnmt` set (about 50k sequences) was not used for the final model. The fixed-masking variants (15%) are in `fixed_masked_training/` and in W&B (`fixed-run-total`, `new-fixed-run`). They are not the final model.

Training curves:
- Stage 1 evaluation accuracy rose from 0.49 (loss 1.62) at epoch 1 to 0.822 (loss 0.632) at epoch 240, 0.821 (loss 0.682) at epoch 260 and 0.833 (loss 0.806) at epoch 300. The final training loss is 0.14, well below the evaluation loss.
- Stage 2 training loss fell from 1.99 to 0.36. The evaluation loss was lowest at epoch 118 (0.789) and ended at 1.058 at epoch 300, which is 34% above its minimum. Evaluation accuracy plateaued at about 0.78. Only the last 10 epochs were saved (`save_total_limit=10`), so no stage 2 checkpoint near the best evaluation loss exists.

Consequences for the GAN, none of them tested yet:
- The final model is overfit to its training data. The GAN's real sequences are the sequences it trained on for 300 epochs, and the generator, a copy of this model, may reproduce them when it gets 10% of the residues as a seed. This may explain why real sequences and fakes are hard to tell apart (AUC 0.60 to 0.64 for a linear classifier on frozen features).
- The critic backbone is a copy of this model, and it is fragile under training (`docs/investigations/critic-backbone-grid-2026-12.md`).

## Phase 2: Initial GAN Architecture (October - December 2024)

With the fine-tuned ProtBERT checkpoint in hand, GAN development began.

Architecture decisions. Two copies of the fine-tuned ProtBERT were used, one as the generator and one as the critic. The generator uses its ProtBERT instance as-is, with no modifications. The critic augments its ProtBERT backbone with a feedforward classification head (a 4-layer MLP) to score sequences as real or fake. The training framework is WGAN-GP (Wasserstein GAN with gradient penalty).

Generation approach. The generator does not produce a sequence in a single forward pass. Instead it works iteratively: it starts from a masked sequence, runs ProtBERT to get logit predictions for all masked positions, keeps the top 10% most confident predictions, re-masks the rest, and repeats until the sequence is fully filled. The rationale is that building on the most confident predictions first yields more coherent sequences than filling randomly.

Two training modes were defined:

Seeded mode (also called 10p mode) splits the dataset in half: one half for generator training, one for the critic. Generator inputs are real sequences with 90% of their tokens masked, leaving 10% as a "seed" that guides generation. The seed provides biological context.

Blind mode (also called full mode) gives the critic the entire dataset. The generator receives a fully masked sequence of a length sampled from the dataset distribution and must produce a sequence from scratch with no seed.

Early training instability. The initial GAN training runs were highly unstable. Loss values were erratic, not converging to any meaningful value. Early investigations focused on gradient clipping (later removed), the loss function formulation, and ensuring the generation loop was producing varied outputs. wandb logging on MN5 was also problematic because MN5 has no internet access, requiring a manual offline-sync workflow via SFTP to Anzu.

First-epoch freezing. An early architectural decision was to freeze both ProtBERT instances during the first epoch and train only the classification head. Because the ProtBERT backbones were already heavily fine-tuned for DNMT specificity, their weights were well-optimized. The classification head started from random initialization and would produce garbage feedback to the generator if used immediately. Freezing ProtBERT during epoch 1 lets the classification head warm up before the adversarial game starts.

The DrugGEN paper from the same lab (Nature Machine Intelligence 2025) provided relevant lessons during this phase. DrugGEN is a GAN-based de novo drug design system using graph transformers. Key transferable lessons: WGAN-GP is a known implementation trap worth verifying carefully; tracking uniqueness and novelty metrics throughout training rather than just loss would catch mode collapse early; transformer depth of 1 was optimal in DrugGEN and deeper backbones tend to be less stable.

## Phase 3: Training Stabilization and Hyperparameter Search (January - June 2025)

With a stable training loop established, the focus shifted to finding good hyperparameters. A formal sweep was not feasible for a model of this size, so combinations were tested manually.

n_critic search. The n_critic parameter controls how many critic update steps are taken per generator step. Values of 1, 2, 4, 8, and 12 were tested. n_critic=8 was found to be optimal and became the standard setting. With n_critic=8, the dataset was split dynamically at the start of each epoch such that 8/9 of the DNMT dataset went to the critic and the remaining 1/9 to the generator.

Learning rate search. With n_critic fixed at 8, learning rate combinations were tested across both modes. After extensive testing the best configurations identified were:

Seeded mode: (lr_gen=5e-6, lr_crit=5e-5) and (lr_gen=5e-5, lr_crit=5e-4).
Blind mode: (lr_gen=1e-5, lr_crit=5e-5) and (lr_gen=5e-5, lr_crit=5e-4).

Evaluation frequency. Evaluation had been running every 250 batches statically, but with the dynamic dataset splitting tied to n_critic, 250 batches were often not reached within an epoch. The evaluation frequency needed to be made dynamic and proportional to n_critic and the actual batch count per epoch.

Evaluation metrics implemented. The in-training evaluation pipeline grew over this period to include pLDDT (ESMFold structure prediction confidence), scAccuracy (self-consistency: the sequence goes through ESMFold and then ProteinMPNN, and the output is aligned back to the original), Progres (structural similarity to a reference DNMT protein), and pairwise TM-score diversity. Sequence similarity to a reference DNMT was also tracked as a filter metric.

Training behavior observed. Across all runs, a consistent pattern emerged. Seeded mode: loss starts at reasonable values (around 4-5), critic loss collapses to near zero within a few steps and stays there, structural metrics like pLDDT oscillate between roughly 0.65 and 0.72 without clear improvement. Blind mode: structural metrics behave similarly to seeded mode, but loss is much more unstable, frequently hitting the 200-300 range in both positive and negative directions.

At the time, this behavior was attributed to the difficulty of GAN training in general. In retrospect, these loss curves were entirely explained by the two major bugs described later.

## Phase 4: Large Scale Evaluation (August - November 2025)

After extensive training experiments without finding runs with significant structural metric improvement, the decision was made to move to large-scale generation and downstream evaluation with AlphaFold3.

Checkpoint selection. Six representative conditions were selected for large-scale generation: four of the best GAN checkpoints (two seeded mode, two blind mode, with the best LR configurations from the search) and two baselines (the fine-tuned ProtBERT with no GAN training, and the base ProtBERT with no fine-tuning).

Generation. For each of the six conditions, 5,000 sequences were generated in seeded mode and 5,000 in blind mode, treating the GAN as an inference pipeline. This produced 10,000 sequences per condition, 60,000 total in the first batch.

Pre-AF3 filtering. Before AlphaFold3 analysis, sequences were filtered by length (≤300), pLDDT (≥0.8), Progres (≥0.9), scAccuracy (≥0.3), and sequence similarity (≤0.35). This reduced 60,000 sequences to a few hundred candidates.

AlphaFold3 on MN5. AF3 inference was set up on MareNostrum5. The analysis used AF3 co-folding of each generated protein sequence with DNA and SAM (the cofactor involved in methylation). Rather than relying only on ipTM and pTM scores, a DNA-SAM binding distance metric was calculated: the distance between the SAM molecule and the DNA in the folded structure. The Karaca Lab threshold: at least one distance value below 7 Å for the interaction to be considered meaningful. This was later relaxed to 7.25 Å to increase candidate count.

First evaluation batch results. From 60,000 sequences after filtering and AF3 analysis, a small number of survivors emerged. All seeded mode. Blind mode contributed zero meaningful sequences, consistent with the later-discovered mode collapse from the argmax bug.

Second evaluation batch. A second batch of 120,000 sequences was generated from the same checkpoints. The pre-AF3 filter was relaxed: Progres was removed as a filter criterion after it became clear it was a poor predictor of DNA-SAM binding proximity. scAccuracy was kept at ≥0.3. This produced 404 additional sequences for AF3 analysis, of which 8 returned errors.

Key finding about Progres and scAccuracy. The best surviving sequences (DNA-SAM distances of 5.27-6.68 Å) came from the relaxed-filter batch where both Progres and scAccuracy filters were removed. Sequences that passed strict Progres ≥ 0.9 did not outperform those that did not. This established that AlphaFold3 co-folding with binding distance is the only reliable functional filter, and Progres/scAccuracy should not be used as hard gates.

Survivors. Across both evaluation batches, 9 unique sequences survived the full pipeline. All 9 came from seeded mode. The lead candidate was sequence 2508_len279 from the full_nc8_lrgen_5e-5_lrcrit_5e-4 checkpoint, with a DNA-SAM binding distance of 5.425 Å. This sequence was structurally validated by an external chemistry professor who confirmed DNMT-3a-like secondary structure with preserved hydrophilic interactions for SAM-mediated methylation. The true minimum distance in the eval set, 5.272 Å, actually belongs to a different sequence, 2405_len258 from the 10p_nc8_lrgen_5e-6_lrcrit_5e-5 checkpoint, which has not gone through chemist structural review or MD simulation. 30 AF3 error sequences from the 120k batch remain unevaluated and are potential candidates.

One unexpected finding. One of the 9 survivors came from the fine-tuned ProtBERT baseline, not from any GAN checkpoint. This was uncomfortable, as the expectation was that the GAN training would outperform the baseline. In retrospect, given the bugs described below, this outcome was inevitable.

## Phase 5: Bug Discovery (March 2026)

March 2026 was when the three most consequential bugs in the project were discovered, invalidating approximately 8 months of training runs.

### Bug 1: Argmax / Temperature Bug (models.py)

Discovery. While analyzing why the 120k evaluation batch produced only 2 AF3 survivors despite 404 sequences entering the pipeline, it was found that 393 of the 731 total AF3-evaluated sequences were identical copies of the same sequence. All came from blind mode. Further investigation revealed that blind mode had only ever produced 2 distinct sequences across all its output.

Tracing back through the generation pipeline to the txt output files confirmed the duplicates were not a CSV-building artifact; they were present in the raw generation output. The source was in `models.py`, inside `Generator.generate()`:

```python
# The broken line:
confidence, predicted_ids = probabilities.max(dim=-1)
```

Temperature was applied to logits, softmax was run to produce a probability distribution, and then `.max()` was called, which is pure argmax and ignores the probability distribution. Temperature had been inert for every run since the project started.

Consequences. The generator was always operating at temperature=0, picking the single most confident token at every step with no randomness. In blind mode, where the only input is a fully masked sequence of a given length, this meant every sequence of the same length was filled identically. Blind mode produced exactly one sequence per length bucket. Seeded mode accidentally produced diversity only because different seeds produced different logit distributions: the 10% seed was doing all the diversity work.

During GAN training, the critic was consistently seeing the same small set of fake sequences repeating. It quickly memorized them, critic loss collapsed to near zero in a few steps, and no meaningful adversarial dynamic ever developed.

Fix. Replace `.max(dim=-1)` with `torch.multinomial()` so token selection is sampled from the probability distribution. Temperature then actually controls sampling diversity as intended.

### Bug 2: Gradient Penalty Bug (loss.py)

Discovery. Identified during a code audit around the same time. In `compute_gradient_penalty()`, the interpolated embeddings were passed to the critic, but the critic's `dim==3` branch at the time skipped the ProtBERT transformer entirely and went straight to the classification head:

```python
elif input_data.dim() == 3:  # Embeddings
    last_hidden_state = input_data  # No transformer, no attention
```

The gradient penalty is supposed to enforce the Lipschitz constraint on the actual critic function. The actual critic function during training is: token IDs go through the full ProtBERT transformer (30 layers of attention), then the classification head, which gives the score. The GP was enforcing the constraint on a different path: raw interpolated embeddings go straight to the classification head. These are completely different functions. The theoretical guarantees of WGAN-GP (stable training, meaningful Wasserstein distance estimate) depend on the GP constraining the correct function. They were not.

A secondary issue in the same function was `attention_mask = torch.ones(interpolates.size()[:2])` treating all padding positions as real content during the GP computation.

Fix. Rewrite `compute_gradient_penalty()` to interpolate at the embedding layer and then pass through the full ProtBERT transformer before the classification head. Pass the actual attention masks from both real and fake sequences and compute a joint mask for the interpolated input. Zero out gradient contributions at padding positions before computing the gradient norm.

### Bug 3: Generator Gradient Flow (Architectural Issue)

Discovery. Identified during the same code audit period. This is the most fundamental issue in the project and the one with the longest history.

The generator's `generate()` method returns `input_ids`, a `torch.long` tensor of discrete integer token IDs. In the generator update step of both training scripts:

```python
fake_data = generate_fakes_for_batch(...)   # returns torch.long
fake_scores = critic(fake_data, ...)
g_loss = generator_loss(fake_scores)
g_loss.backward()
gen_optimizer.step()
```

When `backward()` runs, it traces the computation graph back through the critic's layers, but then hits the integer `input_ids` and stops. Integer indices are not differentiable: you cannot ask "how much did choosing token 203 rather than token 202 affect the loss?" because 203 and 202 are not adjacent on a continuous scale. PyTorch cannot propagate gradient through a discrete lookup index.

The consequence is that `generator.protbert` receives a gradient of exactly zero on every generator update step. The only effect of `gen_optimizer.step()` is AdamW weight decay, which slowly erodes the fine-tuned weights. The generator was never trained adversarially. Every sequence ever generated came from the fine-tuned ProtBERT in whatever state it happened to be in, so GAN training epochs were irrelevant to generation quality.

This also explains why the best candidate (2508_len279) came from a GAN checkpoint but is structurally equivalent to what a fine-tuned ProtBERT would produce, because it is exactly that.

Why it was not caught earlier. The argmax bug was masking this bug completely. With argmax, the critic was seeing a tiny fixed set of repeating fake sequences. It memorized them immediately, critic loss went to zero, and loss curves looked stable. The loss curves that would have revealed the gradient bug (a generator that never improves, an oscillating critic, no adversarial dynamic) were hidden behind the degenerate behavior caused by argmax. Even if gradients had been flowing, the argmax fakes were so repetitive that the gradient signal from a saturated critic would have been near zero anyway.

Fix. Replace discrete integer passing with a soft embedding pass-through during generator update steps. Instead of calling `generate()`, take the raw float logits from ProtBERT, apply softmax to get a probability distribution, and compute a weighted average over the embedding matrix:

```python
logits = generator.protbert(input_ids=masked_input_ids, attention_mask=attention_mask).logits
soft_probs = F.softmax(logits / temperature, dim=-1)
embedding_matrix = critic.protbert.bert.embeddings.word_embeddings.weight
soft_embeds = soft_probs @ embedding_matrix
fake_scores = critic(soft_embeds, attention_mask=attention_mask)  # uses dim==3 branch
g_loss = generator_loss(fake_scores)
g_loss.backward()  # gradient flows all the way back to generator weights
```

This preserves a continuous differentiable path from the loss back to the generator's weights. The `generate()` method for actual sequence output is unchanged: discrete token selection is still used when producing sequences for evaluation.

### Additional Critical Bugs (April 2026)

Beyond the three major bugs above, a Claude Code audit of the full codebase identified several additional issues. The most consequential:

BUG 4 (CRITICAL): `compute_gradient_penalty` called with wrong signature in both training scripts. `loss.py` was updated to accept `real_mask` and `fake_mask` parameters, but the calling code in `10p_train.py:328` and `fully_masked_train.py:317` was never updated. Will crash at runtime with `TypeError`.

BUG 5 (CRITICAL): `calculate_plddt_scores_and_save_pdb` returns a tuple `(avg_score, scores_list)` but both training scripts treat it as a scalar and log it directly to wandb. Every pLDDT metric in every training run was logged as a tuple, not a float. All training pLDDT metrics in W&B are garbage.

BUG 7 (Significant): `fully_masked_train.py` sets the attention mask during generation to exclude `[MASK]` tokens. Should exclude `[PAD]` tokens instead. Masking out `[MASK]` tokens prevents ProtBERT from attending to those positions as context, which is the opposite of what bidirectional attention needs.

A handful of smaller issues (a dead temperature variable in evaluation sampling, an
NaN guard immediately overwritten by an unsafe average, and noisy default debug logging)
were also found and fixed in the same audit.

## Current State of Knowledge

After the bug audit, this is what the project knows:

What the fine-tuned ProtBERT can do. It can generate DNMT-like sequences that pass structural evaluation and, in 9 cases, survive the full AlphaFold3 co-folding pipeline with functional binding distances. The best candidate has been independently validated by a structural chemistry expert.

What the GAN has done so far. It has achieved nothing, because the generator has never been adversarially trained. The critic trained successfully against a static, collapsed generator, but that training was useless because the critic's learned knowledge was never fed back into the generator.

What the hyperparameter search found. The best LR combinations and n_critic values were identified, but all of this search was conducted without a functioning GAN. The hyperparameter behavior may change after the gradient fix is applied.

What the evaluation pipeline found. Progres and scAccuracy are poor predictors of DNA-SAM binding proximity and should not be used as hard filters before AF3. The only reliable functional filter is AF3 co-folding with binding distance. The 7.25 Å threshold is appropriate.

## Infrastructure Notes

The project runs across three environments:

Local machine is used for development, code editing, and light testing.

Anzu is the Hacettepe BioDataSciLab GPU server (Ubuntu, multiple GPUs). Used for mid-scale evaluation runs, debugging, and as a staging point for MN5 transfers.

MareNostrum5 (MN5) is the BSC supercomputer with thousands of H100s. Used for large GAN training runs and AlphaFold3 evaluation. MN5 has no internet access: files are uploaded via SCP and downloaded via SFTP. W&B runs are logged offline on MN5 then downloaded to Anzu and synced from there.

The Git workflow uses a two-remote setup: GitHub as origin, MN5 local repo as a second remote. Because MN5 cannot reach GitHub, changes are synced through local machine or Anzu as an intermediary.

## Phase 6: Bug Fixes and Gradient-Flow Resolution (June - July 2026)

With all nine bugs catalogued, the fixes were carried out in priority order. BUG 4
(wrong gradient-penalty call signature) and BUG 5 (pLDDT tuple logged instead of a
float) were fixed first, since both were runtime-breaking or silently corrupting every
logged metric. Bugs 6-9 (dead temperature variable in evaluation, wrong attention mask
in blind mode, an overwritten NaN guard, and noisy debug logging) followed. A
uniqueness-ratio metric was added to `run_evaluation()`. The check is cheap enough that it
would have caught the argmax bug (Bug 1) on the first run, had it existed then.

The generator gradient-flow fix (Bug 3) was implemented in three stages: instrumenting
`gen_grad_norm` to confirm the zero-gradient problem before touching anything, then
soft embeddings with the real sequences embedded through the same matrix and the
WGAN-GP gradient penalty rewritten to interpolate in embedding space, then a KL anchor
against a frozen reference ProtBERT to prevent the generator from reward-hacking the
critic. An initial version of the KL anchor computed its comparison on a fully-revealed
sequence, which is out-of-distribution for an MLM model and caused `kl_loss` to
oscillate wildly (89-1236 across a 5-epoch run); this was fixed by re-masking 50% of
the completed sequence before scoring, which brought `kl_loss` down to a stable 0-4
range. Two reference runs (`xwres3cz`, `ydsjq9f4`) confirmed `gen_grad_norm > 0` and
stable `kl_loss` for the first time in the project's history. The generator was
finally receiving adversarial gradient. A standalone identity test
(`tests/check_kl_identity.py`) independently verified the KL anchor's implementation
via `KL(P‖P) = 0` plus a perturbed-weights negative control, so the check does not
depend on the training curves.

Alongside the gradient-flow work, the environment was migrated from Python
3.8/PyTorch 2.4.1/CUDA 11.8 to Python 3.12/PyTorch 2.5.1/CUDA 12.1
(`docs/ENV_MIGRATION.md`), packed with `conda-pack` and deployed identically to both
Anzu and MN5 by 2026-07-17. Generation temperature, previously randomized every step,
was pinned to a fixed `--temperature` flag to remove a confounding variable ahead of
hyperparameter comparisons.

The 2026-07-24 pin only reached the training-loop generation path
(`compute_soft_embeds`/`generate_fakes_for_batch`/`generate_fake_batch`); it missed
`generate_fake_sequences` in `val_metrics.py`, which `run_evaluation()` uses to produce the
sequences behind every quality metric (`plddt`/`scAccuracy`/`progres`/`pairwise_tm`/
`unique_ratio`). That function kept drawing a fresh `uniform(0.8, 1.2)` temperature every fill
step with no override parameter, so the entire lambda_kl sweep's quality metrics (both phases)
were measured under an uncontrolled random temperature. `gen_grad_norm`/`kl_loss`/`critic_loss`/
`generator_loss` were unaffected: they correctly used the pinned value throughout, so the
mechanistic case for `lambda_kl=0.05` stood. Closed 2026-07-30: `generate_fake_sequences` gained
a `temperature` parameter, and both training scripts now pass `args.temperature` through to it.

With the gradient path confirmed working but only validated over 3 epochs, the next
open question was `lambda_kl`: the KL anchor's weight had only ever been tested at one
value (0.01), and there was no evidence it was the right one, or that the gradient fix
would stay stable over a longer run. A two-phase `lambda_kl` sweep was run on MN5
(Phase 1: 5 epochs, five candidate values; Phase 2: 15 epochs, top two candidates) to
answer both questions at once before committing to a full-scale training run.

The sweep confirmed the gradient fix holds up at 15 epochs, with no NaNs and no mode
collapse, and settled on `lambda_kl=0.05` (Phase 2 reversed Phase 1's provisional
pick of 0.005, once the longer horizon showed 0.05 kept the generator's gradient
healthy after the critic saturated, where 0.005's did not). The sweep also exposed a
limitation: quality
metrics plateau almost immediately in every run regardless of epoch count or
`lambda_kl`, and the critic reliably saturates to a fixed loss value (`critic_loss`
pinned at exactly 5.000) in nearly every arm. `lambda_kl` determines whether the
generator's gradient survives that saturation, not whether the saturation happens.
Full design, results, and per-run data: `docs/sweeps/lambda-kl-sweep-2026-07.md`. Why
the critic saturates this way, and whether it rather than `lambda_kl` is the real ceiling
on generation quality, was open at this point and worth investigating before the
next full-scale run.

A retry of Phase 2 then surfaced a bigger problem: neither training script pinned any
random seed, so every run before 2026-07-31 (this sweep included) carried
unquantified run-to-run noise on top of whatever the hyperparameter was doing. This
was caught because re-running `lambda_kl=0.005` with identical settings produced
qualitatively different dynamics the second time. `lambda_kl=0.05` held up across two
independent unseeded runs, so it's still trusted, but every other historical
hyperparameter conclusion in this project (LR search, n_critic search) lacks that same
confirmation. A `--seed` flag (default 89) was added to fix this going forward.

Pinning the seed explained why runs disagreed with each other, but not why the
critic saturates at `critic_loss=5.000` in the first place, and there was still no
way to tell whether that saturation was genuine convergence (critic still discriminates
individual examples, means just converge) or degenerate collapse (critic stopped being
a function of its input at all), since only mean scores were ever logged, never their
variance. On 2026-08-20, held-out critic validation tooling was added to `10p_train.py`
to make that distinction checkable. A fixed slice of real sequences (`--holdout_size`,
default 200) is now carved from `dnmt_full.txt`'s pool at startup, before the per-epoch
dynamic gen/critic resplit ever sees it, using a dedicated seeded `torch.Generator`
rather than a persisted file, so it is reproducible across runs with the same `--seed` without
adding a second, independently-drifting data-split artifact (the codebase already has
one: `file_formatter.py`'s dead train/val split is independent from its
`dnmt_gen.txt`/`dnmt_critic.txt` split, so a revived `dnmt_val.txt` could silently
overlap `dnmt_critic.txt`). `run_holdout_eval()` scores this held-out set with the
critic in eval mode and logs both mean and std of its scores; a new `--loss_log_every`
flag surfaces the same mean/std breakdown on the training pool every N batches instead
of only three times per epoch, where it had been discarded after being computed every
single batch.

While implementing this, a second, unrelated bug was found: `mid_batch_idx` (meant to
trigger a mid-epoch evaluation point) had been silently unreachable for any
`n_critic >= 2` since its introduction. It was computed as `len(gen_dl) // 2`, but
`batch_number` (what it's compared against) only increments once per outer
critic-then-generator cycle, and each cycle consumes `n_critic + 1` gen-batches. Every
sweep run to date, including the entire lambda_kl sweep, only ever logged a
`"baseline"` point once at the very start of training and an `"end"` point once per
epoch, and the `"mid"` tag never fired despite the variable naming suggesting it did.
Fixed to compute against the actual outer-loop iteration count. `run_evaluation`'s
expensive structural pipeline (ESMFold/scAccuracy/progres/pairwise_tm) was deliberately
not reinstated at the mid-epoch trigger now that it can actually fire, to avoid
silently inflating per-epoch compute cost on every future sweep. Only the cheap
holdout scoring runs there.

The new tooling was verified with a 1-epoch, 200-sequence smoke test on Anzu: all new
fields log correctly, the `"mid"` tag fires, and values reproduce identically across
two independent runs with the same `--seed`. The question this tooling exists to
answer, whether score variance collapses in lockstep with `critic_loss` saturation,
still needed a real-scale run long enough to hit saturation.

That run came on 2026-08-20/21: the two Phase 2 finalists (`lambda_kl=0.005` and
`lambda_kl=0.05`) were re-run for 15 epochs each with the new holdout tooling enabled.
Both arms showed the same signature: real and fake score standard deviations collapsing
to ~1e-5-1e-6 within the first few epochs, on both the training pool and the held-out
set the critic never trained on. That rules out memorization as the explanation and
confirms `critic_loss` pinning at 5.000 is genuine degenerate collapse (the critic
becoming a constant function of its input), not benign convergence. Pulling the same
number across all nine runs from the original `lambda_kl` sweep showed the same pinned
value regardless of `lambda_kl`, so the collapse itself is architectural, not tied to
that hyperparameter; the pinned value equals `lambda_gp` (a constant-output critic pays the full penalty, `lambda_gp` × (0−1)²), so
whether `lambda_gp` also causes the collapse is untested.

What `lambda_kl` does change is what happens after collapse. The `0.05` arm stayed
flat and quiet for the full 15 epochs. The `0.005` arm, after the same initial collapse,
went through an unexplained instability episode around epoch 12: `gen_grad_norm`
spiked from a baseline near 0.1-0.5 up to 116, `kl_loss` spiked to 3.77, and
`generator_loss` never recovered, climbing from a healthy -0.073 at epoch 11 to +5.94
by epoch 15. This means the original sweep's case for `lambda_kl=0.05` was leaning in
part on critic-derived signal recorded while the critic was already collapsed, which is
weaker ground than assumed at the time. The comparison's sturdier legs turn out to be
the structural quality metrics, which stayed flat and comparable between arms, and this
newer stability result: `0.05` reliably keeps the generator's gradient usable after
collapse, `0.005` does not. Pulling `gen_grad_norm` across the full nine-run sweep
confirmed this as a dose-response relationship, not a two-point coincidence: the
gradient's median rises roughly nineteenfold from `lambda_kl=0` to `lambda_kl=0.1`,
entirely independent of `critic_loss`'s uniform saturation.

The same week, separately from the collapse question, a longer-standing open risk gained
instrumentation to actually check it: the critic only ever trains on hard (discrete-token)
embeddings but scores a 50/50 hard/soft blend during generator updates, and the generator
could in principle be exploiting that mismatch by inflating its own confidence to look
better to the critic, rather than genuinely improving. `compute_confidence_metrics` logs
`gen_max_prob`/`gen_entropy` at remasked positions on every generator-update step, wired
into both training scripts. No run has used it yet, so whether reward-hacking is actually
happening is still open; this only makes it measurable.

One loose thread: `critic_loss` landing within a few thousandths of exactly 5.000 for
every `lambda_kl` value tested is suspicious enough that it may not be pure
architecture; it could also be an error somewhere in the loss or gradient-penalty
calculation. The next step is to strip training back to the bare gradient-flow fix,
with the KL anchor and gradient penalty both removed, and see what adversarial dynamics
look like without either stabilizer layered on top, before trusting any further
diagnostics built on the current loss formulation.

## Phase 7: Why the Critic Collapses (August - December 2026)

The critic collapse found in Phase 6 became the main question of the project. Four investigations ran between August and December 2026. Each one ruled out a cause and narrowed the question. Their reports are in `docs/investigations/`.

The lambda_gp diagnostic (`lambda-gp-diagnostic-2026-08.md`) trained four arms with lambda_gp at 0, 0.1, 1 and 10 (MN5 job 44893327, seed 89, runs from 2026-08-21, report written in December). The critic collapsed in all four within about 100 steps after the epoch 1 to epoch 2 boundary, where both ProtBERT models unfreeze. In every arm the pinned critic loss ended at the value of lambda_gp, because a critic with a constant output pays the full penalty. So lambda_gp does not cause the collapse. The earlier lambda_gp=5 run `19y835y0` collapsed much later (about step 1820), and that is still unexplained.

The unfreeze diagnostic (`unfreeze-diagnostic-2026-12.md`) ran 9 arms with 3 seeds each on MN5 (job 50369370, 2026-12-21). The first submission (job 50352817) died within a minute on a temporary GPFS read error on MN5, before any training code ran, and the script now retries a run that fails in its first 5 minutes. The arms pulled apart the three changes at the epoch 2 boundary: the critic unfreeze, the generator unfreeze and the jump in critic learning rate. The critic collapsed whenever its own ProtBERT started to train, 25 to 288 batches later. It did not collapse when the critic ProtBERT stayed frozen. It still collapsed when the generator never trained, when the gradient penalty was off, and when the KL anchor was off. A jump in learning rate alone did not collapse it. After the collapse, only the KL anchor moved the generator, and no arm improved the structure metrics. The new flags `--critic_unfreeze_epoch`, `--gen_unfreeze_epoch` and `--critic_lr_after_warmup` and the gradient split metrics (`gen_grad_norm_adv`, `gen_grad_norm_kl`) come from this round. The round also showed that the holdout evaluation uses blind fakes while the critic trains on seeded fakes.

The critic collapse inspection (`critic-collapse-inspection-2026-12.md`, 2026-12-22) asked where in the critic the signal dies. A test on the starting model compared the CLS vector, the only vector the critic reads, with the mean of the residue vectors. The CLS vector separates real from fake almost as well (AUC 0.60 against 0.64 on the fakes the critic trains on). So the CLS choice is not the cause, and real sequences and training fakes are hard to tell apart in any case. An inspection of saved critics showed that in a collapsed critic all residues in a sequence have the same vector by layer 5, attention is spread evenly over all tokens, and the head receives the same input every time. The weights had moved by only 0.2% to 2.4%. Putting the starting weights back into part of the model did not revive it. The early and the late layers can each erase the signal on their own.

The critic backbone grid (`critic-backbone-grid-2026-12.md`, MN5 job 50439639, 2026-12-23) tested training configurations for the critic backbone, with 9 configurations and 3 seeds each. The collapse came faster as the backbone learning rate rose: 25 to 50 batches at 2e-4, 50 to 125 at 5e-5, 100 to 290 at 1e-5. At 1e-6 and 1e-7 the backbone survived, but it barely moved and the critic did not learn (real sequences scored above fakes in 42% to 59% of pairs, which is chance). Warmup saved one of three runs, training only the top layers did not prevent the collapse, and clipping the critic gradient did nothing useful. The score std alone missed one failure, so a collapse must be checked inside the critic as well.

The fine-tuning history added one more finding (see the fine-tuning details in Phase 1). The final model is overfit. Its evaluation loss in stage 2 was lowest at epoch 118 and rose by 34% by epoch 300, and the real sequences of the GAN are the sequences that the model trained on for 300 epochs. Both the weak signal between real and fake and the fragile backbone may come from this. This is untested.

The state at the end of 2026: the critic collapses when its ProtBERT trains at the learning rates used so far, and the settings that keep it alive do not let it learn. Open ideas: backbone rates between 1e-6 and 1e-5, a better head on a frozen backbone, small adapters (LoRA), and a critic that starts from the original ProtBERT. Two checks follow from the fine-tuning history: scoring only the 5,264 validation sequences that stage 2 did not train on, and a stage 2 that stops near epoch 118.
