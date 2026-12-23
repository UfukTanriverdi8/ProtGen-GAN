# ProtGen: GAN Repo Context for Claude Code

## Commands

### Environment Setup
```bash
# Required on every machine before running any script.
# MN5:  add to your SLURM job script
# Anzu: add to ~/.bashrc
export SOURCE_DIR=/gpfs/projects/etur29/ufuk                   # MN5 example
export SOURCE_DIR=/media/ubuntu/8TB/ufuk/protgen-gan/models     # Anzu example
# config.py resolves PROTBERT, ESMFold, and checkpoint paths from SOURCE_DIR.
# MN5 hostnames are auto-detected as a fallback if SOURCE_DIR is not set.
```

### Training (MN5, submit via SLURM)
```bash
sbatch slurms/long_10p_run.sh        # Seeded mode extended run
sbatch slurms/lr_full_run.sh         # Blind mode LR grid search

# Direct invocation (Anzu / local debugging)
python 10p_train.py --run_name debug_run --n_epochs 2 --batch_size 4
python fully_masked_train.py --run_name debug_run --n_epochs 2 --batch_size 4

# Fast test run (10k seqs, no ESMFold load, clean adversarial dynamics)
python 10p_train.py --run_name test-run --n_epochs 3 --batch_size 4 --n_critic 4 \
  --num_eval_sequences 20 --max_train_seqs 10000 --lambda_kl 0.0
# --num_eval_sequences 0  → skips ESMFold load entirely (~2.8GB VRAM saved); losses still log.
# --max_train_seqs N      → caps dataset to N sequences for faster epoch cycles.
# --iteration_fill_rate F → fraction filled per generation step (default 0.1 = 10 steps).
# --lambda_kl 0.0         → disables KL anchor; use for clean adversarial-only test runs.
```

### Generation (MN5)
```bash
# From a trained GAN checkpoint
python generate.py --ckpt_id <run_name>/epoch_<N> --num_full 5000 --num_seeded 5000

# From the fine-tuned ProtBERT baseline (no GAN training)
python generate.py --ckpt_id finetuned_protbert --num_full 5000 --num_seeded 5000
```

### Evaluation
```bash
sbatch slurms/mass_eval.sh                       # Batch structural eval (120k+ seqs)
python eval_sequences/check_duplicates.py        # Deduplication stats
python eval_sequences/prefilter_sequences.py     # Remove length >350, X tokens
python eval_sequences/build_csv_from_txt.py      # Aggregate generation outputs into CSV
```

### Tests
```bash
python tests/check_kl_identity.py   # run before trusting any change to compute_kl_anchor
```

---

## Repo Scope

This repository contains the GAN training, generation, and evaluation pipeline for ProtGen.
It does **not** yet include the ProtBERT fine-tuning code or the AlphaFold3 analysis pipeline.
Both will be integrated into this repo later.

---

## Project Overview

**ProtGen** is the working codename for this project. The final published name will be
something more original, TBD.

ProtGen is a de novo protein design system developed at Hacettepe University BioDataSciLab
(Prof. Tunca Doğan's group). The goal is to generate functional artificial protein sequences
that mimic the DNMT family (DNA methyltransferases), enzymes that catalyse cytosine
methylation, a key epigenetic regulator.

The generative backbone is a fine-tuned ProtBERT model integrated into a GAN-like architecture.
ProtBERT was fine-tuned in two successive stages before being used here:

1. Broad pre-training on ~600k EC 2.1.1 transferase sequences
2. Specialization on ~50k DNMT sequences (EC 2.1.1.37, IPR001525 domain)

The final fine-tuned checkpoint (dynamic masking, epoch 300 of stage 2) is the backbone
for both the generator and the critic in this repo.

---

## Architecture

### Generator
- A copy of the fine-tuned ProtBERT with no modifications.
- Takes a partially or fully masked sequence as input.
- At each iteration: runs ProtBERT forward, applies softmax, fills the top 10% most confident
  masked positions, re-masks the rest. Repeats until the sequence is fully filled.
- Token selection at each step is controlled by `temperature` in `models.py`.

### Critic
- A second copy of the fine-tuned ProtBERT with an added feedforward classification head (MLP).
- Trained to distinguish real DNMT sequences from generated ones.
- Uses WGAN-style loss.

### First-Epoch Freezing
- During epoch 1, both ProtBERT instances are frozen. Only the classification head trains.
- This warms up the head before the adversarial game starts, since the ProtBERT weights are
  already specialized but the head starts from random initialization.

---

## Training Modes

### Seeded Mode (`10p_train.py`)
- Dataset is split: half for the generator, half for the critic.
- Generator inputs: real sequences with 90% of tokens masked, leaving 10% as a seed.
- The seed provides context that guides generation from a partially known sequence.
- File naming convention: runs include `10p` or `nc8` (n_critic=8) in the name.

### Blind Mode (`fully_masked_train.py`)
- Critic trains on the entire dataset.
- Generator inputs: fully masked sequences of lengths sampled from the dataset distribution.
- No seed: the generator must produce a sequence from scratch.
- File naming convention: runs include `full` in the name.

---

## QoL 5: Both training scripts will be merged (decided)

`10p_train.py` and `fully_masked_train.py` are ~80% duplicate. Decision made (2026-05-14):
merge into a single script with a `--mode seeded|blind` flag before next training round.
Until merged, any bug fix must be applied to both files manually.

---

## File Structure

```
gan/
├── 10p_train.py, fully_masked_train.py   Seeded / blind training loops (see Training Modes)
├── generate.py                Inference from a checkpoint (full + seeded modes)
├── models.py                  Generator and Critic wrapping fine-tuned ProtBERT
├── loss.py                    Wasserstein loss + gradient penalty
├── config.py                  Path resolution from SOURCE_DIR (MN5 hostname fallback): PROTBERT_PATH,
│                              ESMFOLD_PATH, CHECKPOINT_DIR, PROTBERT_BASE
├── dataset.py                 Dataset/DataLoader: tokenisation, gen/critic split per mode
├── val_metrics.py             All evaluation metrics (pLDDT, TM-score, scAccuracy, PROGRES, pairwise TM, seq_similarity)
├── run_mass_eval.py           Batch evaluation orchestrator (120k+ sequences)
├── test_model_and_metrics.py  Import smoke test only, not a metric harness
├── ProteinMPNN/               Upstream clone (dauparas/ProteinMPNN), gitignored; clone separately on each
│                              machine; imported by val_metrics.py for scAccuracy
├── data/                      dnmt_full.txt (all seqs), dnmt_gen.txt / dnmt_critic.txt (~50% splits),
│                              dnmt_unformatted.txt (raw); file_formatter.py, test_data.py
├── tests/                     check_kl_identity.py: KL(P‖P)=0 identity + negative control for compute_kl_anchor
├── eval_sequences/            Post-generation tooling (build_csv_from_txt, check_duplicates, prefilter_sequences,
│                              merge_csv, check_mass_eval_results); raw_out_120k_generation/ = raw .txt outputs,
│                              120k_eval/ = raw → prefiltered → final CSVs
├── slurms/                    MN5 job scripts (training, LR/n_critic grids, generate_samples, mass_eval, env_smoke_test)
│   ├── sweeps/                Array jobs searching for a winner (lambda_kl p1/p2) → docs/sweeps/
│   └── investigations/        Diagnostic array jobs answering a question, not a winner → docs/investigations/
├── investigations/            Analysis scripts that read results of diagnostic jobs (critic_collapse/, critic_backbone_grid/, unfreeze_diagnostic/); results/ holds their saved output
├── validation/                visualize.ipynb, pdbs/reference/ (DNMT3A reference), test_pdb/ (metric outputs)
├── outputs/                   SLURM stdout/stderr logs (git-tracked)
├── envs/                      protgen-gan-env-v2.yml is the only valid spec (Py 3.12, PyTorch 2.5.1, CUDA 12.1);
│                              *-export.yml are migration backups; not for use
└── docs/                      HISTORY, TODO, INFRASTRUCTURE, GIT_WORKFLOW, ENV_MIGRATION, GENERATOR_GRADIENT_FIX,
                               RUN_DOCUMENTATION; runs/ sweeps/ investigations/ hold per-run, per-sweep,
                               per-question writeups (see RUN_DOCUMENTATION.md)
```

---

## Evaluation Metrics (implemented in `val_metrics.py`)

All structural analysis uses ESMFold to predict structure from sequence first.

| Metric | Description |
|--------|-------------|
| `pLDDT` | ESMFold structure prediction confidence score (0–1). Filter threshold: >= 0.8 |
| `scAccuracy` | Self-consistency: send sequence → ESMFold → ProteinMPNN → alignment score between original and re-predicted sequence |
| `progres` | Structural similarity to a reference DNMT protein. Previously used as a filter (>= 0.9) but **shown to be a poor predictor of DNA-SAM binding**. Do not use as a hard filter |
| `pairwise TM-score` | Diversity metric: TM-score between each generated sequence pair |
| `seq_similarity` | Sequence similarity to reference DNMT. Filter threshold: <= 0.35 |

### Pre-AF3 Filter (current best practice, based on evaluation findings)

```python
(df['length'] <= 300) &
(df['plddt'] >= 0.8) &
(df['seq_similarity'] <= 0.35)
# Note: progres and scaccuracy intentionally excluded; see findings below
```

Also applied before custom metrics: remove sequences with length > 350 and sequences
containing the `X` amino acid token (unknown residue, problematic for ESMFold/AF3).

---

## Key Evaluation Findings (from pre-fix runs)

These findings are based on seeded mode results only (blind mode was collapsed due to the bug):

- **progres and scAccuracy are poor predictors of DNA-SAM binding.** The best 4 surviving
  sequences (5.27–6.68 Å) came from `batch1_relaxed` where both filters were removed.
  Sequences with high progres scores did not outperform those without.
- **All 9 unique survivors came from seeded mode.** Blind mode contributed zero meaningful
  sequences, consistent with total mode collapse.
- **Lead candidate:** sequence `2508_len279` from `full_nc8_lrgen_5e-5_lrcrit_5e-4` (seeded),
  RMSD 5.425 Å to reference DNA-SAM binding site. Structurally validated by a chemistry
  professor. Secondary structure similar to DNMT-3a with hydrophilic interactions for SAM binding.
  The scAccuracy filter had excluded it before the relaxed-filter batch recovered it (last bullet).
  It ranks second only by raw distance, behind `2405_len258`.
- **Top-scoring by raw distance:** sequence `2405_len258` from `10p_nc8_lrgen_5e-6_lrcrit_5e-5`
  (seeded), RMSD 5.272 Å, the true minimum across the eval set, but not yet structurally
  validated or run through MD simulation, unlike `2508_len279` above.
- **30 sequences returned AF3 errors** and remain unevaluated; they are potential candidates.
- **scAccuracy >= 0.3 filter in 120k batch excluded `2508_len279`** (5.425 Å RMSD) before the
  relaxed-filter batch recovered it. Don't use scAccuracy as a hard filter.

---

## Hyperparameter Search History

Best configurations after searching n_critic values 1, 2, 4, 8, 12 and learning rates for both gen and critic:

**Seeded Mode best LR combinations (lr_gen, lr_crit):**
- `5e-6, 5e-5`
- `5e-5, 5e-4`

**Blind Mode best LR combinations:**
- `1e-5, 5e-5`
- `5e-5, 5e-4`

Current standard: `n_critic = 8`, first epoch frozen.

> Note: all of these runs were conducted under the argmax bug and with a static generator.
> Hyperparameter behaviour may have changed with the `torch.multinomial()` fix and again with
> the gradient-flow fix (`docs/GENERATOR_GRADIENT_FIX.md`), which gave the generator adversarial
> signal for the first time. Re-validation recommended.

> **No seed was pinned until 2026-07-31** (`--seed` flag). Every comparison above, plus every
> hyperparameter sweep before that date (including lambda_kl Phases 1/2), ran with unseeded
> randomness as an unquantified confound. Treat pre-2026-07-31 "best config" conclusions as
> suggestive, not confirmed. See TODO 20 and `docs/sweeps/lambda-kl-sweep-2026-07.md`.

---

## Infrastructure

### Key Documents
- `docs/INFRASTRUCTURE.md`: per-machine hardware (Anzu GPU/VRAM inventory) and the MN5 packed env. Read before suggesting batch sizes/configs.
- `docs/HISTORY.md`: full project narrative. Read before suggesting experiments or judging what's been tried.
- `docs/TODO.md`: full TODO list with item history (CLAUDE.md keeps only the open-item index). Read before picking up or closing an item.
- `docs/GIT_WORKFLOW.md`: two-remote git flow and wandb offline sync, with agent notes at the bottom.
- `docs/GENERATOR_GRADIENT_FIX.md`: how the generator gets adversarial gradient (soft embeddings, KL anchor, embedding-space gradient penalty), explained from first principles, with run results, failure tripwires and open risks. Read before touching `models.py`, `loss.py`, or the training scripts on that issue.
- `docs/ENV_MIGRATION.md`: Python 3.8 → 3.12 / PyTorch 2.4.1 → 2.5.1 migration. Read before touching env files or diagnosing version errors.
- `docs/RUN_DOCUMENTATION.md`: convention for `docs/runs/`, `docs/sweeps/`, `docs/investigations/`. Read before starting a run/sweep and to write up results.

### Claude Code Automation (`.claude/`)
Hooks (`.claude/settings.json`) protect `.env` and the env yml, ask before `git push mn5`/force-push, and block
training runs without an inline `CUDA_VISIBLE_DEVICES`. Skills: `slurm-job`, `pre-submit`. Subagent
`wandb-run-reviewer` documents one synced wandb run into `docs/runs/` (no ranking or comparison; that's done inline).

| Environment | Purpose |
|-------------|---------|
| **Anzu** | Hacettepe BioDataSciLab GPU server (Ubuntu). Used for eval runs, debugging, smaller experiments. SSH access. |
| **MareNostrum5 (MN5)** | BSC supercomputer, thousands of H100s. Used for large GAN training runs and AF3 evaluation. **No internet access**; files transferred via SCP (upload) and SFTP (download). |

### Environment (MN5 packed conda env)
The `protgen-gan` env (`envs/protgen-gan-env-v2.yml`) is identical on Anzu and MN5. On MN5, activate with
`source /gpfs/projects/etur29/ufuk/envs/protgen-gan/bin/activate`, **not** `conda activate`, and never mix the
two (deactivation silently fails; use a fresh shell). `progres` DB files must be rsynced from Anzu, not downloaded.
Details: `docs/INFRASTRUCTURE.md` → MN5 packed conda environment.

### Git Workflow
Two remotes: `origin` (GitHub) and `mn5` (MN5 repo). MN5 has no internet, so Anzu/local mediates.
Flow, safety checks and conflict handling: `docs/GIT_WORKFLOW.md`.

**Commit messages:** never add a `Co-Authored-By: Claude` (or any Anthropic/Claude attribution)
trailer to commits in this repo, regardless of default tooling conventions.

**Scoped `chore` prefixes** for non-code artifacts that don't warrant `feat`/`fix`:
- `chore(slurm)`: new or edited SLURM job scripts (`slurms/**`)
- `chore(run-logs)`: `.out`/`.err` logs pulled from MN5 into `outputs/`

### Secrets (`.env`)
Copy `.env.example` to `.env` and fill in real values (`WANDB_API_KEY`, `WANDB_MODE`). `.env` is
gitignored and never committed. It must exist independently on every machine that runs training
(Anzu, MN5), since `git push`/`pull` won't carry it. SLURM scripts load it via
`set -a; source "$SLURM_SUBMIT_DIR/.env"; set +a`, which auto-exports every var without needing
any parsing library.

### wandb Workflow on MN5
MN5 has no internet: runs are logged offline, staged in `wandb/departure/` on MN5 once finished, pulled to
Anzu with the `get-mn5-wandb-runs` / `get-mn5-logs` aliases, then `wandb sync`ed. A human with MN5 SSH access
runs these steps. Full 6-step flow (including mapping folders to runs): `docs/GIT_WORKFLOW.md` → wandb Sync Workflow.

### Evaluation Frequency
The evaluation frequency inside the training loop should be dynamic and proportional to
`n_critic`, since dataset distribution is split dynamically per epoch. Static every-250-batch
evaluation is no longer appropriate.

---

## TODO

Full list with history: `docs/TODO.md`. **Item numbers are permanent.** Never renumber or reuse them; other
docs, SLURM comments, `wandb_tags` and commit messages cite them. Mark resolved in place (✅) in that file.

Open items:
- 5 Verify blind-mode diversity (1k-seq generation test) · 6 Re-run the 30 AF3-error sequences
- 7 Validate `2405_len258` (5.272 Å); no full 120k re-run without the scAccuracy gate yet
- 8/9 Retrain 2–3 epochs on best hyperparams, then full large-scale generation + eval
- 10 Uniform top-k sampling · 15 Reconsider fixed 50% remask fraction
- 11 Critic hard/soft embedding mismatch (`compute_confidence_metrics` instrumentation in place, unused so far)
- 16 Validate blind mode under the gradient fix · 17 Straight-through: implement as fallback or drop
- 22 Held-out critic validation exists for `10p_train.py` only · 23 Re-evaluate eval pipeline (ProTrek, ESMFold2)
- 24 Bare gradient-flow-only run (no KL anchor, no GP) as a clean baseline

---

## Research Context

- **Lab:** Hacettepe University BioDataSciLab, Prof. Tunca Doğan
- **Conferences:** ISMB/ECCB 2025 (Liverpool, poster), HIBIT 2025 (Istanbul, poster)
- **Collaborators:** Karaca Lab (İzmir), which provided DNA-SAM distance metric and 7 Å threshold
- **DNMT dataset:** 52,637 curated sequences from UniProtKB/Swiss-Prot, IPR001525 domain
- **Target metric for functional interaction:** at least one DNA-SAM distance <= 7.25 Å
  (relaxed from the original 7.0 Å threshold used by Karaca Lab)
