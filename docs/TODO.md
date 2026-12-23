# TODO

Moved out of CLAUDE.md (which keeps a short index of open items).

> Item numbers are permanent once assigned. They are never renumbered or reused, even after
> full resolution. Other docs (`docs/runs/`, `docs/investigations/`, `docs/sweeps/`), SLURM
> script comments, `wandb_tags`, and git commit messages cite items by number, and a
> renumber would silently break all of them. Mark an item resolved in place (✅ prefix) or fold
> its prose into `docs/HISTORY.md`. Don't remove or renumber it.

1. ~~Fix BUG 2~~ ✅ Fixed (2026-06-19)

2. ~~Gradient-flow fix (Stages 0 to 2)~~ ✅ Done (2026-06-26). gen_grad_norm
   instrumentation, soft embeddings, GP rewrite, embed-the-real, KL anchor all implemented.
   Next: run seeded-mode training and validate dynamics (gen_grad_norm > 0, kl_loss stable).

3. ~~Fix remaining bugs (3 to 6)~~ ✅ Fixed (2026-06-19)

4. ~~Add the uniqueness metric (QoL 1)~~ ✅ Fixed (2026-06-19). QoL 2 and 3 also done.

5. Verify blind mode diversity: run a small generation test (e.g. 1k sequences) and
   confirm unique sequence count is well above ~1 per length now that multinomial is in place.

6. Re-run the 30 AF3 error sequences: these are unevaluated potential candidates.

7. ✅ 2508_len279 recovered from the scAccuracy filter (5.425 Å RMSD, chemist-validated).
   Still open: a full 120k re-run without the scAccuracy gate never happened at scale; only
   an ad hoc 52-sequence batch was. Also open: `2405_len258` (5.272 Å, the true minimum in the
   eval set) has never been chemist- or MD-validated. It is likely higher priority than the re-run.

8. Retrain 2-3 epochs on best hyperparams: once the gradient path is fixed, assess whether
   training dynamics change meaningfully before committing to a full large-scale retrain.

9. Full new large-scale generation and evaluation: after confirming the fixes work.

10. Explore uniform top-k sampling: suggested by Gökay (lab member). Sample uniformly from
    the top-k most probable tokens instead of proportionally from the full distribution. Similar
    to EvoDiff. Avoids near-zero probability tokens while keeping diversity. Optionally make k
    adaptive based on critic feedback (widen when critic says fake, narrow when it says real).
    Worth evaluating against `torch.multinomial` after the gradient path is fixed.

11. Critic hard/soft embedding mismatch: critic only ever trains on hard embeddings but
    scores a 50% hard / 50% soft blend during generator updates; possible confidence-inflation
    reward-hack, not yet observed but not ruled out. Full writeup and proposed diagnostic:
    `docs/GENERATOR_GRADIENT_FIX.md`, section "Open risks / caveats".
    Instrumentation added (2026-08-21): `compute_confidence_metrics` (`models.py:182`)
    logs `gen_max_prob`/`gen_entropy` at remasked positions on every generator-update step,
    wired into both training scripts, which makes this risk measurable. No run has used it yet.

12. ~~KL identity test~~ ✅ Done (2026-07-22). `tests/check_kl_identity.py` confirms
    `compute_kl_anchor` plumbing is correct (KL(P‖P)=0 + negative control).

13. ~~`mask_token_id` consistency~~ ✅ Done (2026-07-22, commit `718e446`). Confirmed `=4`
    everywhere it's used; `generate.py`'s hardcoded-default gap fixed.

14. ~~Pin temperature per run~~ ✅ Done (2026-07-24, gap in `generate_fake_sequences` closed
    2026-07-30): `--temperature` CLI flag replaced per-step randomization. Detail: `docs/HISTORY.md` Phase 6.

15. Reconsider the fixed 50% remask fraction: `models.py:136` TODO. The λ=0.01 run's
    gentle decline (progres 0.92 to 0.87, pairwise_tm 0.75 to 0.64 over 3 epochs) raises whether
    that's an early-training transient or a structural rate issue tied to the fixed fraction.

16. Validate blind mode under the gradient fix: Stage 3 validation (item 2) covered
    seeded mode only. Blind mode is documented as higher mode-collapse risk and was never
    stable pre-fix, so this gap is real.

17. Decide whether to implement straight-through: the doc and the code now agree on K=1
    with no straight-through (`docs/GENERATOR_GRADIENT_FIX.md` section 3.4). The 2026-08-21
    check confirmed `compute_soft_embeds` (`models.py:121-179`) does one soft blend in a single
    forward pass, with no multi-step loop and no hard-forward/soft-backward commit. Open:
    implement it as the fallback for the hard/soft mismatch or confidence inflation (item 11),
    or drop it.

18. ~~lambda_kl sweep~~ ✅ Done, reproduced twice (Phase 1/2 on 2026-07-26, retried
    2026-07-31 after fixing an unrelated seed-pinning bug, see item 20). Winner:
    `lambda_kl=0.05`. It beat `0.005` on 3/4 quality metrics and kept `gen_grad_norm` healthy
    after critic saturation in both the original and retry runs, while `0.005` showed
    contradictory dynamics between its two runs (persistent saturation and a weak gradient
    originally, no persistent saturation and wild gradient spikes on retry). Usable checkpoint:
    `/gpfs/projects/etur29/ufuk/gan-checkpoints/kl-sweep-p2-retry-kl0.05/epoch_15/`. Full
    per-phase design, all metric numbers, and the MN5 disk-quota checkpoint-save failure that
    hit the original Phase 2 run: `docs/sweeps/lambda-kl-sweep-2026-07.md`.

19. ✅ Checkpoint storage bloat fixed (2026-08-21): both training scripts gained
    `--save_optimizer_state` (off by default) and `--keep_last_n_checkpoints` (default 1, prunes older `epoch_N/`).

20. ✅ Critic saturation investigated (2026-08-21): `critic_loss` pinned at `5.0000` is genuine
    degenerate collapse, universal across `lambda_kl` and `lambda_gp` (0 to 10). `lambda_kl` only affects
    post-collapse stability (`0.05` flat, `0.005` unstable at epoch 12). The cause is unknown. The collapse
    starts within about 100 steps after the unfreeze. Follow-ups: `docs/investigations/critic-saturation-diagnostic-2026-08.md`,
    `docs/investigations/lambda-gp-diagnostic-2026-08.md`.
    Trigger found (2026-12-22, 9 arms x 3 seeds): the collapse starts when the critic ProtBERT unfreezes.
    It happens with a frozen generator, with no gradient penalty and with no KL anchor, and never happens
    when the critic ProtBERT stays frozen. The reason is still unknown. See
    `docs/investigations/unfreeze-diagnostic-2026-12.md`.
    Where it breaks (2026-12-23): in the critic ProtBERT backbone. All tokens in a sequence end with the same
    vector, and the head cannot recover. The CLS choice is not the cause. See
    `docs/investigations/critic-collapse-inspection-2026-12.md`.
    Grid of critic backbone configurations (2026-12-23): the backbone survives only at a learning rate of
    1e-6 or lower, and those critics do not learn. Warmup, top-layer training and clipping do not fix it. See
    `docs/investigations/critic-backbone-grid-2026-12.md`. Open: rates between 1e-6 and 1e-5, a better head on a
    frozen backbone, adapters (LoRA).

21. ~~wandb `config` field empty for offline runs~~ ✅ Fixed (2026-07-31, commit `85c1a8e`):
    hyperparameters now passed via `wandb.init(config={...})`. Trail: `docs/sweeps/lambda-kl-sweep-2026-07.md`.

22. No validation loss existed, only training loss (raised 2026-07-31). Neither script holds
    out data (`get_dynamic_dataloaders` splits by *role*, re-shuffled per epoch). Structural metrics are
    held-out for the generator but say nothing about whether the *critic* generalizes.
    Implemented for the critic, `10p_train.py` only (2026-08-20): `--holdout_size` (default 200)
    carves a seeded holdout from `dnmt_full.txt` before the per-epoch reshuffle; `--holdout_eval_fakes`
    adds fresh generator output for real/fake symmetry. Holdouts are *nested* across different
    `--holdout_size` at the same `--seed`, so keep `--holdout_size` constant across a sweep when comparing `holdout_*`
    metrics. Not done: `fully_masked_train.py` (item 16). Design rationale and caveats:
    `docs/investigations/critic-saturation-diagnostic-2026-08.md`, section "Held-out critic validation: implementation notes".

23. Re-evaluate the evaluation pipeline itself (from 24 Jul 2026 notes, not previously
    tracked). The current metric set (`pLDDT`/`scAccuracy`/`progres`/`pairwise TM`/
    `seq_similarity`) was chosen a long time ago. Consider alternatives, ProTrek in
    particular plus ESMFold2, to see whether they'd give a more reliable quality/functional
    signal than the current set, especially given `progres`/`scAccuracy` are already known to be
    poor predictors of DNA-SAM binding (see Key Evaluation Findings in CLAUDE.md). Not yet scoped;
    needs a look at what ProTrek outputs and whether it's a drop-in replacement or
    additive.

24. Run bare gradient-flow-only training (no KL anchor, no GP): decided 2026-08-24.
    `critic_loss` lands within a few thousandths of exactly `5.0000` for every `lambda_kl`
    value tested (item 20). That match is suspicious, and it could come from an error in the
    loss/GP calculation instead of architectural collapse. Strip training back to the
    bare gradient-flow fix, both stabilizers removed, and observe raw adversarial dynamics as
    a clean baseline before trusting further diagnostics built on the current loss formulation.
    See `docs/HISTORY.md` Phase 6 (final paragraphs) for the reasoning.
