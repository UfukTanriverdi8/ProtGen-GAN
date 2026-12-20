# Critic-Saturation Diagnostic

**Started:** 2026-08-20
**Question:** Does `critic_loss` saturating at exactly `5.0000` (`docs/TODO.md` item 20) reflect
genuine critic convergence, or degenerate collapse (the critic becoming a constant function
of its input) — and is whichever answer holds universal/architectural, or dependent on
`lambda_kl`?
**Status:** Core question answered. One mechanism (the epoch-12 instability in the
`lambda_kl=0.005` arm) remains only partially understood — flagged as a follow-up, not blocking.

## Design

The lambda_kl sweep (`docs/sweeps/lambda-kl-sweep-2026-07.md`) picked `lambda_kl=0.05` as the
winner using `gen_grad_norm`/quality metrics measured while `critic_loss` was already pinned
at `5.0000` in most arms — at the time, nobody could tell whether that pinning meant the
critic had genuinely converged (still discriminative, scores just stopped moving in aggregate)
or had degenerately collapsed (stopped being a function of its input at all, real and fake
alike mapping to the same scalar). If it's the latter, any part of the original winner
selection that leaned on critic-derived signal during that window is standing on an unreliable
foundation.

This became answerable once held-out critic validation and finer-grained loss/score logging
landed in `10p_train.py` (`--holdout_size`, `--loss_log_every`, item 22) — per-example score
variance (`*_score_std`) is what actually distinguishes the two explanations, since both
produce the same `critic_loss` aggregate.

Testing only `lambda_kl=0.05` would not have been enough: it couldn't distinguish "collapse is
universal/architectural, unrelated to `lambda_kl`" from "collapse is `lambda_kl`-dependent, and
the original sweep conclusion holds on firmer ground." Both of the sweep's Phase 2 finalists
(`lambda_kl=0.005` and `lambda_kl=0.05`) were re-run side by side, using the same fixed
hyperparameters as the original sweep (`n_critic=4`, `lambda_gp=5`, `lr_gen=5e-6`,
`lr_critic=5e-5`, `temperature=1.0`, `seed=89`, 15 epochs, `batch_size=8`), with
`--holdout_size 200` and `--loss_log_every 25` newly enabled.

---

## Runs involved

| Run | Purpose in this investigation | File |
|---|---|---|
| critic-saturation-diagnostic-kl0.005 (6v24i366) | lambda_kl=0.005 arm | docs/runs/critic-saturation-diagnostic-kl0.005_6v24i366.md |
| critic-saturation-diagnostic-kl0.05 (19y835y0) | lambda_kl=0.05 arm | docs/runs/critic-saturation-diagnostic-kl0.05_19y835y0.md |

## Findings

**Why `critic_loss` pins at exactly `5.0000`, mechanistically.** `loss.py`'s critic loss is
`-mean(real_scores) + mean(fake_scores) + lambda_gp * gradient_penalty`. If the critic
collapses to a constant function of its input, `mean(real_scores) ≈ mean(fake_scores)`, so the
first two terms cancel to ≈0. A constant function also has zero gradient with respect to its
input everywhere, so `gradient_penalty = mean((‖∇‖ - 1)²)` evaluates to `(0 - 1)² = 1`. With
`lambda_gp=5` in this diagnostic, that leaves `critic_loss ≈ 0 + 5·1 = 5.0000` — not an
emergent equilibrium, but the loss formula's arithmetic signature of a critic that has stopped
reacting to its input at all.

**Both arms show genuine degenerate collapse, not benign convergence.** In both runs,
`train_real_score_std` and `holdout_real_score_std` collapse to the ~1e-5–1e-6 order of
magnitude in lockstep with `critic_loss` pinning near 5.0000 (kl=0.05: from epoch 4–5 onward,
persisting to the end of the run; kl=0.005: epoch 2 through epoch 11). This is the per-example
variance signature that distinguishes "the critic ignores its input" from "the critic still
discriminates, its aggregate just stopped moving" — and it shows up on `holdout_real_score_std`
too, computed on sequences the critic never trained on, which rules out training-set
memorization as the explanation.

**The collapse itself is universal, not `lambda_kl`-dependent.** `lambda_kl` only appears in
the generator's loss (the KL anchor term) — it never appears anywhere in `critic_loss`. Both
arms collapse via the identical mechanism regardless of `lambda_kl`'s value, consistent with
this: whether collapse happens looks architectural (the pinned value is `lambda_gp`'s penalty on a constant critic; whether `lambda_gp` also causes the collapse is untested), not a consequence of the swept
parameter.

**What `lambda_kl` *does* change is what happens around the collapse.** The two arms diverge
sharply here:

- **`lambda_kl=0.05`**: stays in a flat, silent, persistently-collapsed state from epoch 5 all
  the way to epoch 15 (final `critic_loss` 4.99932, barely drifted). `gen_grad_norm`/`kl_loss`
  stay in their normal bounded bands the entire run, and `generator_loss` stays flat in a
  narrow -0.06 to -0.08 band throughout. The only anomaly in this arm at all: a single
  `critic_loss` spike to 165.7 at the epoch-2 checkpoint, resolved by epoch 3, unrelated to
  anything below.
- **`lambda_kl=0.005`**: after the same initial collapse (epoch 2–11), a real instability
  episode starts around epoch 12 (step ~6230) and is *not* present anywhere in the 0.05 arm.
  Onset-to-resolution timeline (raw full-resolution history, not epoch-boundary snapshots —
  the whole episode starts and mostly resolves inside two epochs):
  - `gen_grad_norm`: onset ~step 6233 (baseline ~0.1–0.5), climbs sharply, peaks at **116** at
    step 6647, resolved back to baseline (~0.1–0.4) by ~step 6900.
  - `kl_loss`: rises from step ~6240, peaks at **3.77** (step 6510, vs. ~0.1–0.3 baseline),
    settles by end of run to a new, higher-than-before baseline (~0.7–1.5) rather than
    returning fully to its pre-event level.
  - `critic_loss_step`: dips to a minimum of **4.44** at step 6458, recovers back to ~5.0 by
    step ~6918.
  - `train_real_score_std`: spikes to **0.0486** at step 6431, decays back to baseline
    (~0.002) by step ~6996.
  - `train_fake_score_std`: spikes to **0.0325**, but notably ~330 steps *later* than the real
    score std (peak at step 6816 vs. 6431) — decays back to baseline by step ~7149.
  - `holdout_real_score_std`: spikes to **0.0638** at step 6457, essentially simultaneous with
    the training-pool real-score spike — meaning the critic's own weights are moving during
    this window, not merely reacting to a shifted distribution of generated fakes.
  - A second, smaller echo of the same pattern recurs around step 7250–7300 before everything
    settles for the rest of the run.
  - **`generator_loss` does not recover.** Unlike every signal above, it climbs across four
    consecutive epoch-end checkpoints and never comes back down: epoch 11 (-0.073, healthy) →
    epoch 12 (-0.770) → epoch 13 (-1.644) → epoch 14 (+3.862) → epoch 15/final (+5.937), a sign
    flip that persists to the very end of training even while the training-loop signals above
    have gone quiet again.

**Ordering hints at a plausible (unconfirmed) mechanism.** The generator-side signals
(`gen_grad_norm`, `kl_loss`) start moving first (~step 6230–6250); the critic-side signals
(`critic_loss`, score-stds) follow ~100–200 steps later (~step 6330–6430). One hypothesis: a
collapsed critic gives the generator essentially zero adversarial gradient too (since
`generator_loss = -mean(fake_scores)` is uninformative if `fake_scores` are constant), so both
sides have been sitting in a near-zero-gradient regime for ~10 epochs. AdamW's second-moment
estimate would decay during that stretch, so when any real gradient signal reappears, the
normalized step gets amplified into an outsized update on the generator's weights — which then
produces genuinely different-looking fake sequences, "waking" the critic out of collapse by
confronting it with novel input for the first time in epochs. This is plausible and consistent
with the ordering, but **not independently confirmed** (e.g. by inspecting AdamW's `v` buffer
directly) — flagged as an open question, not a settled finding.

**Structural quality metrics show no relationship to any of this.** `plddt`, `scAccuracy`,
`progres`, `pairwise_tm`, and `unique_ratio` stay flat/noisy in both arms across the whole run,
uncorrelated with the saturation state, the epoch-12 event, or the `generator_loss` trend —
consistent with CLAUDE.md's existing finding that these metrics plateau early regardless of
what the adversarial dynamics are doing.

**No held-out fake-score data for either arm.** `--holdout_eval_fakes` was not set on either
run, so real/fake symmetry on the held-out set could not be checked here.

## Answer

**Genuine degenerate collapse, confirmed in both arms.** The std-collapse signature, present on
both training-pool and held-out real scores, rules out benign convergence. The collapse is not `lambda_kl`-dependent (`lambda_kl` appears nowhere in `critic_loss`), and the pinned value is `lambda_gp`'s contribution to `critic_loss`; the cause itself is untested and looks architectural — both arms collapse via the identical pathway.

**What *is* `lambda_kl`-dependent is downstream stability, not whether collapse occurs.**
`lambda_kl=0.05` produces a boring, stable, permanently-collapsed critic for the entire run.
`lambda_kl=0.005` produces the same initial collapse, then a genuine (partially unexplained)
instability episode around epoch 12 whose effects — specifically on `generator_loss` — never
resolve by the end of training.

**Implication for the original "0.05 wins" sweep conclusion**
(`docs/sweeps/lambda-kl-sweep-2026-07.md`): that conclusion was built partly on
`gen_grad_norm`/critic-derived signal measured while the critic was already collapsed in most
arms — this diagnostic confirms that signal really was degenerate during the measurement
window, in both re-tested arms. So the part of the original comparison that leaned on
critic-loss/`gen_grad_norm` dynamics is on weaker ground than assumed. The comparison's more
defensible legs are the structural quality metrics (which stayed flat and broadly comparable
between arms here too) and — newly, from this diagnostic — downstream stability: `0.05`'s flat,
uneventful trajectory versus `0.005`'s disruptive, still-partially-unresolved episode. `0.05`
isn't disproven as the better choice, but the evidentiary basis for preferring it should now
rest on those two legs, not on the original critic-derived dynamics.

## Addendum (2026-08-21): `gen_grad_norm` dose-response across all 9 KL-sweep runs

This investigation's Findings/Answer sections above are based on the two August diagnostic
re-runs (`kl0.005`, `kl0.05`, 15 epochs each, `--holdout_size` enabled). Pulling full-resolution
`gen_grad_norm` for all 9 original `lambda_kl` sweep runs (phase 1's five arms, phase 2's two
arms, and the phase 2 retry's two arms — none of which had `--holdout_size` instrumentation)
answers the "check whether other `lambda_kl` values reproduce the same pattern" bullet below,
and sharpens two of this doc's claims with numbers instead of qualitative description.

**`critic_loss` pins at ~5.000 in every one of the 9 runs, regardless of `lambda_kl`** (final
values ranging 4.9697–5.0027, all six-decimal-adjacent to the `lambda_gp=5` value fixed across
every run here) — confirming the collapse mechanism is universal across the full swept range,
not just the two arms re-tested in this diagnostic.

**`gen_grad_norm` median (phase 1, 500-sample full-resolution trace per arm) rises
monotonically with `lambda_kl`:**

| `lambda_kl` | 0 | 0.005 | 0.01 | 0.05 | 0.1 |
|---|---|---|---|---|---|
| `gen_grad_norm` median | 0.0 (79.4% exactly zero; nonzero floor ~1.7e-7) | 0.1615 | 0.1642 | 0.7255 | 1.3477 |

A ~19x spread in generator-gradient health across the swept range, entirely separate from
`critic_loss`'s uniform saturation — reinforcing this doc's core distinction between "does the
critic collapse" (no) and "does the generator retain a usable gradient after collapse" (yes,
`lambda_kl`-dependent).

**Reproducibility split confirmed quantitatively, not just qualitatively.** Across phase 1 /
phase 2 / phase 2 retry batches: `lambda_kl=0.05`'s `gen_grad_norm` median holds tight
(0.7255 → 0.8399 → 0.8377, roughly a 15% band), while `lambda_kl=0.005`'s swings by an order of
magnitude (0.1615 → 0.0703 → 0.8373). This is the same instability
`docs/sweeps/lambda-kl-sweep-2026-07.md`'s Phase 2 Retry Results section already flagged
qualitatively for `0.005`; this addendum adds the specific numbers behind it.

**Structural metrics (`scAccuracy`, `plddt_score`) show no relationship to `gen_grad_norm`
health across the full 9-run range.** `scAccuracy` stays within 0.3796–0.4062 and `plddt_score`
within 0.7381–0.7690 across a ~19x spread in `gen_grad_norm` median (excluding the `kl=0` outlier,
whose depressed `plddt_score` of 0.6698 is the one point where a structural metric does move —
consistent with `kl=0`'s near-total loss of generator gradient rather than with any smooth
trend: correlation across the other 8 runs is negative/flat, not positive). This is the same
"structural metrics plateau early" finding CLAUDE.md and this doc's Findings section already
state, now with the correlation checked directly against gradient health rather than against
epoch count.

## Next steps

- ~~Test whether `lambda_gp=5` is too strong~~ done (ran 2026-08-21, documented 2026-12-21), see
  `docs/investigations/lambda-gp-diagnostic-2026-08.md`. The critic collapsed at `lambda_gp` 0,
  0.1, 1, and 10 (`lambda_kl=0.05`, 8 epochs), so `lambda_gp` does not cause the collapse. The
  collapse starts within about 100 steps after the unfreeze, and its cause is still unknown.
- Directly test the AdamW post-flat-region-overshoot hypothesis for the epoch-12 event (e.g.
  log/inspect optimizer second-moment statistics, or compare against a different optimizer/eps
  setting) rather than leaving it as an inference from ordering alone.
- Re-run with `--holdout_eval_fakes` set to get real/fake symmetry on the held-out set.
- ~~Check whether other `lambda_kl` values reproduce the same pattern~~ — done, see addendum
  above: universal `critic_loss` collapse confirmed across all 9 runs; `gen_grad_norm` health
  is `lambda_kl`-dependent with a ~19x spread and a reproducibility split matching
  `lambda-kl-sweep-2026-07.md`'s existing note on `0.005`.
- ~~Update `docs/TODO.md` item 20 with this investigation's answer~~ done (2026-12-21).

## Held-out critic validation: implementation notes

Moved from `docs/TODO.md` item 22 (implemented 2026-08-20, `10p_train.py` only).

- `--holdout_size` (default 200) reserves that many sequences from `dnmt_full.txt`'s pool at load time,
  before `get_dynamic_dataloaders`'s per-epoch reshuffle ever sees them. The split is carved in-script
  via a dedicated seeded `torch.Generator` rather than a persisted file, so it stays reproducible across
  runs with the same `--seed` without adding a second, independently-drifting data-split artifact. The
  codebase already has one such artifact: `file_formatter.py`'s dead train/val split is independent from
  its `dnmt_gen`/`dnmt_critic` split, so a revived `dnmt_val.txt` could silently overlap `dnmt_critic.txt`.
- Because held-out indices are `perm[:holdout_size]` from a seeded permutation, two runs with the same
  `--seed` and same effective pool size (same `--max_train_seqs`) get *nested* holdout sets when
  `--holdout_size` differs: the smaller holdout is a prefix subset of the larger, not a disjoint set, and
  the sets are not identical. `holdout_*` metrics are therefore not directly comparable across arms with
  different `--holdout_size`; hold it constant across a sweep.
- Shrinks `10p_train.py`'s effective training pool by `holdout_size` relative to every prior run
  (<1% at the default against ~52k sequences); noted in the flag's `help=` text.
- `--holdout_eval_fakes` optionally also scores fresh generator output against the held-out set for
  real/fake symmetry.
- WGAN-GP `critic_loss` is unbounded, so a held-out version lacks the classic "val loss diverges from
  train loss" signature; it answers the same saturation question with a different-looking curve.
- Not done: `fully_masked_train.py` (blind mode) has no equivalent, deferred since blind mode isn't
  validated (TODO 16). The unified-script merge (QoL 5) was also deliberately not bundled in.
