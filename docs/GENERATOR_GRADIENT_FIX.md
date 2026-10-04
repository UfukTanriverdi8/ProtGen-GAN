# Generator Gradient Fix

How the generator started receiving adversarial gradient, why each piece of the fix
exists, and what to check when something looks wrong. The explanation starts from first
principles and does not assume you know differentiable relaxation techniques. Read it
before touching `models.py`, `loss.py`, or either training script in relation to this
issue.

What happened after the fix (the `lambda_kl` sweep, the critic saturation finding) lives
in `docs/HISTORY.md` Phase 6, `docs/sweeps/lambda-kl-sweep-2026-07.md` and
`docs/investigations/critic-saturation-diagnostic-2026-08.md`.

---

## The short version

For the first ~60 to 70 training runs (about 8 months), the generator never learned from
the critic. The generator hands the critic discrete token IDs, and PyTorch cannot send a
gradient through a discrete choice, so `g_loss.backward()` stopped at the critic's
embedding lookup. The "GAN" was a frozen sequence generator plus an improving classifier.

The fix has four parts, and each one exists because skipping it breaks something:

1. **Soft embeddings** give the loss a differentiable path back to the generator.
2. **Real sequences go through the same embedding operation**, so the critic cannot tell
   real from fake by format alone.
3. **A KL anchor** to a frozen copy of ProtBERT stops the generator from fooling the
   critic with sequences that are not proteins.
4. **The gradient penalty interpolates in embedding space**, where interpolation means
   something.

---

## 1. How PyTorch autograd works

PyTorch builds a computation graph as you do math on tensors. Every operation (add,
multiply, matmul, softmax) records what inputs it used and what output it produced. When
you call `loss.backward()`, PyTorch walks this graph in reverse and computes the
derivative of the loss with respect to every tensor that contributed to it. These
derivatives are **gradients**.

A gradient answers one question: "If I nudge this value slightly, how does the loss
change?" The optimizer (`AdamW`) uses gradients to push the weights in the direction that
reduces the loss.

Autograd only works on floating-point tensors, and only through differentiable
operations. If any link in the chain is non-differentiable, everything upstream of that
break receives zero gradient.

---

## 2. Where the gradient dies

### The intended flow

```
Generator produces fake data
        ↓
Critic scores fake data
        ↓
Generator loss computed from the critic's score
        ↓
loss.backward() sends gradients back through:
    Critic layers     ← gradients flow fine
        ↓
    Generator layers  ← generator learns to fool the critic
```

### What actually happened

```
Generator (ProtBERT) produces logits  →  [batch, seq_len, vocab_size] floats
        ↓
torch.multinomial (or argmax) samples token IDs  →  [batch, seq_len] integers (torch.long)
        ↓  ← ══════ GRADIENT WALL ══════
Critic receives integer token IDs
        ↓
nn.Embedding lookup: embedding_matrix[token_id]  →  floats again
        ↓
Critic transformer layers + classification head → score
        ↓
g_loss = -score.mean()
        ↓
g_loss.backward() reaches:
    Classification head   ← gets gradient
    Critic transformer    ← gets gradient
    nn.Embedding matrix   ← gets gradient (scatter-add into the rows that were used)
    The integer indices   ← dead: integers have no gradient
    Generator (ProtBERT)  ← dead: everything upstream of the wall is unreachable
```

In code, the generator-update step looked like this in both training scripts:

```python
fake_data   = generate_fakes_for_batch(...)         # torch.long token IDs
fake_scores = critic(fake_data, attention_mask=...)
g_loss      = generator_loss(fake_scores)
g_loss.backward()
gen_optimizer.step()
```

### Why integers cannot have gradients

A gradient is a derivative: how the output changes when the input changes by an
infinitesimal amount. Integers cannot change by infinitesimal amounts. You can go from 5
to 6, but there is no 5.0001.

`nn.Embedding` is a lookup table. PyTorch can compute how the loss changes if the values in row 5 change, which is why the critic trains correctly. It cannot compute how
the loss changes if the index changes from 5 to 6, because that is a jump to a
completely different row, not a smooth change.

This holds for both the old argmax sampling and the current `torch.multinomial`
sampling. Both produce integers.

### The consequence

`gen_optimizer.step()` applied no adversarial update to the generator's ProtBERT weights.
Its only effect was AdamW weight decay, which slowly eroded the fine-tuned weights.
Every sequence ever generated came from a ProtBERT that the adversarial game had never
touched.

---

## 3. The fix, piece by piece

### 3.1 Soft embeddings

Instead of converting logits → discrete token → embedding lookup, skip the discrete step:

```
logits → softmax → probability distribution → weighted average of ALL embeddings
```

```python
probs = F.softmax(logits / temperature, dim=-1)
# probs: [batch, seq_len, vocab_size]
# one position might be [0.70, 0.20, 0.05, 0.03, ...] for Ala, Gly, Val, Leu, ...

soft_embeds = probs @ embedding_matrix
# [batch, seq_len, vocab_size] @ [vocab_size, hidden_dim] → [batch, seq_len, hidden_dim]
```

For each position, `probs @ embedding_matrix` is a weighted average of all amino acid
embeddings, with the probabilities as weights. If the generator is 70% sure of Alanine:

```
soft_embed = 0.70 * embed(Ala) + 0.20 * embed(Gly) + 0.05 * embed(Val) + ...
hard_embed = embed(Ala)       # the old path: 100% Alanine
```

The soft embedding is a blurry version that carries the generator's uncertainty. As the
generator gets more confident, the probabilities sharpen toward one-hot and the soft
embedding converges to the hard one.

Every operation on the new path is differentiable:

```
logits  →  softmax  →  matmul  →  critic  →  loss
```

so `loss.backward()` now reaches the generator's logits and from there ProtBERT's
weights.

**Soft embeddings are only for the critic-facing path.** Logging, FASTA files, evaluation
metrics and saved outputs still use hard tokens from `torch.multinomial`, because you
cannot write "70% Alanine" to a FASTA file. The soft path exists only during the
generator's training step.

### 3.2 Real sequences must be embedded the same way

If only the fake path is fixed:

```
Real sequences → nn.Embedding lookup → exactly one table row per position
Fake sequences → softmax @ embedding → a blurry mixture of rows per position
```

The critic can then separate them by format instead of content. "Is each position
exactly one row of the table, or a mix?" classifies perfectly without learning anything
about proteins. It is a forgery detector that only checks whether the ink is still wet, which is trivially correct and useless as a training signal. The gradients reaching the generator
would say "be less blurry" instead of "make better proteins." Text-GAN papers document
the same failure: the critic learns "is this sparse?" and the Wasserstein gradient
vanishes.

The fix is to pass real sequences through the same operation:

```python
real_one_hot = F.one_hot(real_token_ids, num_classes=vocab_size).float()
real_embeds  = real_one_hot @ embedding_matrix      # identical to embedding_matrix[token_id]
fake_embeds  = F.softmax(logits / temperature, dim=-1) @ embedding_matrix
```

`one_hot @ matrix` gives exactly the same result as indexing the row, but now both sides
go through the same type of operation. In the code, both real and fake are embedded via
`critic.protbert.bert.embeddings()` before the critic update. Skipping this step turns a
zero-gradient bug into a near-zero-gradient bug that looks like progress in the loss
curves without training anything useful.

### 3.3 What the code does: re-mask, blend, and K=1

ProtGen's generator does not produce a sequence in one shot. It refines iteratively:

```
Start:  [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK]
                                  ↓ fill top 10% most confident
Step 1: [MASK] [MASK] [MASK] [MASK]  Ala  [MASK] [MASK] [MASK] [MASK] [MASK]
                                  ↓ fill next 10%
Step 2: [MASK] [MASK]  Gly  [MASK]  Ala  [MASK] [MASK] [MASK] [MASK] [MASK]
                                  ↓ ...
Step N:  Leu    Val    Gly    Ile    Ala    Trp    Ser    Phe    Asp    Glu
```

Each step commits tokens as hard integers and feeds them back into ProtBERT. That puts a
gradient wall at every step. Making only the final output soft
would leave the weights that decided earlier fills without a signal. Backpropagating
through all ten steps is worse: it stores the activations
of every step (GPU memory), each step adds approximation error that compounds, and the
last step has the most direct influence on the output anyway. DRAKES, DRaFT and MDNS all
support truncating, and MDNS reports that backpropagating through many relaxed steps
without truncation can mislearn the sampler.

So the fix truncates to K=1: backpropagate through one generator forward pass only.
`compute_soft_embeds()` in `models.py` does this:

1. Take the completed sequence from the fill loop.
2. Re-mask 50% of its positions (special tokens excluded).
3. Run one generator forward pass on that masked input.
4. At the re-masked positions, compute `softmax(logits/T) @ critic_word_weight` (soft).
5. At every other position, use the hard original-token embedding.
6. Feed the blend to the critic through `inputs_embeds`.

Gradient reaches the generator only through the re-masked positions. The fill loop that
produced the sequence is outside this graph. Re-masking also matters for a second
reason: ProtBERT is a masked language model and has never seen a fully revealed input
(see 3.5).

The 50% fraction is fixed. TODO 15 asks whether it should be adaptive.

### 3.4 Straight-through: considered, not used

The original plan also used a straight-through estimator at the intermediate steps:
hard tokens in the forward pass, so ProtBERT sees the input type it was trained on, and
the soft surrogate's gradient in the backward pass. It is a standard approximation
(Bengio et al., 2013), biased but usually pointing the right way.

**The code does not use it.** With K=1 and a re-masked single pass, there is no
multi-step trajectory on the differentiable path, so nothing for straight-through to
bridge. It stays on the list as the **fallback** for two situations:

- the critic keeps saturating on the hard/soft input mismatch even with real sequences
  embedded correctly, or
- the confidence-inflation exploit shows up (section 7).

In both cases the move is to use straight-through at the critic-facing step: the critic
scores a hard forward pass and the generator receives the soft gradient. TODO 17 tracks
whether to implement it.

### 3.5 The KL anchor: preventing reward hacking

Once gradients flow, the generator optimizes for "whatever fools the critic most." The
critic is a learned classifier with blind spots, not a physics simulation. Left alone,
the generator can find strings of amino acids that score perfectly against the critic
and would never fold.

DRAKES (ICLR 2025) measured this. They fine-tuned a protein generator on a reward
model, with and without a KL anchor:

| | With KL anchor | Without KL anchor |
|---|---|---|
| Predicted stability (reward) | High | High |
| Actual fold fidelity (scRMSD, lower is better) | 0.918 | **7.307** |

Without the anchor, the generator learned to hack the reward model while producing
sequences that do not fold. The anchor is a penalty on the generator's loss:

```python
g_loss = -critic(soft_embeds).mean() + lambda_kl * KL(generator_probs || frozen_ref_probs)
```

The KL divergence measures how far the generator's distribution has drifted from a
frozen copy of the pretrained ProtBERT (`ref_protbert`: fp16, eval mode, never
updated, fed the same masked input the generator saw). It says: "you can learn to fool
the critic, but your outputs must still look like something a protein language model
would produce." `compute_kl_anchor()` scores it only at the re-masked positions, where
the generator made a genuine prediction.

`lambda_kl` sets the leash. High: the generator stays close to ProtBERT, safe but slow to
adapt. Low: more freedom, faster, more risk of reward hacking. Zero: no anchor, the
DRAKES collapse. A simpler alternative is an MLM cross-entropy anchor against the same
frozen model. The `lambda_kl` sweep settled on 0.05 (HISTORY.md Phase 6).

**The out-of-distribution incident (2026-06-27, commit `c18c89a`).** The first version
of the anchor was computed on `fake_data` after the fill loop: a fully revealed sequence
with zero `[MASK]` tokens. ProtBERT is trained only on masked inputs, so its logits on
fully revealed sequences were uncalibrated. Small adversarial weight updates caused large
logit swings there, and `kl_loss` oscillated between 89 and 1236 over a 5-epoch run. The
clamp (`gen_probs.clamp(min=1e-8)`) stopped NaNs and `clip_grad_norm_` limited weight
damage, but neither stabilized the KL itself. Re-masking 50% of the sequence before
scoring (section 3.3) kept ProtBERT in-distribution and brought `kl_loss` down to a
stable 0 to 4. Use `--lambda_kl 0.0` for clean adversarial-only runs, not to get around this issue.

### 3.6 The gradient penalty in embedding space

WGAN-GP penalizes the critic when its gradients grow too large, measured on
interpolated samples, random mixtures of real and fake data:

```python
interpolated = alpha * real + (1 - alpha) * fake
```

On integer token IDs this is meaningless: `alpha * 5 + (1 - alpha) * 12 = 7.8`, and
token 7.8 does not exist. The original gradient penalty had two further bugs. It sent the
interpolated tensor straight to the classification head and skipped the ProtBERT
transformer, so it constrained a different function from the one the critic actually
computes. It also ignored padding masks.

With embeddings, interpolation is geometric and well defined:

```python
interpolated = alpha * real_embeds + (1 - alpha) * fake_embeds
critic_score = critic(interpolated, attention_mask=joint_mask)   # full transformer
gradients    = torch.autograd.grad(critic_score, interpolated)
penalty      = (gradients.norm(2) - 1) ** 2                      # padding positions zeroed
```

`compute_gradient_penalty()` in `loss.py` now accepts pre-computed `[B, L, H]` real and
fake embeddings, interpolates between them, and passes the result through the full
critic with the real padding masks.

---

## 4. Putting it together

### Before

```
Generator (ProtBERT)
    ↓ logits
multinomial sampling
    ↓ integer token IDs   ← gradient wall
Critic (ProtBERT + head)
    ↓ score
g_loss.backward()  → stops at the wall
Generator weights: unchanged (apart from weight decay erosion)
```

### After

```
Completed sequence (hard tokens from the fill loop)
    ↓ re-mask 50% of positions
Generator (ProtBERT), one forward pass → logits
    ├─ multinomial → hard tokens → FASTA files, logging, eval metrics   (hard path)
    └─ softmax(logits/T) @ embedding_matrix → soft embeds                (soft path)
          ↓ blended with hard original-token embeds at the other positions
       Critic → score
          ↓
       g_loss = -score.mean() + lambda_kl * KL(gen || frozen ProtBERT)
          ↓
       g_loss.backward() → flows through matmul and softmax
Generator weights: updated by the adversarial signal
```

### Where it lives

| File | What it holds |
|---|---|
| `models.py` | `compute_soft_embeds()` (re-mask and blend), `compute_kl_anchor()`, `compute_confidence_metrics()`, and the critic's embeddings-input branch |
| `loss.py` | `compute_gradient_penalty()` (embedding-space interpolation through the full critic) |
| `10p_train.py`, `fully_masked_train.py` | Generator step uses soft embeds plus the KL term; real and fake embedded before the critic update; `gen_grad_norm` logged |

`val_metrics.py` and `generate.py` are unaffected: they only use the hard-token path.

---

## 5. What we observed

The fix went in as stages.

**Stage 0: instrument first.** Log the generator ProtBERT's gradient norm
(`gen_grad_norm`) right after `g_loss.backward()` in both scripts. It was about 0 in
every prior run, which makes it the before/after check.

**Stage 1: soft embeddings, embed-the-real, K=1.** Run `koqatr9h` (2026-06-26):
`gen_grad_norm` > 0 from epoch 2 on, for the first time in the project's history.
`unique_ratio` held at 1.0 and training was stable. Zeros in epoch 1 are expected,
because ProtBERT is frozen then.

**Stage 2: KL anchor.** Run `ouqv9wox` (2026-06-27, 5 epochs): `gen_grad_norm` > 0 again,
but `kl_loss` oscillated 89 to 1236. That was the out-of-distribution input described in
3.5, fixed in `c18c89a`.

**Stage 3: seeded-mode validation after the fix** (2026-06-27, both 3 epochs, seeded,
`n_critic=4`). Blind mode was not part of this validation (TODO 16).

- **`xwres3cz`** (`lambda_kl=0`): `gen_grad_norm` > 0 from epoch 2, bounded around 0.1 to
  30. No `kl_loss`, since `ref_protbert` is skipped at `lambda_kl=0`. `unique_ratio`
  stayed at 1.0, but quality collapsed: `plddt` 0.74→0.50→0.36, `scAccuracy`
  0.38→0.22→0.03, `progres` 0.91→0.59→0.50, `pairwise_tm` 0.76→0.28→0.20. The sequences
  stayed diverse and became less protein-like.
- **`ydsjq9f4`** (`lambda_kl=0.01`): `gen_grad_norm` > 0 from epoch 2, bounded around 0.3
  to 2.4. `kl_loss` near 0 in epoch 1 (the generator is frozen and equals the
  reference), then a bounded 0 to 4 range, three orders of magnitude below the pre-fix
  range. `unique_ratio` 1.0; `plddt` 0.75→0.69→0.70, `scAccuracy` 0.38→0.40→0.42,
  `progres` 0.92→0.87, `pairwise_tm` 0.75→0.64.

The fix works: `gen_grad_norm` > 0, `kl_loss` bounded, `unique_ratio` never collapses.
The `lambda_kl=0` run also shows the anchor is load-bearing for quality, not diversity.
Without it the critic score keeps improving while structural plausibility craters.

**Independent correctness check** (2026-07-22, `tests/check_kl_identity.py`). The runs
above show `kl_loss` behaving plausibly, which does not prove `compute_kl_anchor` is
bug-free: a wrong tensor, misaligned `remask_positions` or a skipped softmax could all
still give a smooth curve. The script loads the checkpoint twice, as `generator` and as
`ref_protbert`, and checks the identity `KL(P‖P) = 0`. With identical weights on the same
masked input, `kl_loss = 5.1e-7`. A negative control with perturbed reference weights
gives `12.9`, which rules out a test that passes only because the reference output is
unused. The same pass confirmed `tokenizer.mask_token_id` (= 4 for this checkpoint) is
consistent everywhere; `generate.py` had relied on a hardcoded default that matched by
coincidence (fixed in `718e446`).

---

## 6. Failure tripwires

| Symptom | Meaning and response |
|---|---|
| `gen_grad_norm` stays ≈ 0 after the fix | The soft path is not wired into the graph. Check that the generator step calls the critic with `soft_embeds`, not hard-sampled `fake_data`. Epoch 1 is exempt (ProtBERT frozen). |
| Critic real/fake logit gap stays saturated | Real and fake still differ in kind. Check that real sequences go through the same embedding matrix, not raw IDs. |
| `kl_loss` oscillates wildly (89 to 1236) | The out-of-distribution input issue, resolved in `c18c89a`. If it returns, fall back to `--lambda_kl 0.0` to isolate clean adversarial dynamics and investigate. |
| Critic loss oscillates or `unique_ratio` < 1.0 | Confirm the KL anchor is active (or raise `lambda_kl`), reduce `n_critic`, or test in seeded mode instead of blind. |
| Memory blows up | Stay at K=1. Add gradient checkpointing only if K increases. |
| Sequences score well on the critic but fail structural checks | Reward hacking, not a gradient-flow problem. Raise `lambda_kl`; leave the gradient path alone. |

---

## 7. Open risks / caveats

- **No published paper matches this configuration** (ProtBERT generator, ProtBERT
  critic, WGAN-GP, iterative masked refinement). The relaxation mechanism is well
  supported by adjacent literature, but this exact setup will need real tuning.
- **DRAKES and Soft-Di[M]O are not WGAN-GP studies.** DRAKES is reward fine-tuning of a
  diffusion model, and Soft-Di[M]O is GAN-based distillation of a one-step generator.
  Their mechanisms transfer soundly but are unverified in this exact combination.
- **Small vocabulary.** About 25 to 30 amino-acid tokens, against tens of thousands of
  word tokens in the NLP literature. That should make relaxation easier here, but it is
  an inference from vocabulary size, not a verified protein-specific result.
- **Confidence inflation is not fully closed by the KL anchor** (raised 2026-07-03). The
  critic only trains on hard embeddings, real and fake, but at generator-update time it
  scores a 50% hard / 50% soft blend. The cheapest way to raise that score is not to
  produce a more DNMT-like sequence. It is to make the output logits peakier at the
  re-masked positions, which pulls the soft blend toward a hard one-hot embedding no
  matter which token the generator is confident about. This is a distribution-shift
  exploit distinct from the DRAKES collapse.
  - The KL anchor partly guards against it: sharpening *away* from the frozen
    reference raises KL. Where the reference is already confident at a position (common
    on "easy" positions), sharpening toward the same peak costs about 0 KL, so the
    exploit is open exactly where it is cheapest.
  - **The failure is quiet.** It would not spike `kl_loss`, `gen_grad_norm` or
    `unique_ratio`. It would slowly waste generator capacity on looking certain instead of
    being real.
  - **Diagnostic (instrumented 2026-08-21, TODO 11):** `compute_confidence_metrics`
    (`models.py:182`) logs `gen_max_prob` and `gen_entropy` at the re-masked positions on
    every generator-update step, in both scripts. Climbing max-probability or falling
    entropy without a matching rise in pLDDT, scAccuracy or `unique_ratio` is the
    signature. No run has used it yet. If it shows up, the fallback is the straight-through
    estimator at the critic-facing step (section 3.4).

---

## 8. Why this approach (literature summary)

Making a discrete choice differentiable has three families of solutions, and a fourth
hybrid:

| Approach | Verdict here |
|---|---|
| **Soft embeddings** (`softmax(logits/T) @ E`) | **Chosen.** Cheapest to implement, lowest variance, and only second-order bias under concentrated logits, which a fine-tuned transformer produces. |
| **Gumbel-Softmax** | Workable fallback. Adds a temperature-annealing hyperparameter on top of WGAN-GP's own sensitivity, and the `hard=True` variant has first-order bias. No clear advantage here. |
| **REINFORCE / policy gradient** | **Rejected** for the adversarial term. WGAN-GP is already unstable, and score-function gradients add high variance. It only makes sense for a non-differentiable reward (e.g. an external structure oracle), as a separate PPO-style term with its own baseline and KL constraint, never as a replacement for the critic term. |
| **Straight-through** (hard forward, soft backward) | Fallback, not implemented (section 3.4). First-order biased, but it removes the input-type mismatch. |

The papers that shaped the decisions:

- **DRAKES** (Wang et al., ICLR 2025) fine-tunes a masked discrete-diffusion protein
  generator, close to this project's iterative refinement, by backpropagating a reward
  through the sampling trajectory with Gumbel-Softmax and truncated backprop. Its
  no-KL-anchor ablation is the 0.918 → 7.307 scRMSD collapse in section 3.5, the direct
  warning that the anchor is not optional.
- **Soft-Di[M]O** (Zhu et al., arXiv:2509.22925, 2025) uses the same soft-embedding
  mechanism for GAN-based refinement of a masked-diffusion generator. It reports smoother
  training and lower-variance discriminator logits than Gumbel straight-through, and
  proves soft embeddings carry only second-order bias under concentrated logits. It also
  reports mode collapse at a 0.95 initial mask ratio under GAN-only training, which is
  why the fix was validated in seeded mode first, before blind mode's fully masked start.
- **Text-GAN papers** (TextKD-GAN, LATEXT-GAN) document the input-type mismatch behind
  section 3.2 and the need to interpolate the gradient penalty in embedding space.
- **ProteinGAN** (Repecka et al., 2021) shows a WGAN-style GAN can generate functional
  enzymes (24% of tested sequences soluble and active). It supports the overall approach but says nothing about a specific gradient fix.
- **DRaFT** (Clark et al., ICLR 2024) and **MDNS** (2025) support truncated
  backpropagation, starting at K=1. MDNS reports that unrestricted backprop through many
  relaxed steps can mislearn the sampler.

### References

- Wang et al., "Fine-Tuning Discrete Diffusion Models via Reward Optimization with
  Applications to DNA and Protein Design" (DRAKES), arXiv:2410.13643, ICLR 2025
- Zhu, Wang, Lathuilière, Kalogeiton, Soft-Di[M]O, arXiv:2509.22925, 2025
- Repecka et al., "Expanding functional protein sequence space using generative
  adversarial networks" (ProteinGAN), *Nature Machine Intelligence* 3, 324-333, 2021
- Haidar, Rezagholizadeh, Do-Omri, Rashid, LATEXT-GAN, NAACL-HLT 2019, arXiv:1904.07293
- Haidar & Rezagholizadeh, TextKD-GAN, arXiv:1905.01976
- Clark et al., DRaFT, ICLR 2024
- MDNS, arXiv:2508.10684, 2025
- Yu et al., SeqGAN, AAAI 2017; Nie et al., RelGAN, ICLR 2019; de Masson d'Autume et
  al., ScratchGAN, NeurIPS 2019
- Bengio et al., "Estimating or Propagating Gradients Through Stochastic Neurons", 2013
