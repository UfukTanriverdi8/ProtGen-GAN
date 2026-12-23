"""
CLS vector vs mean-pooled residue vectors as the critic's summary of a sequence.

Question: the critic reads only the last-layer vector at position 0 (the CLS
token) of ProtBERT (models.py, Critic.forward). ProtBERT was pretrained with a
masked-residue objective and no next-sentence prediction, so nothing in
pretraining taught position 0 to summarize the sequence. Does the CLS vector of
the STARTING model (the dynamic fine-tuned ProtBERT, before any GAN training)
carry less information than the mean of the residue vectors?

No training of the GAN is involved. The script:
  1. samples real sequences from data/dnmt_full.txt (seeded),
  2. makes two kinds of fake sequences with the starting model, using the same
     fill loop as training (Generator.generate, fill rate 0.1, temperature 1.0):
       seeded: real sequences with 90% of residues masked (training fakes),
       blind:  real-length sequences with 100% masked (holdout-eval fakes),
  3. computes five summaries per sequence: CLS vector, mean of residue vectors,
     amino acid composition (20 numbers), length (1 number), and for the CLS and
     the mean also their spread between sequences,
  4. reports how much each summary varies between real sequences, how much of
     that variation is only sequence length, and how well a plain logistic
     regression separates real from fake sequences (held-out AUC).

A shuffled-label control on the mean-pooled vector checks that the probe does
not inflate AUC by overfitting (it must stay near 0.5).

Run (from repo root), pinning a free GPU inline:
  CUDA_VISIBLE_DEVICES=6 SOURCE_DIR=/media/ubuntu/8TB/ufuk/protgen-gan/models \
    /home/ufuk/miniconda3/envs/protgen-gan/bin/python investigations/critic_collapse/check_cls_vs_mean_pooling.py
Use --n 100 for a quick smoke run.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from config import PROTBERT_PATH
from models import Generator

AA = "ACDEFGHIKLMNPQRSTVWY"

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000, help="sequences per group")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--fill_rate", type=float, default=0.1)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--splits", type=int, default=5)
parser.add_argument("--out", type=str, default=None, help="optional JSON path")
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
device = "cuda"  # CUDA_VISIBLE_DEVICES pins the GPU at invocation

tokenizer = AutoTokenizer.from_pretrained(PROTBERT_PATH, do_lower_case=False)
model = AutoModelForMaskedLM.from_pretrained(PROTBERT_PATH).to(device).eval()
generator = Generator(
    model,
    cls_token_id=tokenizer.cls_token_id,
    sep_token_id=tokenizer.sep_token_id,
    mask_token_id=tokenizer.mask_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
PAD, CLS, SEP, MASK, UNK = (
    tokenizer.pad_token_id,
    tokenizer.cls_token_id,
    tokenizer.sep_token_id,
    tokenizer.mask_token_id,
    tokenizer.unk_token_id,
)

# ---------------------------------------------------------------- data
lines = [l.strip() for l in open("data/dnmt_full.txt") if l.strip()]
lines = [l for l in lines if len(l.split()) <= 510]
need = 3 * args.n
assert len(lines) >= need, f"need {need} sequences, have {len(lines)}"
pick = rng.choice(len(lines), size=need, replace=False)
real_txt = [lines[i] for i in pick[: args.n]]  # real group
seed_txt = [lines[i] for i in pick[args.n : 2 * args.n]]  # seeds for seeded fakes
blind_txt = [lines[i] for i in pick[2 * args.n :]]  # lengths for blind fakes


def to_ids(texts):
    """Tokenize to a list of unpadded id tensors (CLS ... SEP)."""
    out = []
    for t in texts:
        ids = tokenizer(t, truncation=True, max_length=512)["input_ids"]
        out.append(torch.tensor(ids))
    return out


def batches(seqs, bs):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        longest = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), longest), PAD, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(seqs[i])] = seqs[i]
        yield idx, ids


@torch.no_grad()
def make_fakes(seed_seqs, mask_rate):
    """Mirror generate_fakes_for_batch in 10p_train.py."""
    fakes = [None] * len(seed_seqs)
    for idx, ids in batches(seed_seqs, args.batch_size):
        ids = ids.to(device)
        meaningful = (ids != PAD) & (ids != UNK) & (ids != CLS) & (ids != SEP)
        masked = meaningful & (torch.rand(ids.shape, device=device) < mask_rate)
        cur = ids.clone()
        cur[masked] = MASK
        rate = mask_rate
        while rate > 0:
            attn = (cur != PAD).long()
            cur = generator.generate(
                cur,
                attn,
                temperature=args.temperature,
                keep_percent=args.fill_rate,
                current_rate=rate,
            )
            rate = max(0.0, rate - args.fill_rate)
            if (cur == MASK).sum() == 0:
                break
        for r, i in enumerate(idx):
            keep = cur[r] != PAD
            fakes[i] = cur[r][keep].cpu()
    return fakes


@torch.no_grad()
def featurize(seqs):
    """CLS vector and mean of residue vectors, last layer, for each sequence."""
    cls_v = [None] * len(seqs)
    mean_v = [None] * len(seqs)
    for idx, ids in batches(seqs, args.batch_size):
        ids = ids.to(device)
        attn = (ids != PAD).long()
        h = model.bert(input_ids=ids, attention_mask=attn).last_hidden_state
        residue = ((ids != PAD) & (ids != CLS) & (ids != SEP)).unsqueeze(-1).float()
        mean = (h * residue).sum(1) / residue.sum(1).clamp(min=1)
        for r, i in enumerate(idx):
            cls_v[i] = h[r, 0].float().cpu()
            mean_v[i] = mean[r].float().cpu()
    return torch.stack(cls_v), torch.stack(mean_v)


def composition(seqs):
    out = torch.zeros(len(seqs), 20)
    for i, s in enumerate(seqs):
        toks = tokenizer.convert_ids_to_tokens(s.tolist())
        n = 0
        for t in toks:
            if t in AA:
                out[i, AA.index(t)] += 1
                n += 1
        out[i] /= max(n, 1)
    return out


def length(seqs):
    return torch.tensor([[float(len(s) - 2)] for s in seqs])


print("generating fakes ...", flush=True)
real_ids = to_ids(real_txt)
fake_seeded = make_fakes(to_ids(seed_txt), 0.9)
fake_blind = make_fakes(to_ids(blind_txt), 1.0)
print("computing features ...", flush=True)
groups = {"real": real_ids, "fake_seeded": fake_seeded, "fake_blind": fake_blind}
feats = {}
for g, seqs in groups.items():
    c, m = featurize(seqs)
    feats[g] = {
        "CLS vector": c,
        "mean of residue vectors": m,
        "amino acid composition": composition(seqs),
        "length only": length(seqs),
    }

# --------------------------------------------------- spread between real sequences
def spread(x):
    x = x.double()
    xn = torch.nn.functional.normalize(x, dim=1)
    cos = xn @ xn.T
    n = x.shape[0]
    mean_cos = ((cos.sum() - n) / (n * (n - 1))).item()
    centered = x - x.mean(0)
    rel = (centered.norm(dim=1).mean() / x.norm(dim=1).mean()).item()
    ev = torch.linalg.eigvalsh(centered.T @ centered / (n - 1)).clamp(min=0)
    eff = (ev.sum() ** 2 / (ev**2).sum()).item()
    return mean_cos, rel, eff


def ridge_r2_length(x, y, lam=1.0, folds=5):
    """Held-out R^2 of predicting sequence length from the summary."""
    x = x.double()
    y = y.double().flatten()
    n = x.shape[0]
    perm = torch.tensor(rng.permutation(n))
    pred = torch.zeros(n, dtype=torch.double)
    for f in range(folds):
        te = perm[f::folds]
        tr = torch.tensor(sorted(set(perm.tolist()) - set(te.tolist())))
        mu, sd = x[tr].mean(0), x[tr].std(0).clamp(min=1e-8)
        xt, xe = (x[tr] - mu) / sd, (x[te] - mu) / sd
        ym = y[tr].mean()
        a = xt.T @ xt + lam * xt.shape[0] * torch.eye(xt.shape[1], dtype=torch.double)
        w = torch.linalg.solve(a, xt.T @ (y[tr] - ym))
        pred[te] = xe @ w + ym
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return (1 - ss_res / ss_tot).item()


results = {"spread": {}, "auc": {}}
real_len = length(real_ids)
print("\nSPREAD BETWEEN REAL SEQUENCES (n=%d)" % args.n)
print(f"{'summary':28s} {'mean cosine':>12s} {'rel. spread':>12s} {'eff. dims':>10s} {'R2 of length':>13s}")
for name in ["CLS vector", "mean of residue vectors", "amino acid composition"]:
    x = feats["real"][name]
    mc, rel, eff = spread(x)
    r2 = ridge_r2_length(x, real_len)
    results["spread"][name] = dict(mean_cosine=mc, relative_spread=rel, effective_dims=eff, r2_length=r2)
    print(f"{name:28s} {mc:12.4f} {rel:12.4f} {eff:10.1f} {r2:13.3f}")


# ------------------------------------------------------------- separability probe
def auc(scores, y):
    scores, y = scores.double().flatten(), y.flatten()
    ranks = torch.empty_like(scores)
    ranks[scores.argsort()] = torch.arange(
        1, len(scores) + 1, dtype=torch.double, device=scores.device
    )
    npos = y.sum()
    nneg = len(y) - npos
    return ((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)).item()


def fit_logreg(x, y, lam):
    w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = x @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + 0.5 * lam * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe_auc(x, y, shuffle=False):
    """Mean and sd of held-out AUC over random 70/30 splits."""
    x = x.to(device).float()
    y = y.to(device).float()
    n = x.shape[0]
    vals = []
    for s in range(args.splits):
        g = torch.Generator().manual_seed(args.seed * 1000 + s)
        perm = torch.randperm(n, generator=g).to(device)
        ntr = int(0.7 * n)
        tr, te = perm[:ntr], perm[ntr:]
        ytr, yte = y[tr].clone(), y[te]
        if shuffle:
            ytr = ytr[torch.randperm(ntr, generator=g).to(device)]
        mu, sd = x[tr].mean(0), x[tr].std(0).clamp(min=1e-6)
        xtr, xte = (x[tr] - mu) / sd, (x[te] - mu) / sd
        best, best_lam = -1.0, 1e-2
        folds = torch.arange(ntr, device=device) % 3
        for lam in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
            sc = []
            for f in range(3):
                a, v = folds != f, folds == f
                w, b = fit_logreg(xtr[a], ytr[a], lam)
                sc.append(auc(xtr[v] @ w + b, ytr[v]))
            m = float(np.mean(sc))
            if m > best:
                best, best_lam = m, lam
        w, b = fit_logreg(xtr, ytr, best_lam)
        vals.append(auc(xte @ w + b, yte))
    return float(np.mean(vals)), float(np.std(vals))


print("\nSEPARATING REAL FROM FAKE (held-out AUC, 0.5 = no signal, mean +- sd over %d splits)" % args.splits)
print(f"{'summary':28s} {'real vs seeded fake':>22s} {'real vs blind fake':>22s}")
rows = ["CLS vector", "mean of residue vectors", "amino acid composition", "length only"]
for name in rows:
    cells = []
    for fk in ["fake_seeded", "fake_blind"]:
        x = torch.cat([feats["real"][name], feats[fk][name]])
        y = torch.cat([torch.zeros(args.n), torch.ones(args.n)])
        m, sd = probe_auc(x, y)
        results["auc"].setdefault(name, {})[fk] = dict(mean=m, sd=sd)
        cells.append(f"{m:.3f} +- {sd:.3f}")
    print(f"{name:28s} {cells[0]:>22s} {cells[1]:>22s}")
cells = []
for fk in ["fake_seeded", "fake_blind"]:
    x = torch.cat([feats["real"]["mean of residue vectors"], feats[fk]["mean of residue vectors"]])
    y = torch.cat([torch.zeros(args.n), torch.ones(args.n)])
    m, sd = probe_auc(x, y, shuffle=True)
    results["auc"].setdefault("control: shuffled labels, mean vectors", {})[fk] = dict(mean=m, sd=sd)
    cells.append(f"{m:.3f} +- {sd:.3f}")
print(f"{'control: shuffled labels':28s} {cells[0]:>22s} {cells[1]:>22s}")

if args.out:
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("\nwrote", args.out)
