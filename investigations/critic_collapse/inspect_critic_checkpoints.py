"""
Where does a collapsed critic die? Layer-by-layer look inside saved critic checkpoints.

The critic (models.py, Critic) is a chain: ProtBERT layers -> the last-layer
vector at position 0 (CLS) -> a 4-layer ReLU head -> one score. After the
collapse every sequence gets almost the same score. This script finds the first
place in the chain where sequences stop looking different from each other.

For each critic checkpoint (and for the starting ProtBERT as a reference) it
reports, on a fixed probe set of real and generated sequences:
  1. BACKBONE: at selected layers, the relative spread of the CLS vector between
     sequences (mean distance to the centroid divided by mean vector norm).
  2. HEAD: after each ReLU layer, the fraction of units that ever switch on, and
     the relative spread of the activations between sequences. A layer where no
     unit ever switches on is a dead layer.
  3. SCORES: mean and std of the final score for real, seeded-fake and
     blind-fake sequences, and the AUC of the score for real vs each kind of fake.
     Fake is the positive class, and the critic loss rewards higher scores for real
     sequences, so a working critic has an AUC below 0.5.
  4. WEIGHTS: how far each backbone layer moved from the starting weights
     (relative change of the weight norm).

Run (from repo root), pinning a free GPU inline:
  CUDA_VISIBLE_DEVICES=6 SOURCE_DIR=/media/ubuntu/8TB/ufuk/protgen-gan/models \
    /home/ufuk/miniconda3/envs/protgen-gan/bin/python investigations/critic_collapse/inspect_critic_checkpoints.py \
    --ckpt base-s89=/path/base-s89 --ckpt gen-only-s89=/path/gen-only-s89
Each --ckpt directory must hold critic_bert/ and critic_classifier.pth.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from config import PROTBERT_PATH
from models import Generator

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", action="append", default=[], help="name=dir, repeatable")
parser.add_argument("--n", type=int, default=200, help="sequences per group")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--fill_rate", type=float, default=0.1)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--ablate", action="append", default=[], help="ckpt name to run the layer-restore ablation on")
parser.add_argument("--out", type=str, default=None)
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
device = "cuda"

tokenizer = AutoTokenizer.from_pretrained(PROTBERT_PATH, do_lower_case=False)
PAD, CLS, SEP, MASK, UNK = (
    tokenizer.pad_token_id,
    tokenizer.cls_token_id,
    tokenizer.sep_token_id,
    tokenizer.mask_token_id,
    tokenizer.unk_token_id,
)
EAGER = {"attn_implementation": "eager"}  # needed to read attention weights
start_model = AutoModelForMaskedLM.from_pretrained(PROTBERT_PATH, **EAGER).to(device).eval()
generator = Generator(start_model, CLS, SEP, MASK, PAD)

# ------------------------------------------------------------------ probe set
lines = [l.strip() for l in open("data/dnmt_full.txt") if l.strip()]
lines = [l for l in lines if len(l.split()) <= 510]
pick = rng.choice(len(lines), size=3 * args.n, replace=False)
real_txt = [lines[i] for i in pick[: args.n]]
seed_txt = [lines[i] for i in pick[args.n : 2 * args.n]]
blind_txt = [lines[i] for i in pick[2 * args.n :]]


def to_ids(texts):
    return [
        torch.tensor(tokenizer(t, truncation=True, max_length=512)["input_ids"])
        for t in texts
    ]


def batches(seqs, bs):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        ids = torch.full((len(idx), max(len(seqs[i]) for i in idx)), PAD, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(seqs[i])] = seqs[i]
        yield idx, ids


@torch.no_grad()
def make_fakes(seed_seqs, mask_rate):
    """Same fill loop as generate_fakes_for_batch in 10p_train.py."""
    fakes = [None] * len(seed_seqs)
    for idx, ids in batches(seed_seqs, args.batch_size):
        ids = ids.to(device)
        meaningful = (ids != PAD) & (ids != UNK) & (ids != CLS) & (ids != SEP)
        masked = meaningful & (torch.rand(ids.shape, device=device) < mask_rate)
        cur = ids.clone()
        cur[masked] = MASK
        rate = mask_rate
        while rate > 0:
            cur = generator.generate(
                cur,
                (cur != PAD).long(),
                temperature=args.temperature,
                keep_percent=args.fill_rate,
                current_rate=rate,
            )
            rate = max(0.0, rate - args.fill_rate)
            if (cur == MASK).sum() == 0:
                break
        for r, i in enumerate(idx):
            fakes[i] = cur[r][cur[r] != PAD].cpu()
    return fakes


print("building probe set ...", flush=True)
groups = {
    "real": to_ids(real_txt),
    "seeded fake": make_fakes(to_ids(seed_txt), 0.9),
    "blind fake": make_fakes(to_ids(blind_txt), 1.0),
}
all_seqs = [s for g in groups.values() for s in g]
labels = np.repeat(list(groups), args.n)  # group name per sequence


# ------------------------------------------------------------------- helpers
def rel_spread(x):
    x = x.double()
    return (
        ((x - x.mean(0)).norm(dim=1).mean() / x.norm(dim=1).mean()).item(),
        (x - x.mean(0)).norm(dim=1).mean().item(),
        x.norm(dim=1).mean().item(),
    )


def auc(scores, y):
    scores, y = scores.double().flatten(), y.flatten()
    ranks = torch.empty_like(scores)
    ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=torch.double)
    npos = y.sum()
    return ((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))).item()


@torch.no_grad()
def vectors_per_layer(model):
    """CLS vector and mean of residue vectors at every hidden layer (embeddings + each layer)."""
    cls_out = mean_out = None
    within = None
    for idx, ids in batches(all_seqs, args.batch_size):
        ids = ids.to(device)
        hs = model.bert(
            input_ids=ids, attention_mask=(ids != PAD).long(), output_hidden_states=True
        ).hidden_states
        if cls_out is None:
            cls_out = [torch.zeros(len(all_seqs), hs[0].shape[-1]) for _ in hs]
            mean_out = [torch.zeros(len(all_seqs), hs[0].shape[-1]) for _ in hs]
            within = torch.zeros(len(hs))
        residue = ((ids != PAD) & (ids != CLS) & (ids != SEP)).unsqueeze(-1).float()
        for l, h in enumerate(hs):
            mean = (h * residue).sum(1) / residue.sum(1).clamp(min=1)
            for r, i in enumerate(idx):
                cls_out[l][i] = h[r, 0].float().cpu()
                mean_out[l][i] = mean[r].float().cpu()
                tok = h[r][residue[r, :, 0] > 0].double()  # residue tokens of one sequence
                within[l] += ((tok - tok.mean(0)).norm(dim=1).mean() / tok.norm(dim=1).mean()).item()
    return cls_out, mean_out, (within / len(all_seqs)).tolist()


@torch.no_grad()
def cls_attention(model, n_seq=60, bs=4):
    """Where the CLS query looks: share of attention on itself, on SEP, on residues.

    Averaged over heads and over the first n_seq real sequences, for every layer.
    """
    seqs = groups["real"][:n_seq]
    acc = None
    count = 0
    for _, ids in batches(seqs, bs):
        ids = ids.to(device)
        attn = model.bert(
            input_ids=ids, attention_mask=(ids != PAD).long(), output_attentions=True
        ).attentions  # one [batch, heads, query, key] tensor per layer
        is_sep = ids == SEP
        is_res = (ids != PAD) & (ids != CLS) & (ids != SEP)
        if acc is None:
            acc = torch.zeros(len(attn), 4)
        n_keys = (ids != PAD).sum(1).float()
        valid_q = (ids != PAD).float()
        for l, a in enumerate(attn):
            ent = -(a * torch.log(a + 1e-12)).sum(-1) / torch.log(n_keys)[:, None, None]
            ent = (ent.mean(1) * valid_q).sum(1) / valid_q.sum(1)  # per sequence, over heads and queries
            acc[l, 3] += ent.sum().item()
            row = a[:, :, 0, :].mean(1)  # [batch, key], mean over heads
            acc[l, 0] += row[:, 0].sum().item()
            acc[l, 1] += (row * is_sep).sum().item()
            acc[l, 2] += (row * is_res).sum().item()
        count += ids.shape[0]
    return (acc / count).numpy()  # [layer, (self, sep, residues)]


def make_head(hidden):
    return nn.Sequential(
        nn.Linear(hidden, hidden // 2), nn.ReLU(),
        nn.Linear(hidden // 2, hidden // 4), nn.ReLU(),
        nn.Linear(hidden // 4, hidden // 16), nn.ReLU(),
        nn.Linear(hidden // 16, 1),
    )  # fmt: skip


@torch.no_grad()
def head_report(head, cls_last):
    x = cls_last.to(device).float()
    rows = []
    for m in head:
        x = m(x)
        if isinstance(m, nn.ReLU):
            ever = (x > 0).any(0).float().mean().item()
            per_seq = (x > 0).float().mean(1).mean().item()
            rows.append(dict(alive_units=ever, active_per_seq=per_seq, rel_spread=rel_spread(x.cpu())[0]))
    score = x.flatten().cpu()
    return rows, score


def type_change(model, ref):
    """Relative weight change grouped by parameter type, summed over all layers."""
    ref_sd = ref.state_dict()
    acc = {}
    for k, v in model.state_dict().items():
        if not v.dtype.is_floating_point or "bert.encoder.layer." not in k:
            continue
        kind = k.split("bert.encoder.layer.")[1].split(".", 1)[1]
        d = (v.float().cpu() - ref_sd[k].float().cpu()).pow(2).sum().item()
        n = ref_sd[k].float().cpu().pow(2).sum().item()
        a = acc.setdefault(kind, [0.0, 0.0])
        a[0] += d
        a[1] += n
    return {k: (a[0] / max(a[1], 1e-12)) ** 0.5 for k, a in acc.items()}


def weight_change(model, ref):
    """Relative change of weight norm per backbone layer, embeddings and pooler-free total."""
    ref_sd = {k: v for k, v in ref.state_dict().items()}
    groups_ = {}
    for k, v in model.state_dict().items():
        if not v.dtype.is_floating_point:
            continue
        parts = k.split(".")
        g = "embeddings" if "embeddings" in k else ("layer %02d" % int(parts[parts.index("layer") + 1]) if "layer" in parts else "other")
        d = (v.float().cpu() - ref_sd[k].float().cpu()).pow(2).sum().item()
        n = ref_sd[k].float().cpu().pow(2).sum().item()
        a = groups_.setdefault(g, [0.0, 0.0])
        a[0] += d
        a[1] += n
    return {g: (a[0] / max(a[1], 1e-12)) ** 0.5 for g, a in groups_.items()}


@torch.no_grad()
def last_layer_spread(model, n_seq=100):
    """Relative spread of the last-layer CLS vector between sequences, and of residue tokens within one."""
    seqs = groups["real"][:n_seq]
    cls_v = [None] * len(seqs)
    within = []
    for idx, ids in batches(seqs, args.batch_size):
        ids = ids.to(device)
        h = model.bert(input_ids=ids, attention_mask=(ids != PAD).long()).last_hidden_state
        res = (ids != PAD) & (ids != CLS) & (ids != SEP)
        for r, i in enumerate(idx):
            cls_v[i] = h[r, 0].float().cpu()
            tok = h[r][res[r]].double()
            within.append(((tok - tok.mean(0)).norm(dim=1).mean() / tok.norm(dim=1).mean()).item())
    return rel_spread(torch.stack(cls_v))[0], float(np.mean(within))


def run_ablation(model, start_sd):
    """Put the starting weights back into some parts of the collapsed backbone."""
    collapsed_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def restore(match):
        model.load_state_dict(collapsed_sd)
        part = {k: v for k, v in start_sd.items() if match(k)}
        model.load_state_dict(part, strict=False)

    def layer_of(k):
        parts = k.split(".")
        return int(parts[parts.index("layer") + 1]) if "layer" in parts else None

    variants = [("nothing restored (collapsed critic)", lambda k: False)]
    variants.append(("embeddings only", lambda k: "embeddings" in k))
    variants += [(f"layer {l} only", (lambda l: lambda k: layer_of(k) == l)(l)) for l in range(0, 6)]
    variants += [(f"layers 0 to {u}", (lambda u: lambda k: layer_of(k) is not None and layer_of(k) <= u)(u)) for u in (0, 1, 2, 3, 4, 5, 7, 9, 14, 19, 24, 29)]
    variants += [(f"layers {u} to 29", (lambda u: lambda k: layer_of(k) is not None and layer_of(k) >= u)(u)) for u in (25, 20, 15, 10, 5, 1)]
    variants.append(("embeddings and layers 0 to 5", lambda k: "embeddings" in k or (layer_of(k) is not None and layer_of(k) <= 5)))
    variants.append(("all layers (embeddings and layers 0 to 29)", lambda k: "embeddings" in k or layer_of(k) is not None))
    rows = []
    for label, match in variants:
        restore(match)
        c, w = last_layer_spread(model)
        rows.append((label, c, w))
        print(f"  {label:44s} CLS spread {c:.3f}   tokens inside a sequence {w:.3f}")
    model.load_state_dict(collapsed_sd)
    return rows


# --------------------------------------------------------------------- inspect
report = {}
models = {"start (no GAN training)": (start_model, None)}
for spec in args.ckpt:
    name, path = spec.split("=", 1)
    m = AutoModelForMaskedLM.from_pretrained(f"{path}/critic_bert", **EAGER).to(device).eval()
    head = make_head(m.config.hidden_size)
    head.load_state_dict(torch.load(f"{path}/critic_classifier.pth", map_location="cpu"))
    models[name] = (m, head.to(device).eval())

ref_cpu = AutoModelForMaskedLM.from_pretrained(PROTBERT_PATH)
y_seeded = torch.tensor([0] * args.n + [1] * args.n)
y_blind = torch.tensor([0] * args.n + [1] * args.n)
real_idx = np.where(labels == "real")[0]
seed_idx = np.where(labels == "seeded fake")[0]
blind_idx = np.where(labels == "blind fake")[0]

for name, (m, head) in models.items():
    print(f"\n=== {name} ===", flush=True)
    cls_layers, mean_layers, within_layers = vectors_per_layer(m)
    n_layers = len(cls_layers)
    r = {"cls_rel_spread": [], "mean_rel_spread": [], "cls_norm": [], "within_seq_token_spread": within_layers}
    for l in range(n_layers):
        r["cls_rel_spread"].append(rel_spread(cls_layers[l])[0])
        r["mean_rel_spread"].append(rel_spread(mean_layers[l])[0])
        r["cls_norm"].append(rel_spread(cls_layers[l])[2])
    for label, key in [
        ("CLS vector, relative spread between sequences", "cls_rel_spread"),
        ("Mean of residue vectors, relative spread between sequences", "mean_rel_spread"),
        ("Residue tokens inside one sequence, relative spread between tokens", "within_seq_token_spread"),
        ("CLS vector, mean norm", "cls_norm"),
    ]:
        print(label + " (layer 0 = embeddings, layer 30 = last):")
        fmt = "{:.1f}" if key == "cls_norm" else "{:.3f}"
        for a in range(0, n_layers, 11):
            print("  " + " ".join(f"{l}:{fmt.format(r[key][l])}" for l in range(a, min(a + 11, n_layers))))
    att = cls_attention(m)
    r["cls_attention"] = att.tolist()
    print("Attention evenness (1.0 = every key gets the same weight), mean over heads and queries:")
    for a in range(0, att.shape[0], 10):
        print("  " + " ".join(f"L{l + 1}:{att[l, 3]:.2f}" for l in range(a, min(a + 10, att.shape[0]))))
    print("CLS query attention (self / SEP / residues), mean over heads:")
    for a in range(0, att.shape[0], 5):
        print("  " + "  ".join(f"L{l + 1}:{att[l, 0]:.2f}/{att[l, 1]:.2f}/{att[l, 2]:.2f}" for l in range(a, min(a + 5, att.shape[0]))))
    if head is not None:
        rows, score = head_report(head, cls_layers[-1])
        r["head"] = rows
        for i, row in enumerate(rows):
            print(f"head ReLU layer {i + 1}: units that ever switch on {row['alive_units']:.3f}, "
                  f"active per sequence {row['active_per_seq']:.3f}, relative spread {row['rel_spread']:.4f}")
        sc = {g: (score[labels == g].mean().item(), score[labels == g].std().item()) for g in groups}
        r["score"] = sc
        for g, (mu, sd) in sc.items():
            print(f"score {g:12s} mean {mu:+.5f}  std {sd:.5f}")
        r["auc_real_vs_seeded"] = auc(torch.cat([score[real_idx], score[seed_idx]]), y_seeded)
        r["auc_real_vs_blind"] = auc(torch.cat([score[real_idx], score[blind_idx]]), y_blind)
        print(f"score AUC (fake = positive class, below 0.5 means real scores higher) real vs seeded fake {r['auc_real_vs_seeded']:.3f}, real vs blind fake {r['auc_real_vs_blind']:.3f}")
        wc = weight_change(m.cpu(), ref_cpu)
        m.to(device)
        r["weight_change"] = wc
        tc = type_change(m.cpu(), ref_cpu)
        m.to(device)
        r["type_change"] = tc
        print("relative weight change by parameter type (all layers together):")
        for k, v in sorted(tc.items(), key=lambda kv: -kv[1]):
            print(f"  {k:48s} {v:.4f}")
        top = sorted(wc.items(), key=lambda kv: -kv[1])[:5]
        print("  largest relative change: " + "  ".join(f"{k}:{v:.4f}" for k, v in top))
        if name in args.ablate:
            print("ABLATION: restore starting weights into the collapsed backbone (start model: "
                  "CLS spread %.3f, tokens inside a sequence %.3f)" % last_layer_spread(start_model))
            r["ablation"] = run_ablation(m, {k: v.to(device) for k, v in start_model.state_dict().items()})
        keys = ["embeddings"] + [f"layer {l:02d}" for l in (0, 5, 10, 15, 20, 25, 29)]
        print("backbone weight change vs start (relative norm): " + "  ".join(f"{k}:{wc[k]:.4f}" for k in keys if k in wc))
        print(f"  all layers: min {min(wc.values()):.4f}  max {max(wc.values()):.4f}")
        nan = any(torch.isnan(p).any().item() for p in m.parameters())
        print("NaN in backbone weights:", nan)
    report[name] = r

if args.out:
    Path(args.out).write_text(json.dumps(report, indent=2, default=float))
    print("\nwrote", args.out)
