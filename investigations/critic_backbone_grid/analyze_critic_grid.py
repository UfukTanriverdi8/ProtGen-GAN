"""Per-run summary of the critic backbone grid (tag critic-backbone-grid).

Run after the 27 runs are synced to W&B and the inspection JSON files are copied to
investigations/critic_backbone_grid/results/inspection/:
  /home/ufuk/miniconda3/envs/protgen-gan/bin/python \
    investigations/critic_backbone_grid/analyze_critic_grid.py
Fetching 30 histories takes several minutes. The script writes
investigations/critic_backbone_grid/results/runs.csv and prints the tables used in
docs/investigations/critic-backbone-grid-2026-12.md.

Reference: the three critic-only runs of the unfreeze diagnostic (old settings, same seeds),
cut to their first 4 epochs. Their arm name here is "old-critic-only".

W&B rows are split by metric group. Critic rows (train_real_score_std) carry epoch, batch,
critic_grad_norm and critic_backbone_lr in the same row. Holdout rows come in logging order:
one before training and two per epoch.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

ENTITY, PROJECT = "ufuktanriverdi1-hacettepe-university", "protgen-gan"
BPE = 263  # batches per epoch
EPOCHS = 4
OLD = {89: "2hlix0rm", 90: "2bv72jjl", 91: "q7ir4dv4"}  # old critic-only runs
HERE = Path(__file__).resolve().parent
INSPECT = HERE / "results" / "inspection"
OUT = HERE / "results" / "runs.csv"

api = wandb.Api()
runs = [
    r for r in api.runs(f"{ENTITY}/{PROJECT}") if "critic-backbone-grid" in (r.tags or [])
]
items = []
for r in runs:
    arm, seed = r.name.replace("critic-grid-", "").rsplit("-s", 1)
    items.append((arm, int(seed), r, 1 if arm != "nofreeze" else 0))
for seed, rid in OLD.items():
    items.append(("old-critic-only", seed, api.run(f"{ENTITY}/{PROJECT}/{rid}"), 1))


def summarize(arm, seed, r, unfreeze_epoch):
    df = pd.DataFrame(list(r.scan_history()))
    c = df[df.train_real_score_std.notna()].reset_index(drop=True)
    c["gb"] = ((c.epoch - 1) * BPE + c.batch).astype(int)
    c = c[c.epoch <= EPOCHS]
    gb0 = unfreeze_epoch * BPE
    post = c[c.gb >= gb0]
    low = post[post.train_real_score_std < 1e-3]
    out = dict(arm=arm, seed=seed, run=r.id, state=r.state)
    out["collapse_batches"] = float(low.iloc[0].gb - gb0) if len(low) else np.nan
    out["share_low_post"] = float((post.train_real_score_std < 1e-3).mean())
    for e in range(1, EPOCHS + 1):
        ce = c[c.epoch == e]
        out[f"std_e{e}"] = float(ce.train_real_score_std.median())
        out[f"gap_e{e}"] = float((ce.train_real_score_mean - ce.train_fake_score_mean).median())
    if "critic_grad_norm" in c:
        for e in range(1, EPOCHS + 1):
            out[f"gnorm_e{e}"] = float(c[c.epoch == e].critic_grad_norm.median())
    h = df[df.holdout_real_score_mean.notna()]
    if len(h) >= 9:
        gap = (h.holdout_real_score_mean - h.holdout_fake_score_mean).to_numpy()[:9]
        out["holdout_gap_start"] = float(gap[:1].mean())
        out["holdout_gap_end"] = float(gap[-2:].mean())
    ev = df[df.plddt_score.notna()]
    out["n_eval"] = len(ev)
    return out


rows = []
for arm, seed, r, ue in items:
    print("fetching", arm, seed, r.id, flush=True)
    rows.append(summarize(arm, seed, r, ue))
t = pd.DataFrame(rows)

# inspection results (the old critic-only runs have none)
ins = []
for f in sorted(glob.glob(str(INSPECT / "*.json"))):
    j = json.load(open(f))
    name = [k for k in j if not k.startswith("start")][0]
    r = j[name]
    arm, seed = name.replace("critic-grid-", "").rsplit("-s", 1)
    wc = r["weight_change"]
    ins.append(
        dict(
            arm=arm,
            seed=int(seed),
            token_spread_L5=r["within_seq_token_spread"][5],
            token_spread_L17=r["within_seq_token_spread"][17],
            token_spread_L30=r["within_seq_token_spread"][30],
            cls_spread_L30=r["cls_rel_spread"][30],
            evenness_L10=r["cls_attention"][9][3],
            evenness_L25=r["cls_attention"][24][3],
            final_score_std=r["score"]["real"][1],
            # AUC with fake as the positive class. Below 0.5 = real scored higher (as trained).
            real_above_seeded=1 - r["auc_real_vs_seeded"],
            real_above_blind=1 - r["auc_real_vs_blind"],
            weight_change_max=max(wc.values()),
        )
    )
t = t.merge(pd.DataFrame(ins), on=["arm", "seed"], how="left")
t = t.sort_values(["arm", "seed"])
t.to_csv(OUT, index=False)
pd.set_option("display.width", 300, "display.max_columns", 60, "display.max_rows", 100)
print(t.round(4).to_string(index=False))
print("wrote", OUT, file=sys.stderr)
