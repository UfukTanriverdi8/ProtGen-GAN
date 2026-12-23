"""Per-run summary table for the unfreeze diagnostic (tag unfreeze-diagnostic).

Run from anywhere (it reads W&B, not repo files). It needs the 27 runs synced to W&B first:
  /home/ufuk/miniconda3/envs/protgen-gan/bin/python investigations/unfreeze_diagnostic/analyze_unfreeze.py runs.csv
The report docs/investigations/unfreeze-diagnostic-2026-12.md was built from this output.
Fetching 27 histories takes about 5 minutes.
W&B history rows are split by metric group, so metrics are aligned by logging order:
critic rows (train_real_score_std) carry epoch/batch; gen_grad_norm_adv/kl have the same
count (88); kl_loss has 262 rows per epoch.
"""
import sys
import numpy as np
import pandas as pd
import wandb

ENTITY, PROJECT = "ufuktanriverdi1-hacettepe-university", "protgen-gan"
BPE = 263  # batches per epoch (epoch/batch columns on critic rows)
KL_PER_EPOCH = 262
OUT = sys.argv[1] if len(sys.argv) > 1 else None

api = wandb.Api()
runs = [r for r in api.runs(f"{ENTITY}/{PROJECT}") if "unfreeze-diagnostic" in (r.tags or [])]
rows = []
for r in runs:
    df = pd.DataFrame(list(r.scan_history()))
    need = ["train_real_score_std", "plddt_score", "holdout_real_score_mean", "gen_grad_norm_adv"]
    if df.empty or any(n not in df for n in need) or df.plddt_score.notna().sum() < 9:
        print("INCOMPLETE (still processing?)", r.name, r.id, r.state, len(df))
        continue
    c = df[df.train_real_score_std.notna()][["epoch", "batch", "critic_loss_step", "train_real_score_std", "train_real_score_mean"]].reset_index(drop=True)
    for n in ["gen_grad_norm_adv", "gen_grad_norm_kl"]:
        x = df[df[n].notna()][n].reset_index(drop=True)
        c[n] = x if len(x) == len(c) else np.nan
    c["gb"] = ((c.epoch - 1) * BPE + c.batch).astype(int)
    name = r.name.replace("unfreeze-diag-", "")
    arm, seed = name.rsplit("-s", 1)
    e1 = c[c.epoch == 1]
    post = c[c.gb >= BPE]
    low = post[post.train_real_score_std < 1e-3]
    first = int(low.iloc[0].gb - BPE) if len(low) else np.nan
    hi = post[post.train_real_score_std >= 1e-3]
    last_hi = int(hi.iloc[-1].gb - BPE) if len(hi) else np.nan
    late = c[c.epoch >= 5]
    ratio = (late.gen_grad_norm_adv / late.gen_grad_norm_kl).median()
    k = df[df.kl_loss.notna()].kl_loss.reset_index(drop=True) if "kl_loss" in df else pd.Series(dtype=float)
    kl_e8 = k[(k.index // KL_PER_EPOCH) == 7].mean() if len(k) >= 8 * KL_PER_EPOCH else np.nan
    h = df[df.holdout_real_score_mean.notna()]
    gap_last = (h.holdout_real_score_mean - h.holdout_fake_score_mean).iloc[-2:].abs().mean() if len(h) else np.nan
    gap_e1 = (h.holdout_real_score_mean - h.holdout_fake_score_mean).iloc[:3].abs().mean() if len(h) else np.nan
    ev = df[df.plddt_score.notna()]
    rows.append(dict(
        arm=arm, seed=int(seed), state=r.state, run=r.id,
        std_e1=e1.train_real_score_std.median(), std_e2=c[c.epoch == 2].train_real_score_std.median(),
        std_e5_8=late.train_real_score_std.median(),
        first_low_after_unfreeze=first, last_high_after_unfreeze=last_hi,
        share_low_post=(post.train_real_score_std < 1e-3).mean(),
        loss_e5_8=late.critic_loss_step.mean(),
        adv_kl_ratio_e5_8=ratio, adv_e2=c[c.epoch == 2].gen_grad_norm_adv.median(),
        kl_grad_e5_8=late.gen_grad_norm_kl.median(),
        kl_loss_e8=kl_e8, gap_e1=gap_e1, gap_last=gap_last,
        plddt_start=ev.plddt_score.iloc[0] if len(ev) else np.nan, plddt_end=ev.plddt_score.iloc[-1] if len(ev) else np.nan,
        scacc_end=ev.scAccuracy.iloc[-1] if len(ev) else np.nan,
        progres_end=ev.progres.iloc[-1] if len(ev) else np.nan,
        ptm_end=ev.pairwise_tm.iloc[-1] if len(ev) else np.nan,
        n_eval=len(ev),
    ))
t = pd.DataFrame(rows).sort_values(["arm", "seed"])
pd.set_option("display.width", 300, "display.max_columns", 50, "display.max_rows", 100)
print(t.round(4).to_string(index=False))
if OUT:
    t.to_csv(OUT, index=False)
