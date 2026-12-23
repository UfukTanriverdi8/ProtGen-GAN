import os
import shutil
import argparse
import random
from typing import Literal, cast
import numpy as np
import torch
from torch.utils.data import DataLoader


from transformers import AutoTokenizer, AutoModelForMaskedLM, EsmForProteinFolding
from models import (
    Generator,
    Critic,
    compute_soft_embeds,
    compute_kl_anchor,
    compute_confidence_metrics,
)
import wandb
from loss import critic_loss, generator_loss, compute_gradient_penalty
from dataset import load_and_tokenize_dataset, get_dynamic_dataloaders, DNMTDataset
from torch.optim import AdamW
from val_metrics import (
    calculate_plddt_scores_and_save_pdb,
    calculate_mpnn_alignment_metric,
    compute_average_progres_score,
    calculate_pairwise_tm_score,
    generate_fake_sequences,
    clean_m8_folder,
)
from config import PROTBERT_PATH, ESMFOLD_PATH, CHECKPOINT_DIR

# GP needs second-order gradients through attention; efficient/flash backends lack this
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

torch.backends.cuda.matmul.allow_tf32 = True
os.environ["TOKENIZERS_PARALLELISM"] = "true"


# -----------------------
# Argument parsing
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser(description="ProtGen MN5 GAN Training - 10p Mode")
    parser.add_argument(
        "--n_critic",
        type=int,
        default=8,
        help="Number of critic updates per generator update",
    )
    parser.add_argument(
        "--lambda_gp", type=float, default=5.0, help="Gradient penalty weight"
    )
    parser.add_argument(
        "--lambda_kl",
        type=float,
        default=0.01,
        help="KL anchor weight (generator loss)",
    )
    parser.add_argument(
        "--lr_gen",
        type=float,
        default=5e-5,
        help="Learning rate for generator optimizer",
    )
    parser.add_argument(
        "--lr_critic",
        type=float,
        default=5e-5,
        help="Learning rate for critic optimizer",
    )
    parser.add_argument(
        "--wd_gen",
        type=float,
        default=0.01,
        help="Weight decay for generator optimizer",
    )
    parser.add_argument(
        "--wd_critic",
        type=float,
        default=0.01,
        help="Weight decay for critic optimizer",
    )
    parser.add_argument(
        "--n_epochs", type=int, default=20, help="Number of training epochs"
    )
    parser.add_argument(
        "--run_name", type=str, default="mn5_default_10p_run", help="W&B run name"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for training"
    )
    parser.add_argument(
        "--num_eval_sequences",
        type=int,
        default=10,
        help="Number of sequences to evaluate during training",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=4,
        help="Batch size for evaluation during training",
    )
    parser.add_argument(
        "--max_train_seqs",
        type=int,
        default=None,
        help="Cap dataset size (e.g. 10000 for fast test runs). None = full dataset.",
    )
    parser.add_argument(
        "--iteration_fill_rate",
        type=float,
        default=0.1,
        help="Fraction of masked positions filled per generation step (default 0.1 = 10 steps).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Fixed temperature for generation and soft-embed sampling. Previously "
        "randomized per-step in [0.8, 1.2], which added noise when comparing "
        "gen_grad_norm/kl_loss across lambda_kl values.",
    )
    parser.add_argument(
        "--holdout_size",
        type=int,
        default=200,
        help="Real sequences reserved from dnmt_full.txt's pool at startup, never seen "
        "by gen or critic training splits, used for periodic held-out critic scoring "
        "(mean/std of real_scores) to diagnose critic saturation (CLAUDE.md item 20). "
        "0 disables. Shrinks the effective training pool by this amount vs. runs before "
        "this flag existed.",
    )
    parser.add_argument(
        "--holdout_eval_fakes",
        action="store_true",
        help="Also score freshly generated fakes against the holdout set for "
        "real-vs-fake distribution symmetry. Only takes effect when "
        "--num_eval_sequences > 0.",
    )
    parser.add_argument(
        "--loss_log_every",
        type=int,
        default=25,
        help="Log critic_loss_step + real/fake score mean/std every N batches (0 "
        "disables). Independent of run_evaluation's baseline/mid/end cadence and of "
        "--num_eval_sequences.",
    )
    parser.add_argument(
        "--wandb_tags",
        type=str,
        default="",
        help="Comma-separated wandb tags for this run (e.g. 'kl-sweep-p1,seeded'). "
        "Empty by default.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=89,
        help="Random seed for random/numpy/torch/cuda, pinned so two runs with the "
        "same hyperparameters are reproducible instead of drawing from independent "
        "random state (batch order, dropout, multinomial sampling, remask positions).",
    )
    parser.add_argument(
        "--save_optimizer_state",
        action="store_true",
        help="Also save gen_optimizer.pth/critic_optimizer.pth each epoch (~2/3 of "
        "checkpoint size). Off by default — no resume script currently reads these back "
        "(QoL 5, not yet built); only needed for ad-hoc optimizer-state inspection.",
    )
    parser.add_argument(
        "--keep_last_n_checkpoints",
        type=int,
        default=1,
        help="Number of most recent epoch_N/ checkpoint directories to retain; older ones "
        "are deleted right after each new checkpoint finishes writing. Set to 0 to keep "
        "all checkpoints (old behavior).",
    )
    parser.add_argument(
        "--critic_unfreeze_epoch",
        type=int,
        default=1,
        help="0-based epoch at which the critic's ProtBERT backbone starts training. "
        "Default 1 (start of epoch 2) reproduces the previously hardcoded behavior. "
        "-1 = never (head-only critic for the whole run).",
    )
    parser.add_argument(
        "--gen_unfreeze_epoch",
        type=int,
        default=1,
        help="0-based epoch at which the generator's ProtBERT starts training. Default 1 "
        "(start of epoch 2) reproduces the previously hardcoded behavior. -1 = never "
        "(generator frozen for the whole run).",
    )
    parser.add_argument(
        "--critic_lr_after_warmup",
        type=float,
        default=None,
        help="Critic learning rate from the start of epoch 2 on, applied in every "
        "configuration regardless of when the backbone unfreezes. Default: --lr_critic "
        "(the 1e-5 warm-up LR to --lr_critic jump of earlier runs). Set 1e-5 to remove "
        "the jump.",
    )
    parser.add_argument(
        "--critic_backbone_lr",
        type=float,
        default=None,
        help="Learning rate of the critic ProtBERT backbone from the start of epoch 2 on. "
        "Default: the same as the critic head (--critic_lr_after_warmup, or --lr_critic). "
        "The head keeps its own rate. Before epoch 2 the backbone uses the 1e-5 warm-up LR "
        "(this only matters with --critic_unfreeze_epoch 0).",
    )
    parser.add_argument(
        "--critic_backbone_warmup_steps",
        type=int,
        default=0,
        help="Linear LR warm-up for the critic backbone, counted in critic optimizer steps "
        "(n_critic steps per batch) from the first step in which the backbone trains. "
        "0 = no warm-up (previous behavior).",
    )
    parser.add_argument(
        "--critic_trainable_top_layers",
        type=int,
        default=-1,
        help="When the critic backbone unfreezes, train only the top K transformer layers "
        "and keep the embeddings and lower layers frozen. -1 = train everything "
        "(previous behavior).",
    )
    parser.add_argument(
        "--critic_grad_clip",
        type=float,
        default=0.0,
        help="Clip the critic gradient norm to this value before each critic optimizer step. "
        "0 = no clipping (previous behavior). The pre-clip norm is logged as "
        "critic_grad_norm either way.",
    )
    return parser.parse_args()


args = parse_args()

# -----------------------
# Reproducibility
# -----------------------
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
print(f"Seed pinned: {args.seed}")

# -----------------------
# Setup
# -----------------------
model_checkpoint_path = PROTBERT_PATH

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint_path, do_lower_case=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    # Forces the CUDA context to exist on the main thread before the backward pass's
    # separate thread hits its first cuBLAS call, avoiding a harmless but noisy warning.
    torch.cuda.init()

# -----------------------
# Data Preparation
# -----------------------
tokenized_full_dataset = load_and_tokenize_dataset(
    tokenizer, full_dataset="data/dnmt_full.txt", fully_masked=True, max_length=512
)["critic"]
if args.max_train_seqs is not None:
    tokenized_full_dataset = tokenized_full_dataset.select(
        range(min(args.max_train_seqs, len(tokenized_full_dataset)))
    )

# Carve out a held-out slice BEFORE the per-epoch dynamic gen/critic split ever sees the
# pool, so the critic never trains on it — used later for held-out score diagnostics
# (CLAUDE.md item 20/22). Dedicated generator so this doesn't perturb the global RNG
# stream that drives batch order / dropout / multinomial sampling elsewhere.
holdout_size = min(args.holdout_size, len(tokenized_full_dataset))
if holdout_size > 0:
    holdout_gen = torch.Generator().manual_seed(args.seed)
    holdout_perm = torch.randperm(len(tokenized_full_dataset), generator=holdout_gen).tolist()
    holdout_idx, pool_idx = holdout_perm[:holdout_size], holdout_perm[holdout_size:]
    holdout_dataset = tokenized_full_dataset.select(holdout_idx)
    tokenized_full_dataset = tokenized_full_dataset.select(pool_idx)
    print(
        f"Held out {holdout_size} sequences from the critic training pool "
        f"({len(tokenized_full_dataset)} remaining for gen/critic dynamic split)."
    )
else:
    holdout_dataset = None

holdout_loader = (
    DataLoader(DNMTDataset(holdout_dataset), batch_size=args.eval_batch_size, shuffle=False)
    if holdout_dataset is not None
    else None
)


# -----------------------
# Model Initialization
# -----------------------
generator_protbert = AutoModelForMaskedLM.from_pretrained(model_checkpoint_path).to(
    device
)
critic_protbert = AutoModelForMaskedLM.from_pretrained(model_checkpoint_path).to(device)

generator = Generator(
    protbert_model=generator_protbert, mask_token_id=tokenizer.mask_token_id
).to(device)
critic = Critic(protbert_model=critic_protbert).to(device)

# Frozen reference model for KL anchor — only loaded when lambda_kl > 0 (saves ~840MB VRAM).
if args.lambda_kl > 0:
    ref_protbert = (
        AutoModelForMaskedLM.from_pretrained(model_checkpoint_path).to(device).half()
    )
    ref_protbert.eval()
    for p in ref_protbert.parameters():
        p.requires_grad_(False)
else:
    ref_protbert = None

# -----------------------
# Optimizers
# -----------------------
gen_optimizer = AdamW(
    generator.parameters(), lr=args.lr_gen, betas=(0.9, 0.999), weight_decay=args.wd_gen
)
# Two parameter groups so the backbone can get its own LR: group 0 is the ProtBERT backbone,
# group 1 is the classifier head. With default flags both groups always share one LR and the
# update is the same as with a single group.
critic_optimizer = AdamW(
    [
        {"params": list(critic.protbert.parameters())},
        {"params": list(critic.classifier.parameters())},
    ],
    lr=args.lr_critic,
    betas=(0.9, 0.999),
    weight_decay=args.wd_critic,
)

# --------------------------
# Hyperparameters / Settings
# --------------------------
n_epochs = args.n_epochs
n_critic = args.n_critic
lambda_gp = args.lambda_gp
lambda_kl = args.lambda_kl
initial_masking_rate = 0.9
iteration_fill_rate = args.iteration_fill_rate
temperature = args.temperature


# -----------------------
# W&B Initialization
# -----------------------
wandb_tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
wandb.init(
    project="protgen-gan",
    name=args.run_name,
    mode=cast(
        Literal["online", "offline", "disabled", "shared"],
        os.environ.get("WANDB_MODE", "online"),
    ),
    tags=wandb_tags,
    config={
        "n_critic": args.n_critic,
        "lambda_gp": args.lambda_gp,
        "lambda_kl": args.lambda_kl,
        "lr_gen": args.lr_gen,
        "lr_critic": args.lr_critic,
        "wd_gen": args.wd_gen,
        "wd_critic": args.wd_critic,
        "n_epochs": args.n_epochs,
        "batch_size": args.batch_size,
        "num_eval_sequences": args.num_eval_sequences,
        "eval_batch_size": args.eval_batch_size,
        "temperature": args.temperature,
        "seed": args.seed,
        "holdout_size": args.holdout_size,
        "holdout_eval_fakes": args.holdout_eval_fakes,
        "loss_log_every": args.loss_log_every,
        "critic_unfreeze_epoch": args.critic_unfreeze_epoch,
        "gen_unfreeze_epoch": args.gen_unfreeze_epoch,
        "critic_lr_after_warmup": (
            args.critic_lr_after_warmup
            if args.critic_lr_after_warmup is not None
            else args.lr_critic
        ),
        "critic_backbone_lr": args.critic_backbone_lr,
        "critic_backbone_warmup_steps": args.critic_backbone_warmup_steps,
        "critic_trainable_top_layers": args.critic_trainable_top_layers,
        "critic_grad_clip": args.critic_grad_clip,
    },
)

# ESMFold Initialization — loaded on CPU, moved to GPU only during eval (saves ~2.8GB VRAM
# during training). Transfer adds ~10-20s per eval checkpoint.
esmfold_path = ESMFOLD_PATH
if args.num_eval_sequences > 0:
    esmfold_model = EsmForProteinFolding.from_pretrained(
        esmfold_path, low_cpu_mem_usage=True
    )
    esmfold_tokenizer = AutoTokenizer.from_pretrained(esmfold_path)
    esmfold_model.esm = esmfold_model.esm.half()
    esmfold_model.eval()
    # stays on CPU until run_evaluation moves it to device
else:
    esmfold_model = None
    esmfold_tokenizer = None


def generate_fakes_for_batch(
    generator,
    tokenizer,
    input_ids,
    attention_mask,
    initial_mask_rate,
    iteration_rate,
    temperature,
    debug=False,
):
    device = input_ids.device
    meaningful_seq = (
        (input_ids != tokenizer.pad_token_id)
        & (input_ids != tokenizer.unk_token_id)
        & (input_ids != tokenizer.cls_token_id)
        & (input_ids != tokenizer.sep_token_id)
    )
    random_mask = torch.rand(input_ids.shape, device=device) < initial_mask_rate
    mask_indices = meaningful_seq & random_mask

    final_input_ids = input_ids.clone()
    final_input_ids[mask_indices] = tokenizer.mask_token_id

    current_mask_rate = initial_mask_rate
    iteration_count = 0

    while current_mask_rate > 0:
        iteration_count += 1
        updated_attention_mask = (
            # (final_input_ids != tokenizer.mask_token_id) &
            final_input_ids != tokenizer.pad_token_id
        ).long()

        final_input_ids = generator.generate(
            final_input_ids,
            updated_attention_mask,
            temperature=temperature,
            keep_percent=iteration_rate,
            current_rate=current_mask_rate,
        )
        if debug:
            print("*" * 50)
            print(f"Filling iteration #{iteration_count}")
        for i in range(final_input_ids.size(0)):
            tokens = final_input_ids[i].tolist()
            sample = tokenizer.convert_ids_to_tokens(tokens)
            mask_count = sample.count("[MASK]")
            total_meaningful = meaningful_seq[i].sum().item()
            mask_rate = mask_count / total_meaningful if total_meaningful > 0 else 0
            if debug:
                print(
                    f"  Batch element {i}, remaining [MASK]: {mask_count}, mask rate: {mask_rate:.2f}"
                )

        current_mask_rate = max(0, current_mask_rate - iteration_rate)
        if (final_input_ids == tokenizer.mask_token_id).sum() == 0:
            if debug:
                print("No [MASK] tokens remain; exiting fill loop.")
            break

    return final_input_ids


# ------------------------------------------------------------
# Helper: Freeze the ProtBERT layers during the first epoch
# ------------------------------------------------------------
def freeze_protbert(model, freeze=True):
    for p in model.protbert.parameters():
        p.requires_grad = not freeze


def unfreeze_critic_backbone(model, top_layers=-1):
    """Unfreeze the critic ProtBERT. top_layers >= 0 trains only the top K encoder layers."""
    if top_layers < 0:
        freeze_protbert(model, freeze=False)
    else:
        freeze_protbert(model, freeze=True)
        layers = model.protbert.bert.encoder.layer
        for layer in layers[max(0, len(layers) - top_layers) :]:
            for p in layer.parameters():
                p.requires_grad = True
    n_train = sum(p.numel() for p in model.protbert.parameters() if p.requires_grad)
    print(f"Critic backbone trainable parameters: {n_train / 1e6:.1f}M")


def term_grad_norm(term, params):
    """Pre-clip L2 norm of d(term)/d(params), measured without touching any .grad.

    Returns 0.0 when the term has no gradient path (for example the KL term when the
    generator is frozen) or when there are no trainable params. Keeps the graph alive
    so the real g_loss.backward() still works afterwards.
    """
    if term is None or not term.requires_grad or not params:
        return 0.0
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return sum(g.norm().item() ** 2 for g in grads if g is not None) ** 0.5


# ---------------- before training loop ----------------
warmup_head_lr = 1e-5  # head trains fast for 1 epoch
critic_lr_after_warmup = (
    args.critic_lr_after_warmup
    if args.critic_lr_after_warmup is not None
    else args.lr_critic
)

# freeze both backbones
freeze_protbert(generator, freeze=True)
freeze_protbert(critic, freeze=True)

# optional: make the head a bit faster for the warm-up epoch
for pg in critic_optimizer.param_groups:
    pg["lr"] = warmup_head_lr

# Critic backbone LR bookkeeping. backbone_base_lr is the LR the backbone group should have
# (before the optional linear warm-up); backbone_steps counts critic optimizer steps taken
# since the backbone began to train.
critic_backbone_group = critic_optimizer.param_groups[0]
backbone_base_lr = warmup_head_lr
backbone_active = False
backbone_steps = 0
last_critic_grad_norm = None


# ------------------------------------------------------------
# Helper: evaluation + W&B logging
# ------------------------------------------------------------
def run_evaluation(epoch_idx, batch_idx, critic_loss_val, gen_loss_val, tag="eval"):
    """
    Always logs losses. Runs structural eval only when num_eval_sequences > 0.
    """
    log_dict = {
        "epoch": epoch_idx + 1,
        "batch": batch_idx,
        "critic_loss_epoch_avg": critic_loss_val,
        "generator_loss": gen_loss_val,
        "tag": tag,
    }

    if args.num_eval_sequences == 0:
        wandb.log(log_dict)
        return

    print("=" * 20)
    print(f"[{tag}] Epoch {epoch_idx + 1}  Batch {batch_idx} ")

    generated_sequences = generate_fake_sequences(
        generator=generator,
        tokenizer=tokenizer,
        num_sequences=args.num_eval_sequences,
        temperature=args.temperature,
        device=device,
    )

    unique_ratio = len(set(generated_sequences)) / len(generated_sequences)

    assert esmfold_model is not None  # guaranteed by the num_eval_sequences>0 guard above
    esmfold_model.to(device)  # type: ignore[arg-type]  # transformers stub misresolves .to() against __call__
    avg_plddt_score, _ = calculate_plddt_scores_and_save_pdb(
        generated_sequences,
        esmfold_tokenizer,
        esmfold_model,
        batch_size=args.eval_batch_size,
        num_sequences=args.num_eval_sequences,
        run_name=args.run_name,
        device=device,
    )
    esmfold_model.to("cpu")  # type: ignore[arg-type]
    torch.cuda.empty_cache()

    avg_scAcc = calculate_mpnn_alignment_metric(
        generated_sequences=generated_sequences,
        num_sequences=args.num_eval_sequences,
        batch_size=args.eval_batch_size,
        device=device,
        run_name=args.run_name,
    )

    avg_progres = compute_average_progres_score(
        num_sequences=args.num_eval_sequences, run_name=args.run_name
    )
    avg_pairwise_tm_score = calculate_pairwise_tm_score(
        run_name=args.run_name, num_sequences=args.num_eval_sequences
    )

    log_dict.update(
        {
            "plddt_score": avg_plddt_score,
            "scAccuracy": avg_scAcc,
            "progres": avg_progres,
            "pairwise_tm": avg_pairwise_tm_score,
            "unique_ratio": unique_ratio,
        }
    )
    wandb.log(log_dict)
    clean_m8_folder()


def run_holdout_eval(epoch_idx, batch_idx, tag="holdout"):
    """
    Scores the held-out real sequences the critic never trains on. Logs mean AND std
    of per-example scores — a saturated critic_loss with healthy score std means
    genuine convergence; std collapsing toward 0 means the critic stopped being a
    function of its input at all (CLAUDE.md item 20).
    """
    if holdout_loader is None:
        return

    critic.eval()
    real_scores_all = []
    with torch.no_grad():
        for batch in holdout_loader:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            embeds = critic.protbert.bert.embeddings(input_ids=input_ids)
            scores = critic(embeds, attention_mask=attn_mask)
            real_scores_all.append(scores.squeeze(-1).cpu())
    critic.train()
    real_scores_t = torch.cat(real_scores_all)

    log_dict = {
        "epoch": epoch_idx + 1,
        "batch": batch_idx,
        "holdout_real_score_mean": real_scores_t.mean().item(),
        "holdout_real_score_std": real_scores_t.std().item(),
        "tag": tag,
    }

    if args.holdout_eval_fakes and args.num_eval_sequences > 0:
        fake_seqs = generate_fake_sequences(
            generator=generator,
            tokenizer=tokenizer,
            num_sequences=min(args.num_eval_sequences, holdout_size),
            temperature=args.temperature,
            device=device,
        )
        fake_batch = tokenizer(
            fake_seqs,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        critic.eval()
        with torch.no_grad():
            fake_embeds = critic.protbert.bert.embeddings(
                input_ids=fake_batch["input_ids"]
            )
            fake_scores = critic(
                fake_embeds, attention_mask=fake_batch["attention_mask"]
            )
        critic.train()
        fake_scores_t = fake_scores.squeeze(-1).cpu()
        log_dict.update(
            {
                "holdout_fake_score_mean": fake_scores_t.mean().item(),
                "holdout_fake_score_std": fake_scores_t.std().item(),
            }
        )

    wandb.log(log_dict)


# ------------------------------------------------------------
# MAIN TRAINING LOOP
# ------------------------------------------------------------
for epoch in range(n_epochs):
    print(f"Epoch {epoch + 1}/{n_epochs}")

    gen_dl, critic_dl = get_dynamic_dataloaders(
        tokenized_full_dataset, batch_size=args.batch_size, n_critic=args.n_critic
    )
    num_gen_batches = len(gen_dl)
    # batch_number increments once per outer while-loop cycle, and each cycle consumes
    # n_critic+1 gen batches (n_critic for the critic sub-steps' fake data, 1 for the
    # generator update) — so the outer-loop iteration count, not len(gen_dl) itself, is
    # what batch_number actually ranges over in an epoch.
    max_outer_iters = num_gen_batches // (n_critic + 1)
    mid_batch_idx = max_outer_iters // 2

    gen_iter, critic_iter = iter(gen_dl), iter(critic_dl)

    batch_number = 0
    epoch_c_loss_sum = 0.0
    epoch_g_loss_sum = 0.0

    # ----------------- epoch-boundary schedule -----------------
    # The critic LR leaves its warm-up value at the start of epoch 2 in every
    # configuration. Each backbone then unfreezes at its own epoch (defaults: both at
    # epoch index 1, which reproduces the earlier all-at-once behavior).
    if epoch == 1:
        for pg in critic_optimizer.param_groups:
            pg["lr"] = critic_lr_after_warmup
        backbone_base_lr = (
            args.critic_backbone_lr
            if args.critic_backbone_lr is not None
            else critic_lr_after_warmup
        )
        print(
            f"Critic LR set to {critic_lr_after_warmup:g} (backbone {backbone_base_lr:g}) "
            "at start of epoch 2"
        )
    if epoch == args.critic_unfreeze_epoch:
        unfreeze_critic_backbone(critic, args.critic_trainable_top_layers)
        backbone_active = True
        print(f"Critic backbone unfrozen at start of epoch {epoch + 1}")
    if epoch == args.gen_unfreeze_epoch:
        freeze_protbert(generator, freeze=False)
        print(f"Generator backbone unfrozen at start of epoch {epoch + 1}")

    while True:
        critic_loss_val = 0.0
        break_epoch = False
        real_scores_list, fake_scores_list = [], []

        # ----- n_critic updates -----
        for _ in range(n_critic):
            try:
                real_batch = next(critic_iter)
            except StopIteration:
                critic_iter = iter(critic_dl)
                real_batch = next(critic_iter)

            real_data = real_batch["input_ids"].to(device)
            attn_mask_real = real_batch["attention_mask"].to(device)

            try:
                gen_batch = next(gen_iter)
            except StopIteration:
                break_epoch = True
                break

            input_ids_gen = gen_batch["input_ids"].to(device)
            attn_mask_gen = gen_batch["attention_mask"].to(device)

            fake_data = generate_fakes_for_batch(
                generator,
                tokenizer,
                input_ids_gen,
                attn_mask_gen,
                initial_masking_rate,
                iteration_fill_rate,
                temperature,
            ).detach()
            fake_mask = (fake_data != tokenizer.pad_token_id).long()

            # Both real and fake through the same embedding layer — identical format
            # so the critic cannot distinguish real from fake by embedding sparsity.
            real_embeds = critic.protbert.bert.embeddings(input_ids=real_data)
            fake_embeds_hard = critic.protbert.bert.embeddings(input_ids=fake_data)

            critic_optimizer.zero_grad()
            gp = compute_gradient_penalty(
                critic,
                real_embeds,
                fake_embeds_hard,
                attn_mask_real,
                fake_mask,
                device,
            )
            real_scores = critic(real_embeds, attention_mask=attn_mask_real)
            fake_scores = critic(fake_embeds_hard, attention_mask=fake_mask)
            c_loss = critic_loss(real_scores, fake_scores, gp, lambda_gp)
            c_loss.backward()
            if args.critic_grad_clip > 0:
                last_critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                    critic.parameters(), args.critic_grad_clip
                ).item()
            if backbone_active:
                backbone_steps += 1
                warm = args.critic_backbone_warmup_steps
                mult = min(1.0, backbone_steps / warm) if warm > 0 else 1.0
                critic_backbone_group["lr"] = backbone_base_lr * mult
            critic_optimizer.step()

            critic_loss_val += c_loss.item()
            real_scores_list.append(real_scores.detach().squeeze(-1).cpu())
            fake_scores_list.append(fake_scores.detach().squeeze(-1).cpu())

        if break_epoch:
            break

        critic_loss_val /= n_critic
        epoch_c_loss_sum += critic_loss_val

        # -------- fine-grained loss/score logging (independent of run_evaluation) --------
        if args.loss_log_every > 0 and batch_number % args.loss_log_every == 0:
            real_cat = torch.cat(real_scores_list)
            fake_cat = torch.cat(fake_scores_list)
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "batch": batch_number,
                    "critic_loss_step": critic_loss_val,
                    "critic_grad_norm": (
                        last_critic_grad_norm
                        if args.critic_grad_clip > 0
                        else sum(
                            p.grad.norm().item() ** 2
                            for p in critic.parameters()
                            if p.grad is not None
                        )
                        ** 0.5
                    ),
                    "critic_backbone_lr": critic_backbone_group["lr"] if backbone_active else 0.0,
                    "train_real_score_mean": real_cat.mean().item(),
                    "train_real_score_std": real_cat.std().item(),
                    "train_fake_score_mean": fake_cat.mean().item(),
                    "train_fake_score_std": fake_cat.std().item(),
                    "tag": "step",
                }
            )

        # ----- 1× generator update -----
        try:
            gen_batch = next(gen_iter)
        except StopIteration:
            break

        input_ids_gen = gen_batch["input_ids"].to(device)
        attn_mask_gen = gen_batch["attention_mask"].to(device)

        fake_data = generate_fakes_for_batch(
            generator,
            tokenizer,
            input_ids_gen,
            attn_mask_gen,
            initial_masking_rate,
            iteration_fill_rate,
            temperature,
        )
        attn_mask_fake = (fake_data != tokenizer.pad_token_id).long()

        # Soft path: one generator forward pass builds the gradient graph (K=1).
        # The iterative fill loop above is NOT in this graph.
        soft_embeds, gen_probs, temperature, remask_positions, masked_input = (
            compute_soft_embeds(
                generator,
                critic,
                fake_data,
                attn_mask_fake,
                temperature,
                tokenizer,
            )
        )
        gen_optimizer.zero_grad()
        gen_max_prob, gen_entropy = compute_confidence_metrics(
            gen_probs, remask_positions
        )
        wandb.log(
            {"gen_max_prob": gen_max_prob.item(), "gen_entropy": gen_entropy.item()}
        )
        fake_scores = critic(soft_embeds, attention_mask=attn_mask_fake)
        adv_loss = generator_loss(fake_scores)
        kl_term = None
        if lambda_kl > 0:
            kl_loss = compute_kl_anchor(
                gen_probs,
                ref_protbert,
                masked_input,
                attn_mask_fake,
                temperature,
                remask_positions,
            )
            kl_term = lambda_kl * kl_loss
            g_loss = adv_loss + kl_term
            wandb.log({"kl_loss": kl_loss.item()})
        else:
            g_loss = adv_loss

        if not (torch.isnan(g_loss) or torch.isinf(g_loss)):
            # Gradient split (measurement only): size of the critic's push and of the
            # KL anchor's push on the generator, separately, at the logged steps.
            if args.loss_log_every > 0 and batch_number % args.loss_log_every == 0:
                split_params = [
                    p for p in generator.protbert.parameters() if p.requires_grad
                ]
                adv_gn = term_grad_norm(adv_loss, split_params)
                kl_gn = term_grad_norm(kl_term, split_params)
                wandb.log({"gen_grad_norm_adv": adv_gn, "gen_grad_norm_kl": kl_gn})
                print(
                    f"[grad-split] epoch {epoch + 1} batch {batch_number}: "
                    f"adv={adv_gn:.4g} kl={kl_gn:.4g}"
                )
            g_loss.backward()
            gen_grad_norm = (
                sum(
                    p.grad.norm().item() ** 2
                    for p in generator.protbert.parameters()
                    if p.grad is not None
                )
                ** 0.5
            )
            wandb.log({"gen_grad_norm": gen_grad_norm})
            torch.nn.utils.clip_grad_norm_(
                generator.protbert.parameters(), max_norm=1.0
            )
            gen_optimizer.step()
        else:
            wandb.log({"gen_grad_norm": 0.0})

        epoch_g_loss_sum += g_loss.item()

        # -------- baseline evaluation (epoch-0 start only) --------
        if epoch == 0 and batch_number == 0:
            run_evaluation(epoch, 0, critic_loss_val, g_loss.item(), tag="baseline")
            run_holdout_eval(epoch, 0, tag="baseline")

        # -------- MID-EPOCH evaluation --------
        # run_evaluation's structural pipeline (ESMFold/scAccuracy/progres/pairwise_tm) is
        # deliberately NOT called here — baseline/end already give per-epoch structural
        # trend, and mid_batch_idx used to be unreachable for n_critic>=2 (see fix above),
        # so nobody has relied on a mid-epoch structural signal. run_holdout_eval is cheap
        # (no ESMFold) and is the actual diagnostic this mid-epoch point exists for.
        if batch_number == mid_batch_idx:
            run_holdout_eval(epoch, batch_number, tag="mid")

        batch_number += 1

    # ================= end-of-epoch =================
    avg_c_epoch = epoch_c_loss_sum / batch_number
    avg_g_epoch = epoch_g_loss_sum / batch_number

    run_evaluation(epoch, batch_number, avg_c_epoch, avg_g_epoch, tag="end")
    run_holdout_eval(epoch, batch_number, tag="end")

    # ---------- (model saving code stays unchanged) ----------

    checkpoint_dir = CHECKPOINT_DIR
    save_dir = f"{checkpoint_dir}/{args.run_name}/epoch_{epoch + 1}"
    os.makedirs(save_dir, exist_ok=True)

    critic_bert_dir = f"{save_dir}/critic_bert"
    critic.protbert.save_pretrained(critic_bert_dir)

    critic_classifier_path = f"{save_dir}/critic_classifier.pth"
    torch.save(critic.classifier.state_dict(), critic_classifier_path)

    gen_dir = f"{save_dir}/generator_bert"
    generator.protbert.save_pretrained(gen_dir)

    if args.save_optimizer_state:
        torch.save(gen_optimizer.state_dict(), f"{save_dir}/gen_optimizer.pth")
        torch.save(critic_optimizer.state_dict(), f"{save_dir}/critic_optimizer.pth")

    print(f"Models saved for epoch {epoch + 1}:")
    print(f" - Critic ProtBERT saved at: {critic_bert_dir}")
    print(f" - Critic Classifier saved at: {critic_classifier_path}")
    print(f" - Generator ProtBERT saved at: {gen_dir}")
    if args.save_optimizer_state:
        print(f" - Optimizer states saved at: {save_dir}/")

    if args.keep_last_n_checkpoints > 0:
        run_dir = f"{checkpoint_dir}/{args.run_name}"
        for old_epoch in range(1, epoch + 2 - args.keep_last_n_checkpoints):
            old_dir = f"{run_dir}/epoch_{old_epoch}"
            if os.path.isdir(old_dir):
                shutil.rmtree(old_dir)
                print(f" - Pruned old checkpoint: {old_dir}")
