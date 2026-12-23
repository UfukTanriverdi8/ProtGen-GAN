#!/bin/bash
#SBATCH --job-name=critic_grid
#SBATCH --output=outputs/10p/critic_grid_%a.out
#SBATCH --error=outputs/10p/critic_grid_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=1-27

# Submit with:
#   sbatch --account=etur29 --qos=acc_ehpc slurms/investigations/critic_backbone_grid.sh

# Keep HF offline flags if you need them:
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Load secrets (WANDB_API_KEY, etc.) from the repo's .env file — gitignored, never committed.
if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# Your Conda + PROGRES settings
export SOURCE_DIR=/gpfs/projects/etur29/ufuk
source /gpfs/projects/etur29/ufuk/envs/protgen-gan/bin/activate
export PROGRES_DATA_DIR=/gpfs/projects/etur29/ufuk/progres/

# Make Python prints unbuffered so you see them live in your .out file
export PYTHONUNBUFFERED=1

# Follow-up to docs/investigations/critic-collapse-inspection-2026-12.md (TODO item 20).
# The critic collapses after its ProtBERT backbone starts to train, and the collapsed
# backbone gives every token the same vector. This grid looks for training settings that
# keep the critic backbone alive. All arms use the critic-only setup of the unfreeze
# diagnostic: the generator never trains (--gen_unfreeze_epoch -1), so nothing else moves.
# That arm collapsed after 50, 125 and 125 batches (seeds 89, 90, 91) with the old settings.
#
# 9 arms x 3 seeds = 27 tasks, seed-major: tasks 1-9 are seed 89, 10-18 seed 90, 19-27 seed 91.
#
# Every run trains 4 epochs. Epoch 1 trains only the critic head (as in all earlier runs) and
# the critic backbone starts to train at the start of epoch 2 (epoch index 1), except in the
# nofreeze arm (index 0). The critic head keeps 5e-5 from epoch 2 on in every arm. One batch
# is n_critic = 4 critic optimizer steps, so a warm-up of 1000 steps is 250 batches.
#
#   arm         backbone LR   warm-up steps   trainable layers   grad clip   unfreeze at
#   bb1e-6      1e-6          0               all                none        epoch idx 1
#   bb1e-7      1e-7          0               all                none        epoch idx 1
#   warmup1000  5e-5          1000            all                none        epoch idx 1
#   bb2e-4      2e-4          0               all                none        epoch idx 1
#   top4        5e-5          0               top 4 of 30        none        epoch idx 1
#   top8        5e-5          0               top 8 of 30        none        epoch idx 1
#   clip1       5e-5          0               all                1.0         epoch idx 1
#   gentle      1e-6          1000            all                1.0         epoch idx 1
#   nofreeze    5e-5          0               all                none        epoch idx 0
#
# The earlier critic-only runs (50, 125, 125 batches to collapse) are the reference with
# the old settings, because with default flags the new code is bit-identical to the old code.
# bb2e-4 is the higher-rate control. If higher rates collapse faster and lower rates later or
# never, the learning rate matters.
#
# After training, each task inspects its own final critic checkpoint with
# investigations/critic_collapse/inspect_critic_checkpoints.py and writes the result to
# outputs/critic_grid/<run_name>.json, so no checkpoint has to be copied off MN5.
# Other settings match the unfreeze diagnostic: lambda_gp 5, lambda_kl 0.05, n_critic 4,
# lr_gen 5e-6 (unused, the generator is frozen), batch size 8, 30 evaluation sequences, holdout 200.

arm_list=(bb1e-6 bb1e-7 warmup1000 bb2e-4 top4 top8 clip1 gentle nofreeze)
bb_list=(1e-6 1e-7 default 2e-4 default default default 1e-6 default)
warm_list=(0 0 1000 0 0 0 0 1000 0)
top_list=(-1 -1 -1 -1 4 8 -1 -1 -1)
clip_list=(0 0 0 0 0 0 1.0 1.0 0)
crit_ep_list=(1 1 1 1 1 1 1 1 0)
seed_list=(89 90 91)
n_epochs=4

idx=$(( SLURM_ARRAY_TASK_ID - 1 ))
n_arms=${#arm_list[@]}
arm_i=$(( idx % n_arms ))
seed_i=$(( idx / n_arms ))

arm=${arm_list[$arm_i]}
bb_lr=${bb_list[$arm_i]}
warm=${warm_list[$arm_i]}
top_k=${top_list[$arm_i]}
clip=${clip_list[$arm_i]}
crit_ep=${crit_ep_list[$arm_i]}
seed=${seed_list[$seed_i]}

run_name="critic-grid-${arm}-s${seed}"

# Optional flags, only set when the arm changes them from the default.
extra=()
if [ "$bb_lr" != "default" ]; then extra+=(--critic_backbone_lr "$bb_lr"); fi
if [ "$warm" != "0" ]; then extra+=(--critic_backbone_warmup_steps "$warm"); fi
if [ "$top_k" != "-1" ]; then extra+=(--critic_trainable_top_layers "$top_k"); fi
if [ "$clip" != "0" ]; then extra+=(--critic_grad_clip "$clip"); fi

run_train() {
  python 10p_train.py \
    --n_critic    4 \
    --lambda_gp   5 \
    --lambda_kl   0.05 \
    --lr_gen      5e-6 \
    --lr_critic   5e-5 \
    --temperature 1.0 \
    --n_epochs    $n_epochs \
    --batch_size  8 \
    --num_eval_sequences 30 \
    --holdout_size 200 \
    --holdout_eval_fakes \
    --loss_log_every 25 \
    --critic_unfreeze_epoch $crit_ep \
    --gen_unfreeze_epoch    -1 \
    "${extra[@]}" \
    --seed        $seed \
    --run_name    $run_name \
    --wandb_tags  critic-backbone-grid,seeded
}

# Look inside the final critic checkpoint. Failure here does not fail the task, because the
# training result is already saved.
run_inspect() {
  mkdir -p outputs/critic_grid
  python investigations/critic_collapse/inspect_critic_checkpoints.py \
    --n 100 \
    --ckpt "${run_name}=${SOURCE_DIR}/gan-checkpoints/${run_name}/epoch_${n_epochs}" \
    --out "outputs/critic_grid/${run_name}.json" \
    > "outputs/critic_grid/${run_name}.log" 2>&1 \
    || echo "Inspection failed for ${run_name}, see outputs/critic_grid/${run_name}.log" >&2
}

# Startup retry, as in the unfreeze diagnostic (job 50352817 died on a GPFS read error before
# any training code ran). A run that fails within the first 5 minutes is retried up to 3
# times, 60 s apart. A later failure is a real failure and is not retried.
for attempt in 1 2 3; do
    t0=$SECONDS
    run_train
    rc=$?
    if [ $rc -eq 0 ]; then
        run_inspect
        exit 0
    fi
    echo "Training exited with code $rc after $(( SECONDS - t0 )) s (attempt $attempt of 3)" >&2
    if (( SECONDS - t0 > 300 )); then
        exit $rc
    fi
    sleep 60
done
exit $rc
