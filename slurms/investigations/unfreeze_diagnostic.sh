#!/bin/bash
#SBATCH --job-name=unfreeze_diag
#SBATCH --output=outputs/10p/unfreeze_diag_%a.out
#SBATCH --error=outputs/10p/unfreeze_diag_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=1-27

# Submit with:
#   sbatch --account=etur29 --qos=acc_ehpc slurms/investigations/unfreeze_diagnostic.sh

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

# Follow-up to docs/investigations/lambda-gp-diagnostic-2026-08.md (TODO item 20).
# The critic's score std collapsed within ~100 steps after the epoch-1 -> epoch-2 boundary in
# all four lambda_gp arms, at every lambda_gp (0 to 10). At that one step three things change
# together: the critic ProtBERT starts training, the generator ProtBERT starts training, and
# the critic LR jumps from 1e-5 to 5e-5. This sweep pulls them apart. The lambda_gp=5 run
# (19y835y0) collapsed much later (~step 1820), so the base arm run with 3 seeds also measures
# how much the collapse timing varies between identical configurations.
#
# 9 arms x 3 seeds = 27 tasks, seed-major: tasks 1-9 are seed 89, 10-18 seed 90, 19-27 seed 91,
# so one complete seed of every arm finishes first if the queue is slow.
#
# Epoch indices below are 0-based: 1 = start of epoch 2 (the old hardcoded unfreeze point),
# -1 = never. The critic LR always leaves its 1e-5 warm-up at the start of epoch 2.
#
#   arm          critic ProtBERT   generator ProtBERT   critic LR from ep.2   lambda_kl        lambda_gp
#   base         epoch idx 1       epoch idx 1          5e-5                  0.05             5
#   critic-only  epoch idx 1       never                5e-5                  0.05             5
#   gen-only     never             epoch idx 1          5e-5                  0.05             5
#   none         never             never                5e-5                  0.05             5
#   staged-gen   epoch idx 1       epoch idx 3          5e-5                  0.05             5
#   staged-crit  epoch idx 3       epoch idx 1          5e-5                  0.05             5
#   lowlr        epoch idx 1       epoch idx 1          1e-5 (no jump)        0.05             5
#   base-kl0     epoch idx 1       epoch idx 1          5e-5                  0 (anchor off)   5
#   base-gp0     epoch idx 1       epoch idx 1          5e-5                  0.05             0 (penalty off)
# base, base-kl0 and base-gp0 form a 2-by-2 with the anchor and the penalty on or off.
#
# Everything else matches the lambda_gp diagnostic: n_critic 4, lr_gen 5e-6,
# lr_critic 5e-5, 8 epochs, holdout 200. --holdout_eval_fakes is on this time, and the new
# gen_grad_norm_adv / gen_grad_norm_kl metrics split the generator gradient into the critic
# part and the KL-anchor part (measurement only, logged every --loss_log_every batches).
arm_list=(base critic-only gen-only none staged-gen staged-crit lowlr base-kl0 base-gp0)
crit_ep_list=(1 1 -1 -1 1 3 1 1 1)
gen_ep_list=(1 -1 1 -1 3 1 1 1 1)
lr_after_list=(5e-5 5e-5 5e-5 5e-5 5e-5 5e-5 1e-5 5e-5 5e-5)
kl_list=(0.05 0.05 0.05 0.05 0.05 0.05 0.05 0 0.05)
gp_list=(5 5 5 5 5 5 5 5 0)
seed_list=(89 90 91)

idx=$(( SLURM_ARRAY_TASK_ID - 1 ))
n_arms=${#arm_list[@]}
arm_i=$(( idx % n_arms ))
seed_i=$(( idx / n_arms ))

arm=${arm_list[$arm_i]}
crit_ep=${crit_ep_list[$arm_i]}
gen_ep=${gen_ep_list[$arm_i]}
lr_after=${lr_after_list[$arm_i]}
lambda_kl=${kl_list[$arm_i]}
lambda_gp=${gp_list[$arm_i]}
seed=${seed_list[$seed_i]}

# Construct a run name
run_name="unfreeze-diag-${arm}-s${seed}"

run_train() {
  python 10p_train.py \
    --n_critic    4 \
    --lambda_gp   $lambda_gp \
    --lambda_kl   $lambda_kl \
    --lr_gen      5e-6 \
    --lr_critic   5e-5 \
    --temperature 1.0 \
    --n_epochs    8 \
    --batch_size  8 \
    --num_eval_sequences 30 \
    --holdout_size 200 \
    --holdout_eval_fakes \
    --loss_log_every 25 \
    --critic_unfreeze_epoch $crit_ep \
    --gen_unfreeze_epoch    $gen_ep \
    --critic_lr_after_warmup $lr_after \
    --seed        $seed \
    --run_name    $run_name \
    --wandb_tags  unfreeze-diagnostic,seeded
}

# Startup retry. The first submission (job 50352817) waited about 12.5 hours in the queue, then
# all 27 tasks died within a minute on 11 different nodes with the same GPFS read error
# (ImportError ... math.cpython-312 ... Input/output error) before any training code ran. The
# file was readable again right after. So a run that fails within the first 5 minutes is retried
# up to 3 times, 60 s apart. A failure after more than 5 minutes is a real failure and is not
# retried, so a broken run never loops.
for attempt in 1 2 3; do
    t0=$SECONDS
    run_train && exit 0
    rc=$?
    echo "Training exited with code $rc after $(( SECONDS - t0 )) s (attempt $attempt of 3)" >&2
    if (( SECONDS - t0 > 300 )); then
        exit $rc
    fi
    sleep 60
done
exit $rc
