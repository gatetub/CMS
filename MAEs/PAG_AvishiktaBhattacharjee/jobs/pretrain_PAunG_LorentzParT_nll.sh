#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH -q shared
#SBATCH -t 36:00:00
#SBATCH -J pretrain_PAunG_LorentzParT_nll
#SBATCH --ntasks-per-node 1
#SBATCH --gpus-per-task 1
#SBATCH --cpus-per-task 32
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out
##SBATCH --mail-user=<your email>
##SBATCH --mail-type=ALL

# PROBABILISTIC self-supervised pretraining of LorentzParT WITHOUT the gate: the masked particle is
# predicted as a distribution (mean + log-spread per feature) and scored by Gaussian likelihood,
# so the pretext task can represent fluctuation WIDTH and not only the conditional median.
# Submit from the project root:
#     sbatch jobs/pretrain_PAunG_LorentzParT_nll.sh
#
# Optionally WARM START from an encoder you have already pretrained, instead of from scratch.
# Only encoder tensors are read, so a checkpoint from the old point-prediction pretraining drops
# in cleanly and the log-spread head simply starts fresh at sigma = 1:
#     sbatch jobs/pretrain_PAunG_LorentzParT_nll.sh logs/PAunG/LorentzParT/best/<run>.pt
#     sbatch jobs/pretrain_PAunG_LorentzParT_nll.sh <pretraining job id>
# Cheaper, but it muddies the experiment: the encoder already carries whatever point-prediction
# taught it, so a null result cannot distinguish "the objective does not help" from "the encoder
# was already in a basin the new objective could not leave". Start from scratch for the real test.
#
# Watch the log for the two extra fields on each line:
#     nll: <likelihood term>   log_sigma: <mean predicted log-spread>
# log_sigma starts at 0.000 (sigma = 1, zero-initialised head) and should settle somewhere negative
# as the model learns it can be confident. If it sinks to -6.000 and stays there it has hit the
# clamp and collapsed -- the run is a point predictor again; lower nll_coef or lengthen
# nll_warmup_epochs in configs/pretrain_PAunG_LorentzParT_nll.yaml and resubmit.
# The first 3 epochs are warmup: nll is reported but does not yet enter the gradient.
#
# The log ends with "Best model saved to: logs/PAunG_NLL/LorentzParT/best/<run>.pt", the input of
# train_PAunG_LorentzParT_nll.sh.

PRETRAINED=${1:-}
NPZ_PATH=/global/homes/t/tapur/jetclass_balanced_1M.npz

cd "$SLURM_SUBMIT_DIR"
source jobs/setup_env.sh

echo "Node list: $SLURM_NODELIST"
nvidia-smi || true

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

WEIGHTS_ARG=()
if [ -n "$PRETRAINED" ]; then
    source jobs/lib.sh
    PRETRAINED=$(best_model "$PRETRAINED") || exit 1
    echo "Warm starting the encoder from: $PRETRAINED"
    WEIGHTS_ARG=(--weights "$PRETRAINED")
else
    echo "Training the encoder from scratch (no --weights given)."
fi

srun --unbuffered --export=ALL python -m scripts.train_LorentzParT \
    --seed 42 \
    --config-path ./configs/pretrain_PAunG_LorentzParT_nll.yaml \
    "${WEIGHTS_ARG[@]}" \
    --npz-path "$NPZ_PATH"
