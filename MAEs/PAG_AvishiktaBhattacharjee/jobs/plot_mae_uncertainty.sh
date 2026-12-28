#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH -q shared
#SBATCH -t 01:00:00
#SBATCH -J plot_mae_uncertainty
#SBATCH --ntasks-per-node 1
#SBATCH --gpus-per-task 1
#SBATCH --cpus-per-task 32
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out
##SBATCH --mail-user=<your email>
##SBATCH --mail-type=ALL

# Uncertainty diagnostics for a PROBABILISTIC pretraining run (predict_sigma: True). Submit from
# the project root with the checkpoint, or with the id of the job that produced it:
#     sbatch jobs/plot_mae_uncertainty.sh logs/PAunG_NLL/LorentzParT/best/<run>.pt
#     sbatch jobs/plot_mae_uncertainty.sh <pretraining job id>
#
# Four PNGs land in plots/PAunG_NLL/LorentzParT/. The log also prints a per-feature verdict
# (healthy / COLLAPSED / CONSTANT / over- or underconfident), so a failed run is obvious without
# opening anything. Running this against a point-prediction checkpoint exits with an error.

BEST_MODEL=${1:?"usage: sbatch jobs/plot_mae_uncertainty.sh <checkpoint .pt | pretraining job id>"}
CONFIG=${2:-./configs/pretrain_PAunG_LorentzParT_nll.yaml}
NPZ_PATH=/global/homes/t/tapur/jetclass_balanced_1M.npz

cd "$SLURM_SUBMIT_DIR"
source jobs/setup_env.sh

echo "Node list: $SLURM_NODELIST"
nvidia-smi || true

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

source jobs/lib.sh
BEST_MODEL=$(best_model "$BEST_MODEL") || exit 1
echo "Model to inspect: $BEST_MODEL"

srun --unbuffered --export=ALL python -m scripts.plot_mae_uncertainty \
    --config-path "$CONFIG" \
    --best-model-path "$BEST_MODEL" \
    --npz-path "$NPZ_PATH"
