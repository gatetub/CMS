#!/bin/bash
#SBATCH -A m4392_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH -q shared
#SBATCH -t 01:00:00
#SBATCH -J compare_runs
#SBATCH --ntasks-per-node 1
#SBATCH --gpus-per-task 1
#SBATCH --cpus-per-task 32
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out
##SBATCH --mail-user=<your email>
##SBATCH --mail-type=ALL

# Does the probabilistic pretraining help the classifier, or do nothing? Scores two trained
# classifiers on the IDENTICAL test jets and reports a per-class verdict with McNemar's paired
# test, so a few points of drift cannot be read as a win. Submit from the project root with the
# two classifiers, or with the ids of the jobs that trained them:
#     sbatch jobs/compare_runs.sh <baseline .pt | job id> <candidate .pt | job id>
#
# Typically:
#     sbatch jobs/compare_runs.sh <train_PAunG job id> <train_PAunG_nll job id>
#
# The log ends with one of: HELPING / DOING NOTHING / SOMETHING MOVED, and the figure lands in
# plots/comparison/. Read it together with jobs/plot_mae_uncertainty.sh -- a "DOING NOTHING"
# verdict means something quite different if log_sigma collapsed during pretraining.

BASELINE=${1:?"usage: sbatch jobs/compare_runs.sh <baseline .pt | job id> <candidate .pt | job id>"}
CANDIDATE=${2:?"usage: sbatch jobs/compare_runs.sh <baseline .pt | job id> <candidate .pt | job id>"}
CONFIG=${3:-./configs/train_PAunG_LorentzParT.yaml}
NPZ_PATH=/global/homes/t/tapur/jetclass_balanced_1M.npz

cd "$SLURM_SUBMIT_DIR"
source jobs/setup_env.sh

echo "Node list: $SLURM_NODELIST"
nvidia-smi || true

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

source jobs/lib.sh
BASELINE=$(best_model "$BASELINE") || exit 1
CANDIDATE=$(best_model "$CANDIDATE") || exit 1
echo "Baseline  (point prediction): $BASELINE"
echo "Candidate (probabilistic)   : $CANDIDATE"

srun --unbuffered --export=ALL python -m scripts.compare_runs \
    --baseline "$BASELINE" \
    --candidate "$CANDIDATE" \
    --config-path "$CONFIG" \
    --name-baseline PAunG \
    --name-candidate PAunG_NLL \
    --npz-path "$NPZ_PATH"
