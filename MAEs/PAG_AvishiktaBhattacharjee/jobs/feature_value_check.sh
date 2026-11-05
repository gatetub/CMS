#!/bin/bash
#SBATCH -A m4392
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -q shared
#SBATCH -t 02:00:00
#SBATCH -J feature_value_check
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 32
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out
##SBATCH --mail-user=<your email>
##SBATCH --mail-type=ALL

# Measure whether the JetClass branches we do not load carry classification value.
# No GPU: this fits gradient-boosted trees on jet-level summaries, not a transformer.
# The other jobs here charge the GPU allocation (-A m4392_g); this one charges the
# CPU allocation. If your CPU allocation is named differently, change -A above.
#
# Submit from the project root with the directory holding the JetClass ROOT files:
#     sbatch jobs/feature_value_check.sh /path/to/JetClass/val_5M
#     sbatch jobs/feature_value_check.sh /path/to/JetClass/val_5M 500000
#
# Needs the raw ROOT files, NOT the npz -- that archive has already dropped the
# branches under test. The table lands in logs/slurm-feature_value_check-<job id>.out
# and is appended to logs/feature_value_check.csv.

DATA_DIR=${1:?"usage: sbatch jobs/feature_value_check.sh <JetClass ROOT dir> [max jets]"}
MAX_JETS=${2:-200000}
OUT=${3:-logs/feature_value_check.csv}

cd "$SLURM_SUBMIT_DIR"
source jobs/setup_env.sh

echo "Node list: $SLURM_NODELIST"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: $DATA_DIR is not a directory" >&2
    exit 1
fi

echo "Data directory: $DATA_DIR"
echo "Jets          : $MAX_JETS"
echo "CSV           : $OUT"

srun --unbuffered --export=ALL python -m scripts.feature_value_check \
    --data-dir "$DATA_DIR" \
    --max-jets "$MAX_JETS" \
    --out "$OUT"
