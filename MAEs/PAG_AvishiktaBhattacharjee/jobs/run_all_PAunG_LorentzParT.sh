#!/bin/bash
# Submit the fully ungated LorentzParT baseline with one command: no gate at either stage, so it is
# the control for the PAG chain. Every stage waits in the queue until the stage before it has finished
# successfully. Run it on a login node (not with sbatch), from the project root:
#     bash jobs/run_all_PAunG_LorentzParT.sh            # also submits the pretraining
#     bash jobs/run_all_PAunG_LorentzParT.sh <jobid>    # chains after a pretraining job already queued
#
#   pretrain_PAunG ──┬── evaluate_PAunG (pretraining: reconstruction plot)
#                    └── train_PAunG   ── evaluate_PAunG (ROC, confusion matrix)
#
# Everything lands in logs/PAunG/ and plots/PAunG/. If a stage fails, the stages after it are
# cancelled automatically.
set -euo pipefail
cd "$(dirname "$0")/.."

submit() { sbatch --parsable "$@" | cut -d';' -f1; }
after() { submit --kill-on-invalid-dep=yes --dependency=afterok:"$1" "${@:2}"; }

if [ $# -ge 1 ]; then
    PRE=$1
else
    queued=$(squeue --me --noheader --name=pretrain_PAunG_LorentzParT --format=%i) \
        || { echo "Could not read the queue with squeue; please try again." >&2; exit 1; }
    queued=$(echo $queued)
    if [ -n "$queued" ]; then
        echo "A pretrain_PAunG_LorentzParT job is already in the queue: $queued"
        echo "Chain after it:      bash jobs/run_all_PAunG_LorentzParT.sh <jobid>"
        echo "or cancel it first:  scancel <jobid>"
        exit 1
    fi
    PRE=$(submit jobs/pretrain_PAunG_LorentzParT.sh)
fi

EVAL_PRE=$(after "$PRE" jobs/evaluate_PAunG_LorentzParT.sh "$PRE" ./configs/pretrain_PAunG_LorentzParT.yaml)
TRAIN=$(after "$PRE" jobs/train_PAunG_LorentzParT.sh "$PRE")
EVAL=$(after "$TRAIN" jobs/evaluate_PAunG_LorentzParT.sh "$TRAIN")

echo "Fully ungated (PAunG) LorentzParT pipeline submitted:"
printf '  %-38s %s\n' \
    "pretrain_PAunG_LorentzParT" "$PRE" \
    "evaluate pretraining (after $PRE)" "$EVAL_PRE" \
    "train_PAunG_LorentzParT (after $PRE)" "$TRAIN" \
    "evaluate_PAunG (after $TRAIN)" "$EVAL"
echo "Check with: squeue --me   (waiting stages show (Dependency))"
