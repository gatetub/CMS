#!/bin/bash
# Submit the PROBABILISTIC ungated LorentzParT chain with one command. Same architecture and the same
# ungated attention as jobs/run_all_PAunG_LorentzParT.sh -- the one difference is that pretraining
# predicts a distribution per masked particle instead of a point, so the encoder is pushed to model
# fluctuation width. Run it on a login node (not with sbatch), from the project root:
#     bash jobs/run_all_PAunG_LorentzParT_nll.sh            # also submits the pretraining
#     bash jobs/run_all_PAunG_LorentzParT_nll.sh <jobid>    # chains after a pretraining already queued
#
#   pretrain_PAunG_nll ──┬── evaluate (pretraining: reconstruction plot)
#                        └── train_PAunG_nll ── evaluate (ROC, confusion matrix)
#
# Everything lands in logs/PAunG_NLL/ and plots/PAunG_NLL/, apart from the point-prediction baseline,
# so the two confusion matrices can be compared directly. If a stage fails, the stages after it are
# cancelled automatically.
#
# The comparison this chain exists to make:
#     plots/PAunG/LorentzParT/<run>_confusion_matrix.png       point-prediction pretraining
#     plots/PAunG_NLL/LorentzParT/<run>_confusion_matrix.png   probabilistic pretraining
# The hypothesis is narrow -- the H->bb and H->cc rows should improve and the rest should barely move.
# A flat result points back at the information ceiling rather than the representation.
set -euo pipefail
cd "$(dirname "$0")/.."

submit() { sbatch --parsable "$@" | cut -d';' -f1; }
after() { submit --kill-on-invalid-dep=yes --dependency=afterok:"$1" "${@:2}"; }

if [ $# -ge 1 ]; then
    PRE=$1
else
    queued=$(squeue --me --noheader --name=pretrain_PAunG_LorentzParT_nll --format=%i) \
        || { echo "Could not read the queue with squeue; please try again." >&2; exit 1; }
    queued=$(echo $queued)
    if [ -n "$queued" ]; then
        echo "A pretrain_PAunG_LorentzParT_nll job is already in the queue: $queued"
        echo "Chain after it:      bash jobs/run_all_PAunG_LorentzParT_nll.sh <jobid>"
        echo "or cancel it first:  scancel <jobid>"
        exit 1
    fi
    PRE=$(submit jobs/pretrain_PAunG_LorentzParT_nll.sh)
fi

EVAL_PRE=$(after "$PRE" jobs/evaluate_PAunG_LorentzParT.sh "$PRE" ./configs/pretrain_PAunG_LorentzParT_nll.yaml)
TRAIN=$(after "$PRE" jobs/train_PAunG_LorentzParT_nll.sh "$PRE")
EVAL=$(after "$TRAIN" jobs/evaluate_PAunG_LorentzParT.sh "$TRAIN" ./configs/train_PAunG_LorentzParT_nll.yaml)

echo "Probabilistic ungated (PAunG-NLL) LorentzParT pipeline submitted:"
printf '  %-42s %s\n' \
    "pretrain_PAunG_LorentzParT_nll" "$PRE" \
    "evaluate pretraining (after $PRE)" "$EVAL_PRE" \
    "train_PAunG_LorentzParT_nll (after $PRE)" "$TRAIN" \
    "evaluate classifier (after $TRAIN)" "$EVAL"
echo "Check with: squeue --me   (waiting stages show (Dependency))"
