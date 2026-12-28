"""
Did the change help the model, or do nothing?

Two trained classifiers are scored on the IDENTICAL test jets and compared class by class. The
whole point is to answer that question with a number and a significance test instead of two
confusion-matrix PNGs in different folders and an impression.

Why paired statistics. Both models see the same jets, so the comparison is paired and McNemar's
test applies: of the jets where the two models disagree, how lopsided is the disagreement? Jets
that both get right, or both get wrong, carry no information about which is better and are
correctly ignored. An unpaired comparison of two accuracies would drown the signal in
jet-to-jet variation and need far more data to see the same effect.

Why this matters here. The probabilistic pretraining was aimed at ONE thing: the flavour block,
H->bb and H->cc, where the discriminating observable is fragmentation width. A result where only
those rows move is the hypothesis confirmed. A result where every class drifts a little is
almost always just two runs landing on different seeds, and this script says so rather than
letting it read as a win.

Usage (from the project root):

    python -m scripts.compare_runs \
        --baseline logs/PAunG/LorentzParT/best/<run>.pt \
        --candidate logs/PAunG_NLL/LorentzParT/best/<run>.pt \
        --config-path ./configs/train_PAunG_LorentzParT.yaml \
        --npz-path /global/homes/t/tapur/jetclass_balanced_1M.npz
"""
import os
import sys
import argparse
from typing import Dict, Tuple

import yaml
import numpy as np
import torch

from src.utils import check_lgatr_version
check_lgatr_version()  # fail fast with the install command if lgatr is missing or not 1.4.4

from src.configs import LorentzParTConfig, ParticleTransformerConfig
from src.models import LorentzParT, ParticleTransformer
from src.utils.data import compute_norm_stats, load_npz_splits
from src.utils.viz import plot_run_comparison, MAE_CLASS_NAMES

NORMALIZE = [True, False, False, True]
# The two confused blocks fail for OPPOSITE reasons, and only one of them has a mechanism
# here. b versus c is a difference in fragmentation WIDTH, which is precisely what a point
# loss cannot represent and what the NLL term was added to capture. Z versus W is a difference
# in MEAN -- a 10.8 GeV mass gap -- and a point predictor already models means perfectly well.
#
# So movement in the flavour block is the hypothesis confirmed; movement in the hadronic EW
# block is NOT predicted by this change and should not be counted as success. Keeping them
# apart is what stops the verdict congratulating itself on the wrong classes.
TARGETED = [1, 2]       # H->bb, H->cc -- the NLL mechanism applies
MASS_DRIVEN = [6, 7]    # Z->qq, W->qq -- confused, but no mechanism here


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare two classifiers on identical test jets")
    p.add_argument('--baseline', type=str, required=True, help="Checkpoint of the run to beat")
    p.add_argument('--candidate', type=str, required=True, help="Checkpoint of the new run")
    p.add_argument('--config-path', type=str, required=True,
                   help="Classifier YAML; both models must share an architecture")
    p.add_argument('--npz-path', type=str, required=True, help="The .npz archive used for training")
    p.add_argument('--model', type=str, default='lorentz_part', choices=['lorentz_part', 'part'])
    p.add_argument('--name-baseline', type=str, default='baseline')
    p.add_argument('--name-candidate', type=str, default='candidate')
    p.add_argument('--out-dir', type=str, default='plots/comparison')
    p.add_argument('--max-jets', type=int, default=0, help="0 uses the whole test split")
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def build(cfg, norm_dict: Dict, which: str, ckpt: str, device: torch.device) -> torch.nn.Module:
    cls = ParticleTransformer if which == 'part' else LorentzParT
    model = cls(config=cfg, norm_stats=norm_dict, normalize=NORMALIZE).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    crit = [k for k in missing if k.startswith(('encoder.', 'decoder.', 'classifier.'))]
    if crit:
        raise SystemExit(f"ERROR: {ckpt} is missing {len(crit)} tensors the classifier needs "
                         f"(first: {crit[0]}). Is --config-path the right architecture?")
    model.eval()
    return model


@torch.no_grad()
def predict(model: torch.nn.Module, Xn: np.ndarray, batch_size: int,
            device: torch.device) -> np.ndarray:
    out = []
    for start in range(0, Xn.shape[0], batch_size):
        batch = torch.from_numpy(Xn[start:start + batch_size]).to(device)
        out.append(model(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> Tuple[int, int, float]:
    """
    Exact McNemar on the discordant pairs.

    b = jets only the baseline got right, c = jets only the candidate got right. Under "no
    difference" each discordant jet is a fair coin, so the p-value is a two-sided binomial test
    on c out of (b + c). Exact rather than chi-squared, because the counts that matter here are
    often small and the chi-squared approximation is poor exactly there.
    """
    from scipy.stats import binomtest

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(c, b + c, 0.5).pvalue)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.config_path) as fh:
        raw = yaml.safe_load(fh)
    cfg_cls = ParticleTransformerConfig if args.model == 'part' else LorentzParTConfig
    model_config = cfg_cls.from_dict(raw['model'])
    if model_config.mask:
        print("ERROR: --config-path points at a PRETRAINING config (mask: True). This compares "
              "classifiers; pass a train_*.yaml.", file=sys.stderr)
        return 1

    splits = load_npz_splits(args.npz_path)
    X_test, y_test = splits['test']
    norm_dict = compute_norm_stats(splits['train'][0])
    if args.max_jets:
        X_test, y_test = X_test[:args.max_jets], y_test[:args.max_jets]

    from src.utils.data.normalize import shared_scale
    scale = shared_scale(norm_dict)
    Xn = X_test.transpose(0, 2, 1).astype(np.float32).copy()
    Xn[:, :, 0] /= scale
    Xn[:, :, 3] /= scale

    truth = y_test.argmax(1)
    print(f"device: {device}   test jets: {len(truth)}")

    pred_a = predict(build(model_config, norm_dict, args.model, args.baseline, device),
                     Xn, args.batch_size, device)
    pred_b = predict(build(model_config, norm_dict, args.model, args.candidate, device),
                     Xn, args.batch_size, device)

    ok_a, ok_b = pred_a == truth, pred_b == truth
    classes = np.arange(len(MAE_CLASS_NAMES))

    recall_a = np.zeros(len(classes))
    recall_b = np.zeros(len(classes))
    delta_err = np.zeros(len(classes))
    pvals = np.ones(len(classes))
    counts = np.zeros(len(classes), dtype=int)

    for c in classes:
        sel = truth == c
        counts[c] = int(sel.sum())
        if counts[c] == 0:
            continue
        recall_a[c] = ok_a[sel].mean()
        recall_b[c] = ok_b[sel].mean()
        b, cc, p = mcnemar(ok_a[sel], ok_b[sel])
        pvals[c] = p
        # 95% interval on the delta from the discordant counts: the paired standard error of
        # (c - b)/n is sqrt(b + c)/n, which is what decides whether a bar means anything.
        delta_err[c] = 1.96 * np.sqrt(b + cc) / counts[c]

    delta = recall_b - recall_a
    significant = pvals < 0.05

    print()
    print("=" * 94)
    print(f"PER-CLASS RECALL   {args.name_baseline}  ->  {args.name_candidate}")
    print("=" * 94)
    print(f"  {'class':<12}{'n':>7}{'base':>9}{'cand':>9}{'delta':>9}{'+/-':>8}{'p':>9}  verdict")
    for c in classes:
        if counts[c] == 0:
            continue
        mark = ' *' if c in TARGETED else (' ~' if c in MASS_DRIVEN else '  ')
        if not significant[c]:
            verdict = "no change"
        elif delta[c] > 0:
            verdict = "HELPED"
        else:
            verdict = "HURT"
        print(f"{mark}{MAE_CLASS_NAMES[c]:<12}{counts[c]:>7}{recall_a[c]:>9.4f}{recall_b[c]:>9.4f}"
              f"{delta[c]:>+9.4f}{delta_err[c]:>8.4f}{pvals[c]:>9.4f}  {verdict}")
    print("  * = targeted: a spread-driven class the NLL term was aimed at")
    print("  ~ = confused but MASS-driven; this change predicts no effect here")

    b_all, c_all, p_all = mcnemar(ok_a, ok_b)
    acc_a, acc_b = ok_a.mean(), ok_b.mean()
    print()
    print("=" * 94)
    print(f"OVERALL   accuracy {acc_a:.4f} -> {acc_b:.4f}   ({acc_b - acc_a:+.4f})")
    print(f"  discordant jets: {b_all} only the baseline got right, {c_all} only the candidate")
    print(f"  McNemar exact p = {p_all:.4g}")
    print("=" * 94)

    targeted = list(TARGETED)
    moved = [c for c in classes if significant[c] and counts[c] > 0]
    moved_target = [c for c in moved if c in targeted]
    moved_mass = [c for c in moved if c in MASS_DRIVEN]
    moved_other = [c for c in moved if c not in targeted]  # includes the mass pair

    print()
    if not moved:
        print("  VERDICT: DOING NOTHING. No class changed beyond what the paired test calls")
        print("  noise, so on this evidence the change is inert. Either the information was")
        print("  never in the kinematics, or the objective did not alter the representation.")
        print("  Check the log_sigma diagnostics before concluding the first: a collapsed")
        print("  sigma produces exactly this result for a purely mechanical reason.")
    elif moved_target and not moved_other:
        print("  VERDICT: HELPING, and precisely where predicted. Only the targeted classes")
        print("  moved, which is the strong version of this result -- a representation change")
        print("  aimed at fragmentation width should not touch the hadronic EW block.")
    elif moved_target:
        print("  VERDICT: HELPING, but not only where predicted. The targeted classes moved")
        print(f"  and so did {len(moved_other)} others ({', '.join(MAE_CLASS_NAMES[c] for c in moved_other)}).")
        print("  Some of that may be seed-to-seed variation rather than the objective; rerun")
        print("  both chains with a second seed before treating the size of it as real.")
    else:
        print("  VERDICT: SOMETHING MOVED, but NOT the classes this was aimed at.")
        print(f"  Changed: {', '.join(MAE_CLASS_NAMES[c] for c in moved_other)}.")
        print("  The flavour block did not move, so the stated mechanism is unsupported.")
        if moved_mass:
            print()
            print("  Note the hadronic EW pair is among them. That block is separated by the")
            print("  10.8 GeV W/Z mass gap -- a difference in MEAN, which a point predictor")
            print("  already captures. This change offers no mechanism for it, so treat the")
            print("  movement as seed variation or a general representation effect, not as")
            print("  evidence for the probabilistic objective.")
    print()

    os.makedirs(args.out_dir, exist_ok=True)
    fig_path = os.path.join(args.out_dir,
                            f"comparison_{args.name_baseline}_vs_{args.name_candidate}.png")
    # Only plot classes that are actually in the test split. Without this a subset archive
    # draws a row of zero-height bars for classes that were never evaluated, which reads as
    # "recall collapsed to zero" rather than "not present".
    present = [c for c in classes if counts[c] > 0]
    plot_run_comparison(recall_a[present], recall_b[present], delta[present],
                        delta_err[present], significant[present],
                        name_a=args.name_baseline, name_b=args.name_candidate,
                        labels=[MAE_CLASS_NAMES[c] for c in present],
                        highlight=[present.index(c) for c in targeted if c in present],
                        save_fig=fig_path)
    print(f"  figure written to {fig_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
