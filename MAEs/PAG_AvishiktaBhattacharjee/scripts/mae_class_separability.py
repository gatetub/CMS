"""
Is the information to separate two confused classes present in the kinematics?

Trains one masked autoencoder per class and cross-evaluates them. If the model
trained on class A reconstructs A jets better than B jets (and vice versa), then
(pT, eta, phi, E) does carry the distinction and the classifier is failing to use
it. If both models reconstruct both classes equally well, the distinction is not
in the input at all, and no architecture change recovers it.

Three things make the answer trustworthy:

  * class-conditional models -- one shared MAE cannot express p(x | class)
  * K masked positions per jet, averaged -- one masked particle out of ~50 is far
    too noisy to score a jet with
  * a null baseline (--null) -- two models trained on disjoint halves of the SAME
    class must come out at AUC 0.5, otherwise the pipeline itself is separating
    something and any real number is meaningless
  * per-model standardisation before differencing -- otherwise the score follows
    whichever model trained worse rather than the class
  * a PROBABILISTIC head by default -- each model predicts a mean and a spread per
    feature and is scored by Gaussian NLL. This matters more than it sounds. A
    point-prediction autoencoder outputs the conditional median, so two classes
    with the same median but different spread are invisible to it -- and that is
    precisely how quark flavours differ (fragmentation changes the spread of the
    momentum sharing, not the mean of one constituent given its neighbours).
    --point-estimate restores the plain reconstruction-error version for contrast;
    expect it to report no separation even when separation exists.

Both models share one normalisation, computed on the combined training jets, so
their reconstruction errors are on the same scale and comparable.

Usage
-----
    python -m scripts.mae_class_separability \
        --npz-path /path/to/jetclass_balanced_1M.npz \
        --class-a 1 --class-b 2            # H->bb vs H->cc

    python -m scripts.mae_class_separability \
        --npz-path ... --class-a 6 --class-b 7     # Z->qq vs W->qq

    python -m scripts.mae_class_separability \
        --npz-path ... --class-a 1 --class-b 2 --null   # must give AUC ~0.5

Errors are in the dataset's normalised units, which is fine -- only the
comparison between models matters, and both see the same normalisation.
"""
import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader

from src.configs import ParticleTransformerConfig, LorentzParTConfig
from src.models import ParticleTransformer, LorentzParT
from src.utils import set_seed
from src.utils.data import JetClassDataset, compute_norm_stats, load_npz_splits
from src.utils.viz import plot_separability


CLASS_NAMES = [
    'QCD (q/g)', 'H->bb', 'H->cc', 'H->gg', 'H->4q',
    'H->lvqq', 'Z->qq', 'W->qq', 't->blv', 't->bqq',
]
NORMALIZE = [True, False, False, True]  # as every training script uses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--npz-path', type=str, required=True, help="The .npz archive, as the training scripts take it")
    p.add_argument('--class-a', type=int, default=1, help="First class index (default 1, H->bb)")
    p.add_argument('--class-b', type=int, default=2, help="Second class index (default 2, H->cc)")
    p.add_argument('--null', action='store_true',
                   help="Null baseline: split class A in half and treat the halves as the two classes. Must give AUC ~0.5")
    p.add_argument('--model', choices=('part', 'lorentz'), default='part',
                   help="Encoder to use. 'part' is faster and needs no EquiLinear")
    p.add_argument('--num-layers', type=int, default=4, help="Encoder depth; smaller than the real runs on purpose")
    p.add_argument('--embed-dim', type=int, default=128)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--max-train', type=int, default=40000, help="Training jets per class (-1 for all)")
    p.add_argument('--max-eval', type=int, default=4000, help="Evaluation jets per class")
    p.add_argument('--mask-positions', type=int, default=16, help="K: masked positions averaged per jet")
    p.add_argument('--point-estimate', action='store_true',
                   help="Score by plain reconstruction error instead of Gaussian NLL. Blind to spread-only differences")
    p.add_argument('--plots-dir', type=str, default='plots/separability',
                   help="Where to write the diagnostic figure; pass '' to skip plotting")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def build_model(args: argparse.Namespace, norm_dict: Dict) -> torch.nn.Module:
    """A small masked autoencoder, gate off -- this measures information, not gating."""
    common = dict(
        num_classes=10,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        # The encoder's input projection is hard-wired to 4, so this only sets the
        # width of the reconstruction head: 4 means, or 4 means + 4 log-spreads.
        num_particle_features=4 if args.point_estimate else 8,
        max_num_particles=128,
        mask=True,          # masked-reconstruction head
        attention=None,     # no physics gate
    )
    if args.model == 'part':
        cfg = ParticleTransformerConfig(**common)
        return ParticleTransformer(config=cfg, norm_stats=norm_dict, normalize=NORMALIZE)
    cfg = LorentzParTConfig(**common)
    return LorentzParT(config=cfg, norm_stats=norm_dict, normalize=NORMALIZE)


def point_error(pred: Tensor, true: Tensor) -> Tensor:
    """
    Per-jet reconstruction error, one value per row.

    Mirrors ConservationLoss reduced to a single sample: its sqrt(MSE) on pT and
    energy is |delta| for one row, its eta term is already L1, and its phi term is
    1 - cos(delta phi). Equal 0.25 weights, as the configs use.
    """
    d_pt = (pred[:, 0] - true[:, 0]).abs()
    d_eta = (pred[:, 1] - true[:, 1]).abs()
    d_phi = 1.0 - torch.cos(pred[:, 2] - true[:, 2])
    d_e = (pred[:, 3] - true[:, 3]).abs()
    return 0.25 * (d_pt + d_eta + d_phi + d_e)


def gaussian_nll(pred: Tensor, true: Tensor) -> Tensor:
    """
    Per-jet Gaussian negative log-likelihood, one value per row.

    pred is (B, 8): four means, then four log-spreads. Constants are dropped, so
    the value is comparable across models but is not an absolute likelihood. phi
    residuals are wrapped to (-pi, pi]; treating a wrapped residual as Gaussian is
    an approximation that holds while the spread stays well under a radian.
    """
    mu, log_sigma = pred[:, :4], pred[:, 4:].clamp(-6.0, 3.0)
    raw = mu - true
    phi_resid = torch.atan2(torch.sin(raw[:, 2]), torch.cos(raw[:, 2])).unsqueeze(1)
    resid = torch.cat([raw[:, :2], phi_resid, raw[:, 3:]], dim=1)

    z = resid / log_sigma.exp()
    return (0.25 * (0.5 * z.pow(2) + log_sigma)).sum(dim=1)


def jet_score(pred: Tensor, true: Tensor, point_estimate: bool) -> Tensor:
    return point_error(pred, true) if point_estimate else gaussian_nll(pred, true)


def train_mae(X: np.ndarray, y: np.ndarray, norm_dict: Dict, args: argparse.Namespace,
              device: torch.device, tag: str) -> torch.nn.Module:
    """Masked pretraining on one class, with the shared normalisation."""
    dataset = JetClassDataset(X, y, NORMALIZE, norm_dict, mask_mode='biased')  # as the training scripts use
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = build_model(args, norm_dict).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        total, batches = 0.0, 0
        for masked, target, mask_idx in loader:
            masked = masked.to(device)
            target = target.to(device)
            mask_idx = mask_idx.squeeze(-1).to(device)

            pred = model(masked, mask_idx)
            loss = jet_score(pred, target, args.point_estimate).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()
            batches += 1
        print(f"    [{tag}] epoch {epoch + 1}/{args.epochs}  train recon {total / max(batches, 1):.5f}", flush=True)

    model.eval()
    return model


def normalise(X: np.ndarray, norm_dict: Dict) -> np.ndarray:
    """Apply the dataset transform once, so evaluation can mask deterministically."""
    from src.utils.data.normalize import shared_scale

    scale = shared_scale(norm_dict)
    Xn = X.transpose(0, 2, 1).astype(np.float32).copy()  # (N, 128, 4)
    Xn[:, :, 0] /= scale  # pT
    Xn[:, :, 3] /= scale  # energy
    return Xn            # eta and phi are never scaled -- see assert_uniform_scaling


@torch.no_grad()
def score_jets(model: torch.nn.Module, Xn: np.ndarray, args: argparse.Namespace,
               device: torch.device) -> np.ndarray:
    """
    Mean reconstruction error per jet over K masked positions.

    The positions are drawn once per jet from a fixed seed and reused for every
    model, so the two models are always asked the identical question.
    """
    rng = np.random.default_rng(args.seed)
    n_jets = Xn.shape[0]
    valid = Xn[:, :, 3] > 0  # energy > 0 marks a real constituent

    positions = np.zeros((n_jets, args.mask_positions), dtype=np.int64)
    for i in range(n_jets):
        idx = np.flatnonzero(valid[i])
        if idx.size == 0:
            continue
        positions[i] = rng.choice(idx, size=args.mask_positions, replace=idx.size < args.mask_positions)

    totals = np.zeros(n_jets, dtype=np.float64)
    for k in range(args.mask_positions):
        for start in range(0, n_jets, args.batch_size):
            stop = min(start + args.batch_size, n_jets)
            batch = torch.from_numpy(Xn[start:stop]).clone().to(device)
            idx = torch.from_numpy(positions[start:stop, k]).to(device)

            rows = torch.arange(batch.shape[0], device=device)
            target = batch[rows, idx].clone()   # the true values before masking
            batch[rows, idx] = 0.0              # mask exactly as the dataset does

            pred = model(batch, idx)
            totals[start:stop] += jet_score(pred, target, args.point_estimate).cpu().numpy()

    return totals / args.mask_positions


def select(X: np.ndarray, y: np.ndarray, cls: int, limit: int) -> Tuple[np.ndarray, np.ndarray]:
    sel = np.flatnonzero(y.argmax(1) == cls)
    if limit > 0:
        sel = sel[:limit]
    return X[sel], y[sel]


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    name_a = CLASS_NAMES[args.class_a]
    name_b = f"{CLASS_NAMES[args.class_a]} (other half)" if args.null else CLASS_NAMES[args.class_b]
    print("=" * 74)
    print(f"MAE class separability   A = {name_a}   B = {name_b}")
    print(f"model={args.model}  layers={args.num_layers}  epochs={args.epochs}  K={args.mask_positions}  device={device}")
    if args.null:
        print("NULL BASELINE: both sides are the same class. Anything far from AUC 0.5 is a bug.")
    print("=" * 74)

    splits = load_npz_splits(args.npz_path)
    X_train, y_train = splits['train']
    X_test, y_test = splits['test']

    if args.null:
        # Halves must be DISJOINT, or the null leaks and stops being a null.
        Xa_all, ya_all = select(X_train, y_train, args.class_a, -1)
        half = len(Xa_all) // 2
        lim = min(args.max_train, half) if args.max_train > 0 else half
        Xa_tr, ya_tr = Xa_all[:lim], ya_all[:lim]
        Xb_tr, yb_tr = Xa_all[half:half + lim], ya_all[half:half + lim]

        Xa_te_all, _ = select(X_test, y_test, args.class_a, -1)
        half_te = len(Xa_te_all) // 2
        lim_te = min(args.max_eval, half_te)
        Xa_te = Xa_te_all[:lim_te]
        Xb_te = Xa_te_all[half_te:half_te + lim_te]
    else:
        Xa_tr, ya_tr = select(X_train, y_train, args.class_a, args.max_train)
        Xb_tr, yb_tr = select(X_train, y_train, args.class_b, args.max_train)
        Xa_te, _ = select(X_test, y_test, args.class_a, args.max_eval)
        Xb_te, _ = select(X_test, y_test, args.class_b, args.max_eval)

    print(f"train jets  A {len(Xa_tr)}   B {len(Xb_tr)}")
    print(f"eval  jets  A {len(Xa_te)}   B {len(Xb_te)}")
    if min(len(Xa_tr), len(Xb_tr), len(Xa_te), len(Xb_te)) == 0:
        print("ERROR: one side is empty -- check --class-a / --class-b against the archive's label order.")
        return 1

    # ONE normalisation for both models, or the errors are not comparable
    norm_dict = compute_norm_stats(np.concatenate([Xa_tr, Xb_tr], axis=0))

    print("\ntraining model A")
    model_a = train_mae(Xa_tr, ya_tr, norm_dict, args, device, 'A')
    print("training model B")
    model_b = train_mae(Xb_tr, yb_tr, norm_dict, args, device, 'B')

    Xa_n, Xb_n = normalise(Xa_te, norm_dict), normalise(Xb_te, norm_dict)

    print("\nscoring")
    err_aa, err_ab = score_jets(model_a, Xa_n, args, device), score_jets(model_a, Xb_n, args, device)
    err_ba, err_bb = score_jets(model_b, Xa_n, args, device), score_jets(model_b, Xb_n, args, device)

    print()
    print("=" * 74)
    metric = "reconstruction error" if args.point_estimate else "Gaussian NLL"
    print(f"Mean {metric} (normalised units; lower = better explained)")
    print("=" * 74)
    print(f"  {'':<22}{'A jets':>14}{'B jets':>14}")
    print(f"  {'model A':<22}{err_aa.mean():>14.5f}{err_ab.mean():>14.5f}")
    print(f"  {'model B':<22}{err_ba.mean():>14.5f}{err_bb.mean():>14.5f}")
    print()
    print(f"  model A prefers its own class by {err_ab.mean() - err_aa.mean():+.5f}")
    print(f"  model B prefers its own class by {err_ba.mean() - err_bb.mean():+.5f}")

    # Likelihood-ratio style score: negative means "looks like A".
    #
    # Each model's errors are standardised over the POOLED evaluation jets first.
    # Without that, the raw difference is dominated by whichever model happens to
    # have trained worse -- its error varies more from jet to jet, so the score
    # tracks jet difficulty (mostly multiplicity) instead of class. Only the
    # pooled mean and spread are used, never the labels, so this is calibration
    # and not leakage.
    err_a = np.concatenate([err_aa, err_ab])
    err_b = np.concatenate([err_ba, err_bb])
    za = (err_a - err_a.mean()) / (err_a.std() + 1e-12)
    zb = (err_b - err_b.mean()) / (err_b.std() + 1e-12)

    score = za - zb
    truth = np.concatenate([np.zeros(len(err_aa)), np.ones(len(err_ab))])
    auc = roc_auc_score(truth, score)

    print()
    print(f"  per-model spread (std over all eval jets): A {err_a.std():.5f}   B {err_b.std():.5f}")
    print("  scores are standardised per model before differencing")

    # How precise is this AUC? Under the null the Mann-Whitney statistic has
    # sd = sqrt((n1 + n2 + 1) / (12 n1 n2)). Without this the number reads as far
    # more exact than it is: at 125 jets a side the noise floor alone is +-0.04.
    n1, n2 = len(err_aa), len(err_ab)
    sigma = float(np.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2)))
    lo, hi = 0.5 - 1.96 * sigma, 0.5 + 1.96 * sigma

    print()
    print("=" * 74)
    print(f"AUC of (err_A - err_B) separating the two classes : {auc:.4f}")
    print(f"  null noise floor at n={n1}/{n2}: sd {sigma:.4f}, 95% band {lo:.3f} - {hi:.3f}")
    print("=" * 74)

    if sigma > 0.015:
        need = int(np.ceil((1 / (12 * 0.010 ** 2) - 1) / 2))
        print(f"  UNDERPOWERED: this run cannot resolve anything smaller than ~{1.96 * sigma:.2f}")
        print(f"  in AUC. For a sd of 0.01 use about --max-eval {need}. Treat what follows")
        print("  as provisional until you rerun with enough jets.")
        print()

    if args.plots_dir:
        os.makedirs(args.plots_dir, exist_ok=True)
        tag = f"c{args.class_a}_null" if args.null else f"c{args.class_a}_vs_c{args.class_b}"
        fig_path = os.path.join(args.plots_dir, f"separability_{tag}.png")
        plot_separability(
            err_aa, err_ab, err_ba, err_bb, score, truth,
            name_a=name_a, name_b=name_b, metric=metric, is_null=args.null,
            save_fig=fig_path
        )
        print(f"  figure written to {fig_path}")
        print()

    if args.null:
        print(f"  Null run. Clean means the AUC lands inside {lo:.3f} - {hi:.3f}.")
        if lo <= auc <= hi:
            print("  It does: the pipeline is not separating anything on its own.")
        else:
            print("  It does NOT. Either a real bug, or the models are too undertrained to")
            print("  be exchangeable -- raise --epochs and --max-train and rerun before")
            print("  trusting any non-null result.")
    elif auc < max(0.55, hi):
        print("  The kinematics do NOT separate these classes. Both models explain both")
        print("  classes equally well, so no architecture change recovers the distinction --")
        print("  the discriminating observable has to come from new input features.")
    elif auc < 0.65:
        print("  Weak separation. Some signal is present in the kinematics, but not much;")
        print("  worth comparing against what your classifier already achieves on this pair.")
    else:
        print("  The kinematics DO separate these classes. The information is in the input")
        print("  and the discriminative model is not using it -- an architecture or training")
        print("  problem, not a missing-feature problem.")
    print()
    print("  Run with --null before trusting any of the above.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
