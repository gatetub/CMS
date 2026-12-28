"""
Diagnostic plots for a PROBABILISTIC masked autoencoder (one trained with `predict_sigma: True`).

The point-prediction MAE emits one number per feature, so the only thing worth plotting is
predicted versus true -- which is what plot_particle_reconstruction already does. A probabilistic
MAE also emits a spread, and the spread is where every interesting failure hides: it can collapse
onto the clamp, it can settle on a constant, or it can be systematically wrong. None of that shows
up in the loss curve, which keeps falling either way.

Four figures, each answering one question:

    <run>_uncertainty_calibration.png   is the predicted spread honest?
    <run>_pull_distribution.png         is the Gaussian assumption holding?
    <run>_sigma_distribution.png        did sigma collapse, or go constant?
    <run>_sigma_by_class.png            does sigma differ between the confused classes?

The last one is the point of the exercise. The NLL term was added because fragmentation width is
most of what separates b from c kinematically, so if it worked, the model should predict
systematically different spreads for H->bb than for H->cc. That is visible here and nowhere else.

Usage (from the project root):

    python -m scripts.plot_mae_uncertainty \
        --config-path ./configs/pretrain_PAunG_LorentzParT_nll.yaml \
        --best-model-path logs/PAunG_NLL/LorentzParT/best/<run>.pt \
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

from src.configs import LorentzParTConfig, ParticleTransformerConfig, TrainConfig
from src.models import LorentzParT, ParticleTransformer
from src.utils.data import compute_norm_stats, load_npz_splits
from src.utils.viz import (
    plot_uncertainty_calibration,
    plot_pull_distribution,
    plot_sigma_distribution,
    plot_sigma_by_class,
)

NORMALIZE = [True, False, False, True]  # as every training script uses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Uncertainty diagnostics for a probabilistic MAE")
    p.add_argument('--config-path', type=str, required=True,
                   help="The pretraining YAML the checkpoint was trained with")
    p.add_argument('--best-model-path', type=str, required=True,
                   help="Checkpoint to inspect (logs/PAunG_NLL/LorentzParT/best/<run>.pt)")
    p.add_argument('--npz-path', type=str, required=True, help="The .npz archive used for training")
    p.add_argument('--model', type=str, default='lorentz_part', choices=['lorentz_part', 'part'])
    p.add_argument('--out-dir', type=str, default=None,
                   help="Where to write the PNGs (default: the config's plots_dir / <model>)")
    p.add_argument('--max-jets', type=int, default=20000,
                   help="Test jets to score. 20k is plenty for these distributions")
    p.add_argument('--mask-positions', type=int, default=4,
                   help="Masked constituents averaged per jet")
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def build_model(cfg, norm_dict: Dict, which: str) -> torch.nn.Module:
    if which == 'part':
        return ParticleTransformer(config=cfg, norm_stats=norm_dict, normalize=NORMALIZE)
    return LorentzParT(config=cfg, norm_stats=norm_dict, normalize=NORMALIZE)


def normalise(X: np.ndarray, norm_dict: Dict) -> np.ndarray:
    """Apply the dataset transform once, so evaluation can mask deterministically."""
    from src.utils.data.normalize import shared_scale

    scale = shared_scale(norm_dict)
    Xn = X.transpose(0, 2, 1).astype(np.float32).copy()  # (N, 128, 4)
    Xn[:, :, 0] /= scale  # pT
    Xn[:, :, 3] /= scale  # energy
    return Xn            # eta and phi are never scaled -- see assert_uniform_scaling


@torch.no_grad()
def collect(model: torch.nn.Module, Xn: np.ndarray, labels: np.ndarray,
            args: argparse.Namespace, device: torch.device, num_features: int
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mask K constituents per jet and gather (truth, mu, log_sigma, class) for every one of them.

    Each masked constituent is one sample, so a jet contributes K rows. Positions are drawn from
    a fixed seed, which keeps the figures reproducible across runs of this script.
    """
    rng = np.random.default_rng(args.seed)
    n_jets = Xn.shape[0]
    valid = Xn[:, :, 3] > 0  # energy > 0 marks a real constituent

    positions = np.zeros((n_jets, args.mask_positions), dtype=np.int64)
    keep = np.zeros(n_jets, dtype=bool)
    for i in range(n_jets):
        idx = np.flatnonzero(valid[i])
        if idx.size == 0:
            continue
        keep[i] = True
        positions[i] = rng.choice(idx, size=args.mask_positions,
                                  replace=idx.size < args.mask_positions)

    truths, mus, log_sigmas, cls = [], [], [], []
    for k in range(args.mask_positions):
        for start in range(0, n_jets, args.batch_size):
            stop = min(start + args.batch_size, n_jets)
            sel = keep[start:stop]
            if not sel.any():
                continue

            batch = torch.from_numpy(Xn[start:stop][sel]).clone().to(device)
            idx = torch.from_numpy(positions[start:stop, k][sel]).to(device)

            rows = torch.arange(batch.shape[0], device=device)
            target = batch[rows, idx].clone()  # the true values before masking
            batch[rows, idx] = 0.0             # mask exactly as the dataset does

            pred = model(batch, idx)
            truths.append(target.cpu().numpy())
            mus.append(pred[:, :num_features].cpu().numpy())
            log_sigmas.append(pred[:, num_features:2 * num_features].cpu().numpy())
            cls.append(labels[start:stop][sel])

    return (np.concatenate(truths), np.concatenate(mus),
            np.concatenate(log_sigmas), np.concatenate(cls))


def main() -> int:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.config_path) as fh:
        raw = yaml.safe_load(fh)
    cfg_cls = ParticleTransformerConfig if args.model == 'part' else LorentzParTConfig
    model_config = cfg_cls.from_dict(raw['model'])
    train_config = TrainConfig.from_dict(raw['train'])

    if not getattr(model_config, 'predict_sigma', False):
        print(f"ERROR: {args.config_path} has predict_sigma off, so this checkpoint predicts a "
              f"point and has no spread to plot.\n"
              f"       These diagnostics only apply to a probabilistic run "
              f"(configs/pretrain_PAunG_LorentzParT_nll.yaml).", file=sys.stderr)
        return 1

    print(f"device: {device}")
    splits = load_npz_splits(args.npz_path)
    X_test, y_test = splits['test']
    norm_dict = compute_norm_stats(splits['train'][0])

    lim = min(args.max_jets, X_test.shape[0])
    X_test, y_test = X_test[:lim], y_test[:lim]
    labels = y_test.argmax(1)
    print(f"test jets: {lim}, classes present: {np.bincount(labels, minlength=10)}")

    model = build_model(model_config, norm_dict, args.model).to(device)
    state = torch.load(args.best_model_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {args.best_model_path}: {len(missing)} missing, {len(unexpected)} unexpected")
    if any('fc_log_sigma' in k for k in missing):
        print("ERROR: the checkpoint has no fc_log_sigma tensors, so it was not trained with "
              "predict_sigma. Nothing to plot.", file=sys.stderr)
        return 1
    model.eval()

    num_features = model_config.num_particle_features
    truth, mu, log_sigma, cls = collect(model, normalise(X_test, norm_dict), labels,
                                        args, device, num_features)
    sigma = np.exp(log_sigma)
    print(f"collected {len(truth)} masked constituents "
          f"({args.mask_positions} per jet)")

    kwargs = raw['train'].get('criterion', {}).get('kwargs', {})
    ls_min = float(kwargs.get('log_sigma_min', -6.0))
    ls_max = float(kwargs.get('log_sigma_max', 3.0))

    out_dir = args.out_dir or os.path.join(train_config.plots_dir, model.__class__.__name__)
    os.makedirs(out_dir, exist_ok=True)
    run = os.path.splitext(os.path.basename(args.best_model_path))[0]

    # A quick verdict in the log, so a failed run is obvious without opening a PNG
    from src.utils.viz import mae_residuals, MAE_FEATURE_NAMES
    pull = mae_residuals(truth, mu) / np.clip(sigma, 1e-12, None)
    print()
    print(f"  {'feature':<10}{'mean log_sigma':>16}{'std log_sigma':>15}{'pull std':>11}  verdict")
    for i, name in enumerate(MAE_FEATURE_NAMES):
        ls, ps = log_sigma[:, i], pull[:, i].std()
        if ls.mean() < ls_min + 0.5:
            verdict = "COLLAPSED onto the clamp"
        elif ls.std() < 0.05:
            verdict = "CONSTANT -- not conditioned on the jet"
        elif ps > 1.3:
            verdict = "overconfident"
        elif ps < 0.7:
            verdict = "underconfident"
        else:
            verdict = "healthy"
        print(f"  {name:<10}{ls.mean():>16.3f}{ls.std():>15.3f}{ps:>11.3f}  {verdict}")
    print()

    for fn, tag, call in [
        (plot_uncertainty_calibration, 'uncertainty_calibration',
         lambda f, p: f(truth, mu, sigma, save_fig=p)),
        (plot_pull_distribution, 'pull_distribution',
         lambda f, p: f(truth, mu, sigma, save_fig=p)),
        (plot_sigma_distribution, 'sigma_distribution',
         lambda f, p: f(log_sigma, log_sigma_min=ls_min, log_sigma_max=ls_max, save_fig=p)),
        (plot_sigma_by_class, 'sigma_by_class',
         lambda f, p: f(sigma, cls, save_fig=p)),
    ]:
        path = os.path.join(out_dir, f"{run}_{tag}.png")
        call(fn, path)
        print(f"  wrote {path}")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
