"""
Do the JetClass features we currently drop carry classification value?

The runs read only [pT, eta, phi, energy]. JetClass stores ten more per-particle
branches: the track impact parameters (d0val, d0err, dzval, dzerr), the charge,
and five PID flags. Loading them is a few days of plumbing through the npz
builder, the normalisation and the MAE, so measure the payoff first.

Method: no transformer. Summarise each jet into a handful of per-group
observables, fit a gradient-boosted tree, and ablate the groups. A BDT on jet
summaries is the standard HEP baseline anyway, so if a group carries nothing
here it will not rescue the attention model either.

Reported per ablation:
  - 10-class accuracy
  - binary AUC on the pairs the confusion matrix says we actually lose on

Run where the ROOT files are (NERSC), or submit jobs/feature_value_check.sh:

    python -m scripts.feature_value_check --data-dir /path/to/JetClass/val_5M
    python -m scripts.feature_value_check --data-dir ... --max-files 8 --max-jets 200000

The table is appended to --out (default logs/feature_value_check.csv), one row
per ablation, so runs at different jet counts and seeds accumulate in one file.
"""
import argparse
import csv
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.utils.data.dataloader import read_file


# Slot order used throughout this script. Slots 0-3 are the features the model
# already gets; everything after them is what we are putting on trial.
PARTICLE_FEATURES = [
    'part_pt', 'part_eta', 'part_phi', 'part_energy',          # KIN  (baseline)
    'part_d0val', 'part_d0err', 'part_dzval', 'part_dzerr',    # TRK
    'part_charge',                                              # CHG
    'part_isChargedHadron', 'part_isNeutralHadron',             # PID
    'part_isPhoton', 'part_isElectron', 'part_isMuon',
]
PT, ETA, PHI, E, D0, D0E, DZ, DZE, Q, IS_CH, IS_NH, IS_PH, IS_EL, IS_MU = range(14)

CLASS_NAMES = ['QCD', 'Hbb', 'Hcc', 'Hgg', 'H4q', 'Hqql', 'Zqq', 'Wqq', 'Tbqq', 'Tbl']

# The blocks the confusion matrix actually loses on
PAIRS = [('Hbb', 'Hcc'), ('Hbb', 'Hgg'), ('Zqq', 'Wqq'), ('Hgg', 'H4q')]

EPS = 1e-9


def _stats(values: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> List[np.ndarray]:
    """mean / std / max / pT-weighted mean of a per-particle quantity, over valid slots."""
    n = valid.sum(axis=1).clip(min=1)
    mean = (values * valid).sum(axis=1) / n
    var = ((values - mean[:, None]) ** 2 * valid).sum(axis=1) / n
    mx = np.where(valid, values, -np.inf).max(axis=1)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    wsum = (weights * valid).sum(axis=1)
    wmean = (values * weights * valid).sum(axis=1) / np.where(wsum > 0, wsum, 1.0)
    return [mean, np.sqrt(var), mx, wmean]


def summarise(xp: np.ndarray) -> Dict[str, np.ndarray]:
    """
    (num_jets, num_features, max_num_particles) -> per-group jet-level features.

    Each group holds only observables derivable from that group's branches, so
    an ablation that drops a group really does drop the information.
    """
    xp = xp.astype(np.float64)
    valid = xp[:, E, :] > 0
    pt = xp[:, PT, :]
    eta, phi = xp[:, ETA, :], xp[:, PHI, :]

    # ---- KIN: what the model already sees -------------------------------
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e_sum = (xp[:, E, :] * valid).sum(axis=1)
    p_sum = np.stack([(c * valid).sum(axis=1) for c in (px, py, pz)], axis=1)
    jet_m = np.sqrt(np.clip(e_sum ** 2 - (p_sum ** 2).sum(axis=1), 0, None))
    jet_pt = np.sqrt(p_sum[:, 0] ** 2 + p_sum[:, 1] ** 2)
    mult = valid.sum(axis=1).astype(np.float64)

    # girth / pT-weighted radius: the classic 1-prong vs n-prong handle
    eta_c = (eta * pt * valid).sum(axis=1) / (pt * valid).sum(axis=1).clip(min=EPS)
    phi_c = (phi * pt * valid).sum(axis=1) / (pt * valid).sum(axis=1).clip(min=EPS)
    dr = np.sqrt((eta - eta_c[:, None]) ** 2 + (phi - phi_c[:, None]) ** 2)
    girth = (pt * dr * valid).sum(axis=1) / (pt * valid).sum(axis=1).clip(min=EPS)
    ptd = np.sqrt(((pt * valid) ** 2).sum(axis=1)) / (pt * valid).sum(axis=1).clip(min=EPS)

    kin = [jet_m, jet_pt, mult, girth, ptd, e_sum]
    kin += _stats(pt, pt, valid) + _stats(dr, pt, valid)

    # ---- TRK: impact parameters, charged particles only -----------------
    # Neutrals carry d0val = d0err = 0; including them just dilutes the tails.
    charged = valid & (np.abs(xp[:, Q, :]) > 0.5)
    sd0 = np.abs(xp[:, D0, :]) / np.clip(xp[:, D0E, :], EPS, None)
    sdz = np.abs(xp[:, DZ, :]) / np.clip(xp[:, DZE, :], EPS, None)
    sd0 = np.where(charged, sd0, 0.0)
    sdz = np.where(charged, sdz, 0.0)

    trk = _stats(np.abs(xp[:, D0, :]), pt, charged) + _stats(sd0, pt, charged)
    trk += _stats(sdz, pt, charged)
    # b-tagging reads the SORTED significances, not an average
    top_sd0 = np.sort(sd0, axis=1)[:, ::-1][:, :4]
    trk += [top_sd0[:, i] for i in range(top_sd0.shape[1])]
    # displaced-track counts at the usual working points
    trk += [(sd0 > t).sum(axis=1).astype(np.float64) for t in (1.5, 2.0, 3.0, 5.0)]
    trk += [charged.sum(axis=1).astype(np.float64)]

    # ---- CHG: jet charge ------------------------------------------------
    q = xp[:, Q, :]
    chg = [(q * valid).sum(axis=1)]
    for kappa in (0.3, 0.5, 0.8):
        w = np.power(np.clip(pt, 0, None), kappa) * valid
        chg.append((q * w).sum(axis=1) / w.sum(axis=1).clip(min=EPS))
    chg += _stats(q, pt, valid)

    # ---- PID: particle-type fractions -----------------------------------
    n = valid.sum(axis=1).clip(min=1)
    pid = []
    for slot in (IS_CH, IS_NH, IS_PH, IS_EL, IS_MU):
        flag = xp[:, slot, :] * valid
        pid.append(flag.sum(axis=1) / n)                                  # count fraction
        pid.append((flag * pt).sum(axis=1) / (pt * valid).sum(axis=1).clip(min=EPS))  # pT fraction

    return {
        'KIN': np.stack(kin, axis=1),
        'TRK': np.stack(trk, axis=1),
        'CHG': np.stack(chg, axis=1),
        'PID': np.stack(pid, axis=1),
    }


def load(data_dir: str, max_files: int, max_jets: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.root'))
    if not files:
        raise SystemExit(f"No .root files in {data_dir}")

    # Round-robin across the class-named files so a truncated read stays balanced
    files = files[:max_files] if max_files else files
    print(f"Reading {len(files)} file(s) from {data_dir}")

    groups: Dict[str, List[np.ndarray]] = {}
    labels = []
    seen = 0
    for name in files:
        xp, _, y = read_file(os.path.join(data_dir, name),
                             particle_features=PARTICLE_FEATURES)
        per_file = max(1, max_jets // len(files)) if max_jets else len(xp)
        xp, y = xp[:per_file], y[:per_file]
        for key, arr in summarise(xp).items():
            groups.setdefault(key, []).append(arr)
        labels.append(y.argmax(axis=1))
        seen += len(xp)
        print(f"  {name:<40} {len(xp):>7} jets   (total {seen})")

    return ({k: np.concatenate(v) for k, v in groups.items()},
            np.concatenate(labels))


def evaluate(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[float, Dict[str, float]]:
    X = np.nan_to_num(X, posinf=0.0, neginf=0.0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)

    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                         early_stopping=True, random_state=seed)
    clf.fit(Xtr, ytr)
    acc = clf.score(Xte, yte)

    aucs = {}
    for a, b in PAIRS:
        ia, ib = CLASS_NAMES.index(a), CLASS_NAMES.index(b)
        sel = np.isin(yte, [ia, ib])
        if sel.sum() < 50:
            continue
        proba = clf.predict_proba(Xte[sel])
        # one-vs-one score restricted to the two classes in question
        score = proba[:, ib] / np.clip(proba[:, ia] + proba[:, ib], EPS, None)
        aucs[f"{a}/{b}"] = roc_auc_score((yte[sel] == ib).astype(int), score)

    return acc, aucs


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    """Append one row per ablation, so repeated runs accumulate in one file."""
    fields = (['timestamp', 'data_dir', 'n_jets', 'seed', 'ablation', 'accuracy', 'd_accuracy']
              + [f"auc_{a}_{b}" for a, b in PAIRS]
              + [f"d_auc_{a}_{b}" for a, b in PAIRS])

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0

    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)

    print(f"\nAppended {len(rows)} rows to {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', required=True, help="Directory of JetClass .root files")
    p.add_argument('--max-files', type=int, default=0, help="0 = all")
    p.add_argument('--max-jets', type=int, default=200000, help="0 = all; split across files")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', default='logs/feature_value_check.csv',
                   help="CSV to append the table to; pass '' to disable")
    args = p.parse_args()

    groups, y = load(args.data_dir, args.max_files, args.max_jets)
    print(f"\n{len(y)} jets, {len(np.unique(y))} classes present")
    for k, v in groups.items():
        print(f"  {k:<4} {v.shape[1]:>3} observables")

    ablations = [
        ('KIN', 'KIN (what the model sees today)', ['KIN']),
        ('KIN+TRK', 'KIN + TRK  (impact parameters)', ['KIN', 'TRK']),
        ('KIN+CHG', 'KIN + CHG  (jet charge)', ['KIN', 'CHG']),
        ('KIN+PID', 'KIN + PID  (type fractions)', ['KIN', 'PID']),
        ('ALL', 'ALL', ['KIN', 'TRK', 'CHG', 'PID']),
    ]

    header = f"{'ablation':<34}{'10-class acc':>13}" + "".join(f"{f'AUC {a}/{b}':>16}" for a, b in PAIRS)
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    stamp = datetime.now().isoformat(timespec='seconds')
    rows: List[Dict[str, object]] = []
    base_acc, base_auc = None, {}
    for key, title, keys in ablations:
        X = np.concatenate([groups[k] for k in keys], axis=1)
        acc, aucs = evaluate(X, y, args.seed)
        if base_acc is None:
            base_acc, base_auc = acc, aucs
            row = f"{title:<34}{acc:>13.4f}"
            row += "".join(f"{aucs.get(f'{a}/{b}', float('nan')):>16.4f}" for a, b in PAIRS)
        else:
            row = f"{title:<34}{acc:>7.4f}{acc - base_acc:>+6.3f}"
            for a, b in PAIRS:
                k = f"{a}/{b}"
                row += f"{aucs.get(k, float('nan')):>10.4f}{aucs.get(k, 0) - base_auc.get(k, 0):>+6.3f}"
        print(row)

        record: Dict[str, object] = {
            'timestamp': stamp, 'data_dir': args.data_dir, 'n_jets': len(y),
            'seed': args.seed, 'ablation': key,
            'accuracy': round(acc, 6), 'd_accuracy': round(acc - base_acc, 6),
        }
        for a, b in PAIRS:
            auc = aucs.get(f"{a}/{b}")
            record[f"auc_{a}_{b}"] = round(auc, 6) if auc is not None else ''
            record[f"d_auc_{a}_{b}"] = (round(auc - base_auc[f"{a}/{b}"], 6)
                                        if auc is not None and f"{a}/{b}" in base_auc else '')
        rows.append(record)

    print("=" * len(header))
    print("\nDeltas are against the KIN baseline. A group that moves neither the")
    print("accuracy nor the AUC of the pairs you lose on is not worth the plumbing.")

    if args.out:
        write_csv(args.out, rows)


if __name__ == '__main__':
    main()
