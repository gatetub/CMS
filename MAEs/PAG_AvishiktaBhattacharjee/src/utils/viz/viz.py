from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score


# Function to visualize the distribution of particle features (pT, eta, phi, E)
def plot_feature_distribution(X_jets: np.ndarray) -> None:
    feature_names = ['pT', 'eta', 'phi', 'energy']
    plt.figure(figsize=(12, 8))

    for i, feature in enumerate(feature_names):
        plt.subplot(2, 2, i + 1)
        sns.histplot(X_jets[:, i], bins=50, kde=True)
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        plt.grid(True)

    plt.tight_layout()
    plt.show()


# Function to visualize the particle features reconstruction
def plot_particle_reconstruction(y_true: np.ndarray, y_pred: np.ndarray, save_fig: Optional[str] = None) -> None:
    pT_true, eta_true, phi_true, E_true = y_true[:, 0], y_true[:, 1], y_true[:, 2], y_true[:, 3]
    pT_pred, eta_pred, phi_pred, E_pred = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2], y_pred[:, 3]

    plt.figure(figsize=(12, 10))

    # pT histogram
    pT_min = min(pT_true.min(), pT_pred.min())
    pT_max = max(pT_true.max(), pT_pred.max())
    plt.subplot(2, 2, 1)
    plt.hist2d(pT_true, pT_pred, bins=50, cmap='gist_heat_r')
    plt.xlabel("true scaled pT")
    plt.ylabel("predicted scaled pT")
    plt.title("scaled pT distribution")
    plt.colorbar()
    plt.plot([pT_min, pT_max], [pT_min, pT_max], color='blue', linestyle='-')
    plt.xlim(pT_min, pT_max)
    plt.ylim(pT_min, pT_max)
    
    # Eta histogram
    eta_min = min(eta_true.min(), eta_pred.min())
    eta_max = max(eta_true.max(), eta_pred.max())
    plt.subplot(2, 2, 2)
    plt.hist2d(eta_true, eta_pred, bins=50, cmap='gist_heat_r')
    plt.xlabel("true eta")
    plt.ylabel("predicted eta")
    plt.title("eta distribution")
    plt.colorbar()
    plt.plot([eta_min, eta_max], [eta_min, eta_max], color='blue', linestyle='-')
    plt.xlim(eta_min, eta_max)
    plt.ylim(eta_min, eta_max)
    
    # Phi histogram
    phi_min = min(phi_true.min(), phi_pred.min())
    phi_max = max(phi_true.max(), phi_pred.max())
    plt.subplot(2, 2, 3)
    plt.hist2d(phi_true, phi_pred, bins=50, cmap='gist_heat_r')
    plt.xlabel("true phi")
    plt.ylabel("predicted phi")
    plt.title("phi distribution")
    plt.colorbar()
    plt.plot([phi_min, phi_max], [phi_min, phi_max], color='blue', linestyle='-')
    plt.xlim(phi_min, phi_max)
    plt.ylim(phi_min, phi_max)

    # Energy histogram
    E_min = min(E_true.min(), E_pred.min())
    E_max = max(E_true.max(), E_pred.max())
    plt.subplot(2, 2, 4)
    plt.hist2d(E_true, E_pred, bins=50, cmap='gist_heat_r')
    plt.xlabel("true scaled energy")
    plt.ylabel("predicted scaled energy")
    plt.title("scaled energy distribution")
    plt.colorbar()
    plt.plot([E_min, E_max], [E_min, E_max], color='blue', linestyle='-')
    plt.xlim(E_min, E_max)
    plt.ylim(E_min, E_max)
    
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


# Function to visualize the training progress
def plot_history(history: Dict[str, List[float]], save_fig: Optional[str] = None) -> None:
    plt.figure(figsize=(12, 5))
    epochs = history['epoch']

    # Plot training and validation loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label="Train Loss")
    plt.plot(epochs, history['val_loss'], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    # Plot training and validation metric (accuracy, for example)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_metric'], label="Train Accuracy")
    plt.plot(epochs, history['val_metric'], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


# Function to visualize the self-supervised masked model training progress
def plot_ssl_history(history: Dict[str, List[float]], save_fig: Optional[str] = None) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(history['pT_loss'], label="pT_loss")
    ax.plot(history['eta_loss'], label="eta_loss")
    ax.plot(history['phi_loss'], label="phi_loss")
    ax.plot(history['energy_loss'], label="energy_loss")
    ax.plot(history['val_loss'], label="val_loss")

    # Probabilistic run: add the likelihood term, and put the predicted spread on its own axis
    # because log_sigma is not a loss and shares no scale with one. A log_sigma trace that
    # flattens onto the loss's clamp means the NLL term has collapsed and stopped teaching.
    nll = history.get('nll_loss') or []
    log_sigma = history.get('log_sigma') or []
    if any(v != 0.0 for v in nll) or any(v != 0.0 for v in log_sigma):
        ax.plot(nll, label="nll_loss", linestyle='--', color='black')
        ax_r = ax.twinx()
        ax_r.plot(log_sigma, label="log_sigma", linestyle=':', color='crimson')
        ax_r.set_ylabel("predicted log_sigma")
        ax_r.legend(loc='upper right')

    ax.set_title("Self-supervised Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc='upper left')
    ax.grid(True)
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


# Function to visualize the confusion matrix
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[List[str]] = None, save_fig: Optional[str] = None) -> None:
    y_true_classes = np.argmax(y_true, axis=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    cm = confusion_matrix(y_true_classes, y_pred_classes, labels=np.arange(y_true.shape[1]))
    cm = cm / 1000

    if labels is None:
        labels = [
            "$q/g$",  # 0
            "$H \\to b\\bar{b}$",  # 1
            "$H \\to c\\bar{c}$",  # 2
            "$H \\to gg$",  # 3
            "$H \\to 4q$",  # 4
            "$H \\to \\ell \\nu qq'$",  # 5
            "$Z \\to q\\bar{q}$",  # 6
            "$W \\to qq'$",  # 7
            "$t \\to b\\ell \\nu$",  # 8
            "$t \\to bqq'$"  # 9
        ]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        data=cm,
        annot=True,
        fmt='.1f',
        annot_kws={'size': 8},
        xticklabels=labels,
        yticklabels=labels,
        cmap='coolwarm'
    )
    plt.yticks(rotation=0)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (in thousands)")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


# Function to visualize the ROC curve
def plot_roc_curve(y_true: np.ndarray, y_pred_prob: np.ndarray, save_fig: Optional[str] = None) -> None:
    # Convert one-hot encoded y_true to class indices if needed
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        y_true_indices = np.argmax(y_true, axis=1)
    else:
        y_true_indices = y_true
    
    # Get number of classes
    n_classes = y_pred_prob.shape[1]
    
    # Compute macro-average ROC AUC score
    roc_auc = roc_auc_score(y_true, y_pred_prob, average='macro', multi_class='ovo')
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    for i in range(n_classes):
        # For each class, get binary indicators
        y_true_binary = (y_true_indices == i).astype(int)
        y_score = y_pred_prob[:, i]
        
        # Calculate ROC curve for this class
        fpr[i], tpr[i], _ = roc_curve(y_true_binary, y_score)
    
    # Compute macro-average ROC curve by interpolating and averaging
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    
    # Average and compute AUC
    mean_tpr /= n_classes
    
    # Plot the macro-average ROC curve
    plt.figure(figsize=(6, 5))
    plt.plot(all_fpr, mean_tpr, color='orange', label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Macro-Average ROC Curve")
    plt.legend(loc='lower right')
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()

# ----------------------------------------------------------------------------------------------
# Probabilistic masked-autoencoder diagnostics
#
# These only apply to a model trained with `predict_sigma: True`, which emits a mean AND a
# log-spread per feature. A point-prediction MAE has nothing to put in them.
# ----------------------------------------------------------------------------------------------

MAE_FEATURE_NAMES = ['pT', 'eta', 'phi', 'energy']

MAE_CLASS_NAMES = [
    'QCD (q/g)', 'H->bb', 'H->cc', 'H->gg', 'H->4q',
    'H->lvqq', 'Z->qq', 'W->qq', 't->blv', 't->bqq'
]


def mae_residuals(y_true: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """
    Prediction minus truth, with the phi column wrapped onto (-pi, pi].

    Without the wrap a prediction sitting just the other side of the branch cut reads as
    maximally wrong, which would smear every plot below and make a well-calibrated model
    look badly calibrated on exactly one feature.
    """
    resid = mu - y_true
    resid[:, 2] = np.arctan2(np.sin(resid[:, 2]), np.cos(resid[:, 2]))

    return resid


def plot_uncertainty_calibration(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    num_bins: int = 12,
    save_fig: Optional[str] = None
) -> None:
    """
    Is the predicted spread honest? Bin jets by the sigma the model predicted, and compare that
    sigma against the RMS residual actually observed in the bin. A calibrated model sits on y = x.

    Below the line the model is overconfident (it claims more precision than it has); above it,
    underconfident. A flat trace means sigma carries no information about the error and the
    likelihood term learned a constant -- the one failure that still reports a finite, improving
    NLL while teaching the encoder nothing conditional.
    """
    resid = mae_residuals(y_true, mu)

    plt.figure(figsize=(12, 10))
    for i, name in enumerate(MAE_FEATURE_NAMES):
        s, r = sigma[:, i], resid[:, i]

        # Quantile bins, so every point carries the same number of jets and the right-hand
        # end of the curve is not one outlier.
        edges = np.quantile(s, np.linspace(0.0, 1.0, num_bins + 1))
        edges = np.unique(edges)
        pred, obs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (s >= lo) & (s < hi)
            if sel.sum() < 20:
                continue
            pred.append(s[sel].mean())
            obs.append(np.sqrt((r[sel] ** 2).mean()))

        plt.subplot(2, 2, i + 1)
        lim = (min(pred + obs) * 0.9, max(pred + obs) * 1.1) if pred else (0.0, 1.0)
        plt.plot(lim, lim, color='grey', linestyle='--', label="perfectly calibrated")
        plt.plot(pred, obs, marker='o', color='crimson', label="observed")
        plt.xlabel(f"predicted sigma ({name})")
        plt.ylabel(f"observed RMS residual ({name})")
        plt.title(f"{name}: uncertainty calibration")
        plt.xlim(lim)
        plt.ylim(lim)
        plt.grid(True, alpha=0.3)
        plt.legend()

    plt.suptitle("Calibration: does the predicted spread match the real one?")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_pull_distribution(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    save_fig: Optional[str] = None
) -> None:
    """
    The pull z = (mu - truth) / sigma. If the Gaussian assumption holds and sigma is right, z is
    a standard normal, so the printed width is the single number that says whether the
    probabilistic head is working:

        std(z) ~ 1.0   calibrated
        std(z) >  1.0  overconfident -- sigma too small
        std(z) <  1.0  underconfident -- sigma too large, often the start of a collapse
    """
    resid = mae_residuals(y_true, mu)
    z_all = resid / np.clip(sigma, 1e-12, None)

    grid = np.linspace(-5.0, 5.0, 400)
    gauss = np.exp(-0.5 * grid ** 2) / np.sqrt(2.0 * np.pi)

    plt.figure(figsize=(12, 10))
    for i, name in enumerate(MAE_FEATURE_NAMES):
        z = np.clip(z_all[:, i], -5.0, 5.0)

        plt.subplot(2, 2, i + 1)
        plt.hist(z, bins=80, range=(-5.0, 5.0), density=True, color='steelblue', alpha=0.75)
        plt.plot(grid, gauss, color='black', linestyle='--', label="N(0, 1)")
        plt.xlabel(f"pull z = (pred - true) / sigma  ({name})")
        plt.ylabel("density")
        plt.title(f"{name}: mean {z_all[:, i].mean():+.3f}, std {z_all[:, i].std():.3f}")
        plt.grid(True, alpha=0.3)
        plt.legend()

    plt.suptitle("Pull distributions: a working sigma makes these standard normal")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_sigma_distribution(
    log_sigma: np.ndarray,
    log_sigma_min: float = -6.0,
    log_sigma_max: float = 3.0,
    save_fig: Optional[str] = None
) -> None:
    """
    What the model actually predicted for the spread. This is the collapse check:

    - a spike piled against log_sigma_min: the term collapsed, the model gave up on the mean
      and predicted "no idea" everywhere; the run is a point predictor with extra steps
    - a single narrow spike anywhere: sigma is constant, so it is not conditioned on the jet
      and carries no per-jet information
    - a broad distribution: the model is genuinely varying its confidence, which is the point
    """
    plt.figure(figsize=(12, 10))
    for i, name in enumerate(MAE_FEATURE_NAMES):
        ls = log_sigma[:, i]

        plt.subplot(2, 2, i + 1)
        plt.hist(ls, bins=80, color='seagreen', alpha=0.8)
        plt.axvline(log_sigma_min, color='red', linestyle='--', label=f"clamp {log_sigma_min}")
        if ls.max() > log_sigma_max - 1.0:
            plt.axvline(log_sigma_max, color='red', linestyle='--')
        plt.xlabel(f"predicted log_sigma ({name})")
        plt.ylabel("jets")
        plt.title(f"{name}: mean {ls.mean():.3f}, std {ls.std():.3f}, min {ls.min():.3f}")
        plt.grid(True, alpha=0.3)
        plt.legend()

    plt.suptitle("Predicted log_sigma: spread means it is conditional, a spike means it is not")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_sigma_by_class(
    sigma: np.ndarray,
    labels: np.ndarray,
    class_names: Optional[List[str]] = None,
    highlight: Optional[List[int]] = None,
    save_fig: Optional[str] = None
) -> None:
    """
    The payoff plot. Predicted spread split by jet class, one panel per feature.

    The reason the NLL term was added is that fragmentation WIDTH is most of what separates b
    from c kinematically. If that worked, the model should be predicting systematically
    different spreads for H->bb than for H->cc -- which is visible here and nowhere else. Equal
    distributions mean the encoder is not conditioning its confidence on flavour, and the
    H->bb / H->cc confusion will not have moved.

    `highlight` names the class indices to colour (default: the two confused pairs, H->bb/H->cc
    and Z->qq/W->qq).
    """
    names = class_names if class_names is not None else MAE_CLASS_NAMES
    marked = highlight if highlight is not None else [1, 2, 6, 7]
    classes = np.unique(labels)

    plt.figure(figsize=(14, 10))
    for i, name in enumerate(MAE_FEATURE_NAMES):
        data = [sigma[labels == c, i] for c in classes]

        plt.subplot(2, 2, i + 1)
        tick_names = [names[c] for c in classes]
        try:  # matplotlib >= 3.9 renamed `labels` to `tick_labels`
            bp = plt.boxplot(data, showfliers=False, patch_artist=True, tick_labels=tick_names)
        except TypeError:
            bp = plt.boxplot(data, showfliers=False, patch_artist=True, labels=tick_names)
        for c, box in zip(classes, bp['boxes']):
            box.set_facecolor('crimson' if c in marked else 'lightsteelblue')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel(f"predicted sigma ({name})")
        plt.title(f"{name}: predicted spread by class")
        plt.grid(True, axis='y', alpha=0.3)

    plt.suptitle("Predicted spread per class -- the confused pairs are highlighted")
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_separability(
    err_aa: np.ndarray,
    err_ab: np.ndarray,
    err_ba: np.ndarray,
    err_bb: np.ndarray,
    score: np.ndarray,
    truth: np.ndarray,
    name_a: str,
    name_b: str,
    metric: str = "Gaussian NLL",
    is_null: bool = False,
    save_fig: Optional[str] = None
) -> None:
    """
    The four panels behind `scripts/mae_class_separability.py`.

    That script trains one MAE per class and asks whether each explains its OWN class better.
    It is a statement about the DATA, not about any classifier: if the two class-conditional
    distributions overlap completely, no architecture recovers the distinction and the fix has
    to be new input features. The number it prints is an AUC; these panels are what the AUC is
    hiding.

    err_xy is the per-jet error of model x on class-y jets. `score` is the standardised
    likelihood ratio (negative means "looks like A") and `truth` is 0 for A jets, 1 for B jets.

    Panels:
      1. cross-evaluation means -- the test's whole logic in four numbers. The diagonal should
         be lower than the off-diagonal if the classes genuinely differ.
      2. score distributions -- the separation itself, before it is collapsed into one number.
      3. ROC, with the null band shaded, so a curve hugging the diagonal is obvious.
      4. the AUC against its own noise floor. At small n an AUC of 0.55 is indistinguishable
         from 0.5, and this is the panel that stops you reading it as a result.
    """
    n1, n2 = len(err_aa), len(err_ab)
    sigma = float(np.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2)))
    lo, hi = 0.5 - 1.96 * sigma, 0.5 + 1.96 * sigma
    auc = roc_auc_score(truth, score)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. cross-evaluation matrix
    ax = axes[0, 0]
    grid = np.array([[err_aa.mean(), err_ab.mean()],
                     [err_ba.mean(), err_bb.mean()]])

    # Colour by the ROW-centred value, not the raw one. The two models sit at different overall
    # error levels -- whichever trained worse is worse on everything -- so a shared colour scale
    # would paint one row dark and the other light and show nothing but that. It is the same
    # confound that forces the per-model standardisation in the score itself. Row-centring asks
    # the question that matters: within this model, which class does it explain better?
    centred = grid - grid.mean(axis=1, keepdims=True)
    span = float(np.abs(centred).max()) or 1.0
    # RdBu_r so the LOW (better-explained) end is blue, matching the caption.
    sns.heatmap(centred, annot=grid, fmt='.4f', cmap='RdBu_r', cbar=False, ax=ax,
                vmin=-span, vmax=span, annot_kws={'color': 'black'},
                xticklabels=[f"{name_a} jets", f"{name_b} jets"],
                yticklabels=[f"model {name_a}", f"model {name_b}"])
    ax.set_title(f"Mean {metric} (lower = better explained)\n"
                 f"blue = this model's preferred class, within its own row")
    own = (grid[0, 1] - grid[0, 0], grid[1, 0] - grid[1, 1])
    ax.set_xlabel(f"each model prefers its own class by {own[0]:+.4f} / {own[1]:+.4f}")

    # 2. score distributions
    ax = axes[0, 1]
    sa, sb = score[truth == 0], score[truth == 1]
    bins = np.linspace(float(score.min()), float(score.max()), 50)
    ax.hist(sa, bins=bins, alpha=0.6, label=f"{name_a} jets", color='steelblue', density=True)
    ax.hist(sb, bins=bins, alpha=0.6, label=f"{name_b} jets", color='darkorange', density=True)
    ax.axvline(0.0, color='grey', linestyle='--', linewidth=1)
    ax.set_xlabel("standardised score  err_A - err_B   (negative = looks like A)")
    ax.set_ylabel("density")
    ax.set_title("Score distributions: the separation itself")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. ROC
    ax = axes[1, 0]
    fpr, tpr, _ = roc_curve(truth, score)
    ax.plot(fpr, tpr, color='crimson', label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', label="no separation")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC of the likelihood ratio")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    # 4. AUC against its noise floor
    ax = axes[1, 1]
    ax.axvspan(lo, hi, color='lightgrey', label=f"95% null band ({lo:.3f} - {hi:.3f})")
    ax.axvline(0.5, color='grey', linestyle='--', linewidth=1)
    inside = lo <= auc <= hi
    ax.axvline(auc, color='seagreen' if not inside else 'firebrick', linewidth=2.5,
               label=f"measured AUC = {auc:.4f}")
    ax.set_xlim(min(0.35, auc - 0.05), max(0.75, auc + 0.05))
    ax.set_yticks([])
    ax.set_xlabel("AUC")
    if is_null:
        verdict = ("null lands inside the band: the pipeline separates nothing on its own"
                   if inside else "NULL FAILED: a bug, or the models are too undertrained")
    elif inside:
        verdict = f"indistinguishable from chance at n={n1}/{n2} -- not a result"
    else:
        verdict = "outside the null band: a real difference"
    ax.set_title(f"Is it distinguishable from chance?\n{verdict}", fontsize=10)
    ax.legend(loc='upper right', fontsize=8)

    fig.suptitle(f"MAE class separability:  {name_a}  vs  {name_b}"
                 + ("   [NULL RUN]" if is_null else ""))
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_run_comparison(
    recall_a: np.ndarray,
    recall_b: np.ndarray,
    delta: np.ndarray,
    delta_err: np.ndarray,
    significant: np.ndarray,
    name_a: str,
    name_b: str,
    labels: Optional[List[str]] = None,
    highlight: Optional[List[int]] = None,
    save_fig: Optional[str] = None
) -> None:
    """
    Did the change help, or do nothing? Two runs, per-class recall, side by side and differenced.

    The bottom panel is the one that answers the question. Each bar is recall(B) - recall(A) with
    a 95% interval from McNemar's paired test -- paired because both models are scored on exactly
    the same jets, which removes the jet-to-jet variation that would otherwise swamp a few points
    of difference. A bar whose interval crosses zero is noise however tall it looks, and is drawn
    hollow for that reason. Solid bars are the real movements.

    `highlight` marks the classes the change was aimed at (default: the confused pairs). A change
    that only moves its target classes is a different and much stronger result than one that
    moves everything a little, which usually just means the two runs landed on different seeds.
    """
    names = labels if labels is not None else MAE_CLASS_NAMES
    marked = highlight if highlight is not None else [1, 2, 6, 7]
    x = np.arange(len(recall_a))

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(13, 10), sharex=True)

    width = 0.4
    ax_top.bar(x - width / 2, recall_a, width, label=name_a, color='lightsteelblue')
    ax_top.bar(x + width / 2, recall_b, width, label=name_b, color='steelblue')
    ax_top.set_ylabel("recall")
    ax_top.set_title(f"Per-class recall: {name_a} vs {name_b}")
    ax_top.legend()
    ax_top.grid(True, axis='y', alpha=0.3)

    colours = ['seagreen' if d > 0 else 'firebrick' for d in delta]
    bars = ax_bot.bar(x, delta, 0.6, yerr=delta_err, capsize=4,
                      color=colours, edgecolor='black', linewidth=0.8)
    for i, bar in enumerate(bars):
        if not significant[i]:
            bar.set_facecolor('none')          # hollow = consistent with no change
        if i in marked:
            bar.set_edgecolor('darkorange')
            bar.set_linewidth(2.2)

    ax_bot.axhline(0.0, color='black', linewidth=1)
    ax_bot.set_ylabel(f"recall({name_b}) - recall({name_a})")
    ax_bot.set_title("Change per class -- hollow bars are consistent with no change; "
                     "orange edges are the targeted classes")
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([names[i] for i in range(len(recall_a))], rotation=45, ha='right')
    ax_bot.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=300)
        plt.close()
    else:
        plt.show()
