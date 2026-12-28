from typing import List

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class ConservationLoss(nn.Module):
    """
    Loss function for the masked model to learn Conservation of Momentum and Energy.

    Parameters
    ----------
    beta: float
        The weight to reward the model for predicting extreme eta.
    gamma: float
        The weight to encourage the model to predict pT and energy near zero to offset a known positive bias:
        `nn.MSELoss()` produced a positive bias on pT and energy because they have right-skewed distributions.
    loss_coef: List[float]
        Coefficients for each loss term.
    reduction: str
        Reduction method to apply to the loss.
    nll_coef: float
        Weight of the Gaussian negative-log-likelihood term. At 0.0 (the default) this class
        is bit-for-bit the point-prediction loss it has always been, so every existing config
        and checkpoint is unaffected. Above 0.0 the model must emit 2 * F values -- a mean and
        a log-spread per feature -- and is scored on the probability it assigns to the truth.
        This is what lets the pretext task represent distributional WIDTH: an L1/RMSE point
        loss is minimised by the conditional median, so two jet populations that differ only
        in spread (b versus c fragmentation, for instance) are invisible to it.
    nll_warmup_epochs: int
        Epochs to hold the NLL term at zero before switching it on. Heteroscedastic regression
        has a well-known failure mode: early in training the mean is bad and the cheapest way
        to cut the NLL is to inflate sigma, after which the gradient on the mean is scaled by
        1/sigma^2 and learning stalls. Warming up on the point loss first avoids it. Requires
        the trainer to call `set_epoch`.
    log_sigma_min, log_sigma_max: float
        Clamp on the predicted log-spread, for numerical safety. If after training the reported
        log_sigma sits on `log_sigma_min`, the term has collapsed and is doing nothing.
    beta_nll: float
        If > 0, scales each point's NLL by `sigma.detach() ** (2 * beta_nll)` (Seitzer et al.),
        cancelling the 1/sigma^2 gradient scaling that otherwise starves the hard points of
        signal. 0.5 is the usual value; 0.0 disables it and gives the plain Gaussian NLL.

    Returns
    -------
    Tensor
        The computed loss.

    .. References::
        Eric Reinhardt.
        [GSOC 2023 with ML4SCI: Reconstruction and Classification of Particle Collisions with Masked Transformer Autoencoders](https://medium.com/@eric0reinhardt/gsoc-2023-with-ml4sci-reconstruction-and-classification-of-particle-collisions-with-masked-bab8b38958df). 
        *Medium*, 2023.
    """
    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        gamma: float = 0.5,
        loss_coef: List[float] = [0.25, 0.25, 0.25, 0.25],  # [pT, eta, phi, energy]
        reduction: str = 'mean',
        nll_coef: float = 0.0,
        nll_warmup_epochs: int = 0,
        log_sigma_min: float = -6.0,
        log_sigma_max: float = 3.0,
        beta_nll: float = 0.0
    ):
        super(ConservationLoss, self).__init__()
        self.beta = beta
        self.gamma = gamma
        self.loss_coef = loss_coef
        self.reduction = reduction
        self.nll_coef = nll_coef
        self.nll_warmup_epochs = nll_warmup_epochs
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max
        self.beta_nll = beta_nll
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Tell the loss which epoch it is, so `nll_warmup_epochs` can take effect."""
        self._epoch = int(epoch)

    @property
    def nll_active(self) -> bool:
        """True once the NLL term is switched on and past its warmup."""
        return self.nll_coef > 0.0 and self._epoch >= self.nll_warmup_epochs

    def _pT_loss(self, pT_pred: Tensor, pT_true: Tensor) -> Tensor:
        # self.gamma = torch.tensor([self.gamma], device=pT_pred.device)
        # loss = F.mse_loss(pT_pred, pT_true, reduction='none')
        # above_zero = self.gamma / (1 + torch.exp(3 * -pT_pred)) - self.gamma
        # below_zero = self.gamma / (1 + torch.exp(-self.gamma))
        # loss += torch.where(pT_pred >= 0, above_zero, below_zero)

        # return loss.mean()
        return torch.sqrt(F.mse_loss(pT_pred, pT_true, reduction=self.reduction))

    def _eta_loss(self, eta_pred: Tensor, eta_true: Tensor) -> Tensor:
        # self.beta = torch.tensor([self.beta], device=eta_pred.device)
        # loss = F.mse_loss(eta_pred, eta_true, reduction='none') - eta_pred**2 * self.beta

        # return loss.mean()
        return F.l1_loss(eta_pred, eta_true, reduction=self.reduction)

    def _phi_loss(self, phi_pred: Tensor, phi_true: Tensor) -> Tensor:
        # Compute sine and cosine for both predictions and targets
        sin_pred, cos_pred = torch.sin(phi_pred), torch.cos(phi_pred)
        sin_true, cos_true = torch.sin(phi_true), torch.cos(phi_true)

        # Compute cosine similarity between predicted and true values
        cos_sim = cos_true * cos_pred + sin_true * sin_pred
        loss = (1.0 - cos_sim).mean()

        return loss

    def _energy_loss(self, E_pred: Tensor, E_true: Tensor) -> Tensor:
        # self.gamma = torch.tensor([self.gamma], device=E_pred.device)
        # loss = F.mse_loss(E_pred, E_true, reduction='none')
        # above_zero = self.gamma / (1 + torch.exp(3 * -E_pred)) - self.gamma
        # below_zero = self.gamma / (1 + torch.exp(-self.gamma))
        # loss += torch.where(E_pred >= 0, above_zero, below_zero)

        # return loss.mean()
        return torch.sqrt(F.mse_loss(E_pred, E_true, reduction=self.reduction))

    def _nll_loss(self, mu: Tensor, log_sigma: Tensor, target: Tensor) -> Tensor:
        """
        Gaussian negative log-likelihood of the truth under N(mu, sigma^2), per feature.

        The additive 0.5 * log(2 * pi) is dropped: it is constant in the parameters, so it
        shifts the reported number without changing a single gradient.
        """
        resid = mu - target

        # phi is circular: a residual of 2*pi - eps is a residual of -eps, so wrap it onto
        # (-pi, pi] before treating it as Gaussian. Without this, a prediction just below
        # the branch cut looks maximally wrong and drags sigma up with it.
        phi_resid = torch.atan2(torch.sin(resid[:, 2]), torch.cos(resid[:, 2])).unsqueeze(1)
        resid = torch.cat([resid[:, :2], phi_resid, resid[:, 3:]], dim=1)

        sigma = log_sigma.exp()
        nll = 0.5 * (resid / sigma).pow(2) + log_sigma  # (B, F)

        if self.beta_nll > 0.0:
            # Seitzer et al.: undo the 1/sigma^2 gradient scaling on the mean, so points the
            # model finds hard keep contributing to it. Detached, so it reweights without
            # giving sigma a second route to lower the loss.
            nll = nll * sigma.detach().pow(2.0 * self.beta_nll)

        # Weight features exactly as the point terms are weighted, so nll_coef is the only
        # knob that changes the balance between the two halves of the objective.
        coef = torch.as_tensor(self.loss_coef[:mu.shape[1]], device=nll.device, dtype=nll.dtype)
        per_jet = (nll * coef).sum(dim=1)  # (B,)

        if self.reduction == 'sum':
            return per_jet.sum()
        if self.reduction == 'none':
            return per_jet
        return per_jet.mean()

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        # The first F columns are always the point prediction, so the four terms below are
        # unchanged whether or not the model also emits a spread.
        num_features = target.shape[1]
        mu = pred[:, :num_features]

        if self.nll_coef > 0.0 and pred.shape[1] < 2 * num_features:
            raise ValueError(
                f"nll_coef={self.nll_coef} needs a model that predicts a spread as well as a mean: "
                f"expected {2 * num_features} output columns, got {pred.shape[1]}. "
                f"Set `predict_sigma: True` in the model section of the config."
            )

        # Extract pT, eta, phi, E from pred and target
        pT_pred, eta_pred, phi_pred, E_pred = mu[:, 0], mu[:, 1], mu[:, 2], mu[:, 3]
        pT_true, eta_true, phi_true, E_true = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

        # Compute individual losses
        pT_loss = self._pT_loss(pT_pred, pT_true)
        eta_loss = self._eta_loss(eta_pred, eta_true)
        phi_loss = self._phi_loss(phi_pred, phi_true)
        energy_loss = self._energy_loss(E_pred, E_true)

        # # Momentum vector components
        # px_pred = pT_pred * torch.cos(phi_pred)
        # py_pred = pT_pred * torch.sin(phi_pred)
        # pz_pred = pT_pred * torch.sinh(eta_pred)
        # pred_vec = torch.stack([px_pred, py_pred, pz_pred], dim=1)

        # px_target = pT_true * torch.cos(phi_true)
        # py_target = pT_true * torch.sin(phi_true)
        # pz_target = pT_true * torch.sinh(eta_true)
        # target_vec = torch.stack([px_target, py_target, pz_target], dim=1)

        # # Angular loss
        # cos_sim = F.cosine_similarity(pred_vec, target_vec, dim=1)
        # angular_loss = (1.0 - cos_sim).mean()

        # # Magnitude loss
        # pred_norm = pred_vec.norm(dim=1)
        # target_norm = target_vec.norm(dim=1)
        # denom = target_norm.mean() + 1e-6
        # mag_loss = F.l1_loss(pred_norm, target_norm, reduction=self.reduction) / denom

        # # Momentum loss
        # momentum_loss = self.alpha * angular_loss + (1 - self.alpha) * mag_loss

        # Total loss
        loss = 0.0
        loss += self.loss_coef[0] * pT_loss
        loss += self.loss_coef[1] * eta_loss
        loss += self.loss_coef[2] * phi_loss
        loss += self.loss_coef[3] * energy_loss
        # loss += self.loss_coef[4] * momentum_loss

        # Probabilistic term. Reported every epoch even while warming up, so the training log
        # shows what the NLL would be before it starts contributing to the gradient.
        if pred.shape[1] >= 2 * num_features:
            log_sigma = pred[:, num_features:2 * num_features].clamp(self.log_sigma_min, self.log_sigma_max)
            nll_loss = self._nll_loss(mu, log_sigma, target)
            log_sigma_mean = log_sigma.mean().detach()
            if self.nll_active:
                loss = loss + self.nll_coef * nll_loss
        else:
            nll_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
            log_sigma_mean = torch.zeros((), device=pred.device, dtype=pred.dtype)

        return loss, (pT_loss, eta_loss, phi_loss, energy_loss, nll_loss.detach(), log_sigma_mean)