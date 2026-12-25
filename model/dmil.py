"""Training-only debiased modality importance learning for IMG.

MDA and the Mann-Kendall candidate protection are adapted from the ideas in
Pan et al., Debiased Sample Selection for Learning with Noisy Labels (CVPR 2026),
https://github.com/Aliinton/DSS . The selection object here is a modality, not
a noisy temporal annotation. No model parameters or inference code are changed.

The selector uses NumPy for its tiny detached two-modality scores and optional
per-sample CPU history. The PyTorch bridge keeps the AIP BCE differentiable.
"""
import math
from typing import NamedTuple

import numpy as np


class Selection(NamedTuple):
    raw: np.ndarray
    calibrated: np.ndarray
    label: np.ndarray
    selected: np.ndarray
    protected: np.ndarray
    audio_keep: np.ndarray
    aip_keep: np.ndarray


def _sigmoid(x):
    # Stable for large positive/negative differences, unlike exp(loss/T).
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def mann_kendall_upward(history, significance=0.1, min_history=5):
    """One-sided MK test on each chronological row; NaNs denote missing epochs.

    Uses the continuity-corrected normal approximation and untied variance
    from DSS. Zero differences contribute nothing (conservative for ties).
    Returns a boolean array, never a label-correctness probability.
    """
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2:
        raise ValueError("history must have shape [batch, epochs]")
    if not 0.0 < significance < 0.5 or min_history < 3:
        raise ValueError("invalid Mann-Kendall significance or min_history")
    n = np.isfinite(history).sum(axis=1)
    if history.shape[1] < min_history:
        return np.zeros(history.shape[0], dtype=bool)

    early, late = np.triu_indices(history.shape[1], k=1)
    delta = history[:, late] - history[:, early]
    s = (np.sum(delta > 0.0, axis=1) -
         np.sum(delta < 0.0, axis=1)).astype(np.float64)
    n = n.astype(np.float64)
    variance = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0
    z = np.divide(s - np.sign(s), np.sqrt(variance),
                  out=np.zeros_like(s), where=variance > 0.0)
    # math.erfc is available on Python 3.7; no new SciPy dependency.
    p = np.asarray([0.5 * math.erfc(v / math.sqrt(2.0)) for v in z])
    return (n >= min_history) & (s > 0.0) & (p < significance)


class DMILSelector:
    """Maintain training-set modality marginals and optional sample history.

    Order is [visual, audio]. A uniform prior is the DSS default, not an
    assertion that the actual two modalities are equally useful. alpha=0
    disables MDA, and 0<alpha<1 gives a conservative partial correction.
    """

    def __init__(self, epochs, alpha=0.5, momentum=0.99, warmup_epochs=5,
                 ccs=False, sample_ids=None, ccs_significance=0.1,
                 ccs_min_history=5, ccs_window=10):
        if epochs <= 0 or warmup_epochs < 0:
            raise ValueError("epochs must be positive and warmup non-negative")
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("MDA alpha must be in [0, 1]")
        if not math.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("MDA momentum must be in [0, 1)")
        if not 0.0 < ccs_significance < 0.5 or ccs_min_history < 3:
            raise ValueError("invalid CCS significance or min history")
        if ccs_window < 0 or (ccs_window and ccs_window < ccs_min_history):
            raise ValueError("CCS window must be 0 (all history) or >= min history")
        self.epochs = epochs
        self.alpha = alpha
        self.momentum = momentum
        self.warmup_epochs = warmup_epochs
        self.marginal = np.full(2, 0.5, dtype=np.float64)
        self.ccs = ccs
        self.ccs_significance = ccs_significance
        self.ccs_min_history = ccs_min_history
        self.ccs_window = ccs_window
        self.history = None
        if ccs:
            if sample_ids is None:
                raise ValueError("CCS requires stable training sample_ids")
            sample_ids = list(sample_ids)
            self.sample_index = {sid: idx for idx, sid in enumerate(sample_ids)}
            if not sample_ids or len(self.sample_index) != len(sample_ids):
                raise ValueError("training sample_ids must be nonempty and unique")
            self.history = np.full((len(sample_ids), epochs), np.nan, dtype=np.float32)
        self.reset_epoch_stats()

    def reset_epoch_stats(self):
        self._count = 0
        self._sums = np.zeros(6, dtype=np.float64)

    def epoch_metrics(self):
        names = ("raw_audio_mean", "calibrated_audio_mean", "raw_audio_keep_rate",
                 "mda_audio_keep_rate", "ccs_protected_rate", "audio_keep_rate")
        metrics = dict(zip(names, (self._sums / max(self._count, 1)).tolist()))
        metrics.update(prior_visual=float(self.marginal[0]),
                       prior_audio=float(self.marginal[1]),
                       ccs_protected_count=int(self._sums[4]))
        return metrics

    def step(self, loss_audio, loss_visual, temperature, threshold, epoch,
             sample_ids=None):
        """Return detached pseudo-targets and masks for one *training* batch.

        First update the EMA with raw probabilities, exactly the ordering in
        DSS MDA. CCS consults only previous epochs of each sample, so a
        changing global MDA prior cannot manufacture positive trends.
        """
        a = np.asarray(loss_audio, dtype=np.float64)
        v = np.asarray(loss_visual, dtype=np.float64)
        if (a.ndim != 1 or a.shape != v.shape or a.size == 0 or
                not np.isfinite(a).all() or not np.isfinite(v).all()):
            raise ValueError("localization losses must be finite nonempty vectors")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if not 0.0 <= threshold < 0.5:
            raise ValueError("IMG threshold must be in [0, 0.5)")
        if not 0 <= epoch < self.epochs:
            raise ValueError("epoch outside selector history")

        # softmax([-loss_v/T, -loss_a/T]) in log-odds form
        log_odds = (v - a) / temperature
        if not np.isfinite(log_odds).all():
            raise ValueError("non-finite modality loss differences")
        raw = _sigmoid(log_odds)

        # Validate sample identities before mutating selector state.
        indices = None
        if self.ccs:
            if sample_ids is None or len(sample_ids) != a.size:
                raise ValueError("CCS needs one sample_id per loss")
            try:
                indices = np.asarray([self.sample_index[sid] for sid in sample_ids],
                                     dtype=np.int64)
            except KeyError as exc:
                raise ValueError("CCS received a non-training sample_id") from exc
            if len(np.unique(indices)) != len(indices):
                raise ValueError("duplicate sample_id within a training batch")
            if np.isfinite(self.history[indices, epoch]).any():
                raise ValueError("CCS received a sample twice in the same epoch")

        batch_marginal = np.array([(1.0 - raw).mean(), raw.mean()])
        self.marginal = (self.momentum * self.marginal +
                         (1.0 - self.momentum) * batch_marginal)
        # Uniform target prior cancels in the odds ratio. Use log-space and
        # a floor to avoid overflow/zero divisions even for saturated scores.
        calibrated = raw.copy()
        if self.alpha > 0.0 and epoch >= self.warmup_epochs:
            log_prior = np.log(np.maximum(self.marginal, 1e-12))
            calibrated = _sigmoid(log_odds - self.alpha *
                                  (log_prior[1] - log_prior[0]))

        # Preserve IMG's strict threshold and upper clipping convention.
        selected = calibrated > threshold
        label = np.where(selected, calibrated, 0.0)
        label[label > 1.0 - threshold] = 1.0

        protected = np.zeros_like(selected)
        if self.ccs:
            if epoch >= self.warmup_epochs and epoch >= self.ccs_min_history:
                start = max(0, epoch - self.ccs_window) if self.ccs_window else 0
                upward = mann_kendall_upward(
                    self.history[indices, start:epoch],
                    self.ccs_significance, self.ccs_min_history)
                protected = (~selected) & upward
            # Track unadjusted, *relative* audio reliability to avoid
            # conflating MDA's changing marginal with per-sample improvement.
            self.history[indices, epoch] = raw

        # Adapt CCS exclusion to IMG's binary AIP: never fabricate a positive
        # target. Exclude an uncertain negative from AIP BCE, but allow its
        # audio localization/CDL/saliency/distillation supervision to continue.
        audio_keep = selected | protected
        aip_keep = ~protected
        self._count += a.size
        self._sums += [raw.sum(), calibrated.sum(), (raw > threshold).sum(),
                       selected.sum(), protected.sum(), audio_keep.sum()]
        return Selection(raw, calibrated, label, selected, protected,
                         audio_keep, aip_keep)


def compute_dmil_loss(selector, loss_audio, loss_visual, pred_audio,
                      threshold, temperature, epoch, sample_ids=None):
    """Bridge to IMG's (ga_loss, labela, boola) contract.

    Only AIP predictions get gradients from this BCE, never the pseudo-label
    losses/history. boola keeps its original int32 dtype and shapes.
    """
    import torch
    import torch.nn.functional as F

    if (loss_audio.ndim != 1 or loss_visual.shape != loss_audio.shape or
            pred_audio.shape != loss_audio.shape):
        raise ValueError("DMIL expects one audio/visual loss and AIP score per sample")
    # One small detached CPU copy for the entire batch; no RNG or model state.
    losses = torch.stack((loss_audio.detach(), loss_visual.detach()), dim=0)
    losses = losses.to(device="cpu", dtype=torch.float64).numpy()
    out = selector.step(losses[0], losses[1], temperature, threshold, epoch,
                        sample_ids=sample_ids)
    label = torch.as_tensor(out.label, dtype=pred_audio.dtype, device=pred_audio.device)
    boola = torch.as_tensor(out.audio_keep.astype(np.int32), device=pred_audio.device)
    keep = torch.as_tensor(out.aip_keep, dtype=pred_audio.dtype, device=pred_audio.device)
    loss = F.binary_cross_entropy(pred_audio, label, reduction="none")
    # All protected: zero (with zero AIP gradients) rather than division by zero.
    ga_loss = (loss * keep).sum() / keep.sum().clamp_min(1.0)
    return ga_loss, label, boola
