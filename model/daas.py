"""Difficulty-aware audio sample selection (DAAS), training only.

Use the previous completed training epoch's visual difficulty quantiles and
median audio-minus-visual CE gaps. No estimate of a uniform modality prior,
sample identity, test labels, new model parameters, or inference changes.
"""
import math
from typing import NamedTuple

import numpy as np


class DifficultyStats(NamedTuple):
    cuts: np.ndarray
    counts: np.ndarray
    medians: np.ndarray
    shifts: np.ndarray
    global_median: float


class DAASSelector:
    def __init__(self, groups=4, alpha=0.5, max_shift=1.0,
                 warmup_epochs=5, min_group_size=32):
        if groups < 2 or min_group_size < 1 or warmup_epochs < 0:
            raise ValueError("invalid DAAS groups, minimum group size or warmup")
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("DAAS alpha must be in [0, 1]")
        if not math.isfinite(max_shift) or max_shift < 0:
            raise ValueError("DAAS max_shift must be finite and non-negative")
        self.groups = groups
        self.alpha = alpha
        self.max_shift = max_shift
        self.warmup_epochs = warmup_epochs
        self.min_group_size = min_group_size
        self.previous = None
        self.epoch = -1
        self._open = False

    def begin_epoch(self, epoch):
        """Zero-based epochs; freeze the previous snapshot until end_epoch."""
        if self._open or epoch != self.epoch + 1:
            raise ValueError("DAAS epochs must be started and completed in order")
        self.epoch = epoch
        self._open = True
        self._difficulty = []
        self._gap = []
        self._count = 0
        self._observed = 0
        self._sums = np.zeros(6, dtype=np.float64)
        self._active = self.previous is not None and epoch >= self.warmup_epochs
        n = len(self.previous.shifts) if self._active else 0
        self._group_counts = np.zeros(n, dtype=np.int64)
        self._group_raw = np.zeros(n, dtype=np.int64)
        self._group_keep = np.zeros(n, dtype=np.int64)

    def step(self, loss_audio, loss_visual, valid_clips):
        """Collect this batch for the NEXT epoch and return this epoch's shift.

        D = L_v - 2*log(N), d = L_a - L_v, using per-sample start+end CE.
        Quantile ties are never split; N=1 has no meaningful localization
        difficulty and uses the original gate, without contributing to stats.
        """
        if not self._open:
            raise ValueError("call begin_epoch before DAAS step")
        a, v, n = [np.asarray(x, dtype=np.float64)
                   for x in (loss_audio, loss_visual, valid_clips)]
        if (a.ndim != 1 or a.size == 0 or a.shape != v.shape or a.shape != n.shape
                or not np.isfinite(a).all() or not np.isfinite(v).all()
                or not np.isfinite(n).all() or np.any(n < 1)
                or np.any(n != np.floor(n))):
            raise ValueError("DAAS requires finite per-sample losses and positive integer clip counts")
        difficulty = v - 2.0 * np.log(n)
        gap = a - v
        if not np.isfinite(difficulty).all() or not np.isfinite(gap).all():
            raise ValueError("non-finite DAAS difficulty or loss gap")
        eligible = n > 1
        self._difficulty.append(difficulty[eligible])
        self._gap.append(gap[eligible])
        self._count += a.size
        shift = np.zeros_like(gap)
        group = np.full(a.shape, -1, dtype=np.int64)
        if self._active:
            group[eligible] = np.searchsorted(
                self.previous.cuts, difficulty[eligible], side="left")
            shift[eligible] = self.previous.shifts[group[eligible]]
        return shift, group

    def record(self, raw, adjusted, raw_keep, keep, group):
        """Aggregate the actual probabilities and masks used by the Torch bridge."""
        if not self._open:
            raise ValueError("call begin_epoch before DAAS record")
        raw, adjusted, raw_keep, keep, group = [
            np.asarray(x) for x in (raw, adjusted, raw_keep, keep, group)]
        if raw.ndim != 1 or any(x.shape != raw.shape for x in
                               (adjusted, raw_keep, keep, group)):
            raise ValueError("DAAS record expects matching per-sample vectors")
        raw_keep, keep = raw_keep.astype(bool), keep.astype(bool)
        self._observed += raw.size
        self._sums += [raw.sum(), adjusted.sum(), raw_keep.sum(), keep.sum(),
                       ((~raw_keep) & keep).sum(), (raw_keep & (~keep)).sum()]
        for k in range(len(self._group_counts)):
            in_group = group == k
            self._group_counts[k] += in_group.sum()
            self._group_raw[k] += (in_group & raw_keep).sum()
            self._group_keep[k] += (in_group & keep).sum()

    def _fit_next(self):
        difficulty = np.concatenate(self._difficulty)
        gap = np.concatenate(self._gap)
        if not gap.size:
            return None
        # Percentile (rather than newer quantile API) supports old NumPy.
        # Equal cuts are merged; max is dropped to avoid an empty last group.
        cuts = np.unique(np.percentile(
            difficulty, 100.0 * np.arange(1, self.groups) / self.groups))
        cuts = cuts[cuts < difficulty.max()]
        group = np.searchsorted(cuts, difficulty, side="left")
        global_median = float(np.median(gap))
        counts = np.bincount(group, minlength=len(cuts) + 1)
        medians = np.full(counts.shape, global_median, dtype=np.float64)
        shifts = np.zeros_like(medians)
        for k, count in enumerate(counts):
            if count:
                medians[k] = np.median(gap[group == k])
            # Sparse/empty groups use the original IMG gate.
            if count >= self.min_group_size:
                shifts[k] = np.clip(self.alpha * (medians[k] - global_median),
                                    -self.max_shift, self.max_shift)
        return DifficultyStats(cuts, counts, medians, shifts, global_median)

    def end_epoch(self):
        """Report the epoch just completed; only then publish next statistics."""
        if not self._open or not self._count or self._count != self._observed:
            raise ValueError("DAAS requires one record per nonempty training batch")
        names = ("raw_audio_mean", "adjusted_audio_mean", "raw_keep_rate",
                 "keep_rate", "rescued_rate", "suppressed_rate")
        metrics = dict(zip(names, (self._sums / self._count).tolist()))
        metrics.update(active=int(self._active), samples=self._count,
                       rescued_count=int(self._sums[4]),
                       suppressed_count=int(self._sums[5]))
        used = self.previous if self._active else None
        groups = []
        if used is not None:
            for k, shift in enumerate(used.shifts):
                count = int(self._group_counts[k])
                groups.append(dict(
                    group=k, previous_count=int(used.counts[k]),
                    previous_median=float(used.medians[k]), shift=float(shift),
                    count=count, raw_keep=float(self._group_raw[k] / max(count, 1)),
                    keep=float(self._group_keep[k] / max(count, 1))))
        self.previous = self._fit_next()
        self._open = False
        self._difficulty = []
        self._gap = []
        return metrics, used, groups


def compute_daas_loss(selector, loss_audio, loss_visual, pred_audio,
                      video_mask, threshold, temperature):
    """Preserve IMG's (BCE, clipped label, int32 boola) contract.

    Only pred_audio receives BCE gradients. For zero-shift samples the raw
    score exactly follows IMG's exp-ratio (with a stable nonfinite fallback);
    nonzero shifts use sigmoid of the adjusted log-odds. The same adjusted
    probability controls both AIP targets and all original audio-only losses.
    """
    import torch
    import torch.nn.functional as F

    if (loss_audio.ndim != 1 or loss_visual.shape != loss_audio.shape
            or pred_audio.shape != loss_audio.shape or video_mask.ndim != 2
            or video_mask.shape[0] != loss_audio.shape[0]):
        raise ValueError("DAAS expects per-sample losses, AIP scores and a [B,T] video mask")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("DAAS temperature must be finite and positive")
    if not 0 < threshold < 0.5:
        raise ValueError("DAAS threshold must be in (0, 0.5)")
    with torch.no_grad():
        a, v = loss_audio.detach(), loss_visual.detach()
        values = torch.stack((a, v, video_mask.sum(dim=1).to(dtype=a.dtype)))
        values = values.to(device="cpu", dtype=torch.float64).numpy()
        shift, group = selector.step(values[0], values[1], values[2])
        shift = torch.as_tensor(shift, dtype=a.dtype, device=a.device)
        exp_v = torch.exp(v / temperature)
        denom = torch.exp(a / temperature) + exp_v
        raw = exp_v / denom
        # Avoid exp-ratio overflow (including a finite zero from inf denominator).
        raw = torch.where(torch.isfinite(raw) & torch.isfinite(denom) & (denom > 0),
                          raw, torch.sigmoid((v - a) / temperature))
        adjusted = torch.where(shift != 0, torch.sigmoid((v - a + shift) / temperature), raw)
        boola = (adjusted > threshold).int()
        label = adjusted * boola
        label[label > 1.0 - threshold] = 1.0
        stats = torch.stack((raw, adjusted, (raw > threshold).to(raw.dtype),
                             boola.to(raw.dtype))).cpu().numpy()
        selector.record(stats[0], stats[1], stats[2], stats[3], group)
        label = label.to(dtype=pred_audio.dtype)
    return F.binary_cross_entropy(pred_audio, label), label, boola
