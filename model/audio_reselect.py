"""Training-only epoch/batch loss calibration and NCAL-inspired audio exploration.

The image-classification NCAL-R acquisition rule is not directly applicable
to IMG. Here paired query-conditioned foreground/background clip means
provide a diagnostic geometry proxy, and temporal interval IoU fluctuations
replace class-label changes. Exploration is a bounded extra audio CE term;
it never directly relabels an uncertain audio sample as reliable.
"""
import math
import random
from collections import deque

import numpy as np


def loss_shift(loss_a, loss_v, previous, mix=0.25, alpha=0.5, max_shift=1.0):
    """Previous all-sample means + leave-one-out current batch references.

    previous = [audio, visual] means; raw start+end CE units (not CDL).
    A positive shift relaxes IMG's audio-minus-visual gap threshold.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    v = np.asarray(loss_v, dtype=np.float64)
    if (a.ndim != 1 or a.size == 0 or a.shape != v.shape
            or not np.isfinite(a).all() or not np.isfinite(v).all()):
        raise ValueError("expected finite per-sample audio and visual CE")
    if previous is None:
        return np.zeros_like(a)
    prev_a, prev_v = previous
    if a.size > 1:
        local_a = (a.sum() - a) / (a.size - 1)
        local_v = (v.sum() - v) / (v.size - 1)
    else:
        # Avoid using the sample to construct its own reference.
        local_a, local_v = prev_a, prev_v
    ra = a - ((1.0 - mix) * prev_a + mix * local_a)
    rv = v - ((1.0 - mix) * prev_v + mix * local_v)
    # Same-direction deviations are ambiguous (e.g. common difficulty).
    strength = np.where(ra * rv <= 0.0, 1.0, 0.5)
    return np.clip(-alpha * strength * ra, -max_shift, max_shift)


def _cosine(a, b):
    """Double precision row-wise cosine; NaN for undefined geometry."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    num = np.sum(a * b, axis=-1)
    return np.clip(np.divide(num, denom, out=np.full_like(num, np.nan),
                             where=denom > 1e-12), -1.0, 1.0)


def geometry_stats(fg, bg):
    """NC-inspired diagnostic on paired per-query means, NOT proof of NC."""
    if len(fg) < 2:
        return float("nan"), float("nan")
    fg, bg = np.asarray(fg, dtype=np.float64), np.asarray(bg, dtype=np.float64)
    mf, mb = fg.mean(axis=0), bg.mean(axis=0)
    within = (np.mean(np.sum((fg - mf) ** 2, axis=-1)) +
              np.mean(np.sum((bg - mb) ** 2, axis=-1))) / 2.0
    between = np.sum((mf - mb) ** 2)
    ratio = within / between if between > 1e-12 else float("nan")
    separation = 1.0 - float(_cosine(mf, mb))
    return float(ratio), separation


def geometry_gain(ref_fg, ref_bg, cand_fg, cand_bg):
    """Signed separation gain: CMA_before - CMA_after (two proxy classes).

    Both candidate means update their corresponding reference means. This
    reverses the paper's after-minus-before sign and favors separation;
    it is an explicit conservative adaptation, not original CMAP.
    """
    ref_fg, ref_bg = np.asarray(ref_fg, dtype=np.float64), np.asarray(ref_bg, dtype=np.float64)
    cand_fg, cand_bg = np.asarray(cand_fg, dtype=np.float64), np.asarray(cand_bg, dtype=np.float64)
    if ref_fg.shape != ref_bg.shape or cand_fg.shape != cand_bg.shape:
        raise ValueError("paired foreground/background arrays must agree")
    if ref_fg.ndim != 2 or cand_fg.ndim != 2 or len(ref_fg) == 0 or ref_fg.shape[1] != cand_fg.shape[1]:
        raise ValueError("invalid reference/candidate feature shapes")
    n = len(ref_fg)
    mf, mb = ref_fg.mean(axis=0), ref_bg.mean(axis=0)
    new_f = (n * mf + cand_fg) / (n + 1)
    new_b = (n * mb + cand_bg) / (n + 1)
    return _cosine(mf, mb) - _cosine(new_f, new_b)


def interval_fluctuation(history):
    """Mean 1-IoU between successive decoded intervals, inclusive clip bins.

    The same sample and clip grid must be used across snapshots. Missing
    or malformed intervals are not interpreted as high uncertainty.
    """
    h = np.asarray(history, dtype=np.float64)
    if h.ndim != 3 or h.shape[-1] != 2 or h.shape[0] < 2:
        raise ValueError("need at least two [samples,2] interval snapshots")
    prev, cur = h[:-1], h[1:]
    valid = (np.isfinite(prev).all(axis=-1) & np.isfinite(cur).all(axis=-1) &
             (prev[..., 0] >= 0) & (cur[..., 0] >= 0) &
             (prev[..., 1] >= prev[..., 0]) & (cur[..., 1] >= cur[..., 0]))
    overlap = np.maximum(0.0, np.minimum(prev[..., 1], cur[..., 1]) -
                         np.maximum(prev[..., 0], cur[..., 0]) + 1.0)
    union = np.maximum(prev[..., 1], cur[..., 1]) - np.minimum(prev[..., 0], cur[..., 0]) + 1.0
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=valid & (union > 0.0))
    return np.where(valid.all(axis=0), (1.0 - iou).mean(axis=0), np.nan)


def _zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


class AudioReselector:
    """Keep current normal selection separate from a small exploration plan.

    Uses stable train sample IDs. All training samples are still forwarded
    every epoch, including previously rejected ones. Snapshot priorities
    are frozen until the next refresh and never use test or validation data.
    """
    def __init__(self, sample_ids, calibration=False, explore=False, mix=0.25,
                 alpha=0.5, max_shift=1.0, warmup_epochs=5,
                 probe_start=20, probe_every=5, explore_start=40, history=4,
                 stability_window=3, stability_tol=0.2, min_separation=0.05,
                 min_reference=32, fraction=0.05, rotation_fraction=0.2):
        self.ids = list(sample_ids)
        self.index = {sid: i for i, sid in enumerate(self.ids)}
        if not self.ids or len(self.index) != len(self.ids):
            raise ValueError("audio reselection requires unique nonempty train sample IDs")
        if (not all(math.isfinite(x) for x in
                    (mix, alpha, max_shift, stability_tol, min_separation, fraction, rotation_fraction))
                or not 0 <= mix <= 1 or not 0 <= alpha <= 1 or max_shift < 0
                or warmup_epochs < 0 or probe_start < 1 or probe_every < 1
                or explore_start < probe_start or history < 2 or stability_window < 2
                or stability_tol < 0 or not 0 <= min_separation <= 2
                or min_reference < 2 or not 0 < fraction <= 1
                or not 0 <= rotation_fraction <= 1):
            raise ValueError("invalid audio reselection settings")
        self.calibration, self.explore = bool(calibration), bool(explore)
        self.mix, self.alpha, self.max_shift = mix, alpha, max_shift
        self.warmup_epochs = warmup_epochs
        self.probe_start, self.probe_every, self.explore_start = probe_start, probe_every, explore_start
        self.history = deque(maxlen=history)
        self.geometry_history = deque(maxlen=stability_window)
        self.stability_window, self.stability_tol = stability_window, stability_tol
        self.min_separation, self.min_reference = min_separation, min_reference
        self.fraction, self.rotation_fraction = fraction, rotation_fraction
        self.plan = np.zeros(len(self.ids), dtype=bool)
        self.last_supervised = np.zeros(len(self.ids), dtype=np.int64)
        self.previous = None
        self.last_normal = None
        self.last_trial = None
        self.anchor = None
        self.first_ratio = None
        self.epoch = 0
        self.last_snapshot_epoch = 0
        self._open = False

    def indices(self, ids):
        try:
            idx = np.asarray([self.index[sid] for sid in ids], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("reselection received a non-training sample ID") from exc
        if idx.size == 0 or len(np.unique(idx)) != len(idx):
            raise ValueError("empty or duplicated sample IDs in batch")
        return idx

    @property
    def active_calibration(self):
        return self.calibration and self.previous is not None and self.epoch > self.warmup_epochs

    def begin_epoch(self, epoch):
        if self._open or epoch != self.epoch + 1:
            raise ValueError("audio reselection epochs must be completed in order (1-based)")
        self.epoch, self._open = epoch, True
        self._seen = np.zeros(len(self.ids), dtype=bool)
        self._normal = np.zeros(len(self.ids), dtype=bool)
        self._trial = np.zeros(len(self.ids), dtype=bool)
        self._sums = np.zeros(10, dtype=np.float64)

    def shifts(self, a, v):
        if not self._open:
            raise ValueError("begin_epoch required")
        return loss_shift(a, v, self.previous if self.active_calibration else None,
                          self.mix, self.alpha, self.max_shift)

    def record(self, idx, a, v, raw, adjusted, raw_keep, normal, trial, shift):
        if (not self._open or len(idx) == 0 or len(np.unique(idx)) != len(idx)
                or np.any(idx < 0) or np.any(idx >= len(self.ids)) or self._seen[idx].any()):
            raise ValueError("duplicate or invalid training observation")
        arrays = [np.asarray(x) for x in (a, v, raw, adjusted, raw_keep, normal, trial, shift)]
        if any(x.shape != idx.shape for x in arrays):
            raise ValueError("expected one value per sample ID")
        a, v, raw, adjusted, raw_keep, normal, trial, shift = arrays
        raw_keep, normal, trial = raw_keep.astype(bool), normal.astype(bool), trial.astype(bool)
        if (normal & trial).any() or (trial & ~self.plan[idx]).any() or (trial.any() and not self.explore):
            raise ValueError("exploration cannot overlap normal supervision or exceed the plan")
        self._seen[idx], self._normal[idx], self._trial[idx] = True, normal, trial
        self._sums += [a.sum(), v.sum(), raw.sum(), adjusted.sum(), raw_keep.sum(),
                       normal.sum(), ((~raw_keep) & normal).sum(), (raw_keep & (~normal)).sum(),
                       trial.sum(), np.abs(shift).sum()]

    def end_epoch(self):
        if not self._open or not self._seen.all():
            raise ValueError("need exactly one observation per training sample, per epoch")
        n = len(self.ids)
        a, v, raw, adj, raw_keep, keep, rescued, suppressed, trial, shift = self._sums
        previous = self.previous
        metrics = dict(audio_mean=a/n, visual_mean=v/n, raw_a=raw/n, adjusted_a=adj/n,
                       raw_keep=raw_keep/n, final_keep=keep/n, rescued=int(rescued),
                       suppressed=int(suppressed), explored=int(trial),
                       planned=int(self.plan.sum()), mean_abs_shift=shift/n,
                       active_calibration=int(self.active_calibration),
                       samples=n, previously_pending=int((~self.last_normal).sum()) if self.last_normal is not None else 0,
                       returned_normal=int(((~self.last_normal) & self._normal).sum()) if self.last_normal is not None else 0)
        if previous is not None:
            metrics.update(previous_audio=float(previous[0]), previous_visual=float(previous[1]))
        metrics.update(previously_explored=int(self.last_trial.sum()) if self.last_trial is not None else 0,
                       explored_to_normal=int((self.last_trial & self._normal).sum()) if self.last_trial is not None else 0)
        # Include rejected samples; otherwise the reference itself becomes biased.
        self.previous = np.array([a/n, v/n], dtype=np.float64)
        self.last_supervised[self._normal | self._trial] = self.epoch
        self.last_normal = self._normal.copy()
        self.last_trial = self._trial.copy()
        pending = ~self.last_normal
        metrics.update(max_pending_age=int((self.epoch - self.last_supervised[pending]).max())
                       if pending.any() else 0,
                       never_audio_ce=int((self.last_supervised == 0).sum()))
        self._open = False
        return metrics

    def should_probe(self):
        return (self.explore and not self._open and self.epoch >= self.probe_start
                and (self.epoch - self.probe_start) % self.probe_every == 0)

    def _geometry_ready(self):
        if len(self.geometry_history) < self.stability_window or self.first_ratio is None:
            return False
        ratios = np.asarray([x[0] for x in self.geometry_history])
        separations = np.asarray([x[1] for x in self.geometry_history])
        if not np.isfinite(ratios).all() or not np.isfinite(separations).all():
            return False
        # A conservative operational proxy, not a theoretical NC test.
        return bool(separations.min() >= self.min_separation and
                    (ratios.max() - ratios.min()) <= self.stability_tol * max(ratios.mean(), 1e-12) and
                    ratios[-1] <= self.first_ratio * (1 + self.stability_tol) + 1e-12)

    def refresh(self, fg, bg, valid, intervals):
        """Use a full frozen TRAIN snapshot to schedule the next training epochs."""
        n = len(self.ids)
        fg, bg = np.asarray(fg, dtype=np.float64), np.asarray(bg, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        intervals = np.asarray(intervals, dtype=np.float64)
        if (not self.should_probe() or self.last_normal is None or self.last_snapshot_epoch >= self.epoch
                or fg.ndim != 2 or fg.shape != bg.shape or fg.shape[0] != n
                or valid.shape != (n,) or intervals.shape != (n, 2)):
            raise ValueError("invalid, duplicate or unscheduled training snapshot")
        self.last_snapshot_epoch = self.epoch
        valid = (valid & np.isfinite(fg).all(axis=1) & np.isfinite(bg).all(axis=1)
                 & (np.linalg.norm(fg, axis=1) > 1e-12) & (np.linalg.norm(bg, axis=1) > 1e-12))
        self.history.append(intervals.copy())
        ref = self.last_normal & valid
        # Freeze anchor membership at the first usable snapshot; comparing
        # ratios on changing sample pools could manufacture apparent stability.
        if self.anchor is None and ref.sum() >= self.min_reference:
            self.anchor = ref.copy()
        if self.anchor is not None and valid[self.anchor].all():
            ratio, sep = geometry_stats(fg[self.anchor], bg[self.anchor])
        else:
            ratio, sep = float("nan"), float("nan")
        if self.first_ratio is None and np.isfinite(ratio):
            self.first_ratio = ratio
        self.geometry_history.append((ratio, sep))
        ready = self._geometry_ready() and ref.sum() >= self.min_reference and len(self.history) >= 2

        pending = np.flatnonzero(~self.last_normal)
        plan = np.zeros(n, dtype=bool)
        budget, rotation_count, geometry_count = 0, 0, 0
        mean_g, mean_ff = 0.0, 0.0
        ranked_eligible = 0
        if self.epoch >= self.explore_start and pending.size:
            budget = min(pending.size, int(math.ceil(self.fraction * pending.size)))
            rotation_count = min(budget, int(math.ceil(self.rotation_fraction * budget)))
            # Longest time without normal/probe supervision first, index breaks ties.
            age_order = np.lexsort((pending, self.last_supervised[pending]))
            rotate = pending[age_order[:rotation_count]]
            plan[rotate] = True

            # Without geometric evidence, permit only the small rotating quota.
            if ready and budget > rotation_count:
                remainder = pending[~plan[pending] & valid[pending]]
                if remainder.size:
                    ff = interval_fluctuation(np.stack(list(self.history), axis=0))
                    g = geometry_gain(fg[ref], bg[ref], fg[remainder], bg[remainder])
                    f = ff[remainder]
                    good = np.isfinite(g) & np.isfinite(f)
                    remainder, g, f = remainder[good], g[good], f[good]
                    ranked_eligible = remainder.size
                    if remainder.size:
                        scores = (_zscore(g) + _zscore(f)) / 2.0
                        # Do not present constant scores as geometric evidence.
                        if np.ptp(scores) > 1e-12:
                            order = np.lexsort((remainder, -scores))
                            chosen = order[:budget - rotation_count]
                            plan[remainder[chosen]] = True
                            geometry_count = len(chosen)
                            mean_g, mean_ff = float(g[chosen].mean()), float(f[chosen].mean())

        self.plan = plan
        return dict(geometry_ready=int(ready), ratio=ratio, separation=sep,
                    anchor=int(self.anchor.sum()) if self.anchor is not None else 0,
                    reference=int(ref.sum()), geometry_valid=int(valid.sum()),
                    snapshots=len(self.history), pending=int(pending.size), budget=int(budget),
                    rotation=int(rotation_count), geometric=int(geometry_count),
                    planned=int(plan.sum()), ranked_eligible=int(ranked_eligible),
                    selected_gain=mean_g, selected_ff=mean_ff)


def compute_reselection_loss(selector, loss_audio, loss_visual, pred_audio,
                             threshold, temperature, sample_ids):
    """Return (AIP BCE, label, original-style normal boola, probe mask).

    The probe mask is separate: do not send it through audio CDL/KD/saliency.
    For probes skip AIP BCE rather than fabricating a positive pseudo-label.
    """
    import torch
    import torch.nn.functional as F

    if (loss_audio.ndim != 1 or loss_audio.shape != loss_visual.shape
            or loss_audio.shape != pred_audio.shape):
        raise ValueError("expected one audio/visual loss and AIP score per sample")
    if not math.isfinite(temperature) or temperature <= 0 or not 0 < threshold < 0.5:
        raise ValueError("invalid IMG threshold/temperature")
    idx = selector.indices(sample_ids)
    if len(idx) != loss_audio.numel():
        raise ValueError("sample IDs and losses do not align")
    with torch.no_grad():
        a, v = loss_audio.detach(), loss_visual.detach()
        av = torch.stack((a, v)).to(device="cpu", dtype=torch.float64).numpy()
        shift = selector.shifts(av[0], av[1])
        torch_shift = torch.as_tensor(shift, dtype=a.dtype, device=a.device)
        exp_v = torch.exp(v / temperature)
        denom = torch.exp(a / temperature) + exp_v
        raw = exp_v / denom
        raw = torch.where(torch.isfinite(raw) & torch.isfinite(denom) & (denom > 0),
                          raw, torch.sigmoid((v - a) / temperature))
        adjusted = torch.where(torch_shift != 0,
                               torch.sigmoid((v - a + torch_shift) / temperature), raw)
        boola = (adjusted > threshold).int()
        label = adjusted * boola
        label[label > 1.0 - threshold] = 1.0
        planned = torch.as_tensor(selector.plan[idx], dtype=torch.bool, device=a.device)
        trial = planned & (~boola.bool())
        observed = torch.stack((raw, adjusted, (raw > threshold).to(a.dtype),
                                boola.to(a.dtype), trial.to(a.dtype))).cpu().numpy()
        selector.record(idx, av[0], av[1], observed[0], observed[1], observed[2],
                        observed[3], observed[4], shift)
        label = label.to(dtype=pred_audio.dtype)
    if observed[4].any():
        keep = (~trial).to(pred_audio.dtype)
        ga = (F.binary_cross_entropy(pred_audio, label, reduction="none") * keep).sum() / keep.sum().clamp_min(1.0)
    else:
        ga = F.binary_cross_entropy(pred_audio, label)
    return ga, label, boola, trial


def exploration_loss(loss_audio, trial, weight):
    """Separate bounded audio CE term: weight cannot cancel in normalization."""
    return weight * (loss_audio * trial.to(loss_audio.dtype)).mean()


def collect_train_snapshot(model, data_loader, device, selector):
    """Deterministic eval of train queries, with weights fixed for one pass.

    The model's optional audio_probe path returns the actual query-conditioned
    audio features and its localization logits, bypassing AV fusion. Restore
    RNG states and train/eval mode so extra probes do not consume training RNG.
    """
    import torch
    from tqdm import tqdm
    from util.runner_utils import convert_length_to_mask

    n = len(selector.ids)
    seen = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    intervals = np.full((n, 2), np.nan, dtype=np.float64)
    fg, bg = None, None
    python_state, numpy_state = random.getstate(), np.random.get_state()
    was_training = model.training
    cuda_devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                    if device.type == "cuda" else [])
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            model.eval()
            for data in tqdm(data_loader, total=len(data_loader), desc="train geometry snapshot"):
                records, vf, lens, af, tf, tlens, words, chars, starts, ends = data
                idx = selector.indices([r["sample_id"] for r in records])
                if seen[idx].any():
                    raise ValueError("duplicate sample ID in train snapshot")
                vf, lens, af = vf.to(device), lens.to(device), af.to(device)
                starts, ends = starts.to(device), ends.to(device)
                mask = convert_length_to_mask(lens).to(device)
                if tf is None:
                    words, chars = words.to(device), chars.to(device)
                    qmask = (words != 0).float()
                    features, s_logits, e_logits = model(words, chars, vf, mask, af, qmask, 1., audio_probe=True)
                else:
                    tf, tlens = tf.to(device), tlens.to(device)
                    qmask = convert_length_to_mask(tlens).to(device)
                    features, s_logits, e_logits = model(vf, mask, af, tf, qmask, 1., audio_probe=True)
                if features.ndim != 3 or features.shape[:2] != mask.shape:
                    raise ValueError("audio feature and temporal mask shapes differ")
                pos = torch.arange(mask.shape[1], device=device).unsqueeze(0)
                inside = mask.bool() & (pos >= starts.unsqueeze(1)) & (pos <= ends.unsqueeze(1))
                outside = mask.bool() & (~inside)
                ok = ((starts >= 0) & (ends >= starts) & (ends < lens)
                      & inside.any(dim=1) & outside.any(dim=1))
                # Each query contributes one mean to each proxy class, avoiding
                # unequal contributions from foreground/background duration.
                fin = (features * inside.unsqueeze(-1).to(features.dtype)).sum(dim=1) / inside.sum(dim=1).clamp_min(1).unsqueeze(-1).to(features.dtype)
                fout = (features * outside.unsqueeze(-1).to(features.dtype)).sum(dim=1) / outside.sum(dim=1).clamp_min(1).unsqueeze(-1).to(features.dtype)
                si, ei = model.extract_index(s_logits, e_logits)
                decoded_ok = (si >= 0) & (ei >= si) & (ei < lens)
                decoded = torch.stack((si, ei), dim=1).to(device="cpu", dtype=torch.float64).numpy()
                decoded[~decoded_ok.cpu().numpy()] = np.nan
                if fg is None:
                    fg = np.zeros((n, features.shape[-1]), dtype=np.float64)
                    bg = np.zeros_like(fg)
                fg[idx] = fin.to(device="cpu", dtype=torch.float64).numpy()
                bg[idx] = fout.to(device="cpu", dtype=torch.float64).numpy()
                valid[idx] = ok.cpu().numpy()
                intervals[idx] = decoded
                seen[idx] = True
            if not seen.all() or fg is None:
                raise ValueError("train snapshot must cover every training sample exactly once")
    finally:
        model.train(was_training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return selector.refresh(fg, bg, valid, intervals)
