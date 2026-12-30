"""Controlled multi-granularity fusion interventions for IMG.

The factual tuple is index 0. The remaining 26 tuples jointly intervene on
local, event and global audio weights. Search is detached and uses one shared
set of modality endpoints; only the selected training path retains a graph.
"""
from contextlib import contextmanager
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


DIRECTIONS = ((0, 0, 0),) + tuple(
    d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0)
)


def candidate_weights(p0, delta):
    """[B,1,1] (or [B]) -> [B,27,3], order local/event/global."""
    if not 0.0 <= delta <= 1.0:
        raise ValueError("cf delta must be in [0,1]")
    p = p0.reshape(-1, 1)
    direction = p.new_tensor(DIRECTIONS).unsqueeze(0)
    p = p.unsqueeze(-1)
    return p + delta * (direction.clamp(min=0) * (1 - p)
                        + direction.clamp(max=0) * p)


def select_candidate(gains, candidates, margin=0.0, l1=0.0):
    """Select the best joint intervention per sample; factual wins ties.

    Gains are relative to the factual candidate. No target is used here.
    Optional L1 penalty favors smaller interventions (default zero).
    """
    distance = (candidates - candidates[:, :1]).abs().sum(-1)
    utility = gains - l1 * distance
    # Exactly equivalent factual candidates (e.g. saturated p0) are not interventions.
    utility = utility.masked_fill(distance == 0, -float("inf"))
    # Index zero is the factual fallback, irrespective of score drift.
    utility = torch.cat((torch.zeros_like(utility[:, :1]), utility[:, 1:]), dim=1)
    value, index = utility.max(dim=1)
    return torch.where(value > margin, index, torch.zeros_like(index))


def candidate_risks(start, end, labels):
    """Unreduced IMG start/end CE for every sample and candidate [B,K]."""
    batch, count, length = start.shape
    s, e = labels
    s = s.reshape(batch, 1).expand(batch, count).reshape(-1)
    e = e.reshape(batch, 1).expand(batch, count).reshape(-1)
    return (F.cross_entropy(start.reshape(-1, length).float(), s, reduction="none")
            + F.cross_entropy(end.reshape(-1, length).float(), e, reduction="none")
            ).reshape(batch, count)


@contextmanager
def deterministic_modules(*modules):
    """Disable downstream dropout for matched comparisons; restore exact modes."""
    # Only explicit Dropout is stochastic in IMG's downstream decoder.
    # Do NOT put the GRUs into eval mode: cuDNN GRU backward requires the
    # training-mode forward. Their configured internal dropout is zero.
    children = {child for module in modules for child in module.modules()}
    for child in children:
        if isinstance(child, (nn.RNN, nn.GRU, nn.LSTM)) and child.training and child.dropout:
            raise RuntimeError("counterfactual decode requires zero recurrent dropout")
    dropout_types = (nn.Dropout, nn.Dropout2d, nn.Dropout3d,
                     nn.AlphaDropout, nn.FeatureAlphaDropout)
    if hasattr(nn, "Dropout1d"):
        dropout_types += (nn.Dropout1d,)
    modes = {child: child.training for child in children if isinstance(child, dropout_types)}
    try:
        for child in modes:
            child.training = False
        yield
    finally:
        for child, mode in modes.items():
            child.training = mode


def mix_modalities(components, weights):
    """Normalized video/audio endpoints [B,T,D]; weights [B,3]."""
    return tuple((1 - weights[:, j, None, None]) * video
                 + weights[:, j, None, None] * audio
                 for j, (video, audio) in enumerate(components))


def gather_candidate(values, index):
    return values[torch.arange(index.shape[0], device=index.device), index]


class CounterfactualEvaluator(nn.Module):
    """Learn relative localization gains from candidate features, never labels."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim + 4, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, 1, bias=False),
        )
        # Start with zero predicted gain: inference defaults to the factual tuple.
        nn.init.zeros_(self.net[-1].weight)
        # Persist the *actual* search radius in each checkpoint.
        self.register_buffer("active_delta", torch.tensor(0.0))

    def forward(self, summary, candidates):
        # Detach the evaluator inputs: gain supervision does not alter the
        # encoder or PPModule through the scoring network.
        summary, candidates = summary.detach(), candidates.detach()
        fact = summary[:, :1].expand_as(summary)
        p0 = candidates[:, :1, :1].expand(-1, candidates.size(1), -1)
        features = torch.cat((summary, fact, candidates, p0), dim=-1)
        score = self.net(features).squeeze(-1)
        return score - score[:, :1]


def search_candidates(components, candidates, mask, decode, chunk_size):
    """Search all candidates without retaining 27 backpropagation graphs.

    decode(f1, f2, f3, mask) returns (fused, start, end, saliency).
    The candidate axis is batched in chunks of size chunk_size.
    """
    if chunk_size < 1:
        raise ValueError("cf chunk size must be positive")
    batch, count, _ = candidates.shape
    starts, ends, scores, summaries = [], [], [], []
    # Flatten candidate-major (K,B) consistently; each sample retains its mask.
    with torch.no_grad():
        for first in range(0, count, chunk_size):
            weights = candidates[:, first:first + chunk_size].transpose(0, 1)
            k = weights.size(0)
            flat = weights.reshape(k * batch, 3)
            expanded = tuple(
                tuple(x.unsqueeze(0).expand(k, *x.shape).reshape(k * batch, *x.shape[1:])
                      for x in pair)
                for pair in components
            )
            expanded_mask = mask.unsqueeze(0).expand(k, *mask.shape).reshape(k * batch, -1)
            fused, start, end, saliency = decode(*mix_modalities(expanded, flat), expanded_mask)
            valid = expanded_mask.unsqueeze(-1).to(fused.dtype)
            pooled = (fused * valid).sum(1) / valid.sum(1).clamp_min(1)
            for dest, val in ((starts, start), (ends, end),
                              (scores, saliency), (summaries, pooled)):
                dest.append(val.reshape(k, batch, -1).transpose(0, 1))
    return tuple(torch.cat(parts, dim=1) for parts in (starts, ends, scores, summaries))


class CounterfactualMixin:
    """Shared implementation for IMGNet and IMGNet4VLM."""
    def _init_counterfactual(self, configs):
        self.cf_evaluator = None
        if getattr(configs, "enable_cf", False):
            # Models are constructed on CPU before .to(device). Preserve the
            # baseline RNG stream so enabled-but-inactive warm-up is identical.
            with torch.random.fork_rng(devices=[]):
                self.cf_evaluator = CounterfactualEvaluator(configs.dim)

    def set_cf_delta(self, delta):
        if not 0.0 <= delta <= 1.0:
            raise ValueError("cf delta must be in [0,1]")
        if self.cf_evaluator is not None:
            self.cf_evaluator.active_delta.fill_(delta)

    def _decode_av(self, f1, f2, f3, mask):
        fused = self.down_sample(f1, f2, f3, mask)
        saliency = self.saliency_proj_av(fused).squeeze(-1)
        start, end = self.predictor_av(fused, mask=mask)
        return fused, start, end, saliency

    def _forward_av(self, vt, at, p0, mask, cf_labels=None):
        if cf_labels is not None and not self.training:
            raise ValueError("counterfactual ground truth is training-only")
        modules = (self.local_audio_fusion, self.event_audio_fusion, self.global_audio_fusion)
        delta = (float(self.cf_evaluator.active_delta.item())
                 if self.cf_evaluator is not None else 0.0)

        # Disabled / warm-up path is the original IMG forward, including dropout.
        if delta == 0.0:
            _, start, end, score = self._decode_av(
                *(module(vt, at, p0, mask) for module in modules), mask)
            return (start, end, score), None

        if self.training and cf_labels is None:
            raise ValueError("active counterfactual training requires start/end labels")

        # Compute each stochastic transform (including SlotAttention) exactly
        # once. LayerNorm outputs are shared by all search and train paths.
        components = tuple(
            module.fusion.normalized_modalities(*module.modalities(vt, at, mask))
            for module in modules
        )
        candidates = candidate_weights(p0, delta)
        with deterministic_modules(self.down_sample, self.predictor_av):
            starts, ends, scores, summaries = search_candidates(
                components, candidates.detach(), mask, self._decode_av,
                getattr(self.configs, "cf_chunk_size", 3))

        predicted = self.cf_evaluator(summaries, candidates)
        targets = None
        if cf_labels is not None:
            with torch.no_grad():
                risks = candidate_risks(starts, ends, cf_labels)
                targets = risks[:, :1] - risks
            gains = targets
        else:
            gains = predicted.detach()

        index = select_candidate(
            gains, candidates.detach(), getattr(self.configs, "cf_margin", 0.0),
            getattr(self.configs, "cf_l1", 0.0))
        selected = gather_candidate(candidates, index)
        info = {
            "p0": p0.detach().reshape(-1),
            "selected_p": selected.detach(),
            "index": index.detach(),
            "predicted_gain": gather_candidate(predicted.detach(), index),
            "delta": delta,
        }
        if cf_labels is None:
            # Reuse the exact winning predictions; no ground truth or oracle.
            return tuple(gather_candidate(x, index) for x in (starts, ends, scores)), info

        # Keep the original factual objective with training-mode dropout.
        _, fs, fe, fa = self._decode_av(
            *mix_modalities(components, candidates[:, 0]), mask)
        # Exactly one selected tuple is decoded with gradients and the same
        # deterministic downstream setting as the search. No gradient through
        # the hard argmax; gradients do flow through the selected p and endpoints.
        changed = index.ne(0)
        if changed.any():
            with deterministic_modules(self.down_sample, self.predictor_av):
                _, rs, re, ra = self._decode_av(*mix_modalities(components, selected), mask)
            refine = candidate_risks(rs.unsqueeze(1), re.unsqueeze(1), cf_labels).squeeze(1)
            refine_loss = (refine * changed).sum() / changed.sum().clamp_min(1)
            result = tuple(torch.where(changed[:, None], r, f)
                           for r, f in zip((rs, re, ra), (fs, fe, fa)))
        else:
            refine_loss = fs.new_zeros(())
            result = (fs, fe, fa)

        info.update(
            factual_av=(fs, fe, fa),
            evaluator_loss=F.smooth_l1_loss(predicted[:, 1:].float(), targets[:, 1:]),
            refine_loss=refine_loss,
            oracle_gain=gather_candidate(targets, index),
        )
        return result, info
