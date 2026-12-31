"""Controlled multi-granularity fusion interventions for IMG.

The factual tuple is index 0. The remaining 26 tuples jointly intervene on
local, event and global audio weights. Search is detached and uses one shared
set of modality endpoints. The oracle winner supervises learnable correction
heads. Simple mode omits the gain evaluator; historical modes are retained.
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


class CounterfactualCorrector(nn.Module):
    """Three independent, sample-conditioned residual predictors.

    The epoch radius bounds each continuous prediction to the same interval
    used by its three discrete counterfactual candidates. Zero residual means
    exactly the factual p0. Detached inputs keep pseudo-label supervision
    confined to these heads; the mixed feature path remains differentiable.
    """
    def __init__(self, dim):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.LayerNorm(dim),
                          nn.GELU(), nn.Linear(dim, 1))
            for _ in range(3)
        ])
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, components, p0, mask, delta):
        p = p0.detach().reshape(-1, 1)
        raw = []
        for head, (video, audio) in zip(self.heads, components):
            valid = mask.unsqueeze(-1).to(video.dtype)
            length = valid.sum(1).clamp_min(1)
            v = (video.detach() * valid).sum(1) / length
            a = (audio.detach() * valid).sum(1) / length
            raw.append(head(torch.cat((v, a, p.to(v.dtype)), dim=-1)))
        signed = torch.tanh(torch.cat(raw, dim=-1))
        return p + delta * (signed.clamp(min=0) * (1 - p)
                            + signed.clamp(max=0) * p)


def parameter_supervision(predicted, oracle, delta):
    """Fit the oracle tuple, normalized by radius so warm-up is not too weak."""
    scale = max(float(delta), 1e-6)
    error = (predicted.float() - oracle.detach().float()) / scale
    return F.smooth_l1_loss(error, torch.zeros_like(error))


def correction_mask(weights, p0):
    """Actual numerical intervention, not the oracle acceptance indicator."""
    return (weights.detach() - p0.detach().reshape(-1, 1)).abs().amax(dim=1) > 1e-6


def search_candidates(components, candidates, mask, decode, chunk_size, collect_summaries=True):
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
            for dest, val in ((starts, start), (ends, end), (scores, saliency)):
                dest.append(val.reshape(k, batch, -1).transpose(0, 1))
            if collect_summaries:
                valid = expanded_mask.unsqueeze(-1).to(fused.dtype)
                pooled = (fused * valid).sum(1) / valid.sum(1).clamp_min(1)
                summaries.append(pooled.reshape(k, batch, -1).transpose(0, 1))
    return (*[torch.cat(parts, dim=1) for parts in (starts, ends, scores)],
            torch.cat(summaries, dim=1) if collect_summaries else None)


class CounterfactualMixin:
    """Shared implementation for IMGNet and IMGNet4VLM."""
    def _init_counterfactual(self, configs):
        self.cf_evaluator = None
        self.cf_corrector = None
        if getattr(configs, "enable_cf", False):
            # Models are constructed on CPU before .to(device). Preserve the
            # baseline RNG stream so enabled-but-inactive warm-up is identical.
            mode = getattr(configs, "cf_mode", "simple")
            with torch.random.fork_rng(devices=[]):
                if mode == "simple":
                    # Keep the actual checkpoint radius without an evaluator.
                    self.register_buffer("cf_active_delta", torch.tensor(0.0))
                else:
                    self.cf_evaluator = CounterfactualEvaluator(configs.dim)
                if mode in ("simple", "learned"):
                    self.cf_corrector = CounterfactualCorrector(configs.dim)

    def set_cf_delta(self, delta):
        if not 0.0 <= delta <= 1.0:
            raise ValueError("cf delta must be in [0,1]")
        if hasattr(self, "cf_active_delta"):
            self.cf_active_delta.fill_(delta)
        elif self.cf_evaluator is not None:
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
        simple = hasattr(self, "cf_active_delta")
        delta = (float(self.cf_active_delta.item()) if simple else
                 float(self.cf_evaluator.active_delta.item()) if self.cf_evaluator is not None else 0.0)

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
        learned = self.cf_corrector is not None
        inference = getattr(self.configs, "cf_inference", "auto")
        if inference == "auto":
            inference = "learned" if learned else "search"

        # Default inference uses the trained correction heads directly. No
        # targets, oracle selection, candidate search or extra prediction head.
        if cf_labels is None and inference == "learned":
            if not learned:
                raise ValueError("learned CF inference requires a learned-mode checkpoint")
            selected = self.cf_corrector(components, p0, mask, delta)
            _, start, end, score = self._decode_av(*mix_modalities(components, selected), mask)
            return (start, end, score), {
                "p0": p0.detach().reshape(-1), "selected_p": selected.detach(),
                "index": None, "predicted_gain": None, "delta": delta,
                "changed": correction_mask(selected, p0), "method": "learned",
            }

        if cf_labels is None and simple:
            raise ValueError("simple CF checkpoints have no evaluator for search inference")
        candidates = candidate_weights(p0, delta)
        with deterministic_modules(self.down_sample, self.predictor_av):
            starts, ends, scores, summaries = search_candidates(
                components, candidates.detach(), mask, self._decode_av,
                getattr(self.configs, "cf_chunk_size", 3),
                collect_summaries=not simple)

        predicted = None if simple else self.cf_evaluator(summaries, candidates)
        if cf_labels is None:
            # Optional legacy exact-search inference; no ground truth.
            index = select_candidate(
                predicted.detach(), candidates.detach(), getattr(self.configs, "cf_margin", 0.0),
                getattr(self.configs, "cf_l1", 0.0))
            selected = gather_candidate(candidates, index)
            info = {
                "p0": p0.detach().reshape(-1), "selected_p": selected.detach(),
                "index": index.detach(), "predicted_gain": gather_candidate(predicted.detach(), index),
                "delta": delta, "changed": correction_mask(selected, p0), "method": "search",
            }
            return tuple(gather_candidate(x, index) for x in (starts, ends, scores)), info

        # The oracle target is recomputed from all 27 candidates each training
        # batch. Neither its CE nor its discrete index carries gradients.
        with torch.no_grad():
            risks = candidate_risks(starts, ends, cf_labels)
            targets = risks[:, :1] - risks
            if simple:
                # Strict positive gain; no extra margin/penalty hyperparameters.
                index = select_candidate(targets, candidates.detach())
            else:
                index = select_candidate(
                    targets, candidates.detach(), getattr(self.configs, "cf_margin", 0.0),
                    getattr(self.configs, "cf_l1", 0.0))
        oracle = gather_candidate(candidates, index)
        accepted = index.ne(0)
        # Original factual objectives retain their original training-mode dropout.
        _, fs, fe, fa = self._decode_av(
            *mix_modalities(components, candidates[:, 0]), mask)

        if learned:
            # The acquired oracle is a teacher, NOT the training prediction
            # of the learnable three-head corrector. Recompute with gradients
            # from the actual learned p so localization also trains the heads.
            selected = self.cf_corrector(components, p0, mask, delta)
            param_loss = parameter_supervision(selected, oracle, delta)
            param_mae = (selected.detach() - oracle.detach()).abs().mean()
            with deterministic_modules(self.down_sample, self.predictor_av):
                _, rs, re, ra = self._decode_av(*mix_modalities(components, selected), mask)
            refine = candidate_risks(rs.unsqueeze(1), re.unsqueeze(1), cf_labels).squeeze(1)
            # Match the historical refined-CE weighting: only samples whose
            # oracle found a useful intervention contribute the extra CE.
            refine_loss = (refine * accepted).sum() / accepted.sum().clamp_min(1)
            result = (rs, re, ra)
            applied_index = None
            gain = None  # continuous student p is not one of the 27 candidates
        else:
            # Legacy ablation: hard selected oracle tuple is used with
            # gradients through candidate p0 and endpoints, no corrector.
            selected = oracle
            param_loss = fs.new_zeros(())
            param_mae = fs.new_zeros(())
            if accepted.any():
                with deterministic_modules(self.down_sample, self.predictor_av):
                    _, rs, re, ra = self._decode_av(*mix_modalities(components, selected), mask)
                refine = candidate_risks(rs.unsqueeze(1), re.unsqueeze(1), cf_labels).squeeze(1)
                refine_loss = (refine * accepted).sum() / accepted.sum().clamp_min(1)
                result = tuple(torch.where(accepted[:, None], r, f)
                               for r, f in zip((rs, re, ra), (fs, fe, fa)))
            else:
                refine_loss = fs.new_zeros(())
                result = (fs, fe, fa)
            applied_index = index.detach()
            gain = gather_candidate(predicted.detach(), index)

        info = {
            "p0": p0.detach().reshape(-1), "selected_p": selected.detach(),
            "index": applied_index, "predicted_gain": gain, "delta": delta,
            "changed": correction_mask(selected, p0),
            "method": "learned" if learned else "search",
            "factual_av": (fs, fe, fa),
            "evaluator_loss": (fs.new_zeros(()) if simple else
                               F.smooth_l1_loss(predicted[:, 1:].float(), targets[:, 1:])),
            "refine_loss": refine_loss,
            "parameter_loss": param_loss,
            "parameter_mae": param_mae,
            "oracle_index": index.detach(),
            "oracle_p": oracle.detach(),
            "oracle_gain": gather_candidate(targets, index),
        }
        return result, info
