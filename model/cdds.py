"""Moment-aware adaptation of CDDS (arXiv:2603.05566) for IMG.

The existing IMG encoders are reused. Distribution sampling is a training-only
regularizer; the localization path uses the semantic heads and optional private
residuals without ground-truth labels.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .cdds_unet import ComponentDecoder, TokenEncoder, split_tokens, vit_block


def _masked_tokens(x, mask):
    return x[mask.bool()].float()


def _stats(tokens, eps=1e-4):
    """Gaussian moment approximation for channel-wise KL; no padding."""
    mean = tokens.mean(dim=0)
    var = (tokens - mean).square().mean(dim=0).clamp_min(eps)
    return mean, var


def _channel_kl(source, target):
    mu_s, var_s = _stats(source)
    mu_t, var_t = _stats(target)
    return (0.5 * (
        (var_t[None, :] / var_s[:, None]).log()
        + (var_s[:, None] + (mu_s[:, None] - mu_t[None, :]).square())
        / var_t[None, :] - 1.0
    )).clamp_min(0.0)


def _masked_reconstruction(prediction, target, mask):
    valid = mask.bool()
    if not valid.any():
        return prediction.sum() * 0.0
    return F.mse_loss(prediction[valid].float(), target[valid].detach().float())


def _separation(semantic, private, mask):
    valid = mask.bool()
    if not valid.any():
        return semantic.sum() * 0.0
    return F.cosine_similarity(
        semantic[valid].float(), private[valid].float(), dim=-1, eps=1e-6
    ).square().mean()


def _within_modal_consistency(private, mask):
    """Non-negative KL to the per-example mean private distribution.

    This is the VMR adaptation of CDDS's within-modality consistency intent:
    a weak regularizer, not an equality constraint on temporal private vectors.
    """
    valid = mask.bool()
    if not valid.any():
        return private.sum() * 0.0
    log_p = F.log_softmax(private.float(), dim=-1)
    p = log_p.exp()
    weight = valid.unsqueeze(-1).float()
    mean_p = (p * weight).sum(dim=1, keepdim=True) / weight.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    kl = (p * (log_p - mean_p.clamp_min(1e-8).log())).sum(dim=-1)
    return kl[valid].clamp_min(0.0).mean()


def _text_modal_consistency(tv, ta, mask):
    """Symmetric per-channel Gaussian KL in the shared text-private space."""
    tv, ta = _masked_tokens(tv, mask), _masked_tokens(ta, mask)
    if tv.shape[0] < 2:
        return (tv.sum() + ta.sum()) * 0.0
    mu_v, var_v = _stats(tv)
    mu_a, var_a = _stats(ta)
    delta = (mu_v - mu_a).square()
    # The log-ratio terms cancel in symmetric KL.
    return (0.25 * (
        (var_v + delta) / var_a + (var_a + delta) / var_v - 2.0
    )).clamp_min(0.0).mean()


def _decoder(dim):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, 2 * dim),
        nn.GELU(),
        nn.Linear(2 * dim, dim),
    )


def _position_nce(source, mapped, anchors, candidates, temperature):
    """One positive per row, plus eligible keys from the same example only."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    anchors, candidates = anchors.bool(), candidates.bool()
    # Always retain the diagonal, even in unused rows, to avoid all -inf.
    diagonal = torch.eye(source.size(1), device=source.device, dtype=torch.bool)
    allowed = candidates[:, None, :] | diagonal
    valid = anchors & (allowed.sum(-1) > 1)
    keys = source.float().masked_fill(~(anchors | candidates).unsqueeze(-1), 0.)
    queries = mapped.float().masked_fill(~anchors.unsqueeze(-1), 0.)
    logits = torch.bmm(F.normalize(queries, dim=-1, eps=1e-6),
                       F.normalize(keys, dim=-1, eps=1e-6).transpose(1, 2))
    logits = (logits.float() / temperature).masked_fill(~allowed, -torch.inf)
    loss = -F.log_softmax(logits, dim=-1).diagonal(dim1=1, dim2=2)
    return loss.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def temporal_nce(source, mapped, foreground, background, temperature):
    """Contrast mapped GT clips with their originals and same-video background.

    Inputs: source/mapped [B,T,D], foreground/background [B,T]. Other GT
    positions never compete. An anchor without any negatives is skipped.
    """
    return _position_nce(source, mapped, foreground,
                         background.bool() & ~foreground.bool(), temperature)


def background_mask(valid, foreground, margin, exclude_mask=None):
    """Ignore a buffer on both sides of GT and any additional known positives."""
    blocked = foreground.bool()
    if exclude_mask is not None:
        if exclude_mask.shape != valid.shape:
            raise ValueError("exclude_mask must have shape [batch, time]")
        blocked = blocked | exclude_mask.bool()
    if margin and valid.size(1):
        gap = min(margin, valid.size(1))
        blocked = F.max_pool1d(blocked[:, None].float(), 2 * gap + 1,
                               stride=1, padding=gap).squeeze(1).bool()
    return valid.bool() & ~blocked


class DistributionSampler(nn.Module):
    """CDDS channel association + empirical equal-percentile sampling.

    Gaussian moments approximate KL for channel matching. The sampling itself
    uses empirical quantiles, retaining each source token's rank and position.
    A learnable mean+std threshold is softened for gradient flow; top-k caps
    memory and guarantees at least one candidate per source channel.
    """
    def __init__(self, dim, topk=8, temperature=0.1, max_contrast_tokens=256):
        super().__init__()
        if topk < 1 or not math.isfinite(temperature) or temperature <= 0 or max_contrast_tokens < 2:
            raise ValueError("CDDS topk/temperature/contrast token limit invalid")
        self.topk = min(topk, dim)
        self.temperature = temperature
        self.max_contrast_tokens = max_contrast_tokens
        self.threshold_scale = nn.Parameter(torch.zeros(2, dim))

    def _channel_weights(self, source, target, direction):
        # [D, D] directed similarity; apply the threshold on the same scale.
        kl = _channel_kl(source, target)
        similarity = torch.exp(-kl.clamp(max=50.0))
        threshold = similarity.mean(dim=1, keepdim=True) + (
            F.softplus(self.threshold_scale[direction]).unsqueeze(1)
            * similarity.std(dim=1, unbiased=False, keepdim=True)
        )
        # Top-k selection is discrete, but the selected weights/gate are
        # differentiable. Log-weights avoid all-zero rows for distant domains.
        _, channels = (-kl).topk(self.topk, dim=1)
        selected_kl = kl.gather(1, channels)
        selected_sim = similarity.gather(1, channels)
        log_gate = F.logsigmoid((selected_sim - threshold) / 0.1)
        weights = F.softmax(-selected_kl + log_gate, dim=1)
        return channels, weights

    def _map(self, source, target, direction):
        """Legacy mapping: a single CDF for the flattened batch."""
        channels, weights = self._channel_weights(source, target, direction)

        # CDF ranks are non-parametric (no gradients through the discrete rank).
        # Midranks give identical probabilities to tied source values.
        src = source.detach().transpose(0, 1).contiguous()
        sorted_src = src.sort(dim=1).values.contiguous()
        left = torch.searchsorted(sorted_src, src, right=False)
        right = torch.searchsorted(sorted_src, src, right=True)
        quantile = ((left + right).float() / (2.0 * source.shape[0])).transpose(0, 1)
        sorted_target = target.sort(dim=0).values
        position = (quantile * target.shape[0] - 0.5).clamp(0, target.shape[0] - 1)
        lo = position.floor().long()
        hi = (lo + 1).clamp(max=target.shape[0] - 1)
        fraction = (position - lo.float()).unsqueeze(-1)
        # [N_source, D, K], not [N_source, D, D].
        lower = sorted_target[lo.unsqueeze(-1), channels.unsqueeze(0)]
        upper = sorted_target[hi.unsqueeze(-1), channels.unsqueeze(0)]
        sampled = lower + fraction * (upper - lower)
        return (sampled * weights.unsqueeze(0)).sum(dim=-1)

    def _paired_map(self, source, target, source_mask, target_mask, direction):
        """Estimate channel weights on the batch, but transport within each pair.

        For a valid token, the CDF and inverse CDF use *its own* GT/query.
        Padded entries sort after valid values and cannot be sampled. The
        caller removes rows missing either modality from both masks.
        """
        channels, weights = self._channel_weights(
            source[source_mask], target[target_mask], direction)
        values = source.detach().masked_fill(~source_mask[..., None], torch.inf)
        values = values.transpose(1, 2).contiguous()
        ordered = values.sort(dim=-1).values.contiguous()
        left = torch.searchsorted(ordered, values, right=False)
        right = torch.searchsorted(ordered, values, right=True)
        # Compact before the [number of valid tokens, D, K] gather.
        row = source_mask.nonzero(as_tuple=True)[0]
        n = source_mask.sum(1)[row, None]
        m = target_mask.sum(1)[row, None]
        quantile = (left + right).transpose(1, 2)[source_mask].float() / (2. * n)
        pos = torch.minimum((quantile * m - .5).clamp_min(0.), m - 1)
        lo = pos.floor().long()
        hi = torch.minimum(lo + 1, m - 1)
        ordered_target = target.masked_fill(~target_mask[..., None], torch.inf).sort(1).values
        lower = ordered_target[row[:, None, None], lo[..., None], channels]
        upper = ordered_target[row[:, None, None], hi[..., None], channels]
        sampled = lower + (pos - lo.float())[..., None] * (upper - lower)
        mapped = torch.zeros_like(source)
        mapped[source_mask] = (sampled * weights).sum(-1)
        return mapped

    def temporal(self, source, target, foreground, target_mask, background):
        """Return temporal and word losses plus packed tokens for reconstruction."""
        source, target = source.float(), target.float()
        foreground, target_mask = foreground.bool(), target_mask.bool()
        paired = foreground.any(1, keepdim=True) & target_mask.any(1, keepdim=True)
        foreground = foreground & paired
        target_mask = target_mask & paired
        if not paired.any():
            zero = source[foreground].sum() + target[target_mask].sum()
            return zero, zero, None, None
        s_x = self._paired_map(source, target, foreground, target_mask, 0)
        t_x = self._paired_map(target, source, target_mask, foreground, 1)
        time = temporal_nce(source, s_x, foreground, background & paired, self.temperature)
        # Words have no temporal background. The other valid positions of
        # the same query provide the reverse direction's token negatives.
        # A singleton GT has a constant inverse CDF. Every word would have
        # exactly the same query vector and contradictory positive labels.
        word_anchors = target_mask & (foreground.sum(1, keepdim=True) > 1)
        word = _position_nce(target, t_x, word_anchors, target_mask, self.temperature)
        return time, word, s_x[foreground], t_x[target_mask]

    def _contrastive(self, source, mapped, sample_ids):
        # Retain an explicit positive term even if the batch has a single
        # active example. Exclude same-example negatives (adjacent clips and
        # related words are often false negatives in moment retrieval).
        source = F.normalize(source, dim=-1, eps=1e-6)
        mapped = F.normalize(mapped, dim=-1, eps=1e-6)
        positive = (1.0 - (source * mapped).sum(dim=-1)).mean()
        n = source.shape[0]
        if n > self.max_contrast_tokens:
            ids = torch.linspace(0, n - 1, self.max_contrast_tokens,
                                 device=source.device).long()
            source, mapped, sample_ids = source[ids], mapped[ids], sample_ids[ids]
        n = source.shape[0]
        labels = torch.arange(n, device=source.device)
        logits = mapped @ source.transpose(0, 1) / self.temperature
        same_example = sample_ids[:, None] == sample_ids[None, :]
        same_example.fill_diagonal_(False)
        logits = logits.masked_fill(same_example, -1e4)
        return positive + F.cross_entropy(logits, labels)

    def forward(self, source, target, source_mask, target_mask):
        source_mask, target_mask = source_mask.bool(), target_mask.bool()
        s = _masked_tokens(source, source_mask)
        t = _masked_tokens(target, target_mask)
        if s.shape[0] < 2 or t.shape[0] < 2:
            return (s.sum() + t.sum()) * 0.0, None, None
        source_ids = source_mask.nonzero(as_tuple=False)[:, 0]
        target_ids = target_mask.nonzero(as_tuple=False)[:, 0]
        s_x = self._map(s, t, direction=0)
        t_x = self._map(t, s, direction=1)
        loss = 0.5 * (self._contrastive(s, s_x, source_ids)
                      + self._contrastive(t, t_x, target_ids))
        return loss, s_x, t_x


class MomentCDDS(nn.Module):
    """Dual-path decoupling in front of the existing IMG interaction and losses."""
    def __init__(self, configs):
        super().__init__()
        dim = configs.dim
        self.arch = getattr(configs, "cdds_arch", "unet")
        if self.arch not in ("unet", "mlp"):
            raise ValueError("cdds_arch must be unet or mlp")
        self.noise_std = getattr(configs, "cdds_noise_std", 0.05)
        self.noise_samples = getattr(configs, "cdds_noise_samples", 2)
        if (not math.isfinite(self.noise_std) or self.noise_std < 0
                or not isinstance(self.noise_samples, int) or self.noise_samples < 1):
            raise ValueError("CDDS requires finite noise std >= 0 and integer samples >= 1")
        self.use_moment_mask = getattr(configs, "cdds_moment_mask", True)
        self.use_audio_weight = getattr(configs, "cdds_audio_weight", True)
        self.use_recovery = getattr(configs, "cdds_recovery", True)
        self.contrast = getattr(configs, "cdds_contrast", None) or (
            "temporal" if self.arch == "unet" and self.use_moment_mask else "legacy")
        self.bg_margin = getattr(configs, "cdds_bg_margin", 1)
        if self.contrast not in ("temporal", "legacy"):
            raise ValueError("cdds_contrast must be temporal or legacy")
        if self.contrast == "temporal" and not self.use_moment_mask:
            raise ValueError("temporal contrast requires the GT moment mask")
        if not isinstance(self.bg_margin, int) or self.bg_margin < 0:
            raise ValueError("cdds_bg_margin must be a nonnegative integer")
        keys = ("v", "a", "tv", "ta")
        # V/Query-V and A/Query-A share semantic parameters within each pair,
        # but the VT and AT semantic spaces must remain independent.
        # Preserve the original independent heads for ablation/checkpoints.
        self.semantic_sharing = getattr(configs, "cdds_semantic_sharing", "pairwise")
        if self.semantic_sharing not in ("pairwise", "independent"):
            raise ValueError("cdds_semantic_sharing must be pairwise or independent")
        semantic_keys = ("vt", "at") if self.semantic_sharing == "pairwise" else keys
        if self.arch == "unet":
            depth = getattr(configs, "cdds_depth", 2)
            heads = getattr(configs, "num_heads", 8)
            dropout = getattr(configs, "drop_rate", 0.0)
            if depth < 1 or heads < 1 or dim % heads:
                raise ValueError("CDDS requires depth >= 1 and num_heads dividing dim")
            # Each stream gets its own E. Within a stream, D^s and D^m
            # consume ONE encoding; E_n is shared across streams (Fig. 2).
            self.encoders = nn.ModuleDict({
                key: TokenEncoder(dim, heads, dropout, depth) for key in keys
            })
            self.noise_encoder = vit_block(dim, heads, dropout)

            def make_decoder():
                return ComponentDecoder(dim, heads, dropout, depth)
        else:
            # Exact parameter names and shapes of the original IMG-CDDS heads.
            def make_decoder():
                return _decoder(dim)

        self.semantic = nn.ModuleDict({key: make_decoder() for key in semantic_keys})
        # Query V and Query A deliberately share a modality decoder.
        self.private = nn.ModuleDict({key: make_decoder() for key in ("v", "a", "t")})
        self.reconstruct = nn.ModuleDict({
            key: nn.Linear(2 * dim, dim) for key in keys
        })
        self.recovery_gates = nn.ModuleDict({
            key: nn.Linear(2 * dim, dim) for key in ("v", "a")
        }) if self.use_recovery else nn.ModuleDict()
        sampler_args = dict(
            topk=getattr(configs, "cdds_topk", 8),
            temperature=getattr(configs, "cdds_temperature", 0.1),
        )
        self.vt_sampler = DistributionSampler(dim, **sampler_args)
        self.at_sampler = DistributionSampler(dim, **sampler_args)

    def _split(self, x, mask, key):
        semantic_key = key
        if self.semantic_sharing == "pairwise":
            semantic_key = "vt" if key in ("v", "tv") else "at"
        private_key = "t" if key in ("tv", "ta") else key
        if self.arch == "unet":
            s, m = split_tokens(
                x, mask, self.encoders[key], self.noise_encoder,
                self.semantic[semantic_key], self.private[private_key],
                self.noise_std if self.training else 0., self.noise_samples,
            )
            # Keep the pre-E embedding as the detached reconstruction target.
            return x.detach(), s, m

        valid = mask.bool().unsqueeze(-1)
        x_valid = x.masked_fill(~valid, 0.0)
        n = self.noise_samples if self.training and self.noise_std > 0 else 1
        semantic, private = [], []
        for _ in range(n):
            h = x_valid
            if self.training and self.noise_std > 0:
                h = (h + torch.randn_like(h) * self.noise_std).masked_fill(~valid, 0.0)
            semantic.append(self.semantic[semantic_key](h))
            private.append(self.private[private_key](h))
        s = torch.stack(semantic).mean(dim=0).masked_fill(~valid, 0.0)
        m = torch.stack(private).mean(dim=0).masked_fill(~valid, 0.0)
        return x.detach(), s, m

    def forward(self, video, audio, tv, ta, va_mask, q_mask):
        return {
            "v": self._split(video, va_mask, "v"),
            "a": self._split(audio, va_mask, "a"),
            "tv": self._split(tv, q_mask, "tv"),
            "ta": self._split(ta, q_mask, "ta"),
        }

    def recover(self, interaction, private, key, mask):
        if self.use_recovery:
            gate = torch.sigmoid(
                self.recovery_gates[key](torch.cat((interaction, private), dim=-1)) - 2.0
            )
            interaction = interaction + gate * private
        return interaction.masked_fill(~mask.bool().unsqueeze(-1), 0.0)

    def _sample_reconstruction(self, branches, key, x_semantic, mask):
        original, _, private = branches[key]
        if x_semantic is None:
            return private.sum() * 0.0
        valid = mask.bool()
        x_semantic = x_semantic.to(private.dtype)
        reconstructed = self.reconstruct[key](
            torch.cat((x_semantic, private[valid]), dim=-1)
        )
        return F.mse_loss(reconstructed.float(), original[valid].float())

    def compute_losses(self, branches, va_mask, q_mask, start_labels=None, end_labels=None,
                       audio_relevant=None, sample_alignment=None, exclude_mask=None):
        """Labels are required only when training the semantic alignment objective."""
        if sample_alignment is None:
            sample_alignment = start_labels is not None or self.arch == "mlp"
        va_mask, q_mask = va_mask.bool(), q_mask.bool()
        masks = {"v": va_mask, "a": va_mask, "tv": q_mask, "ta": q_mask}
        reconstruction, separation, within_modal = [], [], []
        for key, (original, semantic, private) in branches.items():
            reconstructed = self.reconstruct[key](torch.cat((semantic, private), dim=-1))
            reconstruction.append(_masked_reconstruction(reconstructed, original, masks[key]))
            separation.append(_separation(semantic, private, masks[key]))
            within_modal.append(_within_modal_consistency(private, masks[key]))

        zero = branches["v"][1].sum() * 0.0
        vt, at, x_rec_vt, x_rec_at = zero, zero, zero, zero
        diagnostics = {}
        audio_fraction = zero.detach()
        if audio_relevant is not None:
            active = audio_relevant.detach().reshape(-1).bool()
            if not self.use_audio_weight:
                active = torch.ones_like(active)
            audio_fraction = active.float().mean()
        if sample_alignment:
            if start_labels is None or end_labels is None or audio_relevant is None:
                raise ValueError("Sampling requires start_labels, end_labels and audio_relevant")
            frames = torch.arange(va_mask.shape[1], device=va_mask.device)[None, :]
            starts = start_labels.reshape(-1, 1)
            ends = end_labels.reshape(-1, 1)
            moment = va_mask & (frames >= starts) & (frames <= ends)
            if self.contrast == "temporal":
                # Invalid or partially padded labels cannot form a positive pair.
                valid_gt = ((starts >= 0) & (ends >= starts)
                            & (moment.sum(1, keepdim=True) == ends - starts + 1))
                moment = moment & valid_gt
            if not self.use_moment_mask:
                moment = va_mask
            moment = moment & q_mask.any(dim=1, keepdim=True)
            audio_mask = moment & active[:, None]
            visual_q_mask = q_mask & moment.any(dim=1, keepdim=True)
            audio_q_mask = q_mask & active[:, None] & audio_mask.any(dim=1, keepdim=True)
            if self.contrast == "temporal":
                bg = background_mask(va_mask, moment, self.bg_margin, exclude_mask)
                vt_time, vt_word, vx, tvx = self.vt_sampler.temporal(
                    branches["v"][1], branches["tv"][1], moment, visual_q_mask, bg)
                at_time, at_word, ax, tax = self.at_sampler.temporal(
                    branches["a"][1], branches["ta"][1], audio_mask, audio_q_mask,
                    bg & active[:, None])
                vt = 0.5 * (vt_time + vt_word)
                at = 0.5 * (at_time + at_word)
                diagnostics = {
                    "vt_time": vt_time.detach(), "vt_word": vt_word.detach(),
                    "at_time": at_time.detach(), "at_word": at_word.detach(),
                    "bg_coverage": (moment.any(1) & bg.any(1)).float().mean(),
                }
            else:
                vt, vx, tvx = self.vt_sampler(
                    branches["v"][1], branches["tv"][1], moment, visual_q_mask)
                at, ax, tax = self.at_sampler(
                    branches["a"][1], branches["ta"][1], audio_mask, audio_q_mask)
            x_rec_vt = 0.5 * (
                self._sample_reconstruction(branches, "v", vx, moment)
                + self._sample_reconstruction(branches, "tv", tvx, visual_q_mask)
            )
            x_rec_at = 0.5 * (
                self._sample_reconstruction(branches, "a", ax, audio_mask)
                + self._sample_reconstruction(branches, "ta", tax, audio_q_mask)
            )
        return {
            "vt": vt,
            "at": at,
            "within_modal": torch.stack(within_modal).mean(),
            "text_modal": _text_modal_consistency(branches["tv"][2], branches["ta"][2], q_mask),
            "reconstruction": torch.stack(reconstruction).mean(),
            "x_reconstruction": x_rec_vt + audio_fraction * x_rec_at,
            "separation": torch.stack(separation).mean(),
            "audio_fraction": audio_fraction,
            **diagnostics,
        }
