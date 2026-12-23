"""Moment-aware adaptation of CDDS (arXiv:2603.05566) for IMG.

The existing IMG encoders are reused. Distribution sampling is a training-only
regularizer; the localization path uses the semantic heads and optional private
residuals without ground-truth labels.
"""
import torch
from torch import nn
from torch.nn import functional as F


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


class DistributionSampler(nn.Module):
    """CDDS channel association + empirical equal-percentile sampling.

    Gaussian moments approximate KL for channel matching. The sampling itself
    uses empirical quantiles, retaining each source token's rank and position.
    A learnable mean+std threshold is softened for gradient flow; top-k caps
    memory and guarantees at least one candidate per source channel.
    """
    def __init__(self, dim, topk=8, temperature=0.1, max_contrast_tokens=256):
        super().__init__()
        if topk < 1 or temperature <= 0 or max_contrast_tokens < 2:
            raise ValueError("CDDS topk/temperature/contrast token limit invalid")
        self.topk = min(topk, dim)
        self.temperature = temperature
        self.max_contrast_tokens = max_contrast_tokens
        self.threshold_scale = nn.Parameter(torch.zeros(2, dim))

    def _map(self, source, target, direction):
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
    """Pair-wise shared semantic heads, three private heads, and two directional samplers."""
    def __init__(self, configs):
        super().__init__()
        dim = configs.dim
        self.noise_std = getattr(configs, "cdds_noise_std", 0.05)
        self.noise_samples = getattr(configs, "cdds_noise_samples", 2)
        if self.noise_std < 0 or self.noise_samples < 1:
            raise ValueError("CDDS noise std must be non-negative and samples >= 1")
        self.use_moment_mask = getattr(configs, "cdds_moment_mask", True)
        self.use_audio_weight = getattr(configs, "cdds_audio_weight", True)
        self.use_recovery = getattr(configs, "cdds_recovery", True)
        keys = ("v", "a", "tv", "ta")
        # V/Query-V and A/Query-A share semantic parameters within each pair,
        # but the VT and AT semantic spaces must remain independent.
        # Preserve the original independent heads for ablation/checkpoints.
        self.semantic_sharing = getattr(configs, "cdds_semantic_sharing", "pairwise")
        if self.semantic_sharing not in ("pairwise", "independent"):
            raise ValueError("cdds_semantic_sharing must be pairwise or independent")
        semantic_keys = ("vt", "at") if self.semantic_sharing == "pairwise" else keys
        self.semantic = nn.ModuleDict({key: _decoder(dim) for key in semantic_keys})
        # Query V and Query A deliberately share a modality decoder.
        self.private = nn.ModuleDict({key: _decoder(dim) for key in ("v", "a", "t")})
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

    def compute_losses(self, branches, va_mask, q_mask, start_labels, end_labels,
                       audio_relevant, sample_alignment=True):
        """GT and detached audio weights are supplied only at training time."""
        va_mask, q_mask = va_mask.bool(), q_mask.bool()
        frames = torch.arange(va_mask.shape[1], device=va_mask.device)[None, :]
        starts = start_labels.reshape(-1, 1)
        ends = end_labels.reshape(-1, 1)
        moment = va_mask & (frames >= starts) & (frames <= ends)
        if not self.use_moment_mask:
            moment = va_mask
        moment = moment & q_mask.any(dim=1, keepdim=True)
        # Do not estimate AT distributions from samples without audio evidence.
        active = audio_relevant.detach().reshape(-1).bool()
        if not self.use_audio_weight:
            active = torch.ones_like(active)
        audio_mask = moment & active[:, None]
        audio_q_mask = q_mask & active[:, None]
        # Exclude text from examples with no valid source clip (if any).
        visual_q_mask = q_mask & moment.any(dim=1, keepdim=True)
        audio_q_mask = audio_q_mask & audio_mask.any(dim=1, keepdim=True)
        masks = {"v": va_mask, "a": va_mask, "tv": q_mask, "ta": q_mask}
        reconstruction, separation, within_modal = [], [], []
        for key, (original, semantic, private) in branches.items():
            reconstructed = self.reconstruct[key](torch.cat((semantic, private), dim=-1))
            reconstruction.append(_masked_reconstruction(reconstructed, original, masks[key]))
            separation.append(_separation(semantic, private, masks[key]))
            within_modal.append(_within_modal_consistency(private, masks[key]))

        zero = branches["v"][1].sum() * 0.0
        vt, at, x_rec_vt, x_rec_at = zero, zero, zero, zero
        audio_fraction = active.float().mean()
        if sample_alignment:
            vt, vx, tvx = self.vt_sampler(
                branches["v"][1], branches["tv"][1], moment, visual_q_mask
            )
            x_rec_vt = 0.5 * (
                self._sample_reconstruction(branches, "v", vx, moment)
                + self._sample_reconstruction(branches, "tv", tvx, visual_q_mask)
            )
            at, ax, tax = self.at_sampler(
                branches["a"][1], branches["ta"][1], audio_mask, audio_q_mask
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
        }
