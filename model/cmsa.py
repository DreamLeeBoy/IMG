"""Moment-aware, CDDS-inspired cross-modal semantic alignment for IMG.

The distribution bridge is a training-only target. The temporal localization
path retains IMG's original dimensions, masks, and audio-importance mechanism.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _masked_mse(pred, target, mask):
    error = pred[mask] - target[mask]
    return error.square().sum() / max(1, error.numel())


class SemanticSplit(nn.Module):
    """Shared encoder and separate semantic/modality decoders per stream."""

    def __init__(self, dim, heads, dropout, noise_std, noise_samples):
        super().__init__()
        def block():
            return nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=2 * dim,
                dropout=dropout, batch_first=True)
        self.encoder = block()
        self.semantic_decoder = block()
        self.modal_decoder = block()
        self.semantic_projection = nn.Linear(dim, dim)
        self.modal_projection = nn.Linear(dim, dim)
        self.noise_std = noise_std
        self.noise_samples = noise_samples
        # Start close to the original IMG stream; retain useful modal cues.
        self.mix_logit = nn.Parameter(torch.tensor(-2.0))
        self.semantic_weight = nn.Parameter(torch.ones(dim))
        self.modal_weight = nn.Parameter(torch.ones(dim))
        self.cross_weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, mask, return_state):
        valid = mask.bool()
        raw = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        # Prevent all-masked attention rows; the dummy position is removed below.
        safe = valid.clone()
        safe[:, 0] = safe[:, 0] | ~safe.any(dim=1)
        hidden = self.encoder(raw, src_key_padding_mask=~safe)
        samples = self.noise_samples if self.training and self.noise_std > 0 else 1
        semantic, modal = 0.0, 0.0
        for _ in range(samples):
            z = hidden + raw  # encoder-to-decoder skip connection
            if self.training and self.noise_std > 0:
                z = z + torch.randn_like(z) * self.noise_std
            semantic = semantic + self.semantic_projection(
                self.semantic_decoder(z, src_key_padding_mask=~safe))
            if return_state:
                modal = modal + self.modal_projection(
                    self.modal_decoder(z, src_key_padding_mask=~safe))
        semantic = (semantic / samples).masked_fill(~valid.unsqueeze(-1), 0.0)
        mixed = raw + torch.sigmoid(self.mix_logit) * (semantic - raw)
        if not return_state:
            return mixed, None
        modal = (modal / samples).masked_fill(~valid.unsqueeze(-1), 0.0)
        return mixed, (raw, semantic, modal, valid)

    def reconstruction(self, state):
        raw, semantic, modal, valid = state
        rec = self.semantic_weight * semantic + self.modal_weight * modal
        return _masked_mse(rec, raw.detach(), valid)

    def modal_consistency(self, state):
        modal, valid = state[2], state[3]
        values = modal[valid]
        if values.shape[0] == 0:
            return values.sum()
        # Minimize within-stream dispersion, rather than minimizing exp(-KL).
        return (values - values.mean(dim=0, keepdim=True)).square().mean()

    def cross_reconstruction(self, state, mask, bridge):
        raw, _, modal, _ = state
        rec = self.modal_weight * modal[mask] + self.cross_weight * bridge
        return F.mse_loss(rec, raw[mask].detach())


@torch.no_grad()
def distribution_bridge(source, target, max_neighbors=8, threshold=0.5, eps=1e-5):
    """Map [N,D] source tokens to the target marginal distributions.

    Use diagonal Gaussian KL to identify related feature columns, a row-specific
    threshold in the same score space, and empirical percentile interpolation.
    Both directions are computed independently. No token/padding is assumed to
    correspond one-to-one. Returns a detached target in source token order.
    """
    if source.ndim != 2 or target.ndim != 2 or source.size(1) != target.size(1):
        raise ValueError("distribution_bridge expects [N,D] and [M,D]")
    if source.size(0) == 0 or target.size(0) == 0:
        raise ValueError("distribution_bridge requires nonempty token sets")
    if max_neighbors < 1 or threshold < 0:
        raise ValueError("max_neighbors must be positive and threshold nonnegative")
    src, dst = source.float(), target.float()
    n, d = src.shape
    m = dst.size(0)
    mu_s, mu_t = src.mean(0), dst.mean(0)
    var_s = src.var(0, unbiased=False).clamp_min(eps)
    var_t = dst.var(0, unbiased=False).clamp_min(eps)
    kl = 0.5 * (var_t.log()[None, :] - var_s.log()[:, None] +
                (var_s[:, None] + (mu_s[:, None] - mu_t[None, :]).square()) /
                var_t[None, :] - 1.0)
    log_score = -kl.clamp_min(0.0)
    similarity = log_score.exp()
    cutoff = similarity.mean(dim=1, keepdim=True)
    cutoff = cutoff + threshold * similarity.std(dim=1, unbiased=False, keepdim=True)
    scores, columns = log_score.topk(min(max_neighbors, d), dim=1)
    keep = scores.exp() >= cutoff
    keep[:, 0] = True  # guarantee at least one neighbor, even for a constant row
    weights = torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=1)

    # Use average ranks for ties. For a singleton/constant source the median
    # is the only defensible percentile; interpolation handles unequal lengths.
    src_t = src.transpose(0, 1).contiguous()
    src_sorted = src_t.sort(dim=1).values.contiguous()
    if n == 1:
        q = torch.full_like(src_t, 0.5)
    else:
        left = torch.searchsorted(src_sorted, src_t, right=False).float()
        right = torch.searchsorted(src_sorted, src_t, right=True).float()
        q = ((left + right - 1.0) / (2.0 * (n - 1))).clamp(0, 1)
    positions = q * (m - 1)
    lower = positions.floor().long()
    upper = positions.ceil().long()
    frac = positions - lower.float()
    dst_sorted = dst.transpose(0, 1).contiguous().sort(dim=1).values
    mapped = torch.zeros_like(src_t)
    # Bound temporary memory to O(D*N) per neighbor instead of O(D*N*K).
    for k in range(columns.size(1)):
        ordered = dst_sorted.index_select(0, columns[:, k])
        values = ordered.gather(1, lower) * (1.0 - frac)
        values = values + ordered.gather(1, upper) * frac
        mapped = mapped + weights[:, k:k + 1] * values
    return mapped.transpose(0, 1).to(dtype=source.dtype).contiguous()


def _masked_pool(tokens, sample_ids, batch_size):
    summed = tokens.new_zeros(batch_size, tokens.size(-1)).index_add(0, sample_ids, tokens)
    counts = tokens.new_zeros(batch_size).index_add(
        0, sample_ids, tokens.new_ones(sample_ids.numel()))
    return summed / counts.clamp_min(1).unsqueeze(-1), counts > 0


def _contrastive(a, b, groups, temperature):
    logits = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).t() / temperature
    # Other queries from the same video are not treated as negatives.
    eye = torch.eye(a.shape[0], dtype=torch.bool, device=a.device)
    forbidden = (groups[:, None] == groups[None, :]) & ~eye
    logits = logits.masked_fill(forbidden, float("-inf"))
    return F.cross_entropy(logits, torch.arange(a.shape[0], device=a.device))


def _bridge_loss(tokens, bridge, selected, groups, temperature):
    # Positive examples follow the original token order (no guessed word/clip pairs).
    positive = (1.0 - F.cosine_similarity(tokens, bridge, dim=-1, eps=1e-6)).mean()
    ids = selected.nonzero(as_tuple=False)[:, 0]
    a, valid = _masked_pool(tokens, ids, selected.shape[0])
    b, _ = _masked_pool(bridge, ids, selected.shape[0])
    return positive + _contrastive(a[valid], b[valid], groups[valid], temperature)


class CMSA(nn.Module):
    """Four stream splitters: V, A, and IMG's independent Qv/ Qa."""

    def __init__(self, configs):
        super().__init__()
        self.max_neighbors = configs.cmsa_neighbors
        self.threshold = configs.cmsa_threshold
        self.temperature = configs.cmsa_temperature
        self.semantic_weight = configs.cmsa_semantic_weight
        self.modal_weight = configs.cmsa_modal_weight
        self.reconstruction_weight = configs.cmsa_recon_weight
        self.cross_weight = configs.cmsa_cross_weight
        if self.temperature <= 0 or self.max_neighbors < 1 or self.threshold < 0:
            raise ValueError("invalid CMSA sampling configuration")
        if configs.cmsa_noise_samples < 1 or configs.cmsa_noise_std < 0:
            raise ValueError("invalid CMSA noise configuration")
        if min(self.semantic_weight, self.modal_weight, self.reconstruction_weight,
               self.cross_weight) < 0:
            raise ValueError("CMSA loss weights must be nonnegative")
        self.splitters = nn.ModuleDict({
            key: SemanticSplit(configs.dim, configs.num_heads, configs.drop_rate,
                               configs.cmsa_noise_std, configs.cmsa_noise_samples)
            for key in ("v", "a", "qv", "qa")
        })

    def forward(self, video, audio, queryv, querya, va_mask, q_mask, return_state=False):
        mixed, states = [], {}
        for key, x, mask in (("v", video, va_mask), ("a", audio, va_mask),
                             ("qv", queryv, q_mask), ("qa", querya, q_mask)):
            y, state = self.splitters[key](x, mask, return_state)
            mixed.append(y)
            if return_state:
                states[key] = state
        return (*mixed, states if return_state else None)

    def _pair(self, states, feature_key, query_key, moment, eligible, groups):
        feature, query = states[feature_key], states[query_key]
        fm = feature[3] & moment.bool()
        qm = query[3]
        eligible = eligible.bool() & fm.any(dim=1) & qm.any(dim=1)
        fm = fm & eligible[:, None]
        qm = qm & eligible[:, None]
        if not fm.any() or not qm.any():
            zero = feature[1].sum() * 0.0 + query[1].sum() * 0.0
            return zero, zero, False
        f, q = feature[1][fm], query[1][qm]
        fx = distribution_bridge(f, q, self.max_neighbors, self.threshold)
        qx = distribution_bridge(q, f, self.max_neighbors, self.threshold)
        semantic = (_bridge_loss(f, fx, fm, groups, self.temperature) +
                    _bridge_loss(q, qx, qm, groups, self.temperature)) / 2
        cross = (self.splitters[feature_key].cross_reconstruction(feature, fm, fx) +
                 self.splitters[query_key].cross_reconstruction(query, qm, qx)) / 2
        return semantic, cross, True

    def auxiliary_loss(self, states, moment, audio_reliable, video_groups=None):
        """Use GT moment only in training; unreliable clips skip A-Q alignment."""
        batch = moment.shape[0]
        device = moment.device
        if video_groups is None:
            video_groups = torch.arange(batch, device=device)
        else:
            video_groups = video_groups.to(device)
        reliable = audio_reliable.detach().reshape(batch).bool()
        visual = self._pair(states, "v", "qv", moment,
                            torch.ones(batch, dtype=torch.bool, device=device), video_groups)
        audio = self._pair(states, "a", "qa", moment, reliable, video_groups)
        # Each active pair has equal weight. No audio supervision when IMG rejects A.
        denom = max(1, int(visual[2]) + int(audio[2]))
        semantic = (visual[0] + audio[0]) / denom
        cross = (visual[1] + audio[1]) / denom
        modal = sum(self.splitters[k].modal_consistency(state)
                    for k, state in states.items()) / len(states)
        recon = sum(self.splitters[k].reconstruction(state)
                    for k, state in states.items()) / len(states)
        total = (self.semantic_weight * semantic + self.modal_weight * modal +
                 self.reconstruction_weight * recon + self.cross_weight * cross)
        return {"total": total, "semantic": semantic, "modal": modal,
                "reconstruction": recon, "cross_reconstruction": cross}
