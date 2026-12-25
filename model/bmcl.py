"""Boundary-aware Modality Complementary Learning (BMCL) for IMG.

Route order is fixed: V-V, V-AV, AV-V, AV-AV (start expert, end expert).
All scores are computed in log space until expectation/feature extraction.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


ROUTES = ("V-V", "V-AV", "AV-V", "AV-AV")
FEATURE_DIM = 23


def boundary_log_probs(start_v, end_v, start_av, end_av, valid_mask):
    """Masked, positive-direction log-softmax; output [B, 4, T]."""
    logits = torch.stack((start_v, end_v, start_av, end_av), dim=1).float()
    if logits.ndim != 3 or valid_mask.shape != logits.shape[::2]:
        raise ValueError("expected four [B,T] logits and a [B,T] mask")
    mask = valid_mask.to(device=logits.device, dtype=torch.bool)
    if not mask.any(dim=1).all():
        raise ValueError("every video must contain at least one valid clip")
    # IMG's masks are contiguous prefixes. Temporal coordinates rely on this.
    lengths = mask.sum(dim=1)
    prefix = torch.arange(mask.shape[1], device=mask.device)[None, :] < lengths[:, None]
    if not torch.equal(prefix, mask):
        raise ValueError("BMCL requires IMG's prefix video mask")
    if not torch.isfinite(logits.masked_select(mask[:, None, :].expand_as(logits))).all():
        raise ValueError("non-finite logits at a valid temporal position")
    return F.log_softmax(logits.masked_fill(~mask[:, None, :], float("-inf")), dim=-1)


def joint_log_scores(log_probs, valid_mask):
    """Build [B,4,T,T] log joint scores, with invalid pairs at -inf.

    Do not renormalize individual upper triangles: probability assigned to
    reversed intervals is lost, rather than making an incompatible pair look
    confident. The final mixture can be normalized globally for interpretation.
    """
    if log_probs.ndim != 3 or log_probs.shape[1] != 4:
        raise ValueError("log_probs must have shape [B,4,T]")
    if valid_mask.shape != log_probs.shape[::2]:
        raise ValueError("valid_mask must have shape [B,T]")
    mask = valid_mask.to(device=log_probs.device, dtype=torch.bool)
    start = log_probs[:, [0, 0, 2, 2], :, None]
    end = log_probs[:, [1, 3, 1, 3], None, :]
    t = log_probs.shape[-1]
    idx = torch.arange(t, device=log_probs.device)
    legal = (idx[:, None] <= idx[None, :])[None, :, :]
    legal = legal & mask[:, :, None] & mask[:, None, :]
    return (start + end).masked_fill(~legal[:, None, :, :], float("-inf"))


def iou_grid(valid_mask, gt):
    """[B,T,T] tIoU for true normalized continuous timestamps [B,2].

    IMG clips use [i/L, (j+1)/L], including the single-clip case i == j.
    Ground-truth times are normalized by actual video duration, not rounded to
    clip indices. Padding and reversed pairs contribute zero.
    """
    mask = valid_mask.bool()
    device = mask.device
    gt = gt.to(device=device, dtype=torch.float32)
    if gt.shape != (mask.shape[0], 2):
        raise ValueError("gt must be [B,2] normalized start/end times")
    if not torch.isfinite(gt).all() or not ((gt[:, 0] >= 0) & (gt[:, 1] <= 1)
                                            & (gt[:, 0] <= gt[:, 1])).all():
        raise ValueError("invalid normalized ground-truth interval")
    lengths = mask.sum(dim=1).clamp_min(1).float()
    idx = torch.arange(mask.shape[1], device=device, dtype=torch.float32)
    start = idx[None, :, None] / lengths[:, None, None]
    end = (idx[None, None, :] + 1) / lengths[:, None, None]
    gs, ge = gt[:, 0, None, None], gt[:, 1, None, None]
    intersection = (torch.minimum(end, ge) - torch.maximum(start, gs)).clamp_min(0)
    union = torch.maximum(end, ge) - torch.minimum(start, gs)
    legal = ((idx[:, None] <= idx[None, :])[None, :, :]
             & mask[:, :, None] & mask[:, None, :])
    return (intersection / union.clamp_min(1e-12)).masked_fill(~legal, 0.0)


def expected_quality(joint, ious):
    """Expected tIoU of each route; reversed/padded probability has reward 0."""
    if joint.ndim != 4 or joint.shape[1] != 4 or ious.shape != (
            joint.shape[0], joint.shape[2], joint.shape[3]):
        raise ValueError("joint must be [B,4,T,T] and ious [B,T,T]")
    return (joint.exp() * ious[:, None, :, :]).sum(dim=(-1, -2))


def quality_target(quality, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    return F.softmax(quality.detach() / temperature, dim=-1)


def route_features(log_probs, valid_mask, joint, audio_weight):
    """23 label-free features from query-conditioned branch predictions.

    For each boundary distribution: normalized entropy, peak probability,
    position mean and position std. Add two TV disagreements, four legal-pair
    masses, and the original IMG audio importance score. No GT information.
    """
    mask = valid_mask.to(device=log_probs.device, dtype=torch.bool)
    p = log_probs.exp()
    lengths = mask.sum(dim=1).float()
    x = (torch.arange(p.shape[-1], device=p.device).float()[None, :]
         / (lengths - 1).clamp_min(1)[:, None])
    safe_log = log_probs.masked_fill(~mask[:, None, :], 0.0)
    entropy = -(p * safe_log).sum(-1) / lengths.clamp_min(2).log()[:, None]
    peak = p.max(dim=-1).values
    mean = (p * x[:, None, :]).sum(-1)
    variance = (p * (x[:, None, :] - mean[:, :, None]).square()).sum(-1)
    summary = torch.stack((entropy, peak, mean, variance.clamp_min(0).sqrt()), dim=-1)
    disagreement = 0.5 * torch.stack(
        ((p[:, 0] - p[:, 2]).abs().sum(-1), (p[:, 1] - p[:, 3]).abs().sum(-1)),
        dim=-1)
    legal_mass = torch.logsumexp(joint.flatten(2), dim=-1).exp().clamp(0, 1)
    audio_weight = audio_weight.to(device=p.device, dtype=p.dtype).reshape(p.shape[0], 1)
    return torch.cat((summary.flatten(1), disagreement, legal_mass, audio_weight), dim=1)


class BMCLRouter(nn.Module):
    """A small four-way route classifier; base IMG can stay frozen."""

    def __init__(self, hidden_dim=64, dropout=0.1):
        super().__init__()
        if hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError("hidden_dim must be positive and dropout in [0,1)")
        self.net = nn.Sequential(nn.Linear(FEATURE_DIM, hidden_dim), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, len(ROUTES)))

    def forward(self, features):
        return self.net(features)


def route_loss(route_logits, quality, temperature=0.1):
    targets = quality_target(quality, temperature)
    return -(targets * F.log_softmax(route_logits, dim=-1)).sum(-1).mean()


def mixture_log_scores(joint, route_logits):
    """Log mixture of four legal joint scores, without per-route normalization."""
    if route_logits.shape != joint.shape[:2]:
        raise ValueError("one routing logit is required per candidate route")
    log_weights = F.log_softmax(route_logits, dim=-1)
    return torch.logsumexp(joint + log_weights[:, :, None, None], dim=1)


def decode(scores):
    """Exact joint argmax (consistent start/end even with tied maxima)."""
    if scores.ndim < 3 or scores.shape[-1] != scores.shape[-2]:
        raise ValueError("scores must end with square temporal dimensions")
    t = scores.shape[-1]
    flat = scores.flatten(-2).argmax(dim=-1)
    return flat // t, flat % t


def decoded_ious(scores, grid):
    """Evaluate a joint score [B,T,T] or route scores [B,4,T,T]."""
    starts, ends = decode(scores)
    if scores.ndim == 3:
        batch = torch.arange(scores.shape[0], device=scores.device)
    elif scores.ndim == 4:
        batch = torch.arange(scores.shape[0], device=scores.device)[:, None]
    else:
        raise ValueError("scores must be [B,T,T] or [B,R,T,T]")
    return grid[batch, starts, ends]
