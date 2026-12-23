"""Complementary residual attention and CA-Full configuration."""
import math

import torch


CA_STAGES = ("q", "t", "cross", "self", "pool", "event", "slot")
CA_DESCRIPTIONS = {
    "q": "CQAttention over query tokens",
    "t": "CQAttention over temporal context",
    "cross": "VT/AT cross attention",
    "self": "standalone V/A self attention",
    "pool": "global audio/video pooling",
    "event": "event-to-clip cross attention",
    "slot": "event slot attention",
}


def add_ca_arguments(parser):
    parser.add_argument("--ca_alpha", type=float, default=0.1,
                        help="default CA strength for all six sites (0 disables all)")
    for stage in CA_STAGES:
        parser.add_argument("--ca_alpha_" + stage, type=float, default=None,
                            help=CA_DESCRIPTIONS[stage] + "; overrides --ca_alpha")


def get_ca_alpha(configs, stage):
    """Old configuration objects without CA settings retain baseline behavior."""
    value = getattr(configs, "ca_alpha_" + stage, None)
    if value is None:
        value = getattr(configs, "ca_alpha", 0.0)
    if value is None:
        value = 0.0
    if not math.isfinite(value) or value < 0:
        raise ValueError("CA alpha must be finite and non-negative: " + stage)
    return float(value)


def resolve_ca_config(configs):
    """Materialize stage values so checkpoints record the actual experiment."""
    if not math.isfinite(configs.ca_alpha) or configs.ca_alpha < 0:
        raise ValueError("--ca_alpha must be finite and non-negative")
    for stage in CA_STAGES:
        setattr(configs, "ca_alpha_" + stage, get_ca_alpha(configs, stage))
    return configs


def set_ca_checkpoint_defaults(parser, saved_configs, argv):
    """Restore checkpoint CA settings; old IMG checkpoints default to zero."""
    parser.set_defaults(ca_alpha=0.0, **{
        "ca_alpha_" + stage: None for stage in CA_STAGES
    })
    parser.set_defaults(**saved_configs)
    # Explicit common alpha overrides saved defaults, but stage CLI flags win.
    if any(arg == "--ca_alpha" or arg.startswith("--ca_alpha=") for arg in argv):
        parser.set_defaults(**{"ca_alpha_" + stage: None for stage in CA_STAGES})


def complementary_attention(score, mask=None, dim=-1, alpha=0.0):
    """Return (signed residual weights, positive probabilities).

    A+ = softmax(S), A- = softmax(-S), W = A+ + alpha * (A+ - A-).
    Mask *after* negating raw logits. Nonempty valid slices sum to one
    before attention dropout. Fully masked slices return zero, not NaN.
    Use FP32 accumulation for half precision, then return the input dtype.
    """
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("CA alpha must be finite and non-negative")
    raw = score.float() if score.dtype in (torch.float16, torch.bfloat16) else score
    valid = None if mask is None else mask.to(device=score.device, dtype=torch.bool)

    def masked_softmax(logits):
        if valid is None:
            return torch.softmax(logits, dim=dim)
        logits = logits.masked_fill(~valid, float("-inf"))
        # Avoid softmax(all -inf) and undefined gradients on padded query rows.
        logits = torch.where(valid.any(dim=dim, keepdim=True),
                             logits, torch.zeros_like(logits))
        probs = torch.softmax(logits, dim=dim)
        return probs.masked_fill(~valid, 0.0)

    positive = masked_softmax(raw)
    if alpha == 0:
        positive = positive.to(dtype=score.dtype)
        return positive, positive

    negative = masked_softmax(-raw)
    signed = positive + alpha * (positive - negative)
    return signed.to(dtype=score.dtype), positive.to(dtype=score.dtype)
