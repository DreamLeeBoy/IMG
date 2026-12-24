"""CDDS §3.1, Eqs. (1)–(4), for IMG's already embedded temporal/word tokens.

The ViT blocks preserve token length. Positional information is already present
in the contextual IMG embeddings, so there is no second patchifier or CLS token.
"""
import torch
from torch import nn


def vit_block(dim, heads, dropout):
    """Pre-normalized self-attention and a GELU feed-forward block."""
    return nn.TransformerEncoderLayer(
        d_model=dim, nhead=heads, dim_feedforward=4 * dim,
        dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
    )


class TokenEncoder(nn.Module):
    """E in Eq. (1). Both decoders consume the same sequence of clean skips."""
    def __init__(self, dim, heads, dropout, depth):
        super().__init__()
        self.blocks = nn.ModuleList(
            vit_block(dim, heads, dropout) for _ in range(depth)
        )

    def forward(self, x, padding, invalid):
        skips = []
        for block in self.blocks:
            x = block(x, src_key_padding_mask=padding).masked_fill(invalid, 0.)
            skips.append(x)
        return skips


class ComponentDecoder(nn.Module):
    """D^s or D^m in Eq. (3). Decode from deepest to shallowest level."""
    def __init__(self, dim, heads, dropout, depth):
        super().__init__()
        self.blocks = nn.ModuleList(
            vit_block(dim, heads, dropout) for _ in range(depth)
        )
        # The paper specifies a skip and a linear projection to d at each
        # level, but does not prescribe the merge. Concatenate before projection.
        self.projections = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in range(depth))

    def forward(self, h, skips, padding, invalid):
        for block, project, skip in zip(self.blocks, self.projections, reversed(skips)):
            h = block(h, src_key_padding_mask=padding)
            h = project(torch.cat((h, skip), dim=-1)).masked_fill(invalid, 0.)
        return h


def split_tokens(x, mask, encoder, noise_encoder, semantic, private,
                 noise_std, noise_samples):
    """Encode once, decode each perturbation twice, then average components.

    No cross-modal inputs, boundaries, saliency labels or sampling statistics.
    A zero noise_std selects a single clean pass (also used for evaluation).
    """
    if x.shape[1] == 0:
        return x, x
    valid = mask.bool()
    invalid = ~valid.unsqueeze(-1)
    # With no valid keys, attention over all -inf yields NaNs. Allow one
    # zero-valued dummy key on those rows only, then zero all padded outputs.
    padding = ~valid
    padding[:, 0] &= valid.any(dim=1)
    skips = encoder(x.masked_fill(invalid, 0.), padding, invalid)
    h = skips[-1]

    if noise_std == 0:
        return semantic(h, skips, padding, invalid), private(h, skips, padding, invalid)

    semantic_samples, private_samples = [], []
    for _ in range(noise_samples):
        delta = (torch.randn_like(h) * noise_std).masked_fill(invalid, 0.)
        # Eq. (2): only the noise goes through E_n, never the clean features.
        noise = noise_encoder(delta, src_key_padding_mask=padding)
        perturbed = (h + noise).masked_fill(invalid, 0.)
        semantic_samples.append(semantic(perturbed, skips, padding, invalid))
        private_samples.append(private(perturbed, skips, padding, invalid))
    # Eq. (4): nonlinear decoding must precede averaging.
    return (torch.stack(semantic_samples, dim=0).mean(0),
            torch.stack(private_samples, dim=0).mean(0))
