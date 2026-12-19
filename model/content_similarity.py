"""Ego-inspired content-similarity convolution for masked video sequences.

Adapted from Zou and Zhao, Convolutional Neural Networks Driven by Content
Similarity (CVPR 2026), Sec. 3.2--3.3, Eqs. (8)--(12). This is a temporal
adaptation of the paper, not code copied from its unavailable repository.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentSimilarityConv1D(nn.Module):
    """Channel-wise sort, fixed rank convolution, gate and restore time order.

    Input/output: [B, T, C]. The mask is [B, T] (1 = valid). Each sample
    uses its own valid length L to define the rank window and normalization.
    The rank kernel itself has no trainable parameters; K/V projections do.
    """

    def __init__(self, dim, alpha=12):
        super().__init__()
        if not isinstance(alpha, int) or alpha < 1:
            raise ValueError("ego alpha must be a positive integer")
        self.alpha = alpha
        self.key_proj = nn.Conv1d(dim, dim, kernel_size=1, bias=True)
        self.value_proj = nn.Conv1d(dim, dim, kernel_size=1, bias=True)

    def _rank_convolution(self, values):
        """Convolve [B, C, L] on the sorted axis, renormalizing at boundaries."""
        length = values.size(-1)
        # Eq. (12): steps = alpha * floor(ln L) + 1.
        steps = self.alpha * int(math.log(length)) + 1
        # Offsets beyond L-1 can never connect valid positions.
        radius = min(steps - 1, length - 1)
        dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        offsets = torch.arange(-radius, radius + 1, device=values.device,
                               dtype=dtype).abs()
        # Eq. (12)'s 10 ** ((steps - distance) / steps), divided by the
        # common factor 10, which cancels under per-position normalization.
        kernel = torch.pow(10.0, -offsets / steps).to(values.dtype)
        kernel = kernel.view(1, 1, -1)
        # All channels share this fixed kernel; flatten B and C into batch
        # to avoid allocating a separate copy of the kernel for each channel.
        mixed = F.conv1d(values.reshape(-1, 1, length), kernel, padding=radius)
        denom = F.conv1d(values.new_ones((1, 1, length)), kernel, padding=radius)
        return (mixed / denom).reshape_as(values)

    def forward(self, x, valid_mask):
        if x.ndim != 3 or valid_mask.ndim != 2 or valid_mask.shape != x.shape[:2]:
            raise ValueError("expected x [B, T, C] and valid_mask [B, T]")
        if x.size(1) == 0:
            raise ValueError("the temporal dimension must be non-empty")
        mask = valid_mask.to(device=x.device, dtype=torch.bool).unsqueeze(1)
        # Padding may contain arbitrary features (even NaNs); exclude it
        # before pointwise projections as well as after adding their biases.
        x = x.transpose(1, 2).masked_fill(~mask, 0.0)
        key = self.key_proj(x).masked_fill(~mask, 0.0)
        value = self.value_proj(x).masked_fill(~mask, 0.0)

        # Eq. (8)--(9): sort keys independently in each channel, then
        # gather V using the SAME indices. Invalid positions sort last.
        order = key.masked_fill(~mask, float("inf")).argsort(dim=-1, stable=True)
        sorted_value = value.gather(-1, order)
        lengths = mask.squeeze(1).sum(dim=-1)
        total_length = x.size(-1)
        sorted_mixed = sorted_value * 0.0

        # Group equal-length samples. Use the true length for the kernel,
        # not padded T, so another sample's length cannot change the output.
        for length in lengths.unique().tolist():
            if length == 0:
                continue
            ids = (lengths == length).nonzero(as_tuple=True)[0]
            current = sorted_value.index_select(0, ids)[..., :length]
            mixed = self._rank_convolution(current)
            mixed = F.pad(mixed, (0, total_length - length))
            sorted_mixed = sorted_mixed.index_copy(0, ids, mixed)

        # Eq. (10)--(11): invert the permutation and multiply by K.
        # Gate after restoring the order; equivalent to gating by sorted K
        # and then restoring, but avoids multiplying padded +inf keys.
        restored = torch.zeros_like(sorted_mixed).scatter(-1, order, sorted_mixed)
        output = (key * restored).masked_fill(~mask, 0.0)
        return output.transpose(1, 2)
