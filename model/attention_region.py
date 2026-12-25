"""Region-supervised attention scores and anchor-based temporal decoding."""

import torch
import torch.nn.functional as F


def _valid_masks(scores, time_mask, text_mask):
    if scores.ndim != 4:
        raise ValueError('attention scores must have shape [B, H, T, Q]')
    batch, heads, time, query = scores.shape
    if heads == 0 or time == 0 or query == 0:
        raise ValueError('attention head, time and text dimensions must be nonempty')
    if time_mask.shape != (batch, time) or text_mask.shape != (batch, query):
        raise ValueError('time_mask/text_mask must have shapes [B, T]/[B, Q]')
    time_mask = time_mask.to(device=scores.device, dtype=torch.bool)
    text_mask = text_mask.to(device=scores.device, dtype=torch.bool)
    if not bool(time_mask.any(dim=1).all()) or not bool(text_mask.any(dim=1).all()):
        raise ValueError('every sample must contain at least one valid time and text position')
    return time_mask, text_mask


def region_attention_loss(scores, start_labels, end_labels, time_mask, text_mask):
    """Per-sample BCE on raw attention logits. Every valid GT cell is a positive.

    Labels use inclusive, zero-based temporal indices. Padding in time and
    text is excluded from the reduction; positive/negative cells have equal
    per-cell weight. Returns [B] for IMG's importance-aware branch weighting.
    """
    time_mask, text_mask = _valid_masks(scores, time_mask, text_mask)
    batch, _, time, _ = scores.shape
    start = start_labels.to(device=scores.device, dtype=torch.long)
    end = end_labels.to(device=scores.device, dtype=torch.long)
    if start.shape != (batch,) or end.shape != (batch,):
        raise ValueError('start/end labels must have shape [B]')
    if not bool(((start >= 0) & (end < time) & (start <= end)).all()):
        raise ValueError('invalid ground-truth temporal interval')
    if not bool((time_mask.gather(1, start[:, None]) & time_mask.gather(1, end[:, None])).all()):
        raise ValueError('ground-truth interval endpoints must be valid temporal positions')
    positions = torch.arange(time, device=scores.device)[None, :]
    in_region = (positions >= start[:, None]) & (positions <= end[:, None])
    valid = (time_mask[:, None, :, None] & text_mask[:, None, None, :]).expand_as(scores)
    targets = (in_region[:, None, :, None] & valid).to(dtype=torch.float32)
    # Mask first, so padded values never influence loss or gradients.
    logits = scores.float().masked_fill(~valid, 0.0)
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return (losses * valid).sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3))


def temporal_attention_probabilities(scores, time_mask, text_mask):
    """Softmax over valid time positions, then average heads and valid text tokens."""
    time_mask, text_mask = _valid_masks(scores, time_mask, text_mask)
    valid_text = text_mask[:, None, None, :]
    logits = scores.float().masked_fill(~valid_text, 0.0)
    logits = logits.masked_fill(~time_mask[:, None, :, None], float('-inf'))
    probs = torch.softmax(logits, dim=2).masked_fill(~valid_text, 0.0)
    denominator = scores.shape[1] * text_mask.sum(dim=1, keepdim=True)
    return probs.sum(dim=(1, 3)) / denominator


def select_center_anchor(probabilities, time_mask):
    """Mean (possibly fractional, zero-based) index of all frames with P(t)>1/N.

    N is the number of valid frames. If none exceeds the threshold (uniform
    attention), use the mean of the valid indices, not an arbitrary first frame.
    """
    if probabilities.ndim != 2 or probabilities.shape != time_mask.shape:
        raise ValueError('probabilities and time_mask must have shape [B, T]')
    valid = time_mask.to(device=probabilities.device, dtype=torch.bool)
    lengths = valid.sum(dim=1, keepdim=True)
    if not bool((lengths > 0).all()):
        raise ValueError('each sample must have at least one valid frame')
    positions = torch.arange(probabilities.shape[1], device=probabilities.device,
                             dtype=probabilities.dtype)[None, :]
    selected = (probabilities > lengths.to(probabilities.dtype).reciprocal()) & valid
    selected = torch.where(selected.any(dim=1, keepdim=True), selected, valid)
    return (selected * positions).sum(dim=1) / selected.sum(dim=1)


def partition_scores(vectors):
    """Evaluate the supplied two-anchor cosine objective for every split b.

    For n rows (zero-based), J(b) = sum_{i=1..b} cos(v[0], v[i])
    + sum_{j=b+1..n-1} cos(v[-1], v[j]). The first anchor is not
    counted in the first sum, exactly as in the supplied formula.
    Zero vectors have cosine similarity 0 (epsilon-safe normalization).
    """
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError('vectors must be a nonempty [N, D] matrix')
    # Use float32 to avoid half-precision underflow in cosine normalization.
    unit = F.normalize(vectors.float(), p=2, dim=-1, eps=1e-8)
    first = unit @ unit[0]
    last = unit @ unit[-1]
    first = torch.cat((first.new_zeros(1), first[1:]))
    return first.cumsum(0) + last.sum() - last.cumsum(0)


@torch.no_grad()
def decode_attention_boundaries(scores, time_mask, text_mask):
    """Decode left/right candidate scores from raw per-frame [H * Q] vectors.

    The left side is t <= floor(A), the right is t >= ceil(A). If A is
    integral it belongs to both sides, allowing a one-frame event. Each side
    uses the two-endpoint cosine partition objective; its argmax split index
    itself is the prediction (no +1 offset). Outside candidates are -inf.
    Returns [B, T] candidate scores for each boundary, *not* learned logits.
    """
    time_mask, text_mask = _valid_masks(scores, time_mask, text_mask)
    probabilities = temporal_attention_probabilities(scores, time_mask, text_mask)
    centers = select_center_anchor(probabilities, time_mask)
    batch, _, time, _ = scores.shape
    left_scores = scores.new_full((batch, time), float('-inf'), dtype=torch.float32)
    right_scores = left_scores.clone()
    for b in range(batch):
        positions = time_mask[b].nonzero(as_tuple=True)[0]
        left = positions[positions <= torch.floor(centers[b])]
        right = positions[positions >= torch.ceil(centers[b])]
        # Each row contains only real text tokens from all attention heads.
        vectors = scores[b].transpose(0, 1)[:, :, text_mask[b]].flatten(1)
        left_scores[b, left] = partition_scores(vectors[left])
        right_scores[b, right] = partition_scores(vectors[right])
    return left_scores, right_scores
