"""Functional attention on AbstractTensor values."""
from __future__ import annotations

from math import prod, sqrt
from random import getrandbits

from ..abstraction import AbstractTensor as AT


def _bool_mask(mask: AT) -> bool:
    return mask.get_dtype() == mask.bool_dtype


def _additive_mask(mask: AT, like: AT, *, true_blocks: bool) -> AT:
    if not _bool_mask(mask):
        return mask
    blocked = mask if true_blocks else mask.logical_not()
    return AT.where(
        blocked,
        AT.full(mask.shape, float("-inf"), dtype=like.get_dtype(), device=like.device, cls=type(like)),
        AT.full(mask.shape, 0.0, dtype=like.get_dtype(), device=like.device, cls=type(like)),
    )


def _causal_bias(like, length, source):
    rows = AT.arange(length, cls=type(like), device=like.device).reshape(length, 1)
    cols = AT.arange(source, cls=type(like), device=like.device)
    grid = (length, source)
    keep = AT.broadcast_to(rows, grid).greater_equal(AT.broadcast_to(cols, grid))
    return _additive_mask(keep, like, true_blocks=False)


def _attention_matmul(left, right):
    # Equal leading axes are independent GEMMs, whether they represent
    # heads, windows, or model batches. Present them as one batched GEMM.
    batch = left.shape[:-2]
    if len(batch) > 1 and batch == right.shape[:-2]:
        count = prod(batch)
        a = left.reshape(count, *left.shape[-2:])
        b = right.reshape(count, *right.shape[-2:])
        return (a @ b).reshape(*batch, left.shape[-2], right.shape[-1])
    return left @ right


def _attention_weights(query, key, bias, dropout_p, scale, *, safe_softmax):
    if not 0.0 <= dropout_p <= 1.0:
        raise ValueError("dropout_p must be between 0 and 1")
    width = query.shape[-1]
    scores = _attention_matmul(query, key.transpose(-2, -1)) * (1.0 / sqrt(width) if scale is None else scale)
    if scores.shape[-1] == 0:
        return scores
    if bias is not None:
        scores = scores + AT.broadcast_to(bias, scores.shape)
    if bias is not None and safe_softmax:
        # The functional API returns zeros for a query that has no visible keys.
        # Sanitize before softmax to keep both the output and VJP finite.
        has_keys = scores.not_equal(float("-inf")).sum(dim=-1, keepdim=True).greater(0)
        has_keys = AT.broadcast_to(has_keys, scores.shape)
        weights = AT.where(has_keys, scores, AT.zeros_like(scores)).softmax(dim=-1) * has_keys
    else:
        weights = scores.softmax(dim=-1)
    return _dropout(weights, dropout_p)


def _dropout(x, probability):
    if probability == 1.0:
        return x * 0.0
    if probability:
        keep = AT.rand_like(x, device=x.device, seed=getrandbits(63)).greater_equal(probability)
        return x * keep * (1.0 / (1.0 - probability))
    return x


def scaled_dot_product_attention(
    query: AT, key: AT, value: AT, attn_mask: AT | None = None,
    dropout_p: float = 0.0, is_causal: bool = False, *,
    scale: float | None = None, enable_gqa: bool = False,
) -> AT:
    """Attend over the penultimate axis of (..., heads, tokens, channels).

    True boolean mask entries take part in attention. A floating mask is
    added to the logits. Dropout applies whenever dropout_p is nonzero.
    """
    if attn_mask is not None and is_causal:
        raise ValueError("Pass attn_mask or is_causal")
    if any(len(x.shape) < 2 for x in (query, key, value)):
        raise ValueError("Attention inputs need token and channel axes")
    if query.shape[-1] < 1 or query.shape[-1] != key.shape[-1]:
        raise ValueError("Query and key must share a positive channel width")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError("Key and value must share a token count")
    if enable_gqa:
        if any(len(x.shape) < 3 for x in (query, key, value)):
            raise ValueError("Grouped-query attention requires a head axis")
        hq, hk, hv = (x.shape[-3] for x in (query, key, value))
        if not hk or hk != hv or hq % hk:
            raise ValueError("Key and value must share a head count that divides the query head count")
        key = key.repeat_interleave(hq // hk, dim=-3)
        value = value.repeat_interleave(hq // hk, dim=-3)
    bias = None if attn_mask is None else _additive_mask(attn_mask, query, true_blocks=False)
    if is_causal:
        bias = _causal_bias(query, query.shape[-2], key.shape[-2])
    weights = _attention_weights(query, key, bias, dropout_p, scale, safe_softmax=True)
    return _attention_matmul(weights, value)
