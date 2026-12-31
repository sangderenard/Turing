"""PyTorch-shaped attention interfaces implemented with AbstractTensor operations."""
from __future__ import annotations

from math import sqrt
from random import getrandbits

from ..abstraction import AbstractTensor as AT
from .functional import _additive_mask, _attention_matmul, _attention_weights, _causal_bias
from .module import Module, Parameter


def _parameter(shape, like, bound=0.0):
    options = dict(dtype=like.get_dtype(), device=like.device, cls=type(like))
    if bound:
        unit = AT.random_tensor(shape, device=like.device, cls=type(like), seed=getrandbits(63))
        data = ((unit * 2 - 1) * bound).to_dtype(like.get_dtype())
    else:
        data = AT.full(shape, 0.0, **options)
    return Parameter(data)


def _affine(x, weight, bias):
    result = x @ weight.transpose(-2, -1)
    return result if bias is None else result + bias


class _Affine(Module):
    def __init__(self, in_features, out_features, bias, like, *, zero_bias=False):
        super().__init__()
        bound = 1.0 / sqrt(in_features)
        self.weight = _parameter((out_features, in_features), like, bound)
        self.register_parameter("bias", _parameter((out_features,), like, 0.0 if zero_bias else bound) if bias else None)

    def forward(self, x):
        return _affine(x, self.weight, self.bias)


class MultiheadAttention(Module):
    """Dense attention with PyTorch sequence layouts and named parameter shapes."""

    def __init__(
        self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True,
        add_bias_kv: bool = False, add_zero_attn: bool = False, kdim: int | None = None,
        vdim: int | None = None, batch_first: bool = False, device=None, dtype=None,
    ):
        super().__init__()
        if num_heads < 1 or embed_dim < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim must be a positive multiple of num_heads")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")
        self.embed_dim = embed_dim
        self.kdim = embed_dim if kdim is None else kdim
        self.vdim = embed_dim if vdim is None else vdim
        if self.kdim < 1 or self.vdim < 1:
            raise ValueError("kdim and vdim must be positive")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.add_zero_attn = add_zero_attn
        like = AT.get_tensor(0.0, dtype="float32" if dtype is None else dtype, device=device)
        packed = self.kdim == self.vdim == embed_dim
        self.register_parameter("in_proj_weight",
                                _parameter((3 * embed_dim, embed_dim), like, sqrt(6 / (4 * embed_dim)))
                                if packed else None)
        for name, width in (("q", embed_dim), ("k", self.kdim), ("v", self.vdim)):
            self.register_parameter(name + "_proj_weight",
                                    None if packed else _parameter((embed_dim, width), like, sqrt(6 / (embed_dim + width))))
        self.register_parameter("in_proj_bias", _parameter((3 * embed_dim,), like) if bias else None)
        self.out_proj = _Affine(embed_dim, embed_dim, bias, like, zero_bias=True)
        for name in ("bias_k", "bias_v"):
            self.register_parameter(name, _parameter((1, 1, embed_dim), like, sqrt(3 / embed_dim)) if add_bias_kv else None)

    def _project(self, query, key, value):
        width = self.embed_dim
        packed = self.in_proj_weight
        weights = ((packed[:width], packed[width:2 * width], packed[2 * width:])
                   if packed is not None else (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight))
        bias = self.in_proj_bias
        biases = (None, None, None) if bias is None else (bias[:width], bias[width:2 * width], bias[2 * width:])
        return tuple(_affine(x, w, b) for x, w, b in zip((query, key, value), weights, biases))

    def _split_heads(self, tensor):
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, query: AT, key: AT, value: AT, key_padding_mask: AT | None = None,
        need_weights: bool = True, attn_mask: AT | None = None,
        average_attn_weights: bool = True, is_causal: bool = False,
    ) -> tuple[AT, AT | None]:
        unbatched = len(query.shape) == 2
        if any(len(x.shape) != (2 if unbatched else 3) for x in (query, key, value)):
            raise ValueError("Query, key and value must all be batched or all unbatched")
        if unbatched:
            query, key, value = (x.unsqueeze(0) for x in (query, key, value))
        elif not self.batch_first:
            query, key, value = (x.transpose(0, 1) for x in (query, key, value))
        batch, length, _ = query.shape
        source = key.shape[1]
        if (query.shape[-1] != self.embed_dim or key.shape != (batch, source, self.kdim)
                or value.shape != (batch, source, self.vdim)):
            raise ValueError("Query, key or value has an incompatible batch, sequence or embedding dimension")

        bias = _causal_bias(query, length, source) if is_causal and attn_mask is None else None
        if attn_mask is not None:
            if attn_mask.shape == (length, source):
                bias = _additive_mask(attn_mask, query, true_blocks=True)
            elif attn_mask.shape == (batch * self.num_heads, length, source):
                bias = _additive_mask(attn_mask, query, true_blocks=True).reshape(batch, self.num_heads, length, source)
            else:
                raise ValueError("attn_mask must have shape (L, S) or (N * num_heads, L, S)")
        if key_padding_mask is not None:
            expected = (source,) if unbatched else (batch, source)
            if key_padding_mask.shape != expected:
                raise ValueError("key_padding_mask must have shape (S,) or (N, S)")
            padding = _additive_mask(key_padding_mask, query, true_blocks=True).reshape(batch, 1, 1, source)
            bias = padding if bias is None else bias + padding

        q, k, v = self._project(query, key, value)
        if self.bias_k is not None:
            k = AT.cat([k, AT.broadcast_to(self.bias_k, (batch, 1, self.embed_dim))], dim=1)
            v = AT.cat([v, AT.broadcast_to(self.bias_v, (batch, 1, self.embed_dim))], dim=1)
        if self.add_zero_attn:
            k = AT.cat([k, AT.zeros_like(k[:, :1])], dim=1)
            v = AT.cat([v, AT.zeros_like(v[:, :1])], dim=1)
        extra = k.shape[1] - source
        if bias is not None and extra:
            zeros = AT.full((*bias.shape[:-1], extra), 0.0, dtype=bias.get_dtype(),
                            device=bias.device, cls=type(bias))
            bias = AT.cat([bias, zeros], dim=-1)

        q, k, v = (self._split_heads(x) for x in (q, k, v))
        dropout = self.dropout if self.training else 0.0
        weights = _attention_weights(q, k, bias, dropout, None, safe_softmax=not need_weights)
        output = self.out_proj(_attention_matmul(weights, v).transpose(1, 2).reshape(batch, length, self.embed_dim))
        if unbatched:
            output = output.squeeze(0)
        elif not self.batch_first:
            output = output.transpose(0, 1)
        if not need_weights:
            return output, None
        if average_attn_weights:
            weights = weights.mean(dim=1)
        return output, weights.squeeze(0) if unbatched else weights
