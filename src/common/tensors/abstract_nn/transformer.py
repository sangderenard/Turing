"""Dense Transformer layers on the AbstractTensor runtime."""
from __future__ import annotations

from math import sqrt

from ..abstraction import AbstractTensor as AT
from .activations import ReLU
from .attention import MultiheadAttention, _Affine, _parameter
from .functional import _dropout
from .module import Module, Parameter


def _gelu(x):
    return x * 0.5 * (1.0 + (x * (1.0 / sqrt(2.0))).erf())


class _LayerNorm(Module):
    def __init__(self, width, eps, bias, like):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(AT.full((width,), 1.0, dtype=like.get_dtype(), device=like.device, cls=type(like)))
        self.register_parameter("bias", _parameter((width,), like) if bias else None)

    def forward(self, x):
        center = x - x.mean(dim=-1, keepdim=True)
        variance = (center * center).mean(dim=-1, keepdim=True)
        normalized = (center / (variance + self.eps).sqrt()) * self.weight
        return normalized if self.bias is None else normalized + self.bias


class _TransformerLayer(Module):
    def __init__(
        self, d_model, nhead, dim_feedforward, dropout, activation,
        layer_norm_eps, batch_first, norm_first, bias, device, dtype,
    ):
        super().__init__()
        self._configuration = (d_model, nhead, dim_feedforward, dropout, activation,
                               layer_norm_eps, batch_first, norm_first, bias, device, dtype)
        self.norm_first = norm_first
        self.dropout_probability = dropout
        self.self_attn = MultiheadAttention(d_model, nhead, dropout, bias,
                                            batch_first=batch_first, device=device, dtype=dtype)
        like = self.self_attn.in_proj_weight
        self.linear1 = _Affine(d_model, dim_feedforward, bias, like)
        self.linear2 = _Affine(dim_feedforward, d_model, bias, like)
        self.norm1 = _LayerNorm(d_model, layer_norm_eps, bias, like)
        self.norm2 = _LayerNorm(d_model, layer_norm_eps, bias, like)
        if activation == "relu":
            self.activation = ReLU()
        elif activation == "gelu":
            self.activation = _gelu
        elif callable(activation):
            self.activation = activation
        else:
            raise ValueError("activation must be relu, gelu, or a callable")

    def _clone(self):
        result = type(self)(*self._configuration)
        result.load_state_dict(self.state_dict())
        return result.train(self.training)

    def _drop(self, x):
        return _dropout(x, self.dropout_probability if self.training else 0.0)

    def _self(self, x, mask, padding, causal):
        output, _ = self.self_attn(x, x, x, key_padding_mask=padding,
                                   need_weights=False, attn_mask=mask, is_causal=causal)
        return self._drop(output)

    def _feed_forward(self, x):
        return self._drop(self.linear2(self._drop(self.activation(self.linear1(x)))))


class TransformerEncoderLayer(_TransformerLayer):
    """One Torch-shaped self-attention and feed-forward encoder layer."""

    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu",
        layer_norm_eps=1e-5, batch_first=False, norm_first=False, bias=True,
        device=None, dtype=None,
    ):
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation,
                         layer_norm_eps, batch_first, norm_first, bias, device, dtype)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if self.norm_first:
            x = src + self._self(self.norm1(src), src_mask, src_key_padding_mask, is_causal)
            return x + self._feed_forward(self.norm2(x))
        x = self.norm1(src + self._self(src, src_mask, src_key_padding_mask, is_causal))
        return self.norm2(x + self._feed_forward(x))


class TransformerDecoderLayer(_TransformerLayer):
    """One Torch-shaped decoder layer with masked self- and cross-attention."""

    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu",
        layer_norm_eps=1e-5, batch_first=False, norm_first=False, bias=True,
        device=None, dtype=None,
    ):
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation,
                         layer_norm_eps, batch_first, norm_first, bias, device, dtype)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout, bias,
                                                 batch_first=batch_first, device=device, dtype=dtype)
        self.norm3 = _LayerNorm(d_model, layer_norm_eps, bias, self.self_attn.in_proj_weight)

    def _cross(self, x, memory, mask, padding, causal):
        output, _ = self.multihead_attn(x, memory, memory, key_padding_mask=padding,
                                        need_weights=False, attn_mask=mask, is_causal=causal)
        return self._drop(output)

    def forward(
        self, tgt, memory, tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None,
        tgt_is_causal=False, memory_is_causal=False,
    ):
        if self.norm_first:
            x = tgt + self._self(self.norm1(tgt), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._cross(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
            return x + self._feed_forward(self.norm3(x))
        x = self.norm1(tgt + self._self(tgt, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
        x = self.norm2(x + self._cross(x, memory, memory_mask, memory_key_padding_mask, memory_is_causal))
        return self.norm3(x + self._feed_forward(x))


class _LayerStack(Module):
    """Ordered registered children with sequence access and numeric state names."""

    def __init__(self, layer, count):
        super().__init__()
        for index in range(count):
            self.add_module(str(index), layer._clone())

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, index):
        return tuple(self._modules.values())[index]


class TransformerEncoder(Module):
    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True):
        super().__init__()
        self.num_layers = num_layers
        self.enable_nested_tensor = enable_nested_tensor
        self.mask_check = mask_check
        self.layers = _LayerStack(encoder_layer, num_layers)
        self.norm = norm

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        for layer in self.layers:
            src = layer(src, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        return src if self.norm is None else self.norm(src)


class TransformerDecoder(Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.num_layers = num_layers
        self.layers = _LayerStack(decoder_layer, num_layers)
        self.norm = norm

    def forward(
        self, tgt, memory, tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None,
        tgt_is_causal=None, memory_is_causal=False,
    ):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask,
                        memory_key_padding_mask, tgt_is_causal, memory_is_causal)
        return tgt if self.norm is None else self.norm(tgt)
