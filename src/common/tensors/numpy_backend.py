
"""NumPy implementation of :class:`AbstractTensor`."""

# TENSOR BACKEND IMPLEMENTATION GUIDELINES:
# ----------------------------------------
# 1. OPERATOR IMPLEMENTATION:
#    - DO NOT implement magic methods (__add__, __mul__, etc.)
#    - These are handled by AbstractTensor
#    - Only implement the single designated operator method from the abstract class
#
# 2. TEST COMPLIANCE:
#    - DO NOT create dummy/mock classes to pass tests
#    - DO NOT implement functions just to satisfy test requirements
#    - Either implement full functionality or leave as documented stub
#    - Failed tests are preferable to false implementations
#
# 3. BACKEND RESPONSIBILITIES:
#    - Implement only the core tensor operations defined in AbstractTensor
#    - All operator routing happens through the abstract class
#    - Let test failures expose missing functionality naturally
#
# 4. DEPENDENCIES:
#    - Import only the strictly required packages
#    - Handle import failures gracefully for optional backends
#    - Do not add dummy fallbacks for missing dependencies
#
# Remember: Magic methods and operator overloading are EXCLUSIVELY handled by
# AbstractTensor. Backend implementations provide only the raw
# tensor operations.

import sys
from typing import Any, Tuple, List, Optional


from .abstraction import AbstractTensor, register_backend
from . import contract_transcendentals as _contract



try:
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    np = None  # type: ignore

def _to_tuple2(x):
    """Normalize an int or 2-tuple to a 2-tuple."""
    return (x, x) if isinstance(x, (int, np.integer)) else x

class NumPyTensorOperations(AbstractTensor):
    _compare_broadcasts = True  # ``==``/``<``/... go straight to the array compare
    supports_native_batched_matmul = True
    # Division mode constant: 'normal', 'zero', 'max', 'limit'
    DIVIDE_MODE = 'zero'  # Change as needed or make configurable

    def _safe_divide(self, a, b, mode=None):
        import numpy as np
        if mode is None:
            mode = self.DIVIDE_MODE
        # Always use at least float32 for division output
        dtype = np.result_type(a, b, np.float32)
        a = np.asarray(a, dtype=dtype)
        b = np.asarray(b, dtype=dtype)
        out = np.empty(np.broadcast(a, b).shape, dtype=dtype)
        mask = b != 0
        mask = np.broadcast_to(mask, out.shape)
        if mode == 'normal':
            # Standard numpy divide (will produce inf/nan for invalid denominators)
            np.divide(a, b, out=out, where=mask)
            out[~mask] = np.nan if np.issubdtype(dtype, np.floating) else 0
        elif mode == 'zero':
            np.divide(a, b, out=out, where=mask)
            out[~mask] = 0
        elif mode == 'max':
            np.divide(a, b, out=out, where=mask)
            if np.issubdtype(dtype, np.integer):
                maxval = np.iinfo(dtype).max
            else:
                maxval = np.finfo(dtype).max
            out[~mask] = maxval
        elif mode == 'limit':
            # Future-proof: return a tuple (value, is_limit)
            np.divide(a, b, out=out, where=mask)
            import collections
            LimitResult = collections.namedtuple('LimitResult', ['value', 'is_limit'])
            is_limit = ~mask
            return LimitResult(out, is_limit)
        else:
            raise ValueError(f"Unknown divide mode: {mode}")
        return out
    def argwhere_(self):
        import numpy as np
        return np.argwhere(self.data)
    def swapaxes_(self, axis1, axis2):
        return self.data.swapaxes(axis1, axis2)
    def empty_(self, size, dtype=None, device=None):
        import numpy as np
        return np.empty(size, dtype=self._torch_dtype_to_numpy(dtype) if dtype is not None else None)
    def allclose_(self, other, rtol=1e-5, atol=1e-8, equal_nan=False):
        import numpy as np
        if not isinstance(other, type(self)):
            other = type(self)(other)
        return np.allclose(self.data, other.data, rtol=rtol, atol=atol, equal_nan=equal_nan)
    def isfinite_(self):
        import numpy as np
        return np.isfinite(self.data)
    def all_(self, dim=None):
        import numpy as np
        return np.all(self.data, axis=dim)
    def isnan_(self):
        import numpy as np
        return np.isnan(self.data)

    def isinf_(self):
        import numpy as np
        return np.isinf(self.data)
    def nonzero_(self, as_tuple: bool = False):
        import numpy as np
        result = np.nonzero(self.data)
        if as_tuple:
            return result
        # Stack indices for non-tuple output (like torch)
        return np.stack(result, axis=1)
    def any_(self, dim=None):
        import numpy as np
        return np.any(self.data, axis=dim)

    def argmax_(self, dim=None, keepdim=False):
        arr = self.data
        if dim is None:
            return np.asarray(np.argmax(arr))
        idx = np.argmax(arr, axis=dim)
        if keepdim:
            idx = np.expand_dims(idx, axis=dim)
        return np.asarray(idx)
    def where_(self, x, y):
        import numpy as np
        x = x.data if isinstance(x, AbstractTensor) else x
        y = y.data if isinstance(y, AbstractTensor) else y
        return np.where(self.data, x, y)

    def maximum_(self, other):
        import numpy as np
        other = other.data if isinstance(other, AbstractTensor) else other
        return np.maximum(self.data, other)

    def minimum_(self, other):
        import numpy as np
        other = other.data if isinstance(other, AbstractTensor) else other
        return np.minimum(self.data, other)

    def atan2_(self, other):
        import numpy as np
        other = other.data if isinstance(other, AbstractTensor) else other
        return _contract.route("atan2", np.arctan2, self.data, other)

    def copysign_(self, other):
        import numpy as np
        other = other.data if isinstance(other, AbstractTensor) else other
        return np.copysign(self.data, other)

    def complex_(self, imag):
        import numpy as np
        imag = imag.data if isinstance(imag, AbstractTensor) else imag
        return self.data.astype(np.result_type(self.data, 1j)) + 1j * np.asarray(imag)

    def clamp_(self, min_val=None, max_val=None):
        import numpy as np
        return np.clip(self.data, a_min=min_val, a_max=max_val)

    def clamp_min_(self, min_val):
        import numpy as np
        return np.maximum(self.data, min_val)

    def clamp_min(self, min_val):
        return super().clamp_min(min_val)

    def clamp_max_(self, max_val):
        import numpy as np
        return np.minimum(self.data, max_val)

    def greater_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data > value

    def greater_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data >= value

    def less_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data <= value

    def less_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data < value

    def equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data == value

    def logical_not_(self):
        import numpy as np
        return np.logical_not(self.data)

    def logical_and_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.logical_and(self.data, value)

    def logical_or_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.logical_or(self.data, value)

    def logical_xor_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.logical_xor(self.data, value)

    def bitand_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.bitwise_and(self.data, value)

    def bitor_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.bitwise_or(self.data, value)

    def bitxor_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.bitwise_xor(self.data, value)

    def shl_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.left_shift(self.data, value)

    def shr_(self, value):
        import numpy as np
        value = value.data if isinstance(value, AbstractTensor) else value
        return np.right_shift(self.data, value)

    def sqrt_(self):
        import numpy as np
        return np.sqrt(self.data)

    def exp_(self):
        import numpy as np
        return _contract.route("exp", np.exp, self.data)

    def log_(self):
        import numpy as np
        return _contract.route("log", np.log, self.data)

    def real_(self):
        import numpy as np
        return np.real(self.data)

    def imag_(self):
        import numpy as np
        return np.imag(self.data)

    def neg_(self):
        return -self.data

    def abs_(self):
        import numpy as np
        return np.abs(self.data)

    def invert_(self):
        import numpy as np
        return np.invert(self.data)

    def round_(self, n=None):
        import numpy as np
        # np.round's `decimals` must be an int; it does not accept None the
        # way this hook's own default does, so the untested default arg
        # crashed every call that omitted `n` -- which was every call, since
        # no public `.round()` wrapper existed until now.
        return np.round(self.data, n if n is not None else 0)

    def trunc_(self):
        import numpy as np
        return np.trunc(self.data)

    def floor_(self):
        import numpy as np
        return np.floor(self.data)

    def ceil_(self):
        import numpy as np
        return np.ceil(self.data)

    def __trunc__(self):
        import numpy as np
        if self.data.size != 1:
            raise TypeError("Only scalar tensors can be converted to int")
        return int(np.trunc(self.data).item())

    def softmax_(self, dim):
        import numpy as np
        x = self.data
        x_max = np.max(x, axis=dim, keepdims=True)
        e_x = _contract.route("exp", np.exp, x - x_max)
        return e_x / np.sum(e_x, axis=dim, keepdims=True)

    def log_softmax_(self, dim):
        import numpy as np
        x = self.data
        x_max = np.max(x, axis=dim, keepdims=True)
        e_x = _contract.route("exp", np.exp, x - x_max)
        softmax = e_x / np.sum(e_x, axis=dim, keepdims=True)
        return _contract.route("log", np.log, softmax)

    def permute_(self, dims):
        import numpy as np
        return np.transpose(self.data, axes=dims)

    def transpose_(self, dim0, dim1):
        import numpy as np
        axes = list(range(self.data.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return np.transpose(self.data, axes)
    def reshape_(self, shape):
        import numpy as np
        return np.reshape(self.data, shape)
    def flatten_(self, start_dim=0, end_dim=-1):
        import numpy as np
        arr = self.data
        ndim = arr.ndim
        if start_dim < 0:
            start_dim += ndim
        if end_dim < 0:
            end_dim += ndim
        flat_dim = int(np.prod(arr.shape[start_dim:end_dim + 1]))
        new_shape = arr.shape[:start_dim] + (flat_dim,) + arr.shape[end_dim + 1 :]
        return arr.reshape(new_shape)
    def unsqueeze_(self, dim: int):
        import numpy as np
        return np.expand_dims(self.data, axis=dim)
    def squeeze_(self, dim: int | None = None):
        import numpy as np
        return np.squeeze(self.data, axis=dim) if dim is not None else np.squeeze(self.data)

    def unravel_index_(self, shape):
        import numpy as np
        result = np.unravel_index(self.data, shape)
        if np.isscalar(self.data) or (isinstance(self.data, np.ndarray) and self.data.ndim == 0):
            return tuple(int(x) for x in result)
        return result

    def noop(self, *_, **__):
        """Identity operator used for boundary stubs.

        Returning ``self + 0`` preserves autograd tracking while leaving the
        tensor value unchanged.
        """
        return self + 0
    def __init__(self, track_time: bool = False, tape=None, requires_grad: bool = False):
        super().__init__(track_time=track_time, tape=tape, requires_grad=requires_grad)

    def _apply_operator__(self, op: str, left: Any, right: Any):
        """Apply arithmetic operators on NumPy arrays."""
        from .abstraction import AbstractTensor
        a = left._AbstractTensor__unwrap() if isinstance(left, AbstractTensor) else left
        b = right._AbstractTensor__unwrap() if isinstance(right, AbstractTensor) else right
        if op == "neg":
            return -a
        if op == "abs":
            return np.abs(a)
        if op == "sqrt":
            return np.sqrt(a)
        if op == "exp":
            return _contract.route("exp", np.exp, a)
        if op == "log":
            return _contract.route("log", np.log, a)
        if op == "round":
            return np.round(a)
        if op == "trunc":
            return np.trunc(a)
        if op == "floor":
            return np.floor(a)
        if op == "ceil":
            return np.ceil(a)
        if op == "isfinite":
            return np.isfinite(a)
        if op == "isnan":
            return np.isnan(a)
        if op == "isinf":
            return np.isinf(a)
        if op == "logical_not":
            return np.logical_not(a)
        if op == "invert":
            return np.invert(a)
        if op == "sin":
            return _contract.route("sin", np.sin, a)
        if op == "cos":
            return _contract.route("cos", np.cos, a)
        if op == "tan":
            return _contract.route("tan", np.tan, a)
        if op == "asin":
            return _contract.route("asin", np.arcsin, a)
        if op == "acos":
            return _contract.route("acos", np.arccos, a)
        if op == "atan":
            return _contract.route("atan", np.arctan, a)
        if op == "sinh":
            return _contract.route("sinh", np.sinh, a)
        if op == "cosh":
            return _contract.route("cosh", np.cosh, a)
        if op == "tanh":
            return _contract.route("tanh", np.tanh, a)
        if op == "asinh":
            return _contract.route("asinh", np.arcsinh, a)
        if op == "acosh":
            return _contract.route("acosh", np.arccosh, a)
        if op == "atanh":
            return _contract.route("atanh", np.arctanh, a)
        if op in ("add", "iadd"):
            return a + b
        if op == "radd":
            return a + b
        if op in ("sub", "isub"):
            return a - b
        if op == "rsub":
            return a - b
        if op in ("mul", "imul"):
            return a * b
        if op == "rmul":
            return a * b
        if op in ("truediv", "itruediv", "rtruediv"):
            return self._safe_divide(a, b)
        if op in ("floordiv", "ifloordiv"):
            return np.floor_divide(a, b)
        if op == "rfloordiv":
            return np.floor_divide(a, b)
        if op in ("mod", "imod"):
            return np.mod(a, b)
        if op == "rmod":
            return np.mod(a, b)
        if op in ("pow", "ipow"):
            return _contract.route("pow", np.power, a, b)
        if op == "rpow":
            return _contract.route("pow", np.power, a, b)
        if op == "less":
            return np.less(a, b)
        if op == "less_equal":
            return np.less_equal(a, b)
        if op == "greater":
            return np.greater(a, b)
        if op == "greater_equal":
            return np.greater_equal(a, b)
        if op == "equal":
            return np.equal(a, b)
        if op == "not_equal":
            return np.not_equal(a, b)
        if op == "maximum":
            return np.maximum(a, b)
        if op == "minimum":
            return np.minimum(a, b)
        if op in ("matmul", "imatmul"):
            return a @ b
        if op == "rmatmul":
            return a @ b
        raise NotImplementedError(f"Operator {op} not implemented for NumPy backend.")

    def _torch_dtype_to_numpy(self, dtype):
        if dtype is None:
            return None
        # A torch dtype exists only where torch is already loaded.
        torch = sys.modules.get("torch")
        if torch is not None:
            if dtype == torch.float32:
                return np.float32
            if dtype == torch.int64:
                return np.int64
            if dtype == torch.float64:
                return np.float64
            if dtype == torch.int32:
                return np.int32
            if dtype == torch.bool:
                return np.bool_
        # NumPy dtype objects and ordinary dtype strings are already a valid
        # backend-neutral spelling.  This also preserves the dtype requested
        # by TensorPool instead of silently allocating its buffers as float64.
        try:
            return np.dtype(dtype)
        except (TypeError, ValueError):
            return None

    def full_(self, size, fill_value, dtype, device):
        return np.full(size, fill_value, dtype=self._torch_dtype_to_numpy(dtype))

    def zeros_(self, size, dtype, device):
        return np.zeros(size, dtype=self._torch_dtype_to_numpy(dtype))

    def clone_(self, tensor=None):
        tensor = self._AbstractTensor__unwrap(tensor if tensor is not None else self.data)
        return np.array(tensor, copy=True)

    def to_device_(self, device):
        return self.data

    def get_device_(self):
        return "cpu"

    def get_dtype_(self):
        # The array's own numpy dtype -- the same vocabulary as this
        # backend's ``float_dtype_``/``long_dtype_``/``bool_dtype_``.  It used
        # to be translated to a torch dtype whenever torch was importable, so
        # a NumPy tensor named its dtype differently per machine: ``t.dtype ==
        # t.long_dtype_`` was False for an int64 tensor, and the compiler
        # recorded ``"torch.float32"`` for a NumPy feed and then raised in
        # ``np.dtype("torch.float32")`` (glsl_deployment_strategy, the
        # broadcast descriptor rule) on any machine with torch installed.
        return self.data.dtype

    def item_(self):
        return self.data.item()

    def max_(self, tensor=None, dim=None, keepdim=False):
        data = self._AbstractTensor__unwrap(tensor if tensor is not None else self.data)
        return np.asarray(np.max(data, axis=dim, keepdims=keepdim))

    def long_cast_(self, tensor):
        return self._AbstractTensor__unwrap(tensor).astype(np.int64)

    # The dtype casts are called receiver-style by abstraction_methods
    # (``self.long_()``); ``to_dtype_`` here already reads ``self.data``, so
    # an explicit tensor argument casts that array with the same dtype map.
    def _cast_(self, tensor, dtype: str):
        if tensor is None:
            return self.to_dtype_(dtype)
        return np.asarray(self._AbstractTensor__unwrap(tensor)).astype(
            {"float": np.float32, "double": np.float64, "int": np.int32,
             "long": np.int64, "bool": np.bool_}[dtype]
        )

    def float_(self, tensor=None):
        return self._cast_(tensor, "float")

    def double_(self, tensor=None):
        return self._cast_(tensor, "double")

    def int_(self, tensor=None):
        return self._cast_(tensor, "int")

    def long_(self, tensor=None):
        return self._cast_(tensor, "long")

    def bool_(self, tensor=None):
        return self._cast_(tensor, "bool")

    def not_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data != value

    def arange_(self, start, end, step=1, *, dtype=None, device=None):
        np_dtype = self._torch_dtype_to_numpy(dtype) if dtype is not None else None
        return np.arange(start, end, step, dtype=np_dtype)

    def select_by_indices_(self, tensor, indices_dim0, indices_dim1):
        tensor = self._AbstractTensor__unwrap(tensor)
        i0 = self._AbstractTensor__unwrap(indices_dim0)
        i1 = self._AbstractTensor__unwrap(indices_dim1)
        return tensor[i0, i1]

    def log_softmax_tensor_(self, tensor, dim):
        tensor = self._AbstractTensor__unwrap(tensor)
        e_x = _contract.route(
            "exp", np.exp, tensor - np.max(tensor, axis=dim, keepdims=True)
        )
        softmax = e_x / np.sum(e_x, axis=dim, keepdims=True)
        return _contract.route("log", np.log, softmax)

    def topk_(self, k, dim):
        tensor = self.data
        if dim < 0:
            dim = tensor.ndim + dim
        sorted_indices = np.argsort(tensor, axis=dim)
        idx_slice = [slice(None)] * tensor.ndim
        idx_slice[dim] = slice(tensor.shape[dim] - k, tensor.shape[dim])
        top_k_indices_ascending = sorted_indices[tuple(idx_slice)]
        top_k_indices = np.flip(top_k_indices_ascending, axis=dim)
        values = np.take_along_axis(tensor, top_k_indices, axis=dim)
        return values, top_k_indices

    def stack_(self, tensors, dim=0):
        tensors = [self._AbstractTensor__unwrap(t) for t in tensors]
        return np.stack(tensors, axis=dim)

    def pad_(self, pad, value=0.0, mode="constant"):
        tensor = self.data
        scalar_width = isinstance(pad, (int, np.integer))
        if scalar_width:
            np_pad_width = [(int(pad), int(pad))] * tensor.ndim
            numpy_widths = True
        else:
            numpy_widths = bool(pad) and all(
            isinstance(pair, (tuple, list)) and len(pair) == 2
            for pair in pad
            )
        if scalar_width:
            pass
        elif numpy_widths:
            if len(pad) != tensor.ndim:
                raise ValueError(
                    "NumPy-style padding must provide one pair per dimension."
                )
            np_pad_width = [tuple(map(int, pair)) for pair in pad]
        else:
            if len(pad) % 2 != 0:
                raise ValueError("Padding length must be even.")
            num_dims_to_pad = len(pad) // 2
            if num_dims_to_pad > tensor.ndim:
                raise ValueError("Padding tuple length implies padding more dimensions than tensor has.")
            np_pad_width = []
            for _ in range(tensor.ndim - num_dims_to_pad):
                np_pad_width.append((0, 0))
            for i in range(num_dims_to_pad):
                left = pad[-2 * (i + 1)]
                right = pad[-2 * (i + 1) + 1]
                np_pad_width.append((left, right))
        if mode == "constant":
            return np.pad(
                tensor,
                pad_width=np_pad_width,
                mode=mode,
                constant_values=value,
            )
        return np.pad(tensor, pad_width=np_pad_width, mode=mode)

    def pad2d_(self, pad, value=0.0):
        pl, pr, pt, pb = pad
        return np.pad(
            self.data,
            ((0, 0), (0, 0), (pt, pb), (pl, pr)),
            mode="constant",
            constant_values=float(value),
        )

    def unfold2d_(self, kernel_size, stride=1, padding=0, dilation=1):
        kH, kW = _to_tuple2(kernel_size)
        sH, sW = _to_tuple2(stride)
        pH, pW = _to_tuple2(padding)
        dH, dW = _to_tuple2(dilation)
        x = np.pad(
            self.data,
            ((0, 0), (0, 0), (pH, pH), (pW, pW)),
            mode="constant",
        )
        N, C, H, W = x.shape
        eKH, eKW = (kH - 1) * dH + 1, (kW - 1) * dW + 1
        win = sliding_window_view(x, window_shape=(eKH, eKW), axis=(2, 3))
        win = win[:, :, ::sH, ::sW, ::dH, ::dW]
        N, C, Hout, Wout, KH, KW = win.shape
        patches = win.transpose(0, 1, 4, 5, 2, 3).reshape(N, C * KH * KW, Hout * Wout)
        return patches

    def fold2d_(
        self,
        output_size,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
    ):
        N, C, H, W = output_size
        kH, kW = _to_tuple2(kernel_size)
        sH, sW = _to_tuple2(stride)
        pH, pW = _to_tuple2(padding)
        dH, dW = _to_tuple2(dilation)
        Hpad, Wpad = H + 2 * pH, W + 2 * pW
        eKH, eKW = (kH - 1) * dH + 1, (kW - 1) * dW + 1
        Hout = (Hpad - eKH) // sH + 1
        Wout = (Wpad - eKW) // sW + 1
        cols6 = self.data.reshape(N, C, kH, kW, Hout, Wout)
        ypad = np.zeros((N, C, Hpad, Wpad), dtype=self.data.dtype)
        for i in range(kH):
            hi = i * dH
            hi_end = hi + sH * Hout
            for j in range(kW):
                wj = j * dW
                wj_end = wj + sW * Wout
                np.add.at(
                    ypad,
                    (slice(None), slice(None), slice(hi, hi_end, sH), slice(wj, wj_end, sW)),
                    cols6[:, :, i, j, :, :],
                )
        return ypad[:, :, pH : Hpad - pH or None, pW : Wpad - pW or None]

    def cat_(self, tensors, dim=0):
        tensors = [self._AbstractTensor__unwrap(t) for t in tensors]
        return np.concatenate(tensors, axis=dim)

    def pad_cat_(self, tensors, dim=0, pad_value=0):
        import numpy as np

        arrays = [self._AbstractTensor__unwrap(t) for t in tensors]
        if not arrays:
            return np.array([])

        ndim = arrays[0].ndim
        for arr in arrays:
            if arr.ndim != ndim:
                raise ValueError("all tensors must have the same number of dimensions")

        max_shape = list(arrays[0].shape)
        for arr in arrays[1:]:
            for i, size in enumerate(arr.shape):
                if i == dim:
                    continue
                if size > max_shape[i]:
                    max_shape[i] = size

        padded = []
        for arr in arrays:
            pad_width = []
            for i, size in enumerate(arr.shape):
                if i == dim:
                    pad_width.append((0, 0))
                else:
                    pad_width.append((0, max_shape[i] - size))
            padded.append(np.pad(arr, pad_width, mode="constant", constant_values=pad_value))

        return np.concatenate(padded, axis=dim)

    def expand_(self, shape):
        import numpy as np

        target_shape = tuple(shape)
        orig_ndim = self.data.ndim
        if len(target_shape) < orig_ndim:
            raise ValueError(
                f"expand_ requires shape with at least {orig_ndim} dimensions, got {len(target_shape)}"
            )

        arr = self.data
        if len(target_shape) > orig_ndim:
            arr = arr.reshape((1,) * (len(target_shape) - orig_ndim) + arr.shape)

        new_shape: List[int] = []
        for i, (current, desired) in enumerate(zip(arr.shape, target_shape)):
            if desired == -1:
                new_shape.append(current)
            elif current == desired or current == 1:
                if desired < 0:
                    raise ValueError(
                        f"dimension {i} must be -1 or >= 0, got {desired}"
                    )
                new_shape.append(desired)
            else:
                raise ValueError(
                    f"cannot expand dimension {i} from {current} to {desired}"
                )

        return np.broadcast_to(arr, tuple(new_shape))
    def repeat_interleave_(self, repeats=1, dim=None):
        if dim is None:
            dim = 0
        return np.repeat(self.data, repeats, axis=dim)

    def copyto_(self, src, *, where=None, casting="same_kind"):
        import numpy as np
        s = self._AbstractTensor__unwrap(src)
        w = True if where is None else self._AbstractTensor__unwrap(where)
        np.copyto(self.data, s, casting=casting, where=w)
        return self.data

    def cumsum_(self, dim=0):
        import numpy as np
        return np.cumsum(self.data, axis=dim)

    def repeat_(self, repeats=None, dim: int = 0):
        """Repeat tensor along ``dim`` ``repeats`` times using NumPy."""
        if repeats is None:
            raise ValueError("repeats must be specified for NumPy backend")
        if isinstance(repeats, int):
            reps = [1] * self.data.ndim
            reps[dim] = repeats
            return np.tile(self.data, reps)
        elif isinstance(repeats, (tuple, list)):
            return np.tile(self.data, repeats)
        else:
            raise TypeError("repeats must be int or tuple for NumPy backend")

    def view_flat_(self):
        return self.data.reshape(-1)

    def coalesce(self):
        return self

    @staticmethod
    def einsum_(equation, *operands):
        import numpy as np
        return np.einsum(equation, *operands)

    def assign_at_indices_(self, indices_dim0, indices_dim1, values_to_assign):
        t = self.data
        v = self._AbstractTensor__unwrap(values_to_assign)
        i0 = self._AbstractTensor__unwrap(indices_dim0)
        i1 = self._AbstractTensor__unwrap(indices_dim1)
        t[i0, i1] = v
        return t

    def increment_at_indices_(self, mask):
        t = self.data
        m = self._AbstractTensor__unwrap(mask)
        t[m] += 1
        return t

    def clamp_(self, min_val=None, max_val=None):
        return np.clip(self.data, a_min=min_val, a_max=max_val)

    def shape_(self):
        v = self.data
        try:
            return tuple(v.shape)
        except Exception:
            return ()

    def numel_(self):
        return self.data.size

    def mean_(self, dim=None, keepdim=False):
        return np.asarray(np.mean(self.data, axis=dim, keepdims=keepdim))

    def sum_(self, dim=None, keepdim=False):
        return np.asarray(np.sum(self.data, axis=dim, keepdims=keepdim))

    def prod_(self, dim=None, keepdim=False):
        """Return the product of tensor elements along a dimension."""
        import numpy as np
        return np.asarray(np.prod(self.data, axis=dim, keepdims=keepdim))

    def min_(self, dim=None, keepdim=False):
        return np.asarray(np.min(self.data, axis=dim, keepdims=keepdim))

    def pow_(self, exponent: float):
        return _contract.route("pow", np.power, self.data, exponent)

    def sqrt_(self):
        return np.sqrt(self.data)

    def tensor_from_list_(self, data, dtype, device):
        if isinstance(data, np.ndarray):
            # An array is copied as an array: no per-element Python list.
            return np.array(data, dtype=self._torch_dtype_to_numpy(dtype))
        if not isinstance(data, (list, tuple)):
            try:
                data = data.tolist()
                auto_converted = True
            except Exception:
                auto_converted = False
        else:
            auto_converted = False
        if auto_converted:
            print("[TensorBackend:numpy] Auto-converted input to list for tensor_from_list_()")
        return np.array(data, dtype=self._torch_dtype_to_numpy(dtype))

    def boolean_mask_select_(self, mask):
        tensor = self.data
        m = self._AbstractTensor__unwrap(mask)
        return tensor[m]

    @property
    def _pi(self):
        return np.pi

    def tolist_(self):
        return self._AbstractTensor__unwrap(self.data).tolist()

    def index_select_(self, dim, indices):
        tensor = self.data
        idx = np.asarray(self._AbstractTensor__unwrap(indices))
        if idx.dtype.kind == "f":
            # The traced lanes (repository SSA, native, wasm, WGSL) carry an index as a
            # float value that holds a whole number; the eager lane reads it the same way.
            idx = idx.astype(np.int64)
        return np.take(tensor, idx, axis=dim)

    def argmin_(self, dim=None, keepdim=False):
        arr = self.data
        if dim is None:
            return np.asarray(np.argmin(arr))
        idx = np.argmin(arr, axis=dim)
        if keepdim:
            idx = np.expand_dims(idx, axis=dim)
        return np.asarray(idx)

    def nbytes_(self) -> int:
        return int(self.data.nbytes)

    def diag_(self, offset: int = 0):
        import numpy as np
        return np.diag(self.data, k=offset)

    def interpolate_(self, size):
        arr = np.array(self.data)
        if len(size) != arr.ndim:
            raise ValueError("size must match tensor dimensions")
        def interp_axis(a, new_len, axis):
            old_len = a.shape[axis]
            if old_len == new_len:
                return a
            old_idx = np.arange(old_len)
            new_idx = np.linspace(0, old_len - 1, new_len)
            a = np.swapaxes(a, 0, axis)
            out_shape = (new_len,) + a.shape[1:]
            out = np.empty(out_shape, dtype=a.dtype)
            for idx in np.ndindex(a.shape[1:]):
                out[(slice(None),) + idx] = np.interp(new_idx, old_idx, a[(slice(None),) + idx])
            return np.swapaxes(out, 0, axis)
        result = arr
        for d in range(arr.ndim):
            result = interp_axis(result, size[d], d)
        return result

    def save_(self, filepath: str) -> None:
        np.save(filepath, self.data)

    def load_(self, filepath: str, dtype, device):
        arr = np.load(f"{filepath}.npy") if not filepath.endswith('.npy') else np.load(filepath)
        if dtype is not None:
            arr = arr.astype(self._torch_dtype_to_numpy(dtype))
        return arr

    def to_dtype_(self, dtype: str = "float"):
        import numpy as np
        tensor = self.data
        aliases = {
            "float": np.float32, "float32": np.float32, "f32": np.float32,
            "float64": np.float64, "double": np.float64, "f64": np.float64,
            "int": np.int32, "int32": np.int32, "i32": np.int32,
            "int64": np.int64, "long": np.int64, "i64": np.int64,
            "uint8": np.uint8, "byte": np.uint8,
            "bool": np.bool_,
        }
        if dtype in aliases:
            return tensor.astype(aliases[dtype])
        # A caller may also hand in a torch dtype object (this backend's
        # values round-trip through torch-shaped dtype descriptors in a few
        # places) or any dtype spelling numpy itself understands (e.g.
        # "complex64", a np.dtype instance). Try the existing torch/numpy
        # normaliser before giving up -- but give up loudly rather than
        # silently coercing to float32, since that was a silent numeric
        # change disguised as a no-op.
        resolved = self._torch_dtype_to_numpy(dtype)
        if resolved is not None:
            return tensor.astype(resolved)
        raise ValueError(
            f"NumPyTensorOperations.to_dtype_: unrecognised dtype {dtype!r}"
        )

    @property
    def long_dtype_(self):
        return np.int64

    @property
    def bool_dtype_(self):
        return np.bool_

    @property
    def float_dtype_(self):
        return np.float32

    tensor_type_ = np.ndarray

    @staticmethod
    def from_numpy(source_ops, tensor, target_ops):
        # If already numpy, just return the data (clone if needed)
        if isinstance(source_ops, NumPyTensorOperations):
            arr = source_ops.data
        else:
            import numpy as np
            arr = np.array(tensor.data, copy=False)
        result = type(target_ops)(track_time=target_ops.track_time)
        result.data = arr
        return result

    @staticmethod
    def from_torch(source_ops, tensor, target_ops):
        import numpy as np
        t = tensor.data if hasattr(tensor, "data") else tensor
        arr = t.detach().cpu().numpy()
        result = type(target_ops)(track_time=target_ops.track_time)
        result.data = arr
        return result

    @staticmethod
    def from_pure(source_ops, tensor, target_ops):
        import numpy as np
        data = tensor.data if hasattr(tensor, "data") else tensor
        result = type(target_ops)(track_time=target_ops.track_time)
        result.data = np.array(data)
        return result

    @staticmethod
    def from_jax(source_ops, tensor, target_ops):
        import numpy as np
        data = tensor.data if hasattr(tensor, "data") else tensor
        result = type(target_ops)(track_time=target_ops.track_time)
        result.data = np.array(data)
        return result

    def get_shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    def get_ndims(self) -> int:
        return self.data.ndim

    # ---------------- FFT family -----------------
    def fft_(self, n: int | None = None, axis: int = -1, norm: str | None = None):
        import numpy as np
        return np.fft.fft(self.data, n=n, axis=axis, norm=norm)

    def ifft_(self, n: int | None = None, axis: int = -1, norm: str | None = None):
        import numpy as np
        return np.fft.ifft(self.data, n=n, axis=axis, norm=norm)

    def rfft_(self, n: int | None = None, axis: int = -1, norm: str | None = None):
        import numpy as np
        return np.fft.rfft(self.data, n=n, axis=axis, norm=norm)

    def irfft_(self, n: int | None = None, axis: int = -1, norm: str | None = None):
        import numpy as np
        return np.fft.irfft(self.data, n=n, axis=axis, norm=norm)

    def rfftfreq_(self, n: int, d: float = 1.0):
        import numpy as np
        return np.fft.rfftfreq(n, d=d)

    def fftfreq_(self, n: int, d: float = 1.0):
        import numpy as np
        return np.fft.fftfreq(n, d=d)

    def scatter_sum_(self, dim, index, src):
        """``self`` plus ``src`` accumulated at ``index`` along ``dim``, repeated
        destinations summed (``np.add.at``)."""
        import numpy as np
        out = np.array(self.data, copy=True)
        idx = np.asarray(self._AbstractTensor__unwrap(index)).astype(np.int64).reshape(-1)
        # Preserve source precision until np.add.at casts each accumulated result.
        # Pre-casting float64 -16777215.5 loses the 0.5 residual when added to
        # float32 16777216; pre-casting 0.8 makes int64 -1 stay -1 instead of 0.
        values = np.asarray(self._AbstractTensor__unwrap(src))
        indexer = (slice(None),) * (dim % out.ndim) + (idx,)
        np.add.at(out, indexer, values)
        return out

    # _tensor_from_list is provided centrally by AbstractTensor; do not duplicate here.

_AUTHORED_NUMPY_TENSOR_CLASS = NumPyTensorOperations
_AUTHORED_NUMPY_ARANGE = (
    NumPyTensorOperations.arange_, NumPyTensorOperations.arange_.__code__, np.arange,
)
_AUTHORED_NUMPY_SCALAR_ARRAY = np.array
register_backend("numpy", NumPyTensorOperations)
