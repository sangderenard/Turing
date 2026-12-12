"""PyTorch implementation of :class:`AbstractTensor`."""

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


try:
    from typing import Any, Tuple, List, Optional, Union
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None  # type: ignore
    F = None  # type: ignore
except Exception:
    import sys
    print("PyTorch backend failed to import")
    sys.exit(1)

from .abstraction import AbstractTensor

# The backend's one dtype spelling table (it was ``to_dtype_``'s private
# chain).  AbstractTensor passes dtypes as NumPy-style strings, which NumPy
# takes natively and torch refuses, so every constructor resolves through
# this; measured: ``AbstractTensor.arange(..., dtype="int64")`` on this
# backend raised TypeError inside torch.arange.
_TORCH_DTYPE_SPELLINGS = (
    (("float", "float32", "f32"), "float32"),
    (("float64", "double", "f64"), "float64"),
    (("float16", "half", "f16"), "float16"),
    (("int", "int32", "i32"), "int32"),
    (("int64", "long", "i64"), "int64"),
    (("int16", "i16"), "int16"),
    (("int8", "i8"), "int8"),
    (("uint8", "byte"), "uint8"),
    (("bool",), "bool"),
    (("complex64", "c64"), "complex64"),
    (("complex128", "c128", "cdouble"), "complex128"),
)


def _torch_dtype(dtype):
    """``None`` / a torch dtype / a NumPy dtype / a spelling -> torch dtype or None."""
    if dtype is None:
        return None
    import torch
    if isinstance(dtype, torch.dtype):
        return dtype
    name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None) or str(dtype)
    if name == "bool_":
        name = "bool"
    for spellings, torch_name in _TORCH_DTYPE_SPELLINGS:
        if name in spellings:
            return getattr(torch, torch_name)
    raise ValueError(f"PyTorchTensorOperations: unrecognised dtype {dtype!r}")


class PyTorchTensorOperations(AbstractTensor):
    _compare_broadcasts = True  # ``==``/``<``/... go straight to the array compare
    supports_native_batched_matmul = True
    def argwhere_(self):
        import torch
        return torch.nonzero(self.data, as_tuple=False)
    def swapaxes_(self, axis1, axis2):
        return self.data.swapaxes(axis1, axis2)
    def empty_(self, size, dtype=None, device=None):
        import torch
        return torch.empty(size, dtype=_torch_dtype(dtype), device=device or self.default_device)
    def diag_(self, offset: int = 0):
        import torch
        return torch.diag(self.data, diagonal=offset)
    def allclose_(self, other, rtol=1e-5, atol=1e-8, equal_nan=False):
        import torch
        if not isinstance(other, type(self)):
            other = type(self)(other)
        return torch.allclose(self.data, other.data, rtol=rtol, atol=atol, equal_nan=equal_nan)
    def isfinite_(self):
        import torch
        return torch.isfinite(self.data)
    def all_(self, dim=None):
        import torch
        return torch.all(self.data, dim=dim)
    def isnan_(self):
        import torch
        return torch.isnan(self.data)

    def isinf_(self):
        import torch
        return torch.isinf(self.data)
    def nonzero_(self, as_tuple: bool = False):
        import torch
        return torch.nonzero(self.data, as_tuple=as_tuple)
    def any_(self, dim=None):
        import torch
        return torch.any(self.data, dim=dim)
    def max_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            out = x.max()
            return out if not keepdim else out.view(*([1] * x.dim()))
        vals, _ = x.max(dim=dim, keepdim=keepdim)
        return vals

    def argmax_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            return x.argmax()
        return x.argmax(dim=dim, keepdim=keepdim)
    def where_(self, x, y):
        import torch
        x = x.data if isinstance(x, AbstractTensor) else x
        y = y.data if isinstance(y, AbstractTensor) else y
        # The selection rule is ``a if bool(c) else b`` (the scalar kernel,
        # NumPy's where): a non-bool condition selects by truthiness.  torch
        # refuses a non-bool condition; measured: the dt controller's
        # ``_propose_dt_pen`` passes a float presence mask
        # (error_present * error_limits_present) and raised here.
        condition = self.data if self.data.dtype == torch.bool else self.data != 0
        return torch.where(condition, x, y)

    def maximum_(self, other):
        import torch
        other = other.data if isinstance(other, AbstractTensor) else other
        if not isinstance(other, torch.Tensor):
            other = torch.as_tensor(
                other,
                dtype=self.data.dtype,
                device=self.data.device,
            )
        return torch.maximum(self.data, other)

    def minimum_(self, other):
        import torch
        other = other.data if isinstance(other, AbstractTensor) else other
        if not isinstance(other, torch.Tensor):
            other = torch.as_tensor(
                other,
                dtype=self.data.dtype,
                device=self.data.device,
            )
        return torch.minimum(self.data, other)

    def complex_(self, imag):
        import torch
        imag = imag.data if isinstance(imag, AbstractTensor) else imag
        if not isinstance(imag, torch.Tensor):
            imag = torch.as_tensor(
                imag, dtype=self.data.dtype, device=self.data.device,
            )
        return torch.complex(self.data, imag)

    def clamp_(self, min_val=None, max_val=None):
        import torch
        return torch.clamp(self.data, min=min_val, max=max_val)

    def clamp_min_(self, min_val):
        import torch
        return torch.clamp_min(self.data, min_val)

    def clamp_max_(self, max_val):
        import torch
        return torch.clamp_max(self.data, max_val)

    def greater_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data > value

    def greater_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data >= value

    def less_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data <= value

    def equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data == value

    def logical_not_(self):
        import torch
        return torch.logical_not(self.data)

    def logical_and_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.logical_and(self.data, value)

    def logical_or_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.logical_or(self.data, value)

    def logical_xor_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.logical_xor(self.data, value)

    def bitand_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.bitwise_and(self.data, value)

    def bitor_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.bitwise_or(self.data, value)

    def bitxor_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.bitwise_xor(self.data, value)

    def shl_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.bitwise_left_shift(self.data, value)

    def shr_(self, value):
        import torch
        value = value.data if isinstance(value, AbstractTensor) else value
        return torch.bitwise_right_shift(self.data, value)

    def sqrt_(self):
        import torch
        return torch.sqrt(self.data)

    def exp_(self):
        import torch
        return torch.exp(self.data)

    def log_(self):
        import torch
        return torch.log(self.data)

    def real_(self):
        return self.data.real

    def imag_(self):
        return self.data.imag

    def neg_(self):
        return -self.data

    def abs_(self):
        import torch
        return torch.abs(self.data)

    def invert_(self):
        import torch
        return torch.bitwise_not(self.data)

    def round_(self, n=None):
        import torch
        return torch.round(self.data, decimals=n) if n is not None else torch.round(self.data)

    def trunc_(self):
        import torch
        return torch.trunc(self.data)

    def floor_(self):
        import torch
        return torch.floor(self.data)

    def ceil_(self):
        import torch
        return torch.ceil(self.data)
    
    @property
    def _pi(self):
        return torch.pi

    def __trunc__(self):
        import torch
        if self.data.numel() != 1:
            raise TypeError("Only scalar tensors can be converted to int")
        return int(torch.trunc(self.data).item())

    def softmax_(self, dim):
        import torch
        return torch.softmax(self.data, dim=dim)

    def reshape_(self, shape):
        return self.data.reshape(shape)

    def transpose_(self, dim0, dim1):
        return self.data.transpose(dim0, dim1)

    def squeeze_(self, dim: int | None = None):
        return self.data.squeeze() if dim is None else self.data.squeeze(dim)

    def unravel_index_(self, shape):
        import torch
        result = torch.unravel_index(self.data, shape)
        if self.data.dim() == 0:
            return tuple(int(x) for x in result)
        return result
    def __init__(self, default_device=None, track_time: bool = False, requires_grad: bool = False, tape=None):
        super().__init__(track_time=track_time, requires_grad=requires_grad, tape=tape)
        try:
            import torch
        except ImportError:
            raise RuntimeError("PyTorch is required for this backend")
        if default_device is None:
            default_device = AbstractTensor._preferred_device or "cpu"
        self.default_device = torch.device(default_device)

    def _apply_operator__(self, op, left, right):
        """Delegate arithmetic ops to PyTorch tensors. Always unwrap to raw tensors."""
        # torch is imported in __init__ and assigned to self._torch
        a = left._AbstractTensor__unwrap() if isinstance(left, AbstractTensor) else left
        b = right._AbstractTensor__unwrap() if isinstance(right, AbstractTensor) else right

        if op == "neg":
            return -a
        if op == "abs":
            return torch.abs(a)
        if op == "sqrt":
            return torch.sqrt(a)
        if op == "exp":
            return torch.exp(a)
        if op == "log":
            return torch.log(a)
        if op == "round":
            return torch.round(a)
        if op == "trunc":
            return torch.trunc(a)
        if op == "floor":
            return torch.floor(a)
        if op == "ceil":
            return torch.ceil(a)
        if op == "isfinite":
            return torch.isfinite(a)
        if op == "isnan":
            return torch.isnan(a)
        if op == "isinf":
            return torch.isinf(a)
        if op == "logical_not":
            return torch.logical_not(a)
        if op == "invert":
            return torch.bitwise_not(a)
        if op == "sin":
            return torch.sin(a)
        if op == "cos":
            return torch.cos(a)
        if op == "tan":
            return torch.tan(a)
        if op == "asin":
            return torch.asin(a)
        if op == "acos":
            return torch.acos(a)
        if op == "atan":
            return torch.atan(a)
        if op == "sinh":
            return torch.sinh(a)
        if op == "cosh":
            return torch.cosh(a)
        if op == "tanh":
            return torch.tanh(a)
        if op == "asinh":
            return torch.asinh(a)
        if op == "acosh":
            return torch.acosh(a)
        if op == "atanh":
            return torch.atanh(a)
        if op in ("add", "iadd"):
            return a + b
        if op == "radd":
            return b + a
        if op in ("sub", "isub"):
            return a - b
        if op == "rsub":
            return a - b
        if op in ("mul", "imul"):
            return a * b
        if op == "rmul":
            return a * b
        if op in ("truediv", "itruediv"):
            return a / b
        if op == "rtruediv":
            return a / b
        if op in ("floordiv", "ifloordiv"):
            return torch.floor_divide(a, b)
        if op == "rfloordiv":
            return torch.floor_divide(a, b)
        if op in ("mod", "imod"):
            return a % b
        if op == "rmod":
            return a % b
        if op in ("pow", "ipow"):
            return a ** b
        if op == "rpow":
            return a ** b
        if op == "less":
            return a < b
        if op == "less_equal":
            return a <= b
        if op == "greater":
            return a > b
        if op == "greater_equal":
            return a >= b
        if op == "equal":
            return a == b
        if op == "not_equal":
            return a != b
        if op == "maximum":
            if not torch.is_tensor(a):
                a = torch.as_tensor(a, dtype=b.dtype, device=b.device)
            if not torch.is_tensor(b):
                b = torch.as_tensor(b, dtype=a.dtype, device=a.device)
            return torch.maximum(a, b)
        if op == "minimum":
            if not torch.is_tensor(a):
                a = torch.as_tensor(a, dtype=b.dtype, device=b.device)
            if not torch.is_tensor(b):
                b = torch.as_tensor(b, dtype=a.dtype, device=a.device)
            return torch.minimum(a, b)
        if op in ("matmul", "imatmul"):
            return a @ b
        if op == "rmatmul":
            return a @ b
        raise NotImplementedError(f"Operator {op} not implemented for PyTorch backend.")

    def full_(self, size, fill_value, dtype, device):
        return torch.full(size, fill_value, dtype=_torch_dtype(dtype), device=device or self.default_device)

    def zeros_(self, size, dtype, device):
        return torch.zeros(size, dtype=_torch_dtype(dtype), device=device or self.default_device)

    def clone_(self):
        return self.data.clone()

    def to_device_(self, device):
        return self.data.to(device or self.default_device)

    def get_device_(self):
        return self.data.device

    def get_dtype_(self):
        return self.data.dtype

    def item_(self):
        return self.data.item()

    def get_item_(self, data, index):
        """
        Backend-aware indexing that supports negative-step slices by translating
        them to index_select with an appropriate reversed arange. Falls back to
        native indexing when no negative steps are present.
        """
        # Normalize index to a tuple
        if not isinstance(index, tuple):
            index = (index,)

        # Expand Ellipsis to full set of slices
        index = self._expand_ellipsis(index, data.dim())

        # Quick path: no negative steps -> let PyTorch handle it
        has_neg = any(isinstance(s, slice) and s.step is not None and s.step < 0 for s in index)
        if not has_neg:
            return data[index]

        # We need to process dims with negative step manually using index_select.
        out = data
        # We apply components one-by-one so we can turn negative slices into
        # explicit index tensors while preserving other components.
        for dim, comp in enumerate(index):
            if isinstance(comp, slice) and comp.step is not None and comp.step < 0:
                # Python slice semantics
                n = out.size(dim)
                start = comp.start
                stop  = comp.stop
                step  = comp.step  # negative

                # Translate None/negative to concrete indices
                start = n - 1 if start is None else (start if start >= 0 else n + start)
                stop  = -1   if stop  is None else (stop  if stop  >= 0 else n + stop)

                idx = torch.arange(start, stop, step, device=out.device)
                out = out.index_select(dim, idx)
            else:
                # For non-negative slices / ints / tensors, apply directly along this dim
                # Build a selection tuple that is all ":" except this dim.
                sel = (slice(None),) * dim + (comp,)
                out = out[sel]
        return out

    @staticmethod
    def _expand_ellipsis(index, nd):
        """Expand a single Ellipsis into the correct number of full slices."""
        # ``in`` on a tuple containing NumPy arrays can trigger ambiguous
        # truth-value errors because equality is applied elementwise.  Use
        # identity checks instead so arrays in the index do not break
        # Ellipsis detection.
        if not any(comp is Ellipsis for comp in index):
            return index
        i = next(i for i, comp in enumerate(index) if comp is Ellipsis)
        # everything except the ellipsis occupies k entries
        k = len(index) - 1
        fill = nd - k
        if fill < 0:
            # Too many explicit components; let PyTorch raise later for consistency
            return index
        return index[:i] + (slice(None),) * fill + index[i+1:]

    def long_cast_(self):
        return self.data.long()

    def float_(self):
        return self.data.float()

    def double_(self):
        return self.data.double()

    def int_(self):
        return self.data.int()

    def long_(self):
        return self.data.long()

    def bool_(self):
        return self.data.bool()

    def not_equal_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data != value

    def arange_(self, start, end, step=1, *, dtype=None, device=None):
        return torch.arange(start, end, step, device=device or self.default_device, dtype=_torch_dtype(dtype))

    def select_by_indices_(self, indices_dim0, indices_dim1):
        return self.data[indices_dim0, indices_dim1]

    def log_softmax_(self, dim):
        return F.log_softmax(self.data, dim=dim)

    def pad_(self, pad, value=0.0, mode="constant"):
        torch_mode = "replicate" if mode == "edge" else mode
        if torch_mode == "constant":
            return F.pad(self.data, pad, mode=torch_mode, value=value)
        return F.pad(self.data, pad, mode=torch_mode)

    def pad2d_(self, pad, value=0.0):
        return F.pad(self.data, pad, mode="constant", value=float(value))

    def unfold2d_(self, kernel_size, stride=1, padding=0, dilation=1):
        return F.unfold(
            self.data,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )

    def fold2d_(
        self,
        output_size,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
    ):
        # ``output_size`` is (N, C, H, W); F.fold expects (H, W)
        return F.fold(
            self.data,
            output_size=output_size[2:],
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )

    def cat_(self, tensors, dim=0):
        from .abstraction import AbstractTensor
        # torch is imported in __init__ and assigned to self._torch
        tensors = [t.data if isinstance(t, AbstractTensor) else t for t in tensors]
        return torch.cat(tensors, dim=dim)

    def topk_(self, k, dim):
        return torch.topk(self.data, k=k, dim=dim)

    def stack_(self, tensors, dim=0):
        from .abstraction import AbstractTensor
        # torch is imported in __init__ and assigned to self._torch
        tensors = [t.data if isinstance(t, AbstractTensor) else t for t in tensors]
        return torch.stack(tensors, dim=dim)

    def expand_(self, shape):
        return self.data.expand(*shape)

    def repeat_interleave_(self, repeats=1, dim=None):
        if dim is None:
            dim = 0
        return self.data.repeat_interleave(repeats, dim=dim)

    def copyto_(self, src, *, where=None, casting="same_kind"):
        import torch
        import numpy as np
        from .abstraction import AbstractTensor
        s = src.data if isinstance(src, AbstractTensor) else src
        dtype_map = {
            torch.float32: np.float32,
            torch.float64: np.float64,
            torch.float16: np.float16,
            torch.int64: np.int64,
            torch.int32: np.int32,
            torch.int16: np.int16,
            torch.int8: np.int8,
            torch.uint8: np.uint8,
            torch.bool: np.bool_,
        }
        dst_np_dtype = dtype_map.get(self.data.dtype)
        src_np_dtype = dtype_map.get(s.dtype)
        if dst_np_dtype is not None and src_np_dtype is not None:
            if not np.can_cast(src_np_dtype, dst_np_dtype, casting=casting):
                raise TypeError(
                    f"Cannot cast from {s.dtype} to {self.data.dtype} with casting='{casting}'"
                )
        s = s.to(self.data.dtype)
        if s.shape != self.data.shape:
            s = s.expand_as(self.data)
        if where is None:
            self.data.copy_(s)
        else:
            m = where.data if isinstance(where, AbstractTensor) else where
            if m.shape != self.data.shape:
                m = m.expand_as(self.data)
            self.data = torch.where(m, s, self.data)
        return self.data

    def cumsum_(self, dim=0):
        import torch
        return torch.cumsum(self.data, dim=dim)
        

    def view_flat_(self):
        return self.data.reshape(-1)

    def flatten_(self):
        return self.data.flatten()

    def assign_at_indices_(self, indices_dim0, indices_dim1, values_to_assign):
        self.data[indices_dim0, indices_dim1] = values_to_assign
        return self.data

    def increment_at_indices_(self, mask):
        self.data[mask] += 1
        return self.data

    def clamp_(self, min_val=None, max_val=None):
        return torch.clamp(self.data, min=min_val, max=max_val)

    def numel_(self):
        return self.data.numel()

    def mean_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            out = x.mean()
            return out if not keepdim else out.view(*([1] * x.dim()))
        return x.mean(dim=dim, keepdim=keepdim)
    def sum_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            out = x.sum()
            return out if not keepdim else out.view(*([1] * x.dim()))
        return x.sum(dim=dim, keepdim=keepdim)
    def prod_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            out = x.prod()
            return out if not keepdim else out.view(*([1] * x.dim()))
        return x.prod(dim=dim, keepdim=keepdim)
    def min_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            out = x.min()
            return out if not keepdim else out.view(*([1] * x.dim()))
        vals, _ = x.min(dim=dim, keepdim=keepdim)
        return vals

    def pow_(self, exponent: float):
        return torch.pow(self.data, exponent)

    def sqrt_(self):
        return torch.sqrt(self.data)

    def tensor_from_list_(self, data, dtype, device):
        import numpy as np
        if isinstance(data, np.ndarray):
            # One host-to-device copy of the array.  Measured: a 13,024 x 3
            # float32 force sent through ``.tolist()`` took 263 ms per frame.
            arr = np.ascontiguousarray(data)
            target = _torch_dtype(dtype) if dtype is not None else _torch_dtype(arr.dtype)
            return torch.as_tensor(arr).to(device=device or self.default_device, dtype=target)
        if not isinstance(data, (list, tuple)):
            # If not a list/tuple, try to convert to list (e.g., numpy array)
            try:
                data = data.tolist()
                auto_converted = True
            except Exception:
                auto_converted = False
        else:
            auto_converted = False
        if auto_converted:
            print("[TensorBackend:torch] Auto-converted input to list for tensor_from_list_()")
        if dtype is None:
            # NumPy is AbstractTensor's canonical semantics: with no dtype a
            # Python float is float64, not torch's default float32.  Measured:
            # AbstractTensor.tensor(1/60) was float32 0.01666666753590107, so
            # the dt controller's window total could never land on the
            # float64 request ("managed-time advance did not land exactly").
            try:
                import numpy as np
                dtype = np.asarray(data).dtype
            except Exception:
                dtype = None
        return torch.tensor(data, dtype=_torch_dtype(dtype), device=device or self.default_device)

    def boolean_mask_select_(self, mask):
        return self.data[mask]

    def atan2_(self, other):
        other = other.data if isinstance(other, AbstractTensor) else other
        return torch.atan2(self.data, torch.as_tensor(other, device=self.data.device, dtype=self.data.dtype))

    def copysign_(self, other):
        other = other.data if isinstance(other, AbstractTensor) else other
        return torch.copysign(self.data, torch.as_tensor(other, device=self.data.device, dtype=self.data.dtype))

    # ---------------- FFT family (the NumPy backend's surface, on the device) -----------------
    def fft_(self, n=None, axis=-1, norm=None):
        return torch.fft.fft(self.data, n=n, dim=axis, norm=norm)

    def ifft_(self, n=None, axis=-1, norm=None):
        return torch.fft.ifft(self.data, n=n, dim=axis, norm=norm)

    def rfft_(self, n=None, axis=-1, norm=None):
        return torch.fft.rfft(self.data, n=n, dim=axis, norm=norm)

    def irfft_(self, n=None, axis=-1, norm=None):
        return torch.fft.irfft(self.data, n=n, dim=axis, norm=norm)

    def rfftfreq_(self, n, d=1.0):
        return torch.fft.rfftfreq(n, d=d, device=self.default_device, dtype=torch.float64)

    def fftfreq_(self, n, d=1.0):
        return torch.fft.fftfreq(n, d=d, device=self.default_device, dtype=torch.float64)

    def scatter_sum_(self, dim, index, src):
        """``self`` plus ``src`` accumulated at ``index`` along ``dim``, repeated
        destinations summed (torch ``index_add_``), on the tensor's device."""
        idx = torch.as_tensor(self._AbstractTensor__unwrap(index), device=self.data.device).long().reshape(-1)
        values = self._AbstractTensor__unwrap(src)
        values = torch.as_tensor(values, device=self.data.device, dtype=self.data.dtype)
        return self.data.clone().index_add_(dim, idx, values)

    def numpy(self):
        """The tensor as a NumPy array: one device-to-host copy (a CUDA tensor
        refuses ``np.array(tensor)``, which is what ``AbstractTensor.numpy``
        does for host backends)."""
        return self.data.detach().cpu().numpy()

    def tolist_(self):
        return self.data.tolist()

    def less_(self, value):
        value = value.data if isinstance(value, AbstractTensor) else value
        return self.data < value

    def index_select_(self, dim, indices):
        # Unwrap like the NumPy backend: ``AbstractTensor.index_select`` hands
        # the indices over as a wrapper, and torch takes only its own long
        # tensor on the source's device.
        idx = self._AbstractTensor__unwrap(indices)
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.data.device)
        return torch.index_select(self.data, dim, idx)

    def argmin_(self, dim=None, keepdim=False):
        x = self.data
        if dim is None:
            return x.argmin()  # flattened index; keepdim not meaningful here
        return x.argmin(dim=dim, keepdim=keepdim)

    def nbytes_(self) -> int:
        try:
            return int(self.data.element_size() * self.data.numel())
        except Exception:
            return int(self.data.nelement() * self.data.element_size())

    def get_shape(self):
        return tuple(self.data.shape)
    def get_ndims(self, data=None):
        t = data if data is not None else self.data
        try:
            return int(t.dim())
        except AttributeError:
            # fallback for array-likes if you ever pass them through here
            return len(getattr(t, "shape", ()))


    def interpolate_(self, size):
        t = self.data
        if isinstance(size, int):
            size = (size,)
        if len(size) != t.dim():
            raise ValueError("size must match tensor dimensions")
        def interp_dim(t, new_len, axis):
            old_len = t.shape[axis]
            if old_len == new_len:
                return t
            pos = torch.linspace(0, old_len - 1, steps=new_len, device=t.device, dtype=torch.float32)
            left = pos.floor().long()
            right = torch.clamp(left + 1, max=old_len - 1)
            weight = (pos - left.float()).view([-1 if i == axis else 1 for i in range(t.dim())])
            left_vals = torch.gather(t, axis, left.view([-1 if i == axis else 1 for i in range(t.dim())]).expand([new_len if i == axis else s for i, s in enumerate(t.shape)]))
            right_vals = torch.gather(t, axis, right.view([-1 if i == axis else 1 for i in range(t.dim())]).expand([new_len if i == axis else s for i, s in enumerate(t.shape)]))
            return left_vals * (1 - weight) + right_vals * weight
        result = t
        for d in range(t.dim()):
            result = interp_dim(result, size[d], d)
        return result

    def save_(self, filepath: str) -> None:
        torch.save(self.data, filepath)

    def load_(self, filepath: str, dtype, device):
        t = torch.load(filepath, map_location=device or self.default_device)
        if dtype is not None:
            t = t.to(_torch_dtype(dtype))
        return t

    @property
    def long_dtype_(self):
        return torch.long

    @property
    def bool_dtype_(self):
        return torch.bool

    @property
    def float_dtype_(self):
        return torch.float32

    
    tensor_type_ = torch.Tensor

    @staticmethod
    def from_numpy(source_ops, tensor, target_ops):
        if tensor is None:
            raise ValueError("from_numpy called with tensor=None")
        # torch is imported in __init__ and assigned to self._torch
        arr = tensor.data if hasattr(tensor, "data") else tensor
        result = type(target_ops)(default_device=target_ops.default_device)
        result.data = torch.from_numpy(arr).to(target_ops.default_device)
        return result

    @staticmethod
    def from_torch(source_ops, tensor, target_ops):
        # Already a torch tensor, just move to correct device if needed
        t = tensor.data if hasattr(tensor, "data") else tensor
        if isinstance(source_ops, PyTorchTensorOperations):
            t = source_ops.data
        result = type(target_ops)(default_device=target_ops.default_device)
        result.data = t.to(target_ops.default_device)
        return result

    @staticmethod
    def from_pure(source_ops, tensor, target_ops):
        # torch is imported in __init__ and assigned to self._torch
        data = tensor.data if hasattr(tensor, "data") else tensor
        result = type(target_ops)(default_device=target_ops.default_device)
        result.data = torch.tensor(data, device=target_ops.default_device)
        return result

    @staticmethod
    def from_jax(source_ops, tensor, target_ops):
        # torch is imported in __init__ and assigned to self._torch
        import numpy as np
        arr = tensor.data if hasattr(tensor, "data") else tensor
        np_array = np.array(arr)
        result = type(target_ops)(default_device=target_ops.default_device)
        result.data = torch.from_numpy(np_array).to(target_ops.default_device)
        return result

    def to_dtype_(self, dtype: str = "float"):
        return self.data.to(_torch_dtype(dtype))

    def repeat_(self, repeats: Any = None, dim: int = 0):
        """Repeat tensor data along ``dim`` ``repeats`` times.

        ``repeats`` may be:
        - ``None`` or an empty sequence to simply clone ``self``.
        - an ``int`` specifying how many copies to make along a single
          dimension ``dim``.
        - a sequence providing the repeat count for each dimension.
        """
        t = self.data
        if repeats is None or (isinstance(repeats, (list, tuple)) and len(repeats) == 0):
            repeated = t.clone()
        elif isinstance(repeats, int):
            if t.dim() == 0:
                repeated = t.repeat(repeats)
            else:
                if dim < 0:
                    dim += t.dim()
                if dim < 0 or dim >= t.dim():
                    raise IndexError("dim out of range for repeat_")
                sizes = [1] * t.dim()
                sizes[dim] = repeats
                repeated = t.repeat(*sizes)
        elif isinstance(repeats, (list, tuple)):
            repeated = t.repeat(*repeats)
        else:
            repeated = t.repeat(repeats)
        result = type(self)(default_device=self.default_device)
        result.data = repeated
        return result
    def unsqueeze_(self, dim: int):
        return self.data.unsqueeze(dim)

    # _tensor_from_list is provided centrally by AbstractTensor; do not duplicate here.

from .abstraction import register_backend
register_backend("torch", PyTorchTensorOperations)

