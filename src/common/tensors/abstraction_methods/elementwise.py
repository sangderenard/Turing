# ---- Imports ----
import math as _math
from typing import Dict, Any
try:
    from ..branch_oracle import BRANCH_ORACLE as _BRANCH_ORACLE
except Exception:  # fallback if module not available
    _BRANCH_ORACLE = None  # type: ignore
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..abstraction import AbstractTensor

# ---- scalar kernels for elementwise predicates/logicals/where ----
@staticmethod
def _scalar_kernel(op: str):
    tbl = {
        "equal":         lambda a, b, **k: bool(a == b),
        "not_equal":     lambda a, b, **k: bool(a != b),
        "less":          lambda a, b, **k: bool(a <  b),
        "less_equal":    lambda a, b, **k: bool(a <= b),
        "greater":       lambda a, b, **k: bool(a >  b),
        "greater_equal": lambda a, b, **k: bool(a >= b),
        "logical_and":   lambda a, b, **k: bool(bool(a) and bool(b)),
        "logical_or":    lambda a, b, **k: bool(bool(a) or  bool(b)),
        "logical_xor":   lambda a, b, **k: bool(bool(a) ^    bool(b)),
        # Bitwise integer ops. These are what Python's ``&``/``|``/``^``/
        # ``<<``/``>>``/``~`` mean by language definition -- distinct from the
        # ``logical_*`` connectives above, which coerce to bool first. Operands
        # arrive as plain Python scalars from ``tolist()``, so Python's own
        # arbitrary-precision integer operators are the reference semantics
        # every backend must agree with.
        "bitand":        lambda a, b, **k: int(a) & int(b),
        "bitor":         lambda a, b, **k: int(a) | int(b),
        "bitxor":        lambda a, b, **k: int(a) ^ int(b),
        "shl":           lambda a, b, **k: int(a) << int(b),
        "shr":           lambda a, b, **k: int(a) >> int(b),
        "invert":        lambda a,     **k: ~int(a),
        "logical_not":   lambda a,     **k: bool(not bool(a)),
        "where":         lambda c, a, b, **k: (a if bool(c) else b),
        "sign":          lambda a,     **k: (a if (a != a) else (1 if a > 0 else (-1 if a < 0 else 0))),
        # Same branch the C kernel takes, and for the same reason: exp() of a
        # large positive argument overflows, so the sign of the input decides
        # which way the quotient is written. This is the reference the
        # backends must agree with.
        "sigmoid":       lambda a,     **k: (
            1.0 / (1.0 + _math.exp(-a)) if a >= 0.0
            else _math.exp(a) / (1.0 + _math.exp(a))
        ),
    }
    if op not in tbl: raise NotImplementedError(op)
    return tbl[op]

@staticmethod
def _as_scalar(x):
    try: return x.item()  # 0-d tensor/np scalar
    except Exception: return x

# ---------------- v1: unary (NO implicit broadcast) ----------------
def _v1_valuewise(self, op: str, *, annotate: Dict[str, Any] | None = None):
    from ..abstraction import AbstractTensor
    finalize = AbstractTensor._pre_autograd(op, [self])
    # Branch override: if oracle forces this predicate, return full-mask tensor
    if _BRANCH_ORACLE is not None:
        forced = _BRANCH_ORACLE.maybe_mask(op)
        if forced is not None:
            mask_val = 1 if forced else 0
            out = self.ensure_tensor([mask_val] * max(1, self.numel())).reshape(*self.get_shape())
            out = finalize(out)
            tape = getattr(out, "_tape", None)
            if tape and annotate:
                tape.annotate(out, **({"forced": True} | annotate))
            return out
    kernel = _backend_kernel(self, op)
    if kernel is not None:
        out = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
        out.data = kernel(self)
        out = finalize(out)
        tape = getattr(out, "_tape", None)
        if tape and annotate:
            tape.annotate(out, **({"eval_mode": "backend", "v": "v1"} | annotate))
        return out
    flat = self.reshape(-1).tolist()
    # Under the numeric contract's signal_cores (scientific, stochastic) a
    # transcendental is the compiled kernel, never the host math below.
    from .. import contract_transcendentals as _contract

    if flat and op in _contract.ROUTED and _contract.active_mode() is not None:
        out = self.ensure_tensor(
            _contract.route(op, None, flat).tolist()
        ).reshape(*self.get_shape())
        out = finalize(out)
        tape = getattr(out, "_tape", None)
        if tape and annotate:
            tape.annotate(out, **({"eval_mode": "contract", "v": "v1"} | annotate))
        return out
    K = self._scalar_kernel(op)
    # tolist() already guarantees plain Python scalars (that is its whole
    # contract, on every backend) -- routing each one through _as_scalar's
    # try/except .item() is a no-op that only pays for the failed attempt.
    # Across a real-sized tensor that failed-exception cost, not the
    # comparison itself, was the actual bottleneck.
    out = [K(a) for a in flat]
    if not out and op in {
        # Predicate/logical unaries produce a boolean empty result; ``invert``
        # is bitwise (``~int``) and produces an integer, so it keeps the
        # input's own dtype rather than being forced to bool.
        "logical_not", "isfinite", "isinf", "isnan",
    }:
        out = type(self).tensor(
            [], dtype="bool", tape=getattr(self, "_tape", None)
        ).reshape(*self.get_shape())
    else:
        out = self.ensure_tensor(out).reshape(*self.get_shape())
    out = finalize(out)
    tape = getattr(out, "_tape", None)
    if tape and annotate:
        tape.annotate(out, **({"eval_mode":"valuewise","v":"v1","length":len(flat)} | annotate))
    return out

def _broadcast_result_shape(op: str, shape_a, shape_b):
    """The NumPy-rule broadcast shape of two operand shapes, or a named error."""

    rank = max(len(shape_a), len(shape_b))
    padded_a = (1,) * (rank - len(shape_a)) + tuple(shape_a)
    padded_b = (1,) * (rank - len(shape_b)) + tuple(shape_b)
    result = []
    for extent_a, extent_b in zip(padded_a, padded_b):
        if extent_a == extent_b or extent_a == 1 or extent_b == 1:
            result.append(max(extent_a, extent_b))
        else:
            raise ValueError(
                f"{op}: incompatible shapes {tuple(shape_a)} vs {tuple(shape_b)}"
            )
    return tuple(result)


def _broadcast_flat_index(src_shape, dst_shape):
    """Map a flat index in ``dst_shape`` to the flat index of the source
    element that broadcasts into it (singleton source dimensions contribute
    stride zero)."""

    rank = len(dst_shape)
    padded = (1,) * (rank - len(src_shape)) + tuple(src_shape)
    src_strides = []
    acc = 1
    for extent in reversed(padded):
        src_strides.append(acc)
        acc *= extent
    src_strides.reverse()
    effective = [0 if extent == 1 else stride
                 for extent, stride in zip(padded, src_strides)]
    dst_strides = []
    acc = 1
    for extent in reversed(dst_shape):
        dst_strides.append(acc)
        acc *= extent
    dst_strides.reverse()

    def map_index(flat):
        offset = 0
        for stride, extent, source in zip(dst_strides, dst_shape, effective):
            offset += ((flat // stride) % extent) * source
        return offset
    return map_index


# DEFERRING TO THE BACKEND.  The value-wise paths below (v1 unary, v2 binary,
# v3 ``where``) are the DEFINITION of each op -- the translation proof every
# backend must agree with -- not how an array backend should run it.  A
# backend announces it computes an op whole the way backends already announce
# every capability here: it overrides the op's ``<op>_`` method (the base
# class leaves it raising NotImplementedError, or absent), and it declares
# ``_compare_broadcasts`` -- its kernels broadcast by NumPy rules, so a whole
# kernel and the per-element walk return the same shape.  Given both, the op
# is deferred; otherwise the reference path runs.  The branch oracle keeps
# precedence, and the tape records the same op either way.
#
# Measured: comparisons through the walk, a BoundSpring force assembly at
# 2000 nodes x 8000 edges, 37.0 s against 0.38 s deferred, forces identical
# to the bit; ``&``/``|`` over an 86 x 86 lane collision mask, 120 ms of a
# 122 ms step.


def _backend_kernel(tensor, op: str, *, broadcasts: bool = True):
    """The backend's whole-tensor kernel for ``op``, or None.

    Announced by overriding ``<op>_``; with ``broadcasts`` (the value-wise
    unary and binary ops) the backend must also declare
    ``_compare_broadcasts``.  ``where_`` is its own announcement: every
    backend that has one (NumPy, Torch, JAX, C, GLSL, the SSA tracer, pure
    Python) selects with the reference's broadcasting."""
    from ..abstraction import AbstractTensor
    cls = type(tensor)
    if broadcasts and not getattr(cls, "_compare_broadcasts", False):
        return None
    kernel = getattr(cls, f"{op}_", None)
    if kernel is None or kernel is getattr(AbstractTensor, f"{op}_", None):
        return None
    return kernel


def _backend_class(tensor):
    """The backend class of ``tensor``.  A reduction's 0-d result is a
    runtime subclass (``AbstractScalar``: ``NumPyTensorOperationsScalar``) of
    its backend's class, so "same backend" is membership in the backend
    class, not equality of exact types -- with exact types a span against a
    reduced scalar fell to the per-element path."""
    from ..abstraction import AbstractScalar
    cls = type(tensor)
    while issubclass(cls, AbstractScalar):
        cls = next(base for base in cls.__bases__ if not issubclass(base, AbstractScalar))
    return cls


# --------------- v2: binary (broadcasting, value-wise) ----------------
def _v2_valuewise(
    self,
    op: str,
    other: "AbstractTensor | Any",
    *,
    allow_scalar: bool = True,
    annotate: Dict[str, Any] | None = None,
):
    from ..abstraction import AbstractTensor
    other_t = other if isinstance(other, AbstractTensor) else self.ensure_tensor(other)
    finalize = AbstractTensor._pre_autograd(op, [self, other_t])
    # Branch override: if oracle forces this predicate, return full-mask tensor
    if _BRANCH_ORACLE is not None:
        forced = _BRANCH_ORACLE.maybe_mask(op)
        if forced is not None:
            # Result shape follows broadcast rules; compute as below but with constants
            a = self.reshape(-1).tolist(); b = other_t.reshape(-1).tolist()
            target = max(len(a), len(b)) or 1
            shape = self.get_shape() if len(a) == target else other_t.get_shape()
            mask_val = 1 if forced else 0
            out = self.ensure_tensor([mask_val] * target).reshape(*shape)
            out = finalize(out)
            tape = getattr(out, "_tape", None)
            if tape and annotate:
                tape.annotate(out, **({"forced": True} | annotate))
            return out

    kernel = _backend_kernel(self, op)
    if (
        kernel is not None
        and isinstance(other_t, _backend_class(self))
        and isinstance(self, _backend_class(other_t))
    ):
        out = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
        out.data = kernel(self, other_t)
        out = finalize(out)
        tape = getattr(out, "_tape", None)
        if tape and annotate:
            tape.annotate(out, **({"eval_mode": "backend", "v": "v2"} | annotate))
        return out

    a = self.reshape(-1).tolist()
    b = other_t.reshape(-1).tolist()
    na, nb = len(a), len(b)

    # Explicitly handle zero-length operands to avoid div-by-zero
    if na == 0 or nb == 0:
        if na == nb == 0:
            shape = self.get_shape()
        elif allow_scalar and ((na == 0 and nb == 1) or (nb == 0 and na == 1)):
            shape = self.get_shape() if na == 0 else other_t.get_shape()
        else:
            raise ValueError(f"{op}: incompatible lengths {na} vs {nb}")
        boolean_result = op in {
            "equal", "not_equal", "less", "less_equal", "greater",
            "greater_equal", "logical_and", "logical_or", "logical_xor",
        }
        out = type(self).tensor(
            [],
            dtype="bool" if boolean_result else getattr(self, "dtype", None),
            tape=getattr(self, "_tape", None),
        ).reshape(*shape)
        out = finalize(out)
        tape = getattr(out, "_tape", None)
        if tape and annotate:
            tape.annotate(out, **({"eval_mode":"valuewise","v":"v2","length":0,"scalar_lift":{"left":False,"right":False}} | annotate))
        return out

    shape_a = tuple(self.get_shape())
    shape_b = tuple(other_t.get_shape())

    K = self._scalar_kernel(op)
    # Same reasoning as _v1_valuewise: a/b came from tolist(), so they are
    # already plain scalars -- the per-element _as_scalar try/except was
    # pure waste, not part of the comparison's actual cost.
    if shape_a == shape_b:
        target = na
        shape = shape_a
        lifted = {"left": False, "right": False}
        out = [K(x, y) for x, y in zip(a, b)]
    elif allow_scalar and na == 1:
        target = nb
        shape = shape_b
        lifted = {"left": True, "right": False}
        scalar = a[0]
        out = [K(scalar, y) for y in b]
    elif allow_scalar and nb == 1:
        target = na
        shape = shape_a
        lifted = {"left": False, "right": True}
        scalar = b[0]
        out = [K(x, scalar) for x in a]
    else:
        # General elementwise broadcasting (NumPy rules). The previous
        # divisibility lift repeated elements in flat order, which is only
        # correct when the shorter operand aligns with the TRAILING
        # dimensions; interior singleton dimensions (a (1,1,K,1) index grid
        # against an (N,C,1,L) field, the pooling-backward mask shape)
        # silently produced wrong values under the wrong shape.
        shape = _broadcast_result_shape(op, shape_a, shape_b)
        map_a = _broadcast_flat_index(shape_a, shape)
        map_b = _broadcast_flat_index(shape_b, shape)
        target = 1
        for extent in shape:
            target *= extent
        lifted = {"left": shape_a != shape, "right": shape_b != shape}
        out = [K(a[map_a(i)], b[map_b(i)]) for i in range(target)]
    out = self.ensure_tensor(out).reshape(shape)
    out = finalize(out)
    tape = getattr(out, "_tape", None)
    if tape and annotate:
        tape.annotate(out, **({"eval_mode":"valuewise","v":"v2","length":target,"scalar_lift":lifted} | annotate))
    return out

# --------------- v3: ternary (where) (NO implicit broadcast) ---------------
def _v3_valuewise(
    self,
    op: str,  # "where"
    a: "AbstractTensor | Any",
    b: "AbstractTensor | Any",
    *,
    allow_scalar: bool = True,
    annotate: Dict[str, Any] | None = None,
):
    from ..abstraction import AbstractTensor
    a_t = a if isinstance(a, AbstractTensor) else self.ensure_tensor(a)
    b_t = b if isinstance(b, AbstractTensor) else self.ensure_tensor(b)
    finalize = AbstractTensor._pre_autograd(op, [self, a_t, b_t])
    # Branch override: if oracle forces 'where', we still evaluate both a/b but gate with constant cond
    if _BRANCH_ORACLE is not None:
        forced = _BRANCH_ORACLE.maybe_mask(op)
        if forced is not None:
            # shape follows standard lift below
            c = self.reshape(-1).tolist(); A = a_t.reshape(-1).tolist(); B = b_t.reshape(-1).tolist()
            target = max(len(c), len(A), len(B)) or 1
            shape = a_t.get_shape() if len(A) == target else b_t.get_shape()
            # Evaluate branches normally
            outA = a_t
            outB = b_t
            out = outA if forced else outB
            out = finalize(out)
            tape = getattr(out, "_tape", None)
            if tape and annotate:
                tape.annotate(out, **({"forced": True} | annotate))
            return out

    # ``where`` is a translated operation: every backend that can, carries it
    # as one kernel (numpy ``where_``, the C backend's ``where_double``, the
    # LLVM SSA translation of the same symbol), and the tape records the same
    # ``where`` op either way.  Selecting through the backend keeps those
    # translations and the per-element rule (``a if c else b``, a pure
    # selection) exactly, while the per-element Python path below stays the
    # definition for backends without the kernel.  Measured on the eager
    # dually tyre: that Python path was 85% of a substep.
    backend_where = _backend_kernel(self, "where", broadcasts=False)
    if (
        backend_where is not None
        and isinstance(a_t, _backend_class(self))
        and isinstance(b_t, _backend_class(self))
    ):
        out = self.ensure_tensor(backend_where(self, a_t, b_t))
        out = finalize(out)
        tape = getattr(out, "_tape", None)
        if tape and annotate:
            tape.annotate(out, **({"eval_mode": "backend", "v": "v3"} | annotate))
        return out

    c = self.reshape(-1).tolist()
    A = a_t.reshape(-1).tolist()
    B = b_t.reshape(-1).tolist()

    # Broadcast all three operands with the same NumPy rule as _v2_valuewise.
    # The previous divisibility lift on the condition repeated elements in
    # flat order, which silently misaligns interior singleton dimensions.
    shape_c = tuple(self.get_shape())
    shape_a = tuple(a_t.get_shape())
    shape_b = tuple(b_t.get_shape())
    shape = _broadcast_result_shape(op, shape_c, shape_a)
    shape = _broadcast_result_shape(op, shape, shape_b)
    target = 1
    for extent in shape:
        target *= extent
    liftC, liftA, liftB = (shape_c != shape, shape_a != shape, shape_b != shape)

    K = self._scalar_kernel("where")
    # Same reasoning as _v2_valuewise: c/A/B came from tolist(), already
    # plain scalars -- skip the no-op try/except unwrap per element.
    if not (liftC or liftA or liftB):
        out = [K(*triple) for triple in zip(c, A, B)]
    else:
        map_c = _broadcast_flat_index(shape_c, shape)
        map_a = _broadcast_flat_index(shape_a, shape)
        map_b = _broadcast_flat_index(shape_b, shape)
        out = [K(c[map_c(i)], A[map_a(i)], B[map_b(i)]) for i in range(target)]

    out = self.ensure_tensor(out).reshape(*shape)
    out = finalize(out)
    tape = getattr(out, "_tape", None)
    if tape and annotate:
        tape.annotate(out, **({"eval_mode":"valuewise","v":"v3","length":target,"scalar_lift":{"a":liftA,"b":liftB,"cond":liftC}} | annotate))
    return out

# ---------------------- elementwise max/min helpers -------------------------
def maximum(self, other):
    """Elementwise maximum with automatic promotion."""
    from ..abstraction import AbstractTensor
    from ..extended_precision import Precision
    if isinstance(other, Precision):
        # A wide operand owns the comparison: the reflected form keeps every
        # limb of whichever value is chosen, where wrapping it as a tensor
        # would hand its limb channels to a backend that cannot see them.
        return getattr(Precision.of(self, other.limbs), "maximum")(other)
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    if not isinstance(other, AbstractTensor):
        other = AbstractTensor.tensor(other)
    finalize = AbstractTensor._pre_autograd("maximum", [self, other])
    other_arg = other.data
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.maximum_(other_arg)
    return finalize(result)


def minimum(self, other):
    """Elementwise minimum with automatic promotion."""
    from ..abstraction import AbstractTensor
    from ..extended_precision import Precision
    if isinstance(other, Precision):
        # A wide operand owns the comparison: the reflected form keeps every
        # limb of whichever value is chosen, where wrapping it as a tensor
        # would hand its limb channels to a backend that cannot see them.
        return getattr(Precision.of(self, other.limbs), "minimum")(other)
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    if not isinstance(other, AbstractTensor):
        other = AbstractTensor.tensor(other)
    finalize = AbstractTensor._pre_autograd("minimum", [self, other])
    other_arg = other.data
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.minimum_(other_arg)
    return finalize(result)


# ---------------------- emax / emin: builtin max per element -----------------
# ``max(x, y)`` of multi-element tensors raises in Python (a tensor's truth
# value is ambiguous), and ``maximum`` is numpy's rule (NaN propagates, a tie
# takes ``other``).  ``emax`` is the builtin's own rule applied element by
# element: ``other`` replaces ``self`` only where it is strictly greater, so a
# NaN in ``self`` stays and a NaN in ``other`` never wins.
def emax(self, other):
    """Elementwise builtin ``max``: ``other`` where ``other > self``, else ``self``."""
    from ..abstraction import AbstractTensor
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    return AbstractTensor.where(other > self, other, self)


def emin(self, other):
    """Elementwise builtin ``min``: ``other`` where ``other < self``, else ``self``."""
    from ..abstraction import AbstractTensor
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    return AbstractTensor.where(other < self, other, self)


# ---------------------- atan2 / round / floor --------------------------
# Needed for phase (magnitude/angle) work: atan2 converts a real/imaginary
# pair to an angle, and round is required for principal-argument unwrapping
# (``dp -= 2*pi*round(dp / (2*pi))``). Neither existed before; both follow the
# maximum/minimum shape above rather than a base-operator derivation, because
# they are genuinely transcendental (atan2) or backend-dependent in their
# tie-breaking rule (round) -- honest per-backend hooks, not silent fallbacks.
def atan2(self, other):
    """Elementwise ``atan2(self, other)`` -- the angle of (other, self)."""
    from ..abstraction import AbstractTensor
    # The trigonometry switch governs atan2 like the rest of the surface:
    # under ``use_signal_math`` the baked cores (SignalMath.atan2, built on
    # the atan core) are the definition, so a compiled law carries them
    # instead of the platform's libm.
    from . import trigonometry as _trig
    if _trig._IMPLEMENTATION in {"signal_math", "signal_kernels"}:
        return _trig._surface().atan2(self, other)
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    if not isinstance(other, AbstractTensor):
        other = AbstractTensor.tensor(other)
    finalize = AbstractTensor._pre_autograd("atan2", [self, other])
    other_arg = other.data
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.atan2_(other_arg)
    return finalize(result)


def copysign(self, other):
    """Elementwise ``math.copysign(self, other)``: ``|self|`` with ``other``'s sign bit.

    Exact (no rounding), so there is no signal core: every backend spells the
    IEEE sign-bit operation itself, and ``-0.0`` keeps its sign.
    """
    from ..abstraction import AbstractTensor
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    if not isinstance(other, AbstractTensor):
        other = AbstractTensor.tensor(other)
    finalize = AbstractTensor._pre_autograd("copysign", [self, other])
    other_arg = other.data
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.copysign_(other_arg)
    return finalize(result)


def round(self):
    """Elementwise round to the nearest integer."""
    from ..abstraction import AbstractTensor
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    finalize = AbstractTensor._pre_autograd("round", [self])
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.round_()
    return finalize(result)


def floor(self):
    """Elementwise floor."""
    from ..abstraction import AbstractTensor
    if not isinstance(self, AbstractTensor):
        self = AbstractTensor.tensor(self)
    finalize = AbstractTensor._pre_autograd("floor", [self])
    result = type(self)(track_time=self.track_time, tape=getattr(self, "_tape", None))
    result.data = self.floor_()
    return finalize(result)

# ----------------- Tiny user-facing shims (preserve real op names) ----------
def __eq__(self, other):         return self._v2_valuewise("equal", other, annotate={"op":"equal"})
def __ne__(self, other):         return self._v2_valuewise("not_equal", other, annotate={"op":"not_equal"})
def __lt__(self, other):         return self._v2_valuewise("less", other, annotate={"op":"less"})
def __le__(self, other):         return self._v2_valuewise("less_equal", other, annotate={"op":"less_equal"})
def __gt__(self, other):         return self._v2_valuewise("greater", other, annotate={"op":"greater"})
def __ge__(self, other):         return self._v2_valuewise("greater_equal", other, annotate={"op":"greater_equal"})

# ``&``/``|``/``^``/``~`` carry two meanings in a tensor system, and which one
# applies is decided by dtype -- exactly as NumPy/PyTorch decide it:
#
#   * On boolean operands they are the *logical* connectives. This is the
#     mask algebra existing tensor code relies on (``mask_a & mask_b``), and
#     it must keep both its logical semantics and its boolean result dtype.
#   * On integer operands they are *bitwise* -- real bit manipulation, which
#     is what a byte/bitfield decoder (PE parsing, Huffman packing) needs.
#
# For ``&``/``|``/``^`` the two readings coincide on booleans (``1 & 1 == 1``),
# so the only thing dtype-dispatch protects there is the result dtype (bool in,
# bool out). ``~`` genuinely differs -- logical ``~True`` is ``False`` while
# bitwise ``~1`` is ``-2`` -- so its dispatch is load-bearing, not cosmetic.
# ``<<``/``>>`` have no logical reading at all and are always bitwise.
def _both_bool(self, other) -> bool:
    from ..abstraction import AbstractTensor
    if not _is_bool_like(self):
        return False
    if isinstance(other, bool):
        return True
    if isinstance(other, AbstractTensor):
        return _is_bool_like(other)
    # A raw Python int/float operand is not boolean -> integer (bitwise) result.
    return False


def _is_bool_like(tensor) -> bool:
    # ``get_dtype()`` is normalized to a torch-style dtype (``torch.bool``)
    # even on the NumPy backend, while ``bool_dtype`` is that backend's own
    # sentinel (``numpy.bool``) -- so an identity/equality check misses. A
    # string match is what the rest of the abstraction already uses to
    # classify dtype families (see ``_apply_operator``'s ``kind``).
    try:
        dt = tensor.get_dtype()
    except Exception:
        return False
    if dt is None:
        return False
    try:
        if dt == tensor.bool_dtype:
            return True
    except Exception:
        pass
    return "bool" in str(dt).lower()


def __and__(self, other):
    if _both_bool(self, other):
        return self._v2_valuewise("logical_and", other, annotate={"op":"logical_and"})
    return self._v2_valuewise("bitand", other, annotate={"op":"bitand"})
def __or__(self, other):
    if _both_bool(self, other):
        return self._v2_valuewise("logical_or", other, annotate={"op":"logical_or"})
    return self._v2_valuewise("bitor", other, annotate={"op":"bitor"})
def __xor__(self, other):
    if _both_bool(self, other):
        return self._v2_valuewise("logical_xor", other, annotate={"op":"logical_xor"})
    return self._v2_valuewise("bitxor", other, annotate={"op":"bitxor"})
def __lshift__(self, other):     return self._v2_valuewise("shl", other, annotate={"op":"shl"})
def __rshift__(self, other):     return self._v2_valuewise("shr", other, annotate={"op":"shr"})
def __invert__(self):
    if _is_bool_like(self):
        return self._v1_valuewise("logical_not", annotate={"op":"logical_not"})
    return self._v1_valuewise("invert", annotate={"op":"invert"})

@staticmethod
def where(cond, a, b, *, allow_scalar: bool = True):
    from ..abstraction import AbstractTensor
    if not isinstance(cond, AbstractTensor):
        raise TypeError("AbstractTensor.where expects first arg to be an AbstractTensor condition")
    if not (isinstance(a, AbstractTensor) or isinstance(b, AbstractTensor)) and (
            _wide_numeric(a) or _wide_numeric(b)):
        # A Precision (or rational) arm is chosen WHOLE: an elementwise where
        # over its limb stack would treat the limbs as a tensor's channels.
        # A compiled law's Select inside a precision section is spelled
        # AbstractTensor.where (ssa_python_materializer), so this is that
        # section's selection.
        from ..extended_precision import where as numeric_where
        return numeric_where(cond, a, b)
    return cond._v3_valuewise("where", a, b, allow_scalar=allow_scalar, annotate={"op":"where"})


def _wide_numeric(value) -> bool:
    from ..extended_precision import ComplexPrecision, Precision, _RationalBase
    return isinstance(value, (Precision, ComplexPrecision, _RationalBase))

def sign(self):
    return self._v1_valuewise("sign", annotate={"op":"sign"})


def sigmoid(self) -> "AbstractTensor":
    """Logistic activation, as a primitive rather than a composition.

    ``abstract_nn.Sigmoid`` built this from comparisons, ``exp``, and division
    and then recorded the whole thing as one opaque ``sigmoid`` op. That made
    it unlowerable: the tape saw an atom no backend had, even though every
    piece of it already existed. Registering it as an ordinary elementwise
    unary means the backends handle it exactly as they handle ``tanh``, and
    the numerically stable branch lives once, in C, instead of being rebuilt
    out of five ops each time.
    """

    return self._v1_valuewise("sigmoid", annotate={"op": "sigmoid"})
