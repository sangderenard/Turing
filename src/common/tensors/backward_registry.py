"""
Backward Rule Registry
======================

This module is an **easy-to-read, static registry** of known backward rules
for common tensor operations. Each rule stores a small snippet of Python code
that can be turned into an executable function at runtime. The registry is
intended to serve simultaneously as:

1) **Hard data backing** for a `backward.py` implementation (machine-readable).
2) **A computer-science + pure-math reference**, readable by humans.
3) **A learning tool** with precise domain assumptions and broadcasting notes.

Design principles
-----------------
- Each entry declares:
  - `arity`: "unary" | "binary" | "n-ary"
  - `signature`: canonical forward signature (names of inputs and parameters)
  - `latex`: math definition of the forward and its derivative(s)
  - `backward`: Python code for the backward pass (as string). The snippet
           uses `g` for the upstream gradient and may reference helper symbols
           defined in `helpers_spec` below.
  - `domain`: assumptions on inputs (e.g., positivity for `log`)
  - `notes`: shape/broadcasting remarks, corner cases, and subgradient choices.
  - `tags`: optional topical tags.

- **Broadcasting**: For elementwise rules, broadcasting is handled by
  `unbroadcast(g_like, shape)` in the pseudocode, meaning: sum-reduce `g_like`
  along axes that were broadcast in the forward so the result matches `shape`.

- **Reduce ops**: For reductions (`sum`, `mean`, ...), use `expand_to(x.shape)`
  to broadcast a reduced gradient back to the input's shape.

- **Soft subgradients**: Where a function is nondifferentiable at isolated
  points (e.g., `abs` at 0, `max` ties), we specify a standard subgradient
  (e.g., 0 at 0 for `abs`, tie-breaking by 0.5 for `maximum/minimum`).


Backward code helpers
---------------------
The backward code snippets are designed to be trivially translatable to your
tensor API. The following helper identifiers are assumed to exist (as math
concepts):

- `unbroadcast(G, shape)`
    Sum-reduce `G` over the axes that were broadcast relative to `shape` and
    reshape to `shape`. (Right-inverse of broadcasting.)

- `sum(x, axis=None, keepdim=False)`
    Summation along `axis` (or all axes if None).

- `expand_to(G, shape)`
    Broadcast `G` to `shape` by inserting/trailing singleton dims as needed.

- `where(cond, a, b)`
    Elementwise select.

- `indicator(cond)`
    1 where cond is true, else 0. (Use exact dtype semantics of your backend.)

- `eps`
    A small positive constant, used where divisions/logs need guarding.

- `ones_like(x)` / `zeros_like(x)`
    Standard helpers.

- `T(x)`
    Transpose (or last-two-dims transpose) – context dependent per rule.

- `permute(x, perm)`
    General axis permutation.

- `reshape(x, shape)`
    Shape change with shared storage.

- `stack([...], dim)` / `concat([...], dim)` / `split(x, sizes, dim)` / `unstack(x, dim)`
    Usual tensor layout ops.

- `softmax(x, dim)` / `log_softmax(x, dim)` / `sigmoid(x)` / `tanh(x)`
    Standard nonlinearities.

- `matmul(A, B)`
    Batched matrix multiply with broadcasting semantics.

- `dot(a, b, dim)`
    Inner product along the specified `dim` (vectors).

All ops used in the snippets should map to your `AbstractTensor` surface
(using `+ - * / **`, `.sum`, `.reshape`, `.permute`, `.transpose`, etc.).


Registry structure
------------------
Each entry is a dictionary with keys:
    {
      "arity": str,
      "signature": str,
      "latex": str or list[str],
      "backward": dict[str, str],     # map input_name -> backward code snippet
      "domain": str,
      "notes": str,
      "tags": list[str]
    }

The entire registry is exposed as `BACKWARD_RULES`.
"""

from __future__ import annotations
from typing import Dict, Any, List
import numbers
import numpy as np
from .abstraction import AbstractTensor
from .abstraction_methods.indexing import flat_index_ids

helpers_spec: Dict[str, str] = {
    "unbroadcast":
        "unbroadcast(G, shape): reduce-sum G over axes that were broadcast to match shape; reshape to shape.",
    "expand_to":
        "expand_to(G, shape): broadcast G to target shape by (re)inserting singleton dims.",
    "expand_reduction":
        "expand_reduction(G, shape, axis, keepdim): restore reduced axes, then broadcast G to shape.",
    "indicator":
        "indicator(cond): 1 where cond, else 0 (cast to appropriate dtype).",
    "eps":
        "A small positive constant to guard divisions/logs/square-roots (e.g., 1e-12).",
    "T":
        "T(X): transpose last two dims of X (matrix transpose); vectors are treated as row matrices.",
}

#: Helper formals whose value decides the helper's result type.  In
#: ``unbroadcast`` the length of ``target_shape`` is the result rank and its
#: entries decide which axes are summed, so the helper has no single
#: fixed-rank signature: the compiler lowers it only at a callsite that
#: supplies ``target_shape`` as a literal, and refuses a callsite that cannot.
#: ``expand_to``'s ``shape`` is not declared: its dynamic-extent case has not
#: been measured.
HELPER_STATIC_SHAPE_PARAMETERS: Dict[str, tuple[str, ...]] = {
    "unbroadcast": ("target_shape",),
}

def unbroadcast(G, target_shape: tuple[int, ...]):
    g_shape = list(getattr(G, "shape", ()))
    t_shape = list(target_shape)

    # A precision wrapper deliberately supports arithmetic but not a general
    # reshape surface.  Scalar vehicle equations arrive here already at their
    # target shape, so preserve the value (and its limbs) instead of crossing
    # the precision boundary merely to perform an identity reshape.
    if tuple(g_shape) == tuple(t_shape):
        return G

    # If gradient is a scalar, broadcast directly to target shape
    if not g_shape and t_shape:
        return AbstractTensor.ones(tuple(t_shape), dtype=getattr(G, "dtype", None), device=getattr(G, "device", None)) * G

    # Reduce extra leading dims
    if len(g_shape) > len(t_shape):
        reduce_axes = tuple(range(len(g_shape) - len(t_shape)))
        G = AbstractTensor.sum(G, dim=reduce_axes)

    # Now same rank: sum where target has size 1 but grad has >1
    g_shape = list(getattr(G, "shape", ()))
    for ax, (gs, ts) in enumerate(zip(g_shape, t_shape)):
        if ts == 1 and gs != 1:
            G = AbstractTensor.sum(G, dim=ax, keepdim=True)

    return G.reshape(tuple(t_shape))

def expand_to(G, shape):
    """Broadcast through the guaranteed AbstractTensor operator surface."""

    return AbstractTensor.broadcast_to(G, shape)


def expand_reduction(G, shape, axis=None, keepdim=False):
    """Broadcast a reduction gradient with the reduced axes restored.

    General broadcasting cannot infer whether a shape ``(N,)`` reduced from
    ``(N, M)`` came from axis 0 or axis 1. The forward reduction metadata can,
    so preserve and use it rather than relying on a backend-specific guess.
    """

    target_shape = tuple(shape)
    if axis is None:
        axes = tuple(range(len(target_shape)))
    elif isinstance(axis, (tuple, list)):
        axes = tuple(
            sorted(
                (item if item >= 0 else len(target_shape) + item)
                for item in axis
            )
        )
    else:
        normalized = axis if axis >= 0 else len(target_shape) + axis
        axes = (normalized,)
    if axis is None and not keepdim:
        # Scalar wrappers may store their one value as shape ``(1,)``. The
        # logical reduction output is still rank zero, so normalize it before
        # restoring all reduced dimensions.
        G = G.reshape((1,) * len(target_shape))
    elif not keepdim and axes:
        restored_shape = list(getattr(G, "shape", ()))
        for reduced_axis in axes:
            restored_shape.insert(reduced_axis, 1)
        G = G.reshape(tuple(restored_shape))
    return expand_to(G, target_shape)


def indicator(cond):
    return AbstractTensor.where(cond, 1, 0)


def reverse_cumsum(G, dim=0):
    """Adjoint of cumsum: suffix sums along the same dimension."""
    axis = dim if dim >= 0 else len(G.shape) + dim
    index = [slice(None)] * len(G.shape)
    index[axis] = slice(None, None, -1)
    reversed_gradient = G[tuple(index)]
    return reversed_gradient.cumsum(dim=axis)[tuple(index)]


def index_adjoint(G, source, index):
    """Transpose indexing, accumulating repeated first-axis gathers.

    Integer-array indexing is topology, not numeric tensor data. Sort and
    prefix-sum the numeric gradient through AbstractTensor so repeated indices
    accumulate correctly without a backend-specific scatter-add primitive.
    Basic indexing retains the direct assignment path.
    """

    input_shape = tuple(source.shape)
    if isinstance(index, AbstractTensor):
        index = index.tolist()

    # ``None``/newaxis is layout-only: it consumes no source axis and inserts
    # a singleton result axis.  Remove those singleton axes from the incoming
    # gradient before applying the adjoint of the remaining source index.
    if isinstance(index, tuple) and any(item is None for item in index):
        inserted_axes = []
        output_axis = 0
        for item in index:
            if item is None:
                inserted_axes.append(output_axis)
                output_axis += 1
            elif isinstance(item, (int, np.integer)):
                continue
            elif item is Ellipsis or isinstance(item, slice):
                output_axis += 1
            else:
                raw = item.tolist() if hasattr(item, "tolist") else item
                output_axis += max(1, np.asarray(raw).ndim)
        gradient_shape = list(G.shape)
        for axis in reversed(inserted_axes):
            if axis >= len(gradient_shape) or gradient_shape[axis] != 1:
                raise ValueError(
                    "newaxis adjoint requires a singleton gradient axis"
                )
            gradient_shape.pop(axis)
        G = G.reshape(tuple(gradient_shape))
        index = tuple(item for item in index if item is not None)

    def _advanced(item):
        return (
            not isinstance(item, (int, np.integer, slice))
            and item is not Ellipsis
        )

    has_advanced_index = (
        any(_advanced(item) for item in index)
        if isinstance(index, tuple)
        else _advanced(index)
    )
    if not has_advanced_index:
        result = AbstractTensor.zeros_like(source)
        result[index] = G
        return result

    ids = flat_index_ids(index, input_shape).reshape(-1)
    value_count = int(np.prod(input_shape))
    values = G.reshape((len(ids),))
    zeros = AbstractTensor.zeros_like(source)
    zeros = zeros.reshape((value_count,))
    all_ids = np.concatenate((ids, np.arange(value_count, dtype=np.int64)))
    order = np.argsort(all_ids, kind="stable")
    ordered_ids = all_ids[order]
    end_positions = np.flatnonzero(
        np.r_[ordered_ids[1:] != ordered_ids[:-1], True]
    )
    cumulative = AbstractTensor.cat((values, zeros), dim=0)[order].cumsum(dim=0)
    ends = cumulative[end_positions]
    previous = AbstractTensor.cat(
        (ends[:1] * 0.0, cumulative[end_positions[:-1]]), dim=0
    )
    return (ends - previous).reshape(input_shape)


def coerce_to_tensor(value):
    """Return ``value`` as an :class:`AbstractTensor`.

    Backward functions are expected to operate on tensors.  If ``value`` is a
    plain Python scalar, it is wrapped via :meth:`AbstractTensor.tensor` so the
    downstream rule receives a proper tensor.  Any other non-tensor input
    results in a :class:`TypeError` with a clear diagnostic.
    """

    if value is None or isinstance(value, AbstractTensor):
        return value
    if isinstance(value, numbers.Number):
        tensor = AbstractTensor.tensor(value)
        try:
            return tensor.reshape(())
        except Exception:
            return tensor
    raise TypeError(
        f"Backward functions require AbstractTensor inputs, got {type(value).__name__}"
    )

def I_like(X):
    *batch, m, n = X.shape
    dtype = getattr(X, "dtype", None)
    device = getattr(X, "device", None)
    k = m if m < n else n

    # 1) Best case: backend provides an eye()
    try:
        I = AbstractTensor.eye(m, n, dtype=dtype, device=device)  # shape (m, n)
    except Exception:
        # 2) Fallback: build via arange equality if available
        try:
            i = AbstractTensor.arange(m, dtype="int64", device=device).reshape(m, 1)
            j = AbstractTensor.arange(n, dtype="int64", device=device).reshape(1, n)
            ones = AbstractTensor.ones((m, n), dtype=dtype, device=device)
            zeros = AbstractTensor.zeros((m, n), dtype=dtype, device=device)
            I = AbstractTensor.where(i == j, ones, zeros)
        except Exception:
            # 3) Last resort: explicit scatter along the diagonal
            I = AbstractTensor.zeros((m, n), dtype=dtype, device=device)
            # Note: uses setitem semantics your tensors already support in slice backward
            for t in range(k):
                I[(slice(None),) * 0 + (t, t)] = 1  # i.e., I[t, t] = 1

    # Broadcast over batch dims if needed
    if batch:
        I = AbstractTensor.broadcast_to(I, tuple(batch) + (m, n))

    return I


def eps():
    return 1e-12

def T(X):
    ndim = getattr(X, "ndim", len(getattr(X, "shape", ())))
    if ndim < 2:
        if ndim == 0:
            X = X.reshape((1, 1))
        else:
            X = X.reshape((1, X.shape[0]))
    return X.transpose(-2, -1)


def matmul_vjp(g, A, B):
    """VJP for the existing NumPy-style rank-1/rank-2 matmul operator."""

    a_vector = getattr(A, "ndim", len(getattr(A, "shape", ()))) == 1
    b_vector = getattr(B, "ndim", len(getattr(B, "shape", ()))) == 1
    A2 = A.reshape((1, A.shape[0])) if a_vector else A
    B2 = B.reshape((B.shape[0], 1)) if b_vector else B
    if a_vector and b_vector:
        g2 = g.reshape((1, 1))
    elif a_vector:
        g2 = g.reshape((*g.shape[:-1], 1, g.shape[-1]))
    elif b_vector:
        g2 = g.reshape((*g.shape, 1))
    else:
        g2 = g
    gA = unbroadcast(AbstractTensor.matmul(g2, T(B2)), A2.shape)
    gB = unbroadcast(AbstractTensor.matmul(T(A2), g2), B2.shape)
    return gA.reshape(A.shape), gB.reshape(B.shape)


# Keep the ProcessGraph-authored rule self-contained. Returning the result of
# a second tuple-returning helper made nested/multiple matmul adjoints depend on
# forwarding an aggregate through two call frames; direct eager autograd was
# correct, but source-call linking could lose the outer projections. This is
# the same analytical rule as ``matmul_vjp`` above, authored directly in the
# backward function that owns the two returned gradients.
_MATMUL_VJP_SOURCE_BODY = (
    "a_vector = getattr(A, 'ndim', len(getattr(A, 'shape', ()))) == 1; "
    "b_vector = getattr(B, 'ndim', len(getattr(B, 'shape', ()))) == 1; "
    "A2 = A.reshape((1, A.shape[0])) if a_vector else A; "
    "B2 = B.reshape((B.shape[0], 1)) if b_vector else B; "
    "g2 = (g.reshape((1, 1)) if (a_vector and b_vector) else "
    "g.reshape((*g.shape[:-1], 1, g.shape[-1])) if a_vector else "
    "g.reshape((*g.shape, 1)) if b_vector else g); "
    "gA = unbroadcast(AbstractTensor.matmul("
    "g2, B2.transpose(-2, -1)), A2.shape); "
    "gB = unbroadcast(AbstractTensor.matmul("
    "A2.transpose(-2, -1), g2), B2.shape); "
    "return gA.reshape(A.shape), gB.reshape(B.shape)"
)

def pad_vjp(g, source, pad, mode="constant"):
    """Adjoint of a constant pad: crop the gradient back to the original region.

    ``pad`` follows the forward's own convention -- ``(before, after)`` pairs
    running from the LAST dimension backwards -- so this reads it the same way
    rather than assuming a leading-axis order that would silently crop the
    wrong side of a rank-2 gradient.

    Only the constant mode is adjoint-by-cropping. ``reflect``/``replicate``
    fold the padded values back onto interior positions, so their gradient is a
    scatter-add and not a crop; they raise rather than return a plausible wrong
    answer. Negative pads are a crop in the forward direction, whose adjoint is
    a pad, and are refused here for the same reason.
    """

    if str(mode) != "constant":
        raise NotImplementedError(
            f"pad backward is defined for the constant mode; {mode!r} folds "
            "padded positions back onto interior ones and needs a scatter-add "
            "adjoint, not a crop"
        )
    widths = tuple(int(width) for width in (pad or ()))
    if any(width < 0 for width in widths):
        raise NotImplementedError(
            "pad backward is defined for non-negative widths; a negative pad "
            "is a forward crop whose adjoint is a pad"
        )
    rank = len(tuple(g.shape))
    index = [slice(None)] * rank
    for offset, position in enumerate(range(0, len(widths) - 1, 2)):
        axis = rank - 1 - offset
        if axis < 0:
            break
        before, after = widths[position], widths[position + 1]
        index[axis] = slice(before, int(g.shape[axis]) - after)
    return g[tuple(index)].reshape(tuple(source.shape))


def repeat_vjp(g, source, repeats, dim=0):
    """Adjoint of a tiling repeat: sum the tiles back onto one period.

    ``repeat`` lays the whole operand down ``repeats`` times end to end along
    ``dim``, so each source position receives gradient from ``repeats``
    positions spaced one period apart. Splitting the axis into
    ``(repeats, period)`` and summing the leading half is exactly that sum.
    """

    count = int(repeats)
    if count <= 0:
        raise ValueError(f"repeat backward needs a positive count, got {repeats!r}")
    shape = tuple(int(extent) for extent in source.shape)
    if dim is None:
        flat = g.reshape((count, -1))
        return flat.sum(dim=0).reshape(shape)
    axis = int(dim)
    axis = axis if axis >= 0 else len(shape) + axis
    split = (*shape[:axis], count, shape[axis], *shape[axis + 1:])
    return g.reshape(split).sum(dim=axis).reshape(shape)


def repeat_interleave_vjp(g, source, repeats, dim=None):
    """Adjoint of an interleaving repeat: sum each consecutive run.

    Unlike ``repeat``, the copies of one source position are adjacent, so the
    axis splits as ``(extent, repeats)`` and the *trailing* half is summed.
    Getting these two the wrong way round produces a correctly-shaped and
    entirely wrong gradient whenever the extent and the count differ, which is
    why they are separate helpers rather than one with a flag.
    """

    count = int(repeats)
    if count <= 0:
        raise ValueError(
            f"repeat_interleave backward needs a positive count, got {repeats!r}"
        )
    shape = tuple(int(extent) for extent in source.shape)
    if dim is None:
        total = 1
        for extent in shape:
            total *= extent
        return g.reshape((total, count)).sum(dim=1).reshape(shape)
    axis = int(dim)
    axis = axis if axis >= 0 else len(shape) + axis
    split = (*shape[:axis], shape[axis], count, *shape[axis + 1:])
    return g.reshape(split).sum(dim=axis + 1).reshape(shape)


BACKWARD_RULES: Dict[str, Dict[str, Any]] = {
    # ----------------------------------------------------------------------
    # Elementwise unary
    # ----------------------------------------------------------------------
    "neg": {
        "arity": "unary",
        "signature": "y = -x",
        "latex": r"y = -x, \quad \frac{\partial y}{\partial x} = -1",
        "backward": {
            "x": "gx = unbroadcast(-g, x.shape)"
        },
        "python": {
            "parameters" : ["g", "x"],
            "body" : "return unbroadcast(-g, x.shape)"
        },
        "domain": "x: any real",
        "notes": "Pure sign flip.",
        "tags": ["elementwise", "unary"],
    },
    "exp": {
        "arity": "unary",
        "signature": "y = exp(x)",
        "latex": r"y = e^x, \quad \frac{\partial y}{\partial x} = e^x = y",
        "backward": {
            "x": "gx = unbroadcast(g * y, x.shape)"
        },
        "python":  {"parameters": ["g", "x"], "body": "y=x.detach().exp(); return unbroadcast(g * y, x.shape)"},
        "domain": "x: any real",
        "notes": "Use forward output `y` if available for efficiency.",
        "tags": ["elementwise", "unary", "smooth"],
    },
    "log": {
        "arity": "unary",
        "signature": "y = log(x)",
        "latex": r"y = \log x, \quad \frac{\partial y}{\partial x} = 1/x",
        "backward": {
            "x": "gx = unbroadcast(g / (x + eps), x.shape)"
        },
        "python": {"parameters": ["g", "x"], "body": "return unbroadcast(g / (x + eps()), x.shape)"},
        "domain": "x > 0 (strict); practical: x >= eps",
        "notes": "Guard at 0 with eps to avoid NaNs.",
        "tags": ["elementwise", "unary", "smooth", "domain"],
    },
    "sqrt": {
        "arity": "unary",
        "signature": "y = sqrt(x)",
        "latex": r"y = \sqrt{x}, \quad \frac{\partial y}{\partial x} = \frac{1}{2\sqrt{x}}",
        "backward": {
            "x": "gx = unbroadcast(0.5 * g / (y + eps), x.shape)"
        },
        "python": {"parameters": ["g", "x"], "body": "y=x.detach().sqrt(); return unbroadcast(0.5 * g / (y + eps()), x.shape)"},
        "domain": "x >= 0; practical: x >= 0 with eps guard",
        "notes": "Prefer using forward output `y` for stability.",
        "tags": ["elementwise", "unary", "smooth", "domain"],
    },
    "abs": {
        "arity": "unary",
        "signature": "y = |x|",
        "latex": r"y = |x|, \quad \frac{\partial y}{\partial x} = \mathrm{sign}(x) \text{ for } x \neq 0",
        "backward": {
            "x": "gx = unbroadcast(g * where(x>0, 1, where(x<0, -1, 0)), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g * AbstractTensor.where(x>0, 1, AbstractTensor.where(x<0, -1, 0)), x.shape)",
        },
        "domain": "x: any real",
        "notes": "Subgradient at x=0 set to 0. Other choices are valid but less common.",
        "tags": ["elementwise", "unary", "nonsmooth"],
    },
    "sin": {
        "arity": "unary",
        "signature": "y = sin(x)",
        "latex": r"y = \sin x, \quad \frac{\partial y}{\partial x} = \cos x",
        "backward": {
            "x": "gx = unbroadcast(g * cos(x), x.shape)"
        },
        "python": {
                    "parameters": ["g", "x"],
                    "body": "return unbroadcast(g * AbstractTensor.cos(x), x.shape)"
                },
        "domain": "x: any real",
        "notes": "",
        "tags": ["elementwise", "unary", "smooth", "trig"],
    },
    "cos": {
        "arity": "unary",
        "signature": "y = cos(x)",
        "latex": r"y = \cos x, \quad \frac{\partial y}{\partial x} = -\sin x",
        "backward": {
            "x": "gx = unbroadcast(-g * sin(x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(-g * AbstractTensor.sin(x), x.shape)"
        },
        "domain": "x: any real",
        "notes": "",
        "tags": ["elementwise", "unary", "smooth", "trig"],
    },
    "tan": {
        "arity": "unary",
        "signature": "y = tan(x)",
        "latex": r"y = \tan x, \quad \frac{\partial y}{\partial x} = \sec^2 x = 1 + \tan^2 x",
        "backward": {
            "x": "gx = unbroadcast(g * (1 + y*y), x.shape)"
        },
        "python": {
                    "parameters": ["g", "x", "y"],
                    "body": "return unbroadcast(g * (1 + y*y), x.shape)"
                },
        "domain": "x != (pi/2 + k*pi)",
        "notes": "Use forward output `y` to compute 1 + tan^2(x).",
        "tags": ["elementwise", "unary", "smooth", "trig"],
    },
    "tanh": {
        "arity": "unary",
        "signature": "y = tanh(x)",
        "latex": r"y = \tanh x, \quad \frac{\partial y}{\partial x} = 1 - \tanh^2 x = 1 - y^2",
        "backward": {
            "x": "gx = g * (1 - (x.detach().tanh()*x.detach().tanh()))"
        },
        "python": {
            "parameters": ["g", "x"],
            # Unary elementwise tanh preserves shape exactly.  Routing its VJP
            # through the general broadcast reducer added dynamic shape-frame
            # inputs to an otherwise isolated fused kernel; those inputs are
            # unnecessary and prevent the native backward from being a pure
            # elementwise region.
            "body": "y = x.detach().tanh(); return g * (1 - y*y)"
        },
        "domain": "x: any real",
        "notes": "",
        "tags": ["elementwise", "unary", "smooth", "nn"],
    },
    # Widening a value into a float changes its type, not its magnitude, so
    # the reverse is the identity. The narrowing direction is piecewise
    # constant and is declared nondifferentiable in ``autograd`` instead --
    # the pair is deliberately asymmetric, and saying so here is what keeps
    # someone from "fixing" the asymmetry later.
    "sitofp": {
        "arity": "unary",
        "signature": "y = float(x)",
        "latex": r"y = x, \quad \frac{\partial y}{\partial x} = 1",
        "backward": {"x": "gx = unbroadcast(g, x.shape)"},
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g, x.shape)",
        },
        "domain": "x: any value representable in the wider type",
        "notes": "A widening cast is an identity on the value.",
        "tags": ["cast", "unary", "identity"],
    },
    "uitofp": {
        "arity": "unary",
        "signature": "y = float(x)",
        "latex": r"y = x, \quad \frac{\partial y}{\partial x} = 1",
        "backward": {"x": "gx = unbroadcast(g, x.shape)"},
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g, x.shape)",
        },
        "domain": "x >= 0",
        "notes": "Unsigned widening; identical adjoint to sitofp.",
        "tags": ["cast", "unary", "identity"],
    },
    # Structural reverses. These move gradient between positions rather than
    # scaling it, so each one is a rearrangement whose adjoint is the exact
    # inverse rearrangement -- and each carries its forward's own metadata
    # convention, which is where getting one wrong stays invisible.
    "pad": {
        "arity": "unary",
        "signature": "y = pad(x, pad, value=0, mode='constant')",
        "latex": r"y_{i+b} = x_i,\quad \frac{\partial L}{\partial x_i} = g_{i+b}",
        "backward": {
            "x": "gx = crop(g, pad)"
        },
        "python": {
            "parameters": ["g", "x", "pad", "mode"],
            "body": "return pad_vjp(g, x, pad, mode)",
        },
        "domain": "constant mode, non-negative widths",
        "notes": (
            "``pad`` runs (before, after) from the LAST dimension backwards. "
            "reflect/replicate need a scatter-add adjoint and raise. "
            "The crop records a ``slice`` step, which ``ProgramRunner`` reaches "
            "through ``__getitem__`` -- see the dispatch note there. It is not "
            "written with ``index_select`` because that forward is not "
            "instrumented on the tape at all, so such a rule would silently "
            "drop the step from a captured backward program."
        ),
        "tags": ["structural", "unary", "shape"],
    },
    "repeat": {
        "arity": "unary",
        "signature": "y = repeat(x, repeats, dim=0)",
        "latex": r"\frac{\partial L}{\partial x_i} = \sum_{k<r} g_{i + kn}",
        "backward": {
            "x": "gx = sum_over_tiles(g, repeats, dim)"
        },
        "python": {
            "parameters": ["g", "x", "repeats", "dim"],
            "body": "return repeat_vjp(g, x, repeats, dim)",
        },
        "domain": "repeats >= 1",
        "notes": "Tiling: the copies are one period apart, so the split is (repeats, extent).",
        "tags": ["structural", "unary", "shape"],
    },
    "repeat_interleave": {
        "arity": "unary",
        "signature": "y = repeat_interleave(x, repeats, dim=None)",
        "latex": r"\frac{\partial L}{\partial x_i} = \sum_{k<r} g_{ir + k}",
        "backward": {
            "x": "gx = sum_over_runs(g, repeats, dim)"
        },
        "python": {
            "parameters": ["g", "x", "repeats", "dim"],
            "body": "return repeat_interleave_vjp(g, x, repeats, dim)",
        },
        "domain": "repeats >= 1",
        "notes": "Interleaving: the copies are adjacent, so the split is (extent, repeats).",
        "tags": ["structural", "unary", "shape"],
    },
    # The inverse-trigonometric and hyperbolic family. Every one of these was
    # already a forward primitive -- ELEMENTWISE_UNARY carries them and the C,
    # LLVM and Fortran lanes all lower them -- but none had a reverse, so any
    # tape touching one simply had no gradient for it. Their derivatives are
    # exact and elementary; the only care they need is at the domain edges,
    # where the guard is stated per rule rather than left to chance.
    "asin": {
        "arity": "unary",
        "signature": "y = asin(x)",
        "latex": r"y = \arcsin x, \quad \frac{\partial y}{\partial x} = \frac{1}{\sqrt{1-x^2}}",
        "backward": {
            "x": "gx = unbroadcast(g / sqrt(1 - x*x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g / (AbstractTensor.sqrt(1 - x*x) + eps()), x.shape)",
        },
        "domain": "|x| < 1; the derivative diverges at +/-1",
        "notes": "eps guards the endpoints, where the true slope is unbounded.",
        "tags": ["elementwise", "unary", "smooth", "trig", "domain"],
    },
    "acos": {
        "arity": "unary",
        "signature": "y = acos(x)",
        "latex": r"y = \arccos x, \quad \frac{\partial y}{\partial x} = \frac{-1}{\sqrt{1-x^2}}",
        "backward": {
            "x": "gx = unbroadcast(-g / sqrt(1 - x*x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(-g / (AbstractTensor.sqrt(1 - x*x) + eps()), x.shape)",
        },
        "domain": "|x| < 1; the derivative diverges at +/-1",
        "notes": "Same magnitude as asin with the opposite sign.",
        "tags": ["elementwise", "unary", "smooth", "trig", "domain"],
    },
    "atan": {
        "arity": "unary",
        "signature": "y = atan(x)",
        "latex": r"y = \arctan x, \quad \frac{\partial y}{\partial x} = \frac{1}{1+x^2}",
        "backward": {
            "x": "gx = unbroadcast(g / (1 + x*x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g / (1 + x*x), x.shape)",
        },
        "domain": "x: any real",
        "notes": "No guard needed; the denominator is bounded below by 1.",
        "tags": ["elementwise", "unary", "smooth", "trig"],
    },
    "sinh": {
        "arity": "unary",
        "signature": "y = sinh(x)",
        "latex": r"y = \sinh x, \quad \frac{\partial y}{\partial x} = \cosh x",
        "backward": {
            "x": "gx = unbroadcast(g * cosh(x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g * AbstractTensor.cosh(x), x.shape)",
        },
        "domain": "x: any real",
        "notes": "The hyperbolic mirror of sin -> cos, without the sign flip.",
        "tags": ["elementwise", "unary", "smooth", "hyperbolic"],
    },
    "cosh": {
        "arity": "unary",
        "signature": "y = cosh(x)",
        "latex": r"y = \cosh x, \quad \frac{\partial y}{\partial x} = \sinh x",
        "backward": {
            "x": "gx = unbroadcast(g * sinh(x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g * AbstractTensor.sinh(x), x.shape)",
        },
        "domain": "x: any real",
        "notes": "Unlike cos -> -sin, this one carries no sign flip.",
        "tags": ["elementwise", "unary", "smooth", "hyperbolic"],
    },
    "asinh": {
        "arity": "unary",
        "signature": "y = asinh(x)",
        "latex": r"y = \operatorname{arcsinh} x, \quad \frac{\partial y}{\partial x} = \frac{1}{\sqrt{x^2+1}}",
        "backward": {
            "x": "gx = unbroadcast(g / sqrt(x*x + 1), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g / AbstractTensor.sqrt(x*x + 1), x.shape)",
        },
        "domain": "x: any real",
        "notes": "No guard needed; the radicand is bounded below by 1.",
        "tags": ["elementwise", "unary", "smooth", "hyperbolic"],
    },
    "acosh": {
        "arity": "unary",
        "signature": "y = acosh(x)",
        "latex": r"y = \operatorname{arccosh} x, \quad \frac{\partial y}{\partial x} = \frac{1}{\sqrt{x^2-1}}",
        "backward": {
            "x": "gx = unbroadcast(g / sqrt(x*x - 1), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g / (AbstractTensor.sqrt(x*x - 1) + eps()), x.shape)",
        },
        "domain": "x > 1; the derivative diverges at 1",
        "notes": "eps guards x -> 1+, where the true slope is unbounded.",
        "tags": ["elementwise", "unary", "smooth", "hyperbolic", "domain"],
    },
    "atanh": {
        "arity": "unary",
        "signature": "y = atanh(x)",
        "latex": r"y = \operatorname{arctanh} x, \quad \frac{\partial y}{\partial x} = \frac{1}{1-x^2}",
        "backward": {
            "x": "gx = unbroadcast(g / (1 - x*x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g / (1 - x*x + eps()), x.shape)",
        },
        "domain": "|x| < 1; the derivative diverges at +/-1",
        "notes": "eps guards the endpoints, where the true slope is unbounded.",
        "tags": ["elementwise", "unary", "smooth", "hyperbolic", "domain"],
    },
    "sigmoid": {
        "arity": "unary",
        "signature": "y = sigmoid(x)",
        "latex": r"y = \sigma(x) = \frac{1}{1+e^{-x}}, \quad \frac{\partial y}{\partial x} = y(1-y)",
        "backward": {
            "x": "gx = unbroadcast(g * y * (1 - y), x.shape)"
        },
        "python":{
            "parameters": ["g", "x", "y"],
            "body": "return unbroadcast(g * y * (1 - y), x.shape)"
        },
        "domain": "x: any real",
        "notes": "Use numerically stable sigmoid implementation in forward.",
        "tags": ["elementwise", "unary", "smooth", "nn"],
    },
    "relu": {
        "arity": "unary",
        "signature": "y = relu(x) = max(x, 0)",
        "latex": r"y = \max(x,0), \quad \frac{\partial y}{\partial x} = \mathbf{1}_{x>0}",
        "backward": {
            "x": "gx = unbroadcast(g * indicator(x>0), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g * AbstractTensor.where(x>0, 1, 0), x.shape)"
        },
        "domain": "x: any real",
        "notes": "At x=0 use subgradient 0 by convention.",
        "tags": ["elementwise", "unary", "nonsmooth", "nn"],
    },
    "leaky_relu": {
        "arity": "unary",
        "signature": "y = leaky_relu(x; alpha) = max(x, alpha*x)",
        "latex": r"y=\begin{cases}x & x>0\\ \alpha x & x\le0\end{cases},\quad \frac{\partial y}{\partial x}=\begin{cases}1 & x>0\\ \alpha & x\le0\end{cases}",
        "backward": {
            "x": "gx = unbroadcast(g * where(x>0, 1, alpha), x.shape)"
        },
        "python": {
            "parameters": ["g", "x", "alpha"],
            "body": "return unbroadcast(g * AbstractTensor.where(x>0, 1, alpha), x.shape)"
        },
        "domain": "alpha in (0,1) typically",
        "notes": "Alpha passed as parameter to forward. Same value used in backward.",
        "tags": ["elementwise", "unary", "nonsmooth", "nn"],
    },
    "softplus": {
        "arity": "unary",
        "signature": "y = softplus(x) = log(1 + exp(x))",
        "latex": r"y = \log(1+e^{x}),\quad \frac{\partial y}{\partial x} = \sigma(x)",
        "backward": {
            "x": "gx = unbroadcast(g * sigmoid(x), x.shape)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return unbroadcast(g * AbstractTensor.sigmoid(x), x.shape)"
        },
        "domain": "x: any real",
        "notes": "Use numerically stable softplus in forward.",
        "tags": ["elementwise", "unary", "smooth", "nn"],
    },

    # ----------------------------------------------------------------------
    # Elementwise binary
    # ----------------------------------------------------------------------
    "add": {
        "arity": "binary",
        "signature": "z = x + y",
        "latex": r"z = x+y,\quad \frac{\partial z}{\partial x}=1,\ \frac{\partial z}{\partial y}=1",
        "backward": {
            "x": "gx = unbroadcast(g, x.shape)",
            "y": "gy = unbroadcast(g, y.shape)",
        },
        "python": {"parameters": ["g", "x", "y"], "body": "gx=unbroadcast(g, x.shape); gy=unbroadcast(g, y.shape); return gx, gy"},
        "domain": "x,y: any real; broadcasting allowed",
        "notes": "Pure passthrough with broadcasting unrolled.",
        "tags": ["elementwise", "binary"],
    },
    "sub": {
        "arity": "binary",
        "signature": "z = x - y",
        "latex": r"z = x-y,\quad \frac{\partial z}{\partial x}=1,\ \frac{\partial z}{\partial y}=-1",
        "backward": {
            "x": "gx = unbroadcast(g, x.shape)",
            "y": "gy = unbroadcast(-g, y.shape)",
        },
        "python": {"parameters": ["g", "x", "y"], "body": "gx=unbroadcast(g, x.shape); gy=unbroadcast(-g, y.shape); return gx, gy"},
        "domain": "x,y: any real; broadcasting allowed",
        "notes": "",
        "tags": ["elementwise", "binary"],
    },
    "mul": {
        "arity": "binary",
        "signature": "z = x * y",
        "latex": r"z = xy,\quad \frac{\partial z}{\partial x}=y,\ \frac{\partial z}{\partial y}=x",
        "backward": {
            "x": "gx = unbroadcast(g * y, x.shape)",
            "y": "gy = unbroadcast(g * x, y.shape)",
        },
        "python": {"parameters": ["g", "x", "y"], "body": "return unbroadcast(g*y, x.shape), unbroadcast(g*x, y.shape)"},
        "domain": "x,y: any real; broadcasting allowed",
        "notes": "",
        "tags": ["elementwise", "binary"],
    },
    "div": {
        "arity": "binary",
        "signature": "z = x / y",
        "latex": r"z = x/y,\quad \frac{\partial z}{\partial x}=1/y,\ \frac{\partial z}{\partial y}=-x/y^2",
        "backward": {
            "x": "gx = unbroadcast(g / (y + eps), x.shape)",
            "y": "gy = unbroadcast(-g * x / ((y + eps)*(y + eps)), y.shape)",
        },
        "python": {"parameters": ["g", "x", "y"], "body": "ys=y+eps(); return unbroadcast(g/ys, x.shape), unbroadcast(-g*x/(ys*ys), y.shape)"},
        "domain": "y != 0; practical: |y| >= eps",
        "notes": "Guard division by zero with eps.",
        "tags": ["elementwise", "binary"],
    },
    "pow": {
        "arity": "binary",
        "signature": "z = x ** p   # exponent p may be tensor or scalar",
        "latex": [
            r"z = x^p, \quad \frac{\partial z}{\partial x} = p x^{p-1}",
            r"\frac{\partial z}{\partial p} = x^p \log x \quad (x>0)"
        ],
        "backward": {
            "x": "gx = unbroadcast(g * p * (x)**(p - 1), x.shape)",
            "p": "gp = unbroadcast(g * (x)**p * log(abs(x) + eps), p.shape)",
        },
        "python": {
            "parameters": ["g", "x", "p"],
            "body": "absx=abs(x); xs=absx+eps(); ys=x**p; gx=unbroadcast(g*p*(x**(p-1)), x.shape); gp=unbroadcast(g*ys*AbstractTensor.log(xs), p.shape); return gx, gp"
        },
        "domain": "x>0 if p varies; if p is integer constant, extend by continuity.",
        "notes": "When p is constant, only x-branch is needed.",
        "tags": ["elementwise", "binary", "domain"],
    },
    "mod": {
        "arity": "binary",
        "signature": "z = x mod y",
        "latex": [
            r"\frac{\partial z}{\partial x}=1",
            r"\frac{\partial z}{\partial y}=-\operatorname{floor}(x/y)",
        ],
        "backward": {
            "x": "gx = unbroadcast(g, x.shape)",
            "y": "gy = unbroadcast(-g * floor(x/y), y.shape)",
        },
        "python": {
            "parameters": ["g", "x", "y"],
            "body": (
                "xd=x.detach(); yd=y.detach(); r=xd%yd; q=(xd-r)/yd; "
                "return unbroadcast(g, x.shape), unbroadcast(-g*q, y.shape)"
            ),
        },
        "domain": "y != 0; derivative is piecewise and undefined at jumps",
        "notes": "Matches Python, NumPy, and Torch floor-remainder semantics.",
        "tags": ["elementwise", "binary", "piecewise"],
    },
    "maximum": {
        "arity": "binary",
        "signature": "z = maximum(x, y)",
        "latex": r"z_i = \max(x_i, y_i)",
        "backward": {
            "x": "gx = unbroadcast(g * where(x>y, 1, where(x<y, 0, 0.5)), x.shape)",
            "y": "gy = unbroadcast(g * where(y>x, 1, where(y<x, 0, 0.5)), y.shape)",
        },
        "python": {
            "parameters": ["g", "x", "y"],
            "body": (
                "mx0=AbstractTensor.where(x>y,1,AbstractTensor.where(x<y,0,0.5)); "
                "mx1=AbstractTensor.where(y>x,1,AbstractTensor.where(y<x,0,0.5)); "
                "return unbroadcast(g*mx0, x.shape), unbroadcast(g*mx1, y.shape)"
            )
        },
        "domain": "x,y: any real",
        "notes": "At ties (x==y) we choose to split gradient equally (0.5/0.5).",
        "tags": ["elementwise", "binary", "nonsmooth"],
    },
    "minimum": {
        "arity": "binary",
        "signature": "z = minimum(x, y)",
        "latex": r"z_i = \min(x_i, y_i)",
        "backward": {
            "x": "gx = unbroadcast(g * where(x<y, 1, where(x>y, 0, 0.5)), x.shape)",
            "y": "gy = unbroadcast(g * where(y<x, 1, where(y>x, 0, 0.5)), y.shape)",
        },
        "python": {
            "parameters": ["g", "x", "y"],
            "body": (
                "mn0=AbstractTensor.where(x<y,1,AbstractTensor.where(x>y,0,0.5)); "
                "mn1=AbstractTensor.where(y<x,1,AbstractTensor.where(y>x,0,0.5)); "
                "return unbroadcast(g*mn0, x.shape), unbroadcast(g*mn1, y.shape)"
            )
        },
        "domain": "x,y: any real",
        "notes": "At ties (x==y) split the gradient 0.5/0.5.",
        "tags": ["elementwise", "binary", "nonsmooth"],
    },
    "atan2": {
        "arity": "binary",
        "signature": "z = atan2(y, x)  (angle of the point (x, y))",
        "latex": r"z = \operatorname{atan2}(y,x),\quad \frac{\partial z}{\partial y} = \frac{x}{x^2+y^2},\ \frac{\partial z}{\partial x} = \frac{-y}{x^2+y^2}",
        "backward": {
            "y": "gy = unbroadcast(g * x / (x*x + y*y + eps), y.shape)",
            "x": "gx = unbroadcast(g * (-y) / (x*x + y*y + eps), x.shape)",
        },
        "python": {
            "parameters": ["g", "y", "x"],
            "body": (
                "denom = x*x + y*y + eps(); "
                "return unbroadcast(g * x / denom, y.shape), unbroadcast(g * (-y) / denom, x.shape)"
            ),
        },
        "domain": "x, y: any real; undefined gradient at the origin, guarded by eps",
        "notes": "Standard atan2 derivative; needed for phase (angle-of-complex) work.",
        "tags": ["elementwise", "binary", "smooth", "trig"],
    },
    "copysign": {
        "arity": "binary",
        "signature": "z = copysign(x, y)  (|x| with the sign bit of y)",
        "latex": r"z = |x|\,s(y),\quad \frac{\partial z}{\partial x} = \mathrm{sign}(x)\,s(y),\ \frac{\partial z}{\partial y} = 0 \text{ a.e.}",
        "backward": {
            "x": "gx = unbroadcast(g * where(x>0, 1, where(x<0, -1, 0)) * copysign(ones_like(y), y), x.shape)",
            "y": "gy = zeros_like(y)",
        },
        "python": {
            "parameters": ["g", "x", "y"],
            "body": (
                "sx = AbstractTensor.where(x>0, 1, AbstractTensor.where(x<0, -1, 0)); "
                "sy = AbstractTensor.copysign(AbstractTensor.ones_like(y), y); "
                "return unbroadcast(g * sx * sy, x.shape), AbstractTensor.zeros_like(y)"
            ),
        },
        "domain": "x, y: any real; s(y) is +1 or -1 by y's sign bit, so -0.0 counts as negative",
        "notes": "Subgradient at x=0 set to 0, as for abs. The sign of y is piecewise constant.",
        "tags": ["elementwise", "binary", "nonsmooth"],
    },
    "round": {
        "arity": "unary",
        "signature": "y = round(x)",
        "latex": r"y = \operatorname{round}(x),\quad \frac{\partial y}{\partial x} = 0 \text{ a.e.}",
        "backward": {
            "x": "gx = zeros_like(x)",
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return AbstractTensor.zeros_like(x)",
        },
        "domain": "x: any real",
        "notes": "Piecewise-constant; gradient is zero almost everywhere (straight-through is not assumed here).",
        "tags": ["elementwise", "unary", "nonsmooth", "nondifferentiable"],
    },
    "floor": {
        "arity": "unary",
        "signature": "y = floor(x)",
        "latex": r"y = \lfloor x \rfloor,\quad \frac{\partial y}{\partial x} = 0 \text{ a.e.}",
        "backward": {
            "x": "gx = zeros_like(x)",
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return AbstractTensor.zeros_like(x)",
        },
        "domain": "x: any real",
        "notes": "Piecewise-constant; gradient is zero almost everywhere.",
        "tags": ["elementwise", "unary", "nonsmooth", "nondifferentiable"],
    },

    # ----------------------------------------------------------------------
    # Complex real/imag/assembly
    #
    # These follow the standard (non-Wirtinger) convention used by e.g.
    # PyTorch: the gradient of ``real(x)`` w.r.t. a complex ``x`` is placed
    # entirely in the real component, and likewise for ``imag``. This is
    # sufficient for optimizing a real-valued loss through real/imag/complex,
    # which is the case this fixes (fft -> real -> sum used to return no
    # gradient at all). Full Wirtinger calculus for holomorphic/antiholomorphic
    # complex objectives is a separate, harder problem -- see the manifesto's
    # open questions.
    # ----------------------------------------------------------------------
    "real": {
        "arity": "unary",
        "signature": "y = real(x)",
        "latex": r"y = \Re(x),\quad \frac{\partial y}{\partial x} = 1 \text{ (placed in the real component)}",
        "backward": {
            "x": "gx = complex(g, zeros_like(g)) if is_complex(x) else g",
        },
        "python": {
            "parameters": ["g", "x"],
            "body": (
                "return AbstractTensor.complex(g, AbstractTensor.zeros_like(g)) "
                "if 'complex' in str(getattr(x, 'dtype', '')) else g"
            ),
        },
        "domain": "x: real or complex",
        "notes": "Non-Wirtinger convention: gradient placed in the real part only.",
        "tags": ["elementwise", "unary", "complex", "linear"],
    },
    "imag": {
        "arity": "unary",
        "signature": "y = imag(x)",
        "latex": r"y = \Im(x),\quad \frac{\partial y}{\partial x} = 1 \text{ (placed in the imaginary component)}",
        "backward": {
            "x": "gx = complex(zeros_like(g), g) if is_complex(x) else zeros_like(g)",
        },
        "python": {
            "parameters": ["g", "x"],
            "body": (
                "return AbstractTensor.complex(AbstractTensor.zeros_like(g), g) "
                "if 'complex' in str(getattr(x, 'dtype', '')) else AbstractTensor.zeros_like(g)"
            ),
        },
        "domain": "x: real or complex",
        "notes": "Non-Wirtinger convention: gradient placed in the imaginary part only. Zero if x was never complex.",
        "tags": ["elementwise", "unary", "complex", "linear"],
    },
    "complex": {
        "arity": "binary",
        "signature": "z = complex(re, im) = re + i*im",
        "latex": r"z = \mathrm{re} + i\,\mathrm{im},\quad \frac{\partial z}{\partial \mathrm{re}} = 1,\ \frac{\partial z}{\partial \mathrm{im}} = 1",
        "backward": {
            "real": "g_re = unbroadcast(real(g), real.shape)",
            "imag": "g_im = unbroadcast(imag(g), imag.shape)",
        },
        "python": {
            "parameters": ["g", "real", "imag"],
            "body": (
                "return (unbroadcast(AbstractTensor.real(g), real.shape), "
                "unbroadcast(AbstractTensor.imag(g), imag.shape))"
            ),
        },
        "domain": "real, imag: real-valued",
        "notes": "Inverse of real/imag; splits an upstream complex gradient back into its two real components.",
        "tags": ["elementwise", "binary", "complex", "linear"],
    },

    # ----------------------------------------------------------------------
    # Reductions
    # ----------------------------------------------------------------------
    "cumsum": {
        "arity": "unary",
        "signature": "y = cumsum(x, dim)",
        "latex": r"y_i = \sum_{j \le i} x_j",
        "backward": {
            "x": "gx is the reverse cumulative sum of g"
        },
        "python": {
            "parameters": ["g", "x", "dim=0"],
            "body": "return reverse_cumsum(g, dim)"
        },
        "domain": "x: any real",
        "notes": "The transpose of a prefix-sum matrix is a suffix sum.",
        "tags": ["reduction", "linear"],
    },
    "sum": {
        "arity": "unary",
        "signature": "y = sum(x, axis=None, keepdim=False)",
        "latex": r"y = \sum_{i \in \mathcal{I}} x_i",
        "backward": {
            "x": "gx = expand_reduction(g, x.shape, axis, keepdim)"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": "return expand_reduction(g, x.shape, axis, keepdim)"
        },
        "domain": "x: any real",
        "notes": "If axis is specified and keepdim=False, conceptually unsqueeze `g` on the reduced axes before expand.",
        "tags": ["reduction", "linear"],
    },
    "mean": {
        "arity": "unary",
        "signature": "y = mean(x, axis=None, keepdim=False)",
        "latex": r"y = \frac{1}{N}\sum_{i \in \mathcal{I}} x_i",
        "backward": {
            "x": "N = number_of_elements_reduced; gx = expand_reduction(g, x.shape, axis, keepdim) / N"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": (
                "N = max(1, x.numel() // max(1, g.numel())); "
                "return expand_reduction(g, x.shape, axis, keepdim) / N"
            )
        },
        "domain": "x: any real",
        "notes": "Same broadcasting mechanics as `sum`, scaled by 1/N.",
        "tags": ["reduction", "linear"],
    },
    "prod": {
        "arity": "unary",
        "signature": "y = prod(x)",
        "latex": r"y = \prod_{i \in \mathcal{I}} x_i",
        "backward": {
            "x": "y = prod(x, axis, keepdim=True); gx = expand_reduction(g, x.shape, axis, keepdim) * y / x"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": (
                "y = x.prod(dim=axis, keepdim=True); "
                "return expand_reduction(g, x.shape, axis, keepdim) * y / x"
            )
        },
        "domain": "x: any real",
        "notes": "Gradient of product; undefined when x contains zeros.",
        "tags": ["reduction", "multiplicative"],
    },
    "max": {
        "arity": "unary",
        "signature": "y = max(x)",
        "latex": r"y = \max_{i \in \mathcal{I}} x_i",
        "backward": {
            "x": "y = max(x, axis, keepdim=True); m = where(x==y, 1, 0); c = sum(m, axis, keepdim=True); gx = expand_reduction(g, x.shape, axis, keepdim) * m / c"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": (
                "y = x.max(dim=axis, keepdim=True); "
                "m = AbstractTensor.where(x==y, 1.0, 0.0); "
                "c = m.sum(dim=axis, keepdim=True); "
                "return expand_reduction(g, x.shape, axis, keepdim) * m / c"
            )
        },
        "domain": "x: any real",
        "notes": "Split gradients equally among maximal elements.",
        "tags": ["reduction", "nonsmooth"],
    },
    "min": {
        "arity": "unary",
        "signature": "y = min(x)",
        "latex": r"y = \min_{i \in \mathcal{I}} x_i",
        "backward": {
            "x": "y = min(x, axis, keepdim=True); m = where(x==y, 1, 0); c = sum(m, axis, keepdim=True); gx = expand_reduction(g, x.shape, axis, keepdim) * m / c"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": (
                "y = x.min(dim=axis, keepdim=True); "
                "m = AbstractTensor.where(x==y, 1.0, 0.0); "
                "c = m.sum(dim=axis, keepdim=True); "
                "return expand_reduction(g, x.shape, axis, keepdim) * m / c"
            )
        },
        "domain": "x: any real",
        "notes": "Split gradients equally among minimal elements.",
        "tags": ["reduction", "nonsmooth"],
    },
    "matmul": {
        "arity": "binary",
        "signature": "Y = matmul(A, B)  # ... x m x k  @  ... x k x n",
        "latex": [
            r"Y = A B,\quad dA = G B^\top,\quad dB = A^\top G",
            r"(Broadcasted batch dims require summing over broadcast axes.)"
        ],
        "backward": {
            "A": "s=g.shape() if callable(getattr(g,'shape',None)) else g.shape; g2 = g.reshape((1, *s)) if getattr(g, 'ndim', len(s)) == 1 else g; gA = unbroadcast(matmul(g2, T(B)), A.shape)",
            "B": "s=g.shape() if callable(getattr(g,'shape',None)) else g.shape; g2 = g.reshape((1, *s)) if getattr(g, 'ndim', len(s)) == 1 else g; gB = unbroadcast(matmul(T(A), g2), B.shape)"
        },
        "python": {
            "parameters": ["g", "A", "B"],
            "body": _MATMUL_VJP_SOURCE_BODY
        },
        "domain": "Inner dims match; batch dims broadcastable.",
        "notes": "Use T() as last-two-dims transpose. Apply unbroadcast to fold batch broadcasting.",
        "tags": ["linear-algebra"],
    },

    "var": {
        "arity": "unary",
        "signature": "y = var(x, axis=None, keepdim=False, unbiased=False)",
        "latex": r"y = \frac{1}{N}\sum_i (x_i - \bar{x})^2 \text{ (population)}",
        "backward": {
            "x": "mu = mean(x, axis, keepdim=True); gx = expand_reduction(g, x.shape, axis, keepdim) * 2*(x - mu)/N"
        },
        "python": {
            "parameters": [
                "g", "x", "axis=None", "keepdim=False", "unbiased=False"
            ],
            "body": (
                "mu = x.mean(dim=axis, keepdim=True); "
                "N  = max(1, x.numel() // max(1, g.numel())); "
                "return expand_reduction(g, x.shape, axis, keepdim) * 2*(x - mu) / N"
            )
        },
        "domain": "x: any real",
        "notes": "For unbiased=True replace N by (N-1) in forward; backward uses population scaling in many libs; match your forward exactly.",
        "tags": ["reduction", "statistics"],
    },
    "std": {
        "arity": "unary",
        "signature": "y = std(x, axis=None, keepdim=False, unbiased=False) = sqrt(var(x))",
        "latex": r"y = \sqrt{\mathrm{var}(x)}",
        "backward": {
            "x": "mu = mean(x, axis, keepdim=True); v = mean((x - mu)**2, axis, keepdim=True); gx = expand_reduction(g, x.shape, axis, keepdim) * (x - mu) / (sqrt(v) * N + eps)"
        },
        "python": {
            "parameters": [
                "g", "x", "axis=None", "keepdim=False", "unbiased=False"
            ],
            "body": (
                "mu = x.mean(dim=axis, keepdim=True); "
                "v  = ((x - mu)**2).mean(dim=axis, keepdim=True); "
                "N  = max(1, x.numel() // max(1, g.numel())); "
                "return expand_reduction(g, x.shape, axis, keepdim) * (x - mu) / (AbstractTensor.sqrt(v) * N + eps())"
            )
        },
        "domain": "x: any real",
        "notes": "Derives via chain rule from var -> sqrt.",
        "tags": ["reduction", "statistics"],
    },

    # ----------------------------------------------------------------------
    # Shape / layout ops
    # ----------------------------------------------------------------------
    "clone": {
        "arity": "unary",
        "signature": "y = x.clone()",
        "latex": r"y = \mathrm{clone}(x),\quad \frac{\partial y}{\partial x} = 1",
        "backward": {
            "x": "gx = g.clone()"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return g.clone() if hasattr(g, 'clone') else g"
        },
        "domain": "x: any real",
        "notes": "Clone is an identity operation with independent storage; gradient passes through unchanged.",
        "tags": ["shape"],
    },
    
    "reshape": {
        "arity": "unary",
        "signature": "y = reshape(x, new_shape)",
        "latex": r"y = \mathrm{Reshape}(x)",
        "backward": {
            "x": "gx = reshape(g, x.shape)"
        },
        "python": {
            "parameters": ["g", "x", "new_shape=None"],
            "body": "return AbstractTensor.reshape(g, getattr(x, 'shape', new_shape))"
        },
        "domain": "Same number of elements.",
        "notes": "Gradient reshapes back.",
        "tags": ["shape"],
    },
    "transpose_last2": {
        "arity": "unary",
        "signature": "y = T(x)  # last-two-dims transpose",
        "latex": r"y = x^\top,\quad \mathrm{(last\ two\ dims)}",
        "backward": {
            "x": "gx = T(g)"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return T(g)"
        },
        "domain": "Tensor with rank >=2",
        "notes": "For general permutes use `permute` rule.",
        "tags": ["shape", "linear"],
    },
    "transpose": {
        "arity": "unary",
        "signature": "y = transpose(x, dim0, dim1)",
        "backward": {"x": "gx = transpose(g, dim0, dim1)"},
        "python": {
            "parameters": ["g", "x", "dim0", "dim1"],
            "body": "return g.transpose(dim0, dim1)",
        },
        "tags": ["shape", "linear"],
    },
    "permute": {
        "arity": "unary",
        "signature": "y = permute(x, perm)",
        "latex": r"y_{i_{\pi(1)},\ldots,i_{\pi(n)}} = x_{i_1,\ldots,i_n}",
        "backward": {
            "x": "inv = inverse_permutation(perm); gx = permute(g, inv)"
        },
        "python": {
            "parameters": ["g", "x", "perm"],
            "body": "inv=[0]*len(perm);for i,pv in enumerate(perm): inv[pv]=i;return AbstractTensor.permute(g, inv)"
        },
        "domain": "Any rank",
        "notes": "Pure reindexing; inverse permutation for backward.",
        "tags": ["shape", "linear"],
    },
    "broadcast_to": {
        "arity": "unary",
        "signature": "y = broadcast_to(x, shape)",
        "latex": r"y = \mathrm{Broadcast}(x)",
        "backward": {
            "x": "gx = unbroadcast(g, x.shape)"
        },
        "python": {
            "parameters": ["g", "x", "shape"],
            "body": "return unbroadcast(g, x.shape)"
        },
        "domain": "Target shape is broadcast-compatible.",
        "notes": "Right-inverse of broadcasting via summation.",
        "tags": ["shape"],
    },
    "unfold2d": {
        "arity": "unary",
        "signature": "y = unfold2d(x, kernel_size, stride, padding, dilation)",
        "latex": r"y = \operatorname{im2col}(x)",
        "backward": {
            "x": "gx = fold2d(g, x.shape, kernel_size, stride, padding, dilation)"
        },
        "python": {
            "parameters": [
                "g", "x", "kernel_size", "stride", "padding", "dilation"
            ],
            "body": "return AbstractTensor.fold2d(g, tuple(x.shape), kernel_size, stride=stride, padding=padding, dilation=dilation)",
        },
        "domain": "Rank-four NCHW tensors with valid convolution geometry.",
        "notes": "The adjoint is overlap-accumulating column-to-image fold.",
        "tags": ["shape", "convolution"],
    },
    "fold2d": {
        "arity": "unary",
        "signature": "y = fold2d(x, output_size, kernel_size, stride, padding, dilation)",
        "latex": r"y = \operatorname{col2im}(x)",
        "backward": {
            "x": "gx = unfold2d(g, kernel_size, stride, padding, dilation)"
        },
        "python": {
            "parameters": [
                "g", "x", "output_size", "kernel_size", "stride",
                "padding", "dilation"
            ],
            "body": "return AbstractTensor.unfold2d(g, kernel_size, stride=stride, padding=padding, dilation=dilation)",
        },
        "domain": "Column tensors paired with valid rank-four output geometry.",
        "notes": "The adjoint is the matching image-to-column transform.",
        "tags": ["shape", "convolution"],
    },
    "contiguous_slice": {
        "arity": "unary",
        "signature": "y = contiguous_slice(x)",
        "backward": {"x": "gx = reshape(pad(reshape(g, gradient_shape), pad), source_shape)"},
        "python": {
            "parameters": ["g", "x", "pad", "gradient_shape", "source_shape"],
            "body": "flat=g.reshape(gradient_shape); return flat.pad(pad=pad).reshape(source_shape)",
        },
        "tags": ["shape", "indexing"],
    },
    "slice": {
        "arity": "unary",
        "signature": "y = x[slices]",
        "latex": r"y = S(x) \text{ (slicing operator)}",
        "backward": {
            "x": "gx = index_adjoint(g, x, slices)"
        },
        "python": {
            "parameters": ["g", "x", "slices"],
            "body": "return index_adjoint(g, x, slices)"
        },
        "domain": "Any real; slices valid.",
        "notes": "Repeated integer-array indices are accumulated, not overwritten.",
        "tags": ["shape", "indexing"],
    },
    "index_set": {
        "arity": "binary",
        "signature": "y = x; y[idx] = v",
        "latex": r"y = x; y[\\text{idx}] = v",
        "backward": {
            "x": "gx = g.clone(); gx[idx] = 0",
            "v": "gv = g[idx]"
        },
        "python": {
            "parameters": ["g", "x", "v", "idx"],
            "body": "gx=g.clone(); gx[idx]=0; gv=g[idx]; return gx, gv"
        },
        "domain": "Any real; idx valid.",
        "notes": "Overwrite assignment; replaced source entries have zero adjoint and the selected gradient flows to the value.",
        "tags": ["indexing"],
    },
    "clone": {
        "arity": "unary",
        "signature": "y = x.clone()",
        "latex": r"y = \mathrm{clone}(x),\quad \frac{\partial y}{\partial x} = 1",
        "backward": {
            "x": "gx = g.clone()"
        },
        "python": {
            "parameters": ["g", "x"],
            "body": "return g.clone() if hasattr(g, 'clone') else g",
        },
        "domain": "Any real",
        "notes": "Identity operation; gradient passes through unchanged.",
        "tags": ["identity"],
    },
    "gather": {
        "arity": "binary",
        "signature": "y = gather(x, index, dim)",
        "latex": r"y_i = x_{index_i}",
        "backward": {
            "x": "gx = index_adjoint(g, x, idx) with idx=[slice(None)]*x.ndims(), idx[axis]=index: the transpose of the gather, ACCUMULATING every position index names more than once"
        },
        "python": {
            "parameters": ["g", "x", "index", "dim"],
            "body": "idx=[slice(None)]*x.ndims(); axis=dim if dim>=0 else x.ndims()+dim; idx[axis]=index; return index_adjoint(g, x, tuple(idx))"
        },
        "domain": "Any real; index valid; repeated indices accumulate (a many-to-one gather such as face->vertex lookup).",
        "notes": (
            "Backward of gather: the adjoint of the same fancy-index read, via "
            "index_adjoint (sort + prefix-sum), so a source position gathered "
            "k times receives the SUM of its k output gradients.  The previous "
            "rule assigned gx[idx] = g, which OVERWRITES on repeated indices and "
            "kept only the last contribution -- measured 2026-09-03 as a 69% "
            "wrong directional derivative on a 5-index gather with two repeats, "
            "and a wholly wrong VJP through the balloon tire's face-vertex "
            "gathers.  No gradient w.r.t index."
        ),
        "tags": ["indexing"],
    },
    "index_select": {
        "arity": "unary",
        "signature": "y = index_select(x, dim, indices)",
        "latex": r"y_i = x_{\text{indices}_i} \text{ along axis } \mathrm{dim}",
        "backward": {
            "x": "gx = swapaxes(index_adjoint(swapaxes(g, 0, dim), swapaxes(x, 0, dim), indices), 0, dim)",
        },
        "python": {
            "parameters": ["g", "x", "indices", "dim"],
            "body": (
                "xt = x.swapaxes(0, dim); gt = g.swapaxes(0, dim); "
                "adj = index_adjoint(gt, xt, indices); return adj.swapaxes(0, dim)"
            ),
        },
        "domain": "indices valid for x.shape[dim]; repeated indices accumulate (correct for a many-to-one gather).",
        "notes": (
            "Was entirely missing: index_select() never called _pre_autograd, so "
            "gradients silently stopped at any index_select in the forward graph "
            "-- discovered while building AbstractTensor.interp (a real linear-"
            "interpolation primitive genuinely needs to backprop through the "
            "gathers that pick each query point's bracketing samples). Reuses "
            "index_adjoint, the same repeated-index-accumulating adjoint "
            "__getitem__'s own fancy-indexing backward already uses, rather than "
            "gather's backward above, which overwrites on repeated indices "
            "instead of accumulating."
        ),
        "tags": ["indexing"],
    },
    "scatter": {
        "arity": "ternary",
        "signature": "y = scatter(x, index, src, dim)",
        "latex": r"y_i = x_i + src_j \text{ for } i = index_j, \; y_i = x_i \text{ otherwise}",
        "backward": {
            "x": "gx = g.clone()",
            "src": "gsrc = g[index]"
        },
        "python": {
            "parameters": ["g", "x", "index", "src"],
            "body": "gx=g.clone(); gsrc=g[index]; return gx, None, gsrc"
        },
        "domain": "Any real; index valid.",
        "notes": "Backward of scatter: pass gradient through x; gather gradient for src at index positions.",
        "tags": ["indexing"],
    },
    "concat": {
        "arity": "n-ary",
        "signature": "y = concat([x1, x2, ...], dim)",
        "latex": r"y = \mathrm{Concat}(x_1,x_2,\ldots; \mathrm{dim})",
        "backward": {
            "x*": "gs = split(g, [xi.shape[dim] for xi in xs], dim)"
        },
        "python": {
            "parameters": ["g", "*xs", "dim"],
            "body": "xs=list(xs); sizes=[x.shape[dim] for x in xs]; parts=AbstractTensor.split(g, sizes, dim); return tuple(unbroadcast(parts[i], xs[i].shape) for i in range(len(xs)))"
        },
        "domain": "Shapes must align on all dims except `dim`.",
        "notes": "Backward is a split of `g` into per-input gradients.",
        "tags": ["shape", "layout"],
    },
    "stack": {
        "arity": "n-ary",
        "signature": "y = stack([x1, x2, ...], dim)",
        "latex": r"y = \mathrm{Stack}(x_1,x_2,\ldots; \mathrm{dim})",
        "backward": {
            "x*": "gx_k = unstack(g, dim)[k]"
        },
        "python": {
            "parameters": ["g", "*xs", "dim"],
            "body": "xs=list(xs); parts=AbstractTensor.unstack(g, dim); return tuple(unbroadcast(parts[i], xs[i].shape) for i in range(len(xs)))"
        },
        "domain": "All inputs same shape.",
        "notes": "Backward is unstack along the stacking dim.",
        "tags": ["shape", "layout"],
    },

    # ----------------------------------------------------------------------
    # Selection / logic
    # ----------------------------------------------------------------------
    "where": {
        "arity": "n-ary",
        "signature": "y = where(cond, a, b)",
        "latex": r"y_i = \begin{cases} a_i & \text{if } cond_i \\ b_i & \text{otherwise}\end{cases}",
        "backward": {
            "a": "ga = unbroadcast(g * indicator(cond), a.shape)",
            "b": "gb = unbroadcast(g * (1 - indicator(cond)), b.shape)"
        },
        "python":{
            "parameters": ["g", "cond", "a", "b"],
            "body": (
                "mask = AbstractTensor.where(cond, 1, 0); "
                "ga = unbroadcast(g * mask, a.shape); "
                "gb = unbroadcast(g * (1 - mask), b.shape); "
                "return None, ga, gb"
            )
        },
        "domain": "cond is boolean/tensor; a,b broadcast-compatible.",
        "notes": "No gradient w.r.t. cond (discrete).",
        "tags": ["selection"],
    },
    "clamp": {
        "arity": "unary",
        "signature": "y = clamp(x, min=None, max=None)",
        "latex": r"y = \min(\max(x, m), M)",
        "backward": {
            "x": "gx = unbroadcast(g * indicator((min is None or x>min) and (max is None or x<max)), x.shape)"
        },
        "python": {
            "parameters": ["g", "x", "min", "max"],
            "body": (
                "left  = AbstractTensor.ones_like(x) if (min is None) else AbstractTensor.where(x>min, 1, 0); "
                "right = AbstractTensor.ones_like(x) if (max is None) else AbstractTensor.where(x<max, 1, 0); "
                "mask = left * right; "
                "return unbroadcast(g * mask, x.shape)"
            )
        },
        "domain": "x real; min<=max if provided.",
        "notes": "Zero gradient outside the open interval; subgradient at endpoints set to 0.",
        "tags": ["elementwise", "nonsmooth"],
    },

    # ----------------------------------------------------------------------
    # Linear algebra
    # ----------------------------------------------------------------------
    "matmul": {
        "arity": "binary",
        "signature": "Y = matmul(A, B)  # ... x m x k  @  ... x k x n",
        "latex": [
            r"Y = A B,\quad dA = G B^\top,\quad dB = A^\top G",
            r"(Broadcasted batch dims require summing over broadcast axes.)"
        ],
        "backward": {
            "A": "s=g.shape() if callable(getattr(g,'shape',None)) else g.shape; g2 = g.reshape((1, *s)) if getattr(g, 'ndim', len(s)) == 1 else g; gA = unbroadcast(matmul(g2, T(B)), A.shape)",
            "B": "s=g.shape() if callable(getattr(g,'shape',None)) else g.shape; g2 = g.reshape((1, *s)) if getattr(g, 'ndim', len(s)) == 1 else g; gB = unbroadcast(matmul(T(A), g2), B.shape)"
        },
        "python": {
            "parameters": ["g", "A", "B"],
            "body": _MATMUL_VJP_SOURCE_BODY
        },
        "domain": "Inner dims match; batch dims broadcastable.",
        "notes": "Use T() as last-two-dims transpose. Apply unbroadcast to fold batch broadcasting.",
        "tags": ["linear-algebra"],
    },
    "dot": {
        "arity": "binary",
        "signature": "y = dot(a, b, dim=-1)  # inner product vectors",
        "latex": r"y = \sum_i a_i b_i,\quad da = g b,\ db = g a",
        "backward": {
            "a": "ga = unbroadcast(g * b, a.shape)",
            "b": "gb = unbroadcast(g * a, b.shape)"
        },
        "python": {
            "parameters": ["g", "a", "b"],
            "body": "return unbroadcast(g*b, a.shape), unbroadcast(g*a, b.shape)"
        },
        "domain": "a,b same shape along `dim`.",
        "notes": "Equivalent to reduce(sum(a*b, dim)).",
        "tags": ["linear-algebra"],
    },
    "norm2": {
        "arity": "unary",
        "signature": "y = ||x||_2 = sqrt(sum(x^2, axis, keepdim=False))",
        "latex": r"y = \sqrt{\sum_i x_i^2},\quad \frac{\partial y}{\partial x} = \frac{x}{\|x\|_2}",
        "backward": {
            "x": "gx = expand_reduction(g, x.shape, axis, keepdim) * x / (norm2(x, axis, keepdim=True) + eps)"
        },
        "python": {
            "parameters": ["g", "x", "axis=None", "keepdim=False"],
            "body": "n = AbstractTensor.sqrt((x*x).sum(dim=axis, keepdim=True)) + eps(); return expand_reduction(g, x.shape, axis, keepdim) * x / n"
        },
        "domain": "x real; handle zero norm via eps.",
        "notes": "For axis=None treat as scalar norm; else vectorized by axis.",
        "tags": ["linear-algebra", "smooth"],
    },
    "inverse": {
        "arity": "unary",
        "signature": "Y = inverse(X)",
        "latex": r"dX = -X^{-\top} \, G \, X^{-\top}",
        "backward": {
            "X": "gX = - matmul(T(inverse(X)), matmul(g, T(inverse(X))))"
        },
        "python": {
            "parameters": ["g", "X"],
            "body": "iXT = T(AbstractTensor.inverse(X)); return - AbstractTensor.matmul(iXT, AbstractTensor.matmul(g, iXT))"
        },
        "domain": "X square and nonsingular.",
        "notes": "Uses the identity d(X^{-1}) = -X^{-1}(dX)X^{-1}.",
        "tags": ["linear-algebra", "matrix-calculus", "advanced"],
    },
    "det": {
        "arity": "unary",
        "signature": "y = det(X)",
        "latex": r"dy = \det(X)\,\mathrm{tr}(X^{-1} dX)\quad \Rightarrow\quad \frac{\partial y}{\partial X} = y \, X^{-\top}",
        "backward": {
            "X": "gX = g * det(X) * T(inverse(X))"
        },
        "python": {
            "parameters": ["g", "X"],
            "body": "return g * AbstractTensor.det(X) * T(AbstractTensor.inverse(X))"
        },
        "domain": "X square and nonsingular.",
        "notes": "When X is singular, gradient is undefined; practical handling may return NaNs or zeros.",
        "tags": ["linear-algebra", "matrix-calculus", "advanced"],
    },
    "trace": {
        "arity": "unary",
        "signature": "y = trace(X)",
        "latex": r"dy = \mathrm{tr}(dX) \Rightarrow \frac{\partial y}{\partial X} = I",
        "backward": {
            "X": "gX = g * I_like(X)"
        },
        "python": {
            "parameters": ["g", "X"],
            "body": "return g * I_like(X)"
        },
        "domain": "Square last-two-dims assumed; otherwise trace over min(n,m).",
        "notes": "Implement I_like(X) as an identity on the last two dims, broadcast over batch dims.",
        "tags": ["linear-algebra"],
    },

    # ----------------------------------------------------------------------
    # Fourier transforms
    # ----------------------------------------------------------------------
    "fft": {
        "arity": "unary",
        "signature": "y = fft(x, n=None, axis=-1, norm=None)",
        "latex": r"y = \mathcal{F}(x),\quad \frac{\partial y}{\partial x} = \mathcal{F}^{-1}(g)",
        "backward": {
            "x": "gx = ifft(g, n=n, axis=axis, norm=norm)",
        },
        "python": {
            "parameters": ["g", "x", "n=None", "axis=-1", "norm=None"],
            "body": "return AbstractTensor.ifft(g, n=n, axis=axis, norm=norm)",
        },
        "domain": "x real or complex",
        "notes": "Gradient is the inverse FFT of the upstream gradient.",
        "tags": ["fourier", "linear"],
    },
    "ifft": {
        "arity": "unary",
        "signature": "y = ifft(x, n=None, axis=-1, norm=None)",
        "latex": r"y = \mathcal{F}^{-1}(x),\quad \frac{\partial y}{\partial x} = \mathcal{F}(g)",
        "backward": {
            "x": "gx = fft(g, n=n, axis=axis, norm=norm)",
        },
        "python": {
            "parameters": ["g", "x", "n=None", "axis=-1", "norm=None"],
            "body": "return AbstractTensor.fft(g, n=n, axis=axis, norm=norm)",
        },
        "domain": "x real or complex",
        "notes": "Gradient is the forward FFT of the upstream gradient.",
        "tags": ["fourier", "linear"],
    },
    "rfft": {
        "arity": "unary",
        "signature": "y = rfft(x, n=None, axis=-1, norm=None)",
        "latex": r"y = \mathcal{F}_r(x),\quad \frac{\partial y}{\partial x} = \mathcal{F}^{-1}_r(g)",
        "backward": {
            "x": "gx = irfft(g, n=n, axis=axis, norm=norm)",
        },
        "python": {
            "parameters": ["g", "x", "n=None", "axis=-1", "norm=None"],
            "body": "return AbstractTensor.irfft(g, n=n, axis=axis, norm=norm)",
        },
        "domain": "x real",
        "notes": "Real-input FFT uses inverse real FFT for gradients.",
        "tags": ["fourier", "linear"],
    },
    "irfft": {
        "arity": "unary",
        "signature": "y = irfft(x, n=None, axis=-1, norm=None)",
        "latex": r"y = \mathcal{F}^{-1}_r(x),\quad \frac{\partial y}{\partial x} = \mathcal{F}_r(g)",
        "backward": {
            "x": "gx = rfft(g, n=n, axis=axis, norm=norm)",
        },
        "python": {
            "parameters": ["g", "x", "n=None", "axis=-1", "norm=None"],
            "body": "return AbstractTensor.rfft(g, n=n, axis=axis, norm=norm)",
        },
        "domain": "x spectrum with Hermitian symmetry",
        "notes": "Inverse real FFT uses forward real FFT for gradients.",
        "tags": ["fourier", "linear"],
    },

    # ----------------------------------------------------------------------
    # Softmax family
    # ----------------------------------------------------------------------
    "softmax": {
        "arity": "unary",
        "signature": "y = softmax(x, dim)",
        "latex": r"\frac{\partial y}{\partial x} = \mathrm{diag}(y) - y y^\top",
        "backward": {
            "x": "s = softmax(x, dim); dot = sum(g * s, dim, keepdim=True); gx = (g - dot) * s"
        },
        "python":{
            "parameters": ["g", "x", "dim"],
            "body": "s=AbstractTensor.softmax(x, dim); dot=AbstractTensor.sum(g*s, axis=dim, keepdim=True); return (g - dot) * s"
        },
        "domain": "x real; `dim` valid.",
        "notes": "Classic VJP form avoids an explicit Jacobian.",
        "tags": ["nn", "softmax"],
    },
    "log_softmax": {
        "arity": "unary",
        "signature": "y = log_softmax(x, dim)",
        "latex": r"\frac{\partial y}{\partial x} = I - \mathbf{1} y^\top_{\exp} \quad\text{with } y_{\exp}=\mathrm{softmax}(x)",
        "backward": {
            "x": "s = softmax(x, dim); dot = sum(g, dim, keepdim=True); gx = g - dot * s"
        },
        "python":{
            "parameters": ["g", "x", "dim"],
            "body": "s=AbstractTensor.softmax(x, dim); dot=AbstractTensor.sum(g, axis=dim, keepdim=True); return g - dot * s"
        },
        "domain": "x real; `dim` valid.",
        "notes": "Derived from softmax and the chain rule of log.",
        "tags": ["nn", "softmax"],
    },
}
# End of BACKWARD_RULES
