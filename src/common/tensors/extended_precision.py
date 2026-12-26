"""N-double arithmetic owned by a precision-aware tensor wrapper.

An extended value stores an ordinary tensor whose last dimension carries its
limbs, interleaved at stride ``limbs``: the value it denotes is the exact sum
of them, and every limb is a plain slice of the base dtype. ``Precision`` owns
that representation so an unaware tensor operation cannot accidentally treat
limbs as ordinary channels. Every numerical step is still built from the base
tensor's ``+``, ``-`` and ``*`` operations, so operator dispatch and recording
remain backend-neutral.

Limbs as CHANNELS is what makes the storage fit existing tensor backends. The
wrapper remains visible until an explicit collapse, while its payload is an
ordinary wider tensor. A four-channel pixel at two limbs is eight in the last
dimension read with stride two, so RGBA keeps striding and the precision rides
alongside it. Widening is a shape change and collapsing is a strided sum, both
ordinary tensor work.

``n`` is a parameter, not a fixed choice of two. One limb is ordinary
arithmetic and the shim declines; two is double-double; four is quad-double;
larger is an expansion in Shewchuk's sense. Each limb buys roughly 53 more
bits, so ``n`` limbs is about ``16*n`` decimal digits.

Three properties make this practical:

* the limbs are DATA-PARALLEL. Each element's limb chain is dependent, but
  elements are independent, so it vectorises and the cost is flop count rather
  than latency;
* the expansion is ordinary tensor arithmetic, so it RECORDS on the tape and
  the gradient flows through the chain that actually computed the value. There
  is no second derivative to maintain;
* every step preserves the exact sum. ``two_sum`` and ``two_product`` are
  error-free transformations, and the renormalisation below only ever replaces
  a pair by another pair with the same total, so the represented value is
  never silently damaged -- only the final truncation to ``n`` limbs discards
  anything, and it discards exactly what falls below the requested precision.

WHERE THIS STOPS BEING THE RIGHT TOOL. Multiplication is O(n**2) limb
products, and the renormalisation is O(n**2) sequential dependent sums. Around
eight limbs (~128 digits) that is already worse than carrying an integer
significand, and for the millions-of-digits regime the answer is fixed-point
limbs with FFT multiplication, not floating expansions. This is the right tool
from 2 to roughly 8.

The error-free transformations depend on the arithmetic NOT being
reassociated: an optimiser that "simplifies" ``a - (s - a)`` to zero deletes
the correction and silently collapses everything here to plain double. The
compiler must treat these as strict-FP, and recognising ``two_product`` to
fold it onto a fused multiply-add is a compiler identity -- both belong there,
not in workarounds here.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

#: Everything about a limb that depends on which float carries it, stated
#: once. Two elements exist because two worlds do: the CPU lanes hold limbs
#: in binary64, while WGSL and GLSL have no float64 at all, so their limbs
#: are binary32 and there are roughly twice as many of them for the same
#: precision.
#:
#: * ``split`` is Veltkamp's constant ``2**ceil(t/2) + 1`` for a t-bit
#:   significand -- splitting with the wrong one does not degrade Dekker's
#:   product, it invalidates the theorem.
#: * ``digits_per_limb`` is ``t * log10(2)``, used to size orders and the
#:   exact-rational working precision.
#: * ``max_limbs`` is the conservative automatic-planning default retained
#:   for compatibility; it is not a repository-lowering limit. ``ladder`` is
#:   the widths a lane recommends. binary64 walks 2/3/4; binary32
#:   walks 2/4/6/8 -- even steps, because each rung is priced against the
#:   binary64 rung it replaces (two f32 limbs per f64 limb) and odd rungs
#:   would be tiers nothing on the other side corresponds to.
#: * ``sensible_limit`` is where the expansion stops being the right
#:   representation at all (see the module note); it scales with limb
#:   count, not with carried bits, because the O(n**2) cost does.
LIMB_ELEMENTS: dict[str, dict] = {
    "float64": {
        "split": 134217729.0,  # 2**27 + 1
        "digits_per_limb": 15.95,
        "max_limbs": 4,
        "ladder": (2, 3, 4),
        "sensible_limit": 8,
    },
    "float32": {
        "split": 4097.0,  # 2**12 + 1
        "digits_per_limb": 7.22,
        "max_limbs": 8,
        "ladder": (2, 4, 6, 8),
        "sensible_limit": 16,
    },
}

_ELEMENT_SPELLINGS = {
    "float64": "float64", "f64": "float64", "double": "float64",
    "float32": "float32", "f32": "float32", "single": "float32",
}


def limb_element_name(element: Any = None) -> str:
    """The canonical name of a limb element.

    ``None`` means the value never had a dtype stamped, which today is
    always the binary64 default the scalar path assumes. A PRESENT but
    unrecognised element is refused: guessing a splitting constant produces
    plausible numbers whose residuals are quietly wrong.
    """

    if element is None:
        return "float64"
    name = _ELEMENT_SPELLINGS.get(str(element).casefold())
    if name is None:
        raise ValueError(
            f"no limb arithmetic facts for element {element!r}; "
            "supported elements are float64 and float32"
        )
    return name


def limb_element_facts(element: Any = None) -> dict:
    """The facts row for a limb element (see ``limb_element_name``)."""

    return LIMB_ELEMENTS[limb_element_name(element)]


def _complex_dtype(value: Any) -> bool:
    """Whether ``value`` uses a native complex scalar dtype.

    A floating expansion's error-free transforms apply to one real IEEE
    operation. Native complex multiplication is already a compound of real
    operations, so it cannot be treated as one error-free limb operation.
    """

    dtype = getattr(value, "dtype", None)
    if dtype is None:
        try:
            dtype = value.get_dtype()
        except (AttributeError, NotImplementedError):
            dtype = getattr(getattr(value, "data", None), "dtype", None)
    return "complex" in str(dtype).casefold()


# Dekker's splitting constant for binary64: 2**27 + 1. The binary64 alias
# survives because the eager path below IS binary64; element-aware callers
# read ``limb_element_facts`` instead.
_SPLIT = LIMB_ELEMENTS["float64"]["split"]

# Beyond this the expansion is the wrong representation; see the module note.
SENSIBLE_LIMIT = LIMB_ELEMENTS["float64"]["sensible_limit"]

def limbs_for_digits(digits: int, element: Any = None) -> int:
    """Limbs needed to carry ``digits`` decimal digits."""

    import math

    facts = limb_element_facts(element)
    needed = int(math.ceil(float(digits) / facts["digits_per_limb"]))
    return int(min(max(needed, 1), facts["sensible_limit"]))


# --------------------------------------------------------------------------
# the representation: limbs are CHANNELS, in the last dimension


def limb(value: Any, index: int, limbs: int) -> Any:
    """Limb ``index`` of an interleaved value -- stride ``limbs``, last axis.

    Interleaved rather than planar: every step of an expansion uses one
    value's limbs together, so they belong adjacent. A four-channel pixel at
    two limbs is eight in the last dimension read with stride two, which is
    why RGBA keeps working -- the channels are still there, just striding.
    """

    if int(limbs) <= 1:
        return value
    return value[..., int(index)::int(limbs)]


def interleave(parts: Sequence) -> Any:
    """``k`` parts of shape ``(..., C)`` into one ``(..., C*k)``."""

    from .abstraction import AbstractTensor

    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    stacked = AbstractTensor.stack(parts, dim=-1)
    shape = list(stacked.shape)
    return stacked.reshape(*shape[:-2], int(shape[-2]) * int(shape[-1]))


def widen(value: Any, limbs: int) -> Any:
    """Promote to ``limbs`` limbs: the value, then zeros beside it."""

    limbs = int(limbs)
    if limbs <= 1:
        return value
    zero = plain(value, "mul", 0.0)
    wide = interleave([value] + [zero] * (limbs - 1))
    wide.limbs = limbs
    return wide


def narrow(value: Any, limbs: int) -> Any:
    """Collapse the limbs back to one channel per value."""

    limbs = int(limbs)
    if limbs <= 1:
        return value
    total = limb(value, 0, limbs)
    for index in range(1, limbs):
        total = plain(total, "add", limb(value, index, limbs))
    total.limbs = 1
    return total


# --------------------------------------------------------------------------
# error-free transformations


def plain(left: Any, op: str, right: Any) -> Any:
    """One operator at a SINGLE limb -- the calculator's primitive layer.

    The transformations below are the IMPLEMENTATION of extended precision, so
    they cannot themselves be extended. They operate on limb slices, which are
    ordinary tensors, and dispatch only diverts for a ``Precision`` -- so this
    is a plain operator call and cannot re-enter. Spelling it out says the
    arithmetic here is deliberately primitive rather than incidentally so.
    """

    from .abstraction import AbstractTensor

    return AbstractTensor._apply_operator(left, op, left, right)


def two_sum(a, b):
    """Knuth: ``a + b == s + e`` exactly, for any a and b."""

    s = plain(a, "add", b)
    shifted = plain(s, "sub", a)
    return s, plain(plain(a, "sub", plain(s, "sub", shifted)), "add",
                    plain(b, "sub", shifted))


def _split(a):
    """Dekker: halve a significand into non-overlapping pieces."""

    c = plain(a, "mul", _SPLIT)
    high = plain(c, "sub", plain(c, "sub", a))
    return high, plain(a, "sub", high)


def two_product(a, b):
    """Dekker: ``a * b == p + e`` exactly.

    The splitting form, because it needs no operation the base dtype lacks.
    A backend with a fused multiply-add can do this in two instructions; that
    substitution is the compiler's job.
    """

    p = plain(a, "mul", b)
    ah, al = _split(a)
    bh, bl = _split(b)
    error = plain(plain(ah, "mul", bh), "sub", p)
    error = plain(error, "add", plain(ah, "mul", bl))
    error = plain(error, "add", plain(al, "mul", bh))
    return p, plain(error, "add", plain(al, "mul", bl))


# --------------------------------------------------------------------------
# expansions


def renormalise(terms: Sequence, limbs: int) -> list:
    """Reduce a pile of terms to ``limbs`` non-overlapping ones.

    Sweeping ``two_sum`` along the sequence pushes each rounding error one
    place down while leaving the TOTAL untouched, so repeating the sweep sorts
    magnitude into place without a single branch -- which is what makes this
    usable on a tensor, where the classic zero-skipping compress cannot go.

    The tail below ``limbs`` is folded into the last kept limb rather than
    dropped, so the result is the closest representable value rather than a
    truncation.
    """

    working = list(terms)
    if not working:
        return []

    # Distillation, branch-free. A FORWARD sweep is the wrong primitive: it
    # only ever lets a term see its neighbour, so m terms need m sweeps and
    # the cost goes quadratic. A BACKWARD accumulation lets the head see every
    # term in one pass, and its tail holds the exact remainder -- so repeating
    # it peels off one correctly-rounded limb at a time, O(m) per limb.
    kept = []
    rest = working
    for _ in range(limbs):
        if not rest:
            break
        carry = rest[-1]
        tail = [None] * (len(rest) - 1)
        for index in range(len(rest) - 2, -1, -1):
            carry, tail[index] = two_sum(rest[index], carry)
        kept.append(carry)
        rest = tail
    while len(kept) < limbs:
        kept.append(plain(kept[-1], "mul", 0.0))
    # Whatever is left lies below the requested precision; folding it into the
    # last limb keeps the result the nearest representable value.
    for leftover in rest:
        kept[-1] = plain(kept[-1], "add", leftover)
    return kept


def _pick(mask, when_true, when_false):
    """A real select per limb, at the wider operand's width.

    The masked-arithmetic ``_select`` multiplies the dropped side by zero,
    and inf * 0 is nan. Module level, not nested in ``Precision.atan``: a
    nested helper is a closure over ``self``, and the compiler ingesting
    ``Precision.atan`` refused it (transported free name 'self' had no
    capture row, asin w2, 2026-11-28).
    """

    from .abstraction import AbstractTensor

    width = max(int(when_true.limbs), int(when_false.limbs))
    return Precision([
        AbstractTensor.where(mask, left, right)
        for left, right in zip(when_true.terms(width), when_false.terms(width))
    ], width)


def rounded_sum(terms: Sequence, naive: Any) -> Any:
    """The correctly rounded double of an expansion of 3+ terms.

    ``naive`` is the left-to-right sum, which rounds twice: ``l0 + l1`` can
    be an exact tie that rounds to even before ``l2`` could break it
    (cosh(2**-26) = 1 + 2**-53 + 2**-108.6 collapsed to 1.0; 2026-11-28).
    Distilled to ``(d0, d1, d2)`` and ``(s, e) = two_sum(d0, d1)``, ``s`` is
    the nearest double unless ``s + e`` is exactly a midpoint (``e != 0``
    and ``fl(s + 2e)`` lies exactly ``2e`` away) and ``d2`` points the same
    way as ``e``; then that neighbour is. Non-finite sums stay ``naive``.
    The compiled twin is ``WideExpansionEmitter.rounded_sum_parts``.
    """

    from .abstraction import AbstractTensor

    d0, d1, d2 = renormalise(list(terms), 3)
    s, e = two_sum(d0, d1)
    twice = plain(e, "add", e)
    neighbour = plain(s, "add", twice)
    midpoint = plain(neighbour, "sub", s) == twice
    same_sign = ((e > 0.0) & (d2 > 0.0)) | ((e < 0.0) & (d2 < 0.0))
    finite = plain(naive, "sub", naive) == 0.0
    push = finite & midpoint & same_sign
    return AbstractTensor.where(push, neighbour, AbstractTensor.where(finite, s, naive))


def add_expansions(left: Sequence, right: Sequence, limbs: int) -> list:
    """Exact sum of two expansions, renormalised to ``limbs``."""

    return renormalise(list(left) + list(right), limbs)


def negate(terms: Sequence) -> list:
    return [plain(term, "mul", -1.0) for term in terms]


def multiply_expansions(left: Sequence, right: Sequence, limbs: int) -> list:
    """Every limb against every limb, exactly, then renormalised.

    Each partial product contributes BOTH halves of its error-free form, so no
    information is lost before the renormalisation decides what fits.
    """

    pieces = []
    for a in left:
        for b in right:
            high, low = two_product(a, b)
            pieces.append(high)
            pieces.append(low)
    return renormalise(pieces, limbs)


def _lead(terms: Sequence):
    """An approximation of an expansion's value from its top limbs.

    Two are enough: the distillation guarantees the rest are below the second
    limb's rounding, so this is accurate to about a limb -- which is exactly
    what a long-division digit needs.
    """

    if len(terms) == 1:
        return terms[0]
    return plain(terms[0], "add", terms[1])


def divide_expansions(left: Sequence, right: Sequence, limbs: int) -> list:
    """Long division: take a leading quotient digit, subtract, repeat.

    Each pass gains one limb of the quotient, so ``limbs + 1`` passes give the
    requested precision with one to spare for the final renormalisation.
    """

    remainder = list(left)
    quotient = []
    for _ in range(limbs + 1):
        # The estimate must read the top TWO limbs, not just the first. The
        # branch-free distillation cannot skip zeros the way the classic
        # compress does, so an exact cancellation leaves a zero in the leading
        # slot with the real value one place down. Reading only slot zero then
        # yields a zero quotient digit and the pass is wasted -- which is why
        # division gained a limb only every other width.
        digit = plain(_lead(remainder), "truediv", _lead(right))
        quotient.append(digit)
        product = multiply_expansions([digit], right, limbs + 2)
        remainder = add_expansions(remainder, negate(product), limbs + 2)
    return renormalise(quotient, limbs)


# --------------------------------------------------------------------------
# carrying limbs on a tensor



def _flatten(nested):
    """Every leaf of a nested list, in order."""

    if isinstance(nested, list):
        for item in nested:
            yield from _flatten(item)
    else:
        yield nested


def limbs_of(value: Any, width: int, like: Any) -> list:
    """An operand as ``width`` ordinary tensors, one per limb.

    A tensor operand is assumed ALREADY widened -- the promotion happens once
    at the boundary and the width travels with the value after that, so an
    operator does not re-promote and cannot double-count. A scalar has no
    channels to stride, so it becomes its own leading limb and zeros.

    What comes back are ordinary tensors with nothing attached, which is why
    the arithmetic below cannot re-enter this: each one asks its operators for
    the default single limb.
    """

    if hasattr(value, "shape"):
        # A tensor says how wide it already is. Slicing a plain tensor at
        # stride ``width`` would hand back an EMPTY limb for every channel
        # past the first, which is the shape error that makes this the one
        # thing a tensor cannot be left to guess about itself.
        held = int(getattr(value, "limbs", 1) or 1)
        if held < width:
            value = widen(narrow(value, held) if held > 1 else value, width)
        return [limb(value, index, width) for index in range(width)]
    seed = limb(like, 0, width)
    zero = plain(seed, "mul", 0.0)
    return ([plain(zero, "add", value)]
            + [zero for _ in range(width - 1)])


def to_float_list(value: Any, limbs: int) -> list:
    """Every limb as plain Python floats, for handing to exact arithmetic."""

    return [limb(value, index, limbs).tolist() for index in range(int(limbs))]


# --------------------------------------------------------------------------
# the dispatch shim


_DIRECT = {"add", "iadd", "sub", "isub", "mul", "imul", "truediv", "itruediv"}
_REVERSED = {"radd", "rsub", "rmul", "rtruediv"}
_HANDLED = _DIRECT | _REVERSED | {"neg"}


def apply(op: str, left: Any, right: Any, *, limbs: int = 1,
          accumulator: Any = None, accumulate_output: bool = False):
    """The limb work, driven by ARGUMENTS, returning an ordinary tensor.

    ``limbs`` is what the caller will ACCEPT, which is not what the operands
    carry. Two 2-limb values have a 4-limb exact product, and down a chain
    that grows without bound, so renormalising to ``limbs`` IS the precision
    choice: the operands say what is available, this says what is kept.

    It is a parameter rather than ambient state because ambient state does not
    survive compilation -- whatever sets it is a store nothing in the program
    reads, so it is deleted as dead and every operator lowers single-limb while
    appearing to have honoured the request.

    The result is a TENSOR, not a pair or a wrapper. Limbs live in the last
    dimension at stride ``limbs``, so widening is a shape change and every
    return type stays what it was. That is what lets this sit in the operator
    dispatch at all.

    ``accumulator`` takes the exact intermediate instead of it being
    renormalised away, so a chain pays the truncation once at the end rather
    than at every step; ``accumulate_output`` hands the accumulator back so
    the caller can keep chaining exactly.
    """

    if op not in _HANDLED:
        return None
    width = int(limbs or 1)
    if width <= 1 and accumulator is None:
        return None
    if width > SENSIBLE_LIMIT:
        raise ValueError(
            f"{width} limbs asked of an expansion; past about {SENSIBLE_LIMIT} "
            f"this representation is the wrong one -- carry an integer "
            f"significand in fixed point instead"
        )
    like = left if hasattr(left, "shape") else right
    if not hasattr(like, "shape"):
        return None

    if op == "neg":
        pieces = negate(limbs_of(left, width, like))
    else:
        first = limbs_of(left, width, like)
        second = limbs_of(right, width, like)
        if op in _REVERSED:
            first, second = second, first
        base = op[1:] if op in _REVERSED else op.lstrip("i")
        if base == "add":
            pieces = add_expansions(first, second, width)
        elif base == "sub":
            pieces = add_expansions(first, negate(second), width)
        elif base == "mul":
            pieces = multiply_expansions(first, second, width)
        else:
            pieces = divide_expansions(first, second, width)

    if accumulator is not None:
        for piece in pieces:
            accumulator.absorb(piece)
        if accumulate_output:
            return accumulator
        pieces = accumulator.to_expansion(width)
    result = interleave(pieces)
    result.limbs = width
    return result




def constant(like: Any, parts: Sequence, limbs: int) -> Any:
    """A constant whose limbs the caller derived, laid out as channels."""

    from .abstraction import AbstractTensor

    # ``like`` is ONE channel wide already -- a caller hands a limb slice, not
    # an interleaved value -- so slicing here would halve it again.
    seed = plain(like, "mul", 0.0)
    return interleave([plain(seed, "add", part) for part in parts[:limbs]])


# --------------------------------------------------------------------------
# The type that owns the width


class Precision:
    """An AbstractTensor plus the limb channels that give it its width.

    WHY THIS IS A TYPE and not a flag on every tensor. The limbs live in extra
    channels, and a general tensor operation cannot be taught to see past
    channels it does not know about. Measured on a two-limb value: ``mean``
    returned half of it, because it divided by the widened element count.
    ``sum``, ``max``, ``abs`` and ``reshape`` happened to be right, which is
    worse -- it means the failures are scattered and silent rather than
    systematic and loud.

    So the width is owned by a type that also owns the operators that
    understand it. A `Precision` supports the basic unary and binary
    arithmetic and nothing else; anything outside that either collapses at the
    boundary or raises. Being unsupported is a fine answer, being quietly
    halved is not.

    Anything that wants enduring precision therefore does two things: make the
    operands `Precision`, and stay within the basic operators. That is the
    whole contract.
    """

    #: How two widths combine. KEEP-WIDEST: an operation touching a 3-limb
    #: operand yields 3 limbs, so precision is never silently discarded by
    #: meeting a narrower value. The alternative rules -- take the narrower,
    #: or track significant digits -- are policies this deliberately does not
    #: choose for the caller, because dropping precision is the kind of thing
    #: that should be asked for rather than inherited.
    COMBINE = "widest"

    __slots__ = ("_stack", "limbs")

    @classmethod
    def __class_getitem__(cls, width):
        """Make authored ``Precision[n]`` annotations valid Python objects."""

        import types

        return types.GenericAlias(cls, width)

    def __init__(self, value: Any, limbs: int):
        # PLANAR STORAGE. The limbs are held as one contiguous tensor per
        # limb, not as channels strided through a single payload.
        #
        # Interleaving was never chosen on its merits: the compiler's own
        # arithmetic has always been one SSA value per limb, and the only
        # thing that needed a single object was an ARRAY, which a planar
        # stack provides just as well. What interleaving cost was paid on
        # every access -- a limb was a strided view, so every operation on
        # it read memory with a gap -- and measured on the eager path,
        # planar limbs run about 1.35x faster at every size from a
        # thousand elements to a million.
        #
        # It also stops the shape from lying. An interleaved payload is a
        # perfectly ordinary tensor of n*limbs elements, so an operation
        # that does not know about limbs computes confidently on the wrong
        # count -- which is exactly how ``mean`` came to return half of a
        # two-limb value. A planar stack keeps every limb the shape the
        # caller declared.
        #
        # A sequence is taken as the terms themselves; a tensor is taken
        # as an interleaved payload and split once, so every existing
        # caller and every stored artifact keeps working unchanged.
        from .abstraction import AbstractTensor

        self.limbs = int(limbs)
        if isinstance(value, (list, tuple)):
            parts = list(value)
        else:
            parts = [
                limb(value, index, self.limbs) for index in range(self.limbs)
            ]
        if any(
            _complex_dtype(part) or isinstance(part, complex)
            for part in parts
        ):
            raise TypeError(
                "Precision limbs must be real IEEE tensors; native complex "
                "multiplication is compound and cannot be used as an "
                "error-free limb operation. Use ComplexPrecision so real "
                "and imaginary coefficients are widened independently."
            )
        # The limbs are a LEADING AXIS, not a tuple and not channels.
        #
        # A tuple is planar but it is not a tensor, so the value has no
        # shape of its own and nothing can reason about it without
        # unpacking first. Channels were worse: they made shape[-1] a lie,
        # so every operation that did not know about limbs computed
        # confidently on limbs*n elements. A leading axis is the only
        # arrangement where the width is an ordinary dimension -- shape[0]
        # is the limb count, shape[1:] is exactly what the caller declared
        # -- so widening a program does not disturb a single shape
        # assumption below it, and the trailing axes keep meaning what
        # they always meant.
        self._stack = AbstractTensor.stack(
            [AbstractTensor.get_tensor(part) for part in parts], dim=0,
        )

    # -- crossing the boundary --------------------------------------------

    @classmethod
    def constant(cls, like: "Precision", parts: Sequence) -> "Precision":
        """A constant the caller derived to more digits than a double holds.

        The whole point of a wide chain is defeated if the values entering it
        are single doubles. An exact coefficient is not representable -- the
        sine core's second term is -1/6, whose remainder is -9.25e-18 -- so
        adding ``float(-1/6)`` at every Horner step reintroduces exactly the
        error the width was bought to avoid.
        """

        seed = like.term(0)
        return cls(
            [plain(plain(seed, "mul", 0.0), "add", part)
             for part in list(parts)[:like.limbs]],
            like.limbs,
        )

    @classmethod
    def of(cls, value: Any, limbs: int = 2) -> "Precision":
        """Promote an ordinary tensor. This is where width is decided."""

        width = max(int(limbs), 1)
        if _complex_dtype(value) or isinstance(value, complex):
            raise TypeError(
                "Precision.of() accepts real coefficients only. Use "
                "ComplexPrecision.of() to widen real and imaginary "
                "coefficients independently."
            )
        zero = plain(value, "mul", 0.0)
        return cls([value] + [zero] * (width - 1), width)

    def collapse(self) -> Any:
        """Back to an ordinary tensor, paying the rounding once."""

        total = self.term(0)
        for index in range(1, self.limbs):
            total = plain(total, "add", self.term(index))
        if self.limbs < 3:
            return total
        return rounded_sum([self.term(i) for i in range(self.limbs)], total)

    @property
    def value(self) -> Any:
        """The ordinary tensor this denotes -- COLLAPSED, never the wide one.

        Reaching for ``.value`` is what a caller naturally does, so it gives
        back something that is safe to hand anywhere: a plain tensor of the
        expected shape, rounded once. The interleaved form stays internal,
        because passing THAT to a general operation is the failure being
        contained -- it sees channels it cannot know are limbs, and divides by
        the wrong count.

        Losing the extra digits here is the point. It happens at a named
        boundary, in one place, rather than silently in whichever operation
        happened not to understand the layout.
        """

        return self.collapse()

    # -- layout: a boundary fact, declared per destination ---------------
    #
    # There is no universally best arrangement of limbs in a buffer, and
    # the measurements say so plainly. A compiled per-element kernel wants
    # ELEMENT-MAJOR ("interleaved"): element i's limbs land on one cache
    # line, and on the CPU lanes that measured 1.2x to 1.7x faster than
    # the alternative. A GPU wants LIMB-MAJOR ("blocked"): adjacent
    # invocations then read adjacent addresses instead of addresses a
    # stride apart, which is what coalescing rewards. The eager surface
    # wants neither, because it holds its limbs planar and never packs
    # them at all.
    #
    # So the layout is not a property of the value. It is a property of
    # the DESTINATION, chosen where the value crosses into one, and the
    # only thing this type owes is an exact conversion in both directions.

    def interleaved(self):
        """Element-major: element i, limb k at flat index ``i * limbs + k``.

        What every compiled kernel in this tree addresses today, and what
        the artifacts and feeds already on disk contain.
        """

        # The limb axis moved to the END, then flattened. Both layouts
        # are the SAME STACK in two axis orders, which is the whole
        # argument for holding the limbs as a dimension rather than as a
        # tuple of arrays: a destination is handed the memory it wants by
        # permuting an axis and flattening, never by packing element by
        # element.
        stack = self._stack
        order = tuple(range(1, len(tuple(stack.shape)))) + (0,)
        return stack.transpose(*order).reshape(-1)

    def blocked(self):
        """Limb-major: element i, limb k at flat index ``k * count + i``.

        Each limb contiguous. Offered because a dispatch-parallel
        destination reads it better, not because anything here prefers it.
        """

        # Already the stack's own axis order: limb zero's elements, then
        # limb one's, and so on. Flattening is the whole conversion.
        return self._stack.reshape(-1)

    @classmethod
    def from_interleaved(cls, value, limbs: int) -> "Precision":
        """Adopt an element-major buffer without copying its meaning."""

        return cls(value, int(limbs))

    @classmethod
    def from_blocked(cls, value, limbs: int) -> "Precision":
        """Adopt a limb-major buffer, splitting it back into terms."""

        from .abstraction import AbstractTensor

        flat = AbstractTensor.get_tensor(value).reshape(-1)
        width = max(int(limbs), 1)
        count = int(flat.shape[0]) // width
        return cls(
            [flat[position * count:(position + 1) * count]
             for position in range(width)],
            width,
        )

    @property
    def shape(self):
        """The shape the CALLER declared: the stack without its limb axis.

        This is the whole point of holding the limbs as a leading axis. A
        two-limb field of a hundred elements reports a hundred, not two
        hundred and not a tuple of two arrays, so every shape assumption
        written against the narrow program still holds when it is widened.
        """

        return tuple(self._stack.shape)[1:]

    @property
    def stacked(self):
        """The payload: limbs on axis zero, the declared shape after it."""

        return self._stack

    @property
    def _value(self):
        """The interleaved payload, built on demand.

        Kept because the compiled ABI is interleaved -- a per-element
        kernel wants one element's limbs adjacent -- and because artifacts
        and feeds already on disk are written that way. It is a boundary
        format now, not the storage: nothing inside this type reads it.
        """

        return interleave(self.terms())

    def to_float_lists(self) -> list:
        return [self._stack[index].tolist() for index in range(self.limbs)]

    # -- the representation ------------------------------------------------

    def term(self, index: int) -> Any:
        from .abstraction import AbstractTensor

        # Indexing a zero-dimensional eager backend stack may unwrap the limb
        # to a NumPy scalar.  Re-enter through the tensor boundary so scalar
        # equation parameters retain operator dispatch just like vector limbs.
        return AbstractTensor.get_tensor(self._stack[int(index)])

    def __getitem__(self, key) -> "Precision":
        """Select elements, every limb with the same key.

        The limbs are ordinary tensors of the declared shape, so indexing
        each one alike selects whole expansions: no limb of an element is
        separated from the others.
        """

        return Precision([term[key] for term in self.terms()], self.limbs)

    def terms(self, width: int | None = None) -> list:
        width = self.limbs if width is None else int(width)
        if width == self.limbs:
            return [self.term(index) for index in range(self.limbs)]
        if width < self.limbs:
            return [self.term(index) for index in range(width)]
        held = [self.term(index) for index in range(self.limbs)]
        zero = plain(held[0], "mul", 0.0)
        return held + [zero] * (width - self.limbs)

    def __repr__(self) -> str:
        return f"Precision(limbs={self.limbs})"

    def __getattr__(self, name):
        """Refuse every tensor method this type has not endorsed.

        The interleaved value is deliberately not reachable. Handing it to a
        general tensor operation is the whole failure being contained -- that
        operation sees channels it does not know are limbs, and ``mean``
        divides by the wrong count while ``sum`` happens to survive. A caller
        that wants ordinary tensor work should ``collapse()`` first and mean
        it.
        """

        raise AttributeError(
            f"Precision does not endorse {name!r}. Use the basic arithmetic "
            f"operators, or collapse() for an ordinary tensor -- reaching "
            f"past this hands limb channels to something that cannot see them."
        )

    # -- arithmetic --------------------------------------------------------

    @staticmethod
    def width_of(operand: Any) -> int:
        return operand.limbs if isinstance(operand, Precision) else 1

    @classmethod
    def dispatch(cls, op: str, left: Any, right: Any, *, limbs: int = 1,
                 accumulator: Any = None,
                 accumulate_output: bool = False) -> "Precision":
        """One operator at a stated width, on operands of any width."""

        if op not in _HANDLED:
            raise TypeError(
                f"Precision supports the basic arithmetic operators; {op!r} "
                f"is not one of them. Collapse first if that is what you mean "
                f"-- a wide value put through an operation that cannot see "
                f"its limbs comes back wrong rather than refused."
            )
        width = max(int(limbs or 1), cls.width_of(left), cls.width_of(right))
        # ``term(0)`` is ONE channel -- element-shaped, not interleaved --
        # so it must never be handed to ``limbs_of``, whose scalar branch
        # slices its template again and halves it (measured: a three-element
        # value against a scalar broadcast (3,) into (2,); a two-element one
        # broadcast by coincidence, which is why the defect survived its own
        # test). The scalar expansion is built here from the element-shaped
        # template directly: the leading limb carries the value, the rest
        # are exact zeros. ``limbs_of`` keeps its interleaved contract for
        # the callers that honour it.
        template = (left.term(0) if isinstance(left, Precision)
                    else right.term(0) if isinstance(right, Precision)
                    else (left if hasattr(left, "shape") else right))
        template_zero = plain(template, "mul", 0.0)

        def operand(value):
            if isinstance(value, Precision):
                return value.terms(width)
            if hasattr(value, "shape"):
                # A plain tensor meeting a Precision value is one leading
                # limb plus exact zero tails.  It is not an already-packed
                # interleaved buffer; treating it as one broke scalar factors
                # such as the binade scale used by real powers.
                value_zero = plain(value, "mul", 0.0)
                return [value] + [value_zero for _index in range(width - 1)]
            return ([plain(template_zero, "add", value)]
                    + [template_zero for _index in range(width - 1)])

        if op == "neg":
            pieces = negate(operand(left))
        else:
            first, second = operand(left), operand(right)
            if op in _REVERSED:
                first, second = second, first
            base = op[1:] if op in _REVERSED else op.lstrip("i")
            if base == "add":
                pieces = add_expansions(first, second, width)
            elif base == "sub":
                pieces = add_expansions(first, negate(second), width)
            elif base == "mul":
                pieces = multiply_expansions(first, second, width)
            else:
                pieces = divide_expansions(first, second, width)
        if accumulator is not None:
            for piece in pieces:
                accumulator.absorb(piece)
            if accumulate_output:
                return accumulator
            pieces = accumulator.to_expansion(width)
        # The class owns a planar leading limb axis.  Passing the terms
        # directly also preserves zero-dimensional scalar tensors; routing a
        # scalar through the legacy channel interleaver has no channel axis to
        # flatten and used to make scalar AOT parameters fail here.
        return cls(pieces, width)

    def __add__(self, other): return _composed_binary("add", self, other)
    def __radd__(self, other): return _composed_binary("add", other, self)
    def __sub__(self, other): return _composed_binary("sub", self, other)
    def __rsub__(self, other): return _composed_binary("sub", other, self)
    def __mul__(self, other): return _composed_binary("mul", self, other)
    def __rmul__(self, other): return _composed_binary("mul", other, self)
    def __truediv__(self, other): return _composed_binary("truediv", self, other)
    def __rtruediv__(self, other): return _composed_binary("truediv", other, self)
    def __neg__(self) -> "Precision": return Precision.dispatch("neg", self, None)

    # -- the rest of the basic surface, limb-correct ---------------------
    #
    # Everything below is built from the operators above and from ordinary
    # tensor methods applied to individual LIMBS, which are ordinary
    # tensors. What is never done is hand the interleaved payload to a
    # tensor operation that does not know about limbs: that reads the
    # channels as data and answers confidently from a fraction of the
    # value, which is the failure this whole type exists to prevent.

    def element_count(self) -> int:
        """How many VALUES this holds, never how many limbs."""

        from .abstraction import AbstractTensor

        return int(
            AbstractTensor.get_tensor(self.term(0)).reshape(-1).shape[0]
        )

    def _map_limbs(self, function) -> "Precision":
        """Apply an EXACT per-limb map: one that cannot round.

        Multiplying every limb by the same sign is exact and distributes
        over the expansion. Nothing that ROUNDS may use this -- rounding a
        limb alone loses its relationship to the ones below it, which is
        the entire content of the representation.
        """

        return Precision(
            [function(term) for term in self.terms()], self.limbs
        )

    def _slice_limbs(self, start: int, stop: int) -> "Precision":
        """Elements ``[start:stop]``, with each one's limbs kept together."""

        return Precision(
            [term.reshape(-1)[start:stop] for term in self.terms()],
            self.limbs,
        )

    def sign(self):
        """The sign of the whole expansion, as an ordinary tensor.

        The leading limb decides: a distilled expansion keeps every tail
        below an ulp of the head, so no tail can outvote it.
        """

        return self.term(0).sign()

    # -- ordering -----------------------------------------------------------
    # The whole expansion is compared, by the sign of the difference: the
    # difference is itself an expansion, and its leading limb decides its
    # sign (``sign`` above), so the answer is exact where comparing collapsed
    # heads would tie or invert two values within an ulp. The result is an
    # ordinary boolean tensor: a comparison yields no width.

    def _difference_head(self, other: Any):
        return (self - other).term(0)

    def __lt__(self, other): return self._difference_head(other) < 0.0
    def __le__(self, other): return self._difference_head(other) <= 0.0
    def __gt__(self, other): return self._difference_head(other) > 0.0
    def __ge__(self, other): return self._difference_head(other) >= 0.0
    def __eq__(self, other): return self._difference_head(other) == 0.0
    def __ne__(self, other): return self._difference_head(other) != 0.0
    __hash__ = None

    def __abs__(self) -> "Precision":
        """Magnitude, by negating the WHOLE expansion where it is negative.

        Taking the absolute value of each limb separately is a different
        number: ``|a| + |b|`` is not ``|a + b|`` when the tail opposes the
        head, which for a distilled expansion is the usual case.
        """

        sign = self.sign()
        return self._map_limbs(lambda term: term * sign)

    def _select(self, other: Any, take_self: Any) -> "Precision":
        """Elementwise choice between two values, each kept WHOLE.

        ``take_self`` is a 0/1 mask.  A limb times 0 or 1 is exact, and the
        sum of two limbs of which exactly one is zero is exact, so the chosen
        expansion arrives untouched -- no limb is ever rounded on its own.
        """

        width = max(self.limbs, Precision.width_of(other))
        mine = self.terms(width)
        if isinstance(other, Precision):
            theirs = other.terms(width)
        else:
            head = self.term(0) * 0.0 + other
            theirs = [head] + [head * 0.0 for _index in range(width - 1)]
        keep = take_self * 1.0
        drop = 1.0 - keep
        return Precision(
            [a * keep + b * drop for a, b in zip(mine, theirs)], width,
        )

    def maximum(self, other: Any) -> "Precision":
        """Elementwise larger value, selecting the WHOLE expansion.

        The comparison is made on the difference's leading limb, which for
        a distilled expansion carries the sign of the whole difference.
        """

        return self._select(other, (self - other).term(0) >= 0.0)

    def minimum(self, other: Any) -> "Precision":
        """Elementwise smaller value, selecting the WHOLE expansion."""

        return self._select(other, (self - other).term(0) <= 0.0)

    def floor(self):
        """The integer part, as an ordinary tensor.

        Deliberately not a ``Precision``: an integer needs no limbs, and
        returning one would invite a caller to carry a tail that is
        exactly zero. The collapsed sum decides and the residual the
        collapse discarded corrects it -- a value whose head sits just
        above an integer while its tail pulls it below belongs to the
        lower one, and the head alone cannot see that.
        """

        candidate = self.collapse().floor()
        residual = (self - candidate).collapse()
        return candidate - (residual < 0.0) * 1.0

    def sqrt(self) -> "Precision":
        """Newton's iteration, which is a fixed point of the answer.

        Needs only multiply, add and divide, so it is exactly as wide as
        the expansion it runs on -- no core, no interval, no table. The
        double seed carries about sixteen digits and every step doubles
        them, so the count is read from the width rather than fixed, plus
        one for the seed's own last bit.
        """

        import math

        seed = Precision.of(self.collapse().sqrt(), self.limbs)
        steps = max(1, int(math.ceil(math.log2(max(self.limbs, 1))))) + 1
        root = seed
        for _step in range(steps):
            root = (root + self / root) * 0.5
        return root

    def __pow__(self, exponent) -> "Precision":
        """Integer powers exactly; real powers through wide log and exp.

        The real route is ``exp(exponent * log(self))``.  Both transcendental
        operations range-reduce into their proved limb-aware cores, so this is
        not a binary64 answer widened after the fact.  A real exponent requires
        a strictly positive base; negative-base integer powers keep using the
        exact repeated-squaring path.
        """

        if isinstance(exponent, float) and exponent.is_integer():
            exponent = int(exponent)
        if not isinstance(exponent, int):
            return (exponent * self.log()).exp()
        one = Precision.of(self.collapse() * 0.0 + 1.0, self.limbs)
        if exponent == 0:
            return one
        if exponent < 0:
            return one / (self ** -exponent)
        result, base, remaining = None, self, exponent
        while remaining:
            if remaining & 1:
                result = base if result is None else result * base
            remaining >>= 1
            if remaining:
                base = base * base
        return result

    def __rpow__(self, base) -> "Precision":
        """A scalar/tensor base raised to this wide real exponent."""

        return Precision.of(base, self.limbs) ** self

    # -- transcendentals: the cores, at this width -----------------------
    #
    # These are not arithmetic and cannot be built from it, so they are
    # not implemented here: they are ROUTED to the materialised proof
    # cores, which are the same programs the compiler lowers and which
    # measure their own error against an exact oracle. The width travels
    # with the argument, so a wide value gets a wide Horner chain rather
    # than a double's worth of answer widened afterwards.
    #
    # A core is valid on ITS OWN INTERVAL and carries no range reduction,
    # so an argument outside that interval is refused by name rather than
    # pushed through a polynomial that approximates nothing there. That is
    # the same rule the compiled kernels follow -- their router falls back
    # to the eager surface beyond the radius -- and it is deliberate: a
    # silently extrapolated core returns a plausible number, which is the
    # one outcome this type exists to prevent. Reduction belongs to the
    # caller, or to the signal surface that owns turns and binades.

    def _core(self, name: str) -> "Precision":
        from .signal_symbolic import CORE_RADII, evaluate_proof

        radius = CORE_RADII.get(name)
        if radius is None:
            raise AttributeError(
                f"no proof core is registered for {name!r}"
            )
        magnitude = abs(self).collapse()
        try:
            worst = max(
                abs(float(each))
                for each in _flatten(magnitude.tolist())
            )
        except (TypeError, ValueError):
            worst = float("inf")
        if worst > float(radius):
            raise ValueError(
                f"{name}: argument reaches {worst!r}, outside the core's "
                f"proven interval +-{radius}. Reduce the range first -- a "
                "core evaluated beyond its interval approximates nothing "
                "and would return a plausible wrong answer at every limb"
            )
        return evaluate_proof(name, self, self.limbs)

    def _within(self, radius: float):
        """The 0/1 mask of elements the radius covers, and the argument a core
        may be shown everywhere: each element itself where covered, else 0
        (inside every core) -- selected BEFORE the core, so the arm a caller
        does not take never reaches a core outside its interval."""
        inside = abs(self).collapse() <= float(radius)
        return inside, self._select(0.0, inside)

    def _quarter_turns(self):
        """``(r, q)``: ``self = r + k pi/2`` with ``|r| <= pi/4`` and ``q = k mod 4``.

        The quadrant ``k`` is chosen from the collapsed value (it supplies no
        digits), then ``k pi/2`` is subtracted at ONE MORE LIMB than the
        argument, so the digits a large ``k`` cancels are still there to
        subtract. ``k`` is corrected once from the reduced remainder, which
        is exact to well below the boundary's ulp.
        """

        from fractions import Fraction

        from .signal_symbolic import constant_limbs

        width = self.limbs + 1
        # Built at the extra width itself: ``Precision.constant`` keeps only
        # ``like.limbs`` parts, which left 2-limb sin(1e9) at 1.9e-24.
        seed = self.term(0) * 0.0
        half_pi = Precision(
            [seed + part for part in constant_limbs("pi", width, scale=Fraction(1, 2))], width)
        step = float(half_pi.collapse().reshape(-1).tolist()[0])
        turns = (self.collapse() / step).round()
        reduced = self - half_pi * turns
        correction = (reduced.collapse() / step).round()
        turns = turns + correction
        reduced = reduced - half_pi * correction
        # The extra limb held only the digits the subtraction cancels; the
        # remainder is back at the argument's own width, renormalised (tail
        # folded, nearest value) exactly as the native ``wide_circular``
        # renormalises its ``add_expansions(..., width)``. Left at width+1,
        # sin/cos/tan of a 2-limb value came back with 3 limbs.
        reduced = Precision(renormalise(reduced.terms(), self.limbs), self.limbs)
        quadrant = turns - (turns / 4.0).floor() * 4.0
        return reduced, quadrant

    def _circular(self, name: str) -> "Precision":
        reduced, quadrant = self._quarter_turns()
        sine, cosine = reduced._core("sin"), reduced._core("cos")
        # sin(r + q pi/2): sin, cos, -sin, -cos; cos(r + q pi/2): cos, -sin, -cos, sin.
        shift = 0.0 if name == "sin" else 1.0
        phase = quadrant + shift
        phase = phase - (phase / 4.0).floor() * 4.0
        odd = (phase == 1.0) | (phase == 3.0)
        negative = phase >= 2.0
        chosen = cosine._select(sine, odd)
        return (-chosen)._select(chosen, negative)

    def sin(self) -> "Precision":
        return self._circular("sin")

    def cos(self) -> "Precision":
        return self._circular("cos")

    def tan(self) -> "Precision":
        # tan has period pi: tan(r + k pi/2) is sin r / cos r for even k and
        # -cos r / sin r for odd k, |r| <= pi/4, so neither ratio cancels.
        reduced, quadrant = self._quarter_turns()
        sine, cosine = reduced._core("sin"), reduced._core("cos")
        even = (quadrant == 0.0) | (quadrant == 2.0)
        return sine._select(-cosine, even) / cosine._select(sine, even)

    def exp(self) -> "Precision":
        """Wide exponential with ln(2) range reduction.

        The collapsed value selects an integer binade only; it never supplies
        significant digits to the result.  The reduced remainder and final
        product remain at this value's limb width.
        """

        import math

        from .signal_symbolic import constant_limbs

        ln2 = Precision.constant(self, constant_limbs("ln2", self.limbs))
        binade = (self.collapse() / float(math.log(2.0))).round()
        remainder = self - ln2 * binade
        scale = 2.0 ** binade
        return remainder._core("exp") * scale

    def log(self) -> "Precision":
        """Natural logarithm for positive values, at the owned limb width.

        A binary64 logarithm chooses the binade but contributes no digits to
        the answer.  Two square roots move the mantissa into the proved
        ``log1p`` interval; the wide ln(2) reconstruction then restores scale.
        """

        import math

        from .signal_symbolic import constant_limbs

        collapsed = self.collapse()
        try:
            minimum = min(float(each) for each in _flatten(collapsed.tolist()))
        except (TypeError, ValueError):
            minimum = float("-inf")
        if minimum <= 0.0:
            raise ValueError("real Precision.log and real powers require a positive base")
        binade = (collapsed.log() / float(math.log(2.0))).floor()
        mantissa = self * (2.0 ** (-binade))
        reduced = mantissa.sqrt().sqrt()
        ln2 = Precision.constant(self, constant_limbs("ln2", self.limbs))
        # The two square roots put reduced - 1 inside log1p's proved interval
        # (2^(1/4) - 1 < 0.19 < 0.25), so the core is called directly: the
        # public log1p reduces through log, and both arms of its selection
        # are evaluated, so calling it here would recurse.
        return (reduced - 1.0)._core("log1p") * 4.0 + ln2 * binade

    # Past its core's radius each of these is spelled by an identity with no
    # cancellation THERE, the argument selected before the core (``_within``).

    def expm1(self) -> "Precision":
        from .signal_symbolic import CORE_RADII

        inside, core_argument = self._within(CORE_RADII["expm1"])
        # |x| > 0.35: e^x - 1 loses under two bits, and the add is exact.
        return core_argument._core("expm1")._select(self.exp() - 1.0, inside)

    def log1p(self) -> "Precision":
        from .signal_symbolic import CORE_RADII

        inside, core_argument = self._within(CORE_RADII["log1p"])
        # 1 + x is exact in an expansion, so log(1 + x) carries every digit.
        outside_argument = (self + 1.0)._select(2.0, ~inside)
        return core_argument._core("log1p")._select(outside_argument.log(), inside)

    def sinh(self) -> "Precision":
        from .signal_symbolic import CORE_RADII

        inside, core_argument = self._within(CORE_RADII["sinh"])
        grown = self._select(1.0 + CORE_RADII["sinh"], ~inside)
        # |x| > 1: e^-|x| < e^|x| / 2.7, so the difference cancels under 2 bits.
        return core_argument._core("sinh")._select((grown.exp() - (-grown).exp()) * 0.5, inside)

    def cosh(self) -> "Precision":
        from .signal_symbolic import CORE_RADII

        inside, core_argument = self._within(CORE_RADII["cosh"])
        grown = self._select(1.0 + CORE_RADII["cosh"], ~inside)
        return core_argument._core("cosh")._select((grown.exp() + (-grown).exp()) * 0.5, inside)

    def tanh(self) -> "Precision":
        from .signal_symbolic import CORE_RADII

        inside, core_argument = self._within(CORE_RADII["tanh"])
        grown = self._select(1.0 + CORE_RADII["tanh"], ~inside)
        # |x| > 0.5: 1 - 2 / (e^{2x} + 1), no cancellation past tanh(0.5) = 0.46.
        return core_argument._core("tanh")._select(1.0 - 2.0 / ((grown * 2.0).exp() + 1.0), inside)

    def atan(self) -> "Precision":
        # atan(x) = sign(x) atan|x|; past 1, pi/2 - atan(1/|x|); past
        # tan(pi/8), pi/4 + atan((b - 1)/(b + 1)), which lands in the core's
        # interval. Each argument is selected before the next step sees it.
        from fractions import Fraction

        from .signal_symbolic import CORE_RADII, constant_limbs

        magnitude = abs(self)
        big = magnitude.collapse() > 1.0
        inverse = 1.0 / magnitude._select(2.0, big)
        folded = inverse._select(magnitude, big)
        middle = folded.collapse() > float(CORE_RADII["atan"])
        shifted = (folded - 1.0) / (folded + 1.0)
        core = shifted._select(folded, middle)._core("atan")
        quarter_pi = Precision.constant(self, constant_limbs("pi", self.limbs, scale=Fraction(1, 4)))
        half_pi = Precision.constant(self, constant_limbs("pi", self.limbs, scale=Fraction(1, 2)))
        unfolded = (core + quarter_pi)._select(core, middle)
        result = (half_pi - unfolded)._select(unfolded, big)
        return (-result)._select(result, self.collapse() < 0.0)

    def sum(self) -> "Precision":
        """Add every element WITHOUT collapsing on the way.

        The reduction that made this type necessary. Summing a collapsed
        expansion rounds each element to one double before adding, so a
        two-limb field reports a one-limb total and the width bought
        nothing -- measured at eight parts in ten to the seventeenth on a
        three-element field, which is one whole double of the answer
        discarded.

        Done by PAIRWISE HALVING: fold the upper half onto the lower with
        one wide add and repeat. Every add is the exact expansion add, so
        the total is exact; there are log2(n) of them and each is
        vectorised, so it costs a handful of passes rather than one
        sequential step per element. An odd element is carried into the
        next round untouched rather than dropped or counted twice.
        """

        from .abstraction import AbstractTensor

        held = self
        count = held.element_count()
        while count > 1:
            half = count // 2
            folded = (
                held._slice_limbs(0, half)
                + held._slice_limbs(half, 2 * half)
            )
            if count % 2:
                tail = held._slice_limbs(count - 1, count)
                held = Precision(
                    interleave([
                        AbstractTensor.concat([left, right], dim=0)
                        for left, right in zip(folded.terms(), tail.terms())
                    ]),
                    held.limbs,
                )
                count = half + 1
            else:
                held = folded
                count = half
        return held

    def mean(self) -> "Precision":
        """The average, as wide as the values averaged.

        Divides by the ELEMENT count. Dividing by the widened count --
        elements times limbs -- is what returned half of a two-limb value
        in the measurement this class's docstring opens with, and it
        looked like an ordinary answer.
        """

        return self.sum() / float(max(self.element_count(), 1))


class ComplexPrecision:
    """A complex value with independent real precision expansions.

    This composes the complex algebra with the existing ``Precision``
    coefficient type. It deliberately does not store native complex limbs:
    Dekker/Knuth transforms prove one rounded real operation, while a native
    complex multiply has already rounded several real operations.
    """

    __slots__ = ("real", "imag", "limbs")

    @classmethod
    def __class_getitem__(cls, width):
        import types

        return types.GenericAlias(cls, width)

    def __init__(self, real: Any, imag: Any, limbs: int = 2):
        width = max(
            int(limbs), Precision.width_of(real), Precision.width_of(imag), 1
        )
        self.real = self._coefficient(real, width)
        self.imag = self._coefficient(imag, width, like=self.real)
        self.limbs = width

    @staticmethod
    def _coefficient(
        value: Any, width: int, like: Precision | None = None,
    ) -> Precision:
        if isinstance(value, Precision):
            return Precision(value.terms(width), width)
        if _complex_dtype(value) or isinstance(value, complex):
            raise TypeError(
                "ComplexPrecision components must be real; split a native "
                "complex tensor with ComplexPrecision.of()."
            )
        if like is not None and not hasattr(value, "shape"):
            value = like.term(0) * 0.0 + value
        return Precision.of(value, width)

    @classmethod
    def of(cls, value: Any, limbs: int = 2) -> "ComplexPrecision":
        """Promote a native complex tensor, component pair, or real value."""

        from .abstraction import AbstractTensor

        if isinstance(value, cls):
            width = max(int(limbs), value.limbs)
            return cls(value.real, value.imag, width)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return cls(value[0], value[1], limbs)
        if isinstance(value, complex):
            return cls(
                AbstractTensor.get_tensor(value.real),
                AbstractTensor.get_tensor(value.imag),
                limbs,
            )
        if _complex_dtype(value):
            tensor = (
                value if isinstance(value, AbstractTensor)
                else AbstractTensor.get_tensor(value)
            )
            return cls(
                AbstractTensor.real(tensor), AbstractTensor.imag(tensor), limbs,
            )
        tensor = (
            value if hasattr(value, "shape")
            else AbstractTensor.get_tensor(value)
        )
        return cls(tensor, tensor * 0.0, limbs)

    @property
    def shape(self):
        return self.real.shape

    def components(self) -> tuple[Precision, Precision]:
        """Compiler-facing planar pair: real expansion, imaginary expansion."""

        return self.real, self.imag

    def collapse_components(self):
        return self.real.collapse(), self.imag.collapse()

    def collapse(self):
        from .abstraction import AbstractTensor

        real, imag = self.collapse_components()
        return AbstractTensor.complex(real, imag)

    def conjugate(self) -> "ComplexPrecision":
        return type(self)(self.real, -self.imag, self.limbs)

    conj = conjugate

    def norm2(self) -> Precision:
        return self.real * self.real + self.imag * self.imag

    def __abs__(self) -> Precision:
        return self.norm2().sqrt()

    def _pair(self, other: Any) -> "ComplexPrecision":
        return type(self).of(other, self.limbs)

    def __add__(self, other):
        return _composed_binary("add", self, other)

    def __radd__(self, other) -> "ComplexPrecision":
        return _composed_binary("add", other, self)

    def __sub__(self, other):
        return _composed_binary("sub", self, other)

    def __rsub__(self, other) -> "ComplexPrecision":
        return _composed_binary("sub", other, self)

    def __neg__(self) -> "ComplexPrecision":
        return type(self)(-self.real, -self.imag, self.limbs)

    def __mul__(self, other):
        return _composed_binary("mul", self, other)

    def __rmul__(self, other) -> "ComplexPrecision":
        return _composed_binary("mul", other, self)

    def __truediv__(self, other):
        return _composed_binary("truediv", self, other)

    def __rtruediv__(self, other) -> "ComplexPrecision":
        return _composed_binary("truediv", other, self)

    def sum(self) -> "ComplexPrecision":
        return type(self)(self.real.sum(), self.imag.sum(), self.limbs)

    def mean(self) -> "ComplexPrecision":
        return type(self)(self.real.mean(), self.imag.mean(), self.limbs)

    def __repr__(self) -> str:
        return f"ComplexPrecision(limbs={self.limbs}, shape={self.shape!r})"


# --------------------------------------------------------------------------
# Structural rationals and canonical numerical composition


def _component_zero(like: Any):
    return like * 0


def _component_one(like: Any):
    return _component_zero(like) + 1


def _broadcast_shape(left: Any, right: Any) -> tuple[int, ...]:
    from .abstraction_methods.elementwise import _broadcast_result_shape

    return tuple(_broadcast_result_shape("rational", left.shape, right.shape))


#: A rational result whose denominator's leading limb leaves [2**-400, 2**400]
#: is rebalanced at once.  Its low limbs sit about 53 * (limbs - 1) bits below
#: the leading one, so inside this band every limb stays a normal float64;
#: outside it, products overflow or tails fall into subnormals and lose bits.
#: Measured: a 21-knot spline solve drove the rhs components to 2**-857 with
#: tails at 2**-1043, and the solved values lost everything past 1e-16.
_REBALANCE_BAND = 2.0 ** 400


def _rebalanced(numerator: Any, denominator: Any, *, band: float | None = None):
    """Scale numerator and denominator together by an exact power of two,
    element by element, so each denominator's leading limb sits in [1, 2).

    The quotient is unchanged exactly: both components are multiplied by the
    same power of two, and a power-of-two multiply is exact while normal.
    With ``band``, only elements whose denominator has left the band move.
    """

    from .abstraction import AbstractTensor
    from .power_scale import _log2_floor, _shift_raw

    head = denominator.term(0) if isinstance(denominator, Precision) else denominator
    if "float" not in str(getattr(head, "dtype", "") or "").lower():
        return numerator, denominator            # integer quotients stay integers
    magnitude = abs(head)
    shift = _log2_floor(magnitude)
    if band is not None:
        drifted = ((magnitude > band) + (magnitude < 1.0 / band)) > 0
        shift = AbstractTensor.where(drifted, shift, magnitude * 0.0)   # 2**0: exact no-op
    return _shift_raw(numerator, -shift), _shift_raw(denominator, -shift)


class _RationalBase:
    __slots__ = ("numerator", "denominator")

    @property
    def shape(self) -> tuple[int, ...]:
        return _broadcast_shape(self.numerator, self.denominator)

    def components(self):
        return self.numerator, self.denominator

    def _binary_same(self, other: "_RationalBase", operation: str):
        result = self._binary_components(other, operation)
        numerator, denominator = result.components()
        numerator, denominator = _rebalanced(
            numerator, denominator, band=_REBALANCE_BAND,
        )
        return type(result)(numerator, denominator)

    def _binary_components(self, other: "_RationalBase", operation: str):
        a, b = self.components()
        c, d = other.components()
        if operation in {"add", "sub"}:
            left = a * d
            right = b * c
            numerator = left - right if operation == "sub" else left + right
            denominator = b * d
        elif operation == "mul":
            numerator, denominator = a * c, b * d
        elif operation == "truediv":
            numerator, denominator = a * d, b * c
        else:
            raise TypeError(f"unsupported rational operation {operation!r}")
        return type(self)(numerator, denominator)

    def reciprocal(self):
        return type(self)(self.denominator, self.numerator)

    def quotient(self):
        return self.numerator / self.denominator

    def collapse(self):
        quotient = self.quotient()
        return quotient.collapse() if isinstance(quotient, Precision) else quotient

    def __add__(self, other): return _composed_binary("add", self, other)
    def __radd__(self, other): return _composed_binary("add", other, self)
    def __sub__(self, other): return _composed_binary("sub", self, other)
    def __rsub__(self, other): return _composed_binary("sub", other, self)
    def __mul__(self, other): return _composed_binary("mul", self, other)
    def __rmul__(self, other): return _composed_binary("mul", other, self)
    def __truediv__(self, other): return _composed_binary("truediv", self, other)
    def __rtruediv__(self, other): return _composed_binary("truediv", other, self)

    def __neg__(self):
        return type(self)(-self.numerator, self.denominator)

    # -- element structure -------------------------------------------------

    def __getitem__(self, key):
        """Select elements: the numerator and denominator with the same key,
        so each selected element keeps its whole quotient."""

        return type(self)(self.numerator[key], self.denominator[key])

    def __len__(self) -> int:
        return int(self.shape[0])

    # -- order ---------------------------------------------------------------

    def sign(self):
        """Elementwise sign as an ordinary tensor.

        Construction normalizes every denominator positive, so the quotient's
        sign is its numerator's -- exact, no division.
        """

        return self.numerator.sign()

    def __abs__(self):
        return type(self)(abs(self.numerator), self.denominator)

    def _order(self, other):
        return (self - other).sign()

    def __lt__(self, other): return self._order(other) < 0
    def __le__(self, other): return self._order(other) <= 0
    def __gt__(self, other): return self._order(other) > 0
    def __ge__(self, other): return self._order(other) >= 0

    # -- accumulation ----------------------------------------------------------

    def cumsum(self, dim: int = 0):
        """Running sum along the leading axis, each partial sum a quotient."""

        if int(dim) != 0:
            raise ValueError("rational cumsum runs along the leading axis only")
        count = len(self)
        running = self[0:1]
        pieces = [running]
        for index in range(1, count):
            running = running + self[index:index + 1]
            pieces.append(running)
        return concat(pieces, dim=0)

    # -- readout ---------------------------------------------------------------

    def limb_terms(self, limbs: int) -> list:
        """The quotient as ``limbs`` ordinary tensors whose sum is it.

        Division happens here, once, at the components' own width; the
        result is then renormalised to exactly ``limbs`` limbs (the tail is
        folded into the last limb, so the readout is the nearest
        ``limbs``-limb value, not a truncation).
        """

        numerator, denominator = _rebalanced(self.numerator, self.denominator)
        quotient = numerator / denominator
        if isinstance(quotient, Precision):
            terms = quotient.terms()
        else:
            terms = [quotient]
        return renormalise(terms, int(limbs))

    def __pow__(self, exponent: int):
        if not isinstance(exponent, int):
            raise TypeError("rational powers require an integer exponent")
        if exponent < 0:
            return self.reciprocal() ** -exponent
        result = type(self)(_component_one(self.numerator), _component_one(self.denominator))
        base, remaining = self, exponent
        while remaining:
            if remaining & 1:
                result = result * base
            remaining >>= 1
            if remaining:
                base = base * base
        return result


class Rational(_RationalBase):
    """A lazy real AbstractTensor quotient."""

    def __init__(self, numerator: Any, denominator: Any):
        from .abstraction import AbstractTensor

        if isinstance(numerator, Precision) or isinstance(denominator, Precision):
            raise TypeError("use RationalPrecision for Precision coefficients")
        numerator = (
            numerator if hasattr(numerator, "shape")
            else AbstractTensor.get_tensor(numerator)
        )
        denominator = (
            denominator if hasattr(denominator, "shape")
            else numerator * 0.0 + denominator
        )
        self.numerator = numerator
        self.denominator = denominator

    @classmethod
    def of(cls, value: Any, *, like: Any = None) -> "Rational":
        if isinstance(value, cls):
            return value
        value = _real_coefficient(value, like=like)
        return cls(value, _component_one(value))

    @classmethod
    def ratio(cls, numerator: Any, denominator: Any) -> "Rational":
        return cls(numerator, denominator)

    def __repr__(self) -> str:
        return f"Rational(shape={self.shape!r})"


class RationalPrecision(_RationalBase):
    """A lazy quotient whose two real coefficients are Precision values."""

    __slots__ = ("limbs",)

    def __init__(self, numerator: Any, denominator: Any, limbs: int = 2):
        width = max(
            int(limbs), Precision.width_of(numerator),
            Precision.width_of(denominator), 1,
        )
        numerator = _precision_coefficient(numerator, width)
        denominator = _precision_coefficient(denominator, width, like=numerator)
        self.numerator = numerator
        self.denominator = denominator
        self.limbs = width

    @classmethod
    def of(
        cls, value: Any, limbs: int = 2, *, like: Any = None,
    ) -> "RationalPrecision":
        if isinstance(value, cls):
            return cls(value.numerator, value.denominator, max(limbs, value.limbs))
        coefficient = _precision_coefficient(value, limbs, like=like)
        return cls(coefficient, _component_one(coefficient), limbs)

    @classmethod
    def ratio(
        cls, numerator: Any, denominator: Any, limbs: int = 2,
    ) -> "RationalPrecision":
        return cls(numerator, denominator, limbs)

    def __repr__(self) -> str:
        return f"RationalPrecision(limbs={self.limbs}, shape={self.shape!r})"


class _ComplexRationalBase:
    __slots__ = ("real", "imag")

    @property
    def shape(self):
        return _broadcast_shape(self.real, self.imag)

    def components(self):
        return self.real, self.imag

    def collapse_components(self):
        return self.real.collapse(), self.imag.collapse()

    def collapse(self):
        from .abstraction import AbstractTensor

        real, imag = self.collapse_components()
        return AbstractTensor.complex(real, imag)

    def conjugate(self):
        return type(self)(self.real, -self.imag)

    conj = conjugate

    def reciprocal(self):
        one = type(self).of(_component_one(self.real.numerator), like=self)
        return one / self

    def _binary_same(self, other: "_ComplexRationalBase", operation: str):
        a, b = self.components()
        c, d = other.components()
        if operation == "add":
            return type(self)(a + c, b + d)
        if operation == "sub":
            return type(self)(a - c, b - d)
        if operation == "mul":
            return type(self)(a * c - b * d, a * d + b * c)
        if operation == "truediv":
            denominator = c * c + d * d
            return type(self)(
                (a * c + b * d) / denominator,
                (b * c - a * d) / denominator,
            )
        raise TypeError(f"unsupported complex-rational operation {operation!r}")

    def __add__(self, other): return _composed_binary("add", self, other)
    def __radd__(self, other): return _composed_binary("add", other, self)
    def __sub__(self, other): return _composed_binary("sub", self, other)
    def __rsub__(self, other): return _composed_binary("sub", other, self)
    def __mul__(self, other): return _composed_binary("mul", self, other)
    def __rmul__(self, other): return _composed_binary("mul", other, self)
    def __truediv__(self, other): return _composed_binary("truediv", self, other)
    def __rtruediv__(self, other): return _composed_binary("truediv", other, self)

    def __neg__(self):
        return type(self)(-self.real, -self.imag)


class ComplexRational(_ComplexRationalBase):
    """A complex value with two real Rational coefficients."""

    def __init__(self, real: Any, imag: Any):
        self.real = _promote_numeric(real, frozenset({"rational"}), 1)
        self.imag = _promote_numeric(
            imag, frozenset({"rational"}), 1, like=self.real,
        )

    @classmethod
    def of(cls, value: Any, *, like: Any = None) -> "ComplexRational":
        return _complex_rational_of(cls, value, 1, like=like)

    def __repr__(self) -> str:
        return f"ComplexRational(shape={self.shape!r})"


class ComplexRationalPrecision(_ComplexRationalBase):
    """A complex value with two RationalPrecision coefficients."""

    __slots__ = ("limbs",)

    def __init__(self, real: Any, imag: Any, limbs: int = 2):
        width = max(
            int(limbs), _numeric_width(real), _numeric_width(imag), 1,
        )
        self.real = _promote_numeric(
            real, frozenset({"rational", "precision"}), width,
        )
        self.imag = _promote_numeric(
            imag, frozenset({"rational", "precision"}), width,
            like=self.real,
        )
        self.limbs = width

    @classmethod
    def of(
        cls, value: Any, limbs: int = 2, *, like: Any = None,
    ) -> "ComplexRationalPrecision":
        return _complex_rational_of(cls, value, limbs, like=like)

    def __repr__(self) -> str:
        return (
            f"ComplexRationalPrecision(limbs={self.limbs}, "
            f"shape={self.shape!r})"
        )


def _numeric_features(value: Any) -> frozenset[str]:
    if isinstance(value, ComplexRationalPrecision):
        return frozenset({"complex", "rational", "precision"})
    if isinstance(value, ComplexRational):
        return frozenset({"complex", "rational"})
    if isinstance(value, RationalPrecision):
        return frozenset({"rational", "precision"})
    if isinstance(value, Rational):
        return frozenset({"rational"})
    if isinstance(value, ComplexPrecision):
        return frozenset({"complex", "precision"})
    if isinstance(value, Precision):
        return frozenset({"precision"})
    if _complex_dtype(value) or isinstance(value, complex):
        return frozenset({"complex"})
    return frozenset()


def _numeric_width(value: Any) -> int:
    return max(int(getattr(value, "limbs", 1) or 1), 1)


def _coefficient_template(value: Any):
    if isinstance(value, Precision):
        return value.term(0)
    if isinstance(value, ComplexPrecision):
        return value.real.term(0)
    if isinstance(value, _RationalBase):
        return _coefficient_template(value.numerator)
    if isinstance(value, _ComplexRationalBase):
        return _coefficient_template(value.real)
    if hasattr(value, "shape"):
        return value
    return None


def _real_coefficient(value: Any, *, like: Any = None):
    from .abstraction import AbstractTensor

    if _complex_dtype(value) or isinstance(value, complex):
        raise TypeError("a real coefficient cannot absorb a complex value")
    if hasattr(value, "shape"):
        return value
    template = _coefficient_template(like)
    if template is not None:
        return template * 0.0 + value
    return AbstractTensor.get_tensor(value)


def _precision_coefficient(
    value: Any, width: int, *, like: Any = None,
) -> Precision:
    width = max(int(width), 1)
    if isinstance(value, Precision):
        if value.limbs == width:
            return value
        return Precision(value.terms(width), width)
    return Precision.of(_real_coefficient(value, like=like), width)


def _complex_rational_of(cls, value: Any, limbs: int, *, like: Any = None):
    from .abstraction import AbstractTensor

    if isinstance(value, cls):
        if cls is ComplexRationalPrecision:
            return cls(value.real, value.imag, max(limbs, value.limbs))
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return cls(value[0], value[1], limbs) if cls is ComplexRationalPrecision else cls(*value)
    if isinstance(value, _ComplexRationalBase):
        return cls(value.real, value.imag, limbs) if cls is ComplexRationalPrecision else cls(value.real, value.imag)
    if isinstance(value, ComplexPrecision):
        return (
            cls(value.real, value.imag, limbs)
            if cls is ComplexRationalPrecision
            else cls(value.real, value.imag)
        )
    if isinstance(value, complex):
        template = _coefficient_template(like)
        if template is None:
            real = AbstractTensor.get_tensor(value.real)
            imag = AbstractTensor.get_tensor(value.imag)
        else:
            real = template * 0.0 + value.real
            imag = template * 0.0 + value.imag
        return cls(real, imag, limbs) if cls is ComplexRationalPrecision else cls(real, imag)
    if _complex_dtype(value):
        tensor = value if isinstance(value, AbstractTensor) else AbstractTensor.get_tensor(value)
        real, imag = AbstractTensor.real(tensor), AbstractTensor.imag(tensor)
        return cls(real, imag, limbs) if cls is ComplexRationalPrecision else cls(real, imag)
    real = value
    template = _coefficient_template(real)
    if template is None:
        template = _coefficient_template(like)
    imag = template * 0.0 if template is not None else 0.0
    return cls(real, imag, limbs) if cls is ComplexRationalPrecision else cls(real, imag)


_FEATURE_TYPES = {
    frozenset({"precision"}): Precision,
    frozenset({"complex", "precision"}): ComplexPrecision,
    frozenset({"rational"}): Rational,
    frozenset({"rational", "precision"}): RationalPrecision,
    frozenset({"complex", "rational"}): ComplexRational,
    frozenset({"complex", "rational", "precision"}): ComplexRationalPrecision,
}


def numeric_feature_type_registry() -> dict[str, type]:
    """Return the eager classes that implement each numeric feature set.

    The source compiler uses these exact class objects when an annotation
    admits wrapper source into the dependency graph. Keeping the registry
    beside eager promotion prevents annotation dispatch and runtime promotion
    from acquiring separate notions of the canonical class.
    """

    return {
        numeric_type.__name__: numeric_type
        for numeric_type in _FEATURE_TYPES.values()
    }


def _promote_numeric(
    value: Any, features: frozenset[str], limbs: int, *, like: Any = None,
):
    held = _numeric_features(value)
    width = max(int(limbs), _numeric_width(value), 1)
    if held == features and ("precision" not in features or _numeric_width(value) == width):
        return value
    if features == frozenset({"precision"}):
        return _precision_coefficient(value, width, like=like)
    if features == frozenset({"complex", "precision"}):
        return ComplexPrecision.of(value, width)
    if features == frozenset({"rational"}):
        return Rational.of(value, like=like)
    if features == frozenset({"rational", "precision"}):
        if isinstance(value, Rational):
            return RationalPrecision(value.numerator, value.denominator, width)
        return RationalPrecision.of(value, width, like=like)
    if features == frozenset({"complex", "rational"}):
        return ComplexRational.of(value, like=like)
    if features == frozenset({"complex", "rational", "precision"}):
        return ComplexRationalPrecision.of(value, width, like=like)
    raise TypeError(
        f"no canonical numerical type for feature set {sorted(features)!r}"
    )


def _same_binary(operation: str, left: Any, right: Any):
    if isinstance(left, Precision):
        return Precision.dispatch(operation, left, right)
    if isinstance(left, ComplexPrecision):
        width = max(left.limbs, right.limbs)
        if operation == "add":
            return ComplexPrecision(left.real + right.real, left.imag + right.imag, width)
        if operation == "sub":
            return ComplexPrecision(left.real - right.real, left.imag - right.imag, width)
        if operation == "mul":
            return ComplexPrecision(
                left.real * right.real - left.imag * right.imag,
                left.real * right.imag + left.imag * right.real,
                width,
            )
        if operation == "truediv":
            denominator = right.real * right.real + right.imag * right.imag
            return ComplexPrecision(
                (left.real * right.real + left.imag * right.imag) / denominator,
                (left.imag * right.real - left.real * right.imag) / denominator,
                width,
            )
    if isinstance(left, _RationalBase):
        return left._binary_same(right, operation)
    if isinstance(left, _ComplexRationalBase):
        return left._binary_same(right, operation)
    raise TypeError(f"unsupported composed numerical type {type(left).__name__}")


def _composed_binary(operation: str, left: Any, right: Any):
    features = _numeric_features(left) | _numeric_features(right)
    width = max(_numeric_width(left), _numeric_width(right), 1)
    if not features:
        raise TypeError("composed dispatch requires a numerical wrapper")
    left_value = _promote_numeric(left, features, width, like=right)
    right_value = _promote_numeric(right, features, width, like=left_value)
    if type(left_value) is not type(right_value):
        target = _FEATURE_TYPES.get(features)
        raise TypeError(
            f"promotion to {getattr(target, '__name__', features)!r} disagreed: "
            f"{type(left_value).__name__}, {type(right_value).__name__}"
        )
    return _same_binary(operation, left_value, right_value)


def concat(values: Sequence[Any], dim: int = 0):
    """Concatenate numerical values of one feature set along ``dim``.

    Plain tensors concatenate directly.  A ``Precision`` concatenates limb
    by limb at the widest width present.  A rational concatenates its
    numerators and denominators separately -- elements are independent
    quotients, so no common denominator is formed.
    """

    from .abstraction import AbstractTensor

    values = list(values)
    if not values:
        raise ValueError("concat needs at least one value")
    features = frozenset().union(*(_numeric_features(value) for value in values))
    if not features:
        return AbstractTensor.concat(values, dim=dim)
    width = max(_numeric_width(value) for value in values)
    promoted = [_promote_numeric(value, features, width, like=values[0]) for value in values]
    first = promoted[0]
    if isinstance(first, Precision):
        return Precision(
            [
                AbstractTensor.concat([value.terms(width)[limb] for value in promoted], dim=dim)
                for limb in range(width)
            ],
            width,
        )
    if isinstance(first, _RationalBase):
        numerator = concat([value.numerator for value in promoted], dim=dim)
        denominator = concat([value.denominator for value in promoted], dim=dim)
        return type(first)(numerator, denominator)
    raise TypeError(f"concat does not support {type(first).__name__}")


def where(mask: Any, when_true: Any, when_false: Any):
    """Elementwise choice between two numerical values, each kept WHOLE.

    A ``Precision`` chooses whole expansions (``Precision._select``: a limb
    times 0 or 1 is exact).  A rational chooses its numerator and
    denominator with the same mask, so each element's quotient arrives
    intact.  Plain tensors use ``AbstractTensor.where``.
    """

    from .abstraction import AbstractTensor

    features = _numeric_features(when_true) | _numeric_features(when_false)
    if not features:
        return AbstractTensor.where(mask, when_true, when_false)
    width = max(_numeric_width(when_true), _numeric_width(when_false), 1)
    true_value = _promote_numeric(when_true, features, width, like=when_false)
    false_value = _promote_numeric(when_false, features, width, like=true_value)
    if isinstance(true_value, Precision):
        return true_value._select(false_value, mask)
    if isinstance(true_value, _RationalBase):
        return type(true_value)(
            where(mask, true_value.numerator, false_value.numerator),
            where(mask, true_value.denominator, false_value.denominator),
        )
    raise TypeError(f"where does not support {type(true_value).__name__}")


def solve_tridiagonal(lower: Any, diagonal: Any, upper: Any, rhs: Any):
    """Solve a tridiagonal system by forward elimination and back substitution.

    ``lower[i]`` multiplies ``x[i-1]`` and ``upper[i]`` multiplies ``x[i+1]``
    in row ``i`` (``lower[0]`` and ``upper[-1]`` are ignored).  Written only
    in the operations every numerical type here supports -- element
    slicing, ``+ - * /`` and ``concat`` -- so the same elimination runs on
    plain tensors, ``Precision`` and rationals.  On a rational every division
    is deferred as a quotient of component products.
    """

    count = len(diagonal) if hasattr(diagonal, "__len__") else int(diagonal.shape[0])
    diag = [diagonal[i:i + 1] for i in range(count)]
    right = [rhs[i:i + 1] for i in range(count)]
    for i in range(1, count):
        factor = lower[i:i + 1] / diag[i - 1]
        diag[i] = diag[i] - factor * upper[i - 1:i]
        right[i] = right[i] - factor * right[i - 1]
    solution = [None] * count
    solution[-1] = right[-1] / diag[-1]
    for i in range(count - 2, -1, -1):
        solution[i] = (right[i] - upper[i:i + 1] * solution[i + 1]) / diag[i]
    return concat(solution, dim=0)

