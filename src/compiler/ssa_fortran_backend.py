"""Emit Fortran 2008 from Turing SSA.

Fortran is worth targeting for one specific reason, and it is not nostalgia:
**dummy arguments may not alias.**  The standard guarantees it, so a Fortran
compiler vectorizes array loops that an equivalent C or LLVM function cannot,
because there the compiler must assume ``a``, ``b`` and ``out`` might overlap.
The LLVM path in this repository recovers the same freedom only by asserting
``noalias`` explicitly; Fortran gets it from the language.

The emitter targets ``iso_c_binding`` with ``bind(C)``, so generated subroutines
share the calling convention the C and LLVM backends already use and can be
dropped into the same shell ABI.  Arrays are declared ``contiguous`` to state
stride-1 access, which is what allows unit-stride vector loads.

SSA maps onto Fortran cleanly:

* every ``SSAValue`` becomes a local scalar or array temporary;
* a ``BasicBlock`` becomes a labelled section;
* control edges become ``goto``, which Fortran still has and which mirrors
  ``br``/``condbr`` exactly;
* ``Phi`` is eliminated the standard way — assign into the phi's variable in
  each predecessor before branching, rather than inventing a parallel construct.

No Fortran compiler is required to *emit*.  Compilation is a separate, optional
step so the emitter stays usable on machines without gfortran, which is the
common case here.
"""

from __future__ import annotations

import math
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..transmogrifier.dtype_layout import fortran_kind_table, resolve as resolve_dtype_layout, DTYPES as DTYPE_LAYOUTS
from .runtime_abi import HOST_CALLBACK_SCHEMA
from . import native_residency as _native_residency
from ..transmogrifier.ssa import (
    BasicBlock,
    Function,
    Instr,
    IRModule,
    SSAValue,
    SSASequenceTable,
    SSATensorTable,
)
from .max_semantics import fortran_reduction, fortran_step, is_max, max_step_rule
from .string_table import NONE_TOKEN as _NONE_TOKEN, string_token as _string_token


_FORTRAN_IDENTIFIER_LIMIT = 63


def _fortran_symbol_table(names: Iterable[str]) -> dict[str, str]:
    """Return stable, collision-free Fortran identifiers for authored names.

    The authored name remains the bind(C) symbol and public API identity.
    Only the module-local procedure identifier is shortened, because Fortran
    2008 limits identifiers to 63 characters and compares them case
    insensitively.
    """

    result: dict[str, str] = {}
    occupied: set[str] = set()
    for authored in sorted(map(str, names)):
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", authored)
        if not cleaned or not cleaned[0].isalpha():
            cleaned = "f_" + cleaned
        candidate = cleaned
        if (
            len(candidate) > _FORTRAN_IDENTIFIER_LIMIT
            or candidate.casefold() in occupied
        ):
            digest = hashlib.sha256(authored.encode("utf-8")).hexdigest()[:12]
            suffix = "__" + digest
            candidate = cleaned[:_FORTRAN_IDENTIFIER_LIMIT - len(suffix)] + suffix
        if candidate.casefold() in occupied:
            raise FortranEmissionError(
                f"Fortran symbol shortening collided for {authored!r}"
            )
        occupied.add(candidate.casefold())
        result[authored] = candidate
    return result

# Fortran intrinsic (or expression template) for each SSA operation.  ``{0}``
# and ``{1}`` are the operand expressions.  Anything absent is reported as an
# unsupported operation rather than guessed at.
_BINARY: dict[str, str] = {
    "Add": "({0} + {1})",
    "Sub": "({0} - {1})",
    "Mul": "({0} * {1})",
    "Div": "({0} / {1})",
    "Pow": "({0} ** {1})",
    "Mod": "modulo({0}, {1})",
    "FloorDiv": "floor({0} / {1})",
    "Eq": "({0} == {1})",
    "Ne": "({0} /= {1})",
    "Lt": "({0} < {1})",
    "Le": "({0} <= {1})",
    "Gt": "({0} > {1})",
    "Ge": "({0} >= {1})",
    # Fortran 2008 bitwise comparison intrinsics compare the bit sequences as
    # unsigned integers without requiring a nonstandard unsigned kind.
    "ULt": "blt({0}, {1})",
    "ULe": "ble({0}, {1})",
    "UGt": "bgt({0}, {1})",
    "UGe": "bge({0}, {1})",
    "LAnd": "({0} .and. {1})",
    "LOr": "({0} .or. {1})",
    "And": "iand({0}, {1})",
    "Or": "ior({0}, {1})",
    "Xor": "ieor({0}, {1})",
    "Shl": "shiftl({0}, {1})",
    # Repository/source ``>>`` follows Python signed-integer semantics.  A
    # zero-filling machine shift must arrive as a distinct legalized machine
    # operation; spelling the universal operator as SHIFTR makes negative
    # loop-carried values grow large and can make termination impossible.
    "Shr": "shifta({0}, {1})",
    "AShr": "shifta({0}, {1})",
    "MatMul": "matmul({0}, {1})",
    "Max": "max({0}, {1})",
    "Min": "min({0}, {1})",
    # ``math.copysign``: SIGN(A, B) is |A| with B's sign; with signed zeros
    # (gfortran default) a -0.0 B gives the negative result, as Python.
    "Copysign": "sign({0}, {1})",
    "copysign": "sign({0}, {1})",
    # Canonical lowercase spellings used by FusedProgram steps.
    "add": "({0} + {1})",
    "sub": "({0} - {1})",
    "mul": "({0} * {1})",
    "truediv": "({0} / {1})",
    "pow": "({0} ** {1})",
    "maximum": "max({0}, {1})",
    "minimum": "min({0}, {1})",
    "emax": "max({0}, {1})",
    "emin": "min({0}, {1})",
    "matmul": "matmul({0}, {1})",
    "mod": "modulo({0}, {1})",
    "floordiv": "floor({0} / {1})",
    "less": "({0} < {1})",
    "less_equal": "({0} <= {1})",
    "greater": "({0} > {1})",
    "greater_equal": "({0} >= {1})",
    "equal": "({0} == {1})",
    "not_equal": "({0} /= {1})",
    "logical_and": "({0} .and. {1})",
    "logical_or": "({0} .or. {1})",
    "bitand": "iand({0}, {1})",
    "bitor": "ior({0}, {1})",
    "bitxor": "ieor({0}, {1})",
    "shl": "shiftl({0}, {1})",
    "shr": "shifta({0}, {1})",
}

_UNARY: dict[str, str] = {
    "Neg": "(-{0})",
    "Abs": "abs({0})",
    "BitLength": "turing_python_bit_length(int({0}, c_int64_t))",
    "Not": "not({0})",
    "LNot": "(.not. {0})",
    # Numeric conversions. These arrive named after their LLVM opcodes,
    # because the precompile lowering shares an instruction vocabulary with
    # the LLVM backend, but each is an ordinary Fortran conversion intrinsic.
    # SExt/ZExt widen an integer, which in Fortran is just the integer kind
    # the target is already declared with.
    "SExt": "int({0}, c_int)",
    "ZExt": "int({0}, c_int)",
    "Trunc": "int({0}, c_int)",
    "FpToSi": "int({0}, c_int)",
    "FpToUi": "int({0}, c_int)",
    "SiToFp": "real({0}, c_double)",
    "UiToFp": "real({0}, c_double)",
    "FpExt": "real({0}, c_double)",
    # Narrowing keeps the double working type but passes the VALUE through
    # single precision; spelling it as a plain c_double conversion was an
    # identity that never narrowed anything.
    "FpTrunc": "real(real({0}, c_float), c_double)",
    "neg": "(-{0})",
    "abs": "abs({0})",
    "sqrt": "sqrt({0})",
    "Sqrt": "sqrt({0})",
    # The transcendentals. ``sqrt`` above is algebraic and was already here;
    # these are not producible by finitely many algebraic operations, which is
    # the only reason they were a separate omission rather than an oversight
    # of the same kind. Every one is a Fortran intrinsic -- the inverse
    # hyperbolics since Fortran 2008 -- so nothing here is a new capability,
    # only a registration that was missing.
    #
    # CONCERN, worth auditing rather than assuming: Fortran intrinsics are
    # ELEMENTAL, so ``exp(a)`` over a whole array is a single whole-array
    # operation the compiler is free to vectorise -- exactly the property
    # ``_REDUCTION`` below is written to exploit ("emitted as whole-array
    # intrinsics rather than explicit loops so the compiler picks the
    # schedule"). That only holds if the operand still *is* an array by the
    # time it reaches here. If the SSA arriving at this table has already been
    # scalarised into a per-element loop, these templates faithfully emit a
    # scalar call per element and the batch opportunity is gone -- not because
    # the registration is wrong, but because it was lost upstream. The
    # batch-capable library functions (``unary_double`` and friends) are the
    # ones that would preserve it. So: check whether these callees arrive with
    # array operands before concluding the emitted Fortran is as fast as it
    # can be.
    "exp": "exp({0})",
    "Exp": "exp({0})",
    "log": "log({0})",
    "Log": "log({0})",
    # The vehicle body uses tanh 21 times; the SSA spells it "Tanh" (the
    # lowercase "tanh" below is the recorded-tape vocabulary, a different
    # table), so without this entry the whole body was unemittable.
    "Tanh": "tanh({0})",
    "sin": "sin({0})",
    "cos": "cos({0})",
    "tan": "tan({0})",
    "asin": "asin({0})",
    "acos": "acos({0})",
    "atan": "atan({0})",
    "sinh": "sinh({0})",
    "cosh": "cosh({0})",
    "tanh": "tanh({0})",
    # Fortran has no sigmoid intrinsic. Written through tanh rather than as
    # 1/(1+exp(-x)) because tanh is elemental, saturates instead of
    # overflowing, and the identity is exact: sigmoid(x) = (1 + tanh(x/2))/2.
    "sigmoid": "(0.5_c_double * (1.0_c_double + tanh(0.5_c_double * ({0}))))",
    "asinh": "asinh({0})",
    "acosh": "acosh({0})",
    "atanh": "atanh({0})",
    # FLOOR/CEILING/NINT return INTEGER in Fortran, where the numpy
    # equivalents return a float. Keeping the recorded program's type means
    # converting back, which also stops these from poisoning every intrinsic
    # downstream that then sees mixed INTEGER and REAL operands. Fortran
    # assignment converts on the way into an integer variable, so this is
    # safe even when the result is declared integer.
    # FLOOR() returns a default INTEGER, which is four bytes: an argument
    # past about two billion overflows it and the result is nonsense
    # rather than an error. Range reduction produces exactly such
    # arguments -- a quarter-turn count near a trillion -- and measured,
    # this returned 2.98e+189 for sin(1e12) while the same kernel was
    # exact at 0.3. Naming a wider integer kind only moves the cliff to
    # nine quintillion; AINT stays in the reals, where a double is
    # already integral above 2**52 and the whole question dissolves. The
    # MERGE supplies the difference between truncation and flooring,
    # which is the one place they disagree: a negative with a fraction.
    "floor": (
        "(aint({0}) - merge(1.0_c_double, 0.0_c_double, "
        "{0} < aint({0})))"
    ),
    # CEILING and NINT return a default (32-bit) INTEGER, so they had the
    # same cliff at 2**31; and NINT rounds ties away from zero where
    # Python's ``round`` (and the C lane's ``nearbyint``) rounds them to
    # even: ``round(-2.5)`` came back -3, not -2 (silent lane D6, corpus
    # c436).  Both stay in the reals.  A tie is the one place ANINT and
    # ties-to-even disagree, and there twice ANINT of the half is even.
    "ceil": (
        "(aint({0}) + merge(1.0_c_double, 0.0_c_double, "
        "{0} > aint({0})))"
    ),
    "round": (
        "merge(2.0_c_double * anint({0} / 2.0_c_double), anint({0}), "
        "abs({0} - aint({0})) == 0.5_c_double)"
    ),
    # The repository-SSA spellings of the same three (C ``floor``/``ceil``/
    # ``nearbyint``, LLVM ``llvm.floor``/``llvm.ceil``/``llvm.roundeven``):
    # every one is exact.  A signal-core expansion
    # (``ir_identities.lower_transcendentals_to_signal_cores``) takes its
    # binade with ``Round``; without these the Fortran lane refused c22's
    # ``math.exp`` once it was routed ("Round [entry]: no Fortran intrinsic
    # or expression is registered").
    "Floor": (
        "(aint({0}) - merge(1.0_c_double, 0.0_c_double, "
        "{0} < aint({0})))"
    ),
    "Ceil": (
        "(aint({0}) + merge(1.0_c_double, 0.0_c_double, "
        "{0} > aint({0})))"
    ),
    "Round": (
        "merge(2.0_c_double * anint({0} / 2.0_c_double), anint({0}), "
        "abs({0} - aint({0})) == 0.5_c_double)"
    ),
    "sign": "sign(1.0_c_double, {0})",
    "logical_not": "(.not. {0})",
    "trunc": "aint({0})",
    "copy": "{0}",
    "isnan": "ieee_is_nan({0})",
    "isfinite": "ieee_is_finite({0})",
    "isinf": "(.not. ieee_is_finite({0}) .and. .not. ieee_is_nan({0}))",
    # Every other backend in the torture matrix reports a comparison as a
    # plain 0.0/1.0 double, not a native boolean -- callers compare outputs
    # with assert_allclose, not a boolean buffer.  Match that at the
    # boundary rather than exporting a LOGICAL dummy no caller expects.
    "bool_to_float64": "merge(1.0_c_double, 0.0_c_double, {0})",
}

# Reductions collapse an array to a scalar; they are emitted as whole-array
# intrinsics rather than explicit loops so the compiler picks the schedule.
_REDUCTION: dict[str, str] = {
    "sum": "sum({0})",
    "prod": "product({0})",
    "max": "maxval({0})",
    "min": "minval({0})",
    "mean": "(sum({0}) / real(size({0}), c_double))",
    "all": "all({0})",
    "any": "any({0})",
}

# Binary operators whose result shape is meant to differ from their operands',
# so conforming the operands to the result would be wrong.
#: Three-operand intrinsics. Kept out of ``_BINARY`` deliberately: five
#: other sites read membership there as "elementwise with two operands" --
#: conforming, broadcast decisions, the capability sets -- and every one of
#: them would be wrong about a ternary.
#:
#: ``ieee_fma`` is F2018, from the IEEE_ARITHMETIC module this lane already
#: opens for ieee_is_nan, and it is elemental, so it conforms over arrays
#: the same way an operator does. A compiler predating F2018 rejects it,
#: which is a real shortfall and not a reason to expand into a multiply and
#: an add: that rounds twice, and on a precision dual two roundings return
#: exactly zero.
_TERNARY: dict[str, str] = {"Fma": "ieee_fma({0}, {1}, {2})"}

_SHAPE_CHANGING_BINARY = frozenset({"MatMul", "matmul"})

# Operators that take LOGICAL operands natively, so a boolean reaching them
# must be left alone rather than converted to a number.
_LOGICAL_BINARY = frozenset(
    {
        "LAnd", "LOr", "logical_and", "logical_or",
        "And", "Or", "Xor",
        "Eq", "Ne", "equal", "not_equal",
    }
)
# Unary operations that take a LOGICAL operand, so it must not be converted
# to a number on the way in.
_LOGICAL_UNARY = frozenset({"LNot", "Not", "logical_not", "bool_to_float64"})

# Of those, the ones that also *produce* LOGICAL. bool_to_float64 is the
# conversion itself: it consumes a mask and yields a number, so treating its
# result as logical would convert what was just converted.
_LOGICAL_RESULT_UNARY = frozenset(
    {"LNot", "Not", "logical_not", "isnan", "isfinite", "isinf"}
)

# Comparisons yield LOGICAL; everything else here yields a number.
_COMPARISON = frozenset(
    {
        "Eq", "Ne", "Lt", "Le", "Gt", "Ge",
        "ULt", "ULe", "UGt", "UGe",
        "equal", "not_equal", "less", "less_equal", "greater",
        "greater_equal",
    }
)

# Operations whose Fortran template requires REAL operands whatever the
# result is declared to be.
# Operations that rearrange values without computing new ones, so the type of
# the result is the type of what went in.
_SHAPE_ONLY = frozenset(
    {
        "slice", "reshape", "view", "broadcast_to", "permute", "pad", "stack",
        "concat", "cat", "concatenate", "gather", "scatter", "index_set",
        "repeat", "flatten",
        "squeeze", "unsqueeze", "expand", "clone", "copy", "detach",
        "swapaxes", "transpose",
    }
)

#: ``Fma``/``fma`` belong here for the same reason the others do, and the
#: omission was measured: a precision section whose result dtype inference
#: had settled on an integer emitted
#: ``ieee_fma(t43, int(t55, c_int), -t915)``, and gfortran refused it --
#: "there is no specific function for the generic 'ieee_fma'" -- because
#: the generic has no integer form to resolve to. An FMA is a floating
#: primitive by definition; the C lane took the same SSA and computed it
#: correctly only because C promotes silently, so this was a Fortran-only
#: failure over an SSA sloppiness both lanes shared.
_REAL_OPERAND = frozenset(
    {"sign", "floor", "ceil", "round", "trunc", "sqrt", "exp", "log",
     "Fma", "fma"}
)

_INTEGER_DTYPES = frozenset(
    {alias for layout in DTYPE_LAYOUTS.values()
     if layout.kind in {"int", "uint", "bool"} for alias in layout.aliases}
)


def _native_integer_conversion(expression: str, dtype: str) -> str:
    layout = resolve_dtype_layout(dtype)
    if layout is None or layout.kind not in {"int", "uint"}:
        raise FortranEmissionError(f"no native integer conversion for dtype {dtype!r}")
    # The kind and signedness are both read from the same physical layout.
    kind = str(layout.fortran_kind).split("(", 1)[1].rstrip(")")
    intrinsic = "uint" if layout.kind == "uint" else "int"
    return f"{intrinsic}({expression}, {kind})"


#: The signed kind in which a fixed-width signed ``+ - *`` of a narrower
#: catalogue width cannot overflow (byte size -> kind).
_WRAP_WIDE_KIND = {1: "c_int64_t", 2: "c_int64_t", 4: "c_int64_t", 8: "16"}


def _wrapped_signed(wide: str, layout) -> str:
    """The two's-complement low ``layout`` bits of an exact wide integer.

    ``ibits`` keeps bits 0..n-2 (a non-negative value of the narrow kind)
    and the sign bit contributes ``-2**(n-1)``: no operation can overflow,
    so GNU has no signed overflow to fold (``MAX + one == MIN`` holds).
    """

    bits = 8 * int(layout.byte_size)
    kind = str(layout.fortran_kind).split("(", 1)[1].rstrip(")")
    minimum = f"(-huge(0_{kind}) - 1_{kind})"
    return (
        f"(int(ibits({wide}, 0, {bits - 1}), {kind}) + "
        f"merge({minimum}, 0_{kind}, btest({wide}, {bits - 1})))"
    )


def _unsigned_dtype(dtype: str) -> bool:
    layout = resolve_dtype_layout(dtype)
    return layout is not None and layout.kind == "uint"

_LOGICAL_DTYPES = frozenset({"i1", "bool", "logical"})

# Declared by the dtype authority (transmogrifier.dtype_layout); this is its
# Fortran vocabulary.
_DTYPE_KIND: dict[str, str] = fortran_kind_table()

#: The element count a heap arena's pointer view is declared over.  The view
#: only names the arena's address and element type; the sequence's own
#: length and capacity cells bound every index, as in C and LLVM.
_HEAP_VIEW_EXTENT = "huge(0_c_int32_t)"

#: Owned heap arenas (``ssa_heap_allocation``), the Fortran spelling of the C
#: lane's ``Alloca`` and ``turing_heap_release``: every block is
#: ``[previous block][elements...]`` linked into its owner cell, so one
#: release walks the chain and resets the owner to null.  An invalid count
#: or a failed allocation aborts; a wrapped size is never a small successful
#: allocation.  libc is reached through bind(C) interfaces, so the module
#: needs no C helper object.
_HEAP_HELPERS = (
    "  function turing_heap_allocate(owner, count, element_bytes, zero) result(arena)",
    "    type(c_ptr), intent(inout) :: owner",
    "    integer(c_int64_t), intent(in), value :: count",
    "    integer(c_int64_t), intent(in), value :: element_bytes",
    "    logical, intent(in), value :: zero",
    "    type(c_ptr) :: arena",
    "    type(c_ptr) :: cell",
    "    type(c_ptr), pointer :: link",
    "    integer(c_int8_t), pointer :: bytes(:)",
    "    interface",
    "      function turing_c_malloc(size) bind(C, name=\"malloc\")",
    "        import :: c_ptr, c_size_t",
    "        integer(c_size_t), value :: size",
    "        type(c_ptr) :: turing_c_malloc",
    "      end function turing_c_malloc",
    "      subroutine turing_c_abort() bind(C, name=\"abort\")",
    "      end subroutine turing_c_abort",
    "    end interface",
    "    if (count < 0_c_int64_t .or. count > (huge(count) - 8_c_int64_t) / element_bytes) &",
    "      call turing_c_abort()",
    "    cell = turing_c_malloc(int(count * element_bytes + 8_c_int64_t, c_size_t))",
    "    if (.not. c_associated(cell)) call turing_c_abort()",
    "    call c_f_pointer(cell, link)",
    "    link = owner",
    "    owner = cell",
    "    arena = transfer(transfer(cell, 0_c_intptr_t) + 8_c_intptr_t, arena)",
    "    if (zero .and. count > 0_c_int64_t) then",
    "      call c_f_pointer(arena, bytes, [count * element_bytes])",
    "      bytes = 0_c_int8_t",
    "    end if",
    "  end function turing_heap_allocate",
    "",
    "  subroutine turing_heap_copy(destination, source, byte_count)",
    "    type(c_ptr), intent(in), value :: destination",
    "    type(c_ptr), intent(in), value :: source",
    "    integer(c_int64_t), intent(in), value :: byte_count",
    "    type(c_ptr) :: ignored",
    "    interface",
    "      function turing_c_memmove(target, origin, size) bind(C, name=\"memmove\")",
    "        import :: c_ptr, c_size_t",
    "        type(c_ptr), value :: target",
    "        type(c_ptr), value :: origin",
    "        integer(c_size_t), value :: size",
    "        type(c_ptr) :: turing_c_memmove",
    "      end function turing_c_memmove",
    "    end interface",
    "    if (byte_count > 0_c_int64_t) &",
    "      ignored = turing_c_memmove(destination, source, int(byte_count, c_size_t))",
    "  end subroutine turing_heap_copy",
    "",
    "  subroutine turing_heap_release(owner)",
    "    type(c_ptr), intent(inout) :: owner",
    "    type(c_ptr) :: cell",
    "    type(c_ptr) :: next",
    "    type(c_ptr), pointer :: link",
    "    interface",
    "      subroutine turing_c_free(pointer) bind(C, name=\"free\")",
    "        import :: c_ptr",
    "        type(c_ptr), value :: pointer",
    "      end subroutine turing_c_free",
    "    end interface",
    "    cell = owner",
    "    owner = c_null_ptr",
    "    do while (c_associated(cell))",
    "      call c_f_pointer(cell, link)",
    "      next = link",
    "      call turing_c_free(cell)",
    "      cell = next",
    "    end do",
    "  end subroutine turing_heap_release",
    "",
)

DEFAULT_DTYPE = "float64"


def _static_span_assignment(instruction: Instr) -> bool:
    """A normalized rank-one indexed write emitted directly in Fortran."""
    shape = tuple(instruction.attributes.get("basic_index_source_shape") or ())
    axes = tuple(instruction.attributes.get("basic_index_axes") or ())
    return (
        instruction.op in {"Call", "call"}
        and instruction.attributes.get("callee") == "index_assign_double"
        and len(instruction.args) == 7 and len(shape) == len(axes) == 1
        and all(0 <= int(index) < int(shape[0]) for index in axes[0][0])
        and (not axes[0][1] or len(axes[0][0]) == 1)
    )



def supported_tensor_operations() -> frozenset[str]:
    """Canonical tensor operations this emitter can spell directly.

    SSA also contains control and memory instructions, but those are not
    tensor-operator vocabulary.  This view is for target selection and is
    derived from the emitter tables themselves so it cannot become a second
    hand-maintained backend list.
    """

    from ..common.tensors.operator_catalog import (
        CANONICAL_ABSTRACT_TENSOR_OPERATORS,
    )
    from .ssa_numeric_operators import TENSOR_SSA_OPERATORS

    registered = (
        frozenset(_BINARY)
        | frozenset(_UNARY)
        | frozenset(_REDUCTION)
        | _SHAPE_ONLY
        | frozenset({
            "tensor_from_list", "where", "fill", "zeros", "zeros_like",
            "empty", "empty_like", "ones", "ones_like", "full", "full_like",
            "arange", "cumsum",
            "boolean_mask_select", "double", "float", "int", "long",
            "long_cast", "to_dtype", "cpu", "tolist",
        })
    )
    scalar = frozenset(_BINARY) | frozenset(_UNARY) | frozenset(_TERNARY)
    registered |= frozenset(
        row.name
        for row in TENSOR_SSA_OPERATORS
        if row.is_direct and row.handler.value in scalar
    )
    return frozenset(registered & CANONICAL_ABSTRACT_TENSOR_OPERATORS)


class FortranEmissionError(ValueError):
    """Raised when an SSA construct has no honest Fortran spelling."""


@dataclass(frozen=True)
class FortranShortfall:
    """One SSA operation the emitter cannot express."""

    op: str
    block: str
    reason: str

    def format(self) -> str:
        return f"{self.op} [{self.block}]: {self.reason}"


@dataclass
class FortranSubroutine:
    """Generated Fortran for one SSA function."""

    name: str
    source: str
    shortfalls: tuple[FortranShortfall, ...] = ()
    # The extent parameters this subroutine declares, in argument order, so a
    # caller in the same module can pass exactly what it expects.
    extent_names: tuple[str, ...] = ()
    # Rankless SSA values used as address bases are C pointers.  Any ``extent``
    # operation over one requires an explicit companion length in the ABI.
    dynamic_array_extents: tuple[tuple[int, str], ...] = ()
    # Full runtime dimensions for every shape-dynamic array, including rank
    # two and higher buffers whose allocation cannot be described by one size.
    dynamic_array_dimensions: tuple[tuple[int, tuple[str, ...]], ...] = ()
    # Exact dummy arguments emitted without Fortran ``value``.
    reference_argument_ids: tuple[int, ...] = ()
    # The RESOLVED dtype of every SSA formal, in argument order.  A caller
    # must coerce call operands to these -- the declaration is typed by the
    # callee's own local inference, which raw formal occurrences don't carry.
    argument_dtypes: tuple[str, ...] = ()
    # The RESOLVED dtype of every canonical output slot, in slot order.  A
    # caller's projection cell must match these at the call, bridging any
    # difference with an explicit conversion after the call returns.
    output_dtypes: tuple[str, ...] = ()
    argument_shapes: tuple[tuple[int, ...], ...] = ()
    output_shapes: tuple[tuple[int, ...], ...] = ()
    exception_receipts: tuple[tuple[Any, str, int, tuple[int, ...], str], ...] = ()

    @property
    def complete(self) -> bool:
        return not self.shortfalls


def _declaration(value: SSAValue, *, elemental: bool) -> str:
    kind = _DTYPE_KIND.get(value.dtype or DEFAULT_DTYPE)
    if kind is None:
        raise FortranEmissionError(f"no Fortran kind for dtype {value.dtype!r}")
    return kind if elemental else kind


def _span_formal_is_array(value: SSAValue) -> bool:
    """Whether a ``program_abi_storage: span`` formal is an array.

    Program: ``a = outer(xs)`` where ``outer`` returns ``xs[0]`` (corpus
    c185).  Wrong record: the call result reaches a planned region as a
    span formal whose accounting states ``program_abi_rank: 0``, and the
    span storage alone made it an assumed-size array here, so the caller
    declared ``t3(extent)`` beside a callee writing a scalar ``t3`` (gfortran:
    rank mismatch).  Rule: a span with an explicit rank of zero is one cell,
    as the LLVM and C emitters already read it (``_declared_span_rank``); a
    span whose rank is unstated keeps the array reading.
    """

    accounting = value.accounting or {}
    if str(accounting.get("program_abi_storage")) != "span":
        return False
    rank = accounting.get("program_abi_rank")
    return rank is None or int(rank) > 0 or tuple(value.shape or ()) != ()


def _name(value: SSAValue) -> str:
    return f"t{value.id}"


def _is_array(value: SSAValue) -> bool:
    return bool(value.shape)


def _element_count(shape: tuple[int, ...]) -> int:
    total = 1
    for size in shape:
        total *= int(size)
    return total


def dimension_extents(values: Iterable[SSAValue]) -> dict[int, str]:
    """Map each distinct array dimension size across ``values`` to a Fortran
    extent parameter name.

    One name per distinct size, not one name per array: two arrays that
    happen to share a dimension size reuse the same parameter, and a matmul
    chain's differing row/inner/column counts each get their own. This is
    the single source of truth for extent naming -- the emitter uses it to
    declare arrays, and any caller building a shim that must pass matching
    extent arguments (fortran_jit_backend.py) uses the exact same function
    so the two never disagree on names or order.
    """

    sizes: dict[int, str] = {}
    for value in values:
        for size in value.shape:
            size = int(size)
            if size not in sizes:
                sizes[size] = f"extent_{size}"
    return sizes


def _broadcast(
    expression: str,
    shape: tuple[int, ...],
    result_shape: tuple[int, ...],
) -> str | None:
    """Expand ``expression`` from ``shape`` to ``result_shape``.

    numpy broadcasting is fully described by the two shapes: dimensions align
    from the right, and any operand dimension of extent one repeats to meet
    the result.  Fortran spells that repetition ``SPREAD``, which inserts a
    dimension rather than stretching one -- so each extent-one dimension is
    first indexed away (removing it) and then spread back at its own
    position with the result's extent.  Working left to right keeps every
    position valid as dimensions are reinserted.
    """

    rank = len(result_shape)
    if len(shape) > rank:
        return None
    # Align from the right, the way numpy does.
    aligned = (1,) * (rank - len(shape)) + tuple(int(size) for size in shape)
    expanding: list[int] = []
    for position, (size, target) in enumerate(zip(aligned, result_shape)):
        if size == int(target):
            continue
        if size != 1:
            return None
        expanding.append(position)
    if not expanding:
        return None

    # A one-element array is semantically a scalar broadcast. SUM is the
    # legal Fortran scalarisation for an arbitrary array expression; unlike
    # appending ``(1)`` it also works when the producer was inlined.
    if shape and _element_count(shape) == 1:
        result = f"sum({expression})"
        for position, target in enumerate(result_shape):
            result = f"spread({result}, dim={position + 1}, ncopies={int(target)})"
        return result

    # Only the operand's *own* extent-one dimensions need indexing away.
    # The dimensions alignment prepended do not exist on it, and SPREAD
    # introduces them; reshaping to the aligned rank first and then indexing
    # those positions back out would be a no-op -- and an illegal one, since
    # the result of RESHAPE is an expression, which Fortran will not
    # subscript.
    offset = rank - len(shape)
    subscripts = [
        "1" if (offset + position) in expanding else ":"
        for position in range(len(shape))
    ]
    result = (
        f"{expression}({', '.join(subscripts)})" if subscripts else expression
    )
    for position in expanding:
        result = (
            f"spread({result}, dim={position + 1}, "
            f"ncopies={int(result_shape[position])})"
        )
    return result


def _array_literal(
    values: Sequence[Any],
    shape: tuple[int, ...],
    *,
    dtype: str = DEFAULT_DTYPE,
) -> str:
    """A Fortran array constructor for an SSA array constant.

    Fortran expresses this natively: ``[a, b, c]`` is an array constructor,
    and ``reshape`` gives it a rank.  A constant whose elements are all equal
    needs neither -- Fortran broadcasts a scalar across a whole array on
    assignment, which is both the shortest source and the form a compiler
    folds best, so an all-``.false.`` mask of 124416 elements stays one token
    instead of 124416.
    """

    def flatten(items: Sequence[Any]) -> tuple[Any, ...]:
        flattened = []
        for item in items:
            if isinstance(item, (list, tuple)):
                flattened.extend(flatten(item))
            else:
                flattened.append(item)
        return tuple(flattened)

    elements = flatten(values)
    if not elements:
        kind = _DTYPE_KIND.get(dtype or DEFAULT_DTYPE)
        if kind is None:
            raise FortranEmissionError(f"no Fortran kind for dtype {dtype!r}")
        constructor = f"[{kind} ::]"
        if len(shape) <= 1:
            return constructor
        extents = ", ".join(str(int(size)) for size in shape)
        return f"reshape({constructor}, [{extents}])"
    if len(set(elements)) == 1:
        return _literal(elements[0], dtype)
    constructor = (
        "[" + ", ".join(_literal(element, dtype) for element in elements)
        + "]"
    )
    if len(shape) <= 1:
        return constructor
    extents = ", ".join(str(int(size)) for size in shape)
    return f"reshape({constructor}, [{extents}])"



def sin_table_declaration() -> str:
    """The shared baked table as a Fortran parameter array."""

    from .fused_program_wasm_backend import lut_for

    values, _achieved, _lower, _upper, _periodic = lut_for("sin")
    items = [f"{value!r}" + "_c_double" for value in values]
    # Fortran free-form source has a processor-dependent line limit (132
    # columns in gfortran's default mode).  This LUT is deliberately large,
    # so it must be a continued array constructor rather than one giant line.
    width = 120
    lines = [
        f"    real(c_double), parameter :: turing_sin_table(0:{len(values) - 1}) = [ &"
    ]
    chunk: list[str] = []
    for item in items:
        candidate = ", ".join((*chunk, item))
        if chunk and len("      " + candidate + ", &") > width:
            lines.append("      " + ", ".join(chunk) + ", &")
            chunk = [item]
        else:
            chunk.append(item)
    lines.append("      " + ", ".join(chunk) + " ]")
    return "\n".join(lines)


def _table_sin_fortran(argument: str, shift: float) -> str:
    """sin(argument + shift) by interpolating the shared baked table."""

    from .fused_program_wasm_backend import lut_for
    from .bounded_constants import materialize_pi

    values, _achieved, lower, upper, periodic = lut_for("sin")
    intervals = len(values) - 1
    def literal(value: float) -> str:
        return f"{value!r}" + "_c_double"
    x = argument if shift == 0.0 else f"({argument} + {literal(shift)})"
    span = upper - lower
    placed = (
        f"({x} - {literal(span)} * floor(({x} - {literal(lower)})"
        f" * {literal(1.0 / span)}))"
        if periodic else x
    )
    t = (
        f"min(max(({placed} - {literal(lower)}) * "
        f"{literal(intervals / span)}, 0.0_c_double), {literal(float(intervals))})"
    )
    index = f"min(int({t}), {intervals - 1})"
    return (
        f"(turing_sin_table({index}) + ({t} - real({index}, c_double)) * "
        f"(turing_sin_table({index} + 1) - turing_sin_table({index})))"
    )


def _series_sin_fortran(argument: str, shift: float) -> str:
    """sin(argument + shift) as one Fortran expression, from the shared series.

    Fortran has no statement expression, so the reduced argument is spelled out
    at each use; the compiler removes the repetition. The coefficients and the
    constant come from bounded_constants, not from a second series stated here.
    """

    from .bounded_constants import sin_series_terms

    coefficients, pi, _bound = sin_series_terms()
    def literal(value: float) -> str:
        return f"{value!r}" + "_c_double"
    x = argument if shift == 0.0 else f"({argument} + {literal(shift)})"
    turns = f"nint({x} * {literal(1.0 / pi)})"
    r = f"({x} - {literal(pi)} * real({turns}, c_double))"
    horner = literal(coefficients[0])
    for coefficient in coefficients[1:]:
        horner = f"({horner} * ({r} * {r}) + {literal(coefficient)})"
    series = f"({horner} * {r})"
    return f"merge(-{series}, {series}, mod(abs({turns}), 2) == 1)"


def _literal(value: Any, dtype: str | None = None) -> str:
    """Spell one SSA constant as Fortran, in the type the SSA declares.

    ``dtype`` is not decoration. This used to render purely from the Python
    payload's own type, so a float64 constant carrying an integer payload --
    256 rather than 256.0, which is what a captured Python literal usually
    is -- came out as the Fortran INTEGER literal ``256``. Call-site
    coercion could not save it either: coercion compares the SSA dtypes,
    saw float64 against float64, and correctly did nothing. The declared
    type and the emitted token disagreed with nobody in a position to
    notice, and gfortran rejected the call with

        Type mismatch in argument 't419'; passed INTEGER(4) to REAL(8)

    So the declared type decides the spelling, and the payload only decides
    the value.
    """
    layout = resolve_dtype_layout(dtype) if dtype else None
    if (layout is not None and layout.kind == "int"
            and isinstance(value, int) and not isinstance(value, bool)):
        width = 8 * layout.byte_size
        if not -(1 << (width - 1)) <= value < (1 << (width - 1)):
            raise FortranEmissionError(f"constant {value} is outside {layout.name}")
        kind = str(layout.fortran_kind).split("(", 1)[1].rstrip(")").removeprefix("kind=")
        if value == -(1 << (width - 1)):
            return f"(-huge(0_{kind}) - 1_{kind})"
        return f"{value}_{kind}"
    if layout is not None and layout.kind == "uint" and isinstance(value, int) and not isinstance(value, bool):
        width = 8 * layout.byte_size
        if not 0 <= value < (1 << width):
            raise FortranEmissionError(f"constant {value} is outside {layout.name}")
        kind = str(layout.fortran_kind).split("(", 1)[1].rstrip(")").removeprefix("kind=")
        return f"{value}u_{kind}"
    if (
        dtype
        and isinstance(value, int)
        and not isinstance(value, bool)
        and str(dtype) not in _INTEGER_DTYPES
        and str(_DTYPE_KIND.get(str(dtype), "")).startswith("real")
    ):
        value = float(value)
    return _literal_payload(value)


def _literal_payload(value: Any) -> str:
    # None and words are typed signed 64-bit identities.  Realise them at the
    # one point every literal passes through to become Fortran; never project
    # them through f64 bits.
    if value is None:
        return f"{_NONE_TOKEN}_c_int64_t"
    if isinstance(value, (str, bytes)):
        return f"{_string_token(value)}_c_int64_t"
    if isinstance(value, bool):
        return ".true._c_bool" if value else ".false._c_bool"
    if isinstance(value, int):
        # Libraries commonly expose protocol constants through an ``int``
        # subclass whose string form is the authored Python name (for example
        # ``re._constants.SUBPATTERN``).  The target knows the structural
        # integer value, not that Python-side spelling.
        return str(int(value))
    if isinstance(value, float):
        if math.isnan(value):
            return "ieee_value(0.0_c_double, ieee_quiet_nan)"
        if math.isinf(value):
            direction = "ieee_positive_inf" if value > 0 else "ieee_negative_inf"
            return f"ieee_value(0.0_c_double, {direction})"
        text = repr(float(value))
        if "e" in text or "E" in text:
            mantissa, _, exponent = text.partition("e")
            if "." not in mantissa:
                mantissa += ".0"
            return f"{mantissa}e{exponent}_c_double"
        if "." not in text:
            text += ".0"
        return f"{text}_c_double"
    raise FortranEmissionError(f"cannot express literal {value!r} in Fortran")


def _llvm_literal(value: str) -> Any:
    """Decode the scalar spelling retained by the LLVM-to-SSA importer."""
    from .ir_literals import decode_llvm_scalar_literal

    try:
        return decode_llvm_scalar_literal(value)
    except ValueError as error:
        raise FortranEmissionError(str(error)) from error


class _FunctionEmitter:
    """Translate one SSA :class:`Function` into a Fortran subroutine."""

    def __init__(
        self,
        function: Function,
        *,
        dtype: str = DEFAULT_DTYPE,
        outputs: Sequence[SSAValue] = (),
        callee_extents: Mapping[str, Sequence[str]] | None = None,
        callee_arity: Mapping[str, int] | None = None,
        callee_output_count: Mapping[str, int] | None = None,
        callee_outputs: Mapping[str, Sequence[SSAValue]] | None = None,
        callee_output_records: Mapping[str, Sequence[SSAValue]] | None = None,
        callee_arguments: Mapping[str, Sequence[SSAValue]] | None = None,
        callee_argument_dtypes: Mapping[str, Sequence[str]] | None = None,
        callee_output_dtypes: Mapping[str, Sequence[str]] | None = None,
        callee_array_arguments: Mapping[str, Sequence[int]] | None = None,
        callee_inout_pairs: Mapping[
            str, Sequence[tuple[int, int]]
        ] | None = None,
        trig_solver: str = "intrinsic",
        array_base_ids: Sequence[int] = (),
        mutated_base_ids: Sequence[int] = (),
        dynamic_array_ranks: Mapping[int, int] | None = None,
        value_dtypes: Mapping[int, str] | None = None,
        value_shapes: Mapping[int, Sequence[int]] | None = None,
        tensor_table: SSATensorTable | None = None,
        runtime_shape_vectors: Mapping[int, int] | None = None,
        sequence_table: SSASequenceTable | None = None,
        native_symbol: str | None = None,
        callee_native_symbols: Mapping[str, str] | None = None,
        extent_namespace: str = "",
        release_heap_owners: bool = False,
        owned_sequence_result=None,
        dynamic_extent_aliases: Mapping[int, int] | None = None,
        owned_tensor_bindings: Mapping[str, Sequence[Any]] | None = None,
        source_exception_book=None,
    ):
        # ``intrinsic`` (the default) spells sin/cos with gfortran's own
        # SIN/COS, as every other transcendental is: the 1e-6 ``lut`` matched
        # math.sin on 0% of arguments (c22 came back 4.8e-8 off) and
        # ``continuous`` is a 7e-10 series, so neither is a backend
        # intrinsic a ``compute`` contract may stand on.  Both stay
        # available by name.
        if str(trig_solver) not in {"intrinsic", "lut", "continuous"}:
            raise ValueError(
                f"unknown trig solver {trig_solver!r}; expected 'intrinsic', "
                "'lut' or 'continuous'"
            )
        self.trig_solver = str(trig_solver)
        self.uses_sin_table = False
        self.function = function
        self.source_exception_book = source_exception_book
        self._exception_pointer_ids: set[int] = set()
        self._exception_packets: set[int] = set()
        self._exception_char_arrays: dict[str, bytes] = {}
        self._exception_receipts: list[tuple[Any, str, int, tuple[int, ...], str]] = []
        self.native_symbol = str(native_symbol or function.name)
        self.callee_native_symbols = dict(callee_native_symbols or {})
        self.extent_namespace = (
            str(extent_namespace) + "_" if extent_namespace else ""
        )
        self.dtype = dtype
        self.outputs = tuple(outputs)
        self.tensor_table = tensor_table or SSATensorTable()
        # Runtime tensor id -> the shape vector its producing call publishes
        # (TENSOR_METADATA_RESULT_BINDING), for operands with no descriptor.
        self.runtime_shape_vectors = {
            int(key): int(value)
            for key, value in dict(runtime_shape_vectors or {}).items()
        }
        self.sequence_table = sequence_table
        # Value ids used as an address base anywhere in the module (dynamic
        # arrays), and those a store mutates -- shared across a method's
        # functions by id, so every function that names one declares it as the
        # assumed-size array it is, with matching intent, and caller and callee
        # agree on rank without positional signature matching.
        self.array_base_ids = {int(value_id) for value_id in array_base_ids}
        self.array_base_ids.update(
            int(argument.id)
            for argument in self.function.args
            if (
                _span_formal_is_array(argument)
                or int((argument.accounting or {}).get(
                    "program_abi_rank", 0
                )) > 0
                or int((argument.accounting or {}).get(
                    "ssa_call_rank", 0
                )) > 0
            )
        )
        self.mutated_base_ids = {int(value_id) for value_id in mutated_base_ids}
        self._formal_value_ids = frozenset(int(value.id) for value in function.args)
        self.callee_extents = dict(callee_extents or {})
        self.callee_arity = dict(callee_arity or {})
        self.callee_output_count = dict(callee_output_count or {})
        self.callee_outputs = {
            str(name): tuple(values)
            for name, values in (callee_outputs or {}).items()
        }
        # The UN-canonicalized declared return record per callee: one entry
        # per source return position, repeats intact.  ``aggregate_index``
        # positions at a call site index THIS record; the native slot list
        # (``callee_outputs``) is this record deduplicated by SSA id.
        self.callee_output_records = {
            str(name): tuple(values)
            for name, values in (callee_output_records or {}).items()
        }
        self.callee_arguments = {
            str(name): tuple(values)
            for name, values in (callee_arguments or {}).items()
        }
        self.callee_argument_dtypes = {
            str(name): tuple(str(dtype) for dtype in dtypes)
            for name, dtypes in (callee_argument_dtypes or {}).items()
        }
        self.callee_output_dtypes = {
            str(name): tuple(str(dtype) for dtype in dtypes)
            for name, dtypes in (callee_output_dtypes or {}).items()
        }
        self.callee_array_arguments = {
            str(name): frozenset(int(position) for position in positions)
            for name, positions in (callee_array_arguments or {}).items()
        }
        self.callee_inout_pairs = {
            str(name): tuple(pairs)
            for name, pairs in (callee_inout_pairs or {}).items()
        }
        self._value_types: dict[int, SSAValue] = {}
        self._infer_control_value_types()
        self._pointer_value_ids = {
            int(value.id)
            for block in self.function.blocks.values()
            for instruction in block.instrs
            for value in (*instruction.args, instruction.res)
            if value is not None
            and str(value.dtype or "").casefold() in {"ptr", "pointer"}
        }
        self._pointer_value_ids.update(
            int(value.id)
            for value in self.function.args
            if str(value.dtype or "").casefold() in {"ptr", "pointer"}
        )
        # Program: declared Sum over a tensor (broadcast_bool's mask
        # buffers).  Wrong record: a typed kernel buffer (the int64 and bool
        # registries of c_backend_llvm_ssa retype its ``ptr``) lost the
        # pointer mark, so callers' runtime ranks unified into it and its
        # dynamic extents climbed to the root as public parameters.  Rule:
        # an imported kernel's pointer argument, as its LLVM origin declares
        # it, is a raw flat buffer whatever element type it was given.
        kernel_origins = (
            self.function.metadata.get("llvm_repository_kernel") or (None, {})
        )[1] or {}
        self._pointer_value_ids.update(
            int(value.id)
            for value in self.function.args
            if (origin := kernel_origins.get(int(value.id))) is not None
            and origin[1] == "argument"
            and str(origin[2]).startswith("ptr ")
        )
        sequence_columns = set() if sequence_table is None else {
            int(column)
            for descriptor in sequence_table.sequences.values()
            for column in descriptor.column_value_ids
        }
        for value_id, value_shape in (value_shapes or {}).items():
            current = self._value_types.get(int(value_id))
            if current is None:
                continue
            if tuple(current.shape):
                # Program: ``xs = [1, 2] + [n, 8]; xs[2]`` (c264, c166,
                # c263; lane E).  Wrong record: the concat column kept its
                # operand's static shape (2,), so the entry allocated two
                # rows for four, the second append_slice reported
                # "exhausted" into an unread status, and xs[2] read past
                # the arena.  Rule: a sequence column's arena is what the
                # storage requirement proves it must hold.
                required = tuple(map(int, value_shape))
                if not (
                    int(value_id) in sequence_columns
                    and len(required) == len(tuple(current.shape))
                    and all(isinstance(item, int) for item in current.shape)
                    and math.prod(required) > math.prod(current.shape)
                ):
                    continue
            self._value_types[int(value_id)] = SSAValue(
                current.id,
                current.dtype,
                tuple(map(int, value_shape)),
                current.device,
                dict(current.accounting or {}),
            )
        for value_id, value_dtype in (value_dtypes or {}).items():
            current = self._value_types.get(int(value_id))
            if current is None:
                continue
            self._value_types[int(value_id)] = SSAValue(
                current.id,
                str(value_dtype),
                tuple(current.shape),
                current.device,
                dict(current.accounting or {}),
            )
        # Program: ``for x in (1, 5, 9): if x <= n: r += x`` (c275, c156,
        # c27; lane E).  Wrong record: a static aggregate constant (dtype
        # ``ssa.aggregate``, shape ``()``) read through element addresses had
        # no Fortran spelling and refused the whole module.  Rule, as in the
        # LLVM lane: when every use is an element address, the constant is a
        # rank-1 array of its payload's own kind and length.
        uses: dict[int, set[tuple[str, int]]] = {}
        for block in self.function.blocks.values():
            for instr in block.instrs:
                for position, argument in enumerate(instr.args):
                    uses.setdefault(int(argument.id), set()).add(
                        (str(instr.op), position)
                    )
        self._static_aggregate_constants: dict[int, tuple[Any, ...]] = {}
        for block in self.function.blocks.values():
            for instr in block.instrs:
                if instr.op not in ("Const", "const") or instr.res is None:
                    continue
                payload = instr.attributes.get("constant")
                if payload is None:
                    payload = instr.attributes.get("value")
                if not isinstance(payload, (list, tuple)) or not payload:
                    continue
                if any(isinstance(item, (list, tuple, str, bytes)) for item in payload):
                    continue
                if tuple(instr.res.shape or ()) or not uses.get(int(instr.res.id)) or any(
                    op not in {"GetElementPtr", "getelementptr"} or position != 0
                    for op, position in uses[int(instr.res.id)]
                ):
                    continue
                kind = (
                    "bool" if all(isinstance(item, bool) for item in payload)
                    else "int64" if all(isinstance(item, int) for item in payload)
                    else "float64"
                )
                self._static_aggregate_constants[int(instr.res.id)] = tuple(payload)
                self._value_types[int(instr.res.id)] = SSAValue(
                    instr.res.id, kind, (len(payload),), instr.res.device,
                    dict(instr.res.accounting or {}),
                )
        # Program: ``xs = [5, n, 2]; xs.reverse()`` (c140) and every list
        # that may grow (lane E, Fortran list growth).  Wrong record: an
        # owned-heap sequence's column is a pointer CELL holding its arena's
        # address (``ssa_heap_allocation``), but Fortran declared it as the
        # arena itself, a real(c_double) array, so ``Alloca`` and the arena
        # copy had no spelling and 86 corpus programs were refused.  Rule: a
        # heap cell, an allocation result and an owner are ``type(c_ptr)``
        # slots; elements are reached through a pointer view of the arena
        # (``t<id>_v``) refreshed whenever the cell can change.
        self._heap_elements: dict[int, str] = {}
        self._heap_owner_ids: set[int] = set()
        # Logical tensors that view an owned carrier's arena (value -> carrier).
        self._owned_views: dict[int, int] = {}
        heap_occurrences: dict[int, SSAValue] = {}
        # Returned/forwarded record pools retain their complete storage
        # descriptor even when a formal occurrence has no resident heap
        # labels. Read that same concordance view as the allocator: the
        # validate_atom_span child cells are pointers, not REAL(8) scalars.
        if sequence_table is not None:
            from .structural_concordance import storage_structure
            for descriptor in sequence_table.sequences.values():
                structure, _cell = storage_structure(
                    "sequence", sequence_table.owner, descriptor.sequence_id,
                    book=sequence_table.book,
                )
                native = dict(structure.children).get("native_storage")
                if descriptor.heap_owner_value_id is not None and (
                    native is None or native.kind == "unresolved"
                ):
                    raise FortranEmissionError(
                        "owned sequence lacks a resolved concordance native-storage view"
                    )
                if native is None:
                    continue
                for _member, member in native.children:
                    value_id = int(member.value_id)
                    if value_id not in self._value_types:
                        continue
                    if member.storage == "heap_owner":
                        if value_id in self._heap_elements:
                            raise FortranEmissionError("heap storage identity is both owner and cell")
                        self._heap_owner_ids.add(value_id)
                    elif member.storage == "heap_cell":
                        if value_id in self._heap_owner_ids:
                            raise FortranEmissionError("heap storage identity is both owner and cell")
                        element = dict(member.children)["element"]
                        prior = self._heap_elements.setdefault(value_id, str(element.dtype))
                        if prior != element.dtype:
                            raise FortranEmissionError("heap cell has conflicting descriptor element layouts")
        for value in (
            *function.args,
            *(
                candidate
                for block in function.blocks.values()
                for instruction in block.instrs
                for candidate in (*instruction.args, instruction.res)
                if candidate is not None
            ),
        ):
            accounting = value.accounting or {}
            if str(value.dtype or "").casefold() != "ptr":
                continue
            if accounting.get("heap_owner"):
                if int(value.id) in self._heap_elements:
                    raise FortranEmissionError("heap owner occurrence disagrees with storage descriptor")
                self._heap_owner_ids.add(int(value.id))
            elif accounting.get("heap_element_dtype") is not None:
                if int(value.id) in self._heap_owner_ids:
                    raise FortranEmissionError("heap cell occurrence disagrees with storage descriptor")
                element = str(accounting["heap_element_dtype"])
                prior = self._heap_elements.setdefault(int(value.id), element)
                if prior != element:
                    raise FortranEmissionError("heap cell occurrence disagrees with descriptor element layout")
            elif int(value.id) not in self._heap_elements and int(value.id) not in self._heap_owner_ids:
                continue
            heap_occurrences.setdefault(int(value.id), value)
        for value_id, occurrence in heap_occurrences.items():
            self.array_base_ids.discard(value_id)
            self._pointer_value_ids.discard(value_id)
            self._value_types[value_id] = SSAValue(
                value_id, "ptr", (), occurrence.device,
                dict(occurrence.accounting or {}),
            )
        # Owned-heap tensors (``tensor_ssa_lowering``'s Alloca under a
        # caller-owned owner), read through the audited bindings as the C
        # module lane reads them.  Program: declared ``Sum(k*x, (k, 1, n))``
        # over scalar ``n, x`` (owner, 2026-11-25: "use the owner chain").
        # Rule: (1) a logical tensor bound to a local carrier is that
        # carrier's arena over its count; (2) a value a region Call names
        # (``output_ids``) for a callee carrier (``callee_output_ids``) is a
        # pointer cell holding the arena the callee allocated on the
        # caller's owner.
        owned_bindings = dict(owned_tensor_bindings or {})
        self._owned_counts: dict[int, int] = {}
        self._caller_heap_cells: set[int] = set()
        self._owned_outputs: set[int] = set()
        for binding in owned_bindings.get(function.name, ()):
            if int(binding.data_value_id) in self._heap_elements:
                self._owned_views[int(binding.tensor_id)] = int(binding.data_value_id)
                self._owned_counts[int(binding.tensor_id)] = int(binding.count_value_id)
        for block in function.blocks.values():
            for instruction in block.instrs:
                callee_name = str(instruction.attributes.get("callee") or "")
                callee_carriers = {
                    int(binding.data_value_id): binding
                    for binding in owned_bindings.get(callee_name, ())
                }
                if instruction.op not in ("Call", "call") or not callee_carriers:
                    continue
                caller_ids = tuple(map(int, instruction.attributes.get(
                    "output_ids", ()) or ()))
                callee_ids = tuple(map(int, instruction.attributes.get(
                    "callee_output_ids", ()) or ()))
                if len(caller_ids) != len(callee_ids):
                    continue
                for caller_id, callee_id in zip(caller_ids, callee_ids):
                    binding = callee_carriers.get(callee_id)
                    if binding is None:
                        continue
                    self._heap_elements[caller_id] = str(binding.element_dtype)
                    self._caller_heap_cells.add(caller_id)
                    self.array_base_ids.discard(caller_id)
                    self._pointer_value_ids.discard(caller_id)
                    self._value_types[caller_id] = SSAValue(caller_id, "ptr", (), None, {})
        # Every heap arena value has a pointer view, refreshed wherever its
        # cell can change; ``_heap_indexed`` are those an element access
        # actually reads through.
        self._heap_views: set[int] = set(self._heap_elements)
        self._heap_indexed: set[int] = set()
        self.release_heap_owners = bool(release_heap_owners)
        self.owned_sequence_result = owned_sequence_result
        from .compiled_program_api import is_frame_workspace
        source_parameter_names = {
            int(value_id): str(name)
            for name, value_id in self.function.metadata.get("parameter_names", ())
        }
        self._frame_heap_owner_ids = {
            int(value.id) for value in self.function.args
            if int(value.id) in self._heap_owner_ids
            and is_frame_workspace(value, source_parameter_names.get(int(value.id)))
        }
        self.outputs = tuple(self._typed(value) for value in self.outputs)
        self.dynamic_array_extents = {
            int(instr.args[0].id): (
                f"extent_dynamic_{self.extent_namespace}"
                f"{int(instr.args[0].id)}"
            )
            for block in self.function.blocks.values()
            for instr in block.instrs
            if (
                (instr.attributes.get("tensor_operation") or instr.op)
                == "extent"
                and instr.args
                and int(instr.args[0].id) in self.array_base_ids
                and not self._typed(instr.args[0]).shape
            )
        }
        # A contracted Python span can deliberately remain shape-dynamic while
        # still carrying an exact rank.  Fortran assumed-size dummies preserve
        # that ABI without a descriptor, but every dimension except the last
        # needs an explicit runtime extent: ``a(n, *)`` for rank two, etc.
        indexed_ranks: dict[int, int] = {}
        for block in self.function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op in {"GetElementPtr", "getelementptr"}
                    and instruction.args
                ):
                    base_id = int(instruction.args[0].id)
                    indexed_ranks[base_id] = max(
                        indexed_ranks.get(base_id, 0),
                        len(instruction.args) - 1,
                    )
        self.dynamic_array_ranks: dict[int, int] = {
            int(value_id): int(rank)
            for value_id, rank in dict(dynamic_array_ranks or {}).items()
            if int(rank) > 0
            and int(value_id) in self.array_base_ids
            and int(value_id) in self._value_types
            and int(value_id) not in self._pointer_value_ids
            and str(
                getattr(self._value_types.get(int(value_id)), "dtype", "")
            ).casefold() not in {"ssa.aggregate", "ptr", "pointer"}
        }
        for argument in self.function.args:
            argument_id = int(argument.id)
            if argument_id not in self.array_base_ids:
                continue
            if argument_id in self._pointer_value_ids:
                # Raw pointer formals are flat C-interoperable assumed-size
                # arrays. Their indexed span is governed by the explicit
                # scalar dimensions already present in the helper signature;
                # inventing a second extent ABI here makes internal helpers
                # leak synthetic storage parameters toward the root.
                continue
            self.dynamic_array_ranks[argument_id] = max(
                1,
                self.dynamic_array_ranks.get(argument_id, 0),
                indexed_ranks.get(argument_id, 0),
                len(tuple(self._typed(argument).shape or ())),
                int((argument.accounting or {}).get("program_abi_rank", 0)),
                int((argument.accounting or {}).get("ssa_call_rank", 0)),
            )
        self.dynamic_array_leading_extents = {
            value_id: (
                (self.dynamic_array_extents[value_id],)
                if rank == 1 and value_id in self.dynamic_array_extents
                else tuple(
                    f"extent_dynamic_{self.extent_namespace}{value_id}_{axis}"
                    for axis in range(1, rank + 1)
                )
            )
            for value_id, rank in self.dynamic_array_ranks.items()
            if (
                rank > 0
                and not tuple(
                    self._value_types[value_id].shape
                    if value_id in self._value_types
                    else ()
                )
            )
        }
        # c639: setdefault's selected child column is a GEP view of one
        # pool row. Its descriptor already names that row's capacity (the
        # pool stride). Publishing a new extent for the local view leaked
        # an unbindable helper dimension to the public caller. Preserve the
        # descriptor's exact scalar extent at this signature writer instead.
        self._local_sequence_extent_expressions: set[str] = set()
        self._extent_scalar_ids: set[int] = set()
        defined_ids = {int(argument.id) for argument in self.function.args} | {
            int(instruction.res.id)
            for block in self.function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        if sequence_table is not None:
            address_results = {
                int(instruction.res.id)
                for block in self.function.blocks.values()
                for instruction in block.instrs
                if instruction.op in {"GetElementPtr", "getelementptr"}
                and instruction.res is not None
                and instruction.attributes.get("aggregate_index") is None
            }
            capacity_by_column: dict[int, int] = {}
            for descriptor in sequence_table.sequences.values():
                capacity_id = int(descriptor.capacity_value_id)
                capacity = self._value_types.get(capacity_id)
                if (
                    capacity is None or tuple(capacity.shape or ())
                    or capacity_id not in defined_ids
                ):
                    continue
                columns = tuple(zip(
                    descriptor.column_value_ids, descriptor.column_shapes,
                ))
                if descriptor.live_flags_value_id is not None:
                    columns = (*columns, (descriptor.live_flags_value_id, ()))
                for column, row_shape in columns:
                    column_id = int(column)
                    if (
                        column_id not in address_results or tuple(row_shape)
                        or self.dynamic_array_ranks.get(column_id) != 1
                    ):
                        continue
                    incumbent = capacity_by_column.setdefault(column_id, capacity_id)
                    if incumbent != capacity_id:
                        raise ValueError(
                            f"sequence view {column_id} has conflicting capacity identities"
                        )
                    extent = f"int({_name(capacity)}, c_int)"
                    self._extent_scalar_ids.add(capacity_id)
                    self._local_sequence_extent_expressions.add(extent)
                    self.dynamic_array_leading_extents[column_id] = (extent,)
                    if column_id in self.dynamic_array_extents:
                        self.dynamic_array_extents[column_id] = extent
        # A runtime-sized rank-1 tensor's extent is its dynamic descriptor's
        # element count, an SSA value of this frame (``tensor_ssa_lowering``),
        # exactly as the sequence capacity above: never a host-supplied
        # extent the program computes itself (the declared Sum's index axis).
        # An owned carrier's extent is its Alloca's count, so a kernel's
        # array dummy is sized by the arena it receives.
        def counted_extent(count_id: int) -> str:
            self._extent_scalar_ids.add(int(count_id))
            extent = (
                f"int({_name(SSAValue(int(count_id), 'int32', ()))}, c_int)"
            )
            self._local_sequence_extent_expressions.add(extent)
            return extent

        for descriptor in self.tensor_table.tensors.values():
            tensor_id = int(descriptor.tensor_id)
            count_id = descriptor.element_count_value_id
            if (
                descriptor.metadata_state == "dynamic"
                and count_id is not None
                and int(count_id) in defined_ids
                and self.dynamic_array_ranks.get(tensor_id) == 1
                and tensor_id not in self._owned_views
                and tensor_id not in self._caller_heap_cells
            ):
                extent = counted_extent(int(count_id))
                self.dynamic_array_leading_extents[tensor_id] = (extent,)
                if tensor_id in self.dynamic_array_extents:
                    self.dynamic_array_extents[tensor_id] = extent
        for tensor_id, carrier_id in self._owned_views.items():
            count_id = self._owned_counts.get(tensor_id)
            if count_id is not None and int(count_id) in defined_ids:
                self.dynamic_array_leading_extents[carrier_id] = (
                    counted_extent(int(count_id)),
                )
        self._propagate_phi_dynamic_ranks()
        self._field_reference_phis = {
            int(instruction.res.id): tuple(int(value.id) for value in instruction.args)
            for block in self.function.blocks.values() for instruction in block.instrs
            if instruction.op == "Phi" and instruction.res is not None
            and (instruction.res.accounting or {}).get("record_field_reference")
        }
        self._field_reference_targets = {
            value_id for incoming in self._field_reference_phis.values() for value_id in incoming
        }
        self.runtime_sized_ids = {
            int(value_id) for value_id, rank in dict(
                dynamic_array_ranks or {}
            ).items()
            if int(rank) > 0
        }
        self._adopt_runtime_extent_aliases(dict(dynamic_extent_aliases or {}))
        self.shortfalls: list[FortranShortfall] = []
        # Dangling operands (consumed, never produced, not a formal) emit as
        # undeclared symbols gfortran rejects late and cryptically -- the
        # observed shape is an elided loop body whose carried value survived
        # in a Phi. Say it here, at the layer that knows, instead of letting
        # a completeness claim stand over a program that cannot compile.
        produced_ids = {int(argument.id) for argument in self.function.args}
        for block in self.function.blocks.values():
            for instruction in block.instrs:
                if instruction.res is not None:
                    produced_ids.add(int(instruction.res.id))
        for block in self.function.blocks.values():
            for instruction in block.instrs:
                operands = list(instruction.args)
                operands.extend(
                    value
                    for _, value in (
                        instruction.attributes.get("incoming") or ()
                    )
                    if hasattr(value, "id")
                )
                for operand in operands:
                    if int(operand.id) not in produced_ids:
                        self.shortfalls.append(FortranShortfall(
                            str(instruction.op),
                            str(block.name),
                            f"operand {int(operand.id)} is consumed but "
                            "never produced (dangling SSA identity; the "
                            "observed cause is an elided loop body whose "
                            "carried value survived in a Phi)",
                        ))
        for descriptor in self.tensor_table.tensors.values():
            if descriptor.metadata_state == "unresolved":
                self.shortfalls.append(FortranShortfall(
                    "ssa_tensor_table",
                    "entry",
                    "tensor metadata is unresolved before target emission: "
                    f"tensor_id={descriptor.tensor_id}, "
                    f"data_value_id={descriptor.data_value_id}",
                ))
            elif descriptor.metadata_state == "dynamic":
                self.array_base_ids.add(int(descriptor.data_value_id))
                self.array_base_ids.add(int(descriptor.shape_value_id))
                if descriptor.strides_value_id is not None:
                    self.array_base_ids.add(int(descriptor.strides_value_id))
        self._branch_targets: set[str] = set()
        # Single-use temporaries are substituted into their consumer so one SSA
        # chain becomes one Fortran array expression.  Emitting a statement per
        # step would materialise an array temporary per step, turning a fused
        # traversal into N passes over memory — which is precisely the cost the
        # whole-array form exists to avoid.
        self._inlined: dict[int, str] = {}
        self._use_sites: dict[int, list[tuple[str, int]]] = {}
        self._locals: dict[int, SSAValue] = {}
        # Scalar cells binding a callee's declared-but-unconsumed output
        # slots at a call site: identifier -> Fortran kind.  Named per
        # callsite/position, so they can never collide with ``t{id}`` locals.
        self._discard_declarations: dict[str, str] = {}
        self._discard_array_declarations: dict[str, SSAValue] = {}
        self._phi_targets: dict[str, list[tuple[str, SSAValue, SSAValue]]] = {}
        self._loop_variables: list[str] = []
        # Values emitted as part of a multi-instruction group (a region call,
        # an indexed store) rather than one at a time.
        self._consumed: set[int] = set()
        self._address_producers: dict[int, tuple[SSAValue, tuple[SSAValue, ...]]] = {}
        self._mutated_arrays: set[int] = set()
        self._producers: dict[int, Instr] = {}
        # Collection value id -> the induction that indexes it.
        self._collections: dict[int, SSAValue] = {}

    def _adopt_runtime_extent_aliases(self, aliases: Mapping[int, int]) -> None:
        """A runtime-sized value takes the extents of the value it aliases.

        ``aliases`` (``_runtime_extent_aliases``) maps an elementwise result
        to its extent operand and a call result to the caller actual whose
        extents the callee's result takes.  The value becomes an array of
        that source's rank whose dimensions ARE the source's extent symbols:
        no new extent crosses the ABI, and the declaration is never scalar.
        """

        formal_ids = {int(value.id) for value in self.function.args}
        adopted: set[int] = set()
        changed = True
        while changed:
            changed = False
            for value_id, source_id in aliases.items():
                value_id, source_id = int(value_id), int(source_id)
                # A local (``t2 = region_0(...)`` fed on to a reducing
                # region) may already hold extent symbols of its own, which
                # no caller supplies; its alias's symbols replace them.
                if value_id in adopted or (
                    value_id in self.dynamic_array_ranks
                    and value_id in formal_ids
                ):
                    continue
                extents = self.dynamic_array_leading_extents.get(source_id)
                if source_id not in self.dynamic_array_ranks or not extents:
                    continue
                adopted.add(value_id)
                self.dynamic_array_ranks[value_id] = (
                    self.dynamic_array_ranks[source_id]
                )
                self.dynamic_array_leading_extents[value_id] = extents
                self.array_base_ids.add(value_id)
                changed = True

    def _emit_runtime_extent_checks(self, instr: Instr, body: list[str]) -> None:
        """Refuse disagreeing runtime extents before an elementwise result.

        Fortran's whole-array assignment does not check conformance; two
        runtime-sized operands of different lengths would read past the
        shorter one.  Python raises a broadcast error there, and the planner
        states no runtime broadcast, so a mismatch stops with code 77."""

        from .ssa_llvm_backend import _elementwise_extent_operand

        source = _elementwise_extent_operand(instr)
        if source is None:
            return
        expected = self.dynamic_array_leading_extents.get(int(source.id))
        if not expected:
            return
        conditions = []
        for argument in instr.args:
            extents = self.dynamic_array_leading_extents.get(int(argument.id))
            if argument is source or not extents:
                continue
            conditions.extend(
                f"{have} /= {want}"
                for have, want in zip(extents, expected)
                if have != want
            )
        if conditions:
            body.append(
                f"    if ({' .or. '.join(dict.fromkeys(conditions))}) "
                "error stop 77"
            )

    def _propagate_phi_dynamic_ranks(self) -> None:
        """Carry dynamic-array rank through Phi chains, to a fixed point.

        A dynamic-extent array carries rank in ``dynamic_array_ranks`` with
        an EMPTY static shape, so the shape-tuple propagation in
        ``_infer_control_value_types`` never sees it. A phi over such a
        value is that array's loop-carried identity: give the phi the same
        rank and alias the SAME extent symbols (the latch copy requires
        equal extents anyway). Without this the phi declares scalar and
        gfortran rejects the latch copy with "incompatible ranks".
        """

        changed = True
        while changed:
            changed = False
            for block in self.function.blocks.values():
                for instr in block.instrs:
                    if instr.op not in ("Phi", "phi") or instr.res is None:
                        continue
                    result_id = int(instr.res.id)
                    if result_id in self.dynamic_array_ranks:
                        continue
                    if (
                        result_id in self._pointer_value_ids
                        or str(self._typed(instr.res).dtype or "").casefold()
                        == "ssa.aggregate"
                    ):
                        continue
                    candidates = list(instr.args)
                    candidates.extend(
                        value
                        for _, value in (
                            instr.attributes.get("incoming") or ()
                        )
                        if hasattr(value, "id")
                    )
                    dynamic = next(
                        (
                            value for value in candidates
                            if int(value.id) in self.dynamic_array_ranks
                        ),
                        None,
                    )
                    if dynamic is None:
                        continue
                    source_id = int(dynamic.id)
                    self.dynamic_array_ranks[result_id] = (
                        self.dynamic_array_ranks[source_id]
                    )
                    extents = self.dynamic_array_leading_extents.get(
                        source_id
                    )
                    if extents is not None:
                        self.dynamic_array_leading_extents[result_id] = extents
                    self.array_base_ids.add(result_id)
                    changed = True

    def _prefer_value_type(self, value: SSAValue) -> bool:
        """Retain the richest known type for one SSA identity."""

        current = self._value_types.get(int(value.id))
        if current is None or (
            not tuple(current.shape) and tuple(value.shape)
        ):
            self._value_types[int(value.id)] = value
            return True
        return False

    def _typed(self, value: SSAValue) -> SSAValue:
        return self._value_types.get(int(value.id), value)

    def _infer_control_value_types(self) -> None:
        """Propagate resident arena rank through aggregate calls and Phis."""

        for value in (*self.function.args, *self.outputs):
            self._prefer_value_type(value)
        for block in self.function.blocks.values():
            for instr in block.instrs:
                for value in instr.args:
                    self._prefer_value_type(value)
                if instr.res is not None:
                    self._prefer_value_type(instr.res)

        # An indexed load has the element dtype of its address base even when
        # the structural linker left the load occurrence itself untyped.
        for block in self.function.blocks.values():
            address_bases: dict[int, SSAValue] = {}
            for instr in block.instrs:
                if (
                    instr.op in {"GetElementPtr", "getelementptr"}
                    and instr.res is not None
                    and instr.args
                    and instr.attributes.get("aggregate_index") is None
                ):
                    address_bases[int(instr.res.id)] = self._typed(instr.args[0])
                elif (
                    instr.op in {"Load", "load"}
                    and instr.res is not None
                    and instr.args
                    and int(instr.args[0].id) in address_bases
                ):
                    base = address_bases[int(instr.args[0].id)]
                    current = self._typed(instr.res)
                    self._value_types[int(instr.res.id)] = SSAValue(
                        instr.res.id,
                        base.dtype or current.dtype,
                        tuple(current.shape),
                        base.device or current.device,
                        {
                            **dict(current.accounting or {}),
                            **dict(base.accounting or {}),
                        },
                    )

        # A region result paired with an input denotes that input's arena.
        for block in self.function.blocks.values():
            calls: dict[int, tuple[str, Sequence[SSAValue]]] = {}
            addresses: dict[int, tuple[str, Sequence[SSAValue], int]] = {}
            for instr in block.instrs:
                if (
                    instr.op in ("Call", "call")
                    and instr.res is not None
                    and instr.attributes.get("result_convention")
                    == "ssa.aggregate"
                ):
                    calls[instr.res.id] = (
                        str(instr.attributes.get("callee") or ""),
                        instr.args,
                    )
                elif (
                    instr.op == "GetElementPtr"
                    and instr.res is not None
                    and instr.args
                    and instr.args[0].id in calls
                ):
                    position = instr.attributes.get("aggregate_index")
                    if position is not None:
                        callee, arguments = calls[instr.args[0].id]
                        addresses[instr.res.id] = (
                            callee,
                            arguments,
                            int(position),
                        )
                elif (
                    instr.op in ("Load", "load")
                    and instr.res is not None
                    and instr.args
                    and instr.args[0].id in addresses
                ):
                    callee, arguments, output_index = addresses[
                        instr.args[0].id
                    ]
                    contract_outputs = self.callee_outputs.get(callee, ())
                    if output_index < len(contract_outputs):
                        contract = contract_outputs[output_index]
                        current = self._typed(instr.res)
                        self._value_types[instr.res.id] = SSAValue(
                            instr.res.id,
                            contract.dtype or current.dtype,
                            tuple(contract.shape or current.shape),
                            contract.device or current.device,
                            {
                                **dict(current.accounting or {}),
                                **dict(contract.accounting or {}),
                            },
                        )
                    for input_index, paired_output in self.callee_inout_pairs.get(
                        callee, ()
                    ):
                        if (
                            int(paired_output) == output_index
                            and int(input_index) < len(arguments)
                        ):
                            source = self._typed(arguments[int(input_index)])
                            self._value_types[instr.res.id] = SSAValue(
                                instr.res.id,
                                source.dtype,
                                tuple(source.shape),
                                source.device,
                                dict(source.accounting),
                            )

        # Loop-carried values can form Phi chains, so settle to a fixed point.
        changed = True
        while changed:
            changed = False
            for block in self.function.blocks.values():
                for instr in block.instrs:
                    if instr.op not in ("Phi", "phi") or instr.res is None:
                        continue
                    candidates = [self._typed(value) for value in instr.args]
                    candidates.extend(
                        self._typed(value)
                        for _, value in (instr.attributes.get("incoming") or ())
                    )
                    shaped = next(
                        (value for value in candidates if tuple(value.shape)),
                        None,
                    )
                    if shaped is None or tuple(self._typed(instr.res).shape):
                        continue
                    self._value_types[instr.res.id] = SSAValue(
                        instr.res.id,
                        shaped.dtype,
                        tuple(shaped.shape),
                        shaped.device,
                        dict(shaped.accounting),
                    )
                    changed = True

    # -- expression construction ------------------------------------------
    def _operand(self, value: SSAValue) -> str:
        inlined = self._inlined.get(value.id)
        if inlined is None and int(value.id) in self._owned_views:
            return self._owned_arena(int(value.id))
        return inlined if inlined is not None else _name(value)

    def _owned_arena(self, value_id: int) -> str:
        """An owned tensor's elements: its carrier's arena over its count."""

        carrier = _name(SSAValue(self._owned_views[int(value_id)], "ptr", ()))
        count = self._owned_counts.get(int(value_id))
        if count is None:
            return f"{carrier}_v"
        return f"{carrier}_v(1:int({self._operand(SSAValue(count, 'int32', ()))}, c_int))"

    def _call_operand(self, value: SSAValue, *, array_expected: bool, formal: SSAValue | None) -> str:
        """Render one call operand, folding a repository address to a section.

        SSA represents a selected nested row as ``GetElementPtr(child, off)``.
        Fortran has no first-class pointer arithmetic, but an array element or
        section is a valid actual argument for an assumed-size dummy.  Folding
        the address here preserves the same caller-owned storage ABI without a
        temporary copy or runtime object.
        """

        # An append helper takes the mutable pointer cell so growth can replace
        # the allocation. An ordinary numeric array formal takes its elements.
        if (formal is not None and formal.dtype == "ptr" and int(value.id) in self._heap_elements
                and (formal.accounting or {}).get("heap_element_dtype") is not None):
            return self._operand(value)
        if array_expected:
            producer = self._address_producers.get(int(value.id))
            if producer is not None:
                collection, positions = producer
                self._consumed.add(int(value.id))
                subscripts = ", ".join(
                    (
                        f"{self._operand(position)} + 1"
                        if str(self._typed(position).dtype) in _INTEGER_DTYPES
                        else f"int({self._operand(position)}) + 1"
                    )
                    for position in positions
                )
                if len(positions) == 1 and (
                    collection.accounting or {}
                ).get("heap_owner_value_id") is not None:
                    # An owned child row is a GEP into a flat heap pointer
                    # array. Fortran forbids scalar-element sequence
                    # association for a pointer array actual; the exact tail
                    # section retains its rank and aliases the same storage.
                    return f"{self._indexed_base(collection)}({subscripts}:)"
                return f"{self._indexed_base(collection)}({subscripts})"
            if int(value.id) in self._heap_elements:
                # An owned-heap carrier (``tensor_ssa_lowering``'s Alloca):
                # the kernel's array dummy receives its arena, as the C and
                # LLVM lanes pass it, never the pointer cell.
                return self._indexed_base(value)
        return self._operand(value)

    def _collect_use_sites(self) -> None:
        for block in self.function.blocks.values():
            for index, instr in enumerate(block.instrs):
                for argument in instr.args:
                    self._use_sites.setdefault(argument.id, []).append(
                        (block.name, index)
                    )

    def _may_inline(self, instr: Instr, block: BasicBlock) -> bool:
        """Whether this result can be folded into its consumer.

        Only a value used exactly once, inside the same block, and not visible
        outside the subroutine may be substituted.  Crossing a block boundary
        would move the computation across control flow.
        """

        result = instr.res
        # A shaped constant must remain an array designator.  Scalar
        # assignment can initialise it compactly, whereas substituting the
        # literal into a pointer/assumed-size call argument loses its rank.
        # The occurrence shape alone is not the authority: an empty-sequence
        # seed (``x = []``) records shape () while the DECLARED view carries
        # rank from the callee's sequence formal, so consult the typed view
        # and the array-base table too.
        if instr.op in ("Const", "const") and (
            tuple(result.shape)
            or tuple(self._typed(result).shape or ())
            or int(result.id) in self.array_base_ids
        ):
            return False
        if result.id in self._bound_ids or result.id in self._extent_scalar_ids:
            return False
        if instr.op in ("Phi", "phi"):
            return False
        uses = self._use_sites.get(result.id, ())
        if len(uses) != 1:
            return False
        if uses[0][0] != block.name:
            return False
        if instr.op in ("Load", "load") and self._written_between(
            instr, block, uses[0][1],
        ):
            # Program: ``t = xs[0]; xs[0] = xs[1]; xs[1] = t`` in a callee
            # (corpus c187).  Wrong record: the read of ``xs[0]`` was folded
            # into its consumer, a call placed after the call that writes
            # ``xs[0]``, so it read the new row.  Rule: a load is not moved
            # past a store or a call.
            return False
        return not self._is_subscripted_by(result, uses[0])

    def _written_between(
        self, instr: Instr, block: BasicBlock, use_position: int,
    ) -> bool:
        """Whether memory may be written between ``instr`` and its use."""

        positions = [
            position for position, candidate in enumerate(block.instrs)
            if candidate is instr
        ]
        if len(positions) != 1:
            return True
        return any(
            candidate.op in ("Store", "store", "Call", "call")
            for candidate in block.instrs[positions[0] + 1:use_position]
        )

    def _is_subscripted_by(
        self, value: SSAValue, use: tuple[str, int]
    ) -> bool:
        """Whether this value's one consumer will subscript it.

        Fortran subscripts an array designator, never an arbitrary
        expression: ``(a + b)(1, :)`` is a syntax error.  So a value that its
        consumer has to index -- to take a section, or to conform a shape by
        indexing an extent-one dimension away -- must stay a named temporary
        even though it is used once.  Inlining it would be a folding
        optimisation that produces source no compiler accepts.
        """

        block_name, position = use
        block = self.function.blocks.get(block_name)
        if block is None or position >= len(block.instrs):
            return False
        consumer = block.instrs[position]
        operation = (
            consumer.attributes.get("tensor_operation") or consumer.op
        )
        if operation in (
            "slice", "gather", "scatter", "index_set", "pad", "cumsum",
            "repeat",
        ):
            return True
        if (operation in {"GetElementPtr", "getelementptr"}
                and consumer.args and int(consumer.args[0].id) == int(value.id)):
            # id_space.compose's ')' glyph is string_token value 3 with
            # declared arena shape (1,). Its sole consumer indexes that arena.
            # Inlining the token produced a literal as the Store destination.
            # The exact address-base edge requires a named designator, even
            # when the literal producer is not spelled Const.
            return True
        if consumer.res is None:
            return False
        if (
            operation in _SHAPE_CHANGING_BINARY
            and len(consumer.res.shape) > 2
        ):
            # A batched matmul indexes each operand per batch element.
            return True
        # An elementwise operand of a different shape is conformed by
        # indexing (a broadcast) rather than by an intrinsic call.
        if operation in _BINARY and operation not in _SHAPE_CHANGING_BINARY:
            shape = tuple(value.shape)
            result_shape = tuple(consumer.res.shape)
            if shape and shape != result_shape:
                return True
        return False

    def _structural(
        self, instr: Instr, args: list[str], op: str | None = None
    ) -> str | None:
        """Shape-and-layout ops, as native Fortran array expressions.

        These are not elementwise, so they are absent from the intrinsic
        tables; Fortran still says all of them directly -- array sections,
        array constructors, ``reshape``. Anything whose Fortran form would
        depend on a memory layout this emitter cannot confirm returns None and
        is reported as a shortfall rather than guessed at.
        """

        # The precompile lowering wraps ops in Handler.Call and records the
        # canonical name under "tensor_operation"; the tape JIT builds the
        # instruction with that name as its opcode directly. Both name the
        # same operation, so both resolve here rather than in two emitters.
        operation = instr.attributes.get("tensor_operation") or op or instr.op
        if instr.res is None:
            return None
        attributes = instr.attributes
        shape = instr.res.shape
        rank = len(shape)

        if operation in (
            "cpu", "detach", "tolist", "clone", "copy", "contiguous",
        ) and len(args) == 1:
            # These operations cross Python/backend representation boundaries.
            # Inside an already-resident Fortran program the value is in its
            # target representation, so the numerical value is unchanged.
            return args[0]

        if (
            operation
            in {"double", "float", "int", "long", "long_cast", "to_dtype"}
            and len(args) == 1
        ):
            requested = str(
                attributes.get("dtype")
                or attributes.get("target_dtype")
                or operation
            ).lower()
            if requested in {"double", "float", "float32", "float64"}:
                kind = "c_float" if requested in {"float", "float32"} else "c_double"
                return f"real({args[0]}, {kind})"
            if requested in {"int", "int32", "long", "long_cast", "int64"}:
                kind = (
                    "c_int64_t"
                    if requested in {"long", "long_cast", "int64"}
                    else "c_int32_t"
                )
                return f"int({args[0]}, {kind})"
            return None

        if operation == "boolean_mask_select" and len(args) == 2:
            return f"pack({args[0]}, {args[1]})"

        reduction_axis = attributes.get("dim", attributes.get("axis"))
        if operation == "extent" and len(args) == 1:
            # Control lowering can refer to a resident collection through a
            # scalar-shaped SSA spelling even when the same value identity
            # has a ranked definition at the function boundary or across a
            # region call.  Rank inference has already unified those
            # identities; consult it here instead of the lossy occurrence.
            source_rank = len(self._typed(instr.args[0]).shape)
            dim = int(attributes.get("dim", 0))
            dynamic_extent = self.dynamic_array_extents.get(
                int(instr.args[0].id)
            )
            if attributes.get("extent_kind") == "numel":
                if source_rank > 0:
                    return f"size({args[0]})"
                if dynamic_extent is not None:
                    return dynamic_extent
                return None
            if source_rank == 0 and dim == 0 and dynamic_extent is not None:
                return dynamic_extent
            if source_rank == 0 or not (-source_rank <= dim < source_rank):
                return None
            return f"size({args[0]}, {(dim % source_rank) + 1})"
        if (
            operation in _REDUCTION
            and reduction_axis is not None
            and len(args) == 1
        ):
            # Fortran reduces along one dimension natively. Arrays are
            # declared in SSA dimension order, so the axis needs no
            # translation; sum(a, dim=k) drops that dimension, and keepdim
            # asks for it back as an extent of one.
            source_rank = len(instr.args[0].shape)
            if isinstance(reduction_axis, (tuple, list)):
                if len(reduction_axis) != 1:
                    return None
                reduction_axis = reduction_axis[0]
            axis = (int(reduction_axis) % source_rank) + 1
            reduced = _REDUCTION[operation].format(
                f"{args[0]}, dim={axis}"
            )
            if len(shape) == source_rank:
                if source_rank == 1:
                    return f"[{reduced}]"
                extents = ", ".join(str(int(size)) for size in shape)
                return f"reshape({reduced}, [{extents}])"
            return reduced

        if (
            operation in _REDUCTION
            and len(args) == 1
            and len(instr.args[0].shape) == 0
            # A runtime-sized span (rank stated, extents at the call) is an
            # explicit-shape array here, not a scalar: ``(x * y).sum()``.
            and not int((instr.args[0].accounting or {}).get("program_abi_rank") or 0)
        ):
            # Reducing a scalar is the identity.  NumPy permits it (and may
            # retain a singleton result shape); Fortran's reduction
            # intrinsics require an array argument, while scalar assignment
            # already broadcasts into a singleton destination.
            return args[0]

        if operation in (
            "reshape", "view", "flatten", "squeeze", "unsqueeze",
        ) and len(args) == 1:
            # A reshape is defined by row-major element order, but Fortran
            # traverses column-major, so both ends need stating.
            #
            # Destination: ORDER=[n..1] makes the last dimension vary
            # fastest, which is the row-major fill.
            #
            # Source: a rank>1 operand's Fortran element order is
            # column-major, which is *not* the order the reshape reads it
            # in. Reversing its dimensions first yields an array whose
            # column-major traversal is the operand's row-major traversal.
            # For a rank-1 operand the two coincide and this collapses away.
            source = args[0]
            source_shape = tuple(instr.args[0].shape)
            source_rank = len(source_shape)
            if rank == 0:
                if source_rank == 0:
                    return source
                indices = ", ".join("1" for _ in source_shape)
                return f"{source}({indices})"
            if source_rank == 0:
                source = f"[{source}]"
            if source_rank > 1:
                reversed_extents = ", ".join(
                    str(int(size)) for size in reversed(source_shape)
                )
                source_order = ", ".join(
                    str(value) for value in range(source_rank, 0, -1)
                )
                source = (
                    f"reshape({source}, [{reversed_extents}], "
                    f"order=[{source_order}])"
                )
            if rank <= 1:
                return f"reshape({source}, [{_element_count(shape)}])"
            extents = ", ".join(str(int(size)) for size in shape)
            order = ", ".join(str(value) for value in range(rank, 0, -1))
            return f"reshape({source}, [{extents}], order=[{order}])"

        if operation in ("broadcast_to", "expand") and len(args) == 1:
            source_shape = tuple(instr.args[0].shape)
            target_shape = tuple(shape)
            if source_shape == target_shape:
                return args[0]
            return _broadcast(args[0], source_shape, target_shape)

        if operation == "repeat" and len(args) == 1:
            source_shape = tuple(map(int, instr.args[0].shape))
            target_shape = tuple(map(int, shape))
            if len(source_shape) != len(target_shape):
                return None
            raw_repeats = attributes.get("repeats", 1)
            dim = attributes.get("dim")
            if dim is not None and not isinstance(raw_repeats, (tuple, list)):
                repeat_counts = [1] * rank
                repeat_counts[int(dim) % rank] = int(raw_repeats)
            else:
                repeat_counts = list(map(int, (
                    raw_repeats
                    if isinstance(raw_repeats, (tuple, list))
                    else (raw_repeats,)
                )))
                if len(repeat_counts) != rank:
                    return None
            if any(count <= 0 for count in repeat_counts):
                return None
            if any(
                target != source * count
                for source, target, count in zip(
                    source_shape, target_shape, repeat_counts
                )
            ):
                return None
            subscripts = []
            for source_extent, target_extent, count in zip(
                source_shape, target_shape, repeat_counts
            ):
                if count == 1:
                    subscripts.append(":")
                    continue
                index = self._loop_variable()
                subscripts.append(
                    f"[(mod({index} - 1, {source_extent}) + 1, "
                    f"{index} = 1, {target_extent})]"
                )
            return f"{args[0]}({', '.join(subscripts)})"

        if operation in {
            "Fill", "fill", "zeros", "zeros_like", "empty", "empty_like",
            "ones", "ones_like", "full", "full_like",
        }:
            # Handler.Fill is the compiler's backend-neutral span operation.
            # The result storage is already declared (or supplied by the
            # caller when it is public), so initialization is one scalar
            # whole-array assignment, never an element constructor.
            default = 1 if operation in {"ones", "ones_like"} else 0
            fill = attributes.get("fill_value", attributes.get("value", default))
            if fill is None:
                return None
            if instr.res.dtype in ("float64", "float32", "double"):
                fill = float(fill)
            return _literal(fill)

        if operation == "arange":
            start = int(attributes.get("start", 0))
            step = int(attributes.get("step", 1))
            index = self._loop_variable()
            if "end" not in attributes:
                # ``arange(count)`` with a runtime count (a declared Sum's
                # index axis, ``tensor_ssa_lowering``'s dynamic descriptor):
                # its one operand IS the end, read at run time.
                if len(args) != 1 or start != 0 or step != 1:
                    return None
                return f"[({index}, {index} = 0, int({args[0]}) - 1)]"
            end = int(attributes["end"])
            # An implied-do array constructor: the Fortran form of arange,
            # with no materialised element list regardless of length.
            return (
                f"[({index}, {index} = {start}, {end - 1}, {step})]"
            )

        if operation == "slice" and attributes.get("slice_kind") == "index_select":
            # A gather. Fortran applies a vector subscript along one
            # dimension directly, so no loop and no temporary are needed.
            if len(args) != 2:
                return None
            source = instr.args[0]
            source_rank = len(source.shape)
            dim = int(attributes.get("dim", 0)) % source_rank
            subscripts = [":"] * source_rank
            # SSA indices are 0-based; Fortran subscripts start at 1.
            subscripts[dim] = f"{args[1]} + 1"
            return f"{args[0]}({', '.join(subscripts)})"

        if operation == "slice":
            if attributes.get("slice_kind") != "axis" or len(args) != 1:
                return None
            source = instr.args[0]
            source_rank = len(source.shape)
            dim = int(attributes.get("dim", 0))
            start = int(attributes.get("start", 0))
            step = int(attributes.get("step", 1))
            count = int(attributes.get("count", 1))
            # Arrays are declared in SSA dimension order (see dims() in
            # emit()), so Fortran subscript k+1 is SSA dim k.
            axis = (dim % source_rank) + 1
            subscripts = [":"] * source_rank
            if count == 1 and rank == source_rank - 1:
                # A single index drops the rank, matching the result shape.
                subscripts[axis - 1] = str(start + 1)
            else:
                stop = start + count * step
                subscripts[axis - 1] = (
                    f"{start + 1}:{stop}:{step}" if step != 1
                    else f"{start + 1}:{stop}"
                )
            return f"{args[0]}({', '.join(subscripts)})"

        if operation == "permute":
            # The permutation's record is AbstractTensor's own: the tape writes
            # params={"perm": ...} (abstraction_methods/reshape.py), and
            # precompile_to_ssa copies a FusedProgram step's attrs onto the
            # instruction unchanged. Reading only "dims" refused every
            # transpose of a captured backward graph (the matmul VJP of the
            # palette scorer, perm=[1, 0]: "no Fortran intrinsic or expression
            # is registered"). "dims" is still what c_primitive_program
            # renames it to; both name the one value, as fortran_jit_backend
            # and c_backend_llvm_ssa already read it.
            dims = list(attributes.get("perm", attributes.get("dims")) or ())
            if len(dims) != rank or sorted(dims) != list(range(rank)):
                return None
            # RESHAPE fills the result so that its dimension ORDER(k) takes
            # the source's k-th dimension; for a permutation that makes ORDER
            # the inverse of the requested dims. Arrays are declared in SSA
            # dimension order, so this is a plain 1-based inverse with no
            # reversal.
            inverse = [0] * rank
            for position, source_dim in enumerate(dims):
                inverse[source_dim] = position + 1
            order = ", ".join(str(value) for value in inverse)
            extents = ", ".join(str(int(size)) for size in shape)
            return f"reshape({args[0]}, [{extents}], order=[{order}])"

        if operation in ("transpose", "swapaxes") and len(args) == 1:
            source_rank = len(self._typed(instr.args[0]).shape)
            dim0 = int(attributes.get("dim0", attributes.get("axis1", 0)))
            dim1 = int(attributes.get("dim1", attributes.get("axis2", 1)))
            if source_rank == 2 and {dim0 % 2, dim1 % 2} == {0, 1}:
                return f"transpose({args[0]})"

        return None

    def _is_logical(self, value: SSAValue) -> bool:
        """Whether this value's *emitted* expression is LOGICAL.

        The declared dtype alone is not enough. A value can be recorded as
        ``bool`` and still be produced by arithmetic -- numpy makes no
        distinction, so ``mask + 0`` keeps the boolean dtype while plainly
        being a number. Emitting MERGE against that gives a non-LOGICAL mask,
        which Fortran rejects. An inlined value's real type is decided by the
        instruction that produced it.
        """

        value = self._typed(value)
        producer = self._producers.get(value.id)
        if producer is not None and value.id in self._inlined:
            operation = (
                producer.attributes.get("tensor_operation") or producer.op
            )
            # An explicitly bitwise producer remains numeric even when the
            # source expression is consumed through Python truthiness.  The
            # control lowering can consequently record its surrounding value
            # as bool, but Fortran must still spell ``not(mask)`` as
            # ``mask == 0`` and ``logical_and(mask, flag)`` as
            # ``mask /= 0 .and. flag``.  Overloaded And/Or/Xor make the same
            # decision from their operands.
            if operation in {
                "bitand", "bitor", "bitxor", "shl", "shr",
                "And", "Or", "Xor",
            }:
                return self._instruction_is_logical(producer)
        # LLVM's i1 is intrinsically a logical value.  Check the recorded
        # scalar kind before examining an inlined producer: an imported
        # ``fcmp`` is represented as an ordinary Call and would otherwise be
        # misclassified merely because its expression was inlined.
        if str(getattr(value, "dtype", "") or "") in _LOGICAL_DTYPES:
            return True
        if producer is not None and value.id in self._inlined:
            operation = (
                producer.attributes.get("tensor_operation") or producer.op
            )
            if producer.op in ("Const", "const"):
                return self._instruction_is_logical(producer)
            if operation in _SHAPE_ONLY and producer.args:
                return self._is_logical(producer.args[0])
            if (
                operation in _COMPARISON
                or operation in _LOGICAL_BINARY
                or operation in _LOGICAL_RESULT_UNARY
            ):
                return True
            # Produced by arithmetic: a number, whatever the dtype claims.
            return False
        if str(getattr(value, "dtype", "") or "") not in _LOGICAL_DTYPES:
            return False
        if producer is None or value.id not in self._inlined:
            # A declared LOGICAL variable, or an argument: the declaration is
            # the truth.
            return True
        operation = (
            producer.attributes.get("tensor_operation") or producer.op
        )
        if operation in _SHAPE_ONLY and producer.args:
            # Rearranging a mask does not stop it being a mask.
            return self._is_logical(producer.args[0])
        return (
            operation in _COMPARISON
            or operation in _LOGICAL_BINARY
            or operation in _LOGICAL_RESULT_UNARY
        )

    def _truth_zero(self, value: SSAValue) -> str:
        """Return a zero with the kind of ``value``'s emitted expression."""

        typed = self._typed(value)
        if _unsigned_dtype(str(typed.dtype or self.dtype)):
            return _literal(0, str(typed.dtype))
        producer = self._producers.get(typed.id)
        if producer is not None and typed.id in self._inlined:
            operation = (
                producer.attributes.get("tensor_operation") or producer.op
            )
            if operation in {
                "bitand", "bitor", "bitxor", "shl", "shr",
                "And", "Or", "Xor",
            } and not self._instruction_is_logical(producer):
                # Bit expressions are deliberately normalized to c_int64_t
                # at every nesting level by _expression.
                return "0_c_int64_t"
        dtype = str(typed.dtype or self.dtype).casefold()
        if _unsigned_dtype(dtype):
            return _literal(0, dtype)
        if dtype.endswith("int64"):
            return "0_c_int64_t"
        if dtype.endswith(("int32", "int")):
            return "0_c_int32_t"
        return "0.0_c_double"

    def _batched_matmul(self, instr: Instr, operation: str) -> list[str] | None:
        """A matmul over leading batch dimensions, as nested loops.

        Fortran's MATMUL takes rank-1 and rank-2 arguments only, while the
        recorded program follows numpy: the last two dimensions are the
        matrix and everything before them is a batch that broadcasts.  So the
        batch has to become real loops around a rank-2 MATMUL -- there is no
        single-expression form, and emitting one anyway is what produced
        "'matrix_b' argument of 'matmul' must be of rank 1".
        """

        if operation not in ("matmul", "MatMul") or len(instr.args) != 2:
            return None
        result_shape = tuple(instr.res.shape)
        batch_rank = len(result_shape) - 2
        if batch_rank <= 0:
            # Rank 2 or less is exactly what MATMUL already accepts.
            return None
        if any(len(argument.shape) < 2 for argument in instr.args):
            return None

        indices = [self._loop_variable() for _ in range(batch_rank)]

        def batch_subscripts(value: SSAValue) -> str:
            """This operand's own batch subscripts, aligned from the right.

            An operand carrying fewer dimensions is broadcast across the
            batch, and one whose batch extent is 1 repeats -- the same rule
            the elementwise conforming path follows.
            """

            own_batch = len(value.shape) - 2
            if own_batch <= 0:
                return ""
            offset = batch_rank - own_batch
            parts = []
            for position in range(own_batch):
                extent = int(value.shape[position])
                parts.append(
                    "1" if extent == 1 else indices[offset + position]
                )
            return ", ".join(parts) + ", "

        left, right = instr.args
        target = _name(instr.res)
        statements: list[str] = []
        for depth, index in enumerate(indices):
            pad = "    " + "  " * depth
            statements.append(
                f"{pad}do {index} = 1, {int(result_shape[depth])}"
            )
        pad = "    " + "  " * batch_rank
        statements.append(
            f"{pad}{target}({', '.join(indices)}, :, :) = matmul("
            f"{self._operand(left)}({batch_subscripts(left)}:, :), "
            f"{self._operand(right)}({batch_subscripts(right)}:, :))"
        )
        for depth in range(batch_rank - 1, -1, -1):
            statements.append("    " + "  " * depth + "end do")
        return statements

    def _instruction_is_logical(self, instr: Instr) -> bool:
        """Whether this instruction's expression evaluates to LOGICAL.

        Asked of the instruction rather than its result, because the result
        is about to be assigned to a declared variable and so is never
        inlined -- the value-level test would look at the declaration and
        answer with what we are trying to check.
        """

        operation = instr.attributes.get("tensor_operation") or instr.op
        if operation in {
            "bitand", "bitor", "bitxor", "And", "Or", "Xor",
        }:
            # These operators are overloaded in repository SSA.  Their
            # operands, not a context-refined result dtype, determine whether
            # the emitted expression is LOGICAL or an integer bit operation.
            return bool(instr.args) and all(
                self._is_logical(value) for value in instr.args
            )
        if operation in {"shl", "shr"}:
            return False
        if instr.res is not None and str(instr.res.dtype or "") in _LOGICAL_DTYPES:
            return True
        if operation in _SHAPE_ONLY and instr.args:
            return self._is_logical(instr.args[0])
        # Tested against instr.op, not `operation`: a constant carries
        # tensor_operation="tensor_from_list", which shadows the Const op
        # name that `operation` would otherwise report.
        if instr.op in ("Const", "const"):
            # A boolean constant emits a LOGICAL literal (_literal writes
            # .true._c_bool), so it is already LOGICAL whatever its recorded
            # dtype says. Missing this wrapped the literal as
            # ((.true._c_bool) /= 0), which gfortran rejects for comparing
            # LOGICAL against INTEGER.
            for key in ("constant", "value"):
                candidate = instr.attributes.get(key)
                if isinstance(candidate, bool):
                    return True
            # An array constant keeps its elements under "values" and leaves
            # the scalar keys None, so a boolean mask constant is only
            # visible here.
            values = instr.attributes.get("values")
            if isinstance(values, bool):
                return True
            if isinstance(values, (list, tuple)) and values and all(
                isinstance(element, bool) for element in values
            ):
                return True
        return (
            operation in _COMPARISON
            or operation in _LOGICAL_BINARY
            or operation in _LOGICAL_RESULT_UNARY
            or (operation in ("all", "any") and len(instr.args) == 1)
        )

    def _collect_producers(self) -> None:
        for block in self.function.blocks.values():
            for instr in block.instrs:
                if instr.res is not None:
                    self._producers[instr.res.id] = instr

    def _numeric(self, instr: Instr, args: list[str]) -> list[str]:
        """Give a LOGICAL operand a numeric value where one is required.

        A comparison produces LOGICAL, and the recorded program then uses it
        in arithmetic the way numpy does, where ``True`` is 1.  Fortran keeps
        the types apart and rejects LOGICAL at every numeric intrinsic and
        operator, so the conversion has to be written out -- ``MERGE`` is how
        Fortran says it, and it is what this emitter already uses for a
        boolean leaving through a real buffer.
        """

        operation = instr.attributes.get("tensor_operation") or instr.op
        if operation in _REAL_OPERAND:
            # These templates name a REAL constant of their own (sign) or
            # feed a REAL-only intrinsic, so an integer operand is a kind
            # mismatch regardless of what the result is declared as.
            target_real = True
        elif operation in _COMPARISON:
            # A comparison's result is LOGICAL, which says nothing about how
            # its operands should promote -- they promote to each other.
            target_real = any(
                str(getattr(value, "dtype", None) or self.dtype)
                not in _INTEGER_DTYPES
                for value in instr.args
            )
        else:
            result_dtype = str(getattr(instr.res, "dtype", None) or self.dtype)
            target_real = result_dtype not in _INTEGER_DTYPES
            # Mixed integer/real arithmetic PROMOTES. Trusting the result
            # dtype alone demotes instead, and dtype here is inferred
            # rather than declared, so one integer-typed operand is enough
            # to mistype the result and drag a real operand down with it.
            # MEASURED: SymPy canonicalises subtraction to ``Mul(-1, x)``
            # and types that -1 as an integer, so ``-1 * index`` inferred
            # an integer result and emitted ``int(index, c_int)`` -- which
            # both discards the fraction and overflows 2**31, wrong by
            # 5.1e+11 at an argument of 1e12 while every smaller argument
            # stayed exact. Promotion is what C and numpy already do here,
            # which is why this was a Fortran-only failure.
            if not target_real and any(
                str(getattr(value, "dtype", None) or self.dtype)
                not in _INTEGER_DTYPES
                for value in instr.args
            ):
                target_real = True
        converted = list(args)
        for position, value in enumerate(instr.args):
            if position >= len(converted):
                continue
            if self._is_logical(value):
                converted[position] = _UNARY["bool_to_float64"].format(
                    converted[position]
                )
                continue
            # numpy promotes mixed integer/real operands silently; Fortran
            # rejects them, so the promotion is written out.
            dtype = str(getattr(value, "dtype", None) or self.dtype)
            operand_real = dtype not in _INTEGER_DTYPES
            if operand_real == target_real:
                continue
            converted[position] = (
                f"real({converted[position]}, c_double)"
                if target_real
                else f"int({converted[position]}, c_int)"
            )
        return converted

    def _coerce_to_result(
        self,
        instr: Instr,
        value: SSAValue,
        expression: str,
    ) -> str:
        """Convert one expression to the instruction result's scalar kind.

        Fortran's ``merge`` requires its true and false sources to have the
        same type and kind.  The tensor IR follows numpy promotion rules, so
        a ``where`` may quite correctly select between an integer and a real,
        or between a logical and a number.  Apply that promotion to each
        branch before spelling the intrinsic.
        """

        return self._coerce_value_to_target(instr.res, value, expression)

    def _coerce_value_to_target(
        self,
        target: SSAValue,
        value: SSAValue,
        expression: str,
    ) -> str:
        """Convert a scalar expression to an SSA target's inferred kind."""

        result_dtype = str(self._typed(target).dtype or self.dtype)
        target_logical = result_dtype in _LOGICAL_DTYPES
        source_logical = self._is_logical(value)
        target_layout = resolve_dtype_layout(result_dtype)
        # The checked array(float32) extend helper inlines its int64 Cast at
        # the insert call. The old writer stated float32 but returned
        # real(value,c_double), so the callee's REAL(c_float) formal refused.
        # The expression's kind must be the exact target layout at the Cast.
        if target_layout is not None and target_layout.kind == "float":
            source_dtype = str(self._typed(value).dtype or self.dtype)
            if source_dtype == result_dtype and not source_logical:
                return expression
            kind = str(target_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            if source_logical:
                expression = "merge(1_c_int64_t, 0_c_int64_t, " + expression + ")"
            return f"real({expression}, {kind})"
        if target_layout is not None and target_layout.kind in {"int", "uint"}:
            source_dtype = str(self._typed(value).dtype or self.dtype)
            if source_logical:
                expression = "merge(1_c_int64_t, 0_c_int64_t, " + expression + ")"
            if source_dtype == result_dtype and not source_logical:
                return expression
            return _native_integer_conversion(expression, result_dtype)
        if target_logical:
            if source_logical:
                return expression
            source_dtype = str(getattr(value, "dtype", None) or self.dtype)
            zero = (
                _literal(0, source_dtype) if _unsigned_dtype(source_dtype)
                else "0_c_int64_t" if source_dtype.endswith("int64")
                else "0_c_int32_t" if source_dtype.endswith(("int32", "int"))
                else "0.0_c_double"
            )
            return f"({expression} /= {zero})"
        if source_logical:
            numeric = _UNARY["bool_to_float64"].format(expression)
            return (
                numeric
                if result_dtype not in _INTEGER_DTYPES
                else f"int({numeric}, c_int64_t)"
            )
        source_dtype = str(getattr(value, "dtype", None) or self.dtype)
        source_real = source_dtype not in _INTEGER_DTYPES
        target_real = result_dtype not in _INTEGER_DTYPES
        if source_real == target_real:
            return expression
        return (
            f"real({expression}, c_double)"
            if target_real
            else f"int({expression}, c_int64_t)"
        )

    def _resolved_formal(
        self, callee: str, position: int
    ) -> SSAValue | None:
        """The callee's formal at ``position``, typed as the callee DECLARES.

        A raw formal occurrence often carries no dtype; the callee's emitter
        resolves one locally (address-base rules, sequence machinery) and
        declares it.  Coercing against the raw occurrence then spells a
        conversion to the wrong native type, so prefer the resolved dtype
        published by the callee's own emission.
        """

        formals = self.callee_arguments.get(str(callee), ())
        formal = formals[position] if position < len(formals) else None
        dtypes = self.callee_argument_dtypes.get(str(callee), ())
        if position < len(dtypes) and dtypes[position]:
            if formal is not None:
                return SSAValue(
                    formal.id,
                    str(dtypes[position]),
                    tuple(formal.shape),
                    formal.device,
                    dict(formal.accounting or {}),
                )
        return formal

    def _coerce_call_operand(
        self, value: SSAValue, expression: str, target: SSAValue | None
    ) -> str:
        """Spell the explicit scalar conversion required by a native formal."""

        if target is None:
            return expression
        source_dtype = str(self._typed(value).dtype or self.dtype)
        target_dtype = str(target.dtype or self.dtype)
        source_logical = source_dtype in _LOGICAL_DTYPES
        target_logical = target_dtype in _LOGICAL_DTYPES
        target_layout = resolve_dtype_layout(target_dtype)
        if target_layout is not None and target_layout.kind == "float":
            if source_dtype == target_dtype and not source_logical:
                return expression
            kind = str(target_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            if source_logical:
                expression = "merge(1_c_int64_t, 0_c_int64_t, " + expression + ")"
            return f"real({expression}, {kind})"
        if source_logical and target_logical:
            return f"logical({expression}, kind=c_bool)"
        if source_logical != target_logical:
            if target_logical:
                zero = (
                    _literal(0, source_dtype) if _unsigned_dtype(source_dtype)
                else "0_c_int64_t" if source_dtype.endswith("int64")
                    else "0_c_int32_t" if source_dtype.endswith(("int32", "int"))
                    else "0.0_c_double"
                )
                # A bare comparison is default LOGICAL(4); the native dummy
                # is logical(c_bool) (LOGICAL(1)), and a VALUE dummy makes
                # the kind mismatch a hard gfortran error, not a warning.
                return f"logical({expression} /= {zero}, kind=c_bool)"
            numeric = _UNARY["bool_to_float64"].format(expression)
            return (
                f"int({numeric}, c_int64_t)"
                if target_dtype in _INTEGER_DTYPES
                else numeric
            )
        source_integer = source_dtype in _INTEGER_DTYPES
        target_integer = target_dtype in _INTEGER_DTYPES
        if target_integer and target_dtype not in _LOGICAL_DTYPES:
            return (expression if source_dtype == target_dtype else
                    _native_integer_conversion(expression, target_dtype))
        if target_integer:
            kind = (
                "c_int64_t" if target_dtype.endswith("64")
                else "c_int32_t"
            )
            return (
                expression
                if source_dtype == target_dtype
                else f"int({expression}, {kind})"
            )
        if source_integer and not target_integer:
            return f"real({expression}, c_double)"
        return expression

    def _conform(self, instr: Instr, args: list[str]) -> list[str] | None:
        """Make an elementwise op's operands conform to its result shape.

        numpy broadcasts, so the recorded program freely combines a
        ``(2304,)`` with a ``(1, 48, 48)`` or a one-element array with a
        whole field.  Fortran's whole-array operators require identical
        shapes, with exactly one exception: a scalar combines with any array.
        Emitting the operands unchanged produces "Incompatible ranks", so
        each is restated at the result's shape.
        """

        if instr.res is None:
            return args
        result_shape = tuple(instr.res.shape)
        result_rank = self.dynamic_array_ranks.get(
            int(instr.res.id), len(result_shape)
        )
        if int(instr.res.id) in self._owned_views:
            # An owned result is its carrier's arena over its count.
            result_rank = max(int(result_rank), 1)
        result_count = _element_count(result_shape)
        conformed: list[str] = []
        for position, expression in enumerate(args):
            if position >= len(instr.args):
                # A scalar recorded as an attribute rather than an SSA value
                # (right_scalar/left_scalar) was appended to args. It is
                # already a Fortran scalar and conforms to anything.
                conformed.append(expression)
                continue
            value = instr.args[position]
            shape = tuple(value.shape)
            source_rank = self.dynamic_array_ranks.get(
                int(value.id), len(shape)
            )
            if result_rank == 0 and source_rank > 0 and not shape:
                subscripts = ", ".join("1" for _ in range(source_rank))
                conformed.append(f"{expression}({subscripts})")
                continue
            owned_count = (
                self._owned_counts.get(int(instr.res.id))
                if int(instr.res.id) in self._owned_views else None
            )
            if (not shape and source_rank > 1 and owned_count is not None
                    and not result_shape):
                # Program: declared Sum over a tensor; the folded view
                # ``arange(count).unsqueeze(-1)`` reaches region 6 as a
                # rank-2 runtime dummy.  Wrong record: its elementwise
                # results are owned arenas, flat over their count, and the
                # whole-array assignment mixed ranks 1 and 2 (gfortran
                # refused).  Rule: an owned result is its arena over its
                # count, so a runtime span operand is read in its storage
                # order over the same count, the flat walk LLVM and C take.
                count = self._operand(SSAValue(owned_count, "int32", ()))
                conformed.append(
                    f"reshape({expression}, [int({count}, c_int)])"
                )
                continue
            if shape == result_shape or not shape:
                conformed.append(expression)
                continue
            count = _element_count(shape)
            if count == result_count:
                # Same elements, different rank: preserve the recorded
                # row-major walk while restating the shape. A plain Fortran
                # RESHAPE consumes and fills in column-major order; that
                # silently transposes/chops non-square reshape -> permute ->
                # flatten programs. Reverse the source traversal first, then
                # make the destination's last dimension vary fastest, exactly
                # as the explicit reshape structural lowering does above.
                if not result_shape:
                    conformed.append(f"{expression}({', '.join(['1'] * len(shape))})")
                    continue
                source = expression
                if len(shape) > 1:
                    source_extents = ", ".join(
                        str(int(size)) for size in reversed(shape)
                    )
                    source_order = ", ".join(
                        str(value) for value in range(len(shape), 0, -1)
                    )
                    source = (
                        f"reshape({source}, [{source_extents}], "
                        f"order=[{source_order}])"
                    )
                extents = ", ".join(str(int(size)) for size in result_shape)
                if len(result_shape) > 1:
                    result_order = ", ".join(
                        str(value)
                        for value in range(len(result_shape), 0, -1)
                    )
                    conformed.append(
                        f"reshape({source}, [{extents}], "
                        f"order=[{result_order}])"
                    )
                else:
                    conformed.append(f"reshape({source}, [{extents}])")
                continue
            if count == 1:
                # A one-element array acting as a scalar: index it, so
                # Fortran's scalar-to-array broadcast applies.
                subscripts = ", ".join(["1"] * len(shape))
                conformed.append(f"{expression}({subscripts})")
                continue
            broadcast = _broadcast(expression, shape, result_shape)
            if broadcast is None:
                return None
            conformed.append(broadcast)
        return conformed

    def _callee_extent_arguments(
        self, callee: str, actual_arguments: Sequence[SSAValue],
    ) -> tuple[str, ...]:
        """Resolve a callee's dynamic extents from this call's actual views.

        Dynamic extent names are local to the callee's formal value ids. They
        are not global storage requirements and must not simply bubble to the
        program entry. When the linked call preserved an actual tensor view,
        pass its concrete dimension; when it remains dynamic, pass the
        caller's corresponding extent. Only genuinely unresolvable/local
        requirements remain identifiers for transitive propagation.
        """

        declared = tuple(self.callee_extents.get(str(callee), ()))
        formals = tuple(self.callee_arguments.get(str(callee), ()))
        actuals = tuple(actual_arguments)
        resolved: list[str] = []
        for extent in declared:
            extent = str(extent)
            replacement = None
            matches = []
            for position, formal in enumerate(formals[:len(actuals)]):
                formal_id = int(formal.id)
                match = re.search(
                    rf"_{formal_id}(?:_([1-9][0-9]*))?$", extent
                )
                if match is not None:
                    # ``..._212_1`` also superficially ends in formal id 1.
                    # The longest formal-id suffix is the unambiguous owner.
                    matches.append((len(str(formal_id)), position, match))
            for _specificity, position, match in sorted(
                matches, key=lambda candidate: candidate[0], reverse=True
            ):
                actual = actuals[position]
                axis = int(match.group(1) or 1)
                shape = tuple(self._typed(actual).shape or ())
                if axis <= len(shape) and int(shape[axis - 1]) > 0:
                    replacement = f"{int(shape[axis - 1])}_c_int"
                    break
                dimensions = tuple(
                    self.dynamic_array_leading_extents.get(
                        int(actual.id), ()
                    )
                )
                if axis <= len(dimensions):
                    replacement = str(dimensions[axis - 1])
                    break
                dynamic_extent = self.dynamic_array_extents.get(int(actual.id))
                if axis == 1 and dynamic_extent is not None:
                    replacement = str(dynamic_extent)
                    break
                # Program: declared Sum over a tensor.  Wrong record: every
                # runtime-shaped region operand (the folded arange view, the
                # mask and term arenas) had no static shape and no dummy
                # extent here, so its extents climbed to the root as public
                # parameters the host cannot know.  Rule: a runtime tensor's
                # extents are its runtime shape vector, a value this caller
                # already computes.
                shape_vector_id = (actual.accounting or {}).get(
                    "tensor_shape_value_id"
                )
                if shape_vector_id is None:
                    shape_vector_id = self.runtime_shape_vectors.get(
                        int(actual.id)
                    )
                if shape_vector_id is None:
                    descriptor = self.tensor_table.by_id(int(actual.id))
                    if (descriptor is not None
                            and descriptor.metadata_state == "dynamic"):
                        shape_vector_id = descriptor.shape_value_id
                if shape_vector_id is not None:
                    shape_vector = self._value_types.get(int(shape_vector_id))
                    vector_shape = tuple(
                        getattr(shape_vector, "shape", None) or ()
                    )
                    if (len(vector_shape) == 1
                            and axis <= int(vector_shape[0])):
                        replacement = (
                            f"int({_name(SSAValue(int(shape_vector_id), 'int32', ()))}"
                            f"({axis}), c_int)"
                        )
                        break
            resolved.append(replacement or extent)
        return tuple(resolved)

    def _region_call(
        self, block: BasicBlock, index: int
    ) -> list[str] | None:
        """A scheduled region's call, as one Fortran ``call`` statement.

        The lowering states a region call the way a pointer-based backend
        consumes it: return an aggregate, then walk into it per output.

            %agg = Call region(...)      result_convention='ssa.aggregate'
            %c   = Const <k>
            %ptr = GetElementPtr %agg, %c
            %out = Load %ptr

        Fortran has no pointer arithmetic and returns through arguments, so
        ``GetElementPtr`` has no standalone meaning here -- only the group
        does. Recognising the group turns all of it into one call whose
        outputs are actual arguments, which is what the callee already
        declares (its own ``intent(out)`` dummies).
        """

        instr = block.instrs[index]
        if instr.op not in ("Call", "call"):
            return None
        if instr.attributes.get("result_convention") != "ssa.aggregate":
            return None
        callee = instr.attributes.get("callee")
        if not callee:
            return None
        aggregate = instr.res
        outputs: dict[int, SSAValue] = {}
        consumed: list[SSAValue] = []
        if aggregate is not None:
            addresses: dict[int, int] = {}
            for follower in block.instrs[index + 1:]:
                if follower.res is None:
                    continue
                if follower.op == "GetElementPtr" and follower.args and (
                    follower.args[0].id == aggregate.id
                ):
                    position = follower.attributes.get("aggregate_index")
                    if position is None:
                        return None
                    addresses[follower.res.id] = int(position)
                    consumed.append(follower.res)
                elif follower.op == "Load" and follower.args and (
                    follower.args[0].id in addresses
                ):
                    outputs[addresses[follower.args[0].id]] = follower.res
                    consumed.append(follower.res)
            if not outputs:
                return None
            consumed.append(aggregate)

        # Repository outputs are identities, not tuple-slot occurrences.  A
        # source return may deliberately repeat one value in more than one
        # aggregate position; module signature construction canonicalizes
        # those positions by SSA id.  Apply the same canonicalization at the
        # call site so a repeated projection does not become an extra native
        # argument (the caller linker already makes both projections name the
        # same SSA value).
        ordered_outputs = []
        seen_output_ids: set[int] = set()
        for position in sorted(outputs):
            value = outputs[position]
            value_id = int(value.id)
            if value_id in seen_output_ids:
                continue
            seen_output_ids.add(value_id)
            ordered_outputs.append(value)
        # The callee publishes its complete declared output record; a caller
        # is free to consume any subset of those positions.  The native call
        # still binds every declared slot -- consumed positions bind the
        # caller's own projection values, unconsumed scalar slots bind a
        # per-callsite discard cell.  An unconsumed ARRAY slot has no discard
        # spelling here yet, so it stays a loud shortfall rather than a
        # silently mis-sized call.
        declared_record = tuple(self.callee_outputs.get(str(callee), ()))
        output_binding_values: list[SSAValue] = []
        output_binding_names: list[str] = []
        postlude: list[str] = []
        if declared_record:
            # The caller's ``aggregate_index`` positions index the callee's
            # declared return RECORD -- one entry per source return position,
            # repeats intact; the native slot list is that record
            # canonicalized by SSA id.  Translate position -> native slot
            # through the record; a repeated projection consumed twice
            # becomes one native argument plus an alias assignment after the
            # call.
            slot_index_by_id = {
                int(value.id): index
                for index, value in enumerate(declared_record)
            }
            raw_record = tuple(
                self.callee_output_records.get(str(callee), ())
            ) or declared_record
            position_to_slot: dict[int, int] = {}
            for position, record_value in enumerate(raw_record):
                slot = slot_index_by_id.get(int(record_value.id))
                if slot is None:
                    if position in outputs:
                        return None
                    # An unread record position with no native slot (a
                    # returned view of the callee's own formal storage).
                    continue
                position_to_slot[position] = slot
            if any(position not in position_to_slot for position in outputs):
                return None
            slot_projections: dict[int, list[SSAValue]] = {}
            for position in sorted(outputs):
                slot_projections.setdefault(
                    position_to_slot[position], []
                ).append(outputs[position])
            callsite = int(instr.attributes.get("plan_callsite_id") or 0)
            slot_dtypes = self.callee_output_dtypes.get(str(callee), ())
            for slot, formal in enumerate(declared_record):
                projections = slot_projections.get(slot, ())
                if projections:
                    first = projections[0]
                    self._locals[first.id] = self._typed(first)
                    slot_dtype = (
                        slot_dtypes[slot] if slot < len(slot_dtypes) else None
                    )
                    first_dtype = str(self._typed(first).dtype or self.dtype)
                    # An owned callee output and this caller's pointer cell
                    # are both the arena address (``type(c_ptr)``); the
                    # slot's logical element dtype is not a conversion.
                    if int(first.id) in self._caller_heap_cells:
                        slot_dtype = None
                    if slot_dtype and slot_dtype != first_dtype:
                        kind = _DTYPE_KIND.get(slot_dtype, "real(c_double)")
                        bridge = f"bridge_c{callsite}_p{slot}"
                        self._discard_declarations[bridge] = kind
                        output_binding_values.append(
                            SSAValue(
                                first.id, slot_dtype, (), first.device,
                                dict(first.accounting or {}),
                            )
                        )
                        output_binding_names.append(bridge)
                        postlude.append(
                            f"    {_name(first)} = "
                            f"{self._coerce_call_operand(SSAValue(first.id, slot_dtype, (), first.device, {}), bridge, first)}"
                        )
                    else:
                        output_binding_values.append(first)
                        output_binding_names.append(_name(first))
                    for extra in projections[1:]:
                        if int(extra.id) == int(first.id):
                            continue
                        self._locals[extra.id] = self._typed(extra)
                        postlude.append(
                            f"    {_name(extra)} = {_name(first)}"
                        )
                    continue
                # A returned span may be the very input the callee mutates.
                # No aggregate projection means "ignore the return value",
                # not "replace its in/out argument with a discard copy".
                # The exact signature identity proves that owner already.
                inout_inputs = tuple(
                    input_index for input_index, output_index
                    in self.callee_inout_pairs.get(str(callee), ())
                    if output_index == slot and input_index < len(instr.args)
                )
                if len(inout_inputs) == 1:
                    actual = instr.args[inout_inputs[0]]
                    output_binding_values.append(actual)
                    output_binding_names.append(self._operand(actual))
                    continue
                typed_formal = self._typed(formal)
                # The callee's DECLARED dtype for this slot, the same
                # authority the bridge above uses when the slot is consumed.
                #
                # Only the consumed path honoured it. A discarded slot was
                # typed from the raw formal instead, which carries the
                # caller's view and is often the wrong one -- so an output
                # the caller ignores was declared integer(c_int32_t) against
                # a callee formal of real(c_double), and gfortran refused
                # the call with "passed INTEGER(4) to REAL(8)". Whether a
                # caller happens to USE a result cannot change that
                # result's type.
                slot_dtype = (
                    slot_dtypes[slot] if slot < len(slot_dtypes) else None
                )
                kind = _DTYPE_KIND.get(
                    slot_dtype or typed_formal.dtype or self.dtype,
                    "real(c_double)",
                )
                scratch = f"discard_c{callsite}_p{slot}"
                if _is_array(typed_formal):
                    self._discard_array_declarations[scratch] = SSAValue(
                        typed_formal.id,
                        slot_dtype or typed_formal.dtype,
                        tuple(typed_formal.shape),
                        typed_formal.device,
                        dict(typed_formal.accounting or {}),
                    )
                else:
                    self._discard_declarations[scratch] = kind
                output_binding_values.append(typed_formal)
                output_binding_names.append(scratch)
        else:
            expected_outputs = int(self.callee_output_count.get(str(callee), 0))
            if expected_outputs and len(ordered_outputs) != expected_outputs:
                return None
            for value in ordered_outputs:
                self._locals[value.id] = self._typed(value)
            output_binding_values = list(ordered_outputs)
            output_binding_names = [_name(value) for value in ordered_outputs]
        # A pointer cell the callee filled: this frame's view follows it.
        for value in output_binding_values:
            if int(value.id) in self._caller_heap_cells:
                postlude.extend(self._heap_refresh(value))
        for value in consumed:
            self._consumed.add(value.id)

        # The callee is emitted by this same module, so its argument order is
        # known: its own extents first, then feeds, then outputs. The extents
        # must be the ones it actually declares -- rederiving them from the
        # call site gives a different set whenever the callee has interior
        # arrays whose sizes never appear in its signature.
        declared = self.callee_extents.get(str(callee))
        if declared is not None:
            extents = list(self._callee_extent_arguments(callee, instr.args))
        else:
            call_values = [*instr.args, *output_binding_values]
            extents = sorted(dimension_extents(call_values).values())
        array_positions = self.callee_array_arguments.get(
            str(callee), frozenset()
        )
        input_arguments = []
        for argument_index, value in enumerate(instr.args):
            array_expected = argument_index in array_positions
            operand = self._call_operand(
                value, array_expected=array_expected, formal=self._resolved_formal(str(callee), argument_index)
            )
            if not array_expected:
                operand = self._coerce_call_operand(
                    value,
                    operand,
                    self._resolved_formal(str(callee), argument_index),
                )
            input_arguments.append(operand)
        output_arguments = list(output_binding_names)
        prelude = []
        aliased_output_indices = set()
        _MISSING_INOUT = object()
        for input_index, output_index in self.callee_inout_pairs.get(
            str(callee), ()
        ):
            if output_index >= len(output_arguments):
                return None
            output_argument = output_arguments[output_index]
            if input_index >= len(instr.args):
                # The call site under-supplies a carried inout feed: the
                # caller's Call lists only the genuine data feeds, while the
                # carried accumulators' current values never entered
                # feed_ids. The aggregate projection records exactly which
                # caller value seeds this slot (``source_value_id`` on its
                # Load), so seed the inout dummy from that local instead of
                # refusing the whole call.
                binding_value = output_binding_values[output_index]
                seed_id = (binding_value.accounting or {}).get(
                    "source_value_id"
                )
                if seed_id is None:
                    return None
                seed_value = self._locals.get(int(seed_id)) or next(
                    (
                        argument
                        for argument in self.function.args
                        if int(argument.id) == int(seed_id)
                    ),
                    None,
                )
                if seed_value is None:
                    return None
                source_value = self._typed(seed_value)
                target_value = self._typed(
                    output_binding_values[output_index]
                )
                def _declared_rank(value) -> int:
                    identity = int(value.id)
                    return max(
                        len(tuple(value.shape or ())),
                        int(self.dynamic_array_ranks.get(identity, 0)),
                        1 if identity in self.array_base_ids else 0,
                    )

                if _declared_rank(seed_value) != _declared_rank(
                    output_binding_values[output_index]
                ):
                    # The recorded seed id names a value of a different
                    # rank in the caller's frame (regions share the
                    # caller's value space, so an id can be a sequence
                    # array outside and a scalar inside; the typed view
                    # alone misses the declaration's dynamic extent).
                    # Seeding across that mismatch compiles something the
                    # author never wrote -- refuse loudly instead.
                    return None
                source_expression = _name(seed_value)
                while len(input_arguments) <= input_index:
                    input_arguments.append(_MISSING_INOUT)
            else:
                source_value = self._typed(instr.args[input_index])
                target_value = self._typed(output_binding_values[output_index])
                source_expression = input_arguments[input_index]
            source_logical = self._is_logical(source_value)
            target_logical = str(target_value.dtype or "") in _LOGICAL_DTYPES
            if target_logical and not source_logical:
                source_dtype = str(source_value.dtype or self.dtype)
                zero = (
                    _literal(0, source_dtype) if _unsigned_dtype(source_dtype)
                else "0_c_int64_t" if source_dtype.endswith("int64")
                    else "0_c_int32_t" if source_dtype.endswith(("int32", "int"))
                    else "0.0_c_double"
                )
                source_expression = f"({source_expression} /= {zero})"
            elif source_logical and not target_logical:
                source_expression = _UNARY["bool_to_float64"].format(
                    source_expression
                )
                if str(target_value.dtype or self.dtype) in _INTEGER_DTYPES:
                    source_expression = f"int({source_expression}, c_int64_t)"
            same_caller_array = (
                int(source_value.id) == int(target_value.id)
                and str(source_value.dtype) == str(target_value.dtype)
                and tuple(source_value.shape or ()) == tuple(target_value.shape or ())
                and (
                    bool(source_value.shape)
                    or int(self.dynamic_array_ranks.get(int(source_value.id), 0)) > 0
                    or int(source_value.id) in self.array_base_ids
                )
            )
            # Both values above are caller actuals: one Call operand and one
            # aggregate projection in this function's SSA namespace. When a
            # returned list already is that exact inout arena, the binding
            # needs no seed copy. Emitting t9=t9 invented a whole assignment
            # to an assumed-size array before the real batch call.
            if not same_caller_array:
                prelude.append(
                    f"    {output_argument} = {source_expression}"
                )
            input_arguments[input_index] = output_argument
            aliased_output_indices.add(int(output_index))
        if any(
            argument is _MISSING_INOUT for argument in input_arguments
        ):
            # A synthesized inout slot left a gap the pair list never
            # filled; passing a placeholder would silently mis-bind the
            # native call, so refuse loudly instead.
            return None
        arguments = [
            *extents,
            *input_arguments,
            *(
                argument
                for index, argument in enumerate(output_arguments)
                if index not in aliased_output_indices
            ),
        ]
        native_callee = self.callee_native_symbols.get(str(callee), str(callee))
        return [
            *prelude,
            f"    call {native_callee}({', '.join(arguments)})",
            *postlude,
        ]

    def _ssa_call(self, instr: Instr) -> list[str] | None:
        """Emit an ordinary call to another fully present SSA function."""

        if instr.op not in ("Call", "call"):
            return None
        if instr.attributes.get("tensor_operation") is not None:
            return None
        callee = str(instr.attributes.get("callee") or "")
        if not callee or callee not in self.callee_arity:
            return None
        if len(instr.args) != self.callee_arity[callee]:
            return None
        output_count = int(self.callee_output_count.get(callee, 0))
        output_argument = instr.attributes.get("ssa_output_argument")
        array_positions = self.callee_array_arguments.get(callee, frozenset())
        call_operands = []
        for position, value in enumerate(instr.args):
            operand = self._call_operand(
                value, array_expected=position in array_positions, formal=self._resolved_formal(callee, position)
            )
            typed = self._typed(value)
            if position not in array_positions and tuple(typed.shape):
                if _element_count(tuple(typed.shape)) != 1:
                    return None
                operand += "(" + ", ".join("1" for _ in typed.shape) + ")"
            if position not in array_positions:
                operand = self._coerce_call_operand(
                    value,
                    operand,
                    self._resolved_formal(callee, position),
                )
            call_operands.append(operand)
        arguments = [
            *self._callee_extent_arguments(callee, instr.args),
            *call_operands,
        ]
        if output_argument is not None:
            position = int(output_argument)
            if (
                instr.res is None
                or position < 0
                or position >= len(instr.args)
            ):
                return None
            aliases_frame = bool(
                instr.attributes.get("result_aliases_frame", False)
            )
            result_descriptor = self.tensor_table.by_id(int(instr.res.id))
            owned_carrier = (
                result_descriptor is not None
                and result_descriptor.heap_owner_value_id is not None
                and int(result_descriptor.data_value_id)
                == int(instr.args[position].id)
                and int(instr.args[position].id) in self._heap_elements
            )
            if (
                int(instr.args[position].id) != int(instr.res.id)
                and not aliases_frame
                and not owned_carrier
            ):
                return None
            # Linked aggregate/sequence calls publish into an explicit caller
            # frame slot.  Their semantic Call result remains the authored
            # graph identity, while downstream storage consumers deliberately
            # use the frame argument.  Emitting the call is sufficient; no
            # fictitious assignment to the semantic aggregate is required.
            if aliases_frame and int(instr.res.id) not in {
                int(argument.id) for argument in self.function.args
            }:
                # A linked call may be the producer of a compiler-local
                # sequence frame.  In that case the aliased output operand is
                # intentionally absent from the caller's public arguments,
                # but it still needs a real automatic-array declaration in
                # the caller.  Treat the exact callee output operand as that
                # local; dynamic-rank propagation has already copied the
                # formal's array contract onto this identity.
                # The exact frame output operand is the physical local.
                # Keying it by the semantic Call result registered one value
                # under two identities (Const6 plus result7 -> operand6), so
                # an identity-returning method declared t6 twice.
                output_value = self._typed(instr.args[position])
                self._locals[int(output_value.id)] = output_value
            elif owned_carrier:
                # The logical tensor views its carrier's arena (the C lane's
                # ``expressions[result] = expressions[carrier]``).
                self._owned_views[int(instr.res.id)] = int(instr.args[position].id)
            elif not aliases_frame:
                self._locals[instr.res.id] = self._typed(instr.res)
        elif output_count == 1 and instr.res is not None:
            self._locals[instr.res.id] = self._typed(instr.res)
            arguments.append(_name(instr.res))
        elif instr.res is None and {
            output for _input, output in self.callee_inout_pairs.get(callee, ())
        } == set(range(output_count)):
            # Every result is already carried by an explicit inout operand.
            pass
        elif output_count != 0 or instr.res is not None:
            return None
        native_callee = self.callee_native_symbols.get(str(callee), str(callee))
        # A callee may grow a heap sequence and publish a new arena into
        # the cell passed here; this frame's view must follow it.
        refreshed = []
        for value in instr.args:
            for line in self._heap_refresh(value):
                if line not in refreshed:
                    refreshed.append(line)
        return [f"    call {native_callee}({', '.join(arguments)})", *refreshed]

    def _external_reference_call(self, instr: Instr) -> list[str] | None:
        """Emit one typed call to the C shell's external-reference thunk."""

        if not (
            instr.op in {"Call", "call"}
            and instr.attributes.get("external_reference")
            and instr.res is not None
        ):
            return None
        sequence_arguments = {
            int(item["position"]): dict(item)
            for item in instr.attributes.get(
                "external_argument_sequences", ()
            )
        }
        if any(
            _is_array(self._typed(argument)) and position not in sequence_arguments
            for position, argument in enumerate(instr.args)
        ):
            return None
        from .shell_external_references import external_reference_thunk_symbol

        symbol = external_reference_thunk_symbol(
            self.function.name,
            int(instr.attributes["external_callsite_id"]),
            str(instr.attributes["external_identity"]),
        )
        if instr.attributes.get("external_result_sequence") == "utf8":
            descriptor = (
                None if self.sequence_table is None
                else self.sequence_table.by_id(int(instr.res.id))
            )
            if (
                descriptor is None
                or len(descriptor.column_value_ids) != 1
                or descriptor.status_address_id is None
                or tuple(descriptor.column_dtypes) != ("int64",)
            ):
                raise FortranEmissionError(
                    "UTF-8 external result requires one exact int64 resident "
                    f"sequence descriptor with status: value={instr.res.id}"
                )
            self.array_base_ids.add(int(descriptor.column_value_ids[0]))
            operands = []
            for position, argument in enumerate(instr.args):
                sequence = sequence_arguments.get(position)
                if sequence is None:
                    operands.append(self._operand(argument))
                    continue
                argument_descriptor = self.sequence_table.by_id(
                    int(sequence["sequence_id"])
                )
                if (
                    argument_descriptor is None
                    or len(argument_descriptor.column_value_ids) != 1
                    or tuple(argument_descriptor.column_dtypes) != ("int64",)
                ):
                    raise FortranEmissionError(
                        "UTF-8 external result call has an unrepresented "
                        f"sequence argument at position {position}"
                    )
                data_id = int(argument_descriptor.column_value_ids[0])
                self.array_base_ids.add(data_id)
                operands.extend((
                    f"t{data_id}",
                    f"t{int(argument_descriptor.length_address_id)}",
                ))
            operands.extend((
                f"t{int(descriptor.column_value_ids[0])}",
                f"t{int(descriptor.length_address_id)}",
                f"t{int(descriptor.capacity_value_id)}",
                f"t{int(descriptor.status_address_id)}",
            ))
            return [f"    call {symbol}({', '.join(operands)})"]
        self._locals[int(instr.res.id)] = self._typed(instr.res)
        operands = []
        for position, argument in enumerate(instr.args):
            sequence = sequence_arguments.get(position)
            if sequence is None:
                operands.append(self._operand(argument))
                continue
            descriptor = (
                None if self.sequence_table is None
                else self.sequence_table.by_id(int(sequence["sequence_id"]))
            )
            if descriptor is None or len(descriptor.column_value_ids) != 1:
                raise FortranEmissionError(
                    "external sequence argument requires one exact resident "
                    f"column: position={position} value={int(argument.id)}"
                )
            if tuple(descriptor.column_dtypes) != ("int64",):
                raise FortranEmissionError(
                    "external text/bytes argument requires an exact int64 "
                    f"resident column: sequence={descriptor.sequence_id} "
                    f"dtypes={tuple(descriptor.column_dtypes)!r}"
                )
            data_id = int(descriptor.column_value_ids[0])
            self.array_base_ids.add(data_id)
            operands.extend((
                f"t{data_id}",
                f"t{int(descriptor.length_address_id)}",
            ))
        return [
            f"    call {symbol}({', '.join((*operands, _name(instr.res)))})"
        ]

    def _host_callback_instructions(self) -> list[Instr]:
        return [
            instr
            for block in self.function.blocks.values()
            for instr in block.instrs
            if instr.op == "HostCallback"
        ]

    def _host_callback_interfaces(self) -> list[str]:
        """One bind(C) abstract interface and procedure pointer per call.

        ``turing-host-callback-v1``: the host supplies ``R (*)(void *context,
        A0, ...)`` and the context.  Both cross the entry as pointer-sized
        integers; the interface states the exact C signature the call uses.
        """

        lines = []
        for instr in self._host_callback_instructions():
            signature = dict(instr.attributes.get("host_callback_signature") or {})
            arguments = tuple(signature.get("arguments") or ())
            if len(instr.args) != len(arguments) + 2:
                raise FortranEmissionError(
                    "host callback call does not match its signature: "
                    f"value={instr.res.id} signature={signature!r}"
                )
            kinds = []
            for position, dtype in enumerate(arguments):
                kind = _DTYPE_KIND.get(str(dtype))
                actual = str(self._typed(instr.args[position + 2]).dtype)
                if kind is None or _DTYPE_KIND.get(actual) != kind:
                    raise FortranEmissionError(
                        "host callback argument has no exact native type: "
                        f"value={instr.res.id} position={position} "
                        f"declared={dtype!r} actual={actual!r}"
                    )
                kinds.append(kind)
            result = signature.get("result")
            interface = f"turing_host_callback_{int(instr.res.id)}"
            dummies = ", ".join(
                ("context", *(f"a{index}" for index in range(len(kinds))))
            )
            header = (
                f"subroutine {interface}({dummies}) bind(C)"
                if result is None else
                f"function {interface}({dummies}) bind(C)"
            )
            body = [
                "        import :: c_bool, c_double, c_int64_t, c_intptr_t",
                "        integer(c_intptr_t), value :: context",
                *(
                    f"        {kind}, value :: a{index}"
                    for index, kind in enumerate(kinds)
                ),
            ]
            if result is not None:
                kind = _DTYPE_KIND.get(str(result))
                if kind is None or kind != _DTYPE_KIND.get(
                    str(self._typed(instr.res).dtype)
                ):
                    raise FortranEmissionError(
                        "host callback result has no exact native type: "
                        f"value={instr.res.id} declared={result!r}"
                    )
                body.append(f"        {kind} :: {interface}")
            lines.extend((
                "    abstract interface",
                f"      {header}",
                *body,
                "      end " + (
                    "subroutine" if result is None else "function"
                ) + f" {interface}",
                "    end interface",
                f"    procedure({interface}), pointer :: {interface}_pointer",
            ))
        return lines

    def _host_callback_call(self, instr: Instr) -> list[str] | None:
        if instr.op != "HostCallback":
            return None
        interface = f"turing_host_callback_{int(instr.res.id)}"
        function, context, *arguments = instr.args
        lines = [
            "    call c_f_procpointer(transfer(int("
            f"{self._operand(function)}, c_intptr_t), c_null_funptr), "
            f"{interface}_pointer)",
        ]
        operands = ", ".join((
            f"int({self._operand(context)}, c_intptr_t)",
            *(self._operand(argument) for argument in arguments),
        ))
        signature = dict(instr.attributes.get("host_callback_signature") or {})
        if signature.get("result") is None:
            lines.append(f"    call {interface}_pointer({operands})")
        else:
            self._locals[int(instr.res.id)] = self._typed(instr.res)
            lines.append(
                f"    {_name(instr.res)} = {interface}_pointer({operands})"
            )
        return lines

    def _external_reference_interfaces(self) -> list[str]:
        from .shell_external_references import external_reference_thunk_symbol

        interfaces = []
        seen = set()
        for block in self.function.blocks.values():
            for instr in block.instrs:
                if not (
                    instr.op in {"Call", "call"}
                    and instr.attributes.get("external_reference")
                    and instr.res is not None
                ):
                    continue
                symbol = external_reference_thunk_symbol(
                    self.function.name,
                    int(instr.attributes["external_callsite_id"]),
                    str(instr.attributes["external_identity"]),
                )
                if symbol in seen:
                    continue
                seen.add(symbol)
                values = (*instr.args, instr.res)
                sequence_arguments = {
                    int(item["position"]): dict(item)
                    for item in instr.attributes.get(
                        "external_argument_sequences", ()
                    )
                }
                if instr.attributes.get("external_result_sequence") == "utf8":
                    descriptor = (
                        None if self.sequence_table is None
                        else self.sequence_table.by_id(int(instr.res.id))
                    )
                    if (
                        descriptor is None
                        or len(descriptor.column_value_ids) != 1
                        or descriptor.status_address_id is None
                        or tuple(descriptor.column_dtypes) != ("int64",)
                    ):
                        raise FortranEmissionError(
                            "UTF-8 external interface has no exact resident "
                            f"sequence descriptor: value={instr.res.id}"
                        )
                    argument_names = []
                    argument_declarations = []
                    for position, value in enumerate(instr.args):
                        sequence = sequence_arguments.get(position)
                        if sequence is None:
                            name = f"a{position}"
                            argument_names.append(name)
                            argument_declarations.append(
                                f"        {_DTYPE_KIND.get(str(self._typed(value).dtype or self.dtype), 'real(c_double)')} :: {name}"
                            )
                            continue
                        argument_descriptor = self.sequence_table.by_id(
                            int(sequence["sequence_id"])
                        )
                        if (
                            argument_descriptor is None
                            or len(argument_descriptor.column_value_ids) != 1
                            or tuple(argument_descriptor.column_dtypes)
                            != ("int64",)
                        ):
                            raise FortranEmissionError(
                                "UTF-8 external result interface has an "
                                "unrepresented sequence argument at position "
                                f"{position}"
                            )
                        data_name = f"a{position}_data"
                        length_name = f"a{position}_length"
                        argument_names.extend((data_name, length_name))
                        argument_declarations.extend((
                            f"        integer(c_int64_t) :: {data_name}(*)",
                            f"        integer(c_int64_t) :: {length_name}",
                        ))
                    interfaces.extend((
                        "    interface",
                        f"      subroutine {symbol}({', '.join((*argument_names, 'result_data', 'result_length', 'result_capacity', 'result_status'))}) "
                        f"bind(C, name=\"{symbol}\")",
                        "        use, intrinsic :: iso_c_binding",
                        *argument_declarations,
                        "        integer(c_int64_t) :: result_data(*)",
                        "        integer(c_int64_t) :: result_length",
                        "        integer(c_int64_t) :: result_capacity",
                        "        integer(c_int64_t) :: result_status",
                        f"      end subroutine {symbol}",
                        "    end interface",
                    ))
                    continue
                if any(
                    _is_array(self._typed(value))
                    and position not in sequence_arguments
                    for position, value in enumerate(instr.args)
                ) or _is_array(self._typed(instr.res)):
                    continue
                argument_names = []
                argument_declarations = []
                for position, value in enumerate(instr.args):
                    sequence = sequence_arguments.get(position)
                    if sequence is None:
                        name = f"a{position}"
                        argument_names.append(name)
                        argument_declarations.append(
                            f"        {_DTYPE_KIND.get(str(self._typed(value).dtype or self.dtype), 'real(c_double)')} :: {name}"
                        )
                        continue
                    descriptor = (
                        None if self.sequence_table is None
                        else self.sequence_table.by_id(
                            int(sequence["sequence_id"])
                        )
                    )
                    if descriptor is None or len(descriptor.column_value_ids) != 1:
                        raise FortranEmissionError(
                            "external sequence interface lacks one exact "
                            f"resident column: position={position}"
                        )
                    data_name = f"a{position}_data"
                    length_name = f"a{position}_length"
                    argument_names.extend((data_name, length_name))
                    argument_declarations.extend((
                        f"        integer(c_int64_t) :: {data_name}(*)",
                        f"        integer(c_int64_t) :: {length_name}",
                    ))
                result_name = f"a{len(instr.args)}"
                names = (*argument_names, result_name)
                interfaces.extend((
                    "    interface",
                    f"      subroutine {symbol}({', '.join(names)}) "
                    f"bind(C, name=\"{symbol}\")",
                    "        use, intrinsic :: iso_c_binding",
                    *argument_declarations,
                    f"        {_DTYPE_KIND.get(str(self._typed(instr.res).dtype or self.dtype), 'real(c_double)')} :: {result_name}",
                    f"      end subroutine {symbol}",
                    "    end interface",
                ))
        return interfaces

    #: Value-precision cast kernels arrive as ``Call`` instructions whose
    #: callee is the C kernel symbol (attached by the shared tensor SSA
    #: lowering) with operands ``(source, out, count)``.  They are not SSA
    #: functions in the module, so ``_ssa_call`` cannot serve them -- but each
    #: is one ELEMENTAL Fortran expression, so the whole call is a single
    #: whole-array assignment and the count operand never needs to exist.
    #: The reference semantics is the numpy backend's ``_cast_`` map.
    _CAST_KERNEL_SPELLINGS = {
        "cast_double_to_float_values": "real(real({0}, c_float), c_double)",
        "cast_double_to_double_values": "({0})",
        "cast_double_to_int_values": "real(int({0}, c_int64_t), c_double)",
        "cast_double_to_bool_values": (
            "merge(1.0_c_double, 0.0_c_double, ({0}) /= 0.0_c_double)"
        ),
    }

    def _cast_kernel_call(self, instr: Instr) -> list[str] | None:
        if instr.op not in ("Call", "call"):
            return None
        spelling = self._CAST_KERNEL_SPELLINGS.get(
            str(instr.attributes.get("callee") or "")
        )
        if spelling is None or instr.res is None:
            return None
        output_argument = instr.attributes.get("ssa_output_argument")
        if (
            output_argument is None
            or len(instr.args) < 2
            or int(output_argument) < 0
            or int(output_argument) >= len(instr.args)
            or int(instr.args[int(output_argument)].id) != int(instr.res.id)
        ):
            return None
        source = self._operand(instr.args[0])
        if self._is_logical(instr.args[0]):
            # Every cast kernel spelling above expects a REAL operand -- a
            # comparison's LOGICAL result reaching one directly (for example
            # ``(a == b).to_dtype("float64")``) makes gfortran refuse the
            # conversion outright. Every other backend already stores a
            # comparison as a plain 0.0/1.0 double; normalize to that same
            # value here before applying the requested cast.
            source = _UNARY["bool_to_float64"].format(source)
        self._locals[instr.res.id] = self._typed(instr.res)
        return [f"    {_name(instr.res)} = {spelling.format(source)}"]

    def _indexed_base(self, collection: SSAValue) -> str:
        """The array an element address indexes: a heap arena's view."""

        if int(collection.id) in self._heap_elements:
            return f"{_name(collection)}_v"
        return self._operand(collection)

    def _element_target(self, collection: SSAValue) -> SSAValue:
        """The value an element store converts to: the arena's element."""

        element = self._heap_elements.get(int(collection.id))
        if element is None:
            return collection
        # A fresh identity: the cell's own id is typed ``ptr``, and the
        # conversion must read the element's dtype, not the cell's.
        return SSAValue(-1, element, (), collection.device, {})

    def _heap_refresh(self, value: SSAValue) -> list[str]:
        """Point a heap value's view at the arena its cell now holds."""

        if int(value.id) not in self._heap_views:
            return []
        return [
            f"    call c_f_pointer({_name(value)}, {_name(value)}_v, "
            f"[{_HEAP_VIEW_EXTENT}])"
        ]

    def _heap_statements(self, instr: Instr) -> list[str] | None:
        """Owned-heap allocation, arena copy and owner release.

        The C lane's spelling (``ssa_c_backend``, ``Alloca``) through the
        module helpers ``turing_heap_allocate`` / ``turing_heap_copy`` /
        ``turing_heap_release``: one block ``[previous][elements]`` linked
        into the owner cell, the result is the element address, and an
        invalid count or a failed allocation aborts.
        """

        from .ssa_heap_allocation import (
            require_heap_owner, validate_heap_allocation, validate_heap_copy,
        )

        if instr.op == "Alloca":
            try:
                count, owner, layout = validate_heap_allocation(instr)
            except (KeyError, ValueError) as error:
                self.shortfalls.append(FortranShortfall("Alloca", "", str(error)))
                return [f"    ! UNSUPPORTED {instr.op}"]
            self._locals[instr.res.id] = self._typed(instr.res)
            zero = ".true." if instr.attributes.get("zero_initialize") else ".false."
            return [
                f"    {_name(instr.res)} = turing_heap_allocate("
                f"{_name(owner)}, int({self._operand(count)}, c_int64_t), "
                f"{int(layout.byte_size)}_c_int64_t, {zero})",
                *self._heap_refresh(instr.res),
            ]
        if instr.op not in ("Call", "call"):
            return None
        heap_abi = instr.attributes.get("native_heap_abi")
        if heap_abi == "copy_elements":
            try:
                destination, source, count, layout = validate_heap_copy(instr)
            except (KeyError, ValueError) as error:
                self.shortfalls.append(FortranShortfall("Call", "", str(error)))
                return [f"    ! UNSUPPORTED {instr.op}"]
            if not {int(destination.id), int(source.id)} <= set(self._heap_elements):
                self.shortfalls.append(FortranShortfall(
                    "Call", "", "heap copy operands must be heap arenas",
                ))
                return [f"    ! UNSUPPORTED {instr.op}"]
            return [
                f"    call turing_heap_copy({_name(destination)}, "
                f"{_name(source)}, int({self._operand(count)}, c_int64_t)"
                f" * {int(layout.byte_size)}_c_int64_t)"
            ]
        if heap_abi == "release_owner":
            if len(instr.args) != 1 or instr.res is not None:
                self.shortfalls.append(FortranShortfall(
                    "Call", "", "heap release requires one owner and no result",
                ))
                return [f"    ! UNSUPPORTED {instr.op}"]
            require_heap_owner(instr.args[0])
            return [f"    call turing_heap_release({_name(instr.args[0])})"]
        return None

    def _indexed_store(self, instr: Instr) -> list[str] | None:
        """``collection[i] = value``, without materialising an address.

        A ``GetElementPtr``/``Store`` pair is how a pointer-based backend
        writes one iteration's value into a resident collection.  Fortran
        indexes the array directly, so the address never becomes a value and
        the pair collapses into one assignment.
        """

        if _static_span_assignment(instr):
            # Tensor lowering preserves the normalized authored axes beside
            # this seven-operand kernel ABI. A Metrics span write (including
            # a one-element span) is an in-place assignment, not an unknown
            # intrinsic or a new output array. Read those exact axes.
            axes = tuple(instr.attributes.get("basic_index_axes") or ())
            base, value = instr.args[0], instr.args[5]
            shape = tuple(instr.attributes.get("basic_index_source_shape") or ())
            if len(shape) != 1 or len(axes) != 1:
                return None
            positions, drop_axis = axes[0]
            positions = tuple(map(int, positions))
            if any(position < 0 or position >= int(shape[0]) for position in positions):
                return None
            if not positions:
                return []
            if drop_axis:
                if len(positions) != 1:
                    return None
                subscript = str(positions[0] + 1)
            else:
                subscript = "[" + ", ".join(str(position + 1) for position in positions) + "]"
            expression = self._operand(value)
            if tuple(self._typed(value).shape) and _element_count(tuple(self._typed(value).shape)) == 1:
                expression = f"sum({expression})"
            return [f"    {self._operand(base)}({subscript}) = {expression}"]
        if instr.op not in ("Store", "store") or len(instr.args) != 2:
            return None
        source, address = instr.args
        producer = self._address_producers.get(address.id)
        if producer is None and int(address.id) in self._heap_elements:
            # A grown arena's address is published into the sequence's cell.
            return [
                f"    {_name(address)} = {self._operand(source)}",
                *self._heap_refresh(address),
            ]
        if producer is None:
            if int(address.id) in self._field_reference_phis:
                expression = self._coerce_value_to_target(address, source, self._operand(source))
                return [f"    {self._operand(address)} = {expression}"]
            if int(address.id) not in self.array_base_ids:
                # Authored ctrl.n += 1 in a retained while body lowers to
                # Store(value, the scalar record formal). That formal is the
                # storage cell, not a GetElementPtr result. C/LLVM write its
                # incoming pointer; Fortran writes its reference dummy. Do not
                # manufacture an array or change the scalar's semantic rank.
                if (
                    int(address.id) in self.mutated_base_ids
                    and int(address.id) in self._formal_value_ids
                    and not _is_array(self._typed(address))
                    and str(self._typed(address).dtype) not in {"ptr", "opaque_ref"}
                ):
                    expression = self._coerce_value_to_target(
                        address, source, self._operand(source),
                    )
                    return [f"    {self._operand(address)} = {expression}"]
                return None
            return [
                f"    {self._operand(address)}(1) = {self._operand(source)}"
            ]
        collection, positions = producer
        self._consumed.add(address.id)
        # SSA induction values are 0-based; Fortran subscripts start at 1. A
        # subscript must be an integer, but an index carried in the f64 working
        # type is a real, so truncate it explicitly rather than lean on the
        # legacy real-index extension.
        subscripts = ", ".join(
            (
                f"{self._operand(position)} + 1"
                if str(self._typed(position).dtype or "") in _INTEGER_DTYPES
                else f"int({self._operand(position)}) + 1"
            )
            for position in positions
        )
        source_expression = self._operand(source)
        target = self._element_target(collection)
        collection_dtype = str(self._typed(target).dtype or self.dtype)
        source_dtype = str(self._typed(source).dtype or self.dtype)
        if source_dtype == "opaque_ref" and collection_dtype not in _INTEGER_DTYPES:
            # Object scalar arenas are fixed-width f64 words. Preserve an
            # opaque handle's bits exactly instead of numerically converting
            # i64 through a lossy real value.
            source_expression = f"transfer({source_expression}, 0.0_c_double)"
        else:
            source_expression = self._coerce_value_to_target(
                target, source, source_expression
            )
        return [
            f"    {self._indexed_base(collection)}({subscripts})"
            f" = {source_expression}"
        ]

    def _collect_address_producers(self) -> None:
        """Index every ``GetElementPtr`` that addresses a collection slot."""

        for block in self.function.blocks.values():
            for instr in block.instrs:
                if instr.op not in ("GetElementPtr", "getelementptr") or instr.res is None:
                    continue
                # Aggregate result extraction is handled by _region_call and
                # carries its index as metadata. Ordinary tensor addressing
                # carries the collection followed by one index per rank.
                if len(instr.args) < 2:
                    continue
                collection = instr.args[0]
                positions = tuple(instr.args[1:])
                self._address_producers[instr.res.id] = (collection, positions)
                if int(collection.id) in self._heap_elements:
                    self._heap_indexed.add(int(collection.id))
                if instr.attributes.get("binding") == "collection_publication":
                    # A collection is written once per iteration, so it holds
                    # one element per trip and its extent comes from the loop.
                    self._collections[collection.id] = positions[0]

        stored_addresses = {
            instr.args[1].id
            for block in self.function.blocks.values()
            for instr in block.instrs
            if instr.op in ("Store", "store") and len(instr.args) == 2
        }
        self._mutated_arrays = {
            collection.id
            for address_id, (collection, _positions) in self._address_producers.items()
            if address_id in stored_addresses
        }

    def _collection_extent(self, induction: SSAValue) -> str | None:
        """The trip count governing a collection, as a Fortran expression.

        The loop's own exit test states it -- ``induction < bound`` in the
        header -- so the bound is read from there rather than assumed. It is
        typically a control uniform, which is already a dummy argument, so
        the collection can be declared explicit-shape over it.
        """

        for block in self.function.blocks.values():
            for instr in block.instrs:
                operation = (
                    instr.attributes.get("tensor_operation") or instr.op
                )
                if operation not in ("Lt", "Le", "less", "less_equal"):
                    continue
                if len(instr.args) != 2 or instr.args[0].id != induction.id:
                    continue
                return _name(instr.args[1])
        return None

    def _loop_variable(self) -> str:
        """An integer loop index, declared alongside the locals."""

        name = f"i_loop{len(self._loop_variables)}"
        self._loop_variables.append(name)
        return name

    def _constant_integer(self, value: SSAValue) -> int | None:
        for candidate_block in self.function.blocks.values():
            for candidate in candidate_block.instrs:
                if (
                    candidate.res is None
                    or int(candidate.res.id) != int(value.id)
                    or candidate.op not in {"Const", "const"}
                ):
                    continue
                held = candidate.attributes.get(
                    "constant", candidate.attributes.get("value")
                )
                if isinstance(held, (bool, int, float)):
                    return int(held)
                llvm_literal = candidate.attributes.get("llvm_literal")
                if isinstance(llvm_literal, str):
                    match = re.fullmatch(
                        r"i(?:1|8|16|32|64)\s+([-+]?\d+)",
                        llvm_literal.strip(),
                    )
                    if match is not None:
                        return int(match.group(1))
        return None

    def _pointer_array_tensor_kernel(
        self, block: BasicBlock, index: int,
    ) -> list[str] | None:
        """Legalize the complete pointer-table stack/cat group to Fortran."""

        pointer_array = block.instrs[index]
        if pointer_array.op != "PointerArray" or pointer_array.res is None:
            return None
        call = next((
            candidate
            for candidate in block.instrs[index + 1:]
            if candidate.op in {"Call", "call"}
            and candidate.args
            and int(candidate.args[0].id) == int(pointer_array.res.id)
            and str(candidate.attributes.get("callee") or "") in {
                "stack_double", "cat_double",
            }
        ), None)
        if call is None or call.res is None:
            return None
        callee = str(call.attributes.get("callee"))
        dim_position = 4 if callee == "stack_double" else 5
        if dim_position >= len(call.args):
            return None
        dim = self._constant_integer(call.args[dim_position])
        if dim is None:
            return None
        operation = "stack" if callee == "stack_double" else "concat"
        semantic = Instr(
            operation,
            list(pointer_array.args),
            call.res,
            attributes={"dim": int(dim)},
            source_span=call.source_span,
        )
        statements = self._statements(semantic)
        if statements is None:
            return None
        self._locals[int(call.res.id)] = self._typed(call.res)
        self._consumed.add(int(pointer_array.res.id))
        self._consumed.add(int(call.res.id))
        return statements

    def _memcpy_call(self, instr: Instr) -> list[str] | None:
        """Express a typed LLVM memcpy as a byte-count-bounded slice copy."""

        if not (
            instr.op in {"Call", "call"}
            and str(instr.attributes.get("callee") or "").startswith(
                "llvm.memcpy"
            )
            and len(instr.args) >= 3
        ):
            return None
        destination, source, byte_count = instr.args[:3]
        destination_type = str(self._typed(destination).dtype or self.dtype)
        source_type = str(self._typed(source).dtype or self.dtype)
        if destination_type != source_type:
            return None
        byte_width = {
            "bool": 1, "i1": 1,
            "int32": 4, "i32": 4, "float32": 4,
            "int64": 8, "i64": 8, "float64": 8, "double": 8,
        }.get(destination_type.casefold())
        if byte_width is None:
            return None
        destination_rank = max(
            len(tuple(self._typed(destination).shape or ())),
            int(self.dynamic_array_ranks.get(int(destination.id), 0)),
            1 if int(destination.id) in self.array_base_ids else 0,
        )
        source_rank = max(
            len(tuple(self._typed(source).shape or ())),
            int(self.dynamic_array_ranks.get(int(source.id), 0)),
            1 if int(source.id) in self.array_base_ids else 0,
        )
        if destination_rank == source_rank and destination_rank > 1:
            # Imported tensor helpers spell a whole-array copy as LLVM memcpy
            # over ``product(shape) * sizeof(element)``. Fortran already has
            # the semantic operation: conformable array assignment. Prove
            # this is that full-copy pattern from SSA dependencies before
            # discarding the byte-count carrier; a partial memcpy must not be
            # widened silently.
            count_value = byte_count
            producer = self._producers.get(int(count_value.id))
            while (
                producer is not None
                and producer.op in {"SExt", "ZExt", "Trunc", "BitCast"}
                and len(producer.args) == 1
            ):
                count_value = producer.args[0]
                producer = self._producers.get(int(count_value.id))
            if producer is not None and producer.op in {"Mul", "mul"}:
                width_operands = tuple(
                    value for value in producer.args
                    if self._constant_integer(value) == byte_width
                )
                if len(width_operands) == 1:
                    element_count = next(
                        value for value in producer.args
                        if value is not width_operands[0]
                    )
                    argument_names = tuple(
                        self.function.metadata.get("llvm_argument_names", ())
                    )
                    shape_ids = {
                        int(argument.id)
                        for position, argument in enumerate(self.function.args)
                        if position < len(argument_names)
                        and str(argument_names[position]) == "shape"
                    }
                    pending = [element_count]
                    visited: set[int] = set()
                    depends_on_shape = False
                    while pending:
                        value = pending.pop()
                        value_id = int(value.id)
                        if value_id in visited:
                            continue
                        visited.add(value_id)
                        if value_id in shape_ids:
                            depends_on_shape = True
                            break
                        dependency = self._producers.get(value_id)
                        if dependency is not None:
                            pending.extend(dependency.args)
                    if depends_on_shape:
                        return [
                            f"    {self._operand(destination)} = "
                            f"{self._operand(source)}"
                        ]
        if destination_rank != 1 or source_rank != 1:
            return None
        count = self._operand(byte_count)
        upper = f"int(({count}) / {byte_width}_c_int64_t, c_int64_t)"
        destination_name = self._operand(destination)
        source_name = self._operand(source)
        return [
            f"    {destination_name}(1:{upper}) = "
            f"{source_name}(1:{upper})"
        ]

    def _sequence_live_length(self, source: SSAValue) -> str | None:
        """The live row count of a resident sequence operand, or None.

        Sequence lowering passes the mutable length cell as an ordinary
        formal whose ``sequence_length_for`` receipt names the arena's
        descriptor; its first element is the live length.  This is the
        same edge the C emitter reads (``sequence_extent_parts``).
        """

        accounting = dict(source.accounting or {})
        if tuple(accounting.get("sequence_row_shape") or ()):
            return None
        static_length = accounting.get("sequence_static_length")
        if static_length is not None:
            return f"{int(static_length)}_c_int64_t"
        sequence_ids = {
            int(candidate)
            for candidate in (
                accounting.get("sequence_id"),
                accounting.get("compiler_frame_sequence_id"),
                int(source.id),
            )
            if candidate is not None
        }
        length_cells = tuple(
            formal
            for formal in self.function.args
            if (formal.accounting or {}).get("sequence_length_for") is not None
            and int(formal.accounting["sequence_length_for"]) in sequence_ids
        )
        if len(length_cells) != 1:
            return None
        return f"{_name(length_cells[0])}(1)"

    def _sequence_reduction(
        self, instr: Instr, operation: str,
    ) -> list[str] | None:
        """``max``/``min``/``sum``/``all``/``any`` over a resident sequence.

        Program: ``xs = [n, 7, -2, n * 2]; return max(xs) * 100 + min(xs)``
        (corpus c150).  Wrong record: the arena operand's SSA occurrence is
        shapeless, so the reduction took the scalar-identity path and wrote
        ``t9 = t6``, which gfortran refuses (ranks 0 and 1).  Rule: a
        sequence of scalar rows reduces over its live length, read from its
        length cell, left to right as Python and the C emitter do; ``max``
        and ``min`` of no rows stop with the C runtime's error 74 (Python's
        ValueError) and never read a row; a NaN row propagates.
        """

        if operation not in ("max", "min", "sum", "all", "any"):
            return None
        if not instr.args:
            return None
        source = instr.args[0]
        # Program: ``ys = [5] * (n % 4); ys.append(n); sum(ys)`` (E22a).  A
        # heap sequence's operand is its pointer cell, whose (1,) shape is
        # the cell, not the rows; its rows are its view over the live length.
        heap = int(source.id) in self._heap_elements
        if tuple(source.shape or ()) and not heap:
            return None
        accounting = dict(source.accounting or {})
        if not (
            heap
            or accounting.get("sequence_arena")
            or accounting.get("program_abi_storage") in ("span", "sequence")
        ):
            return None
        if len(instr.args) not in ((1, 2) if operation == "sum" else (1,)):
            return None
        length = self._sequence_live_length(source)
        if length is None:
            return None
        target = _name(instr.res)
        rows = self._indexed_base(source)
        if int(source.id) in self._heap_elements:
            self._heap_indexed.add(int(source.id))
        row_dtype = str(self._element_target(source).dtype or self.dtype)
        index = f"turing_red_{instr.res.id}_i"
        accumulator = f"turing_red_{instr.res.id}"
        result_kind = _declaration(instr.res, elemental=True)
        real_rows = row_dtype not in _INTEGER_DTYPES
        logical_rows = row_dtype in _LOGICAL_DTYPES
        if logical_rows and operation not in ("all", "any"):
            return None
        lines = [
            "    block",
            f"      integer(c_int64_t) :: {index}",
            f"      {result_kind} :: {accumulator}",
        ]
        if operation in ("all", "any"):
            # A row's truth is ``!= 0`` (NaN is truthy), as in Python and C.
            logical_result = str(instr.res.dtype or "") in _LOGICAL_DTYPES
            truth = ".true." if logical_result else "1"
            falsity = ".false." if logical_result else "0"
            initial, found = (
                (truth, falsity) if operation == "all" else (falsity, truth)
            )
            row_truth = (
                f"{rows}({index})" if logical_rows
                else f"{rows}({index}) /= 0"
            )
            condition = (
                f".not. ({row_truth})" if operation == "all" else row_truth
            )
            lines.extend((
                f"      {accumulator} = {initial}",
                f"      do {index} = 1, {length}",
                f"        if ({condition}) {accumulator} = {found}",
                "      end do",
            ))
        elif operation == "sum":
            start = (
                self._operand(instr.args[1]) if len(instr.args) == 2 else "0"
            )
            lines.extend((
                f"      {accumulator} = {start}",
                f"      do {index} = 1, {length}",
                f"        {accumulator} = {accumulator} + {rows}({index})",
                "      end do",
            ))
        else:
            comparison = ">" if operation == "max" else "<"
            nan_clause = (
                f" .or. {rows}({index}) /= {rows}({index})"
                if real_rows else ""
            )
            lines.extend((
                f"      if ({length} <= 0) error stop 74",
                f"      {accumulator} = {rows}(1)",
                f"      do {index} = 2, {length}",
                f"        if ({rows}({index}) {comparison} {accumulator}"
                f"{nan_clause}) {accumulator} = {rows}({index})",
                "      end do",
            ))
        lines.extend((
            f"      {target} = {accumulator}",
            "    end block",
        ))
        return lines

    def _python_int_statements(self, instr: Instr) -> list[str] | None:
        """Python ``int`` arithmetic on int64: Python's value or C's fault.

        Program: c910-c912 (``a + b``, ``-a``, ``abs(a)``, ``a // b``,
        ``a % b``, ``a << b``, ``a >> b``, ``a / b`` on ints at the int64
        edges).  Wrong records: this lane ignored the integer arithmetic
        policy the C and LLVM lanes read -- ``+ - *`` wrapped (and needed
        -funsigned), ``(-2**63) // 3`` and ``(2**63 - 1) // -2`` overflowed
        ``a - modulo(a, b)``, ``// 0``, ``% 0`` and ``-2**63 // -1`` trapped
        the host with SIGFPE, ``1 << 64`` gave 0, ``1 << -1`` gave
        INT64_MIN, and ``(2**53 + 1) / 3`` rounded twice.  Rule: the same
        predicates as C (``python_int_overflow_checked``,
        ``python_int_operation``, ``python_int_true_division``) choose the
        same statements, and each fault is the C lane's code through this
        lane's ``error stop`` (``native_faults``: INT_OVERFLOW 86,
        NEGATIVE_SHIFT_COUNT 87, INT_ZERO_DIVISION 88,
        INT_TRUE_DIVISION_INEXACT 91).  Every guarded operation runs on a
        safe operand, so nothing traps or overflows natively.
        """

        from .native_faults import (
            INT_OVERFLOW, INT_TRUE_DIVISION_INEXACT, INT_ZERO_DIVISION,
            NEGATIVE_SHIFT_COUNT,
        )
        from .ssa_llvm_backend import (
            python_int_operation, python_int_overflow_checked,
            python_int_true_division,
        )

        op = instr.op
        if instr.res is None or tuple(instr.res.shape or ()):
            return None

        def signed_operands() -> bool:
            for value in instr.args:
                layout = resolve_dtype_layout(
                    str(self._typed(value).dtype or self.dtype)
                )
                if layout is None or layout.kind != "int":
                    return False
            return True

        def operands() -> list[str] | None:
            args = [self._operand(value) for value in instr.args]
            if len(args) == 2:
                args = self._conform(instr, args)
                if args is None:
                    return None
            return [f"int({argument}, c_int64_t)" for argument in args]

        target = _name(instr.res)
        int64_min = "(-huge(0_c_int64_t) - 1_c_int64_t)"

        def stop(condition: str, code: int) -> str:
            return f"    if ({condition}) error stop {int(code)}"

        if python_int_true_division(instr):
            if not signed_operands():
                return None
            args = operands()
            if args is None:
                return None
            left, right = args

            def exact(value: str) -> str:
                # A double is the int exactly when it is below 2**63 and
                # converts back to it; the conversion reads a guarded value.
                double = f"real({value}, c_double)"
                fits = f"({double} < 9223372036854775808.0_c_double)"
                return (
                    f"({fits} .and. int(merge({double}, 0.0_c_double, "
                    f"{fits}), c_int64_t) == {value})"
                )

            return [
                stop(f"{right} == 0_c_int64_t", INT_ZERO_DIVISION),
                stop(
                    f".not. ({exact(left)} .and. {exact(right)})",
                    INT_TRUE_DIVISION_INEXACT,
                ),
                f"    {target} = (real({left}, c_double) / "
                f"real({right}, c_double))",
            ]

        if str(instr.res.dtype or self.dtype) != "int64":
            return None
        checked_ops = {"Add", "Sub", "Mul", "Neg", "Abs", "abs"}
        if op in checked_ops:
            if not python_int_overflow_checked(instr):
                return None
        elif op in {"Shl", "Shr", "FloorDiv", "Mod"}:
            if not python_int_operation(instr):
                return None
        else:
            return None
        if not signed_operands():
            return None
        arity = 1 if op in {"Neg", "Abs", "abs"} else 2
        if len(instr.args) != arity:
            return None
        args = operands()
        if args is None:
            return None

        if op in {"Add", "Sub", "Mul"}:
            # Exact in kind 16 (an int64 product is below 2**126).
            wide = f"{target}_wide"
            self._discard_declarations[wide] = "integer(16)"
            symbol = {"Add": "+", "Sub": "-", "Mul": "*"}[op]
            return [
                f"    {wide} = (int({args[0]}, 16) {symbol} int({args[1]}, 16))",
                stop(
                    f"{wide} > int(huge(0_c_int64_t), 16) .or. "
                    f"{wide} < int({int64_min}, 16)",
                    INT_OVERFLOW,
                ),
                f"    {target} = int({wide}, c_int64_t)",
            ]
        if op in {"Neg", "Abs", "abs"}:
            (value,) = args
            spelled = f"(-{value})" if op == "Neg" else f"abs({value})"
            return [
                stop(f"{value} == {int64_min}", INT_OVERFLOW),
                f"    {target} = {spelled}",
            ]
        left, right = args
        if op in {"Shl", "Shr"}:
            statements = [stop(f"{right} < 0_c_int64_t", NEGATIVE_SHIFT_COUNT)]
            if op == "Shr":
                # Python ``>>`` floors: arithmetic, and 0 / -1 past 63 bits.
                return statements + [
                    f"    {target} = shifta({left}, "
                    f"int(min({right}, 63_c_int64_t)))",
                ]
            # ``<<`` is exact or INT_OVERFLOW: past 63 bits only 0 survives;
            # otherwise shifting back must restore the operand.
            return statements + [
                f"    if ({right} > 63_c_int64_t) then",
                stop(f"{left} /= 0_c_int64_t", INT_OVERFLOW).replace(
                    "    if", "      if", 1,
                ),
                f"      {target} = 0_c_int64_t",
                "    else",
                f"      {target} = shiftl({left}, int({right}))",
                stop(
                    f"shifta({target}, int({right})) /= {left}", INT_OVERFLOW,
                ).replace("    if", "      if", 1),
                "    end if",
            ]
        statements = [stop(f"{right} == 0_c_int64_t", INT_ZERO_DIVISION)]
        if op == "Mod":
            # ``modulo`` takes the divisor's sign, as Python's ``%``; a
            # divisor of -1 always leaves 0, so 1 stands in for it and
            # ``-2**63 % -1`` never reaches the native divide.
            return statements + [
                f"    {target} = modulo({left}, merge(1_c_int64_t, {right}, "
                f"{right} == -1_c_int64_t))",
            ]
        # Python floors; Fortran's ``/`` truncates.  The truncated quotient
        # steps down once when the remainder's sign differs from the
        # divisor's -- no intermediate leaves int64 (``a - modulo(a, b)``
        # did at -2**63 // 3).  ``-2**63 // -1`` is 2**63: INT_OVERFLOW.
        return statements + [
            stop(
                f"{left} == {int64_min} .and. {right} == -1_c_int64_t",
                INT_OVERFLOW,
            ),
            f"    {target} = ({left} / {right})",
            f"    if (mod({left}, {right}) /= 0_c_int64_t .and. "
            f"((mod({left}, {right}) < 0_c_int64_t) .neqv. "
            f"({right} < 0_c_int64_t))) {target} = {target} - 1_c_int64_t",
        ]

    def _statements(self, instr: Instr) -> list[str] | None:
        """Ops that are a Fortran *statement* rather than one expression.

        A running sum or an indexed assignment has no single-expression
        intrinsic form, so returning None from ``_expression`` and reporting a
        shortfall would be wrong -- Fortran expresses both directly, just as
        statements. Everything a single array expression can say stays in
        ``_expression``.
        """

        operation = instr.attributes.get("tensor_operation") or instr.op
        if instr.res is None:
            return None
        python_int = self._python_int_statements(instr)
        if python_int is not None:
            return python_int
        sequence_reduction = self._sequence_reduction(instr, operation)
        if sequence_reduction is not None:
            return sequence_reduction
        batched = self._batched_matmul(instr, operation)
        if batched is not None:
            return batched
        copied = tuple(instr.res.shape or ())
        if (
            operation in {"clone", "copy", "detach"} and len(instr.args) == 1
            and len(copied) == 1 and isinstance(copied[0], int)
            and (
                int(instr.res.id) in self.array_base_ids
                or int(instr.args[0].id) in self.array_base_ids
            )
        ):
            # An indexed array is declared assumed-size ``t(*)``, and
            # gfortran refuses a whole-array assignment to or from one
            # ("The upper bound in the last dimension must appear"),
            # measured on the signal-core elementwise loop
            # (``ir_identities.scalarize_elementwise_transcendentals``),
            # whose result buffer is a clone it then indexes.  The static
            # extent bounds the section on both sides.
            return [
                f"    {_name(instr.res)}(1:{int(copied[0])}) = "
                f"{self._operand(instr.args[0])}(1:{int(copied[0])})"
            ]
        if operation not in (
            "cumsum", "gather", "scatter", "index_set", "pad", "stack",
            "concat", "concatenate",
        ):
            return None
        target = _name(instr.res)

        if operation == "pad":
            if len(instr.args) != 1:
                return None
            source = self._operand(instr.args[0])
            source_shape = tuple(int(value) for value in instr.args[0].shape)
            rank = len(source_shape)
            pad = instr.attributes.get("pad", 0)
            if isinstance(pad, int):
                widths = [(int(pad), int(pad))] * rank
            elif (
                isinstance(pad, (tuple, list))
                and len(pad) == rank
                and all(
                    isinstance(pair, (tuple, list)) and len(pair) == 2
                    for pair in pad
                )
            ):
                widths = [tuple(map(int, pair)) for pair in pad]
            elif isinstance(pad, (tuple, list)) and len(pad) % 2 == 0:
                widths = [(0, 0)] * (rank - len(pad) // 2)
                widths.extend(
                    (int(pad[-2 * (axis + 1)]), int(pad[-2 * (axis + 1) + 1]))
                    for axis in range(len(pad) // 2)
                )
            else:
                return None
            mode = str(instr.attributes.get("mode", "constant"))
            if mode == "constant":
                value = _literal(instr.attributes.get("value", 0.0))
                sections = [
                    f"{left + 1}:{left + extent}"
                    for extent, (left, _right) in zip(source_shape, widths)
                ]
                return [
                    f"    {target} = {value}",
                    f"    {target}({', '.join(sections)}) = {source}",
                ]
            if mode != "edge":
                return None
            indices = [self._loop_variable() for _ in range(rank)]
            statements = []
            indent = "    "
            for index, extent, (left, right) in zip(
                indices, source_shape, widths
            ):
                statements.append(
                    f"{indent}do {index} = 1, {left + extent + right}"
                )
                indent += "  "
            source_indices = [
                f"min(max({index} - {left}, 1), {extent})"
                for index, extent, (left, _right) in zip(
                    indices, source_shape, widths
                )
            ]
            statements.append(
                f"{indent}{target}({', '.join(indices)}) = "
                f"{source}({', '.join(source_indices)})"
            )
            for _index in reversed(indices):
                indent = indent[:-2]
                statements.append(f"{indent}end do")
            return statements

        if operation == "gather":
            if len(instr.args) != 2 or len(instr.res.shape) != 1:
                return None
            source, indices = (self._operand(arg) for arg in instr.args)
            return [f"    {target} = {source}({indices} + 1)"]

        if operation == "index_set":
            if len(instr.args) != 2:
                return None
            base = self._operand(instr.args[0])
            value = self._operand(instr.args[1])
            rank = len(instr.res.shape)
            index = instr.attributes.get("slices")
            items = list(index) if isinstance(index, tuple) else [index]
            items.extend([slice(None)] * (rank - len(items)))
            if len(items) != rank:
                return None
            subscripts = []
            for axis, item in enumerate(items):
                extent = int(instr.res.shape[axis])
                if isinstance(item, int):
                    normalized = item + extent if item < 0 else item
                    subscripts.append(str(normalized + 1))
                elif isinstance(item, slice):
                    start, stop, step = item.indices(extent)
                    if step > 0:
                        subscripts.append(
                            f"{start + 1}:{stop}"
                            + ("" if step == 1 else f":{step}")
                        )
                    else:
                        # Python's stop is exclusive; for a descending
                        # Fortran triplet its inclusive endpoint is stop+2 in
                        # one-based coordinates.
                        subscripts.append(
                            f"{start + 1}:{stop + 2}:{step}"
                        )
                else:
                    return None
            if (
                tuple(instr.args[1].shape)
                and _element_count(tuple(instr.args[1].shape)) == 1
            ):
                value = f"sum({value})"
            return [
                f"    {target} = {base}",
                f"    {target}({', '.join(subscripts)}) = {value}",
            ]

        if operation in ("concat", "concatenate", "cat"):
            # Concatenation writes each source into its own run of the joined
            # dimension. Fortran has no general concat intrinsic, but a
            # section assignment per source says it exactly, at any rank.
            rank = len(instr.res.shape)
            if rank == 0:
                return None
            dim = int(instr.attributes.get("dim", 0)) % rank
            statements = []
            offset = 0
            for argument in instr.args:
                extent = int(argument.shape[dim]) if argument.shape else 1
                subscripts = [":"] * rank
                subscripts[dim] = f"{offset + 1}:{offset + extent}"
                statements.append(
                    f"    {target}({', '.join(subscripts)}) = "
                    f"{self._operand(argument)}"
                )
                offset += extent
            return statements

        if operation == "stack":
            # Stacking adds a new dimension, so each source fills one slice of
            # it -- a sequence of section assignments, which is exactly what
            # Fortran writes. Arrays are declared in SSA dimension order, so
            # the new axis sits where the op says it does.
            rank = len(instr.res.shape)
            if rank == 0:
                return None
            dim = int(instr.attributes.get("dim", 0)) % rank
            statements = []
            for position, argument in enumerate(instr.args, start=1):
                subscripts = [":"] * rank
                subscripts[dim] = str(position)
                statements.append(
                    f"    {target}({', '.join(subscripts)}) = "
                    f"{self._operand(argument)}"
                )
            return statements

        if operation == "cumsum":
            source = self._operand(instr.args[0])
            rank = len(instr.res.shape)
            if rank == 0:
                return None
            dim = int(instr.attributes.get("dim", 0)) % rank
            # Arrays are declared in SSA dimension order (see dims() in
            # emit()), so Fortran subscript k+1 is SSA dim k.
            axis = dim + 1
            index = self._loop_variable()
            def section(position: str) -> str:
                subscripts = [":"] * rank
                subscripts[axis - 1] = position
                return f"{target}({', '.join(subscripts)})"
            return [
                f"    {target} = {source}",
                f"    do {index} = 2, size({target}, {axis})",
                f"      {section(index)} = {section(index)} + "
                f"{section(f'{index} - 1')}",
                "    end do",
            ]

        # scatter: copy, then assign through the index vector. Fortran applies
        # a vector subscript elementwise, so no loop is needed.
        if len(instr.args) != 3:
            return None
        base, indices, values = (self._operand(a) for a in instr.args)
        if len(instr.res.shape) != 1:
            return None
        return [
            f"    {target} = {base}",
            # SSA indices are 0-based; Fortran subscripts start at 1.
            f"    {target}({indices} + 1) = {values}",
        ]

    def _expression(self, instr: Instr) -> str | None:
        op = instr.op
        if op == "HostCallbackPresent" and len(instr.args) == 1:
            # ``self.trace is not None``: the host passes a null function
            # pointer for an absent callable (turing-host-callback-v1).
            present = (
                "c_associated(transfer(int("
                f"{self._operand(instr.args[0])}, c_intptr_t), "
                "c_null_funptr))"
            )
            if instr.attributes.get("host_callback_present_when", True):
                return f"logical({present}, kind=c_bool)"
            return f"logical(.not. {present}, kind=c_bool)"
        if op in ("Call", "call"):
            # precompile_to_ssa.lower_fused_program_to_ssa wraps almost
            # every tensor op in Handler.Call (it names the C/LLVM kernel
            # symbol as "callee" for those backends), but it preserves the
            # original canonical op name under "tensor_operation" precisely
            # so a target that doesn't dispatch by callee symbol -- this one
            # -- can still recognise the operation. Without this, every
            # instruction coming from that lowering path reports as an
            # unsupported "Call" shortfall, even ops this emitter already
            # knows how to express (add, sin, sum, matmul, ...).
            tensor_operation = instr.attributes.get("tensor_operation")
            if tensor_operation is not None:
                op = str(tensor_operation)
            else:
                callee = str(instr.attributes.get("callee") or "")
                intrinsic = {
                    "pow": "{0} ** {1}",
                    "llvm.sqrt.f64": "sqrt({0})",
                    "llvm.fabs.f64": "abs({0})",
                    "llvm.round.f64": "anint({0})",
                    "llvm.trunc.f64": "aint({0})",
                    "llvm.floor.f64": "floor({0}, kind=c_int64_t)",
                    "llvm.ceil.f64": "ceiling({0}, kind=c_int64_t)",
                    # ``binary_value``'s atan2 arm (repository kernel; the
                    # LLVM lane's ``@atan2``, the C lane's libm atan2).
                    "atan2": "atan2({0}, {1})",
                }.get(callee)
                if intrinsic is None and len(instr.args) == 1:
                    # A call whose callee is simply the operation's own name,
                    # carrying no ``tensor_operation`` to recognise it by.
                    # These are the primitive-library functions the SSA
                    # lowering emits -- ``exp`` calling ``exp`` -- and the
                    # name is the whole identity. Consulting ``_UNARY`` here
                    # means one registration serves both spellings instead of
                    # this dict having to restate every intrinsic it already
                    # holds.
                    intrinsic = _UNARY.get(callee)
                if intrinsic is not None:
                    return intrinsic.format(*(self._operand(a) for a in instr.args))
                if callee in {"llvm.fcmp.ord", "llvm.fcmp.uno"} and len(instr.args) == 2:
                    left, right = (self._operand(a) for a in instr.args)
                    if callee.endswith(".ord"):
                        return (
                            f"((.not. ieee_is_nan({left})) .and. "
                            f"(.not. ieee_is_nan({right})))"
                        )
                    return f"(ieee_is_nan({left}) .or. ieee_is_nan({right}))"
        args = [self._operand(a) for a in instr.args]
        constant = instr.attributes.get("constant", None)

        # c634: uint64 values above INT64_MAX must stay native unsigned
        # across every operator, not int(..., c_int64_t) or REAL storage.
        # GNU's -funsigned kind owns the same width as the C uint buffer.
        unsigned_values = [value for value in instr.args
                           if _unsigned_dtype(str(self._typed(value).dtype or self.dtype))]
        unsigned_op = {"BitAnd": "bitand", "BitOr": "bitor", "BitXor": "bitxor"}.get(op, op)
        if unsigned_values and unsigned_op in _BINARY and len(args) == 2:
            shift = unsigned_op in {"Shl", "Shr", "shl", "shr"}
            operand_dtypes = {str(self._typed(value).dtype) for value in instr.args}
            if not shift and len(operand_dtypes) != 1:
                # Promotions must be explicit SSA Casts: the printer does not
                # get to choose a signed/unsigned mixed-domain value contract.
                return None
            if unsigned_op in {"ULt", "ULe", "UGt", "UGe"}:
                return {"ULt": "({0} < {1})", "ULe": "({0} <= {1})",
                        "UGt": "({0} > {1})", "UGe": "({0} >= {1})"}[unsigned_op].format(*args)
            if shift:
                intrinsic = "shiftr" if unsigned_op in {"Shr", "shr"} else "shiftl"
                return f"{intrinsic}({args[0]}, int({args[1]}, c_int64_t))"
            if unsigned_op in {"FloorDiv", "floordiv"}:
                return f"({args[0]} / {args[1]})"
            if unsigned_op in {"Div", "truediv"} and str(instr.res.dtype or self.dtype) not in _INTEGER_DTYPES:
                return f"(real({args[0]}, c_double) / real({args[1]}, c_double))"
            return _BINARY[unsigned_op].format(*args)
        if unsigned_values and op in {"Abs", "abs"} and len(args) == 1:
            return args[0]

        if op in {"SiToFp", "UiToFp"} and len(instr.args) == 1 and self._is_logical(instr.args[0]):
            return _UNARY["bool_to_float64"].format(args[0])

        if op in {"LAnd", "LOr", "logical_and", "logical_or"} and len(args) == 2:
            logical_args = []
            for value, expression in zip(instr.args, args):
                if (
                    self.dynamic_array_ranks.get(int(instr.res.id), 0) == 0
                    and self.dynamic_array_ranks.get(int(value.id), 0) > 0
                ):
                    rank = self.dynamic_array_ranks[int(value.id)]
                    expression += "(" + ", ".join(
                        "1" for _ in range(rank)
                    ) + ")"
                if self._is_logical(value):
                    logical_args.append(expression)
                    continue
                zero = self._truth_zero(value)
                logical_args.append(f"({expression} /= {zero})")
            operator = ".and." if op in {"LAnd", "logical_and"} else ".or."
            return f"({logical_args[0]} {operator} {logical_args[1]})"

        if op in {"And", "Or", "Xor"} and len(instr.args) == 2 and all(
            self._is_logical(value) for value in instr.args
        ):
            logical_operator = {
                "And": ".and.", "Or": ".or.", "Xor": ".neqv."
            }[op]
            return f"({args[0]} {logical_operator} {args[1]})"

        if op in {"And", "Or", "Xor"} and len(args) == 2:
            expression = _BINARY[op].format(*(
                f"int({argument}, c_int64_t)" for argument in args
            ))
            if str(instr.res.dtype or self.dtype) in _INTEGER_DTYPES:
                kind = (
                    "c_int64_t"
                    if str(instr.res.dtype or self.dtype).endswith("64")
                    else "c_int"
                )
                return f"int({expression}, {kind})"
            return f"real({expression}, c_double)"

        # Public source lowering uses the canonical Invert opcode. Both
        # spellings name the same existing integer/logical complement rule.
        if op in {"invert", "Invert"} and len(args) == 1:
            source_dtype = str(self._typed(instr.args[0]).dtype).casefold()
            if source_dtype in _LOGICAL_DTYPES:
                return f"(.not. {args[0]})"
            if "int" in source_dtype:
                return f"not({args[0]})"
            # Source ``~`` is unambiguously integer even when an upstream
            # source region has not yet refined its scalar dtype.  Preserve
            # integer bit semantics and convert back only when the result ABI
            # remains the generic scalar dtype.
            expression = f"not(int({args[0]}, c_int64_t))"
            if str(instr.res.dtype or self.dtype) in _INTEGER_DTYPES:
                return expression
            return f"real({expression}, c_double)"

        bitwise_op = {
            "BitAnd": "bitand",
            "BitOr": "bitor",
            "BitXor": "bitxor",
        }.get(op, op)
        if bitwise_op in {
            "bitand", "bitor", "bitxor", "shl", "shr",
        } and len(args) == 2:
            if all(self._is_logical(value) for value in instr.args):
                logical = {
                    "bitand": ".and.",
                    "bitor": ".or.",
                    "bitxor": ".neqv.",
                }.get(bitwise_op)
                if logical is None:
                    return None
                return f"({args[0]} {logical} {args[1]})"
            # Every nested bit expression uses one kind.  Keeping an authored
            # c_int32 operand unchanged while widening only a generic/real
            # neighbour lets an inlined ``ior(i32, i32)`` meet ``not(i64)`` in
            # an outer ``iand``, which Fortran correctly rejects.
            integer_args = [
                f"int({argument}, c_int64_t)" for argument in args
            ]
            expression = _BINARY[bitwise_op].format(*integer_args)
            if str(instr.res.dtype or self.dtype) in _INTEGER_DTYPES:
                return expression
            return f"real({expression}, c_double)"

        # A string word is its typed signed 64-bit fnv1a identity.  It is not a
        # numerical value and is never carried through floating-point bits.
        if op == "string_token":
            token = int(instr.attributes["token"])
            return f"{token}_c_int64_t"

        if op == "StaticRef":
            return f"{int(instr.attributes['reference_handle'])}_c_int64_t"

        # A token comparison is a direct identity test on typed i64 values.
        if instr.attributes.get("string_compare") and op in (
            "equal", "not_equal", "Eq", "Ne"
        ) and len(args) == 2:
            comparator = "==" if op in ("equal", "Eq") else "/="
            return f"({args[0]} {comparator} {args[1]})"

        if (
            op.casefold() in {"sin", "cos"} and len(args) == 1
            and self.trig_solver != "intrinsic"
        ):
            from .bounded_constants import materialize_pi

            shift = (
                0.0 if op.casefold() == "sin"
                else float(materialize_pi("literal").value) * 0.5
            )
            if self.trig_solver == "lut":
                self.uses_sin_table = True
                return _table_sin_fortran(args[0], shift)
            return _series_sin_fortran(args[0], shift)

        if op == "Pi":
            # The same materialisation the other three lanes use, so one
            # constant with one declared error bound serves all of them
            # instead of each spelling its own literal.
            from .bounded_constants import materialize_pi

            materialization = materialize_pi(
                instr.attributes.get("constant_solver") or "literal",
                instr.attributes.get("requested_epsilon"),
            )
            if materialization.value is None:
                return None
            return _literal(float(materialization.value))

        if op in ("Const", "const"):
            if constant is None and "llvm_literal" in instr.attributes:
                return _literal(_llvm_literal(instr.attributes["llvm_literal"]))
            if constant is None and "values" in instr.attributes:
                # An array constant carries its elements under "values", not
                # the scalar "constant" key.  Reading only "constant" here
                # yielded None and reported "cannot express literal None",
                # which named the missing key rather than the real content.
                values = instr.attributes["values"]
                if not instr.res.shape and not isinstance(values, (list, tuple)):
                    # ``tensor_from_list`` is also the historical spelling
                    # used for captured scalar and word constants.  Those
                    # values are already scalar; iterating a float is an
                    # error and iterating a word would silently turn it into
                    # an array of character tokens.
                    return _literal(
                    values,
                    instr.res.dtype if instr.res is not None else None,
                )
                return _array_literal(
                    values,
                    instr.res.shape,
                    dtype=instr.res.dtype or self.dtype,
                )
            if constant is None and instr.attributes.get("value") is not None:
                # Control-flow scalars (loop bounds, strides) are recorded
                # under "value" rather than "constant".  This is checked after
                # "values" on purpose: an array constant carries both keys,
                # with a vestigial "value" of None, so testing it first would
                # discard the real elements.
                payload = instr.attributes["value"]
                if (
                    isinstance(payload, (list, tuple))
                    and not payload
                    and instr.res is not None
                    and (
                        int(instr.res.id) in self.array_base_ids
                        or tuple(self._typed(instr.res).shape or ())
                    )
                ):
                    # An authored empty-sequence seed (``x = []``) feeding a
                    # sequence arena.  The arena's emptiness is carried by its
                    # separate length cell (seeded 0 through the workspace
                    # chain); the arena content itself is a fresh buffer, so
                    # a whole-array zero fill states exactly that.  Only the
                    # EMPTY seed is spelled here -- a populated list literal
                    # still refuses rather than being guessed at.  The fill's
                    # kind follows the DECLARED type (the typed view), not the
                    # SSA occurrence dtype: the declaration is the authority
                    # the emitted call sites are checked against.
                    return _literal(
                        0,
                        self._typed(instr.res).dtype or self.dtype,
                    )
                static_items = self._static_aggregate_constants.get(
                    int(instr.res.id)
                ) if instr.res is not None else None
                if static_items is not None:
                    typed = self._typed(instr.res)
                    return _array_literal(
                        [
                            float(item) if typed.dtype == "float64" else item
                            for item in static_items
                        ],
                        tuple(typed.shape),
                        dtype=typed.dtype,
                    )
                if (
                    isinstance(payload, (list, tuple))
                    and payload
                    and instr.res is not None
                    and not any(
                        isinstance(item, (list, tuple, str, bytes))
                        for item in payload
                    )
                    and tuple(self._typed(instr.res).shape or ())
                    == (len(payload),)
                ):
                    # A populated list literal whose declared shape is its
                    # own length (``[4, 6, 1]`` feeding ``sum``) is a rank-1
                    # array constant, stated element for element in the
                    # declared kind.  Any other shape still refuses below.
                    typed = self._typed(instr.res)
                    return _array_literal(
                        [
                            float(item) if typed.dtype == "float64" else item
                            for item in payload
                        ],
                        tuple(typed.shape),
                        dtype=typed.dtype or self.dtype,
                    )
                try:
                    return _literal(
                        payload,
                        instr.res.dtype if instr.res is not None else None,
                    )
                except FortranEmissionError as error:
                    raise FortranEmissionError(
                        f"{error}; function={self.function.name!r}; "
                        f"result_value_id={getattr(instr.res, 'id', None)!r}; "
                        f"attributes={instr.attributes!r}"
                    ) from error
            return _literal(
                constant,
                instr.res.dtype if instr.res is not None else None,
            )

        if op in ("Load", "load") and len(instr.args) == 1:
            if instr.attributes.get("record_field_slot_load"):
                return self._operand(instr.args[0])
            producer = self._address_producers.get(instr.args[0].id)
            if producer is not None:
                collection, positions = producer
                subscripts = ", ".join(
                    (
                        f"{self._operand(position)} + 1"
                        if str(self._typed(position).dtype or "") in _INTEGER_DTYPES
                        else f"int({self._operand(position)}) + 1"
                    )
                    for position in positions
                )
                loaded = f"{self._indexed_base(collection)}({subscripts})"
                if str(instr.res.dtype or "") == "opaque_ref" and str(
                    self._typed(self._element_target(collection)).dtype
                    or self.dtype
                ) not in _INTEGER_DTYPES:
                    return f"transfer({loaded}, 0_c_int64_t)"
                return loaded
            if int(instr.args[0].id) in self.array_base_ids:
                return f"{self._operand(instr.args[0])}(1)"

        if op in {"Cast", "CastLike", "cast_like"} and args:
            operand = args[0]
            source_rank = self.dynamic_array_ranks.get(
                int(instr.args[0].id), len(tuple(self._typed(instr.args[0]).shape))
            )
            result_rank = self.dynamic_array_ranks.get(
                int(instr.res.id), len(tuple(self._typed(instr.res).shape))
            )
            if source_rank > 0 and result_rank == 0:
                operand += "(" + ", ".join("1" for _ in range(source_rank)) + ")"
            if (
                str(instr.attributes.get("extraction_identity") or "")
                == "builtins.float"
                or str(instr.attributes.get("source_operator") or "") == "float"
            ):
                # Python float(...) is an authored conversion boundary, not
                # merely an assignment between coincidentally equal inferred
                # dtypes. Keep that conversion explicit after extracting a
                # scalar from resident array storage.
                return f"real({operand}, c_double)"
            return self._coerce_value_to_target(
                instr.res, instr.args[0], operand
            )

        structural = self._structural(instr, args, op)
        if structural is not None:
            return structural

        # Scalar operands recorded as attributes rather than SSA values.
        right = instr.attributes.get("right_scalar")
        left = instr.attributes.get("left_scalar")
        if right is not None and len(args) == 1:
            args = [args[0], _literal(right)]
        elif left is not None and len(args) == 1:
            args = [_literal(left), args[0]]

        axis = instr.attributes.get("axis")
        if axis is None:
            axis = instr.attributes.get("dim")
        if (
            op in ("sum", "prod", "mean", "max", "min")
            and axis is not None
            and instr.res is not None
            and instr.args
            # builtin ``min(n, 3)`` carries its second operand as ``dim``.
            and tuple(instr.args[0].shape or ())
        ):
            # Program: ``def f(y): return y.max(axis=0)`` with y (2, 3).
            # Rule: the DIM= form of the intrinsic over the same logical
            # indices (t0(i, j) is y[i-1][j-1]), one result per kept lane;
            # max/min take numpy's rule (a NaN in the lane is its result),
            # which MAXVAL alone skips.
            shape = tuple(instr.args[0].shape or ())
            if (
                not isinstance(axis, int) or not shape
                or not all(isinstance(item, int) for item in shape)
                or not -len(shape) <= axis < len(shape)
            ):
                return None
            axis %= len(shape)
            kept = shape[:axis] + shape[axis + 1:]
            if tuple(instr.res.shape or ()) != kept or (
                shape[axis] == 0 and op in ("max", "min")
            ):
                return None
            source = self._numeric(instr, args[:1])[0]
            dim = axis + 1
            if op in ("max", "min"):
                reduced = (
                    f"{'maxval' if op == 'max' else 'minval'}({source}, dim={dim})"
                )
                if str(instr.args[0].dtype) not in _INTEGER_DTYPES:
                    reduced = (
                        f"merge(sum({source}, dim={dim}, mask={source} /= {source}), "
                        f"{reduced}, any({source} /= {source}, dim={dim}))"
                    )
            elif op == "mean":
                reduced = (
                    f"(sum({source}, dim={dim}) / "
                    f"real(size({source}, dim={dim}), c_double))"
                )
            else:
                reduced = f"{'product' if op == 'prod' else 'sum'}({source}, dim={dim})"
            return reduced
        if (
            op in ("max", "min")
            and len(instr.args) == 1
            and instr.res is not None
            and tuple(instr.res.shape or ())
        ):
            # Program: ``max(y)`` over a (2, 3) span.  Wrong record:
            # ``maxval(y)`` was assigned to a (2, 3) result, so every element
            # read 5.0, where Python raises (a row's truth is ambiguous).
            # Rule: one operand reduced into an array is not a whole-array
            # reduction; it has no registered expression.
            return None
        if op in _REDUCTION and len(args) == 1:
            if op == "sum" and self._is_logical(instr.args[0]):
                # Summing a mask counts its true elements, which Fortran
                # states directly; SUM rejects a LOGICAL argument outright.
                return f"count({args[0]})"
            if op in ("all", "any"):
                # Program: ``any([x > n for x in xs])`` (corpus c240).  Wrong
                # record: a float64 result made ``_numeric`` turn the mask
                # operand into REAL, and ANY/ALL take only LOGICAL.  Rule:
                # the operand is a mask (a number is its truth, != 0); the
                # LOGICAL result is converted where it is assigned.
                if not self._is_logical(instr.args[0]):
                    return _REDUCTION[op].format(f"({args[0]} /= 0)")
                return _REDUCTION[op].format(args[0])
            args = self._numeric(instr, args)
            rule = max_step_rule(instr)
            if (
                rule is not None and op in ("max", "min")
                and (
                    len(tuple(instr.args[0].shape or ())) == 1
                    or (
                        not tuple(instr.args[0].shape or ())
                        and int((instr.args[0].accounting or {}).get(
                            "program_abi_rank"
                        ) or 0) == 1
                    )
                )
            ):
                return fortran_reduction(rule, op == "max", args[0])
            return _REDUCTION[op].format(*args)
        if op in _TERNARY and len(args) == 3:
            return _TERNARY[op].format(*self._numeric(instr, args))
        if op in ("max", "min") and len(args) == 2 and max_step_rule(instr):
            # Builtin ``max(a, b)`` of one-element tensors: kept out of
            # ``_BINARY``, whose membership other sites read as "elementwise
            # with two operands" for the one-operand reduction too.
            conformed = self._conform(instr, args)
            if conformed is None:
                return None
            a, b = self._numeric(instr, conformed)
            return fortran_step(max_step_rule(instr), op == "max", a, b)
        if op in _BINARY and len(args) == 2:
            template = _BINARY[op]
            # Shape first, then type. Conforming subscripts an operand to
            # index away an extent-one dimension, and Fortran will not
            # subscript the result of an intrinsic -- so converting first
            # would produce real(x, c_double)(1), which is a syntax error.
            if op not in _SHAPE_CHANGING_BINARY:
                # Only elementwise operators require conforming shapes.
                # matmul's operands are meant to differ from its result.
                conformed = self._conform(instr, args)
                if conformed is None:
                    return None
                args = conformed
            if op not in _LOGICAL_BINARY:
                args = self._numeric(instr, args)
            result_layout = resolve_dtype_layout(str(instr.res.dtype or self.dtype))
            if (op in {"Add", "Sub", "Mul"} and result_layout is not None
                    and result_layout.kind == "int"):
                # Signed integer SSA uses the same fixed-width arithmetic
                # at every catalogue width, as C/LLVM do. Plain signed
                # Fortran overflow lets GNU fold ``MAX + runtime_one == MIN``
                # to false.
                # The same two's-complement bits are spelled without
                # ``unsigned`` (GNU's -funsigned exists only from gfortran
                # 15; on 13, 348 of 612 corpus programs failed to build
                # through ``int(uint(a) + uint(b))``): the operation runs in
                # the next wider signed kind, where it cannot overflow, and
                # the low bits are kept (``_wrapped_signed``).
                wide_kind = _WRAP_WIDE_KIND.get(result_layout.byte_size)
                if wide_kind is not None:
                    return _wrapped_signed(
                        template.format(*(
                            f"int({argument}, {wide_kind})" for argument in args
                        )),
                        result_layout,
                    )
                # int128 has no wider Fortran kind.  The C lane spells it in
                # the native unsigned 128-bit domain, and so does this lane:
                # that needs -funsigned and is refused by name without it.
                unsigned_dtype = f"uint{8 * result_layout.byte_size}"
                unsigned_args = [
                    _native_integer_conversion(argument, unsigned_dtype)
                    for argument in args
                ]
                return _native_integer_conversion(
                    template.format(*unsigned_args), result_layout.name,
                )
            rule = max_step_rule(instr)
            if rule is not None and is_max(op) is not None:
                return fortran_step(rule, bool(is_max(op)), args[0], args[1])
            if op in {"FloorDiv", "floordiv"} and str(
                instr.res.dtype or self.dtype
            ) in _INTEGER_DTYPES:
                # Python floors; Fortran's integer ``/`` truncates toward
                # zero, so ``-7 // 3`` gave -2 (c04, c15, c24; lane E).
                # ``a - modulo(a, b)`` is an exact multiple of ``b`` whose
                # quotient is the floor, with ``modulo`` taking b's sign as
                # Python's ``%`` does.
                a = f"int({args[0]}, c_int64_t)"
                b = f"int({args[1]}, c_int64_t)"
                return f"(({a} - modulo({a}, {b})) / {b})"
            if op in {"Mod", "mod"} and str(
                instr.res.dtype or self.dtype
            ) in _INTEGER_DTYPES:
                return f"modulo(int({args[0]}, c_int64_t), int({args[1]}, c_int64_t))"
            if op in {
                "And", "Or", "Xor", "bitand", "bitor", "bitxor"
            }:
                # Nested bitwise expressions may inline a c_int32-producing
                # instruction beside an explicitly widened operand.  Fortran's
                # bit intrinsics require identical kind parameters.  State the
                # repository integer operation in one stable kind at every
                # nesting level; assignment converts to a narrower declared
                # result when that is the function contract.
                args = [f"int({argument}, c_int64_t)" for argument in args]
            if instr.attributes.get("reverse"):
                args = [args[1], args[0]]
            # A comparison landing in a numeric variable is converted at the
            # assignment, and one inlined into a numeric context is converted
            # by _numeric on its consumer. Converting here as well would
            # wrap what was already wrapped.
            return template.format(*args)
        if op in {"LNot", "logical_not"} and len(args) == 1:
            if self._is_logical(instr.args[0]):
                return f"(.not. {args[0]})"
            zero = self._truth_zero(instr.args[0])
            return f"({args[0]} == {zero})"
        if op in {"SiToFp", "UiToFp"} and len(args) == 1:
            source_dtype = str(self._typed(instr.args[0]).dtype or self.dtype)
            source_layout = resolve_dtype_layout(source_dtype)
            target_layout = resolve_dtype_layout(str(instr.res.dtype or self.dtype))
            if source_layout is None or source_layout.kind not in {"int", "uint"} or target_layout is None or target_layout.kind != "float":
                return None
            source_kind = str(source_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            target_kind = str(target_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            source_conversion = "uint" if op == "UiToFp" else "int"
            # UiToFp(int64 -1) means the unsigned 64-bit word, not -1.0.
            # The explicit opcode owns interpretation even when its storage
            # value's dtype has the opposite signedness.
            return f"real({source_conversion}({args[0]}, {source_kind}), {target_kind})"
        if op in {"SExt", "ZExt"} and len(args) == 1:
            source_layout = resolve_dtype_layout(str(self._typed(instr.args[0]).dtype or self.dtype))
            if source_layout is None or source_layout.kind not in {"int", "uint"}:
                return None
            source_kind = str(source_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            source_conversion = "uint" if op == "ZExt" else "int"
            interpreted = f"{source_conversion}({args[0]}, {source_kind})"
            return _native_integer_conversion(interpreted, str(instr.res.dtype or self.dtype))
        if op == "BitCast" and len(args) == 1:
            # Same-width reinterpretation, as C (``memcpy``) and LLVM
            # (``bitcast``) spell it: the signal cores' exponent-bit
            # ``2**m`` (``ir_identities.power_of_two_bit_factors``) reads an
            # int64 word as a double. Fortran's ``transfer`` is that copy.
            source_layout = resolve_dtype_layout(str(self._typed(instr.args[0]).dtype or self.dtype))
            target_layout = resolve_dtype_layout(str(instr.res.dtype or self.dtype))
            if (source_layout is None or target_layout is None
                    or source_layout.byte_size != target_layout.byte_size):
                return None
            target_kind = str(target_layout.fortran_kind).split("(", 1)[1].rstrip(")")
            mold = "0.0_" + target_kind if target_layout.kind == "float" else "0_" + target_kind
            return f"transfer({args[0]}, {mold})"
        if op in {"Trunc", "FpToSi", "FpToUi"} and len(args) == 1:
            target_dtype = str(instr.res.dtype or self.dtype)
            target_layout = resolve_dtype_layout(target_dtype)
            if target_layout is None or target_layout.kind not in {"int", "uint"}:
                return None
            if op in {"FpToSi", "FpToUi"}:
                target_kind = str(target_layout.fortran_kind).split("(", 1)[1].rstrip(")")
                intrinsic = "uint" if op == "FpToUi" else "int"
                converted = f"{intrinsic}({args[0]}, {target_kind})"
                return _native_integer_conversion(converted, target_dtype)
            return _native_integer_conversion(args[0], target_dtype)
        if (
            op == "Not" and len(args) == 1
            and str(instr.args[0].dtype or "").casefold() in {"bool", "i1"}
        ):
            # ``Not`` of a bool is logical negation, as C (``!``) and LLVM
            # (``xor i1``) spell it; Fortran's ``not()`` is the integer
            # bitwise complement and gfortran refuses it on a LOGICAL ("'i'
            # argument of 'not' intrinsic must be INTEGER"), measured on the
            # signal-core ``pow``/``atan`` guards
            # (``lower_transcendentals_to_signal_cores``).
            return f"(.not. {args[0]})"
        if op in _UNARY and len(args) == 1:
            if op not in _LOGICAL_UNARY and op not in _LOGICAL_RESULT_UNARY:
                args = self._numeric(instr, args)
            return _UNARY[op].format(*args)
        if op in ("Select", "where") and len(args) == 3:
            conformed = self._conform(instr, args)
            if conformed is None:
                return None
            args = conformed
            mask = args[0]
            if not self._is_logical(instr.args[0]):
                zero = self._truth_zero(instr.args[0])
                mask = f"({mask} /= {zero})"
            true_value = self._coerce_to_result(instr, instr.args[1], args[1])
            false_value = self._coerce_to_result(instr, instr.args[2], args[2])
            return f"merge({true_value}, {false_value}, {mask})"
        return None

    # -- statement emission ------------------------------------------------
    def _entry_heap_release_lines(self, *, success=False) -> list[str]:
        """Release the entry frame's heap arenas on every exit.

        The entry owns its frame's heap, as the C and LLVM wrappers do:
        every arena is released once the results are written (or, on a
        fault exit, without writing them), and the owner cell is reset to
        null.
        """

        if not self.release_heap_owners:
            return []
        return [
            f"    call turing_heap_release({_name(argument)})"
            for argument in self.function.args
            if int(argument.id) in self._frame_heap_owner_ids
            and not (success and self.owned_sequence_result is not None
                     and int(argument.id) == self.owned_sequence_result.owner_id)
        ]

    def _exception_text_pointer(self, result_id: int, role: str,
                                value: str | None) -> str:
        if value is None:
            return "c_null_ptr"
        name = f"exception_{role}_{result_id}"
        encoded = value.encode("utf-8") + b"\0"
        self._exception_char_arrays[name] = encoded
        return f"c_loc({name}(1))"

    def _emit_source_exception(self, instr: Instr, block: BasicBlock,
                               body: list[str]) -> None:
        from .concordance_declarations import SOURCE_EXCEPTION_OPERATION

        op = instr.op
        source_cell = instr.attributes.get("exception_operation_cell")
        result = instr.res
        if source_cell is None or self.source_exception_book is None or result is None:
            self.shortfalls.append(FortranShortfall(
                op, block.name, "exception operation has no exact source contract"))
            return
        try:
            if source_cell.page != SOURCE_EXCEPTION_OPERATION:
                raise ValueError("exception operation cites a different source page")
            fact = self.source_exception_book.page(SOURCE_EXCEPTION_OPERATION).cell(
                source_cell.row, source_cell.column)
            (operation, exception_type, message, error_code, cause,
             cause_argument, suppress_context, _normalization, payload) = fact
            if operation != re.sub(r"(?<!^)(?=[A-Z])", "_", op).lower():
                raise ValueError("exception operation differs from its source cell")
            result_id = int(result.id)
            if op == "ExceptionNone":
                if instr.args:
                    raise ValueError("exception none has unexpected operands")
                self._exception_pointer_ids.add(result_id)
                self._locals[result_id] = self._typed(result)
                body.append(f"    t{result_id} = c_null_ptr")
            elif op == "ExceptionMake":
                if cause_argument is not None and (
                    cause_argument >= len(instr.args) or cause is None
                ):
                    raise ValueError("explicit exception cause lost its exact graph operand")
                if payload:
                    raise ValueError("raised exception constructor payload requires an owned native payload ABI")
                if len(instr.args) - (1 if cause_argument is not None else 0):
                    raise ValueError("dynamic raised message requires an owned native message ABI")
                if cause_argument is not None:
                    raise ValueError("explicit exception cause requires an owned native cause-chain ABI")
                self._exception_pointer_ids.add(result_id)
                self._exception_packets.add(result_id)
                self._locals[result_id] = self._typed(result)
                type_ptr = self._exception_text_pointer(
                    result_id, "type", exception_type)
                message_ptr = self._exception_text_pointer(
                    result_id, "message", message)
                body.append(
                    f"    call turing_error_packet_init(c_loc(exception_{result_id}), "
                    f"{int(error_code)}_c_int32_t, {type_ptr}, {message_ptr}, "
                    f"{1 if suppress_context else 0}_c_int8_t)")
                body.append(f"    t{result_id} = c_loc(exception_{result_id})")
            elif op == "ExceptionRaise":
                if len(instr.args) != 1 or int(instr.args[0].id) not in self._exception_pointer_ids:
                    raise ValueError("raised packet has no exact local exception producer")
                body.append(f"    call turing_validation_error_raise_packet(t{int(instr.args[0].id)})")
            else:
                raise ValueError("exception operation has no Fortran packet materialization")
            self._exception_receipts.append((
                source_cell, op, result_id, tuple(int(value.id) for value in instr.args),
                "native_record_and_control_edges"))
        except (ValueError, KeyError, AttributeError, IndexError) as error:
            self.shortfalls.append(FortranShortfall(op, block.name, str(error)))

    def _emit_block(self, block: BasicBlock, body: list[str]) -> None:
        body.append(f"    ! block {block.name}")
        # Only emit a statement label where something actually branches to it;
        # an unreferenced label is a compiler warning and pure noise.
        if block.name in self._branch_targets:
            body.append(f"{self._label(block.name)} continue")
        for index, instr in enumerate(block.instrs):
            if instr.op.startswith("Exception"):
                self._emit_source_exception(instr, block, body)
                continue
            if instr.op in ("Deploy", "Join"):
                # Deployment boundaries describe scheduling around the
                # numerical program.  A single native Fortran subroutine
                # executes that program serially, so the markers have no
                # runtime statement of their own, but retaining them as
                # comments keeps the structural boundary visible.
                body.append(f"    ! {instr.op} deployment boundary")
                continue
            if (
                instr.op in ("Call", "call")
                and not instr.attributes.get("tensor_operation")
                and instr.attributes.get("callee")
                == "turing_validation_error"
            ):
                # Validation calls live only in the failing CFG branch.  Use
                # Fortran's self-contained failure operation rather than an
                # unresolved external symbol that would make the DLL
                # impossible to link.
                error_code = int(instr.attributes.get("error_code", 1))
                body.append(f"    error stop {error_code}")
                continue
            self._emit_runtime_extent_checks(instr, body)
            if (
                instr.op == "NoneValue"
                and instr.res is not None
                and not self._use_sites.get(instr.res.id)
                and int(instr.res.id) not in {
                    int(value.id) for value in self.outputs
                }
            ):
                # Program: ``o = maybe_pick(n, 2); if o is not None: ...``
                # (fuzz seed 52).  Wrong record: optional lowering leaves the
                # authored ``None`` as a NoneValue nothing reads (presence is
                # a separate value), and Fortran has no kind for ``none``, so
                # the whole program was refused.  Rule: a None that nothing
                # reads or returns has no runtime statement; a read one is
                # still refused here.
                body.append("    ! unread None")
                continue
            if instr.op in ("Phi", "phi"):
                # Phi is realised by the predecessors, not here.
                continue
            if instr.op in ("Br", "br"):
                target = str(instr.attributes.get("target", ""))
                self._emit_phi_copies(block.name, target, body)
                body.append(f"    goto {self._label(target)}")
                continue
            if instr.op in ("CondBr", "condbr"):
                # Both spellings occur: the control lowering emits
                # true_target/false_target, hand-built SSA uses true/false.
                # An unrecognised name silently resolved to the first block,
                # so every branch went to the same wrong label.
                true_target = str(
                    instr.attributes.get("true")
                    or instr.attributes.get("true_target")
                    or ""
                )
                false_target = str(
                    instr.attributes.get("false")
                    or instr.attributes.get("false_target")
                    or ""
                )
                condition = self._operand(instr.args[0])
                if not self._is_logical(instr.args[0]):
                    zero = self._truth_zero(instr.args[0])
                    condition = f"({condition} /= {zero})"
                body.append(f"    if ({condition}) then")
                self._emit_phi_copies(block.name, true_target, body, indent=6)
                body.append(f"      goto {self._label(true_target)}")
                body.append("    else")
                self._emit_phi_copies(block.name, false_target, body, indent=6)
                body.append(f"      goto {self._label(false_target)}")
                body.append("    end if")
                continue
            if instr.op == "Trap" and instr.attributes.get("fault_exit"):
                # Program: ``xs.remove(v)`` / any checked ``xs[i]`` (c137,
                # c140; 215 corpus programs).  Wrong record: the checked
                # index's failing branch ends in a non-returning ``Trap``
                # marked ``fault_exit`` that C (``goto cleanup``) and LLVM
                # (``ret void``) emit, but Fortran had no statement for it
                # and refused the whole program.  Rule: the validation
                # code is already reported by the ``error stop <code>`` the
                # preceding ``turing_validation_error`` call became; the
                # exit publishes no outputs and leaves through the same
                # heap release the entry's ``Ret`` runs.
                body.extend(self._entry_heap_release_lines())
                body.append("    return")
                continue
            if instr.op in ("Ret", "ret", "Return", "return"):
                return_value = self.function.metadata.get("return_value")
                if return_value is not None and instr.args:
                    body.append(
                        f"    {_name(return_value)} = {self._operand(instr.args[0])}"
                    )
                elif len(instr.args) == len(self.outputs):
                    # Program: ``ys = [7] * (n % 5); ys.append(n)`` (c202;
                    # lane E).  Wrong record: the fill helper returns its
                    # status from two ``Ret``s (inserted, capacity
                    # exhausted), but only the first one's operand is the
                    # named output, so the exhausted return left the output
                    # at "inserted", no growth was attempted and the rows
                    # were dropped.  Rule: each ``Ret`` writes its operands
                    # into the output slots, position by position.
                    for output, returned in zip(self.outputs, instr.args):
                        if int(output.id) != int(returned.id):
                            body.append(
                                f"    {_name(output)} = "
                                + self._coerce_value_to_target(
                                    output, returned, self._operand(returned)
                                )
                            )
                # An owned output crosses as its arena's address: the
                # caller's pointer cell receives the carrier (the C lane's
                # ``*((void **)(out)) = carrier``).
                for output in self.outputs:
                    carrier = self._owned_views.get(int(output.id))
                    if carrier is not None:
                        body.append(
                            f"    {_name(output)} = "
                            f"{_name(SSAValue(carrier, 'ptr', ()))}"
                        )
                body.extend(self._entry_heap_release_lines(success=not instr.attributes.get("fault_exit")))
                body.append("    return")
                continue

            if instr.res is not None and instr.res.id in self._consumed:
                # Already emitted as part of a multi-instruction group.
                continue
            if instr.res is not None and instr.res.id in self._address_producers:
                # The address is folded into the subscript of the assignment
                # its Store becomes, so it never needs to exist as a value.
                continue

            group = self._region_call(block, index)
            if group is not None:
                body.extend(group)
                continue

            pointer_array = self._pointer_array_tensor_kernel(block, index)
            if pointer_array is not None:
                body.extend(pointer_array)
                continue

            heap = self._heap_statements(instr)
            if heap is not None:
                body.extend(heap)
                continue

            memcpy = self._memcpy_call(instr)
            if memcpy is not None:
                body.extend(memcpy)
                continue

            # Before _ssa_call deliberately: even when the kernel body was
            # imported into the module, the ELEMENTAL spelling is one
            # whole-array assignment the compiler can vectorise, where the
            # imported body is an explicit per-element loop.
            cast = self._cast_kernel_call(instr)
            if cast is not None:
                body.extend(cast)
                continue

            host_callback = self._host_callback_call(instr)
            if host_callback is not None:
                body.extend(host_callback)
                continue

            call = self._ssa_call(instr)
            if call is not None:
                body.extend(call)
                continue

            external_call = self._external_reference_call(instr)
            if external_call is not None:
                body.extend(external_call)
                continue

            store = self._indexed_store(instr)
            if store is not None:
                body.extend(store)
                continue

            statements = self._statements(instr)
            if statements is not None:
                self._locals[instr.res.id] = self._typed(instr.res)
                body.extend(statements)
                continue

            expression = self._expression(instr)
            if expression is None:
                operation = str(
                    instr.attributes.get("tensor_operation") or instr.op
                )
                reason = "no Fortran intrinsic or expression is registered"
                operands = tuple(
                    (
                        int(source.id),
                        tuple(source.shape),
                        tuple(self._typed(source).shape),
                        str(self._typed(source).dtype),
                        int(source.id) in self.array_base_ids,
                    )
                    for source in instr.args
                )
                result = (
                    None
                    if instr.res is None
                    else (
                        int(instr.res.id),
                        tuple(instr.res.shape),
                        tuple(self._typed(instr.res).shape),
                        str(self._typed(instr.res).dtype),
                    )
                )
                attributes = {
                    str(key): value
                    for key, value in instr.attributes.items()
                    if isinstance(value, (str, int, float, bool, tuple, list, type(None)))
                }
                reason += (
                    f"; operands=(id, occurrence_shape, inferred_shape, dtype, "
                    f"dynamic_base){operands!r}; result={result!r}; "
                    f"attributes={attributes!r}"
                )
                self.shortfalls.append(
                    FortranShortfall(
                        operation,
                        block.name,
                        reason,
                    )
                )
                body.append(f"    ! UNSUPPORTED {instr.op}")
                continue
            owned_target = int(instr.res.id) in self._owned_views
            if not owned_target and self._may_inline(instr, block):
                self._inlined[instr.res.id] = expression
                continue
            if owned_target:
                # The owned tensor's storage is its carrier's arena (the C
                # lane writes its elementwise loop into the carrier local).
                if (
                    self._instruction_is_logical(instr)
                    != (str(instr.res.dtype or self.dtype) in _LOGICAL_DTYPES)
                ):
                    expression = (
                        _UNARY["bool_to_float64"].format(expression)
                        if self._instruction_is_logical(instr)
                        else f"(({expression}) /= 0)"
                    )
                body.append(
                    f"    {self._owned_arena(int(instr.res.id))} = {expression}"
                )
                continue
            self._locals[instr.res.id] = self._typed(instr.res)
            if (
                self._instruction_is_logical(instr)
                and str(instr.res.dtype or self.dtype)
                not in _LOGICAL_DTYPES
            ):
                # A mask reaching a numeric variable. Fortran will not
                # convert LOGICAL on assignment the way it converts between
                # numeric kinds, so it is written out.
                expression = _UNARY["bool_to_float64"].format(expression)
            elif (
                not self._instruction_is_logical(instr)
                and str(instr.res.dtype or self.dtype) in _LOGICAL_DTYPES
            ):
                # And the reverse: a number recorded as bool, reaching a
                # variable declared LOGICAL. Non-zero is true, which is the
                # rule numpy applied when it produced the value.
                expression = f"(({expression}) /= 0)"
            body.append(f"    {_name(instr.res)} = {expression}")

    def _emit_phi_copies(
        self,
        source: str,
        target: str,
        body: list[str],
        *,
        indent: int = 4,
    ) -> None:
        pad = " " * indent
        # Program: ``for i in range(10): if i * i > n: break`` then
        # ``return i`` (c124; lane E).  Wrong record: an edge's Phi copies
        # were written in declaration order, so ``i_after = i`` read the
        # ``i`` the previous copy had already advanced (10 for 9).  Rule:
        # the copies of one edge are parallel; write a copy only after
        # every copy that reads its target, and refuse a cycle by name.
        pending = [
            (result, incoming)
            for predecessor, result, incoming in self._phi_targets.get(target, ())
            if predecessor == source
        ]
        while pending:
            ready = next(
                (
                    position for position, (result, _incoming) in enumerate(pending)
                    if not any(
                        _name(other_incoming) == _name(result)
                        and _name(other_result) != _name(result)
                        for other_result, other_incoming in pending
                    )
                ),
                None,
            )
            if ready is None:
                raise FortranEmissionError(
                    f"phi copies on edge {source} -> {target} form a cycle "
                    f"({', '.join(_name(result) for result, _ in pending)}); "
                    "a parallel copy needs a temporary this emitter does not declare"
                )
            result, incoming = pending.pop(ready)
            if int(result.id) in self._field_reference_phis:
                address = _name(incoming)
                if (int(incoming.id) in self.array_base_ids
                        and int(incoming.id) not in self._field_reference_phis):
                    address += "(1)"
                body.append(f"{pad}{_name(result)} => {address}")
                continue
            expression = self._coerce_value_to_target(
                result, incoming, _name(incoming)
            )
            body.append(f"{pad}{_name(result)} = {expression}")

    def _label(self, block_name: str) -> int:
        ordered = list(self.function.blocks)
        return 1000 + (ordered.index(block_name) if block_name in ordered else 0)

    def _collect_branch_targets(self) -> None:
        for block in self.function.blocks.values():
            for instr in block.instrs:
                if instr.op in ("Br", "br"):
                    self._branch_targets.add(
                        str(instr.attributes.get("target", ""))
                    )
                elif instr.op in ("CondBr", "condbr"):
                    # Must recognise the same spellings _emit_block does, or
                    # a branch is emitted to a label that is never placed.
                    self._branch_targets.add(
                        str(
                            instr.attributes.get("true")
                            or instr.attributes.get("true_target")
                            or ""
                        )
                    )
                    self._branch_targets.add(
                        str(
                            instr.attributes.get("false")
                            or instr.attributes.get("false_target")
                            or ""
                        )
                    )

    def _collect_phis(self) -> None:
        for block in self.function.blocks.values():
            for instr in block.instrs:
                if instr.op not in ("Phi", "phi"):
                    continue
                incoming = instr.attributes.get("incoming") or ()
                if not incoming:
                    blocks = tuple(
                        instr.attributes.get("incoming_blocks") or ()
                    )
                    if len(blocks) == len(instr.args):
                        incoming = tuple(zip(blocks, instr.args))
                self._locals[instr.res.id] = self._typed(instr.res)
                entries = self._phi_targets.setdefault(block.name, [])
                for predecessor, value in incoming:
                    entries.append((str(predecessor), instr.res, value))

    # -- assembly ----------------------------------------------------------
    def emit(self) -> FortranSubroutine:
        self._bound_ids = {a.id for a in self.function.args} | {
            value.id for value in self.outputs
        }
        self._collect_branch_targets()
        self._collect_use_sites()
        self._collect_phis()
        self._collect_address_producers()
        self._collect_producers()
        body: list[str] = []
        for block in self.function.blocks.values():
            self._emit_block(block, body)
        # A heap view is valid only once pointed at its cell's arena.  A
        # formal cell arrives holding one (or null, before the first
        # growth); an allocation result is pointed where it is made.
        for argument in self.function.args:
            body[:0] = self._heap_refresh(argument)
        if self.release_heap_owners and self.sequence_table is not None:
            # Prepared Fortran calls reuse their workspace buffers. Releasing
            # a private frame resets its owner but leaves old capacities and
            # pointer cells behind; the next activation then treats freed
            # arenas as live storage. C/LLVM entry wrappers start these same
            # descriptor members empty on every call. Use the descriptor and
            # ABI workspace ownership here too; public contexts survive.
            initializations = {}
            for descriptor in self.sequence_table.sequences.values():
                owner = descriptor.heap_owner_value_id
                if owner not in self._frame_heap_owner_ids:
                    continue
                pointer_ids = {int(owner), *map(int, descriptor.column_value_ids)}
                scalar_ids = {int(descriptor.length_address_id), int(descriptor.capacity_value_id)}
                if descriptor.status_address_id is not None:
                    scalar_ids.add(int(descriptor.status_address_id))
                pool = descriptor.child_table_pool
                if pool is not None:
                    pointer_ids.update(map(int, pool.column_value_ids))
                    pointer_ids.add(int(pool.length_value_id))
                    if pool.status_value_id is not None:
                        pointer_ids.add(int(pool.status_value_id))
                    scalar_ids.update((int(pool.capacity_value_id), int(pool.row_stride_value_id)))
                for value_id in pointer_ids & self._formal_value_ids:
                    initializations[value_id] = f"    t{value_id} = c_null_ptr"
                for value_id in scalar_ids & self._formal_value_ids:
                    # A private list's length/status is one scalar CELL,
                    # also when the interoperable dummy is assumed-size.
                    # ``values=[]; ...; selected=values[:end]`` previously
                    # assigned zero to the entire assumed-size formal and
                    # gfortran correctly refused its absent upper bound.
                    # Address the existing one-element physical cell, rather
                    # than inventing a whole-array extent for initialization.
                    value = self._value_types[value_id]
                    shape = tuple(value.shape or ())
                    target = f"t{value_id}"
                    if shape:
                        if _element_count(shape) != 1:
                            raise FortranEmissionError("sequence scalar cell has a nonscalar physical extent")
                        target += "(" + ", ".join("1" for _ in shape) + ")"
                    initializations[value_id] = f"    {target} = 0"
            body[:0] = list(initializations.values())
        call_frame_cells = {
            int(value.id)
            for block in self.function.blocks.values()
            for instruction in block.instrs
            if instruction.op in ("Call", "call")
            for value in instruction.args
            if int(value.id) in self._heap_elements
        } - {int(argument.id) for argument in self.function.args}
        # Program: ``ys = make(n)`` where ``make`` appends to its own list
        # (c56).  The caller's frame cell is a local the callee fills; as
        # in C (calloc) it starts null, and the call refreshes its view.
        body[:0] = [
            line
            for value_id in sorted(call_frame_cells)
            for line in (f"    t{value_id} = c_null_ptr",)
        ]
        view_owners = {
            *(int(argument.id) for argument in self.function.args),
            *call_frame_cells,
            *(
                int(instruction.res.id)
                for block in self.function.blocks.values()
                for instruction in block.instrs
                if instruction.op == "Alloca" and instruction.res is not None
            ),
        }
        for value_id in sorted(self._heap_indexed - view_owners):
            self.shortfalls.append(FortranShortfall(
                "GetElementPtr", "",
                f"heap value {value_id} is indexed but is neither a formal "
                "cell nor an allocation result, so its view has no point "
                "at which to follow the arena",
            ))
        for value in self.outputs:
            if int(value.id) in (*self._heap_elements, *self._heap_owner_ids) and (
                int(value.id) not in {int(argument.id) for argument in self.function.args}
            ):
                self.shortfalls.append(FortranShortfall(
                    "Ret", "",
                    f"heap value {int(value.id)} leaves the subroutine as a "
                    "new output; a heap sequence result has no Fortran ABI",
                ))
        if self.release_heap_owners and any(
            int(value.id) in self._heap_elements and (
                self.owned_sequence_result is None or int(value.id) != self.owned_sequence_result.data_id
            ) for value in self.outputs
        ):
            self.shortfalls.append(FortranShortfall(
                "Ret", "",
                "the entry releases its heap on return, but a heap sequence "
                "is one of its results",
            ))
        rendered = "\n".join(body)
        for value_id in sorted((*self._heap_elements, *self._heap_owner_ids)):
            if re.search(rf"\bt{value_id}\(", rendered):
                # A heap cell holds an address, never elements; any other
                # emission path that indexed it would read the cell itself.
                self.shortfalls.append(FortranShortfall(
                    "GetElementPtr", "",
                    f"heap cell {value_id} is indexed directly; only its "
                    "arena view may be indexed",
                ))

        # A bind(C) procedure may not take assumed-shape (``x(:)``) dummies:
        # those need a descriptor the C caller has no way to build before
        # Fortran 2018 / TS 29113.  Arrays are therefore explicit-shape over
        # extents passed as leading arguments, which is what a C caller would
        # have to supply anyway and lets the compiler see the trip count.
        #
        # Every array keeps its own shape here -- one extent parameter per
        # distinct dimension size actually present, not one extent shared by
        # every array in the function.  A matmul's (rows, inner) x
        # (inner, cols) -> (rows, cols) genuinely has three different sizes;
        # forcing them through one shared extent either rejects it outright
        # or -- worse -- silently declares mismatched-size arrays under one
        # extent, which compiles cleanly and corrupts memory at runtime.
        all_values = (
            *(self._typed(value) for value in self.function.args),
            *(self._typed(value) for value in self.outputs),
            *self._locals.values(),
            *self._discard_array_declarations.values(),
        )
        arrays_present = any(_is_array(value) for value in all_values)
        dim_extents = dimension_extents(all_values) if arrays_present else {}

        address_arities: dict[int, set[int]] = {}
        for collection, positions in self._address_producers.values():
            address_arities.setdefault(int(collection.id), set()).add(
                len(positions)
            )
        linear_array_ids = {
            value_id
            for value_id, arities in address_arities.items()
            if arities == {1}
        }

        def dims(value: SSAValue, *, dummy: bool = False) -> str:
            extents = tuple(dim_extents[int(size)] for size in value.shape)
            if int(value.id) in linear_array_ids:
                # Repository helpers frequently express tensor addressing as
                # one flat GEP even when storage analysis recovers the full
                # semantic shape.  The declaration must follow the actual SSA
                # address contract.  An assumed-size rank-one dummy accepts
                # the caller's contiguous tensor by sequence association;
                # locals retain the exact compiler-owned element count.
                # A rank-one static shape is already that flat contract and
                # states its upper bound, which a whole-array write needs
                # (the declared Sum's shape vector: ``t = 0`` then
                # ``t(i + 1) = n``; gfortran refuses an assumed-size target).
                if dummy and len(extents) == 1:
                    return extents[0]
                return "*" if dummy else " * ".join(extents)
            return ", ".join(extents)

        def dynamic_dims(value_id: int, extents: Sequence[str], *, dummy: bool) -> str:
            if int(value_id) in linear_array_ids:
                return "*" if dummy else " * ".join(extents)
            return ", ".join(extents)

        # A caller must expose every extent its emitted callees require, even
        # when that size exists only in a callee-local temporary.  Whole-field
        # reductions are the common case: the region has an extent-one scalar
        # result, while the control wrapper otherwise sees only the public
        # field extent.  The call already passes the callee's declared extent
        # list, so omitting it from this wrapper's own ABI produces an
        # undeclared ``extent_1`` identifier in otherwise valid Fortran.
        called_extent_names = {
            extent
            for block in self.function.blocks.values()
            for instr in block.instrs
            if instr.op in ("Call", "call")
            for extent in self._callee_extent_arguments(
                str(instr.attributes.get("callee") or ""), instr.args
            )
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(extent))
        }
        extent_names = sorted((
            set(dim_extents.values())
            | called_extent_names
            | set(self.dynamic_array_extents.values())
            | {
                extent
                for extents in self.dynamic_array_leading_extents.values()
                for extent in extents
            }
        ) - self._local_sequence_extent_expressions)
        self.extent_names = tuple(extent_names)
        argument_ids = {argument.id for argument in self.function.args}
        output_ids = {value.id for value in self.outputs}
        assigned_ids = {
            int(instruction.res.id)
            for block in self.function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        arguments = list(extent_names)
        arguments.extend(_name(a) for a in self.function.args)
        arguments.extend(
            _name(value)
            for value in self.outputs
            if value.id not in argument_ids
        )

        declarations: list[str] = [
            f"    integer(c_int), intent(in), value :: {extent}"
            for extent in extent_names
        ]
        declarations.extend(self._external_reference_interfaces())
        declarations.extend(self._host_callback_interfaces())
        # A referenced table must also be declared. Rendering the body sets
        # this flag, and the body is rendered before this point.
        if self.uses_sin_table:
            declarations.append(sin_table_declaration())
        reference_argument_ids = {
            int(argument.id)
            for occurrence in self.function.args
            for argument in (self._typed(occurrence),)
            if (
                _is_array(argument)
                or int(argument.id) in self.array_base_ids
                or int(argument.id) in self._heap_elements
                or int(argument.id) in self._heap_owner_ids
                or int(argument.id) in output_ids
                or int(argument.id) in assigned_ids
                or int(argument.id) in self.mutated_base_ids
                or (
                    int(argument.id) in self._collections
                    and self._collection_extent(
                        self._collections[int(argument.id)]
                    ) is not None
                )
            )
        }
        # A parameter used as an address base but with no compile-time shape is
        # a DYNAMIC array: a runtime-sized buffer indexed by a runtime value.
        # bind(C) forbids assumed-shape (needs a descriptor the C caller cannot
        # build), but assumed-size ``d(*)`` -- a bare base pointer the callee
        # indexes without knowing the extent -- is interoperable and is exactly
        # this case. So compile it as-is, no reduction to a fixed size and no
        # passed extent.
        for argument_occurrence in self.function.args:
            argument = self._typed(argument_occurrence)
            kind = _DTYPE_KIND.get(argument.dtype or self.dtype, "real(c_double)")
            if int(argument.id) in self._field_reference_targets:
                extent = "(1)" if int(argument.id) in self.array_base_ids else ""
                declarations.append(f"    {kind}, target, intent(inout) :: {_name(argument)}{extent}")
                continue
            if (
                int(argument.id) in self._heap_elements
                or int(argument.id) in self._heap_owner_ids
            ):
                declarations.append(
                    f"    type(c_ptr), intent(inout) :: {_name(argument)}"
                )
                continue
            if int(argument.id) in self.array_base_ids and not _is_array(argument):
                mutated = (
                    int(argument.id) in self.mutated_base_ids
                    or argument.id in output_ids
                )
                intent = "inout" if mutated else "in"
                leading_extents = self.dynamic_array_leading_extents.get(
                    int(argument.id), ()
                )
                dimensions = (
                    dynamic_dims(
                        int(argument.id), leading_extents, dummy=True
                    )
                    if leading_extents else "*"
                )
                declarations.append(
                    f"    {kind}, intent({intent}) :: "
                    f"{_name(argument)}({dimensions})"
                )
                continue
            if argument.id in output_ids:
                if _is_array(argument):
                    declarations.append(
                        f"    {kind}, intent(inout) :: {_name(argument)}({dims(argument, dummy=True)})"
                    )
                else:
                    declarations.append(
                        f"    {kind}, intent(inout) :: {_name(argument)}"
                    )
                continue
            if (
                int(argument.id) in assigned_ids
                or int(argument.id) in self.mutated_base_ids
            ):
                # A linked callee may publish directly into a caller value
                # that is also part of this wrapper's incoming frame.  That
                # is a genuine in/out ABI slot, even when it is not one of
                # the wrapper's final public outputs.
                if _is_array(argument):
                    declarations.append(
                        f"    {kind}, intent(inout) :: {_name(argument)}({dims(argument, dummy=True)})"
                    )
                else:
                    declarations.append(
                        f"    {kind}, intent(inout) :: {_name(argument)}"
                    )
                continue
            if argument.id in self._collections:
                # A collection accumulates one element per iteration and is
                # read back by the caller, so it is neither a scalar nor
                # intent(in) -- declaring it as the shapeless argument the IR
                # describes is what made indexing it unclassifiable.
                extent = self._collection_extent(self._collections[argument.id])
                if extent is not None:
                    declarations.append(
                        f"    {kind}, intent(inout) :: {_name(argument)}({extent})"
                    )
                    continue
            if (
                argument.id in self._mutated_arrays
                or int(argument.id) in self.mutated_base_ids
            ) and _is_array(argument):
                declarations.append(
                    f"    {kind}, intent(inout) :: {_name(argument)}({dims(argument, dummy=True)})"
                )
                continue
            if _is_array(argument):
                declarations.append(
                    f"    {kind}, intent(in) :: {_name(argument)}({dims(argument, dummy=True)})"
                )
            else:
                declarations.append(
                    f"    {kind}, intent(in), value :: {_name(argument)}"
                )
        for value in self.outputs:
            if value.id in argument_ids:
                continue
            if int(value.id) in self._owned_views:
                declarations.append(
                    f"    type(c_ptr), intent(out) :: {_name(value)}"
                )
                continue
            kind = _DTYPE_KIND.get(value.dtype or self.dtype, "real(c_double)")
            if int(value.id) in self._field_reference_targets:
                extent = "(1)" if int(value.id) in self.array_base_ids else ""
                declarations.append(f"    {kind}, target, intent(out) :: {_name(value)}{extent}")
                continue
            dynamic_extents = self.dynamic_array_leading_extents.get(
                int(value.id), ()
            )
            if dynamic_extents:
                declarations.append(
                    f"    {kind}, intent(out) :: {_name(value)}"
                    f"({dynamic_dims(int(value.id), dynamic_extents, dummy=True)})"
                )
            elif _is_array(value):
                declarations.append(
                    f"    {kind}, intent(out) :: {_name(value)}({dims(value, dummy=True)})"
                )
            else:
                declarations.append(
                    f"    {kind}, intent(out) :: {_name(value)}"
                )

        bound = {a.id for a in self.function.args} | {
            value.id for value in self.outputs
        }
        for value in self._locals.values():
            if value.id in bound:
                continue
            if int(value.id) in self._exception_pointer_ids:
                declarations.append(f"    type(c_ptr) :: {_name(value)}")
                continue
            if (
                int(value.id) in self._heap_elements
                or int(value.id) in self._heap_owner_ids
            ):
                declarations.append(f"    type(c_ptr) :: {_name(value)}")
                continue
            kind = _DTYPE_KIND.get(value.dtype or self.dtype, "real(c_double)")
            if int(value.id) in self._field_reference_phis:
                declarations.append(f"    {kind}, pointer :: {_name(value)}")
                continue
            if int(value.id) in self._field_reference_targets:
                extent = "(1)" if int(value.id) in self.array_base_ids else ""
                declarations.append(f"    {kind}, target :: {_name(value)}{extent}")
                continue
            dynamic_extents = self.dynamic_array_leading_extents.get(
                int(value.id), ()
            )
            if dynamic_extents:
                declarations.append(
                    f"    {kind} :: {_name(value)}"
                    f"({dynamic_dims(int(value.id), dynamic_extents, dummy=False)})"
                )
            elif _is_array(value):
                # An automatic array sized by its own extents: no allocate,
                # no heap.
                declarations.append(
                    f"    {kind} :: {_name(value)}({dims(value)})"
                )
            else:
                declarations.append(f"    {kind} :: {_name(value)}")

        declarations.extend(
            f"    {kind} :: {identifier}"
            for identifier, kind in self._discard_declarations.items()
        )
        if self._exception_packets:
            declarations.extend(
                f"    type(turing_error_packet), target :: exception_{result_id}"
                for result_id in sorted(self._exception_packets)
            )
        for name, encoded in sorted(self._exception_char_arrays.items()):
            # The C runtime retains the literal pointers until the Python
            # caller takes its packet, after this subroutine has returned.
            # SAVE gives the authored UTF-8 bytes the same lifetime as C's
            # string literals without a shared mutable initialization pass.
            declarations.append(
                f"    character(kind=c_char), target, save :: {name}({len(encoded)}) = [ &")
            for offset in range(0, len(encoded), 3):
                group = encoded[offset:offset + 3]
                values = ", ".join(f"achar({octet}, kind=c_char)" for octet in group)
                suffix = ", &" if offset + 3 < len(encoded) else " ]"
                declarations.append(f"      {values}{suffix}")
        declarations.extend(
            f"    {_DTYPE_KIND.get(value.dtype or self.dtype, 'real(c_double)')}"
            f" :: {identifier}({dims(value)})"
            for identifier, value in self._discard_array_declarations.items()
        )
        declarations.extend(
            f"    integer(c_int) :: {index}" for index in self._loop_variables
        )
        for value_id in sorted(self._heap_views):
            element = self._heap_elements[value_id]
            kind = _DTYPE_KIND.get(element)
            if kind is None:
                self.shortfalls.append(FortranShortfall(
                    "GetElementPtr", "",
                    f"no Fortran kind for heap element dtype {element!r}",
                ))
                continue
            declarations.append(f"    {kind}, pointer :: t{value_id}_v(:)")
        # A dummy sized by another formal (a runtime tensor's descriptor
        # count, ``int(tN, c_int)``) needs that formal typed first: gfortran
        # refuses "Symbol 'tN' is used before it is typed".
        extent_symbols = {
            match.group(1)
            for expression in self._local_sequence_extent_expressions
            for match in (re.fullmatch(r"int\((t\d+), c_int\)", expression),)
            if match is not None
        }
        if extent_symbols:
            leading = [
                line for line in declarations
                if (" :: " in line and "intent(" in line
                    and line.rsplit(" :: ", 1)[1].strip() in extent_symbols)
            ]
            if leading:
                remaining = [line for line in declarations if line not in leading]
                position = len(extent_names)
                declarations = [
                    *remaining[:position], *leading, *remaining[position:],
                ]

        name = self.function.name
        native_name = self.native_symbol
        # Unconditional IEEE_ARITHMETIC import made GNU Fortran wrap every
        # scalar numeric/append helper in _gfortran_ieee_procedure_entry/exit.
        # In the 256-row mixed probe these environment saves ran inside each
        # iteration. Import only the actual intrinsic tokens emitted here,
        # and never host-associate the IEEE module into unrelated procedures.
        ieee_symbols = sorted(set(re.findall(
            r"\b(ieee_(?:fma|is_nan|is_finite|value|quiet_nan|positive_inf|negative_inf))\b",
            "\n".join((*declarations, *body)))))
        lines = [
            f"  subroutine {native_name}({', '.join(arguments)}) bind(C, name=\"{name}\")",
            "    use, intrinsic :: iso_c_binding",
            *(("    use, intrinsic :: ieee_arithmetic, only: " + ", ".join(ieee_symbols),)
              if ieee_symbols else ()),
            "    implicit none",
            *((
                "    type, bind(C) :: turing_error_packet",
                "      integer(c_int32_t) :: code",
                "      integer(c_int64_t) :: worker_token",
                "      type(c_ptr) :: worker_function",
                "      type(c_ptr) :: exception_type",
                "      type(c_ptr) :: message",
                "      integer(c_int8_t) :: suppress_context",
                "    end type turing_error_packet",
                "    interface",
                "      subroutine turing_error_packet_init(packet, code, exception_type, message, suppress) &",
                '          bind(C, name="turing_error_packet_init")',
                "        import :: c_ptr, c_int32_t, c_int8_t",
                "        type(c_ptr), value :: packet, exception_type, message",
                "        integer(c_int32_t), value :: code",
                "        integer(c_int8_t), value :: suppress",
                "      end subroutine turing_error_packet_init",
                "      subroutine turing_validation_error_raise_packet(packet) &",
                '          bind(C, name="turing_validation_error_raise_packet")',
                "        import :: c_ptr",
                "        type(c_ptr), value :: packet",
                "      end subroutine turing_validation_error_raise_packet",
                "    end interface",
            ) if self._exception_packets else ()),
            *declarations,
            "",
            *body,
            f"  end subroutine {native_name}",
        ]
        return FortranSubroutine(
            name,
            "\n".join(lines),
            tuple(self.shortfalls),
            tuple(extent_names),
            tuple(sorted(self.dynamic_array_extents.items())),
            tuple(sorted(
                (int(value_id), tuple(dimensions))
                for value_id, dimensions in self.dynamic_array_leading_extents.items()
            )),
            tuple(sorted(reference_argument_ids)),
            argument_dtypes=tuple(
                str(self._typed(argument).dtype or self.dtype)
                for argument in self.function.args
            ),
            output_dtypes=tuple(
                str(self._typed(value).dtype or self.dtype)
                for value in self.outputs
            ),
            argument_shapes=tuple(tuple(self._typed(value).shape)
                for value in self.function.args),
            output_shapes=tuple(tuple(self._typed(value).shape)
                for value in self.outputs),
            exception_receipts=tuple(self._exception_receipts),
        )


def emit_function(
    function: Function,
    *,
    dtype: str = DEFAULT_DTYPE,
    outputs: Sequence[SSAValue] = (),
    callee_extents: Mapping[str, Sequence[str]] | None = None,
    callee_arity: Mapping[str, int] | None = None,
    callee_output_count: Mapping[str, int] | None = None,
    callee_outputs: Mapping[str, Sequence[SSAValue]] | None = None,
    callee_output_records: Mapping[str, Sequence[SSAValue]] | None = None,
    callee_arguments: Mapping[str, Sequence[SSAValue]] | None = None,
    callee_argument_dtypes: Mapping[str, Sequence[str]] | None = None,
    callee_output_dtypes: Mapping[str, Sequence[str]] | None = None,
    callee_array_arguments: Mapping[str, Sequence[int]] | None = None,
    callee_inout_pairs: Mapping[
        str, Sequence[tuple[int, int]]
    ] | None = None,
    trig_solver: str = "intrinsic",
    array_base_ids: Sequence[int] = (),
    mutated_base_ids: Sequence[int] = (),
    dynamic_array_ranks: Mapping[int, int] | None = None,
    value_dtypes: Mapping[int, str] | None = None,
    value_shapes: Mapping[int, Sequence[int]] | None = None,
    tensor_table: SSATensorTable | None = None,
    runtime_shape_vectors: Mapping[int, int] | None = None,
    sequence_table: SSASequenceTable | None = None,
    native_symbol: str | None = None,
    callee_native_symbols: Mapping[str, str] | None = None,
    extent_namespace: str = "",
    release_heap_owners: bool = False,
    owned_sequence_result=None,
    dynamic_extent_aliases: Mapping[int, int] | None = None,
    owned_tensor_bindings: Mapping[str, Sequence[Any]] | None = None,
    source_exception_book=None,
) -> FortranSubroutine:
    """Translate one SSA function into a bind(C) Fortran subroutine.

    ``outputs`` names the SSA values that leave the subroutine.  SSA itself
    records only arguments, so results would otherwise be emitted as dead
    locals; naming them promotes them to ``intent(out)`` parameters.

    ``callee_extents`` maps a called subroutine's name to the extent
    parameters it declares, so a call passes exactly the extents that
    subroutine expects rather than extents rederived at the call site.
    """

    from .machine_dialect_ssa import (
        format_machine_dialect_occurrences,
        module_machine_dialect_occurrences,
    )

    if function.metadata.get("native_interface"):
        raise FortranEmissionError("native object interfaces currently require the C/LLVM backend")
    machine_residuals = module_machine_dialect_occurrences(
        {function.name: function}
    )
    if machine_residuals:
        raise FortranEmissionError(
            "Fortran emission requires legalized repository SSA; retained "
            "machine-state SSA remains: "
            + format_machine_dialect_occurrences(machine_residuals)
        )

    return _FunctionEmitter(
        function,
        dtype=dtype,
        trig_solver=trig_solver,
        outputs=outputs,
        callee_extents=callee_extents,
        callee_arity=callee_arity,
        callee_output_count=callee_output_count,
        callee_outputs=callee_outputs,
        callee_output_records=callee_output_records,
        callee_arguments=callee_arguments,
        callee_argument_dtypes=callee_argument_dtypes,
        callee_output_dtypes=callee_output_dtypes,
        callee_array_arguments=callee_array_arguments,
        callee_inout_pairs=callee_inout_pairs,
        array_base_ids=array_base_ids,
        mutated_base_ids=mutated_base_ids,
        dynamic_array_ranks=dynamic_array_ranks,
        value_dtypes=value_dtypes,
        value_shapes=value_shapes,
        tensor_table=tensor_table,
        runtime_shape_vectors=runtime_shape_vectors,
        sequence_table=sequence_table,
        native_symbol=native_symbol,
        callee_native_symbols=callee_native_symbols,
        extent_namespace=extent_namespace,
        release_heap_owners=release_heap_owners,
        owned_sequence_result=owned_sequence_result,
        dynamic_extent_aliases=dynamic_extent_aliases,
        owned_tensor_bindings=owned_tensor_bindings,
        source_exception_book=source_exception_book,
    ).emit()


def _runtime_extent_aliases(
    functions: Mapping[str, Function],
) -> dict[str, dict[int, int]]:
    """Which same-function value a runtime-sized value takes extents from.

    Two exact edges, as in the C and LLVM lanes' origin walks: an elementwise
    result takes its extent operand's (``_elementwise_extent_operand``), and
    a caller's call result (``ssa_call_result_from``) takes the extents of
    the caller actual bound to the callee formal its callee-side result
    resolves to.  A value with neither edge has no entry, and is refused
    where it would otherwise be declared scalar.
    """

    from .ssa_llvm_backend import _elementwise_extent_operand

    aliases: dict[str, dict[int, int]] = {name: {} for name in functions}
    for name, function in functions.items():
        for block in function.blocks.values():
            for instruction in block.instrs:
                operand = _elementwise_extent_operand(instruction)
                if operand is not None:
                    aliases[name][int(instruction.res.id)] = int(operand.id)

    def formal_position(name: str, value_id: int) -> int | None:
        function = functions.get(name)
        if function is None:
            return None
        seen: set[int] = set()
        current = int(value_id)
        while current not in seen:
            seen.add(current)
            for position, formal in enumerate(function.args):
                if int(formal.id) == current:
                    return position
            nxt = aliases[name].get(current)
            if nxt is None:
                return None
            current = int(nxt)
        return None

    for name, function in functions.items():
        calls: dict[str, list[Instr]] = {}
        results: list[SSAValue] = []
        for block in function.blocks.values():
            for instruction in block.instrs:
                if instruction.op in {"Call", "call"}:
                    callee = str(instruction.attributes.get("callee") or "")
                    calls.setdefault(callee, []).append(instruction)
                if instruction.res is not None:
                    results.append(instruction.res)
        for value in results:
            hop = (value.accounting or {}).get("ssa_call_result_from")
            if not hop or len(calls.get(str(hop[0]), ())) != 1:
                continue
            position = formal_position(str(hop[0]), int(hop[1]))
            call = calls[str(hop[0])][0]
            if position is None or position >= len(call.args):
                continue
            aliases[name].setdefault(int(value.id), int(call.args[position].id))
    return aliases


@dataclass
class FortranModule:
    """A complete Fortran module wrapping one or more SSA functions."""

    name: str
    source: str
    subroutines: tuple[FortranSubroutine, ...] = ()
    # The calling contract for what was just generated. Emitted from the same
    # Function objects, so a caller binds argument order, element types and
    # by-value/by-reference from a record rather than by reading the source
    # and guessing. See compiler/compiled_program_api.py.
    api: Any = None
    # True when the SSA carried precision sections. The toolchain reads this
    # at COMPILE time to withdraw contraction (-ffp-contract=off): the
    # emitted expressions are parenthesised, but contraction is the one
    # rewrite Fortran leaves to the processor, and building a section
    # without withdrawing it would zero every residual silently.
    precision_sections: bool = False
    exception_packet_runtime: bool = False

    @property
    def shortfalls(self) -> tuple[FortranShortfall, ...]:
        return tuple(s for sub in self.subroutines for s in sub.shortfalls)

    @property
    def complete(self) -> bool:
        return not self.shortfalls

    def write(self, directory: str | Path) -> Path:
        path = Path(directory) / f"{self.name}.f90"
        path.write_text(self.source, encoding="utf-8", newline="\n")
        if self.api is not None:
            # Beside the source, same stem: the artifact and its contract
            # travel together or the contract is worthless.
            self.api.write(path.with_suffix(".api.yaml"))
        return path


#: Arithmetic whose result must be REAL as soon as any operand is.
_PROMOTING_ARITHMETIC = frozenset({
    "Add", "Sub", "Mul", "Div", "Fma", "Neg",
    "add", "sub", "mul", "div", "fma", "neg",
})


def _promote_mixed_arithmetic_results(module, dtype: str) -> int:
    """Retype a mixed integer/real result that was inferred integer.

    dtype on this path is INFERRED, not declared, and one integer-typed
    operand is enough to mistype an arithmetic result. Fortran then
    believes it, declares an integer temporary, and demotes the real
    operand to fill it -- so the value is truncated on the way in and
    again on the way out.

    MEASURED: SymPy canonicalises ``a - b`` to ``Add(a, Mul(-1, b))`` and
    types that ``-1`` as an integer, so ``-1 * index`` inferred an integer
    result. The emitted ``int(index, c_int)`` discarded the fraction and
    overflowed 2**31 -- wrong by 5.1e+11 at an argument of 1e12, while
    every argument small enough to survive the cast stayed exact, which is
    exactly the shape of failure that hides in a sample.

    Promotion is what C and numpy do with the same SSA, which is why both
    of those lanes were already correct here. Returns how many results
    were retyped.
    """

    functions = getattr(module, "functions", module) or {}
    repaired = 0
    for function in functions.values():
        for block in getattr(function, "blocks", {}).values():
            for instruction in getattr(block, "instrs", ()):
                if str(instruction.op) not in _PROMOTING_ARITHMETIC:
                    continue
                result = getattr(instruction, "res", None)
                if result is None:
                    continue
                current = str(getattr(result, "dtype", None) or dtype)
                if current not in _INTEGER_DTYPES:
                    continue
                promoted = next(
                    (
                        str(getattr(value, "dtype", None) or dtype)
                        for value in instruction.args
                        if str(getattr(value, "dtype", None) or dtype)
                        not in _INTEGER_DTYPES
                    ),
                    None,
                )
                if promoted is None:
                    continue
                result.dtype = promoted
                repaired += 1
    return repaired


def emit_module(
    module: IRModule | Mapping[str, Function],
    *,
    name: str = "turing_ssa",
    dtype: str = DEFAULT_DTYPE,
    outputs: Mapping[str, Sequence[SSAValue]] | None = None,
    extra_roots: Sequence[str] = (),
    trig_solver: str = "intrinsic",
    progress: "Callable[[str], None] | None" = None,
    c_shell_control=None,
    entrypoint: str | None = None,
) -> FortranModule:
    """Translate an SSA module into one Fortran module.

    ``c_shell_control=CShellControl(...)`` with ``entrypoint`` instead returns
    a CModuleArtifact using C orchestration and selected AOT Fortran scalar
    sections. This opt-in route requires a Fortran compiler/build directory;
    ordinary Fortran emission remains compiler-independent.

    ``outputs`` maps a function name to the SSA values it returns.
    ``extra_roots`` names additional functions to keep and export (each becomes
    its own ``bind(C)`` entry) even when nothing reachable from the ordinary
    roots calls them -- a library exports its whole surface, not just the
    functions the entry happens to reach.

    ``progress``, if given, is called with a short message at each major
    phase boundary. Without it, this function runs silently end to end --
    for a large whole-program module that can look identical to a hang
    whether it is fast or slow, so the default here prints to stderr
    (unbuffered) instead of staying silent; pass an explicit no-op to
    suppress it.
    """

    if c_shell_control is not None:
        if not isinstance(module, IRModule) or entrypoint is None:
            raise ValueError('C-shell control requires an IRModule and explicit entrypoint')
        if dtype != DEFAULT_DTYPE or trig_solver != 'intrinsic' or extra_roots:
            raise ValueError('C-shell control requires default Fortran dialect and one explicit root')
        from .c_shell_sections import emit_c_shell_sections
        return emit_c_shell_sections(module, entrypoint, 'fortran', c_shell_control,
                                     entry_name=name)
    functions = module.functions if isinstance(module, IRModule) else module
    from .ssa_object_operations import validate_object_operations
    from types import SimpleNamespace
    validate_object_operations(SimpleNamespace(functions=functions))
    if any(function.metadata.get("native_interface") for function in functions.values()):
        raise FortranEmissionError("native object interfaces currently require the C/LLVM backend")
    _emit_module_started = time.time()
    _promote_mixed_arithmetic_results(module, dtype)

    def _phase(message: str) -> None:
        elapsed = time.time() - _emit_module_started
        report = f"emit_module: {message} (+{elapsed:0.1f}s)"
        if progress is not None:
            progress(report)
        else:
            print(report, file=sys.stderr, flush=True)

    module_precision_sections = False
    if isinstance(module, IRModule):
        from .ir_identities import (
            PRECISION_PIPELINE_METADATA,
            precision_backend_shortfalls,
        )
        module_precision_sections = bool(
            (getattr(module, "metadata", {}) or {})
            .get(PRECISION_PIPELINE_METADATA, {})
            .get("section_contracts")
        )
        precision_shortfalls = precision_backend_shortfalls(module, "fortran")
        if precision_shortfalls:
            details = "; ".join(
                f"{item['function']} values={item['value_ids']!r} "
                f"missing={item['missing']!r}"
                for item in precision_shortfalls
            )
            raise FortranEmissionError(
                "Fortran cannot honour repository precision sections: "
                + details
            )
        unresolved_calls = tuple(
            record
            for records in getattr(module, "call_table", {}).values()
            for record in records
            if record.resolution == "unresolved"
        )
        if unresolved_calls:
            details = "; ".join(
                f"{record.caller}@{record.callsite_id} -> "
                    f"{record.callee_symbol or record.callee_name} "
                    f"missing_frame={record.unresolved_frame_value_ids!r} "
                    f"bindings={record.frame_bindings!r} "
                    f"boundary={record.decomposition!r}"
                for record in unresolved_calls
            )
            raise FortranEmissionError(
                "repository SSA contains unresolved source call records; "
                "refusing to emit a DLL that omits authored execution: "
                + details
            )

    module_tensor_tables = (
        dict(getattr(module, "tensor_tables", {}))
        if isinstance(module, IRModule)
        else {}
    )
    # A region's computed tensor result publishes its runtime geometry as
    # outputs of the same call; the exact binding names the caller's shape
    # vector for that result (TENSOR_METADATA_RESULT_BINDING).
    module_runtime_shape_vectors: dict[str, dict[int, int]] = {}
    if isinstance(module, IRModule):
        from .concordance_declarations import TENSOR_METADATA_RESULT_BINDING
        from .identity_concordance import identity_book
        from .ssa_record_return_state import function_scope_of

        result_page = identity_book(module).page(TENSOR_METADATA_RESULT_BINDING)
        scope_names = {
            function_scope_of(function): str(name)
            for name, function in module.functions.items()
        }
        for row in result_page.rows():
            owner = scope_names.get(row[0])
            fact = result_page.latest(row)
            if (owner is None or not isinstance(fact, tuple) or len(fact) != 3
                    or len(tuple(fact[2])) != 3):
                continue
            module_runtime_shape_vectors.setdefault(owner, {})[
                int(row[3])
            ] = int(tuple(fact[2])[0])

    def _published_tensor_layout(
        function_name: str, value_id: int, seen: set[tuple[str, int]] | None = None,
    ) -> str | None:
        """Follow the exact SSA result identity to its tensor descriptor."""

        identity = (str(function_name), int(value_id))
        visited = set() if seen is None else seen
        if identity in visited:
            return None
        visited.add(identity)
        table = module_tensor_tables.get(str(function_name))
        if table is not None:
            for descriptor in table.tensors.values():
                if int(descriptor.data_value_id) == int(value_id):
                    return str(descriptor.layout)
        function = functions.get(str(function_name))
        if function is None:
            return None
        values = [*function.args]
        values.extend(
            instruction.res
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        )
        value = next(
            (candidate for candidate in values if int(candidate.id) == int(value_id)),
            None,
        )
        if value is None:
            return None
        hop = (value.accounting or {}).get("ssa_call_result_from")
        if hop and len(hop) == 2:
            return _published_tensor_layout(str(hop[0]), int(hop[1]), visited)
        return None
    module_sequence_tables = (
        dict(getattr(module, "sequence_tables", {}))
        if isinstance(module, IRModule)
        else {}
    )
    module_class_table = (
        getattr(module, "class_table", None)
        if isinstance(module, IRModule)
        else None
    )
    module_function_table = (
        getattr(module, "function_table", None)
        if isinstance(module, IRModule)
        else None
    )
    module_record_tables = (
        dict(getattr(module, "record_tables", {}))
        if isinstance(module, IRModule)
        else {}
    )
    module_value_union_tables = (
        dict(getattr(module, "value_union_tables", {}))
        if isinstance(module, IRModule)
        else {}
    )
    functions = (
        module.functions if isinstance(module, IRModule) else dict(module)
    )
    host_linear_region_inlining = ()
    if isinstance(module, IRModule):
        from .ir_identities import inline_host_linear_source_regions
        functions, host_linear_region_inlining = (
            inline_host_linear_source_regions(functions)
        )
    # The decompiler reuses IRModule/Function as structural containers while
    # retaining exact machine-state transitions.  Container compatibility is
    # not repository-SSA legalization: reject every residual occurrence before
    # target emission can mistake a machine dialect for ordinary SSA.
    from .machine_dialect_ssa import (
        format_machine_dialect_occurrences,
        module_machine_dialect_occurrences,
    )
    machine_residuals = module_machine_dialect_occurrences(functions)
    if machine_residuals:
        raise FortranEmissionError(
            "Fortran emission requires legalized repository SSA; retained "
            "machine-state SSA remains: "
            + format_machine_dialect_occurrences(machine_residuals)
        )
    for function_name, table in module_sequence_tables.items():
        function = functions.get(function_name)
        if function is None:
            raise FortranEmissionError(
                f"sequence table names absent SSA function {function_name!r}"
            )
        available_value_ids = {int(value.id) for value in function.args}
        available_value_ids.update(
            int(instruction.res.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        )
        read_value_ids = {
            int(operand.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            for operand in instruction.args
        }
        for descriptor in table.sequences.values():
            pool = descriptor.child_table_pool
            if pool is None:
                continue
            pool_value_ids = {
                *map(int, pool.column_value_ids),
                int(pool.length_value_id),
                int(pool.capacity_value_id),
                int(pool.row_stride_value_id),
                *((int(pool.shape_value_id),)
                  if pool.shape_value_id is not None else ()),
                *((int(pool.rank_value_id),)
                  if pool.rank_value_id is not None else ()),
                *((int(pool.shape_stride_value_id),)
                  if pool.shape_stride_value_id is not None else ()),
                *((int(pool.status_value_id),) if pool.status_value_id is not None else ()),
                *((int(pool.live_flags_value_id),) if pool.live_flags_value_id is not None else ()),
            }
            # Program: ``d = {1: [1, 2, 3], 2: [4, n]}; return d[2][1]``
            # (c860-c865).  Wrong record: the pool's rows are addressed by
            # slot * row stride and grow against the stride, so nothing in
            # ``root`` reads the pool capacity cell and the lowering gave it
            # no formal; Fortran refused "child-table pool names absent SSA
            # values" where C seeds a pool member only when the function
            # owns its cell (``owned_storage_names``) and ran the program.
            # Rule: a pool member the function neither defines nor reads
            # has no storage here to name; an absent member that an
            # instruction reads still refuses.
            missing_values = (pool_value_ids - available_value_ids) & read_value_ids
            if missing_values:
                raise FortranEmissionError(
                    f"sequence {descriptor.sequence_id} child-table pool names "
                    f"absent SSA values {sorted(missing_values)} in "
                    f"{function_name!r}"
                )
    for function_name, table in module_record_tables.items():
        function = functions.get(function_name)
        if function is None:
            raise FortranEmissionError(
                f"record table names absent SSA function {function_name!r}"
            )
        sequence_table = module_sequence_tables.get(function_name)
        sequence_ids = set(
            getattr(sequence_table, "descriptors", {})
            or getattr(sequence_table, "sequences", {})
        )
        record_ids = set(table.records)
        available_value_ids = {int(value.id) for value in function.args}
        available_value_ids.update(
            int(instruction.res.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        )
        for descriptor in table.records.values():
            if _conceptual_record(descriptor, available_value_ids):
                continue
            for field in descriptor.fields:
                missing_values = set(field.value_ids) - available_value_ids
                if missing_values:
                    raise FortranEmissionError(
                        f"record {descriptor.identity!r} field {field.name!r} "
                        "names absent SSA values "
                        f"{sorted(missing_values)} in {function_name!r}"
                    )
                if field.sequence_id is not None and field.sequence_id not in sequence_ids:
                    raise FortranEmissionError(
                        f"record {descriptor.identity!r} field {field.name!r} "
                        f"names absent sequence {field.sequence_id} in {function_name!r}"
                    )
                if field.record_id is not None and field.record_id not in record_ids:
                    raise FortranEmissionError(
                        f"record {descriptor.identity!r} field {field.name!r} "
                        f"names absent record {field.record_id} in {function_name!r}"
                    )
    # A scheduled region publishes through the aggregate convention and
    # records nothing about it: no ``return_value``, no ``named_outputs``, no
    # ``Ret``. Its declared outputs were therefore empty while the CALL SITE
    # derived its actual arguments from the aggregate projections -- two
    # sources for one interface, one of them silent, so the callee declared
    # eleven dummies against a call passing twenty-eight and gfortran refused
    # the module.
    #
    # The projections are the authority available here: a planner region
    # shares its caller's value space, so the value a caller loads out of slot
    # k IS the value the region defined. Reading them back gives the callee
    # exactly the interface the call site is already going to use.
    aggregate_outputs: dict[str, dict[int, SSAValue]] = {}
    for function in functions.values():
        for block in function.blocks.values():
            for index, instruction in enumerate(block.instrs):
                if instruction.op not in ("Call", "call"):
                    continue
                if instruction.attributes.get(
                    "result_convention"
                ) != "ssa.aggregate" or instruction.res is None:
                    continue
                callee = str(instruction.attributes.get("callee") or "")
                if not callee:
                    continue
                slots = aggregate_outputs.setdefault(callee, {})
                addresses: dict[int, int] = {}
                for follower in block.instrs[index + 1:]:
                    if follower.res is None:
                        continue
                    if (
                        follower.op == "GetElementPtr" and follower.args
                        and int(follower.args[0].id) == int(instruction.res.id)
                    ):
                        position = follower.attributes.get("aggregate_index")
                        if position is not None:
                            addresses[int(follower.res.id)] = int(position)
                    elif (
                        follower.op == "Load" and follower.args
                        and int(follower.args[0].id) in addresses
                    ):
                        slots[addresses[int(follower.args[0].id)]] = (
                            follower.res
                        )

    explicitly_requested_roots = set(map(str, (outputs or {}).keys()))
    named_outputs = dict(outputs or {})
    for function_name, function in functions.items():
        return_value = function.metadata.get("return_value")
        own_returns = {
            tuple(int(value.id) for value in instruction.args): tuple(instruction.args)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Ret", "ret"} and instruction.args
        }
        declared_ids = (
            (int(return_value.id),) if isinstance(return_value, SSAValue)
            else tuple(
                int(value_id)
                for _name, value_id in function.metadata.get("named_outputs") or ()
            )
        )
        if (
            function_name not in named_outputs
            and declared_ids
            and len(own_returns) == 1
            and len(next(iter(own_returns))) > len(declared_ids)
            and set(declared_ids) <= set(next(iter(own_returns)))
        ):
            # Program: ``def maybe_pick(x, y): return x * 2 if x != y else
            # None`` (fuzz seed 52).  Wrong record: optional lowering returns
            # the payload and its presence, but ``return_value`` names the
            # payload alone (as does ``named_outputs``), so the Fortran callee
            # declared one output while its callers pass a two-slot aggregate
            # (gfortran: REAL(8) to INTEGER(8)).  Rule: when the function's
            # one ``Ret`` returns its declared outputs beside other values,
            # the ``Ret`` operands are its outputs.
            named_outputs[function_name] = next(iter(own_returns.values()))
            continue
        # Program: ``s = n if c == 2 else n * 0.5; return s`` (c804, c805,
        # c806, c809).  Wrong record: ``named_outputs`` names the joined
        # source value ``s`` (t7), but the value union leaves as its frame
        # (tag + one payload per arm), which the published
        # ``aggregate_return_layouts`` read view expands ``s`` into and the
        # one ``Ret`` returns.  Fortran declared the lone t7 (a double) as
        # its output, so the frame cells C and LLVM publish were absent
        # (harness: ``KeyError`` on the tag id).  Rule: a declared output
        # with an aggregate return layout is its layout's members; when
        # those expand to exactly the one ``Ret``'s operands, the ``Ret``
        # operands are the outputs, as in C and LLVM.
        return_layouts = {
            int(output_id): tuple(map(int, members))
            for output_id, members in (
                function.metadata.get("aggregate_return_layouts") or ()
            )
        }
        expanded_ids = tuple(
            member
            for value_id in declared_ids
            for member in return_layouts.get(int(value_id), (int(value_id),))
        )
        if (
            function_name not in named_outputs
            and expanded_ids != declared_ids
            and len(own_returns) == 1
            and expanded_ids == next(iter(own_returns))
        ):
            named_outputs[function_name] = next(iter(own_returns.values()))
            continue
        if isinstance(return_value, SSAValue):
            # The function owns its return identity.  A caller-side aggregate
            # projection can carry a different local id for the same slot;
            # letting that derived catalogue override ``return_value`` makes
            # the callee assign an undeclared caller id and publishes the
            # wrong ABI symbol (binary_value and sum_double exposed this in a
            # whole-program native build).
            named_outputs[function_name] = (return_value,)
            continue
        if function_name in named_outputs:
            continue
        declared = tuple(function.metadata.get("named_outputs") or ())
        if not declared:
            # Program: ``while b != 0: a, b = b, a % b`` (c18; lane E).
            # Wrong record: a planned region with no return metadata was
            # named by its CALLERS' projection loads, and the last call site
            # won, so ``planned_region_0`` published the caller's id 955
            # while its body computed ``t3`` and left the output unwritten
            # (gcd(48, 18) returned 48).  Rule: as for ``return_value``, a
            # function's own ``Ret`` operands are its outputs; the caller
            # catalogue is consulted only when there is no single ``Ret``.
            returned = {
                tuple(int(value.id) for value in instruction.args): tuple(instruction.args)
                for block in function.blocks.values()
                for instruction in block.instrs
                if instruction.op in {"Ret", "ret"} and instruction.args
            }
            if len(returned) == 1:
                named_outputs[function_name] = next(iter(returned.values()))
                continue
            projected = aggregate_outputs.get(str(function_name))
            if projected:
                named_outputs[function_name] = tuple(
                    projected[position] for position in sorted(projected)
                )
            continue
        values = {
            int(value.id): value
            for value in function.args
        }
        values.update({
            int(instruction.res.id): instruction.res
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        })
        resolved = tuple(
            values[int(value_id)]
            for _name, value_id in declared
            if int(value_id) in values
        )
        if resolved:
            named_outputs[function_name] = resolved
    # Keep the record as declared (position space, repeats intact) beside the
    # canonical native slot list: call sites translate ``aggregate_index``
    # positions through the record into slots.
    named_output_records = {
        function_name: tuple(values)
        for function_name, values in named_outputs.items()
    }
    def _unread_storage_view(function_name: str, value: SSAValue) -> bool:
        """A returned formal of the function itself, read by no caller.

        Program: declared Sum over a tensor; planned region 5 returns
        ``arange(count).unsqueeze(-1)``: its own formal arange storage (and
        count) beside the view's shape and rank, and the aggregate fold
        rebinds every caller to that storage.  Wrong record: the returned
        formal still named an in/out slot, so the storage formal was
        declared at the view's rank 2 and the caller passed it the arena's
        ``c_ptr`` (type mismatch).  Rule: a formal returned unchanged is the
        caller's own value; when no caller projects it, it is not a native
        output.
        """

        function = functions.get(function_name)
        if function is None:
            return False
        if int(value.id) not in {int(formal.id) for formal in function.args}:
            return False
        if str(function_name) not in aggregate_outputs:
            # Only aggregate call sites say which positions they read; a
            # root or single-result callee publishes every return.
            return False
        record = named_output_records.get(function_name, ())
        projected = aggregate_outputs.get(str(function_name), {})
        return not any(
            position < len(record) and int(record[position].id) == int(value.id)
            for position in projected
        )

    named_outputs = {
        function_name: tuple({
            int(value.id): value for value in values
            if not _unread_storage_view(function_name, value)
        }.values())
        for function_name, values in named_outputs.items()
    }
    # ``named_outputs`` is also the internal call-signature catalogue, so it
    # eventually contains every returning helper.  It is not an export list.
    # Reachability begins at the entries the caller explicitly requested;
    # otherwise imported tensor helpers whose calls were legalized to native
    # Fortran expressions become accidental roots (notably the pointer-table
    # stack implementation, which has no Fortran value-level equivalent).
    roots = {
        name for name in explicitly_requested_roots if name in functions
    }
    if not roots and outputs is None and not extra_roots:
        roots.update(str(name) for name in named_outputs if str(name) in functions)
    if not explicitly_requested_roots and not extra_roots:
        # A nested format-spec validation diagnostic can leave an uncalled
        # decimal formatter in the canonical catalogue. With an explicit root
        # interface, its control_ir does not make it a standalone heap-return
        # entry. Follow the selected roots' real call edges below; retain the
        # implicit whole-control surface only when no interface was selected.
        roots.update(
            str(name)
            for name, function in functions.items()
            if function.metadata.get("control_ir")
        )
    roots.update(str(root) for root in extra_roots if str(root) in functions)
    from .ssa_storage_requirements import is_compiler_owned_storage
    for root_name in roots:
        public_values = (
            *(value for value in functions[root_name].args
              if not is_compiler_owned_storage(value)),
            *named_outputs.get(root_name, ()),
        )
        for value in public_values:
            layout = resolve_dtype_layout(value.dtype)
            if (layout is not None and layout.kind in {"int", "uint"}
                    and layout.numpy_dtype is None):
                raise FortranEmissionError(
                    f"internal dtype {layout.name!r} has no public Fortran buffer ABI"
                )
    if roots:
        reachable = set()
        pending = list(sorted(roots))
        while pending:
            function_name = pending.pop()
            if function_name in reachable or function_name not in functions:
                continue
            reachable.add(function_name)
            function = functions[function_name]
            for block in function.blocks.values():
                for instruction in block.instrs:
                    if instruction.op not in {"Call", "call"}:
                        continue
                    # A canonical tensor operation is emitted as a native
                    # Fortran expression.  Its C/LLVM helper name is retained
                    # for those targets, but is not a Fortran call edge.
                    if instruction.attributes.get("tensor_operation") or _static_span_assignment(instruction):
                        continue
                    callee = instruction.attributes.get("callee")
                    if callee in functions and callee not in reachable:
                        pending.append(str(callee))
        # Keep ordinary wrappers that call a selected implementation.  A
        # module containing ``cycle -> advance`` with advance as the declared
        # output surface still needs cycle; dropping it loses the public
        # entry that owns the call.  Settle both directions so any sibling
        # callees required by such a wrapper are retained too.
        changed = True
        while changed:
            changed = False
            for function_name, function in functions.items():
                callees = {
                    str(instruction.attributes.get("callee"))
                    for block in function.blocks.values()
                    for instruction in block.instrs
                    if instruction.op in {"Call", "call"}
                    and not instruction.attributes.get("tensor_operation")
                    and not _static_span_assignment(instruction)
                    and instruction.attributes.get("callee") in functions
                }
                if function_name in reachable:
                    additions = callees - reachable
                elif callees & reachable:
                    additions = {function_name}
                else:
                    additions = set()
                if additions:
                    reachable.update(additions)
                    changed = True
        functions = {
            name: function
            for name, function in functions.items()
            if name in reachable
        }
    native_symbols = _fortran_symbol_table(functions)
    extent_namespaces = {
        function_name: hashlib.sha256(
            str(function_name).encode("utf-8")
        ).hexdigest()[:12]
        for function_name in functions
    }
    # Two passes: a subroutine that calls another must pass exactly the
    # extents that one declares, and those are only known once it has been
    # emitted. The first pass is discarded apart from its signatures.
    callee_arity = {
        function_name: len(function.args)
        for function_name, function in functions.items()
    }
    callee_output_count = {
        function_name: len(named_outputs.get(function_name, ()))
        for function_name in functions
    }
    # SSA value ids are function-local. Determine address bases from each
    # function's own operators and explicit ABI contracts; a same-numbered
    # value in a sibling region is not evidence that this value is an array.
    from .ssa_call_storage import call_array_argument_ids

    method_array_bases: dict[str, set[int]] = {
        function_name: set(value_ids)
        for function_name, value_ids in call_array_argument_ids(
            functions, call_is_semantic_edge=lambda instruction: not _static_span_assignment(instruction),
            span_formal_is_array=_span_formal_is_array,
        ).items()
    }
    method_mutated_bases: dict[str, set[int]] = {}
    for function_name, function in functions.items():
        method = str(function_name)
        array_bases = method_array_bases.setdefault(method, set())
        mutated_bases = method_mutated_bases.setdefault(method, set())
        store_formal_ids = frozenset(int(formal.id) for formal in function.args)
        array_bases.update(
            int(argument.id)
            for argument in function.args
            if (
                _span_formal_is_array(argument)
                or int((argument.accounting or {}).get(
                    "program_abi_rank", 0
                )) > 0
                or int((argument.accounting or {}).get(
                    "ssa_call_rank", 0
                )) > 0
            )
        )
        sequence_arrays = set(map(
            int, function.metadata.get("sequence_array_argument_ids", ())
        ))
        array_bases.update(sequence_arrays)
        mutated_bases.update(sequence_arrays)
        address_to_base: dict[int, int] = {}
        for block in function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op in ("GetElementPtr", "getelementptr")
                    and instruction.args
                    and instruction.attributes.get("aggregate_index") is None
                ):
                    array_bases.add(int(instruction.args[0].id))
                    if instruction.res is not None:
                        address_to_base[int(instruction.res.id)] = int(
                            instruction.args[0].id
                        )
        for block in function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op in {"Call", "call"}
                    and instruction.attributes.get("callee") == "index_assign_double"
                    and len(instruction.args) == 7
                ):
                    # The kernel's first argument is its written resident.
                    # Propagate this through the same mutation graph as Store.
                    array_bases.add(int(instruction.args[0].id))
                    mutated_bases.add(int(instruction.args[0].id))
                if instruction.op in ("Store", "store") and len(instruction.args) == 2:
                    destination = int(instruction.args[1].id)
                    base = address_to_base.get(destination)
                    if base is not None:
                        mutated_bases.add(base)
                    elif destination in store_formal_ids:
                        # Direct stores write reference formals too. Publish
                        # that mutation into the incumbent call-edge fixed
                        # point so callers and the public ABI pass a reference,
                        # not a disposable scalar VALUE copy.
                        mutated_bases.add(destination)
    # Rank follows actual call edges by argument position. Numeric ids remain
    # function-local: only the caller operand and the corresponding callee
    # parameter are unified. This reaches pass-through wrappers without
    # treating same-numbered values in sibling regions as aliases.
    function_value_ranks: dict[str, dict[int, int]] = {}
    for function_name, function in functions.items():
        ranks: dict[int, int] = {}
        for value in (
            *function.args,
            *(
                instruction.res
                for block in function.blocks.values()
                for instruction in block.instrs
                if instruction.res is not None
            ),
        ):
            ranks[int(value.id)] = max(
                ranks.get(int(value.id), 0),
                len(tuple(value.shape or ())),
                int((value.accounting or {}).get("program_abi_rank", 0)),
                int((value.accounting or {}).get("ssa_call_rank", 0)),
            )
        for block in function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op in {"GetElementPtr", "getelementptr"}
                    and instruction.args
                    and instruction.attributes.get("aggregate_index") is None
                ):
                    base_id = int(instruction.args[0].id)
                    ranks[base_id] = max(
                        ranks.get(base_id, 0), len(instruction.args) - 1
                    )
        for base_id in method_array_bases.get(str(function_name), set()):
            ranks[int(base_id)] = max(ranks.get(int(base_id), 0), 1)
        function_value_ranks[str(function_name)] = ranks
    _phase(f"starting rank propagation over {len(functions)} function(s)")
    changed_ranks = True

    def is_scalar_extraction(instruction: Instr, operation: str) -> bool:
        identity = str(
            instruction.attributes.get("extraction_identity") or ""
        )
        source_operator = str(
            instruction.attributes.get("source_operator") or ""
        ).casefold()
        return (
            operation in {"Cast", "cast"}
            and (
                identity in {"builtins.float", "builtins.int", "builtins.bool"}
                or source_operator in {"float", "int", "bool"}
            )
        )

    def unify_rank(
        left_ranks: dict[int, int],
        left: SSAValue,
        right_ranks: dict[int, int],
        right: SSAValue,
    ) -> bool:
        left_id = int(left.id)
        right_id = int(right.id)
        rank = max(
            left_ranks.get(left_id, 0), right_ranks.get(right_id, 0)
        )
        changed = False
        if left_ranks.get(left_id, 0) != rank:
            left_ranks[left_id] = rank
            changed = True
        if right_ranks.get(right_id, 0) != rank:
            right_ranks[right_id] = rank
            changed = True
        return changed

    # Several independent fixpoint passes below (rank, scalar-control,
    # array-contract, dtype, mutation propagation) each used to rescan an
    # entire block's instructions twice for every aggregate-returning Call
    # in it, on every pass of their own ``while changed_*`` loop --
    # O(calls x block size), repeated per pass. That was never exercised at
    # scale because a structurally unresolved loop bound (see the
    # record-field ``.shape[i]`` fix in glsl_deployment_strategy.py) kept
    # a real per-cell loop body -- and the calls in it -- from ever being
    # reached, so no block here ever grew large enough for the O(N^2) scan
    # to matter. Once real, it made this pass effectively hang. Block
    # structure never changes across any of these fixpoint passes, so
    # index each block's GetElementPtr/Load instructions once, by their
    # source operand, and reuse the same index for every call and every
    # pass of every one of these loops, instead of rescanning.
    _aggregate_output_index_cache: dict[int, tuple[dict, dict]] = {}

    def _aggregate_output_indices(block):
        cached = _aggregate_output_index_cache.get(id(block))
        if cached is not None:
            return cached
        gep_by_source: dict = {}
        loads_by_source_id: dict = {}
        for candidate in block.instrs:
            op = candidate.op
            if (
                op in {"GetElementPtr", "getelementptr"}
                and candidate.res is not None
                and candidate.args
                and candidate.attributes.get("aggregate_index") is not None
            ):
                gep_by_source.setdefault(
                    id(candidate.args[0]), []
                ).append(candidate)
            elif (
                op in {"Load", "load"}
                and candidate.res is not None
                and candidate.args
            ):
                loads_by_source_id.setdefault(
                    int(candidate.args[0].id), []
                ).append(candidate)
        result = (gep_by_source, loads_by_source_id)
        _aggregate_output_index_cache[id(block)] = result
        return result

    _rank_pass = 0
    while changed_ranks:
        _rank_pass += 1
        _phase(f"rank propagation pass {_rank_pass}")
        changed_ranks = False
        for caller_name, caller in functions.items():
            caller_ranks = function_value_ranks[str(caller_name)]
            for block in caller.blocks.values():
                for instruction in block.instrs:
                    operation = str(
                        instruction.attributes.get("tensor_operation")
                        or instruction.op
                    )
                    if (
                        is_scalar_extraction(instruction, operation)
                        and instruction.res is not None
                    ):
                        # Scalar Python constructors consume one value even
                        # when their source is represented by a singleton
                        # arena. Do not inherit the source arena's rank.
                        pass
                    elif (
                        operation in {"CastLike", "cast_like"}
                        and instruction.res is not None
                        and instruction.args
                    ):
                        result_id = int(instruction.res.id)
                        value_rank = max(
                            caller_ranks.get(result_id, 0),
                            caller_ranks.get(int(instruction.args[0].id), 0),
                        )
                        if caller_ranks.get(result_id, 0) != value_rank:
                            caller_ranks[result_id] = value_rank
                            changed_ranks = True
                    elif (
                        instruction.res is not None
                        and instruction.args
                        and (
                            operation in _BINARY
                            or operation in _UNARY
                            or operation in _SHAPE_ONLY
                            or operation in {"Cast", "cast", "where"}
                        )
                    ):
                        result_id = int(instruction.res.id)
                        result_rank = max(
                            caller_ranks.get(result_id, 0),
                            *(caller_ranks.get(int(value.id), 0)
                              for value in instruction.args),
                        )
                        if caller_ranks.get(result_id, 0) != result_rank:
                            caller_ranks[result_id] = result_rank
                            changed_ranks = True
                    if instruction.op not in {"Call", "call"}:
                        continue
                    if _static_span_assignment(instruction):
                        continue
                    callee_name = str(
                        instruction.attributes.get("callee") or ""
                    )
                    callee = functions.get(callee_name)
                    if callee is None:
                        continue
                    callee_ranks = function_value_ranks[callee_name]
                    for actual, formal in zip(instruction.args, callee.args):
                        folded_view = (actual.accounting or {}).get(
                            "ssa_storage_view"
                        )
                        if (isinstance(folded_view, Mapping)
                                and folded_view.get("folded_view_id") is not None):
                            # Program: declared Sum over a tensor.  Wrong
                            # record: a folded view occurrence carries its
                            # storage's id, so unifying it with the view
                            # formal (rank 2) raised the storage (rank 1)
                            # and, through it, region 5's storage formal.
                            # Rule: the formal takes the view's rank; the
                            # storage keeps its own.
                            view_rank = int(folded_view.get("view_rank") or 0)
                            if callee_ranks.get(int(formal.id), 0) < view_rank:
                                callee_ranks[int(formal.id)] = view_rank
                                changed_ranks = True
                            continue
                        if unify_rank(
                            caller_ranks, actual, callee_ranks, formal
                        ):
                            changed_ranks = True
                    callee_outputs = tuple(named_outputs.get(callee_name, ()))
                    if not callee_outputs:
                        continue
                    caller_outputs: dict[int, SSAValue] = {}
                    if (
                        instruction.res is not None
                        and instruction.attributes.get("result_convention")
                        == "ssa.aggregate"
                    ):
                        gep_by_source, loads_by_source_id = (
                            _aggregate_output_indices(block)
                        )
                        addresses = {
                            int(candidate.res.id): int(
                                candidate.attributes["aggregate_index"]
                            )
                            for candidate in gep_by_source.get(
                                id(instruction.res), ()
                            )
                        }
                        for source_id, slot in addresses.items():
                            for candidate in loads_by_source_id.get(
                                source_id, ()
                            ):
                                caller_outputs[slot] = candidate.res
                    elif instruction.res is not None and len(callee_outputs) == 1:
                        caller_outputs[0] = instruction.res
                    for output_index, callee_output in enumerate(callee_outputs):
                        caller_output = caller_outputs.get(output_index)
                        if caller_output is not None and unify_rank(
                            caller_ranks,
                            caller_output,
                            callee_ranks,
                            callee_output,
                        ):
                            changed_ranks = True
    scalar_control_ids: dict[str, set[int]] = {}
    for function_name, function in functions.items():
        named_scalar_parameters = {
            str(name)
            for name, receipt in dict(
                function.metadata.get("parameter_value_abi") or {}
            ).items()
            if int(receipt.get("rank", 0)) == 0
        }
        parameter_names = {
            int(value_id): str(name)
            for name, value_id in function.metadata.get(
                "parameter_names", ()
            )
        }
        explicit_scalars = {
            int(value.id)
            for value in function.args
            if (
                str((value.accounting or {}).get("program_abi_storage"))
                == "scalar"
                or parameter_names.get(int(value.id))
                in named_scalar_parameters
            )
        }
        explicit_scalars.update(
            int(instruction.res.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if (
                instruction.res is not None
                and is_scalar_extraction(
                    instruction,
                    str(
                        instruction.attributes.get("tensor_operation")
                        or instruction.op
                    ),
                )
            )
        )
        scalar_control_ids[function_name] = explicit_scalars | {
            int(instruction.args[0].id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"CondBr", "condbr"} and instruction.args
        }
    direct_scalar_control_ids = {
        function_name: set(value_ids)
        for function_name, value_ids in scalar_control_ids.items()
    }
    _phase("rank propagation done, starting scalar-control propagation")
    changed_scalars = True
    _scalar_pass = 0
    while changed_scalars:
        _scalar_pass += 1
        _phase(f"scalar-control propagation pass {_scalar_pass}")
        changed_scalars = False
        for function_name, function in functions.items():
            scalar_ids = scalar_control_ids[function_name]
            for block in function.blocks.values():
                gep_by_source, loads_by_source_id = _aggregate_output_indices(
                    block
                )
                for instruction in block.instrs:
                    operation = str(
                        instruction.attributes.get("tensor_operation")
                        or instruction.op
                    )
                    if (
                        operation in {"CastLike", "cast_like"}
                        and instruction.res is not None
                        and len(instruction.args) >= 2
                        and int(instruction.args[1].id) in scalar_ids
                    ):
                        for value in (
                            instruction.args[0], instruction.res
                        ):
                            if int(value.id) not in scalar_ids:
                                scalar_ids.add(int(value.id))
                                changed_scalars = True
                    if (
                        instruction.res is not None
                        and int(instruction.res.id) in scalar_ids
                        and (
                            operation in _BINARY
                            or operation in _UNARY
                            or operation in _SHAPE_ONLY
                            or instruction.op in {"Phi", "phi"}
                        )
                    ):
                        for argument in instruction.args:
                            if int(argument.id) not in scalar_ids:
                                scalar_ids.add(int(argument.id))
                                changed_scalars = True
                    if instruction.op not in {"Call", "call"}:
                        continue
                    if _static_span_assignment(instruction):
                        continue
                    callee_name = str(instruction.attributes.get("callee") or "")
                    callee = functions.get(callee_name)
                    if callee is None:
                        continue
                    callee_scalars = scalar_control_ids[callee_name]
                    for actual, formal in zip(instruction.args, callee.args):
                        actual_id, formal_id = int(actual.id), int(formal.id)
                        if actual_id in scalar_ids or formal_id in callee_scalars:
                            if actual_id not in scalar_ids:
                                scalar_ids.add(actual_id)
                                changed_scalars = True
                            if formal_id not in callee_scalars:
                                callee_scalars.add(formal_id)
                                changed_scalars = True
                        if (
                            actual_id in direct_scalar_control_ids[function_name]
                            or formal_id in direct_scalar_control_ids[callee_name]
                        ):
                            if actual_id not in direct_scalar_control_ids[function_name]:
                                direct_scalar_control_ids[function_name].add(actual_id)
                                changed_scalars = True
                            if formal_id not in direct_scalar_control_ids[callee_name]:
                                direct_scalar_control_ids[callee_name].add(formal_id)
                                changed_scalars = True
                    if instruction.res is None:
                        continue
                    addresses = {
                        int(candidate.res.id): int(candidate.attributes["aggregate_index"])
                        for candidate in gep_by_source.get(id(instruction.res), ())
                    }
                    caller_outputs = {}
                    for source_id, slot in addresses.items():
                        for candidate in loads_by_source_id.get(source_id, ()):
                            caller_outputs[slot] = candidate.res
                    for output_index, callee_output in enumerate(
                        named_outputs.get(callee_name, ())
                    ):
                        caller_output = caller_outputs.get(output_index)
                        if caller_output is None:
                            continue
                        caller_id, callee_id = (
                            int(caller_output.id), int(callee_output.id)
                        )
                        if caller_id in scalar_ids or callee_id in callee_scalars:
                            if caller_id not in scalar_ids:
                                scalar_ids.add(caller_id)
                                changed_scalars = True
                            if callee_id not in callee_scalars:
                                callee_scalars.add(callee_id)
                                changed_scalars = True
                        if (
                            caller_id in direct_scalar_control_ids[function_name]
                            or callee_id in direct_scalar_control_ids[callee_name]
                        ):
                            if caller_id not in direct_scalar_control_ids[function_name]:
                                direct_scalar_control_ids[function_name].add(caller_id)
                                changed_scalars = True
                            if callee_id not in direct_scalar_control_ids[callee_name]:
                                direct_scalar_control_ids[callee_name].add(callee_id)
                                changed_scalars = True
    array_contract_ids = {
        function_name: set(map(int, method_array_bases.get(function_name, set())))
        for function_name in functions
    }
    _phase("scalar-control propagation done, starting array-contract propagation")
    changed_array_contracts = True
    _array_contract_pass = 0
    while changed_array_contracts:
        _array_contract_pass += 1
        _phase(f"array-contract propagation pass {_array_contract_pass}")
        changed_array_contracts = False
        for caller_name, caller in functions.items():
            caller_arrays = array_contract_ids[caller_name]
            for block in caller.blocks.values():
                gep_by_source, loads_by_source_id = _aggregate_output_indices(
                    block
                )
                for instruction in block.instrs:
                    if instruction.op not in {"Call", "call"}:
                        continue
                    if _static_span_assignment(instruction):
                        continue
                    callee_name = str(instruction.attributes.get("callee") or "")
                    callee = functions.get(callee_name)
                    if callee is None:
                        continue
                    callee_arrays = array_contract_ids[callee_name]
                    for actual, formal in zip(instruction.args, callee.args):
                        actual_id, formal_id = int(actual.id), int(formal.id)
                        if actual_id in caller_arrays or formal_id in callee_arrays:
                            if actual_id not in caller_arrays:
                                caller_arrays.add(actual_id)
                                changed_array_contracts = True
                            if formal_id not in callee_arrays:
                                callee_arrays.add(formal_id)
                                changed_array_contracts = True
                    if instruction.res is None:
                        continue
                    addresses = {
                        int(candidate.res.id): int(candidate.attributes["aggregate_index"])
                        for candidate in gep_by_source.get(id(instruction.res), ())
                    }
                    caller_outputs = {}
                    for source_id, slot in addresses.items():
                        for candidate in loads_by_source_id.get(source_id, ()):
                            caller_outputs[slot] = candidate.res
                    for output_index, callee_output in enumerate(
                        named_outputs.get(callee_name, ())
                    ):
                        caller_output = caller_outputs.get(output_index)
                        if caller_output is None:
                            continue
                        caller_id, callee_id = int(caller_output.id), int(callee_output.id)
                        if caller_id in caller_arrays or callee_id in callee_arrays:
                            if caller_id not in caller_arrays:
                                caller_arrays.add(caller_id)
                                changed_array_contracts = True
                            if callee_id not in callee_arrays:
                                callee_arrays.add(callee_id)
                                changed_array_contracts = True
    for function_name, scalar_ids in scalar_control_ids.items():
        for value_id in scalar_ids:
            if value_id not in array_contract_ids[function_name]:
                function_value_ranks[function_name][value_id] = 0
    for function_name, array_ids in array_contract_ids.items():
        protected_scalars = (
            direct_scalar_control_ids[function_name]
            - set(map(int, method_array_bases.get(function_name, set())))
            - set(map(int, array_ids))
        )
        for value_id in array_ids:
            if value_id in protected_scalars:
                continue
            function_value_ranks[function_name][value_id] = max(
                1, function_value_ranks[function_name].get(value_id, 0)
            )
    # Dtypes obey the same graph-wide signature constraints as ranks.  In
    # particular, aggregate loads frequently carry no dtype occurrence of
    # their own, while logical consumers provide stronger evidence than a
    # provisional numeric default inherited from Python scalar handling.
    variadic_spans = {}
    function_value_dtypes: dict[str, dict[int, str]] = {}
    logical_dtype_ids: dict[str, set[int]] = {}
    for function_name, function in functions.items():
        dtypes: dict[int, str] = {}
        logical_ids: set[int] = set()
        values = [*function.args, *named_outputs.get(function_name, ())]
        values.extend(
            value
            for block in function.blocks.values()
            for instruction in block.instrs
            for value in (
                *instruction.args,
                *((instruction.res,) if instruction.res is not None else ()),
            )
        )
        for value in values:
            candidate = str(value.dtype or "")
            if candidate and candidate not in {"unknown", "aggregate", "ptr", "pointer", "void"}:
                dtypes.setdefault(int(value.id), candidate)
        for block in function.blocks.values():
            for instruction in block.instrs:
                operation = str(
                    instruction.attributes.get("tensor_operation")
                    or instruction.op
                )
                if (
                    operation in {"CastLike", "cast_like"}
                    and instruction.res is not None
                    and len(instruction.args) >= 2
                ):
                    reference_dtype = dtypes.get(
                        int(instruction.args[1].id)
                    )
                    if reference_dtype is not None:
                        dtypes[int(instruction.res.id)] = reference_dtype
                if operation in {
                    "LAnd", "LOr", "logical_and", "logical_or"
                }:
                    if (
                        instruction.res is not None
                        and int(instruction.res.id)
                        not in array_contract_ids[str(function_name)]
                    ):
                        logical_ids.add(int(instruction.res.id))
                elif operation in {"LNot", "Not", "logical_not"}:
                    if (
                        instruction.res is not None
                        and int(instruction.res.id)
                        not in array_contract_ids[str(function_name)]
                    ):
                        logical_ids.add(int(instruction.res.id))
                elif (
                    operation in _COMPARISON
                    and instruction.res is not None
                    and int(instruction.res.id)
                    not in array_contract_ids[str(function_name)]
                ):
                    # Tensor comparison kernels in repository SSA use the
                    # same double-backed arena ABI as C and LLVM.  Only a
                    # scalar comparison becomes a Fortran LOGICAL value;
                    # promoting a tensor result to LOGICAL makes the imported
                    # numeric helper signature disagree with every caller.
                    logical_ids.add(int(instruction.res.id))
                # CondBr accepts ordinary scalar truthiness.  Its operand is
                # logical only when the producer/declared dtype says so; an
                # integer loop-carried value such as ``while value`` must stay
                # integer and be compared with zero at emission.
        for value_id in logical_ids:
            dtypes[value_id] = "bool"
        variadic = function.metadata.get("variadic_positional_parameter")
        table = module_sequence_tables.get(function_name)
        if variadic and table is not None:
            parameter_ids = dict(function.metadata.get("parameter_names", ()))
            sid = parameter_ids.get(variadic)
            descriptor = table.sequences.get(sid)
            if (descriptor is not None and descriptor.heap_owner_value_id is None
                    and tuple(descriptor.column_value_ids) == (sid,)
                    and tuple(descriptor.column_dtypes) == ("int64",) and dtypes.get(sid) in ("int", "int64")):
                # *values: int is an array of the descriptor's int64 elements.
                # The generic SSA integer spelling alone would emit a 32-bit array.
                dtypes[sid] = descriptor.column_dtypes[0]
                variadic_spans[function_name] = {"parameter": variadic, "sequence_id": sid}
        function_value_dtypes[str(function_name)] = dtypes
        logical_dtype_ids[str(function_name)] = logical_ids

    _phase("array-contract propagation done, starting dtype propagation")
    changed_dtypes = True
    _dtype_pass = 0
    while changed_dtypes:
        _dtype_pass += 1
        _phase(f"dtype propagation pass {_dtype_pass}")
        changed_dtypes = False
        for caller_name, caller in functions.items():
            caller_dtypes = function_value_dtypes[str(caller_name)]
            caller_logical = logical_dtype_ids[str(caller_name)]
            for block in caller.blocks.values():
                gep_by_source, loads_by_source_id = _aggregate_output_indices(
                    block
                )
                for instruction in block.instrs:
                    if instruction.op not in {"Call", "call"}:
                        continue
                    if _static_span_assignment(instruction):
                        continue
                    callee_name = str(instruction.attributes.get("callee") or "")
                    callee = functions.get(callee_name)
                    if callee is None:
                        continue
                    callee_dtypes = function_value_dtypes[callee_name]
                    callee_logical = logical_dtype_ids[callee_name]
                    for actual, formal in zip(instruction.args, callee.args):
                        actual_id, formal_id = int(actual.id), int(formal.id)
                        # A value can be "logical" on one call boundary
                        # (e.g. it's the predicate of a comparison feeding
                        # THIS callee) while carrying an unrelated, already
                        # -settled, non-bool dtype from a DIFFERENT call
                        # boundary that happens to share the same SSA id.
                        # Unconditionally forcing "bool" onto that shared
                        # id, then having the other relationship's own pass
                        # sync it back to its real dtype, never converges --
                        # this is why dtype propagation ran thousands of
                        # passes instead of a handful. Only settle "bool"
                        # here when neither side already holds a different,
                        # concrete dtype; a genuine conflict is left
                        # unresolved for this pass rather than fought over.
                        actual_settled_conflict = caller_dtypes.get(
                            actual_id
                        ) not in (None, "bool")
                        formal_settled_conflict = callee_dtypes.get(
                            formal_id
                        ) not in (None, "bool")
                        if (
                            (actual_id in caller_logical or formal_id in callee_logical)
                            and not actual_settled_conflict
                            and not formal_settled_conflict
                        ):
                            settled = "bool"
                            caller_logical.add(actual_id)
                            callee_logical.add(formal_id)
                        else:
                            actual_dtype = caller_dtypes.get(actual_id)
                            formal_dtype = callee_dtypes.get(formal_id)
                            if actual_dtype is None and formal_dtype is not None:
                                caller_dtypes[actual_id] = formal_dtype
                                changed_dtypes = True
                            elif formal_dtype is None and actual_dtype is not None:
                                callee_dtypes[formal_id] = actual_dtype
                                changed_dtypes = True
                            continue
                        if settled and caller_dtypes.get(actual_id) != settled:
                            caller_dtypes[actual_id] = settled
                            changed_dtypes = True
                        if settled and callee_dtypes.get(formal_id) != settled:
                            callee_dtypes[formal_id] = settled
                            changed_dtypes = True
                    callee_output_values = tuple(named_outputs.get(callee_name, ()))
                    if not callee_output_values or instruction.res is None:
                        continue
                    # ``aggregate_index`` positions the source RETURN RECORD
                    # (repeats intact), not the canonicalized slot list -- the
                    # same distinction ``_region_call`` translates through at
                    # emission time.  Do the same translation here, or a
                    # repeated identity earlier in the record shifts every
                    # later position's dtype onto the wrong slot.
                    raw_record = tuple(
                        named_output_records.get(callee_name, ())
                    ) or callee_output_values
                    slot_index_by_id = {
                        int(value.id): index
                        for index, value in enumerate(callee_output_values)
                    }
                    position_to_slot = {
                        position: slot_index_by_id[int(record_value.id)]
                        for position, record_value in enumerate(raw_record)
                        if int(record_value.id) in slot_index_by_id
                    }
                    addresses = {
                        int(candidate.res.id): int(candidate.attributes["aggregate_index"])
                        for candidate in gep_by_source.get(id(instruction.res), ())
                    }
                    caller_outputs = {}
                    for source_id, slot in addresses.items():
                        if slot not in position_to_slot:
                            continue
                        for candidate in loads_by_source_id.get(source_id, ()):
                            caller_outputs[position_to_slot[slot]] = candidate.res
                    for output_index, callee_output in enumerate(callee_output_values):
                        caller_output = caller_outputs.get(output_index)
                        if caller_output is None:
                            continue
                        caller_id = int(caller_output.id)
                        callee_id = int(callee_output.id)
                        # Same conflict guard as the argument-side settling
                        # above: don't force "bool" onto a shared SSA id
                        # that already holds a different, concrete dtype
                        # from an unrelated call relationship.
                        caller_settled_conflict = caller_dtypes.get(
                            caller_id
                        ) not in (None, "bool")
                        callee_settled_conflict = callee_dtypes.get(
                            callee_id
                        ) not in (None, "bool")
                        if (
                            (caller_id in caller_logical or callee_id in callee_logical)
                            and not caller_settled_conflict
                            and not callee_settled_conflict
                        ):
                            settled = "bool"
                            caller_logical.add(caller_id)
                            callee_logical.add(callee_id)
                        else:
                            caller_dtype = caller_dtypes.get(caller_id)
                            callee_dtype = callee_dtypes.get(callee_id)
                            if callee_dtype is not None and caller_dtype is None:
                                caller_dtypes[caller_id] = callee_dtype
                                changed_dtypes = True
                            elif callee_dtype is None and caller_dtype is not None:
                                callee_dtypes[callee_id] = caller_dtype
                                changed_dtypes = True
                            continue
                        if settled and caller_dtypes.get(caller_id) != settled:
                            caller_dtypes[caller_id] = settled
                            changed_dtypes = True
                        if settled and callee_dtypes.get(callee_id) != settled:
                            callee_dtypes[callee_id] = settled
                            changed_dtypes = True
    # Program: ``ys = sorted([5, n, 2, 9])`` (c127; lane E).  Wrong record:
    # call-binding rank propagation gave a heap sequence's capacity cell
    # rank one, so the entry exposed it as an array whose extent no feed
    # can supply.  Rule: a heap sequence's capacity is one scalar cell (its
    # arena is reached through the column's pointer cell).  The cell is
    # minted once and bound through every helper, including helpers whose
    # own table does not describe the sequence (a sort's scratch arenas).
    heap_capacity_ids = {
        int(descriptor.capacity_value_id)
        for table in module_sequence_tables.values()
        for descriptor in table.sequences.values()
        if descriptor.heap_owner_value_id is not None
    }
    for function_name, ranks in function_value_ranks.items():
        for capacity_id in heap_capacity_ids & set(ranks):
            ranks[capacity_id] = 0
        method_array_bases.get(function_name, set()).difference_update(
            heap_capacity_ids
        )
    for function_name, ranks in function_value_ranks.items():
        formal_ids = {
            int(argument.id) for argument in functions[function_name].args
        }
        method_array_bases.setdefault(function_name, set()).update(
            value_id
            for value_id, rank in ranks.items()
            if rank > 0 and value_id in formal_ids
        )
    function_mutated_values = {
        function_name: set(method_mutated_bases.get(function_name, set())) | {
            int(argument.id)
            for argument in function.args
            if (
                any(
                    int(argument.id) == int(output.id)
                    for output in named_outputs.get(function_name, ())
                )
                or any(
                    instruction.res is not None
                    and int(instruction.res.id) == int(argument.id)
                    for block in function.blocks.values()
                    for instruction in block.instrs
                )
            )
        }
        | {
            int(value.id)
            for block in function.blocks.values() for instruction in block.instrs
            if instruction.op == "Phi" and instruction.res is not None
            and (instruction.res.accounting or {}).get("record_field_reference")
            for value in instruction.args
        }
        for function_name, function in functions.items()
    }
    _phase("dtype propagation done, starting mutation propagation")
    changed_mutation = True
    _mutation_pass = 0
    while changed_mutation:
        _mutation_pass += 1
        _phase(f"mutation propagation pass {_mutation_pass}")
        changed_mutation = False
        for caller_name, caller in functions.items():
            caller_mutated = function_mutated_values[caller_name]
            for block in caller.blocks.values():
                for instruction in block.instrs:
                    if instruction.op not in {"Call", "call"}:
                        continue
                    callee_name = str(
                        instruction.attributes.get("callee") or ""
                    )
                    callee = functions.get(callee_name)
                    if callee is None:
                        continue
                    callee_mutated = function_mutated_values[callee_name]
                    for actual, formal in zip(instruction.args, callee.args):
                        if (
                            int(formal.id) in callee_mutated
                            and int(actual.id) not in caller_mutated
                        ):
                            caller_mutated.add(int(actual.id))
                            changed_mutation = True
    method_mutated_bases = function_mutated_values
    _phase("mutation propagation done, generating Fortran source")
    callee_inout_pairs = {
        function_name: tuple(
            (input_index, output_index)
            for input_index, argument in enumerate(function.args)
            for output_index, output in enumerate(
                named_outputs.get(function_name, ())
            )
            if int(argument.id) == int(output.id)
        )
        for function_name, function in functions.items()
    }
    callee_array_arguments = {
        function_name: tuple(
            position
            for position, argument in enumerate(function.args)
            if int(argument.id) not in set(map(
                int,
                function.metadata.get("scalar_variant_argument_ids", ()),
            ))
            and (
                int(argument.id) in method_array_bases.get(
                    function_name, set()
                )
                or int((argument.accounting or {}).get(
                    "program_abi_rank", 0
                )) > 0
                or int((argument.accounting or {}).get(
                    "ssa_call_rank", 0
                )) > 0
                or function_value_ranks.get(function_name, {}).get(
                    int(argument.id), 0
                ) > 0
                or _is_array(argument)
            )
        )
        for function_name, function in functions.items()
    }
    from .ssa_storage_requirements import module_storage_requirements, static_child_pool_dimensions

    storage_requirements = module_storage_requirements(module)
    function_value_shapes = {
        function_name: {
            value_id: requirement.shape
            for value_id, requirement in storage_requirements.get(
                function_name, {}
            ).items()
            if requirement.shape
        }
        for function_name in functions
    }
    extent_aliases = _runtime_extent_aliases(functions)
    # The audited owned-heap carriers of every frame (``ssa_storage_
    # requirements.owned_tensor_data_bindings``), read exactly as the C module
    # lane reads them: a region's logical tensor views its carrier's arena,
    # and a caller's value named for a callee carrier is one pointer cell.
    owned_tensor_bindings: dict[str, tuple[Any, ...]] = {}
    if isinstance(module, IRModule) and getattr(module, "tensor_tables", None):
        from .ssa_storage_requirements import owned_tensor_data_bindings

        for owned_function in functions:
            if owned_function in module.functions:
                owned_tensor_bindings[owned_function] = tuple(
                    binding for binding in owned_tensor_data_bindings(
                        module, owned_function,
                    ) if not binding.inherited
                )

    from .ssa_record_return_state import accepted_ssa_component
    from .frame_identity_book import _frame_owner_book
    module_exception_book = (
        module.metadata.get("identity_book")
        if isinstance(module, IRModule) else None
    )
    exception_sources = {
        function_name: (
            _frame_owner_book(function)
            if accepted_ssa_component(function)
            else (module_exception_book, None)
        )
        for function_name, function in functions.items()
    }

    def extent_signature(
        function_name: str,
        signatures: Mapping[str, Sequence[str]],
    ) -> tuple[str, ...]:
        function = functions[function_name]
        return emit_function(
                function,
                dtype=dtype,
                trig_solver=trig_solver,
                outputs=named_outputs.get(function_name, ()),
                callee_extents=signatures,
                callee_arity=callee_arity,
                callee_output_count=callee_output_count,
                callee_outputs=named_outputs,
                callee_output_records=named_output_records,
                callee_arguments={
                    name: candidate.args for name, candidate in functions.items()
                },
                callee_array_arguments=callee_array_arguments,
                callee_inout_pairs=callee_inout_pairs,
                array_base_ids=(
                    method_array_bases.get(function_name, set())
                    - set(map(
                        int,
                        function.metadata.get(
                            "scalar_variant_argument_ids", ()
                        ),
                    ))
                ),
                mutated_base_ids=method_mutated_bases.get(
                    function_name, set()
                ),
                dynamic_array_ranks=function_value_ranks.get(
                    function_name, {}
                ),
                value_dtypes=function_value_dtypes.get(function_name, {}),
                value_shapes=function_value_shapes.get(function_name, {}),
                tensor_table=module_tensor_tables.get(function_name),
                runtime_shape_vectors=module_runtime_shape_vectors.get(
                    function_name, {}
                ),
                sequence_table=module_sequence_tables.get(function_name),
                native_symbol=native_symbols[function_name],
                callee_native_symbols=native_symbols,
                extent_namespace=extent_namespaces[function_name],
                dynamic_extent_aliases=extent_aliases.get(function_name, {}),
                owned_tensor_bindings=owned_tensor_bindings,
                source_exception_book=exception_sources[function_name][0],
            ).extent_names

    # Extents are a finite call-signature dataflow problem, but dynamic names
    # are callee-local formal dimensions, not global set members. Re-emit only
    # signatures so each call can substitute its actual tensor view before an
    # unresolved extent is propagated toward the public entry.
    local_extents = {
        function_name: extent_signature(function_name, {})
        for function_name in functions
    }
    callee_extents: dict[str, tuple[str, ...]] = dict(local_extents)
    for _ in range(max(1, len(functions) + 1)):
        updated_extents = {
            function_name: extent_signature(function_name, callee_extents)
            for function_name in functions
        }
        if updated_extents == callee_extents:
            break
        callee_extents = updated_extents
    else:  # pragma: no cover - finite call signatures must converge.
        raise RuntimeError("Fortran call ABI extents did not reach a fixed point")
    # A function no other function here calls is an entry: it owns the heap
    # its frame's owner cells collect, and releases it on return.
    called_functions = {
        str(instruction.attributes.get("callee") or "")
        for function in functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op in {"Call", "call"}
    }

    from . import fortran_owned_result
    owned_results = {}
    if isinstance(module, IRModule):
        for function_name in functions.keys() - called_functions:
            result = fortran_owned_result.single_result(module, function_name, named_outputs.get(function_name, ()))
            if result is not None:
                owned_results[function_name] = result

    def emit_subroutines(
        signatures: Mapping[str, Sequence[str]],
        formal_dtypes: Mapping[str, Sequence[str]] | None = None,
        output_dtypes: Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[FortranSubroutine, ...]:
        return tuple(
            emit_function(
                function,
                trig_solver=trig_solver,
                dtype=dtype,
                outputs=named_outputs.get(function_name, ()),
                callee_extents=signatures,
                callee_argument_dtypes=formal_dtypes,
                callee_output_dtypes=output_dtypes,
                callee_arity=callee_arity,
                callee_output_count=callee_output_count,
                callee_outputs=named_outputs,
                callee_output_records=named_output_records,
                callee_arguments={
                    key: candidate.args for key, candidate in functions.items()
                },
                callee_array_arguments=callee_array_arguments,
                callee_inout_pairs=callee_inout_pairs,
                array_base_ids=(
                    method_array_bases.get(function_name, set())
                    - set(map(
                        int,
                        function.metadata.get("scalar_variant_argument_ids", ()),
                    ))
                ),
                mutated_base_ids=method_mutated_bases.get(function_name, set()),
                dynamic_array_ranks=function_value_ranks.get(function_name, {}),
                value_dtypes=function_value_dtypes.get(function_name, {}),
                value_shapes=function_value_shapes.get(function_name, {}),
                tensor_table=module_tensor_tables.get(function_name),
                runtime_shape_vectors=module_runtime_shape_vectors.get(
                    function_name, {}
                ),
                sequence_table=module_sequence_tables.get(function_name),
                native_symbol=native_symbols[function_name],
                callee_native_symbols=native_symbols,
                extent_namespace=extent_namespaces[function_name],
                release_heap_owners=function_name not in called_functions,
                owned_sequence_result=owned_results.get(function_name),
                dynamic_extent_aliases=extent_aliases.get(function_name, {}),
                owned_tensor_bindings=owned_tensor_bindings,
                source_exception_book=exception_sources[function_name][0],
            )
            for function_name, function in functions.items()
        )

    callee_formal_dtypes: dict[str, tuple[str, ...]] = {}
    callee_result_dtypes: dict[str, tuple[str, ...]] = {}
    _signature_pass_limit = max(1, len(functions) + 2)
    for _signature_pass in range(_signature_pass_limit):
        _phase(
            f"emitting subroutine bodies, signature pass "
            f"{_signature_pass + 1}/{_signature_pass_limit}"
        )
        subroutines = emit_subroutines(
            callee_extents, callee_formal_dtypes, callee_result_dtypes
        )
        emitted_extents = {
            function_name: subroutine.extent_names
            for function_name, subroutine in zip(functions, subroutines)
        }
        emitted_formal_dtypes = {
            function_name: subroutine.argument_dtypes
            for function_name, subroutine in zip(functions, subroutines)
        }
        emitted_result_dtypes = {
            function_name: subroutine.output_dtypes
            for function_name, subroutine in zip(functions, subroutines)
        }
        if (
            emitted_extents == callee_extents
            and emitted_formal_dtypes == callee_formal_dtypes
            and emitted_result_dtypes == callee_result_dtypes
        ):
            break
        callee_extents = emitted_extents
        callee_formal_dtypes = emitted_formal_dtypes
        callee_result_dtypes = emitted_result_dtypes
    else:  # pragma: no cover - final signatures must stabilize.
        raise RuntimeError("Fortran emitted extents did not stabilize")
    if module_exception_book is not None and any(
        subroutine.exception_receipts for subroutine in subroutines
    ):
        from .concordance_declarations import (
            EMISSION_FORTRAN, FORTRAN_EXCEPTION_OPERATION,
        )
        from .identity_concordance import Derived, Mode

        # Retained repository books predate this target page. Their closed
        # vocabulary is extended through the registry's declared-page API.
        module_exception_book.registry.declare_page(
            FORTRAN_EXCEPTION_OPERATION.name,
            FORTRAN_EXCEPTION_OPERATION.row_fields,
            FORTRAN_EXCEPTION_OPERATION.fact_type,
        )

        for function_name, subroutine in zip(functions, subroutines):
            source_book, source_digest = exception_sources[function_name]
            for source_cell, operation, result_id, inputs, policy in subroutine.exception_receipts:
                source_receipt = (
                    module_exception_book.import_cell(source_book, source_cell, source_digest)
                    if source_book is not module_exception_book else source_cell
                )
                module_exception_book.post(
                    FORTRAN_EXCEPTION_OPERATION, (source_cell, function_name, result_id),
                    (operation, inputs, policy), stage=EMISSION_FORTRAN,
                    provenance=Derived((source_receipt,)), mode=Mode.CONCORD,
                )
    emitted_dynamic_arrays = {
        function_name: dict(subroutine.dynamic_array_extents)
        for function_name, subroutine in zip(functions, subroutines)
    }
    emitted_dynamic_dimensions = {
        function_name: dict(subroutine.dynamic_array_dimensions)
        for function_name, subroutine in zip(functions, subroutines)
    }
    emitted_reference_arguments = {
        function_name: subroutine.reference_argument_ids
        for function_name, subroutine in zip(functions, subroutines)
    }
    lines = [
        f"module {name}",
        "  use, intrinsic :: iso_c_binding",
        "  implicit none",
        "contains",
        "",
        "  pure integer(c_int64_t) function turing_python_bit_length(value)",
        "    integer(c_int64_t), intent(in), value :: value",
        "    integer(c_int64_t) :: magnitude",
        "    if (value == 0_c_int64_t) then",
        "      turing_python_bit_length = 0_c_int64_t",
        "    else if (value == -huge(value) - 1_c_int64_t) then",
        "      turing_python_bit_length = bit_size(value)",
        "    else",
        "      magnitude = abs(value)",
        "      turing_python_bit_length = bit_size(magnitude) - leadz(magnitude)",
        "    end if",
        "  end function turing_python_bit_length",
        "",
        *(
            _HEAP_HELPERS
            if any("turing_heap_" in sub.source for sub in subroutines)
            else ()
        ),
        *[sub.source for sub in subroutines],
        "",
        f"end module {name}",
    ]
    # Describe what was generated, from the same Function objects, so callers
    # stop rediscovering the signature by reading emitted source.
    from .compiled_program_api import CompiledProgramAPI, describe_fortran_function
    from .output_publication import publication_metadata

    def _kind(function_name: str) -> str:
        function = functions[function_name]
        if function.metadata.get("control_ir"):
            return "control"
        if function_name.startswith("numerical_region_"):
            return "region"
        if function_name.endswith("_control"):
            return "control"
        return "numerical"

    entry_points = []
    subroutine_by_name = {item.name: item for item in subroutines}
    for function_name, function in functions.items():
        if function_name not in roots:
            # Reachable Fortran procedures use the native Fortran signature
            # catalogue above. Only the already selected exports cross the
            # foreign/public ABI; internal i128 operands do not acquire a
            # ctypes/NumPy representation merely because a helper is called.
            continue
        kind = _kind(function_name)
        note = None
        if kind == "control":
            note = (
                "call this one: a program whose control shell has a loop "
                "iterates here, and calling the numerical subroutine "
                "directly runs the loop body once"
            )
        source_names = {
            int(value_id): str(source_name)
            for source_name, value_id in function.metadata.get(
                "named_outputs", ()
            )
        }
        # These are declared function parameters, not aliases selected by
        # identity-table ordering. They authoritatively name ABI inputs.
        source_names.update({
            int(value_id): str(source_name)
            for source_name, value_id in function.metadata.get(
                "parameter_names", ()
            )
        })
        scalar_source_transforms = {
            int(value_id): (str(source_name), str(transform))
            for value_id, source_name, transform in function.metadata.get(
                "scalar_source_transforms", ()
            )
        }
        source_names.update({
            value_id: source_name
            for value_id, (source_name, _transform)
            in scalar_source_transforms.items()
        })
        # Record-valued parameters are expanded into fields and carry their
        # own accounting names. Scalar source parameters can survive that
        # expansion without a ``parameter_names`` pair, while the extraction
        # contract still retains their ordered ``parameter_value_abi``. Use
        # that receipt only when the remaining source arguments match it
        # exactly; ambiguity must stay visible rather than guessed by id.
        scalar_abi_names = tuple(
            str(source_name)
            for source_name, receipt in dict(
                function.metadata.get("parameter_value_abi") or {}
            ).items()
            if str(receipt.get("function") or "") in {
                "",
                str(function_name),
                str(function_name).rsplit("__", 1)[-1],
            }
        )
        unnamed_source_args = tuple(
            value
            for value in function.args
            if (
                int(value.id) not in source_names
                and not (value.accounting or {}).get("program_abi_parameter")
                and not (value.accounting or {}).get("linked_call_frame_storage")
                and not (value.accounting or {}).get("returned_record_storage")
            )
        )
        if scalar_abi_names and len(unnamed_source_args) == len(scalar_abi_names):
            source_names.update(
                (int(value.id), source_name)
                for value, source_name in zip(
                    unnamed_source_args, scalar_abi_names
                )
            )
        entry_points.append(
            describe_fortran_function(
                function_name,
                function,
                # Use the final second-pass signature. A caller can acquire
                # transitive extent arguments from a callee even when its
                # own values do not have that shape; the discarded first
                # pass deliberately cannot see those call requirements.
                extent_names=emitted_extents.get(function_name, ()),
                outputs=named_outputs.get(function_name, ()),
                kind=kind,
                note=note,
                source_names=source_names,
                source_transforms={
                    value_id: transform
                    for value_id, (_source_name, transform)
                    in scalar_source_transforms.items()
                },
                dynamic_array_extents=emitted_dynamic_arrays.get(
                    function_name, {}
                ),
                dynamic_array_dimensions=emitted_dynamic_dimensions.get(
                    function_name, {}
                ),
                array_argument_ids=(
                    int(function.args[position].id)
                    for position in callee_array_arguments.get(
                        function_name, ()
                    )
                ),
                reference_argument_ids=emitted_reference_arguments.get(
                    function_name, ()
                ),
                value_dtypes={int(value.id): resolved
                    for values, resolved_types in (
                        (function.args, subroutine_by_name[function_name].argument_dtypes),
                        (named_outputs.get(function_name, ()), subroutine_by_name[function_name].output_dtypes))
                    for value, resolved in zip(values, resolved_types, strict=True)},
                value_shapes={int(value.id): shape
                    for values, resolved_shapes in (
                        (function.args, subroutine_by_name[function_name].argument_shapes),
                        (named_outputs.get(function_name, ()), subroutine_by_name[function_name].output_shapes))
                    for value, shape in zip(values, resolved_shapes, strict=True)},
                value_layouts={
                    int(value.id): layout
                    for value in (
                        *function.args,
                        *named_outputs.get(function_name, ()),
                    )
                    if (layout := _published_tensor_layout(
                        function_name, int(value.id),
                    )) is not None
                },
            )
        )
    control_entries = [e.name for e in entry_points if e.kind == "control"]
    sequence_output_surfaces: dict[str, list[dict[str, Any]]] = {}
    for function_name, table in module_sequence_tables.items():
        function = functions.get(function_name)
        if function is None:
            continue
        materializations = tuple(
            function.metadata.get("extraction_materializations", ())
        )
        surfaces = []
        for output_index, output in enumerate(named_outputs.get(function_name, ())):
            descriptor = next((
                candidate
                for candidate in table.sequences.values()
                if int(output.id) == int(candidate.sequence_id)
                or int(output.id) in set(map(int, candidate.column_value_ids))
            ), None)
            if descriptor is None:
                continue
            materialization = next((
                str(record.get("extraction_identity"))
                for record in materializations
                if int(record.get("source_sequence_id", -1))
                == int(descriptor.sequence_id)
                and str(record.get("lowering") or "").startswith("immutable")
            ), None)
            if materialization is None and function_name in owned_results:
                proved = owned_results[function_name]
                if int(descriptor.sequence_id) == proved.data_id:
                    materialization = "builtins.bytes"
            surfaces.append({
                "output_index": int(output_index),
                "sequence_id": int(descriptor.sequence_id),
                "materialization_identity": materialization,
            })
        if surfaces:
            sequence_output_surfaces[function_name] = surfaces
    owned_result_contracts = {}
    for ordinal, entry in enumerate(entry_points):
        result = owned_results.get(entry.name)
        if result is None:
            continue
        procedure = f"turing_result_release_{ordinal}"
        occupied = {symbol.casefold() for symbol in native_symbols.values()}
        while procedure.casefold() in occupied:
            procedure += "_r"
        if entry.symbol + "_release_owned_results" in functions:
            raise FortranEmissionError(f"owned-result release symbol collides with an entry of {name}")
        release_source, contract = fortran_owned_result.publish_release(entry, result, procedure)
        lines[-1:-1] = release_source
        owned_result_contracts[entry.name] = contract
    sequence_runtime_bindings: dict[str, list[dict[str, Any]]] = {}
    sequence_source_transforms = {
        function_name: {
            int(sequence_id): (str(source_name), str(transform))
            for sequence_id, source_name, transform
            in function.metadata.get("sequence_source_transforms", ())
        }
        for function_name, function in functions.items()
    }
    entry_by_name = {entry.name: entry for entry in entry_points}
    # Program: c217 (``with_list(n)`` and ``with_dict(n)`` called from
    # ``root``; lane E).  Wrong record: only an entry's OWN sequence table
    # was published, so a callee's hoisted capacity cell stayed 0, every
    # append and store reported "full", and the root returned 0 -- the C
    # wrapper's record before c217.  Rule: the same linked descriptors the
    # C and LLVM wrappers publish (``_linked_frame_sequences``), in entry
    # ids.
    from .ssa_c_backend import _linked_frame_sequences

    linked_sequence_descriptors: dict[str, tuple[Any, ...]] = {}
    for function_name in entry_by_name:
        own = module_sequence_tables.get(function_name)
        own_ids = set() if own is None else {
            int(descriptor.sequence_id) for descriptor in own.sequences.values()
        }
        every_linked = tuple(
            _linked_frame_sequences(module, function_name)
            if isinstance(module, IRModule) else ()
        )
        linked = tuple(
            descriptor
            for descriptor in every_linked
            # A callee's sequence id that collides with one of the entry's
            # own cannot be published under it in the sequence table.
            if int(descriptor.sequence_id) not in own_ids
        )
        if linked:
            linked_sequence_descriptors[function_name] = linked
        if own is None and not every_linked:
            continue
        described = entry_by_name[function_name]
        # Program: ``localgrow(x)`` builds ``xs = [7, 5]; xs.append(x)`` and
        # ``root`` has its own list, both sequence 3 (fuzz seed 46, corpus
        # c303).  Wrong record: the colliding callee sequence got no runtime
        # binding, so its hoisted capacity cell stayed 0, every append
        # reported "full" into a status nobody read, and the callee summed
        # zeros (Fortran silently wrong where C is right).  Rule: every
        # linked sequence's capacity is published; a binding carries its own
        # column shapes, so it never looks its descriptor up by a sequence id
        # that two functions share.
        published_sequences = (
            *(() if own is None else own.sequences.values()), *every_linked,
        )
        parameter_names = {parameter.name for parameter in described.parameters}
        workspace_names = {parameter.name for parameter in described.parameters if parameter.role == "workspace"}
        extent_parameters = tuple(
            parameter.name
            for parameter in described.parameters
            if parameter.role == "extent"
        )
        extent_runtime_policies = {
            extent: ("unit" if extent == "extent_1" else "capacity")
            for extent in extent_parameters
        }
        function = functions.get(function_name)
        child_pool_dimensions = {
            int(sequence.sequence_id): (rows, stride)
            for sequence, rows, stride in static_child_pool_dimensions(function, own)
        }
        authored_parameter_roots = {
            str(item if isinstance(item, str) else item[0])
            for item in (
                () if function is None
                else function.metadata.get("parameter_names", ())
            )
        }
        if function is not None:
            authored_parameter_roots.update(map(
                str,
                dict(function.metadata.get("parameter_record_abi") or {}),
            ))
            authored_parameter_roots.update(map(
                str,
                dict(function.metadata.get("parameter_value_abi") or {}),
            ))
        for parameter in described.parameters:
            if (
                not parameter.source_name
                or str(parameter.source_name).split(".", 1)[0]
                not in authored_parameter_roots
            ):
                continue
            parameter_extents = tuple(dict.fromkeys((
                *((parameter.extent,) if parameter.extent is not None else ()),
                *parameter.extents,
            )))
            for extent in parameter_extents:
                # A source span's length cell has the same authored name, but its
                # one physical slot stays one even when the returned bytes grow.
                if function_name in owned_results and extent == "extent_1" and parameter.shape == (1,):
                    continue
                if extent in extent_runtime_policies:
                    extent_runtime_policies[extent] = (
                        f"source_length:{parameter.source_name}"
                    )
        bindings = []
        for descriptor in published_sequences:
            required_ids = (
                int(descriptor.length_address_id),
                int(descriptor.capacity_value_id),
                *((int(descriptor.status_address_id),)
                  if descriptor.status_address_id is not None else ()),
            )
            required_parameters = tuple(f"t{value_id}" for value_id in required_ids)
            if any(name not in parameter_names for name in required_parameters):
                continue
            status_values = next((
                dict(candidate.metadata.get("status_values") or {})
                for candidate in functions.values()
                if int(candidate.metadata.get(
                    "sequence_id",
                    candidate.metadata.get("destination_sequence_id", -1),
                )) == int(descriptor.sequence_id)
                and candidate.metadata.get("status_values")
            ), {})
            dimensions = child_pool_dimensions.get(int(descriptor.sequence_id)) if own is not None and (
                own.sequences.get(int(descriptor.sequence_id)) is descriptor
            ) else None
            static_pool = {}
            if dimensions is not None:
                pool = descriptor.child_table_pool
                rows, stride = dimensions
                static_pool = {
                    f"t{int(value_id)}": value
                    for value_id, value in ((descriptor.capacity_value_id, rows),
                                            (pool.capacity_value_id, rows * stride),
                                            (pool.row_stride_value_id, stride))
                    if f"t{int(value_id)}" in workspace_names
                }
            bindings.append({
                "sequence_id": int(descriptor.sequence_id),
                "column_parameters": [
                    f"t{int(value_id)}"
                    for value_id in descriptor.column_value_ids
                    if f"t{int(value_id)}" in parameter_names
                ],
                "column_shapes": [
                    [int(extent) for extent in shape]
                    for value_id, shape in zip(
                        descriptor.column_value_ids,
                        descriptor.column_shapes or tuple(
                            () for _ in descriptor.column_value_ids
                        ),
                        strict=True,
                    )
                    if f"t{int(value_id)}" in parameter_names
                ],
                "local_column_value_ids": [
                    int(value_id)
                    for value_id in descriptor.column_value_ids
                    if f"t{int(value_id)}" not in parameter_names
                ],
                "length_parameter": f"t{int(descriptor.length_address_id)}",
                "capacity_parameter": f"t{int(descriptor.capacity_value_id)}",
                "status_parameter": (
                    f"t{int(descriptor.status_address_id)}"
                    if descriptor.status_address_id is not None else None
                ),
                # These values are now part of the published ABI contract;
                # consumers never need to reverse-engineer generated extent
                # spellings. Fixed one-cell length/status arenas use unit
                # extents and every remaining dynamic sequence extent uses
                # the caller-selected capacity.
                "extent_parameters": dict(extent_runtime_policies),
                "status_values": status_values,
                **({"fixed_child_workspace": static_pool} if static_pool else {}),
            })
        if bindings:
            sequence_runtime_bindings[function_name] = bindings
    from .shell_external_references import external_reference_thunk_symbol

    external_reference_thunks = []
    for function_name, function in functions.items():
        resolved_dtypes = function_value_dtypes.get(function_name, {})
        for block in function.blocks.values():
            for instruction in block.instrs:
                if not (
                    instruction.op in {"Call", "call"}
                    and instruction.attributes.get("external_reference")
                    and instruction.res is not None
                ):
                    continue
                external_reference_thunks.append({
                    "symbol": external_reference_thunk_symbol(
                        function_name,
                        int(instruction.attributes["external_callsite_id"]),
                        str(instruction.attributes["external_identity"]),
                    ),
                    "function": str(function_name),
                    "callsite_id": int(
                        instruction.attributes["external_callsite_id"]
                    ),
                    "identity": str(
                        instruction.attributes["external_identity"]
                    ),
                    "argument_dtypes": [
                        str(
                            resolved_dtypes.get(int(argument.id))
                            or argument.dtype
                            or dtype
                        )
                        for argument in instruction.args
                    ],
                    "argument_sequences": [
                        {
                            "position": int(item["position"]),
                            "sequence_id": int(item["sequence_id"]),
                            "encoding": str(item["encoding"]),
                        }
                        for item in instruction.attributes.get(
                            "external_argument_sequences", ()
                        )
                    ],
                    "keyword_names": list(map(
                        str,
                        instruction.attributes.get("keyword_names") or (),
                    )),
                    "result_dtype": str(
                        "utf8_sequence"
                        if instruction.attributes.get(
                            "external_result_sequence"
                        ) == "utf8"
                        else resolved_dtypes.get(int(instruction.res.id))
                        or instruction.res.dtype or dtype
                    ),
                    "shell_abi": str(instruction.attributes["shell_abi"]),
                    "native_abi": str(
                        instruction.attributes.get("native_abi") or ""
                    ),
                    "runtime_owner": str(
                        instruction.attributes.get("runtime_owner") or ""
                    ),
                    "shell_profiles": list(map(
                        str, instruction.attributes.get("shell_profiles") or (),
                    )),
                    "external_domain": str(
                        instruction.attributes["external_domain"]
                    ),
                })
    # A CPython call-out can fail at run time and raises the same packet an
    # authored exception does, so its module carries the packet runtime too.
    exception_packet_runtime = any(
        subroutine.exception_receipts for subroutine in subroutines
    ) or any(
        thunk["native_abi"] == "cpython-c-api"
        for thunk in external_reference_thunks
    )
    api = CompiledProgramAPI(
        module=name,
        language="fortran",
        entry=control_entries[0] if control_entries else None,
        entry_points=tuple(entry_points),
            metadata={
                "dtype": dtype,
                "exception_packet_runtime": exception_packet_runtime,
                "fortran_internal_symbols": dict(native_symbols),
                "external_reference_thunk_schema": (
                    "turing.external-reference-c-thunk.v1"
                ),
                "external_reference_thunks": external_reference_thunks,
                **({
                    "host_callback_schema": HOST_CALLBACK_SCHEMA,
                    "host_callbacks": {
                        str(function_name): [
                            dict(entry)
                            for entry in function.metadata["host_callbacks"]
                        ]
                        for function_name, function in functions.items()
                        if function.metadata.get("host_callbacks")
                    },
                    "host_callback_bindings": {
                        str(function_name): [
                            dict(entry)
                            for entry in function.metadata[
                                "host_callback_bindings"
                            ]
                        ]
                        for function_name, function in functions.items()
                        if function.metadata.get("host_callback_bindings")
                    },
                } if any(
                    function.metadata.get("host_callbacks")
                    or function.metadata.get("host_callback_bindings")
                    for function in functions.values()
                ) else {}),
                **({
                    "host_linear_region_inlining": list(
                        host_linear_region_inlining
                    ),
                } if host_linear_region_inlining else {}),
                **({
                "shell_io": dict(getattr(module, "metadata", {})["shell_io"]),
            } if getattr(module, "metadata", {}).get("shell_io") else {}),
            **publication_metadata(functions),
            "tensor_table_schema": "turing.repository-ssa-tensor-table.v1",
            "tensor_tables": {
                function_name: [
                    descriptor.to_mapping()
                    for descriptor in table.tensors.values()
                ]
                for function_name, table in module_tensor_tables.items()
                if function_name in functions and table.tensors
            },
            # Sequence descriptors are the public memory contract for every
            # lowered list/set/dict/table.  Publishing them beside the tensor
            # table lets a non-Python caller allocate the exact resident
            # columns and mutable length/status cells the emitted SSA uses;
            # otherwise the generated signature exposes anonymous pointers
            # without their row layout, uniqueness, or capacity semantics.
            "sequence_table_schema": "turing.repository-ssa-sequence-table.v1",
            "sequence_tables": {
                function_name: [
                    {
                        **descriptor.to_mapping(),
                        "source_names": list(dict(
                            functions[function_name].metadata.get(
                                "sequence_value_names", ()
                            )
                        ).get(int(descriptor.sequence_id), ())),
                        **({
                            "source_name": sequence_source_transforms[
                                function_name
                            ][int(descriptor.sequence_id)][0],
                            "source_names": [sequence_source_transforms[
                                function_name
                            ][int(descriptor.sequence_id)][0]],
                            "source_transform": sequence_source_transforms[
                                function_name
                            ][int(descriptor.sequence_id)][1],
                        } if int(descriptor.sequence_id) in (
                            sequence_source_transforms.get(function_name, {})
                        ) else {}),
                    }
                    for descriptor in table.sequences.values()
                ] + [
                    descriptor.to_mapping()
                    for descriptor in linked_sequence_descriptors.get(function_name, ())
                ]
                for function_name, table in module_sequence_tables.items()
                if function_name in functions and table.sequences
            } | {
                function_name: [
                    descriptor.to_mapping() for descriptor in linked
                ]
                for function_name, linked in linked_sequence_descriptors.items()
                if function_name in functions
                and not (
                    function_name in module_sequence_tables
                    and module_sequence_tables[function_name].sequences
                )
            },
            # A sequence arena can be both an ABI input/inout and the authored
            # return value.  Ordinary scalar output accounting intentionally
            # omits that alias, so publish the return-to-descriptor correlation
            # explicitly rather than asking wrappers to infer it from argument
            # order or source spelling.
            "sequence_output_surface_schema": (
                "turing.repository-ssa-sequence-output-surfaces.v1"
            ),
            "sequence_output_surfaces": sequence_output_surfaces,
            **({"variadic_spans": variadic_spans} if variadic_spans else {}),
            **({"owned_sequence_results": owned_result_contracts} if owned_result_contracts else {}),
            "sequence_runtime_binding_schema": (
                "turing.repository-ssa-sequence-runtime-bindings.v1"
            ),
            "sequence_runtime_bindings": sequence_runtime_bindings,
            "validation_contract_schema": (
                "turing.repository-ssa-validation-contracts.v1"
            ),
            "validation_contracts": {
                function_name: list(
                    function.metadata.get("validation_contracts", ())
                )
                for function_name, function in functions.items()
                if function.metadata.get("validation_contracts")
            },
            "class_table_schema": "turing.repository-ssa-class-table.v1",
            "class_table": [
                {
                    "identity": record.identity,
                    "fields": [
                        {"name": field.name, "slot": int(field.slot)}
                        for field in record.fields
                    ],
                    "methods": [
                        {
                            "name": method.name,
                            "function_reference": int(
                                method.function_reference
                            ),
                            "function_name": method.function_name,
                        }
                        for method in record.methods
                    ],
                }
                for record in getattr(module_class_table, "classes", ())
            ],
            "function_table_schema": "turing.repository-ssa-function-table.v1",
            "function_table": [
                {
                    "reference": int(entry.reference.address),
                    "name": entry.name,
                    "qualified_name": entry.qualified_name,
                    "state": entry.state.value,
                    "recursive": bool(entry.recursive),
                    "parameter_contracts": [
                        {
                            "name": contract.name,
                            "transfer": contract.transfer.value,
                            "access": contract.access.value,
                            "storage": contract.storage.value,
                            "scope": contract.scope.value,
                        }
                        for contract in entry.parameter_contracts
                    ],
                }
                for entry in (module_function_table or ())
            ],
            "record_table_schema": "turing.repository-ssa-record-table.v1",
            "record_tables": {
                function_name: records
                for function_name, table in module_record_tables.items()
                if function_name in functions
                for records in ([
                    descriptor.to_mapping()
                    for descriptor in table.records.values()
                    if not _conceptual_record(
                        descriptor, _function_value_ids(functions[function_name]),
                    )
                ],)
                if records
            },
            "value_union_table_schema": (
                "turing.repository-ssa-value-union-table.v1"
            ),
            "value_union_tables": {
                function_name: [
                    descriptor.to_mapping()
                    for descriptor in table.unions.values()
                ]
                for function_name, table in module_value_union_tables.items()
                if function_name in functions and table.unions
            },
        },
    )
    _phase("Fortran source generation done")
    return FortranModule(
        name, "\n".join(lines) + "\n", subroutines, api=api,
        precision_sections=module_precision_sections,
        exception_packet_runtime=exception_packet_runtime,
    )


def _function_value_ids(function: Any) -> set[int]:
    """Every SSA id a function defines: its formals and instruction results."""

    value_ids = {int(value.id) for value in function.args}
    value_ids.update(
        int(instruction.res.id)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
    )
    return value_ids


def _conceptual_record(descriptor: Any, available_value_ids: set[int]) -> bool:
    """A record descriptor with no physical presence in its function.

    Program: ``s = S(0); if c > 0: s.n = c * 2 else: s.n = 7 - c; return
    s.n`` (corpus c397).  The record is a compile-time correlation: neither
    its id nor any field value is an SSA value of ``root`` (the constructor's
    ``0`` is overwritten on both arms and never emitted).  The C backend reads
    record tables only for record parameters; Fortran refused the module with
    "record 'S' field 'n' names absent SSA values [2]".  Rule: a descriptor
    is checked (and exported) only when the record itself is resident; a
    resident record with an absent field still refuses, and so does any
    record with a field naming storage (a span, sequence, nested record or
    reference): those name arenas the function must hold.

    Program: ``s = S(a, 0); for ...: s.m += 1`` (c532, c535-c538, c550).
    Wrong record: field ``n`` holds the formal ``a`` (resident), so the
    record counted as physical, while field ``m``'s constructor ``0`` was
    re-materialized as the loop phi's own constant and its descriptor id
    is no SSA value of ``root``; Fortran refused with "record 'S' field
    'm' names absent SSA values [4]" where C (which reads record tables
    only for resident record formals) ran it.  A resident field VALUE is
    an ordinary SSA value, not the record's presence.
    """

    if int(descriptor.record_id) in available_value_ids:
        return False
    return not any(
        str(getattr(field.storage, "value", field.storage)) != "scalar"
        or field.sequence_id is not None
        or field.record_id is not None
        for field in descriptor.fields
    )


# Toolchains that are commonly installed but left off PATH on Windows.  A
# compiler that exists is worth finding: without one the compile-and-run path
# silently disappears and emitted code goes unverified.
_KNOWN_COMPILER_PATHS = (
    r"C:\msys64\mingw64\bin\gfortran.exe",
    r"C:\MinGW\bin\gfortran.exe",
    r"C:\w64devkit\bin\gfortran.exe",
    r"C:\ProgramData\chocolatey\bin\gfortran.exe",
)


def fortran_compiler() -> str | None:
    """Return an available Fortran compiler, or ``None``.

    Emission never requires one.  This exists so callers can decide whether the
    compile-and-run path is available rather than discovering it by failure.
    ``TURING_FC`` overrides the search.
    """

    import os

    override = os.environ.get("TURING_FC")
    if override and Path(override).exists():
        return override
    for candidate in ("gfortran", "ifx", "ifort", "flang", "lfortran"):
        found = shutil.which(candidate)
        if found:
            return found
    for candidate in _KNOWN_COMPILER_PATHS:
        if Path(candidate).exists():
            return candidate
    return None


def compile_module(
    module: FortranModule,
    *,
    directory: str | Path | None = None,
    extra_flags: Sequence[str] | None = None,
    standalone: bool = True,
) -> Path:
    """Compile a generated module to a shared library.

    Raises ``FortranEmissionError`` when no compiler is present; callers that
    only need source should not call this.
    """

    compiler = fortran_compiler()
    if compiler is None:
        raise FortranEmissionError(
            "no Fortran compiler found; emission does not require one, "
            "but compile_module does"
        )
    import os
    import sys
    from .fortran_toolchain import (
        aggressive_fortran_flags,
        stage_standalone_fortran_runtime,
        standalone_fortran_link_flags,
        standalone_runtime_shim_sources,
        native_fortran_flags,
    )

    workdir = Path(
        directory or tempfile.mkdtemp(prefix="turing_fortran_")
    ).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    source = module.write(workdir)
    suffix = ".dll" if sys.platform == "win32" else ".so"
    library = workdir / f"{module.name}{suffix}"
    compile_flags = tuple(extra_flags or aggressive_fortran_flags(
        compiler,
        precision_sections=bool(getattr(module, "precision_sections", False)),
    ))
    try:
        compile_flags = native_fortran_flags(compiler, module.source, compile_flags)
        link_flags = (
            standalone_fortran_link_flags(compiler, shared=True)
            if standalone else ()
        )
        if standalone:
            stage_standalone_fortran_runtime(compiler, workdir, shared=True)
    except ValueError as error:
        raise FortranEmissionError(str(error)) from error
    shim_sources = standalone_runtime_shim_sources(
        compiler, workdir, standalone
    )
    external_thunks = tuple(
        (getattr(module, "api", None).metadata or {}).get(
            "external_reference_thunks", ()
        )
        if getattr(module, "api", None) is not None else ()
    )
    native_external_sources: tuple[str, ...] = ()
    native_external_libraries: tuple[str, ...] = ()
    native_thunks = tuple(
        thunk for thunk in external_thunks
        if str(thunk.get("native_abi") or "") != "cpython-c-api"
    )
    if native_thunks:
        from .shell_external_references import (
            emit_native_external_reference_adapter,
        )

        adapter_path = workdir / f"{module.name}.native-external.c"
        adapter_path.write_text(
            emit_native_external_reference_adapter(native_thunks),
            encoding="utf-8",
        )
        native_external_sources = (str(adapter_path),)
        if any(
            str(thunk.get("native_abi") or "") == "turing-liblzma-v1"
            for thunk in native_thunks
        ):
            toolchain = Path(compiler).parent.parent
            liblzma = next((
                candidate for candidate in (
                    toolchain / "lib" / "liblzma.a",
                    toolchain / "lib" / "liblzma.dll.a",
                )
                if candidate.is_file()
            ), None)
            if liblzma is None:
                raise FortranEmissionError(
                    "turing-liblzma-v1 requires the selected native "
                    "toolchain's declared liblzma import/static library"
                )
            native_external_libraries = (str(liblzma),)
    if shim_sources and os.name == "nt":
        # GCC's LTO plugin publishes the shim's weak PE symbol as a different
        # symbol type from the archive reference.  Compile this small static
        # runtime link without LTO; ordinary optimized modules keep LTO.
        compile_flags = tuple(flag for flag in compile_flags if not flag.startswith("-flto"))
        link_flags = tuple(flag for flag in link_flags if not flag.startswith("-flto"))
    validation_runtime_sources = (
        (str(Path(__file__).resolve().parents[1] /
             "common/tensors/accelerator_backends/c_backend/turing_validation_runtime.c"),)
        if module.exception_packet_runtime else ()
    )
    command = [
        compiler,
        "-shared",
        *(() if sys.platform == "win32" else ("-fPIC",)),
        *compile_flags,
        str(source),
        *native_external_sources,
        *validation_runtime_sources,
        *shim_sources,
        "-o",
        str(library),
        *native_external_libraries,
        *link_flags,
    ]

    # gfortran spawns f951, which loads libgmp/libmpfr from the toolchain's own
    # bin directory.  When the compiler is invoked by absolute path and that
    # directory is not on PATH, f951 fails to load and gfortran exits non-zero
    # with no diagnostic at all.  Put it on PATH for the child.
    environment = dict(os.environ)
    compiler_bin = str(Path(compiler).parent)
    environment["PATH"] = compiler_bin + os.pathsep + environment.get("PATH", "")

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(workdir),
        env=environment,
    )
    if completed.returncode != 0:
        raise FortranEmissionError(
            f"Fortran compilation failed:\n{completed.stderr}"
        )
    return library


__all__ = [
    "DEFAULT_DTYPE",
    "FortranEmissionError",
    "FortranModule",
    "FortranShortfall",
    "FortranSubroutine",
    "compile_module",
    "dimension_extents",
    "emit_function",
    "emit_module",
    "fortran_compiler",
    "supported_tensor_operations",
]


# ---------------------------------------------------------------------------
# Running a compiled Fortran core: the shared execution face.
#
# The packed pointer-array entry takes every published parameter in one
# call, and the API records name each formal by the SSA value id it came
# from -- so the same value-id-keyed feed dictionary every other lane
# consumes marshals this one too. Nothing here knows what the kernel
# computes; it reads the records.
# ---------------------------------------------------------------------------

import numpy as np
from ..transmogrifier.dtype_layout import c_abi_type_table, shell_numpy_dtype

# Reuse the common dtype authority, once. np.dtype(ctypes.c_double) runs
# NumPy's ctypes introspection on EVERY preparation slot; the mixed probe
# measured roughly 200us to stamp nine parameters that need only typed cells.
_FORTRAN_ABI_NUMPY_DTYPES = {
    ctypes_name: np.dtype(numpy_name)
    for name, (_c_type, ctypes_name) in c_abi_type_table().items()
    for numpy_name in (shell_numpy_dtype(name),)
    if numpy_name is not None
}
# An owned-heap cell is one native address slot, handed in null.
_FORTRAN_ABI_NUMPY_DTYPES["c_void_p"] = np.dtype(np.uintp)


class FortranCoreExecution:
    """Allocated buffers and a bound packed entry, mirroring the LLVM face."""

    def __init__(self, buffers, entry, pointers, count, slots=(), owned_result=None,
                 release=None, validation_library=None):
        self.buffers = buffers
        self._entry = entry
        self._pointers = pointers
        self._count = count
        # Pointer-table entries do not own their NumPy allocations. Extent
        # cells also need to live through every repeated native invocation.
        self._slots = tuple(slots)
        self._owned_result = owned_result
        self._release = release
        self._validation_library = validation_library
        self._physical_buffers = dict(buffers) if owned_result else None

    def run(self) -> "FortranCoreExecution":
        if self._validation_library is not None:
            import ctypes

            reset = self._validation_library.turing_validation_error_reset
            reset.argtypes, reset.restype = [], None
            reset()
        if not self._entry(self._pointers, self._count):
            raise RuntimeError("packed Fortran entry rejected its arguments")
        if self._validation_library is not None:
            from .native_faults import check_native_validation

            take = self._validation_library.turing_validation_error_take
            take.argtypes, take.restype = [], ctypes.c_uint32
            check_native_validation(
                self._validation_library, take, "Fortran runtime",
            )
        if self._owned_result is not None:
            from .runtime_abi import copy_owned_sequence_results
            try:
                self.buffers.update(copy_owned_sequence_results(self._physical_buffers, (self._owned_result,)))
            finally:
                self._release(self._pointers)
        return self


class FortranCoreNative:
    """A compiled Fortran core behind the packed pointer-array ABI.

    The published API records name every parameter ``t<value_id>`` and name
    each dynamic extent with the value id of the array it measures, so the
    same value-id-keyed feed dictionary every other lane consumes marshals
    this one too -- nothing here knows the operator, only the records.
    """

    #: Loaded Fortran libraries, kept for the life of the process.  This is
    #: the process-wide residency table every backend shares
    #: (``native_residency``): a standalone-linked gfortran artifact carries
    #: its own runtime, and unloading it takes the process down, so a library
    #: is loaded once, never unloaded, and re-used by every later variant that
    #: resolves to the same path.
    _owned_contract = None
    _release = None
    _LIBRARIES: dict = _native_residency._RESIDENT
    # ``os.add_dll_directory`` search handles are active only while the handle
    # lives.  The compiled API already publishes the exact runtime dependency
    # paths selected by the producer; retain one handle per published directory
    # alongside the process-lifetime library table.
    _DLL_DIRECTORIES: dict = _native_residency._DLL_DIRECTORIES

    def __init__(self, library_path: Path, entry_record, api=None):
        import ctypes
        import os

        self._entry_record = entry_record
        self._api = api
        symbol = f"{entry_record.symbol}__packed"
        resolved = str(Path(library_path).resolve())
        library = FortranCoreNative._LIBRARIES.get(resolved)
        metadata = {} if api is None else dict(api.metadata)
        published_path = Path(resolved).with_suffix(".api.yaml")
        # The library publishes its loader paths and ownership/release metadata
        # beside its executable, including when a caller has just its entry.
        if published_path.is_file() and (api is None or library is None):
            from .compiled_program_api import load_api

            metadata.update(load_api(published_path).get("metadata") or {})
        self._metadata = metadata
        if library is None:
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                for dependency in metadata.get("runtime_dependencies", ()):
                    dependency_path = Path(str(dependency["path"])).resolve()
                    directory = str(dependency_path.parent)
                    if directory not in FortranCoreNative._DLL_DIRECTORIES:
                        FortranCoreNative._DLL_DIRECTORIES[directory] = (
                            os.add_dll_directory(directory)
                        )
        library = _native_residency.resident_library(resolved)
        self._library = library
        self._validation_packets = bool(metadata.get("exception_packet_runtime"))
        if self._validation_packets and not hasattr(library, "turing_validation_error_take_packet"):
            raise ValueError("declared Fortran exception packet runtime is absent")
        function = getattr(library, symbol)
        function.restype = ctypes.c_int
        function.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
        ]
        self._packed = function
        self._owned_contract = metadata.get("owned_sequence_results", {}).get(entry_record.name)
        self._release = None
        if self._owned_contract:
            from .fortran_owned_result import bind_release
            self._release = bind_release(library, self._owned_contract)

    def prepare_execution(self, feeds, *, extent_overrides=None) -> FortranCoreExecution:
        import ctypes
        import re

        parameters = tuple(self._entry_record.parameters)
        from .native_shell_abi import _element_count, _extent_values
        overrides = dict(extent_overrides or {})
        for parameter in parameters:
            if parameter.role != "extent" or parameter.name in overrides:
                continue
            matched = re.search(r"_(\d+)_(\d+)$", str(parameter.name))
            if matched and int(matched.group(1)) in feeds:
                measured = np.atleast_1d(np.asarray(feeds[int(matched.group(1))]))
                axis = int(matched.group(2)) - 1
                if axis >= measured.ndim:
                    raise ValueError(f"feed rank cannot resolve {parameter.name}")
                overrides[parameter.name] = int(measured.shape[axis])
        extents = _extent_values(self._entry_record, overrides)
        slots = []
        buffers: dict[int, Any] = {}
        for parameter in parameters:
            # The published type is authoritative: int64 lengths and bool
            # controls must not be stamped into an eight-byte float cell.
            try:
                dtype = _FORTRAN_ABI_NUMPY_DTYPES[str(parameter.ctypes_name)]
            except KeyError as error:
                raise ValueError(f"unsupported Fortran native type {parameter.ctypes_name!r}") from error
            if str(getattr(parameter, "role", "")) == "extent":
                held = np.asarray([extents[parameter.name]], dtype=dtype)
            else:
                value_id = int(str(parameter.name).lstrip("t"))
                fed = feeds.get(value_id)
                count = _element_count(parameter, extents)
                if fed is None:
                    owned_data = self._owned_contract and value_id == self._owned_contract["ports"][0]
                    if parameter.role in {"input", "inout"} and not owned_data:
                        raise ValueError(f"missing Fortran feed {value_id}")
                    held = np.zeros(count, dtype=dtype)
                else:
                    held = np.ascontiguousarray(np.atleast_1d(np.asarray(fed)), dtype=dtype)
                    if held.size != count:
                        raise ValueError(f"Fortran feed {value_id} has {held.size} elements; ABI needs {count}")
                buffers[value_id] = held
            slots.append(held)
        # Local sequence workspaces are caller-owned in Fortran. Publish the
        # capacity of the actual allocations through the EXISTING descriptor,
        # just as C/LLVM publish their privately owned root allocations.
        metadata = self._metadata if hasattr(self, "_metadata") else self._api.metadata
        descriptors = {int(item["sequence_id"]): item for item in
            (metadata.get("sequence_tables") or {}).get(self._entry_record.name, ())}
        pointer_parameters = {
            str(parameter.name): str(parameter.dtype) == "ptr"
            for parameter in parameters
        }
        for binding in (metadata.get("sequence_runtime_bindings") or {}).get(self._entry_record.name, ()):
            for parameter, value in binding.get("fixed_child_workspace", {}).items():
                value_id = int(parameter.lstrip("t"))
                if value_id not in feeds:
                    buffers[value_id][0] = value
            if any(
                pointer_parameters.get(str(column))
                for column in binding["column_parameters"]
            ):
                # A heap sequence's column is a null cell, not resident
                # rows: its capacity stays 0, so the first append grows it.
                # Read from the column's own ABI type: a callee's binding
                # can carry a sequence id that names another root sequence.
                continue
            if "column_shapes" in binding:
                row_shapes = {
                    int(column.lstrip("t")): tuple(shape)
                    for column, shape in zip(
                        binding["column_parameters"], binding["column_shapes"],
                        strict=True,
                    )
                }
            else:
                descriptor = descriptors[int(binding["sequence_id"])]
                row_shapes = dict(zip(descriptor["column_value_ids"], descriptor["column_shapes"], strict=True))
            rows = []
            for column in binding["column_parameters"]:
                column_id = int(column.lstrip("t"))
                width = int(np.prod(row_shapes[column_id])) if row_shapes[column_id] else 1
                rows.append(buffers[column_id].size // width)
            if not rows:
                continue
            capacity_id = int(binding["capacity_parameter"].lstrip("t"))
            allocated_rows = min(rows)
            if capacity_id not in feeds:
                buffers[capacity_id][0] = allocated_rows
            elif not 0 <= int(buffers[capacity_id][0]) <= allocated_rows:
                raise ValueError("Fortran sequence capacity exceeds its resident columns")
        pointers = (ctypes.c_void_p * len(slots))(*(
            ctypes.c_void_p(int(held.ctypes.data)) for held in slots
        ))
        return FortranCoreExecution(
            buffers, self._packed, pointers, len(slots), slots,
            self._owned_contract["ports"] if self._owned_contract else None, self._release,
            self._library if getattr(self, "_validation_packets", False) else None,
        )
