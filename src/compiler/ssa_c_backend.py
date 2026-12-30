"""Direct scalar repository-SSA to C emission.

This lane consumes ``Function`` instructions directly.  It does not construct
or consult a FusedProgram; unsupported SSA operations remain explicit
shortfalls.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from collections import Counter
import math
from pathlib import Path
import subprocess
import os
import sys
from typing import Any, Mapping, Sequence

from ..transmogrifier.dtype_layout import (
    c_lane_dtype_for_storage,
    c_lane_numpy_dtype,
    c_lane_storage_for_llvm_type,
    layout_for as dtype_layout,
    resolve as resolve_dtype,
)
from ..transmogrifier.ssa import Function, IRModule
from .hierarchical_plan import TENSOR_OPERATION_SCALAR_SPELLING
from .native_faults import INT_OVERFLOW as _INT_OVERFLOW_CODE
from .max_semantics import NUMPY, c_step, max_step_rule
from .output_publication import (
    function_output_publications,
    publication_surface_plan,
)
from .ssa_aggregate_abi import analyze_aggregate_abi, is_storage_view
from .string_table import string_token


@dataclass(frozen=True, slots=True)
class CEmissionShortfall:
    operation: str
    reason: str


def summarize_c_shortfalls(
    shortfalls: Sequence[CEmissionShortfall],
) -> tuple[str, ...]:
    """Collapse causal C gaps separately from unavailable-operand fallout."""

    primary = Counter(
        (item.operation, item.reason)
        for item in shortfalls
        if item.operation != "operand"
    )
    unavailable = Counter(
        (
            item.reason.rpartition(" in ")[2]
            if " in " in item.reason else "unknown function"
        )
        for item in shortfalls
        if item.operation == "operand"
    )
    result = [
        f"{operation}: {reason}" + (f" ({count} occurrences)" if count > 1 else "")
        for (operation, reason), count in primary.items()
    ]
    # Name the first few unavailable operands per function: a fallout count
    # alone cannot be traced to the value whose emission failed.
    samples: dict[str, list[str]] = {}
    for item in shortfalls:
        if item.operation != "operand":
            continue
        function = (
            item.reason.rpartition(" in ")[2]
            if " in " in item.reason else "unknown function"
        )
        detail = item.reason.rpartition(" in ")[0] if " in " in item.reason else item.reason
        bucket = samples.setdefault(function, [])
        if len(bucket) < 6 and detail not in bucket:
            bucket.append(detail)
    result.extend(
        f"operand fallout: {count} unavailable use(s) in {function}"
        + (f" [{'; '.join(samples.get(function, ()))}]" if samples.get(function) else "")
        for function, count in unavailable.items()
    )
    return tuple(result)


@dataclass(slots=True)
class CFunctionArtifact:
    name: str
    source: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    shortfalls: tuple[CEmissionShortfall, ...]
    output_publications: tuple[Mapping[str, Any], ...] = ()
    output_surfaces: Mapping[str, Any] = field(default_factory=dict)
    #: True when any emitted instruction belonged to a precision section;
    #: gates the fast-math refusal below, same as the module artifact.
    precision_sections: bool = False
    library_path: Path | None = None
    _entry: Any = field(default=None, repr=False)
    #: ``emission_concordance.ArtifactEmission``: the book and the
    #: MODULE_TEXT cell ``compile`` derives its file, command and library
    #: rows from (plan 100, 4.2).  None when the module had no book.
    emission: Any = field(default=None, repr=False, compare=False)

    @property
    def complete(self) -> bool:
        return not self.shortfalls

    def compile(
        self, directory: str | Path, *, optimization: str = "O3",
    ) -> "CFunctionArtifact":
        if not self.complete:
            raise ValueError("C artifact has emission shortfalls")
        from .work_contract import active_contract

        flags = tuple(map(str, active_contract().compiler_flags))
        if self.precision_sections:
            hostile = tuple(
                flag for flag in flags if flag in _PRECISION_HOSTILE_FLAGS
            )
            if hostile:
                raise RuntimeError(
                    "refusing to build a precision section under "
                    f"{hostile!r}: these flags override FP_CONTRACT OFF, so "
                    "every residual would come back exactly zero. Build "
                    "under a contract without fast-math."
                )
        if optimization not in {"O0", "O1", "O2", "O3", "Os", "Oz"}:
            raise ValueError(f"unsupported C optimization level {optimization!r}")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        source_path = destination / f"{self.name}.c"
        library_path = destination / f"{self.name}.dll"
        source_path.write_text(self.source, encoding="utf-8")
        command = [
            sys.executable, "-m", "ziglang", "cc", "-shared",
            f"-{optimization}",
            *flags,
            "-o", str(library_path), str(source_path),
        ]
        # The module lane's policy (``CModuleArtifact.compile``), which this
        # single-function lane did not carry: zig builds its bundled mingw-w64
        # CRT on demand into a shared cache, and back-to-back invocations
        # occasionally lose that race ("error: sub-compilation of mingw-w64
        # libmingw32.lib failed ... failed to check cache").  The house export
        # compiles some twenty small laws through here one after another, and
        # that error ended two of four builds on 2026-12-16.  The failure is
        # in the toolchain's own bookkeeping, not in the source being
        # compiled, so one retry is honest; a second failure is reported as
        # real.
        completed = None
        for _attempt in range(2):
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and library_path.is_file():
                break
            if "sub-compilation" not in (completed.stderr or ""):
                break
        if completed.returncode != 0 or not library_path.is_file():
            raise RuntimeError(
                f"C compile failed ({completed.returncode}):\n"
                + completed.stderr[-2000:]
            )
        self.library_path = library_path
        if self.emission is not None:
            self.emission.build(
                self.name, source_text=self.source, source_path=source_path,
                command=command, library_path=library_path,
            )
        return self

    def entry(self):
        if self.library_path is None:
            raise RuntimeError("C artifact was not compiled")
        if self._entry is None:
            from .native_residency import resident_library

            function = getattr(resident_library(self.library_path), self.name)
            function.restype = None
            pointer = ctypes.POINTER(ctypes.c_double)
            function.argtypes = [pointer, pointer]
            self._entry = function
        return self._entry

    def run(self, inputs: Mapping[str, float] | Sequence[float]) -> tuple[float, ...]:
        values = (
            [float(inputs[name]) for name in self.input_names]
            if isinstance(inputs, Mapping)
            else [float(value) for value in inputs]
        )
        if len(values) != len(self.input_names):
            raise ValueError("C input count does not match emitted ABI")
        input_array = (ctypes.c_double * len(values))(*values)
        output_array = (ctypes.c_double * len(self.output_names))()
        self.entry()(input_array, output_array)
        return tuple(map(float, output_array))


#: min(8, cores-1) spirit, matching deployment_native_emission; a
#: calibration verdict can override at the product seam later.
_DEFAULT_POOL_WORKERS = 7

#: Extern surface of turing_pool.c, emitted only when a deployment outline
#: actually pools. Linking the pool stays an optimization: every emitted
#: deploy keeps its serial loop as the in-text fallback.
_POOL_DECLARATIONS = (
    "typedef void (*turing_span_fn)(void *, long, long);",
    "extern int turing_pool_start(int workers);",
    "extern int turing_pool_deploy_span(turing_span_fn fn, void *context, "
    "long item_count, long chunk_size);",
    "extern void turing_pool_effect_lock(void);",
    "extern void turing_pool_effect_unlock(void);",
)


def _c_string_literal(text: str) -> str:
    """``text`` as one C string literal, byte for byte."""

    pieces = []
    for byte in text.encode("utf-8"):
        character = chr(byte)
        if character == "\\":
            pieces.append("\\\\")
        elif character == '"':
            pieces.append('\\"')
        elif character == "\n":
            pieces.append("\\n\"\n    \"")
        elif 32 <= byte < 127:
            pieces.append(character)
        else:
            pieces.append(f"\\{byte:03o}")
    return '"' + "".join(pieces) + '"'


def _gl_lane_dispatch_lines(
    lane: Any, uid: str, argument_addresses: Mapping[int, str],
    scalar_expressions: Mapping[int, str | None],
    bounds: tuple[str, str, str], exit_label: str,
) -> tuple[str, ...] | str:
    """The deploy-site block that dispatches ``lane`` on the GPU.

    Returns the C lines, or the reason the site cannot feed the lane. The
    block jumps to the loop exit when the results are in the host buffers;
    otherwise control falls through to the pool and the serial loop.
    """

    shader = lane.shader
    start, stop, step = bounds
    buffer_count = len(shader.buffer_order)
    addresses = []
    for value_id in shader.buffer_order:
        address = argument_addresses.get(int(value_id))
        if address is None:
            return f"buffer %t{value_id} has no address at the deploy site"
        addresses.append(f"(void *)({address})")
    scalar_ids = list(shader.scalar_order)
    header = 0
    if shader.baked_count is None:
        # The shader's feed starts with uint element_count, then a pad; the
        # count is the trip count this site computes, not a fed double.
        scalar_ids = scalar_ids[1:]
        header = 1
    scalars = []
    for value_id in scalar_ids:
        expression = scalar_expressions.get(int(value_id))
        if expression is None:
            return f"scalar %t{value_id} is unavailable at the deploy site"
        scalars.append(expression)
    written = set(map(int, shader.written_buffers))
    slots = header + len(scalars)
    lines = [
        "        {",
        "        long long turing_gl_total = 0;",
        f"        if ((long long)({step}) > 0) turing_gl_total = "
        f"((long long)({stop}) - (long long)({start}) + (long long)({step}) - 1) "
        f"/ (long long)({step});",
    ]
    if buffer_count:
        lines.extend((
            f"        void *turing_gl_buffers[{buffer_count}] = {{ "
            + ", ".join(addresses) + " };",
            f"        static const size_t turing_gl_bytes[{buffer_count}] = {{ "
            + ", ".join(f"{int(elements) * 8}u" for elements in lane.buffer_elements)
            + " };",
            f"        static const unsigned char turing_gl_written[{buffer_count}] = {{ "
            + ", ".join(
                "1" if int(value_id) in written else "0"
                for value_id in shader.buffer_order
            ) + " };",
        ))
    if slots:
        lines.append(
            f"        union {{ double d[{slots}]; uint32_t u[2]; }} turing_gl_feed;"
        )
        if header:
            lines.append(
                "        turing_gl_feed.u[0] = (uint32_t)turing_gl_total; "
                "turing_gl_feed.u[1] = 0u;"
            )
        lines.extend(
            f"        turing_gl_feed.d[{header + position}] = (double)({expression});"
            for position, expression in enumerate(scalars)
        )
    lines.extend((
        "        if (turing_gl_total > 0 && turing_gl_lane_dispatch("
        f"&turing_gl_lane_{uid}, {buffer_count}, "
        + ("turing_gl_buffers, turing_gl_bytes, turing_gl_written, "
           if buffer_count else "NULL, NULL, NULL, ")
        + ("&turing_gl_feed, sizeof turing_gl_feed, " if slots else "NULL, 0u, ")
        + f"(unsigned long long)turing_gl_total) == 0) goto {exit_label};",
        "        }",
    ))
    return tuple(lines)


_BINARY = {
    "Add": "+", "Sub": "-", "Mul": "*", "Div": "/",
}

_INTEGER_BINARY = {
    "And": "&", "Or": "|", "Xor": "^", "Shl": "<<",
    "AShr": ">>", "LShr": ">>",
    "BitAnd": "&", "BitOr": "|", "BitXor": "^", "Shr": ">>",
}

_LOGICAL_BINARY = {"LAnd": "&&", "LOr": "||"}

_C_MATH_INTRINSICS = {
    "pow": "pow",
    "llvm.floor.f64": "floor",
    "llvm.sqrt.f64": "sqrt",
    "llvm.fabs.f64": "fabs",
    "llvm.round.f64": "round",
    "llvm.trunc.f64": "trunc",
    "llvm.ceil.f64": "ceil",
    "exp": "exp", "log": "log", "tanh": "tanh",
    "sin": "sin", "cos": "cos", "tan": "tan",
    "asin": "asin", "acos": "acos", "atan": "atan",
    "sinh": "sinh", "cosh": "cosh",
    "asinh": "asinh", "acosh": "acosh", "atanh": "atanh",
    # ``binary_value``'s atan2 arm (repository kernel, the LLVM lane's
    # ``@atan2``): C spells the same libm call.
    "atan2": "atan2",
}
_C_MATH_INTRINSICS.update({
    (symbol.removesuffix(".f64") + ".f32" if symbol.endswith(".f64") else symbol + "f"):
    function + "f"
    for symbol, function in _C_MATH_INTRINSICS.items()
})
_C_MATH_INTRINSICS.update({
    "llvm.copysign.f32": "copysignf",
    "llvm.rint.f32": "rintf",
})


#: Python's ``%`` and ``//`` are FLOORED -- the remainder carries the
#: divisor's sign -- while C's ``%`` and ``/`` truncate toward zero. The
#: difference is invisible until an operand goes negative, and then it is
#: an out-of-bounds read rather than a wrong number: a periodic wrap like
#: ``(row - 1) % height`` returns -1 instead of height-1 and addresses a
#: whole row BEFORE the buffer. The LLVM lane already spells the floored
#: form; these are the same correction in C, kept as named helpers because
#: the fix needs each operand twice and a macro would evaluate side
#: effects twice with it.
_FLOAT_FLOORED_HELPERS = (
    "static double turing_fmod(double a, double b) {",
    "    double r = fmod(a, b);",
    "    return (r != 0.0 && ((r < 0.0) != (b < 0.0))) ? r + b : r;",
    "}",
    "static double turing_ffloordiv(double a, double b) {",
    "    return floor(a / b);",
    "}",
)
_FLOORED_HELPERS = (
    "static long long turing_imod(long long a, long long b) {",
    "    long long r = a % b;",
    "    return (r != 0 && ((r ^ b) < 0)) ? r + b : r;",
    "}",
    "static long long turing_ifloordiv(long long a, long long b) {",
    "    long long q = a / b, r = a % b;",
    "    return (r != 0 && ((r ^ b) < 0)) ? q - 1 : q;",
    "}",
    # The same floored law in the internal int128 domain (the exact join of
    # int64 and uint64): narrowing it through long long kept the low bits.
    "static __int128 turing_imod128(__int128 a, __int128 b) {",
    "    __int128 r = a % b;",
    "    return (r != 0 && ((r ^ b) < 0)) ? r + b : r;",
    "}",
    "static __int128 turing_ifloordiv128(__int128 a, __int128 b) {",
    "    __int128 q = a / b, r = a % b;",
    "    return (r != 0 && ((r ^ b) < 0)) ? q - 1 : q;",
    "}",
    *_FLOAT_FLOORED_HELPERS,
    # Python's int.bit_length: the bits of |v| (0 for 0, 64 for INT64_MIN),
    # the C spelling of the Fortran lane's turing_python_bit_length.
    "static long long turing_bit_length(long long v) {",
    "    unsigned long long m = v < 0 ? 0ULL - (unsigned long long)v",
    "                                 : (unsigned long long)v;",
    "    long long n = 0;",
    "    while (m != 0) { n += 1; m >>= 1; }",
    "    return n;",
    "}",
)
#: Owned heap arenas (``ssa_heap_allocation``): every block is
#: ``[previous block][elements...]`` linked into its owner cell, so one
#: release walks the chain and resets the owner to null.  The C spelling of
#: the LLVM lane's ``turing_heap_release``.
_HEAP_HELPERS = (
    "static void turing_heap_release(void *owner) {",
    "    void *block = *((void **)owner);",
    "    *((void **)owner) = NULL;",
    "    while (block != NULL) {",
    "        void *next = *((void **)block);",
    "        free(block);",
    "        block = next;",
    "    }",
    "}",
)
#: (integer helper, double helper) per opcode.
_FLOORED = {
    "Mod": ("turing_imod", "turing_fmod"),
    "FloorDiv": ("turing_ifloordiv", "turing_ffloordiv"),
}
#: The int128 integer helper per opcode.
_FLOORED_INT128 = {
    "Mod": "turing_imod128",
    "FloorDiv": "turing_ifloordiv128",
}


#: Python ``int`` operations spelled by ``_python_int_statement`` when
#: ``python_int_overflow_checked`` holds, with their operand counts.
_PYTHON_INT_OPERATIONS = {
    "Shl": 2, "Shr": 2, "FloorDiv": 2, "Mod": 2, "Abs": 1, "abs": 1, "Neg": 1,
}
_C_INT64_MIN = "(-9223372036854775807LL - 1)"


def _python_int_overflow_checked(instruction) -> bool:
    from .ssa_llvm_backend import python_int_overflow_checked

    return python_int_overflow_checked(instruction)


def _python_int_spelled(op: str, instruction) -> bool:
    """Whether ``_python_int_statement`` spells this op (its LLVM rule).

    ``<< >> // %`` keep Python's semantics proven or not; ``abs`` and unary
    ``-`` only need it while no interval proves the result inside int64.
    """

    from .ssa_llvm_backend import python_int_operation

    if op in {"Abs", "abs", "Neg"}:
        return _python_int_overflow_checked(instruction)
    return python_int_operation(instruction)


def _python_int_true_division(instruction) -> bool:
    from .ssa_llvm_backend import python_int_true_division

    return python_int_true_division(instruction)


def _python_int_true_division_statement(args, target: str) -> str:
    """C for Python's ``int / int`` (the LLVM lane's
    ``python_int_true_division_lines``): one IEEE division of operands that
    are exactly float64, else ``INT_ZERO_DIVISION`` or
    ``INT_TRUE_DIVISION_INEXACT``."""

    from .native_faults import INT_TRUE_DIVISION_INEXACT, INT_ZERO_DIVISION

    left, right = (f"((int64_t)({argument}))" for argument in args)

    def exact(value: str) -> str:
        return (
            f"((double){value} < 9223372036854775808.0 "
            f"&& (int64_t)(double){value} == {value})"
        )

    return (
        f"double {target} = ((double){left} / (double){right}); "
        f"if ({right} == 0) turing_validation_error({INT_ZERO_DIVISION}u); "
        f"else if (!({exact(left)} && {exact(right)})) "
        f"turing_validation_error({INT_TRUE_DIVISION_INEXACT}u);"
    )


#: The C spellings ``_python_int_statement`` computes Python ``int`` in:
#: (signed type, unsigned type, bits, minimum literal, floored helpers).
_PYTHON_INT_C_WIDTHS = {
    "int64_t": (
        "int64_t", "uint64_t", 64, _C_INT64_MIN,
        ("turing_ifloordiv", "turing_imod"),
    ),
    # Arithmetic over an operand proven past int64 (an int128 result).
    "__int128": (
        "__int128", "__uint128_t", 128,
        "((__int128)(((__uint128_t)1) << 127))",
        ("turing_ifloordiv128", "turing_imod128"),
    ),
}


def _python_int_statement(
    op: str, args, target: str, kind: str = "int64_t",
) -> str:
    """C for Python's ``<< >> // %``, ``abs`` and unary ``-`` on an int.

    The LLVM lane's ``_python_int_lines``: Python's value or a named fault
    (``NEGATIVE_SHIFT_COUNT``, ``INT_ZERO_DIVISION``, ``INT_OVERFLOW``),
    computed on a safe operand so no C operation is undefined.  The
    statement opens ``<kind> <target> = <value>;`` so a loop's later
    definition can assign the incumbent local instead.  ``kind`` is
    ``int64_t``, or ``__int128`` for arithmetic over an operand proven past
    int64.
    """

    from .native_faults import INT_ZERO_DIVISION, NEGATIVE_SHIFT_COUNT

    def fault(code: int) -> str:
        return f"turing_validation_error({int(code)}u);"

    signed, unsigned, bits, minimum, (floordiv, modulo) = (
        _PYTHON_INT_C_WIDTHS[kind]
    )
    overflow = fault(_INT_OVERFLOW_CODE)
    if op == "Neg":
        (value,) = args
        return (
            f"{signed} {target} = 0; if (__builtin_sub_overflow("
            f"({signed})0, ({signed})({value}), &{target})) {overflow}"
        )
    if op in {"Abs", "abs"}:
        (value,) = args
        return (
            f"{signed} {target} = (({value}) < 0 ? ({signed})(0 - "
            f"({unsigned})({value})) : ({value})); "
            f"if (({value}) == {minimum}) {overflow}"
        )
    left, right = (f"(({signed})({argument}))" for argument in args)
    if op in {"Shl", "Shr"}:
        inrange = f"({right} >= 0 && {right} < {bits})"
        negative = f"if ({right} < 0) {fault(NEGATIVE_SHIFT_COUNT)}"
        if op == "Shr":
            # Python ``>>`` floors: arithmetic, and 0 / -1 past the width.
            return (
                f"{signed} {target} = ({left} >> ({inrange} ? {right} : "
                f"{bits - 1})); {negative}"
            )
        return (
            f"{signed} {target} = ({signed})(({unsigned}){left} << "
            f"({inrange} ? {right} : 0)); {negative} "
            f"else if ({right} < {bits} ? (({target} >> {right}) != {left}) "
            f": ({left} != 0)) {overflow}"
        )
    wide = f"({left} == {minimum} && {right} == -1)"
    helper = floordiv if op == "FloorDiv" else modulo
    statement = (
        f"{signed} {target} = {helper}({left}, "
        f"({right} == 0 || {wide}) ? 1 : {right}); "
        f"if ({right} == 0) {fault(INT_ZERO_DIVISION)}"
    )
    if op == "FloorDiv":
        # MIN // -1 == -MIN; MIN % -1 == 0 is the safe divisor's.
        statement += f" else if {wide} {overflow}"
    return statement


def _division_safety_statement(instruction, args, target, book):
    """Materialize division's SSA failure/success arms before evaluating it."""
    op = str(instruction.op)
    kind = _scalar_c_type(instruction.res.dtype)
    left, right = args
    success = target + "_success"
    if _python_int_true_division(instruction):
        compute = _python_int_true_division_statement(args, success)
    elif (_python_int_work_kind(instruction) is not None
          and _python_int_spelled(op, instruction)):
        work = _python_int_work_kind(instruction)
        compute = _python_int_statement(op, args, success if work == kind else success + "_wide", work)
        if work != kind:
            compute = _python_int_narrowed_statement(instruction, compute, success)
    elif op == "Div":
        compute = f"{kind} {success} = ({kind})({left}) / ({kind})({right});"
    elif all(_is_unsigned_dtype(a.dtype) for a in instruction.args):
        symbol = "/" if op == "FloorDiv" else "%"
        compute = f"{kind} {success} = ({left}) {symbol} ({right});"
    else:
        integral = all(_is_integer_dtype(a.dtype) for a in instruction.args)
        helper = (_floored_integer_helper(op, instruction.args) if integral else _FLOORED[op][1])
        compute = f"{kind} {success} = {helper}({left}, {right});"
    zero = next(arm for arm in instruction.failure_arms_for(book) if arm.condition == 'divisor_zero')
    return (f"{kind} {target} = 0; if (({right}) == 0) {{ "
            f"turing_validation_error({zero.code}u); }} else {{ "
            f"{compute} {target} = {success}; }}")


def _python_int_work_kind(instruction) -> str | None:
    """The C type a Python ``int`` op computes in, else ``None``.

    The operands' common width (the SSA converts them to one), never
    narrower than the result: an int64 result of int128 operands
    (``(d * 1000003 + b) % m``) computes in ``__int128`` and is narrowed
    checked (``_python_int_narrowed_statement``), never through an int64
    spelling that would truncate its operands.
    """

    from .ssa_llvm_backend import _PYTHON_INT_WIDTH_BOUNDS

    result = str(instruction.res.dtype)
    operands = {str(value.dtype) for value in instruction.args}
    if (
        result not in _PYTHON_INT_WIDTH_BOUNDS
        or len(operands) != 1
        or not operands <= set(_PYTHON_INT_WIDTH_BOUNDS)
        or any(tuple(value.shape or ()) for value in instruction.args)
    ):
        return None
    (operand,) = operands
    bits = {"int64": 64, "int128": 128}
    if bits[operand] < bits[result]:
        return None
    return _scalar_c_type(operand)


def _python_int_narrowed_statement(instruction, wide: str, target: str) -> str:
    """``wide`` (declaring ``<target>_wide``), then its checked narrowing.

    The LLVM lane's ``python_int_narrowing_lines``: unless an interval
    proves the result inside its declared width, a value outside it reports
    ``INT_OVERFLOW``.  The statement opens ``<kind> <target> = 0;`` so a
    loop's later definition can assign the incumbent local instead.
    """

    from .ssa_llvm_backend import (
        _PYTHON_INT_WIDTH_BOUNDS, python_int_proven_within,
    )

    kind = _scalar_c_type(instruction.res.dtype)
    low, high = _PYTHON_INT_WIDTH_BOUNDS[str(instruction.res.dtype)]
    check = (
        "" if python_int_proven_within(instruction, (low, high))
        else f"if ({target}_wide < ({kind})({low + 1}LL - 1) || "
        f"{target}_wide > ({kind})({high}LL)) "
        f"turing_validation_error({_INT_OVERFLOW_CODE}u); else "
    )
    return (
        f"{kind} {target} = 0; {{ {wide} {check}"
        f"{target} = ({kind})({target}_wide); }}"
    )


def _floored_integer_helper(op: str, operands) -> str:
    """The floored integer helper whose domain holds every operand."""

    if any(str(value.dtype or "").casefold() == "int128" for value in operands):
        return _FLOORED_INT128[op]
    return _FLOORED[op][0]

#: C is the one destination where both halves of the precision-section API
#: have a STANDARD answer rather than a compiler-specific one.
#:
#: `fma` is C99 <math.h> and the standard specifies it as a single rounding
#: of ``x * y + z``, so the obligation is met by the language rather than by
#: a flag that a different toolchain might spell differently or ignore.
#: There is deliberately no fallback: a target whose libm lacks `fma` must
#: shortfall, because substituting ``x * y + z`` computes a residual that is
#: identically zero -- a plausible number, silently wrong, which is worse
#: than refusing to emit.
_TERNARY = {"fma": "fma"}
#: Two-operand <math.h> functions an SSA opcode names exactly, keyed
#: casefolded.  ``math.copysign`` is C99 ``copysign``: the IEEE sign-bit
#: operation, so a -0.0 second operand gives the negative result, as Python.
_BINARY_MATH = {"copysign": "copysign"}
_UNARY = {
    "Abs": "fabs", "Sqrt": "sqrt", "Neg": None,
    "Tanh": "tanh",
    # Range reduction is floor and nothing else, so a lane without it
    # cannot compile a transcendental outside its core's own interval.
    # C99 has all three in <math.h>.
    "Floor": "floor", "Ceil": "ceil", "Round": "nearbyint",
    "Trunc": "trunc", "Exp": "exp", "Log": "log", "Sin": "sin",
    "Cos": "cos", "Tan": "tan", "Asin": "asin", "Acos": "acos",
    "Atan": "atan", "Sinh": "sinh", "Cosh": "cosh",
    "Asinh": "asinh", "Acosh": "acosh", "Atanh": "atanh",
}
_UNARY_FOLDED = {
    key.casefold(): value for key, value in _UNARY.items()
    if value is not None
}
#: The folded unaries whose value is integral, so an integer result type
#: holds it exactly (``round`` is ``nearbyint``: ties to even, as Python's).
_INTEGER_VALUED_UNARY = frozenset({"floor", "ceil", "round", "trunc"})
_UNARY_PREDICATES = {
    "isfinite": "isfinite",
    "isinf": "isinf",
    "isnan": "isnan",
}


#: Operator spellings differ in case between the source vocabularies and the
#: repository SSA ("sin" vs "Sin"), so every table here is consulted through a
#: casefolded key. A capability that exists but is spelled differently is
#: indistinguishable from a missing one, which is how the Fortran lane's trig
#: sat unreachable.
_TRANSCENDENTAL = {"sin", "cos"}


def _table_sin_c(argument: str, shift: float, table: str, intervals: int,
                 lower: float, upper: float, periodic: bool) -> str:
    """sin(argument + shift) by interpolating the shared baked table."""

    shifted = argument if shift == 0.0 else f"({argument} + {shift.hex()})"
    span = upper - lower
    placed = (
        f"({shifted} - {span.hex()} * floor(({shifted} - {lower.hex()})"
        f" * {(1.0 / span).hex()}))"
        if periodic else shifted
    )
    scaled = f"(({placed} - {lower.hex()}) * {(intervals / span).hex()})"
    return (
        "({ double _t = " + scaled + "; "
        f"if (_t < 0.0) _t = 0.0; if (_t > {float(intervals).hex()}) "
        f"_t = {float(intervals).hex()}; "
        "long _i = (long)_t; "
        f"if (_i >= {intervals}) _i = {intervals - 1}; "
        "double _f = _t - (double)_i; "
        f"{table}[_i] + _f * ({table}[_i + 1] - {table}[_i]); }})"
    )


def _series_sin_c(argument: str, shift: float) -> str:
    """sin(argument + shift) as arithmetic, from the shared series."""

    from .bounded_constants import sin_series_terms

    coefficients, pi, _bound = sin_series_terms()
    shifted = argument if shift == 0.0 else f"({argument} + {shift.hex()})"
    reduced = (
        f"({shifted} - {pi.hex()} * nearbyint({shifted} * {(1.0/pi).hex()}))"
    )
    horner = coefficients[0].hex()
    for coefficient in coefficients[1:]:
        horner = f"({horner} * _r2 + {coefficient.hex()})"
    return (
        "({ double _r = " + reduced + "; double _r2 = _r * _r; "
        "double _s = " + horner + " * _r; "
        "(((long long)nearbyint(" + shifted + " * " + (1.0/pi).hex()
        + ")) & 1) ? -_s : _s; })"
    )


def emit_ssa_function_to_c(
    module: IRModule, function_name: str, *, entry_name: str | None = None,
    trig_solver: str = "lut",
) -> CFunctionArtifact:
    from .ssa_object_operations import validate_object_operations
    validate_object_operations(module, function_name)
    from .runtime_abi import refuse_host_callbacks
    refuse_host_callbacks(module, function_name, "C")
    from .ir_identities import precision_backend_shortfalls
    from .identity_concordance import CorrelationTable
    findings = CorrelationTable._native_interface_findings(module)
    if findings:
        raise ValueError(f"native interface emission refused: {findings[:3]}")
    from .work_contract import active_contract

    function: Function = module.functions[function_name]
    if function.metadata.get("native_interface"):
        raise ValueError("native interfaces use emit_ssa_module_to_c, not the scalar C function ABI")
    name = str(entry_name or function_name)
    inexact_spellings = active_contract().inexact_identities
    # The capability table says C meets both precision obligations; this
    # call is what keeps that claim checked rather than assumed, exactly as
    # the LLVM emitters do, and it fires before any emission happens.
    precision_refusals = tuple(
        CEmissionShortfall(
            "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]),
        )
        for item in precision_backend_shortfalls(
            module, "c", (function_name,)
        )
    )
    if set(function.blocks) != {"entry"}:
        return CFunctionArtifact(
            name, "", (), (),
            (CEmissionShortfall("control", "direct scalar C requires one entry block"),),
        )
    input_names = tuple(function.metadata.get("argument_names", ()))
    if len(input_names) != len(function.args):
        input_names = tuple(f"arg{index}" for index in range(len(function.args)))
    output_names = tuple(function.metadata.get("output_names", ()))
    expressions = {int(value.id): f"in[{index}]" for index, value in enumerate(function.args)}
    constants: dict[int, float] = {}
    lines: list[str] = []
    outputs: tuple[int, ...] = ()
    shortfalls: list[CEmissionShortfall] = list(precision_refusals)
    emitted_tables: dict[str, str] = {}
    uses_floored_helpers = False
    precision_present = any(
        instruction.attributes.get("precision_section")
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    # Plan 100, 4.3: every unit of text below is posted beside the line
    # that holds it, on the module's attached book (never the ambient one).
    from .concordance_declarations import (
        EMISSION_C, ArtifactPart, Backend, FUNCTION_TEXT_PENDING, UnitKind,
    )
    from .emission_concordance import (
        ArtifactEmission, emission_book, emission_recorder, post_artifact_part,
    )

    book = emission_book(module, "emit_ssa_function_to_c")
    header = f"TURING_EXPORT void {name}(const double *in, double *out) {{"
    recorder = emission_recorder(
        book, function, Backend.C_SCALAR, stage=EMISSION_C, symbol=name,
    )
    recorder.header(header, args=function.args, spelling=name)

    def expression(value_id: int) -> str | None:
        value = expressions.get(int(value_id))
        if value is None:
            shortfalls.append(CEmissionShortfall("operand", f"%t{value_id} is unavailable"))
        return value

    for instruction in function.blocks["entry"].instrs:
        # Ingested scalar SSA arrives with graph-native spellings
        # (``maximum``/``minimum``); the scalar dispatch below reads them
        # through the one table every SSA reader shares, as
        # ``ssa_reference_evaluator._operation_name`` does.
        op = str(instruction.op)
        op = TENSOR_OPERATION_SCALAR_SPELLING.get(op.casefold(), op)
        if op == "Const" and instruction.res is not None:
            value = float(instruction.attributes.get("constant", instruction.attributes.get("value")))
            constants[int(instruction.res.id)] = value
            expressions[int(instruction.res.id)] = value.hex()
            recorder.unit(
                UnitKind.LITERAL, expressions[int(instruction.res.id)],
                result=instruction.res, args=instruction.args,
                instruction=instruction,
            )
            continue
        if op == "Ret":
            outputs = tuple(int(value.id) for value in instruction.args)
            continue
        if op == "Pi" and instruction.res is not None:
            # One home for the constant across every lane: the same
            # materialisation, and the same declared error bound, the LLVM
            # backend uses. A local 3.14159... literal here would be a second
            # definition that could drift from it.
            from .bounded_constants import materialize_pi

            materialization = materialize_pi(
                instruction.attributes.get("constant_solver") or "literal",
                instruction.attributes.get("requested_epsilon"),
            )
            if materialization.value is None:
                shortfalls.append(CEmissionShortfall(
                    op, "pi materialisation was rejected",
                ))
                continue
            constants[int(instruction.res.id)] = float(materialization.value)
            expressions[int(instruction.res.id)] = float(
                materialization.value
            ).hex()
            recorder.unit(
                UnitKind.LITERAL, expressions[int(instruction.res.id)],
                result=instruction.res, args=instruction.args,
                instruction=instruction,
            )
            continue
        if instruction.res is None:
            shortfalls.append(CEmissionShortfall(op, "instruction has no result"))
            continue
        args = [expression(value.id) for value in instruction.args]
        if any(value is None for value in args):
            continue
        result_id = int(instruction.res.id)
        rendered = None
        if op in {"Cast", "CastLike", "cast_like"} and len(args) >= 1:
            target = str(
                instruction.attributes.get("target_dtype")
                or _settled_dtype(
                    instruction.res.dtype, instruction.res.id,
                    "Cast target_dtype attribute or result dtype")
            ).casefold()
            if target in {"bool", "i1"}:
                rendered = f"(({args[0]}) != 0.0)"
            elif target in {"int", "int32", "i32"}:
                rendered = f"((double)((int)({args[0]})))"
            elif target in {"int64", "i64", "long"}:
                rendered = f"((double)((long long)({args[0]})))"
            else:
                rendered = args[0]
        elif op.casefold() in _TERNARY and len(args) == 3:
            rendered = (
                f"{_TERNARY[op.casefold()]}"
                f"({args[0]}, {args[1]}, {args[2]})"
            )
        elif op in _BINARY and len(args) == 2:
            rendered = f"({args[0]} {_BINARY[op]} {args[1]})"
        elif op in _C_COMPARISONS and len(args) == 2:
            rendered = f"({args[0]} {_C_COMPARISONS[op]} {args[1]})"
        elif op in _LOGICAL_BINARY and len(args) >= 2:
            rendered = "(" + f" {_LOGICAL_BINARY[op]} ".join(args) + ")"
        elif op == "LNot" and len(args) == 1:
            rendered = f"(!({args[0]}))"
        elif op == "Select" and len(args) == 3:
            rendered = f"(({args[0]}) ? ({args[1]}) : ({args[2]}))"
        elif op.casefold() in _BINARY_MATH and len(args) == 2:
            rendered = f"{_BINARY_MATH[op.casefold()]}({args[0]}, {args[1]})"
        elif op in _FLOORED and len(args) == 2:
            uses_floored_helpers = True
            # This lane is all-double, so only the floating spelling can
            # apply; the floored correction is the same one either way.
            rendered = f"{_FLOORED[op][1]}({args[0]}, {args[1]})"
        elif op in {"Max", "Min"} and len(args) == 2:
            rule = max_step_rule(instruction)
            rendered = (
                c_step(rule, op == "Max", args[0], args[1]) if rule
                else f"f{op.lower()}({args[0]}, {args[1]})"
            )
        elif op == "Neg" and len(args) == 1:
            rendered = f"(-{args[0]})"
        elif (
            op in {"Call", "call"}
            and len(args) == 1
            and str(instruction.attributes.get("callee") or "") in {
                "acos", "acosh", "asin", "asinh", "atan", "atanh",
                "cos", "cosh", "exp", "log", "sin", "sinh", "sqrt",
                "tan", "tanh",
            }
        ):
            rendered = (
                f"{instruction.attributes['callee']}({args[0]})"
            )
        elif op.casefold() in _TRANSCENDENTAL and len(args) == 1:
            from .bounded_constants import materialize_pi

            if str(trig_solver) not in {"lut", "continuous"}:
                shortfalls.append(CEmissionShortfall(
                    op, f"unknown trig solver {trig_solver!r}; expected 'lut' or 'continuous'",
                ))
                continue
            shift = (
                0.0 if op.casefold() == "sin"
                else float(materialize_pi("literal").value) * 0.5
            )
            if str(trig_solver) == "lut":
                from .fused_program_wasm_backend import lut_for

                values, _achieved, lower, upper, periodic = lut_for("sin")
                table_name = f"_turing_sin_table"
                if table_name not in emitted_tables:
                    emitted_tables[table_name] = (
                        "    static const double "
                        + table_name
                        + f"[{len(values)}] = {{"
                        + ", ".join(value.hex() for value in values)
                        + "};"
                    )
                    recorder.unit(
                        UnitKind.TABLE, emitted_tables[table_name],
                        spelling=table_name,
                    )
                rendered = _table_sin_c(
                    args[0], shift, table_name, len(values) - 1,
                    lower, upper, periodic,
                )
            else:
                rendered = _series_sin_c(args[0], shift)
        elif op.casefold() in _UNARY_FOLDED and len(args) == 1:
            rendered = f"{_UNARY_FOLDED[op.casefold()]}({args[0]})"
        elif op.casefold() in _UNARY_PREDICATES and len(args) == 1:
            rendered = f"{_UNARY_PREDICATES[op.casefold()]}({args[0]})"
        elif op == "Pow" and len(args) == 2:
            exponent = constants.get(int(instruction.args[1].id))
            # Exact spellings only; the sqrt-family reductions change bits and
            # belong to ir_identities under the work contract, not to a
            # private table here. pow() is the faithful fallback.
            spellings = {
                2.0: f"({args[0]} * {args[0]})",
                -1.0: f"(1.0 / {args[0]})",
            }
            if inexact_spellings:
                spellings[-2.0] = f"(1.0 / ({args[0]} * {args[0]}))"
                spellings[0.5] = f"sqrt({args[0]})"
            rendered = spellings.get(exponent, f"pow({args[0]}, {args[1]})")
        if rendered is None:
            shortfalls.append(CEmissionShortfall(op, "no direct scalar C spelling"))
            continue
        expressions[result_id] = f"t{result_id}"
        lines.append(f"    const double t{result_id} = {rendered};")
        recorder.unit(
            UnitKind.STATEMENT, lines[-1], result=instruction.res,
            args=instruction.args, spelling=f"t{result_id}",
            instruction=instruction,
        )

    if not output_names:
        output_names = tuple(f"output{index}" for index in range(len(outputs)))
    if len(output_names) != len(outputs):
        shortfalls.append(CEmissionShortfall("Ret", "output names do not match return arity"))
    stores = []
    for index, value_id in enumerate(outputs):
        value = expression(value_id)
        if value is not None:
            stores.append(f"    out[{index}] = {value};")
            recorder.unit(
                UnitKind.OUTPUT_STORE, stores[-1], args=(value_id,),
                spelling=f"out[{index}]",
            )
    recorder.unit(UnitKind.RETURN, "}")
    recorder.finish("\n".join((
        header, *emitted_tables.values(), *lines, *stores, "}",
    )))
    source = "\n".join((
        "#include <math.h>",
        "#include <limits.h>",
        "#include <stddef.h>",
        # SECTION_ISOLATION, in the language's own words rather than a
        # toolchain's. C already evaluates an expression as written -- it
        # grants no licence to reassociate -- so contraction is the only
        # rewrite the standard permits behind the author's back, and this
        # withdraws it. Every fused multiply-add still present is then one
        # this compiler emitted on purpose.
        #
        # Two caveats worth keeping visible. GCC does not implement this
        # pragma and wants -ffp-contract=off instead; clang, which is what
        # `zig cc` is, honours it. And -ffast-math overrides everything
        # here, so a precision section must never be built under it.
        "#pragma STDC FP_CONTRACT OFF",
        "#ifndef TURING_EXPORT",
        "#if defined(_WIN32)",
        "#define TURING_EXPORT __declspec(dllexport)",
        "#else",
        "#define TURING_EXPORT __attribute__((visibility(\"default\")))",
        "#endif",
        "#endif",
        *(_FLOAT_FLOORED_HELPERS if uses_floored_helpers else ()),
        header,
        *emitted_tables.values(),
        *lines,
        *stores,
        "}",
        "",
    ))
    publications = function_output_publications(function)
    module_text = post_artifact_part(
        book, name, Backend.C_SCALAR, ArtifactPart.MODULE_TEXT, data=source,
        sources=(recorder.finished,), reason=FUNCTION_TEXT_PENDING,
        stage=EMISSION_C, module=module, what="emit_ssa_function_to_c",
    )
    return CFunctionArtifact(
        name,
        source,
        input_names,
        output_names,
        tuple(shortfalls),
        publications,
        publication_surface_plan(publications, target="c"),
        precision_sections=precision_present,
        emission=(
            None if book is None
            else ArtifactEmission(book, Backend.C_SCALAR, module_text)
        ),
    )


# ---------------------------------------------------------------------------
# Repository-call module emission: the batched lane.
#
# The scalar artifact above is one straight-line block behind a
# ``(const double *in, double *out)`` ABI. The kernels the precision
# benchmark builds are not that shape: a five-block counted loop calling a
# planned region once per element, with arrays addressed through
# GetElementPtr/Load/Store. This emitter takes that shape directly and
# presents the SAME public ABI the LLVM lane's artifacts use --
# ``void entry(void **buffers, long long *extents)`` with ``buffer_order``
# naming which SSA value each slot carries -- so a harness drives either
# lane with the same feed dictionary and reads outputs the same way.
# ---------------------------------------------------------------------------


#: Flags that would silently defeat `#pragma STDC FP_CONTRACT OFF` and the
#: written association order. A precision artifact refuses to build under
#: them rather than returning residuals that are identically zero -- the
#: failure would be a plausible number, which is worse than an error.
_PRECISION_HOSTILE_FLAGS = (
    "-ffast-math", "-Ofast", "-funsafe-math-optimizations",
    "-fassociative-math", "-ffp-contract=fast", "-ffp-contract=on",
)


def _settled_dtype(dtype, value_id, record):
    """Return a dtype the pipeline settled, or refuse by name."""

    if dtype is None or str(dtype) == "":
        raise ValueError(
            f"backend: value {value_id} has no settled dtype; missing "
            f"record: {record}"
        )
    return dtype


def _blocks_in_definition_order(function) -> list[str]:
    """Block names in reverse post-order from the entry block.

    C binds an SSA result to its local when the defining statement is
    emitted, so a block must be emitted after every block that dominates it.
    The block dict is insertion ordered, and a lowering may append a block
    (for example a sequence-index in-range arm) after the loop latch it
    branches to; emitting in dict order then reaches the latch before the
    definition it consumes.  Labels and ``goto`` make the textual order free,
    so emit in reverse post-order (every dominator precedes the blocks it
    dominates), the order the SSA's dominance already guarantees.  Blocks
    unreachable from the entry keep their dict order at the end.
    """

    names = list(function.blocks)
    if not names:
        return names
    start = "entry" if "entry" in function.blocks else names[0]

    def successors(name: str) -> list[str]:
        block = function.blocks[name]
        targets: list[str] = []
        for instruction in block.instrs:
            attributes = instruction.attributes or {}
            for key in ("target", "true_target", "false_target"):
                target = attributes.get(key)
                if target is not None and str(target) in function.blocks:
                    targets.append(str(target))
        return targets

    visited: set[str] = {start}
    post: list[str] = []
    stack: list[tuple[str, iter]] = [(start, iter(successors(start)))]
    while stack:
        name, pending = stack[-1]
        for successor in pending:
            if successor not in visited:
                visited.add(successor)
                stack.append((successor, iter(successors(successor))))
                break
        else:
            stack.pop()
            post.append(name)
    ordered = post[::-1]
    ordered.extend(name for name in names if name not in visited)
    return ordered


def _scalar_c_type(dtype) -> str:
    name = str(_settled_dtype(dtype, "?", "dtype passed to C type lookup")).casefold()
    if name == "ptr":
        return "double *"
    if name == "none":
        # Conceptual None's existing inert scalar carrier; not a numeric dtype.
        return "double"
    layout = dtype_layout(name)
    # A float32 scalar's register is the work contract's
    # ``float32_scalar_register``: ``float32`` (the default) computes it as
    # float; ``float64`` keeps the earlier double register.  A float16
    # scalar uses the lane's double register (as the LLVM lane does).  Span
    # storage stays float / _Float16 under both.
    if layout.name == "float16":
        return "double"
    if layout.name == "float32":
        from .work_contract import active_contract

        if active_contract().float32_scalar_register == "float64":
            return "double"
    return layout.c_storage_type


def _unsigned_c_type(dtype) -> str:
    layout = dtype_layout(str(dtype or "int64").casefold())
    if layout.kind not in {"int", "uint", "bool"}:
        raise ValueError(f"unsigned integer spelling requires an integer dtype: {dtype!r}")
    return dtype_layout(f"uint{8 * layout.byte_size}").c_storage_type


def _is_integer_dtype(dtype) -> bool:
    layout = resolve_dtype(str(_settled_dtype(dtype, "?", "dtype passed to C type lookup")).casefold())
    return layout is not None and layout.kind in {"int", "uint", "bool"}


def _is_unsigned_dtype(dtype) -> bool:
    layout = resolve_dtype(str(_settled_dtype(dtype, "?", "dtype passed to C type lookup")).casefold())
    return layout is not None and layout.kind == "uint"


def supported_scalar_operations() -> frozenset[str]:
    """Repository scalar opcodes the whole-module C lane spells directly."""

    return frozenset(
        set(_BINARY)
        | set(_INTEGER_BINARY)
        | set(_LOGICAL_BINARY)
        | set(_FLOORED)
        | set(_UNARY)
        | set(_C_COMPARISONS)
        | set(_TERNARY)
        | {"Copysign"}
        | {
            "Cast", "CastLike", "cast_like", "Select", "Not", "LNot",
            "SExt", "ZExt", "Trunc", "UiToFp", "SiToFp", "FpToSi", "BitCast",
            "SIToFP", "FPToSI", "FpToUi", "ULt", "ULe", "UGt", "UGe", "Invert", "Max",
            "Min", "Pow", "Exp", "Log", "Sin", "Cos",
        }
    )


def supported_tensor_operations() -> frozenset[str]:
    """Tensor operations available through the shared repository SSA basis."""

    from .ssa_llvm_backend import supported_tensor_operations as llvm_tensor_ops

    # Both native lanes consume the same lowered repository helper closure.
    # Keeping this derived from that shared basis prevents target selection
    # from accidentally auditing the older AbstractTensor C runtime instead.
    return llvm_tensor_ops()


def integer_narrowing_c_check(*arguments):
    from .ssa_llvm_backend import integer_narrowing_c_check as check

    return check(*arguments)


def _contract_integer_narrowing(instruction) -> bool:
    from .ssa_llvm_backend import contract_integer_narrowing

    return contract_integer_narrowing(instruction)


def _c_storage_dtype(c_type: str) -> str | None:
    """The integer dtype a C storage type spells (``uint8_t`` is uint8)."""

    from ..transmogrifier.dtype_layout import DTYPES

    for layout in DTYPES.values():
        if layout.kind in {"int", "uint"} and layout.c_storage_type == c_type:
            return layout.name
    return None


def _buffer_c_type(dtype) -> str:
    """The type a buffer SLOT holds, as opposed to arithmetic width.

    Feeds supply count buffers as int32, so the pointer type must match the
    memory, and the value widens on load rather than on the way in.
    """

    name = str(_settled_dtype(dtype, "?", "dtype passed to C type lookup")).casefold()
    if name == "ptrptr_float64":
        return "double *"
    if name == "none":
        return "double"
    return dtype_layout(name).c_storage_type


def _value_buffer_c_type(value) -> str:
    """Return the declared C element type of one physical SSA buffer.

    ``SSAValue.dtype`` is the value's semantic dtype.  Tensor lowering may
    deliberately use a different storage dtype (for example, boolean masks
    carried through the repository's double-backed tensor helper ABI).  That
    distinction is already recorded by the lowering in ``physical_dtype``;
    buffer declarations must not silently throw it away.  Scalar declarations
    continue to use ``_scalar_c_type`` and therefore remain integer controls.
    """

    from .ssa_llvm_backend import _declared_span_rank

    accounting = dict(getattr(value, "accounting", None) or {})
    held = _buffer_c_type(accounting.get("physical_dtype", value.dtype))
    # float32 is a SPAN storage class (as in the LLVM lane's _value_llvm_type);
    # a float32 scalar keeps the lane's double width.
    if held == "float" and not (
        tuple(getattr(value, "shape", ()) or ()) or _declared_span_rank(value) > 0
    ):
        return "double"
    return held


def _pointer_value_depth(value) -> int:
    """Return pointer depth carried by the SSA value itself.

    This is deliberately separate from whether the value must be passed by
    address. A float64 tensor and a mutable float64 scalar both have pointer
    depth zero even though their C ABI parameters are pointers. Conversely,
    LLVM ``ptr`` and repository ``ptrptr_float64`` values carry one and two
    pointer levels as values. Conflating those facts turns a loaded pointer
    into the address of the local variable that holds it.
    """

    name = str(getattr(value, "dtype", None) or "").casefold()
    if name == "ptrptr_float64":
        return 2
    if name == "ptr":
        return 1
    return 0


def _publication_element_count(source_value, source_address: str) -> int:
    """Count the physical value published by one Ret operand.

    A local spelled ``&tN`` is one scalar even if a stale call-site view shape
    has been attached to the same SSA identity.
    """

    if source_address == f"&t{int(source_value.id)}":
        return 1
    shape = tuple(source_value.shape or ())
    return math.prod(map(int, shape)) if shape else 1


def _publication_source_value(output, output_index: int, returned_values):
    """Correlate a native output with its exact Ret value when available.

    Ret may include in/out formals that aggregate analysis intentionally omits
    from the separate output-parameter list. Pure positional pairing would
    then shift every later record field by one. Exact SSA identity wins;
    position remains the fallback for renamed loop-carried publications.
    """

    exact = next((
        value for value in returned_values
        if int(value.id) == int(output.id)
    ), None)
    if exact is not None:
        return exact
    return (
        returned_values[output_index]
        if output_index < len(returned_values)
        else output
    )


def _flatten_numeric_aggregate(value) -> tuple[bool | int | float, ...]:
    """Flatten one repository aggregate constant in row-major order.

    Text members are not host strings by the time they enter native SSA.
    They inhabit the same deterministic token namespace as scalar keyed
    values, so aggregate keys must use that encoding as well.
    """

    if isinstance(value, (list, tuple)):
        return tuple(
            scalar
            for member in value
            for scalar in _flatten_numeric_aggregate(member)
        )
    if isinstance(value, (bool, int, float)):
        return (value,)
    if isinstance(value, (str, bytes)):
        return (string_token(value),)
    raise TypeError(
        "C aggregate constants require bool/int/float/text elements; "
        f"received {type(value).__name__}"
    )


def _aggregate_contains_text(value) -> bool:
    if isinstance(value, (str, bytes)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_aggregate_contains_text(member) for member in value)
    return False


def _c_numeric_literal(value: bool | int | float, c_type: str) -> str:
    integer = (dtype_layout("int64") if c_type == "long long"
               else dtype_layout(c_lane_dtype_for_storage(c_type)))
    if integer.kind in {"int", "uint", "bool"}:
        numeric = int(value)
        if integer.byte_size == 16:
            # C has no 128-bit literal suffix. Build the exact internal
            # value from two uint64 limbs before converting its signedness.
            width = 8 * integer.byte_size
            lower = 0 if integer.kind == "uint" else -(1 << (width - 1))
            upper = (1 << width) - 1 if integer.kind == "uint" else (1 << (width - 1)) - 1
            if not lower <= numeric <= upper:
                raise ValueError(f"constant {numeric} is outside {integer.name}")
            magnitude = numeric if numeric >= 0 else -numeric - 1
            unsigned = _unsigned_c_type(integer.name)
            limbs = (
                f"((({unsigned}){magnitude >> 64}ULL << 64) | "
                f"({unsigned}){magnitude & ((1 << 64) - 1)}ULL)"
            )
            return (f"(({c_type})({limbs}))" if numeric >= 0 else
                    f"(-(({c_type})({limbs})) - 1)")
        if integer.kind == "uint":
            return f"{numeric}ULL"
        if numeric == -(1 << 63):
            return "(-9223372036854775807LL - 1LL)"
        return f"{numeric}LL"
    numeric = float(value)
    # ``float.hex`` spells non-finite values as Python text ("inf", "nan"),
    # which is not C.  Use the same <math.h> spelling as scalar constants.
    if math.isnan(numeric):
        return "NAN"
    if math.isinf(numeric):
        return "INFINITY" if numeric > 0 else "(-INFINITY)"
    return numeric.hex()


def _numpy_dtype(dtype) -> str:
    """numpy dtype this lane allocates for ``dtype`` (transmogrifier.dtype_layout)."""

    # Pointer-array inputs are the existing structural helper ABI. Their
    # elements carry native addresses, never floating numerical values.
    if str(dtype).casefold() in {"ptr", "ptrptr_float64"}:
        return "uintp"
    return c_lane_numpy_dtype(dtype)


def _public_buffer_dtype(dtype: str) -> str:
    """Internal integer registers are not a NumPy/ProgramABI buffer ABI."""
    layout = resolve_dtype(dtype)
    if layout is not None and layout.kind in {"int", "uint"} and layout.numpy_dtype is None:
        raise ValueError(f"internal dtype {layout.name!r} has no public C buffer ABI")
    return dtype


def _dtype_for_c_storage(c_type: str) -> str:
    """Repository dtype spelling for an already-solved public C buffer."""

    return c_lane_dtype_for_storage(c_type)


@dataclass(slots=True)
class CModuleExecution:
    """Allocated public buffers and the bound native entry, ready to run."""

    artifact: "CModuleArtifact"
    buffers: dict[int, Any]
    _pointers: Any = field(default=None, repr=False)
    _extents: Any = field(default=None, repr=False)
    _capacity_buffers: dict[int, Any] = field(default_factory=dict, repr=False)
    _owned_result_cells: dict[int, Any] = field(default_factory=dict, repr=False)

    def run(self) -> "CModuleExecution":
        self.buffers.update(self._capacity_buffers)
        self.buffers.update(self._owned_result_cells)
        try:
            self.artifact.reset_validation_error()
            self.artifact.entry()(self._pointers, self._extents)
            if self.artifact.needs_validation_runtime:
                from .native_faults import check_native_validation

                check_native_validation(
                    self.artifact._library, self.artifact.take_validation_error,
                    "native tile runtime",
                )
            if self.artifact.external_slots:
                from .external_functions import check_external_faults

                check_external_faults(self.artifact)
            if self.artifact.output_length_sources or self.artifact.output_shape_sources:
                from .runtime_abi import apply_native_result_extents

                self.artifact.runtime_abi()
                apply_native_result_extents(
                    self.buffers, self._capacity_buffers,
                    length_sources=self.artifact.output_length_sources,
                    shape_sources=self.artifact.output_shape_sources,
                )
            if self.artifact.output_heap_sequences:
                from .runtime_abi import copy_owned_sequence_results

                self.artifact.runtime_abi()
                self.buffers.update(copy_owned_sequence_results(
                    self.buffers, self.artifact.output_heap_sequences,
                ))
        finally:
            if self.artifact.output_heap_sequences:
                self.artifact.release_owned_results(self._pointers)
        return self


@dataclass(frozen=True, slots=True)
class CStandaloneExecutable:
    """A C-module channel packaged with the native pointer-table host."""

    directory: Path
    executable_path: Path
    module_source_path: Path
    host_source_path: Path
    initial_state_path: Path
    final_outputs_path: Path
    entrypoint: str

    def run(
        self, *, frames: int = 1, warmup: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        if frames < 0:
            raise ValueError("native C shell frame count cannot be negative")
        if warmup < 0:
            raise ValueError("native C shell warmup count cannot be negative")
        return subprocess.run(
            [str(self.executable_path), str(frames), str(warmup)],
            cwd=str(self.directory),
            capture_output=True,
            text=True,
            check=True,
        )


@dataclass(slots=True)
class CModuleArtifact:
    """A whole repository-call module emitted as one C translation unit."""

    name: str
    source: str
    buffer_order: tuple[int, ...]
    buffer_dtypes: tuple[str, ...]
    shortfalls: tuple[CEmissionShortfall, ...]
    buffer_shapes: tuple[tuple[int, ...], ...] = ()
    extent_order: tuple[tuple[int, str, int | None], ...] = ()
    #: ``(output id, input id)``: a runtime-sized result whose extents are
    #: that public input's, axis for axis.  The caller allocates it so.
    output_extent_sources: tuple[tuple[int, int], ...] = ()
    #: Physical output capacities and native-written logical extents are
    #: separate identities: a byte slice reserves at most its input buffer,
    #: while its returned length is written by the compiled slice helper.
    output_capacity_sources: tuple[tuple[int, int], ...] = ()
    output_length_sources: tuple[tuple[int, int], ...] = ()
    output_shape_sources: tuple[tuple[int, int], ...] = ()
    output_heap_sequences: tuple[tuple[int, int, int, int, str], ...] = ()
    release_entry_name: str | None = None
    #: Per public buffer: its rank (independent of any static shape) and its
    #: role (input / output / inout / other).  Read by ``runtime_abi``.
    buffer_ranks: tuple[int, ...] = ()
    buffer_roles: tuple[str, ...] = ()
    #: True when any emitted instruction belonged to a precision section.
    #: Carried on the artifact because the refusal it gates happens at
    #: COMPILE time, where the instructions are no longer visible.
    precision_sections: bool = False
    #: True when an outlined deployment lane emitted a native pool deploy;
    #: compile() then links turing_pool.c into the artifact. The emitted
    #: source always carries its own serial fallback, so a build without the
    #: pool is still correct -- just undeployed.
    pool_required: bool = False
    thread_runtime_required: bool = False
    pooled_regions: tuple[tuple[str, int], ...] = ()
    #: ``compute_lane.ComputeLane`` of every lane this artifact dispatches
    #: on the GPU from its own context; compile() then links
    #: turing_gl_lane.c and loads SDL2 at run time.
    gl_lanes: tuple[Any, ...] = ()
    #: LLVM pieces this module calls as externs: (symbol, llvm_ir).  Each is
    #: written beside the C source and handed to the same compiler
    #: invocation, so the piece is linked exactly as it was emitted.
    linked_llvm: tuple[tuple[str, str], ...] = ()
    #: The same pieces' already-built DLLs: (symbol, library_path).  Empty
    #: string when a piece was never compiled to a library.  Used only by
    #: ``link="dynamic"``, which links against these instead of recompiling
    #: ``linked_llvm``.
    linked_libraries: tuple[tuple[str, str], ...] = ()
    linked_objects: tuple[tuple[str, str], ...] = ()
    needs_validation_runtime: bool = False
    #: Root formals this artifact allocates as its own frame storage (zeroed
    #: or relocated, never a public buffer).  A caller value fed for one of
    #: them would be silently discarded, so ``prepare_execution`` refuses it.
    private_root_formals: tuple[int, ...] = ()
    #: Declared externals this module calls through its exported slot table
    #: (``external_functions.external_slot_rows``); the host fills them at
    #: load with ``external_functions.bind_external_slots``.
    external_slots: tuple = ()
    library_path: Path | None = None
    _entry: Any = field(default=None, repr=False)
    _library: Any = field(default=None, repr=False)
    #: Directories the OS loader must search for dynamically linked pieces,
    #: registered by ``entry()`` via ``os.add_dll_directory``.
    _dll_directories: tuple[str, ...] = field(default=(), repr=False)
    _dll_handles: Any = field(default=None, repr=False)
    #: ``emission_concordance.ArtifactEmission``: the book and the
    #: MODULE_TEXT / BUFFER_ORDER cells ``compile`` and ``compile_standalone``
    #: derive their file, command and library rows from (plan 100, 4.2).
    emission: Any = field(default=None, repr=False, compare=False)

    @property
    def complete(self) -> bool:
        return not self.shortfalls

    def runtime_abi(self) -> dict[str, Any]:
        """The buffer/extent calling contract (``runtime_abi``), as data."""

        from .runtime_abi import runtime_abi_description

        description = runtime_abi_description(
            entry=self.name, backend="c", extent_type="int64_t",
            buffer_order=self.buffer_order, buffer_dtypes=self.buffer_dtypes,
            buffer_shapes=self.buffer_shapes or tuple(
                () for _ in self.buffer_order
            ),
            buffer_ranks=self.buffer_ranks or tuple(
                len(tuple(shape or ())) for shape in self.buffer_shapes
            ),
            buffer_roles=self.buffer_roles or tuple(
                "other" for _ in self.buffer_order
            ),
            extent_order=self.extent_order,
            output_extent_sources=self.output_extent_sources,
            output_capacity_sources=self.output_capacity_sources,
            output_length_sources=self.output_length_sources,
            output_shape_sources=self.output_shape_sources,
            output_heap_sequences=self.output_heap_sequences,
            release_entry=self.release_entry_name,
        )
        if (self.output_capacity_sources or self.output_length_sources
                or self.output_shape_sources or self.output_heap_sequences):
            from .concordance_declarations import EMISSION_ARTIFACT, ArtifactPart, Backend
            from .identity_concordance import ConcordanceRefusal

            recorded = (None if self.emission is None else
                        self.emission.book.page(EMISSION_ARTIFACT).latest(
                            (self.name, Backend.C_MODULE, ArtifactPart.RUNTIME_ABI)))
            import hashlib
            payload = repr(description).encode("utf-8")
            if (recorded is None or recorded.location != (description,)
                    or recorded.sha256 != hashlib.sha256(payload).hexdigest()
                    or recorded.byte_length != len(payload)):
                raise ConcordanceRefusal(
                    "computed output ABI disagrees with its emission concordance"
                )
        return description

    def write_layout_header(
        self, directory: str | Path,
    ) -> tuple[tuple, ...]:
        """Write ``<entry>_layout.h`` beside ``<entry>.c`` and return the
        ``emission.build`` ``extra_sources`` row that posts it.

        The header is printed from this entry's API_CONTRACT row on the
        book (``c_host_layout``); without a book there is no contract and
        no header (empty tuple)."""

        from .c_host_layout import layout_header_source
        from .concordance_declarations import ArtifactPart, EMISSION_ARTIFACT
        from .emission_concordance import api_contract

        emission = self.emission
        if emission is None or emission.api_contract is None:
            return ()
        entry, batch, buffers = api_contract(
            emission.book, self.name, emission.backend,
        )
        fingerprint = emission.book.pages[EMISSION_ARTIFACT.name].latest(
            (self.name, emission.backend, ArtifactPart.API_CONTRACT),
        ).sha256
        text = layout_header_source(
            entry, batch, buffers, fingerprint=fingerprint,
        )
        path = Path(directory) / f"{self.name}_layout.h"
        # Bytes, not text mode: the row's hash and length are the file's.
        path.write_bytes(text.encode("utf-8"))
        return (("layout_header", text, path, (emission.api_contract,)),)

    def _dynamic_link_inputs(self) -> tuple[list[str], list[Path]]:
        """What the linker is handed under ``link="dynamic"``: the import
        library beside each piece's DLL when it exists (``.lib``), else the
        DLL itself (mingw links against a DLL directly).  Also returns the
        DLLs, whose directories the loader must be told about at run time."""
        inputs: list[str] = []
        libraries: list[Path] = []
        for symbol, library in self.linked_libraries:
            if not library:
                raise RuntimeError(
                    f"link='dynamic': LLVM piece {symbol!r} has no compiled "
                    "library to link against (it was never compiled to a DLL)")
            dll = Path(library)
            if not dll.is_file():
                raise RuntimeError(f"link='dynamic': piece library missing: {dll}")
            import_library = dll.with_suffix(".lib")
            inputs.append(str(import_library if import_library.is_file() else dll))
            libraries.append(dll)
        return inputs, libraries

    def compile(
        self, directory: str | Path, *, optimization: str = "O3",
        link: str = "static",
    ) -> "CModuleArtifact":
        if link not in {"static", "dynamic"}:
            raise ValueError(f"unsupported link mode {link!r}: 'static' or 'dynamic'")
        if not self.complete:
            raise ValueError(
                "C module artifact has emission shortfalls: "
                + "; ".join(
                    f"{item.operation}: {item.reason}"
                    for item in self.shortfalls[:8]
                )
            )
        from .work_contract import active_contract

        flags = tuple(map(str, active_contract().compiler_flags))
        if self.precision_sections:
            hostile = tuple(
                flag for flag in flags if flag in _PRECISION_HOSTILE_FLAGS
            )
            if hostile:
                raise RuntimeError(
                    "refusing to build a precision section under "
                    f"{hostile!r}: these flags override FP_CONTRACT OFF and "
                    "the written association order, so every residual would "
                    "come back exactly zero -- a plausible wrong answer "
                    "instead of a loud one. Build under a contract without "
                    "fast-math."
                )
        if optimization not in {"O0", "O1", "O2", "O3", "Os", "Oz"}:
            raise ValueError(f"unsupported C optimization level {optimization!r}")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        source_path = destination / f"{self.name}.c"
        library_path = destination / f"{self.name}.dll"
        source_path.write_text(self.source, encoding="utf-8")
        layout_sources = self.write_layout_header(destination)
        pool_sources: list[str] = []
        if self.pool_required or self.thread_runtime_required:
            pool_home = (
                Path(__file__).resolve().parent.parent
                / "common" / "tensors" / "accelerator_backends" / "c_backend"
            )
            for pool_name in ("turing_pool.c", "turing_pool.h"):
                (destination / pool_name).write_text(
                    (pool_home / pool_name).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            pool_sources.append(str(destination / "turing_pool.c"))
            if self.thread_runtime_required:
                for runtime_name in ("turing_thread_table.c", "turing_thread_table.h", "turing_validation_runtime.h"):
                    (destination / runtime_name).write_text((pool_home / runtime_name).read_text(), encoding="utf-8")
                pool_sources.append(str(destination / "turing_thread_table.c"))
            if sys.platform != "win32":
                flags = (*flags, "-pthread")
        if self.gl_lanes:
            from src.common.tensors.accelerator_backends.gl_context import (
                _OwnedSDLContext,
            )
            gl_home = (
                Path(__file__).resolve().parent.parent
                / "common" / "tensors" / "accelerator_backends" / "c_backend"
            )
            for gl_name in ("turing_gl_lane.c", "turing_gl_lane.h"):
                (destination / gl_name).write_text(
                    (gl_home / gl_name).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            pool_sources.append(str(destination / "turing_gl_lane.c"))
            # The SDL2 this artifact loads at run time is the one the Python
            # GL backend finds, fixed into the build.
            sdl_library = _OwnedSDLContext._find_sdl2().replace("\\", "/")
            flags = (*flags, f'-DTURING_SDL2_LIBRARY="{sdl_library}"')
            if sys.platform == "win32":
                flags = (*flags, "-lopengl32")
            else:
                flags = (*flags, "-pthread", "-ldl")
        pieces: list[tuple[str, str, Any]] = []
        for object_path, digest in self.linked_objects:
            import hashlib
            path = Path(object_path)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"native tile object digest changed: {path}")
            pool_sources.append(str(path))
        if self.needs_validation_runtime:
            # The accepted _read_header -> _split module includes this
            # runtime header. Linking the runtime .c alone did not make the
            # declaration visible beside the generated source, so its DLL
            # build failed before any native packet could be verified.
            validation_home = Path(__file__).resolve().parents[1] / "common/tensors/accelerator_backends/c_backend"
            validation_header_path = destination / "turing_validation_runtime.h"
            validation_header = (validation_home / validation_header_path.name).read_text(encoding="utf-8")
            validation_header_path.write_text(validation_header, encoding="utf-8")
            if self.emission is not None:
                layout_sources = (*layout_sources, (
                    "validation_runtime_header", validation_header,
                    validation_header_path, (self.emission.module_text,),
                ))
            pool_sources.append(str(validation_home / "turing_validation_runtime.c"))
        if link == "dynamic":
            # link against the pieces' own DLLs; their IR is not recompiled
            link_inputs, piece_dlls = self._dynamic_link_inputs()
            pool_sources.extend(link_inputs)
            self._dll_directories = tuple(sorted({str(dll.parent.resolve()) for dll in piece_dlls}))
            pieces.extend(
                (symbol, library, library or None)
                for symbol, library in self.linked_libraries
            )
        else:
            for symbol, llvm_ir in self.linked_llvm:
                piece_path = destination / f"{symbol}.ll"
                piece_path.write_text(llvm_ir, encoding="utf-8")
                pool_sources.append(str(piece_path))
                pieces.append((symbol, llvm_ir, piece_path))
        command = [
            sys.executable, "-m", "ziglang", "cc", "-shared",
            f"-{optimization}",
            *flags, "-o", str(library_path), str(source_path), *pool_sources,
        ]
        # zig's bundled mingw-w64 CRT is built on demand into a shared
        # cache, and back-to-back invocations occasionally lose that race
        # ("error: sub-compilation of mingw-w64"). The failure is in the
        # toolchain's own bookkeeping, not in the source being compiled, so
        # one retry is honest; a second failure is reported as real.
        completed = None
        for _attempt in range(2):
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False,
            )
            if completed.returncode == 0 and library_path.is_file():
                self.library_path = library_path
                if self.emission is not None:
                    self.emission.build(
                        self.name, source_text=self.source,
                        source_path=source_path, command=command,
                        library_path=library_path, pieces=pieces,
                        extra_sources=layout_sources,
                    )
                return self
            if "sub-compilation" not in (completed.stderr or ""):
                break
        raise RuntimeError(
            f"C compile failed ({completed.returncode}):\n"
            + completed.stderr[-2000:]
        )

    def entry(self):
        if self.library_path is None:
            raise RuntimeError("C module artifact was not compiled")
        if self._entry is None:
            if self._dll_directories and self._dll_handles is None:
                # dynamically linked pieces: the loader searches the process
                # directory, system directories and PATH -- not the module's
                # own directory -- so each piece's directory is registered
                # explicitly; the handles are kept alive with the artifact
                import os

                self._dll_handles = [os.add_dll_directory(d) for d in self._dll_directories]
            from .native_residency import resident_library

            self._library = resident_library(self.library_path)
            function = getattr(self._library, self.name)
            function.restype = None
            function.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_longlong),
            ]
            self._entry = function
        return self._entry

    def reset_validation_error(self) -> None:
        if self.needs_validation_runtime:
            self.entry()
            reset = self._library.turing_validation_error_reset
            reset.argtypes, reset.restype = [], None
            reset()

    def release_owned_results(self, pointers) -> None:
        """Invoke the emitted wrapper over the incumbent native heap owner."""
        self.runtime_abi()
        if not self.release_entry_name:
            raise ValueError("owned results have no native release entry")
        self.entry()
        release = getattr(self._library, self.release_entry_name)
        release.argtypes, release.restype = [ctypes.POINTER(ctypes.c_void_p)], None
        release(pointers)

    def take_validation_error(self) -> int:
        if not self.needs_validation_runtime:
            return 0
        self.entry()
        take = self._library.turing_validation_error_take
        take.argtypes, take.restype = [], ctypes.c_uint32
        return int(take())

    def prepare_execution(
        self,
        feeds: Mapping[int, Any],
        *,
        shapes: Mapping[int, Sequence[int]] | None = None,
    ) -> CModuleExecution:
        """Allocate the public buffers from real feed values.

        Mirrors the LLVM lane's ``prepare_artifact_execution``: buffer sizes
        come from the feeds, not from declared shapes, because a region
        formal's declared shape is ``()`` whether it is a scalar or the base
        of a million-element array.
        """

        import numpy as np

        feed_values = {int(key): value for key, value in dict(feeds or {}).items()}
        # Program: ``def root(a: int64)`` while ``a`` was misjoined to a
        # record view.  Wrong record: ``a`` became zero-filled private frame
        # storage, the fed 5 was dropped without a word, and root returned
        # 1.  Rule: zero-filling a formal nobody passes is the frame's own
        # business; a value the caller hands is never discarded for it.
        discarded = sorted(
            value_id for value_id in feed_values
            if value_id in set(self.private_root_formals)
        )
        if discarded:
            raise ValueError(
                f"root formal(s) {discarded} of {self.name} are private frame "
                "storage of this artifact, not public buffers; the fed "
                "value(s) would be discarded and the frame zero-filled"
            )
        shape_overrides = {
            int(key): tuple(map(int, value))
            for key, value in dict(shapes or {}).items()
        }
        buffers: dict[int, Any] = {}
        shapes = self.buffer_shapes or tuple(() for _ in self.buffer_order)
        ranks = self.buffer_ranks or tuple(len(shape) for shape in shapes)
        if (self.output_capacity_sources or self.output_length_sources
                or self.output_shape_sources or self.output_heap_sequences):
            self.runtime_abi()
        for sequence in self.output_heap_sequences:
            for value_id in sequence[:4]:
                # These are descriptor cells, not the arena they will name.
                shape_overrides[int(value_id)] = (1,)
        for output_id, source_id in self.output_capacity_sources:
            source = feed_values.get(int(source_id))
            if source is None:
                raise ValueError(
                    f"output capacity {output_id} requires public input {source_id}"
                )
            capacity = tuple(np.atleast_1d(np.asarray(source)).shape)
            declared = shape_overrides.get(int(output_id))
            if declared is not None and declared != capacity:
                raise ValueError("output capacity override disagrees with its proven input")
            shape_overrides[int(output_id)] = capacity
        for output_id, source_id in self.output_extent_sources:
            if int(output_id) in shape_overrides:
                continue
            source = feed_values.get(int(source_id))
            if source is None:
                raise ValueError(
                    f"runtime-sized result {output_id} takes its extents "
                    f"from input {source_id}, which was not fed"
                )
            shape_overrides[int(output_id)] = tuple(np.shape(source))
        for value_id, dtype, shape, rank in zip(
            self.buffer_order, self.buffer_dtypes, shapes, ranks
        ):
            value_id = int(value_id)
            fed = feed_values.get(value_id)
            wanted = _numpy_dtype(dtype)
            if fed is None:
                if rank > len(shape) and value_id not in shape_overrides:
                    raise ValueError(
                        f"runtime-sized buffer {value_id} requires a feed or proven allocation origin"
                    )
                runtime_shape = shape_overrides.get(value_id, tuple(shape or ()))
                if not runtime_shape and not shape:
                    runtime_shape = (1,)
                held = np.zeros(runtime_shape, dtype=wanted)
            else:
                held = np.ascontiguousarray(
                    np.atleast_1d(np.asarray(fed)), dtype=wanted
                )
                expected = shape_overrides.get(value_id)
                if expected is not None and tuple(held.shape) != expected:
                    raise ValueError(
                        f"feed {value_id} shape {held.shape!r} != {expected!r}"
                    )
            buffers[value_id] = held
        pointers = (ctypes.c_void_p * len(self.buffer_order))(*(
            ctypes.c_void_p(int(buffers[int(value_id)].ctypes.data))
            for value_id in self.buffer_order
        ))
        extent_values: list[int] = []
        for value_id, kind, axis in self.extent_order:
            held = buffers[int(value_id)]
            if kind in {"numel", "element_count"}:
                extent_values.append(int(held.size))
            elif kind == "rank":
                extent_values.append(int(held.ndim))
            elif kind in {"dim", "shape"} and axis is not None:
                extent_values.append(int(held.shape[int(axis)]))
            else:
                raise ValueError(
                    f"extent ({value_id}, {kind!r}, {axis!r}) cannot be measured"
                )
        extents = (ctypes.c_longlong * max(1, len(extent_values)))(
            *(extent_values or (0,))
        )
        return CModuleExecution(
            artifact=self,
            buffers=buffers,
            _pointers=pointers,
            _extents=extents,
            _capacity_buffers={
                int(value_id): buffers[int(value_id)]
                for value_id, _source in (
                    *self.output_length_sources, *self.output_shape_sources,
                )
            },
            _owned_result_cells={
                int(value_id): buffers[int(value_id)]
                for sequence in self.output_heap_sequences
                for value_id in sequence[:4]
            },
        )

    def compile_standalone(
        self,
        directory: str | Path,
        feeds: Mapping[int, Any],
        *,
        optimization: str = "O2",
        link: str = "static",
    ) -> CStandaloneExecutable:
        if link not in {"static", "dynamic"}:
            raise ValueError(f"unsupported link mode {link!r}: 'static' or 'dynamic'")
        """Compile this complete C channel into a Python-free executable.

        The generated host owns one material-buffer table.  Its heap is the
        shell's existing per-program storage boundary, not compiler scheduling
        or an allocation performed by tensor operations.  The module receives
        exactly the same ``void **buffers`` ABI as :meth:`prepare_execution`.
        """

        if not self.complete:
            raise ValueError(
                "C module artifact has emission shortfalls: "
                + "; ".join(
                    f"{item.operation}: {item.reason}"
                    for item in self.shortfalls[:8]
                )
            )
        import numpy as np

        # Store absolute sibling paths in the returned artifact.  ``run``
        # deliberately changes cwd to this directory; retaining a relative
        # executable such as ``build/foo/foo.exe`` would otherwise apply that
        # prefix twice and make the native host miss its state file.
        destination = Path(directory).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        module_source_path = destination / f"{self.name}.c"
        host_source_path = destination / f"{self.name}_host.c"
        executable_path = destination / (
            f"{self.name}.exe" if sys.platform == "win32" else self.name
        )
        initial_state_path = destination / "initial-state.bin"
        final_outputs_path = destination / "final-outputs.bin"
        module_source_path.write_text(self.source, encoding="utf-8")
        layout_sources = self.write_layout_header(destination)

        shapes = self.buffer_shapes or tuple(
            () for _ in self.buffer_order
        )
        counts: list[int] = []
        item_sizes: list[int] = []
        runtime_shapes: dict[int, tuple[int, ...]] = {}
        # The executable host owns the same buffers as the DLL caller. In
        # particular a returned slice reserves its proven input capacity,
        # never the old rankless one-cell default.
        computed_buffers = (
            self.prepare_execution(feeds).buffers
            if self.output_capacity_sources or self.output_heap_sequences else None
        )
        with initial_state_path.open("wb") as stream:
            for value_id, dtype, shape in zip(
                self.buffer_order, self.buffer_dtypes, shapes
            ):
                wanted = np.dtype(_numpy_dtype(dtype))
                fed = feeds.get(int(value_id))
                if computed_buffers is not None:
                    held = computed_buffers[int(value_id)]
                    count = int(held.size)
                    runtime_shapes[int(value_id)] = tuple(held.shape)
                elif fed is None:
                    count = (
                        math.prod(tuple(map(int, shape))) if shape else 1
                    )
                    held = np.zeros((count,), dtype=wanted)
                    runtime_shapes[int(value_id)] = tuple(map(int, shape or ()))
                else:
                    # Public buffers are sized by the authored extraction
                    # receipt.  A function-local storage analysis can recover
                    # a larger internal view for the same SSA identity; that
                    # view governs compiler workspace, never the caller's
                    # material boundary.  This is the same rule used by
                    # prepare_execution and is why feeds are accepted here by
                    # value id rather than reconstructed from inferred shapes.
                    held = np.ascontiguousarray(
                        np.atleast_1d(np.asarray(fed)), dtype=wanted
                    ).reshape(-1)
                    count = int(held.size)
                    runtime_shapes[int(value_id)] = tuple(np.asarray(fed).shape)
                stream.write(held.tobytes(order="C"))
                counts.append(int(count))
                item_sizes.append(int(wanted.itemsize))

        count_literals = ", ".join(f"{count}ULL" for count in counts)
        size_literals = ", ".join(f"{size}ULL" for size in item_sizes)
        extent_values: list[int] = []
        for value_id, kind, axis in self.extent_order:
            runtime_shape = runtime_shapes[int(value_id)]
            if kind in {"numel", "element_count"}:
                extent_values.append(
                    math.prod(runtime_shape) if runtime_shape else 1
                )
            elif kind == "rank":
                extent_values.append(len(runtime_shape))
            elif kind in {"dim", "shape"} and axis is not None:
                extent_values.append(int(runtime_shape[int(axis)]))
            else:
                raise ValueError(
                    f"extent ({value_id}, {kind!r}, {axis!r}) cannot be measured"
                )
        extent_literals = ", ".join(map(str, extent_values or (0,)))
        owned_transfers = []
        for data_id, length_id, capacity_id, owner_id, dtype in self.output_heap_sequences:
            data_index, length_index, capacity_index, owner_index = (
                self.buffer_order.index(value_id)
                for value_id in (data_id, length_id, capacity_id, owner_id)
            )
            element_size = np.dtype(_numpy_dtype(dtype)).itemsize
            owned_transfers.extend((
                f"        if (writing && i == {data_index}) {{",
                f"            int64_t length = *((int64_t *)buffers[{length_index}]);",
                f"            int64_t capacity = *((int64_t *)buffers[{capacity_index}]);",
                f"            void *arena = *((void **)buffers[{data_index}]);",
                f"            void *owner = *((void **)buffers[{owner_index}]);",
                "            if (length < 0 || length > capacity || (length && (!arena || !owner))) return 0;",
                "            uint64_t logical_count = (uint64_t)length;",
                "            if (fwrite(&logical_count, sizeof(logical_count), 1, stream) != 1) return 0;",
                f"            if (logical_count && fwrite(arena, {element_size}, (size_t)logical_count, stream) != (size_t)logical_count) return 0;",
                "            continue;",
                "        }",
            ))
        host_source = "\n".join((
            "#include <errno.h>",
            "#include <stdint.h>",
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <string.h>",
            "#include <time.h>",
            "",
            f"void {self.name}(void **buffers, long long *extents);",
            *((f"void {self.release_entry_name}(void **buffers);",)
              if self.output_heap_sequences else ()),
            *(("#include \"turing_validation_runtime.h\"",) if self.needs_validation_runtime else ()),
            "static int invoke_entry(void **buffers, long long *extents) {",
            *(("    turing_validation_error_reset();",) if self.needs_validation_runtime else ()),
            f"    {self.name}(buffers, extents);",
            *((
                "    turing_error_packet packet;",
                "    if (turing_validation_error_take_packet(&packet)) {",
                "        fprintf(stderr, \"native validation error code=%u worker=%llu function=%s type=%s message=%s\\n\",",
                "            (unsigned)packet.code, (unsigned long long)packet.worker_token,",
                "            packet.worker_function ? packet.worker_function : \"\",",
                "            packet.exception_type ? packet.exception_type : \"\",",
                "            packet.message ? packet.message : \"\");",
                "        return 0;",
                "    }",
            ) if self.needs_validation_runtime else ()),
            "    return 1;",
            "}",
            f"enum {{ BUFFER_COUNT = {len(self.buffer_order)} }};",
            f"static const size_t element_counts[BUFFER_COUNT] = {{{count_literals}}};",
            f"static const size_t element_sizes[BUFFER_COUNT] = {{{size_literals}}};",
            "",
            "static int transfer_buffers(FILE *stream, void **buffers, int writing) {",
            "    for (size_t i = 0; i < BUFFER_COUNT; ++i) {",
            *owned_transfers,
            "        size_t count = element_counts[i];",
            "        size_t size = element_sizes[i];",
            "        size_t done = writing",
            "            ? fwrite(buffers[i], size, count, stream)",
            "            : fread(buffers[i], size, count, stream);",
            "        if (done != count) return 0;",
            "    }",
            "    return 1;",
            "}",
            "",
            "static int sibling_path(char *out, size_t capacity, const char *executable, const char *name) {",
            "    const char *forward = strrchr(executable, '/');",
            "    const char *backward = strrchr(executable, '\\\\');",
            "    const char *slash = forward;",
            "    if (!slash || (backward && backward > slash)) slash = backward;",
            "    size_t prefix = slash ? (size_t)(slash - executable + 1) : 0;",
            "    size_t suffix = strlen(name);",
            "    if (prefix + suffix + 1 > capacity) return 0;",
            "    if (prefix) memcpy(out, executable, prefix);",
            "    memcpy(out + prefix, name, suffix + 1);",
            "    return 1;",
            "}",
            "",
            "static double wall_seconds(void) {",
            "    struct timespec instant;",
            "    if (timespec_get(&instant, TIME_UTC) != TIME_UTC) return -1.0;",
            "    return (double)instant.tv_sec + (double)instant.tv_nsec * 1.0e-9;",
            "}",
            "",
            "int main(int argc, char **argv) {",
            "    char *end = NULL;",
            "    unsigned long long frames = 1;",
            "    unsigned long long warmup = 0;",
            "    if (argc > 1) {",
            "        errno = 0;",
            "        frames = strtoull(argv[1], &end, 10);",
            "        if (errno || !end || *end) {",
            "            fputs(\"invalid frame count\\n\", stderr);",
            "            return 2;",
            "        }",
            "    }",
            "    if (argc > 2) {",
            "        errno = 0;",
            "        warmup = strtoull(argv[2], &end, 10);",
            "        if (errno || !end || *end) {",
            "            fputs(\"invalid warmup count\\n\", stderr);",
            "            return 2;",
            "        }",
            "    }",
            "    void *buffers[BUFFER_COUNT] = {0};",
            "    for (size_t i = 0; i < BUFFER_COUNT; ++i) {",
            "        buffers[i] = calloc(element_counts[i], element_sizes[i]);",
            "        if (!buffers[i]) {",
            "            fputs(\"native material allocation failed\\n\", stderr);",
            "            return 3;",
            "        }",
            "    }",
            "    char input_path[4096], output_path[4096];",
            "    if (!sibling_path(input_path, sizeof(input_path), argv[0], \"initial-state.bin\")",
            "            || !sibling_path(output_path, sizeof(output_path), argv[0], \"final-outputs.bin\")) {",
            "        fputs(\"native artifact path is too long\\n\", stderr);",
            "        return 4;",
            "    }",
            "    FILE *input = fopen(input_path, \"rb\");",
            "    if (!input || !transfer_buffers(input, buffers, 0)) {",
            "        fputs(\"could not read complete initial-state.bin\\n\", stderr);",
            "        return 4;",
            "    }",
            "    fclose(input);",
            f"    long long extents[{max(1, len(extent_values))}] = "
            f"{{{extent_literals}}};",
            "    for (unsigned long long frame = 0; frame < warmup; ++frame)",
            "        if (!invoke_entry(buffers, extents)) return 7;",
            "    double started = wall_seconds();",
            "    if (started < 0.0) {",
            "        fputs(\"native wall clock unavailable\\n\", stderr);",
            "        return 6;",
            "    }",
            "    for (unsigned long long frame = 0; frame < frames; ++frame)",
            "        if (!invoke_entry(buffers, extents)) return 7;",
            "    double elapsed = wall_seconds() - started;",
            "    FILE *output = fopen(output_path, \"wb\");",
            "    if (!output || !transfer_buffers(output, buffers, 1)) {",
            "        fputs(\"could not write complete final-outputs.bin\\n\", stderr);",
            "        return 5;",
            "    }",
            "    fclose(output);",
            *((f"    {self.release_entry_name}(buffers);",)
              if self.output_heap_sequences else ()),
            "    for (size_t i = 0; i < BUFFER_COUNT; ++i) free(buffers[i]);",
            f"    printf(\"entry={self.name} frames=%llu warmup=%llu buffers=%d elapsed_s=%.9f ns_per_frame=%.3f fps=%.6f\\n\",",
            "        frames, warmup, BUFFER_COUNT, elapsed,",
            "        frames ? elapsed * 1.0e9 / (double)frames : 0.0,",
            "        elapsed > 0.0 ? (double)frames / elapsed : 0.0);",
            "    return 0;",
            "}",
            "",
        ))
        host_source_path.write_text(host_source, encoding="utf-8")

        from .work_contract import active_contract

        flags = tuple(map(str, active_contract().compiler_flags))
        optimization = str(optimization).lstrip("-")
        if optimization not in {"O0", "O1", "O2", "O3", "Os", "Oz"}:
            raise ValueError(
                f"unsupported C optimization level {optimization!r}"
            )
        linked_sources: list[str] = []
        if self.pool_required or self.thread_runtime_required:
            runtime_home = Path(__file__).resolve().parents[1] / "common/tensors/accelerator_backends/c_backend"
            runtime_names = ("turing_pool.c", "turing_pool.h") + (
                ("turing_thread_table.c", "turing_thread_table.h", "turing_validation_runtime.h") if self.thread_runtime_required else ())
            for runtime_name in runtime_names:
                (destination / runtime_name).write_text((runtime_home / runtime_name).read_text(), encoding="utf-8")
                if runtime_name.endswith(".c"):
                    linked_sources.append(str(destination / runtime_name))
            if sys.platform != "win32":
                flags = (*flags, "-pthread")
        if self.needs_validation_runtime:
            validation_home = Path(__file__).resolve().parents[1] / "common/tensors/accelerator_backends/c_backend"
            (destination / "turing_validation_runtime.h").write_text(
                (validation_home / "turing_validation_runtime.h").read_text(), encoding="utf-8")
            # Authored integer loops already emit checked SSA/C arithmetic.
            # The standalone host must observe the same runtime fault as
            # CModuleExecution, instead of refusing the program or publishing
            # partial buffers as a successful benchmark run.
            linked_sources.append(str(Path(__file__).resolve().parents[1] /
                "common/tensors/accelerator_backends/c_backend/turing_validation_runtime.c"))
        for object_path, digest in self.linked_objects:
            import hashlib
            path = Path(object_path)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"native tile object digest changed: {path}")
            linked_sources.append(str(path))
        pieces: list[tuple[str, str, Any]] = []
        if link == "dynamic":
            # link against the pieces' DLLs and put a copy of each beside the
            # executable, which is where a standalone program's loader looks
            import shutil

            link_inputs, piece_dlls = self._dynamic_link_inputs()
            linked_sources.extend(link_inputs)
            for dll in piece_dlls:
                shutil.copy2(dll, destination / dll.name)
            pieces.extend(
                (symbol, library, library or None)
                for symbol, library in self.linked_libraries
            )
        else:
            for symbol, llvm_ir in self.linked_llvm:
                piece_path = destination / f"{symbol}.ll"
                piece_path.write_text(llvm_ir, encoding="utf-8")
                linked_sources.append(str(piece_path))
                pieces.append((symbol, llvm_ir, piece_path))
        command = [
            sys.executable, "-m", "ziglang", "cc", f"-{optimization}",
            "-std=c11",
            *flags,
            "-o", str(executable_path),
            str(module_source_path), str(host_source_path), *linked_sources,
        ]
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False,
        )
        if completed.returncode != 0 or not executable_path.is_file():
            raise RuntimeError(
                f"standalone C compile failed ({completed.returncode}):\n"
                + (completed.stderr or completed.stdout)[-4000:]
            )
        if self.emission is not None:
            # The host is made from the buffer order and the feeds; the
            # feeds are payload, not cells (plan 100, 4.2).
            from .concordance_declarations import EMISSION_ARTIFACT, ArtifactPart, Backend
            host_contract_cells = tuple(
                cell for cell in (
                    self.emission.buffer_order,
                    self.emission.book.latest_ref(EMISSION_ARTIFACT, (
                        self.name, Backend.C_MODULE, ArtifactPart.RUNTIME_ABI,
                    )),
                    self.emission.book.latest_ref(EMISSION_ARTIFACT, (
                        self.name, Backend.C_MODULE, ArtifactPart.OWNED_RESULT_RELEASE,
                    )),
                ) if cell is not None
            )
            self.emission.build(
                self.name, source_text=self.source,
                source_path=module_source_path, command=command,
                library_path=executable_path, pieces=pieces,
                variant="standalone",
                extra_sources=((
                    "host", host_source, host_source_path,
                    host_contract_cells,
                ), *layout_sources),
            )
        return CStandaloneExecutable(
            directory=destination,
            executable_path=executable_path,
            module_source_path=module_source_path,
            host_source_path=host_source_path,
            initial_state_path=initial_state_path,
            final_outputs_path=final_outputs_path,
            entrypoint=self.name,
        )


def _module_call_closure(module: IRModule, root: str) -> tuple[str, ...]:
    """Every function reachable from ``root`` through Call attributes."""

    pending, seen = [str(root)], []
    while pending:
        name = pending.pop()
        if name in seen or name not in module.functions:
            continue
        seen.append(name)
        from .c_threading import worker_targets
        pending.extend(worker_targets(module, name))
        if module.functions[name].metadata.get("llvm_piece"):
            # An LLVM piece is called, never emitted: its callees are
            # inside the linked module and must not be re-lowered here.
            continue
        for block in module.functions[name].blocks.values():
            for instruction in block.instrs:
                if instruction.op in ("Call", "call"):
                    pending.append(
                        str(instruction.attributes.get("callee") or "")
                    )
    return tuple(seen)


_TRACE_HELPERS = (
    "#include <stdio.h>",
    "static FILE *turing_trace_stream = NULL;",
    "static void turing_trace_open(void) {",
    "    if (turing_trace_stream) return;",
    "    const char *path = getenv(\"TURING_TRACE_FILE\");",
    "    turing_trace_stream = fopen(path ? path : \"native-trace.log\", \"w\");",
    "}",
    "static void turing_trace_event(const char *fn, const char *blk, const char *text) {",
    "    turing_trace_open(); if (!turing_trace_stream) return;",
    "    fprintf(turing_trace_stream, \"%s | %s | %s\\n\", fn, blk, text); fflush(turing_trace_stream);",
    "}",
    "static void turing_trace_f64(const char *fn, const char *blk, const char *text, double v) {",
    "    turing_trace_open(); if (!turing_trace_stream) return;",
    "    fprintf(turing_trace_stream, \"%s | %s | %s = %.17g\\n\", fn, blk, text, v); fflush(turing_trace_stream);",
    "}",
    "static void turing_trace_i64(const char *fn, const char *blk, const char *text, long long v) {",
    "    turing_trace_open(); if (!turing_trace_stream) return;",
    "    fprintf(turing_trace_stream, \"%s | %s | %s = %lld\\n\", fn, blk, text, v); fflush(turing_trace_stream);",
    "}",
    "static void turing_trace_arr(const char *fn, const char *blk, const char *text, const double *p, long long n) {",
    "    turing_trace_open(); if (!turing_trace_stream) return;",
    "    double sum = 0.0; long long nan_count = 0;",
    "    for (long long i = 0; i < n; ++i) { if (p[i] != p[i]) nan_count++; else sum += p[i]; }",
    "    fprintf(turing_trace_stream, \"%s | %s | %s = [n=%lld first=%.17g,%.17g,%.17g,%.17g sum=%.17g nan=%lld]\\n\", fn, blk, text, n,",
    "        n > 0 ? p[0] : 0.0, n > 1 ? p[1] : 0.0, n > 2 ? p[2] : 0.0, n > 3 ? p[3] : 0.0, sum, nan_count);",
    "    fflush(turing_trace_stream);",
    "}",
    "static void turing_trace_arr_full(const char *fn, const char *blk, const char *text, const double *p, long long n) {",
    "    turing_trace_open(); if (!turing_trace_stream) return;",
    "    fprintf(turing_trace_stream, \"%s | %s | %s = [n=%lld\", fn, blk, text, n);",
    "    for (long long i = 0; i < n; ++i) fprintf(turing_trace_stream, \" [%lld]=%.17g\", i, p[i]);",
    "    fprintf(turing_trace_stream, \"]\\n\");",
    "    fflush(turing_trace_stream);",
    "}",
)


def _trace_text(text: str) -> str:
    """A C string literal for one trace label."""

    escaped = (
        text.replace("\\", "\\\\").replace("\"", "\\\"")
        .replace("\n", " ")
    )
    return "\"" + "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in escaped) + "\""


def _linked_frame_sequences(module: Any, function_name: str) -> tuple[Any, ...]:
    """Callee sequences whose storage the entry function's frame owns.

    Program: ``def f(n): xs = [7, 5]; xs.append(n); return xs[0] * 10 +
    xs[2]`` called from ``root`` (corpus c217).  Wrong record: the
    callee's arena, length and capacity cells are hoisted into the entry
    function's private storage (``linked_call_frame_storage``), but only
    the entry function's own sequence table was read when the wrapper
    published capacities, so the hoisted capacity cell stayed 0 and every
    append and store reported "full" into a status nobody read (0; clean
    audit).  Rule: a sequence's capacity cell is published wherever its
    storage is allocated; the call chain's exact argument-to-formal
    bindings (``callee_input_ids``) say which entry storage a callee's
    member is.  Each returned descriptor is respelled in entry-function
    value ids.
    """

    from dataclasses import replace as _replace

    tables = getattr(module, "sequence_tables", {})
    linked = []
    for name, aliases in _entry_call_contexts(module, function_name):
        if name != function_name:
            table = tables.get(name)
            for sequence in (table.sequences.values() if table is not None else ()):
                capacity = aliases.get(int(sequence.capacity_value_id))
                columns = tuple(
                    aliases.get(int(value_id))
                    for value_id in sequence.column_value_ids
                )
                if capacity is None or None in columns:
                    continue
                owner = sequence.heap_owner_value_id
                # Length and status cells travel the same exact bindings; the
                # Fortran runtime binding names all of them (lane E, c217).
                length = aliases.get(int(sequence.length_address_id))
                status = (
                    None if sequence.status_address_id is None
                    else aliases.get(int(sequence.status_address_id))
                )
                linked.append(_replace(
                    sequence,
                    column_value_ids=columns,
                    capacity_value_id=capacity,
                    length_address_id=(
                        sequence.length_address_id if length is None else length
                    ),
                    status_address_id=(
                        sequence.status_address_id if status is None else status
                    ),
                    heap_owner_value_id=(
                        None if owner is None else aliases.get(int(owner))
                    ),
                ))
    return tuple(linked)


def _entry_call_contexts(module: Any, function_name: str):
    """Yield ``(function, {value id -> entry value id})`` per call path.

    The entry function comes first with every formal bound to itself; each
    reached callee follows with the exact argument-to-formal bindings
    (``callee_input_ids``) that carry entry storage into it.
    """

    functions = getattr(module, "functions", {})
    entry = functions.get(function_name)
    if entry is None:
        return
    # Program: ``f(n) * 1000 + f(n + 1)`` where ``f`` appends to its own
    # list (A6 probe c983).  Wrong record: the bindings were one map keyed
    # by (callee, formal), first call wins, so the second call's hoisted
    # capacity cell was never published and its append reported full
    # (validation 75).  Rule: each call is its own binding context; a
    # callee's sequence is respelled once per call path that reaches it.
    # (function, {value id -> entry value id}) per call path.
    contexts = [(function_name, {int(value.id): int(value.id) for value in entry.args})]
    seen = set()
    position = 0
    while position < len(contexts):
        name, aliases = contexts[position]
        position += 1
        key = (name, tuple(sorted(aliases.items())))
        if key in seen or name not in functions:
            continue
        seen.add(key)
        yield name, aliases
        for block in functions[name].blocks.values():
            for instruction in block.instrs:
                attributes = getattr(instruction, "attributes", None) or {}
                callee = attributes.get("callee")
                inputs = attributes.get("callee_input_ids")
                if (
                    getattr(instruction, "op", None) != "Call"
                    or callee not in functions or inputs is None
                    or len(inputs) != len(instruction.args)
                ):
                    continue
                callee_aliases = {}
                for argument, formal in zip(instruction.args, inputs):
                    entry_id = aliases.get(int(argument.id))
                    if entry_id is not None:
                        callee_aliases.setdefault(int(formal), entry_id)
                if callee_aliases:
                    contexts.append((str(callee), callee_aliases))


def _linked_sequence_pointer_cell(module: Any, function_name: str, value_id: int):
    """Prove a hoisted callee sequence pointer slot in entry storage.

    Program: ``def mk(data): out = bytearray(); for x in data:
    out.append(x); i = len(out) - 1; return out[i] + 1`` called from
    ``root`` (issue 773b094f).  Wrong record: ``out``'s column pointer is
    hoisted into a root formal (``linked_call_frame_storage``), but its
    pointer-cell proof was looked up only in ``root``'s own sequence table,
    which never declares ``out``.  A literal index happened to size the arena
    from the constant address (``out[0]`` -> 1, ``out[2]`` -> 3 pointer
    cells); a computed index left it unproven
    (private-root-storage-unproven).  Rule: the callee that declares the
    sequence proves its pointer slot; the exact call bindings say which
    entry value is that slot.  Only the pointer cell is sized, never the
    dynamic payload.
    """

    from .source_sequence_pointer_cells import (
        SequencePointerCell, sequence_child_pointer_cell, sequence_pointer_cell,
    )

    value_id = int(value_id)
    proofs = []
    for name, aliases in _entry_call_contexts(module, function_name):
        if name == function_name:
            continue
        for callee_value_id, entry_id in aliases.items():
            if entry_id != value_id:
                continue
            proof = (
                sequence_pointer_cell(module, name, callee_value_id)
                or sequence_child_pointer_cell(module, name, callee_value_id)
            )
            if proof is not None:
                proofs.append(proof)
    if not proofs or len({proof.element_count for proof in proofs}) != 1:
        return None
    return SequencePointerCell(
        value_id,
        tuple(dict.fromkeys(cell for proof in proofs for cell in proof.proof_cells)),
        proofs[0].element_count,
    )


def emit_ssa_module_to_c(
    module: IRModule,
    function_name: str,
    *,
    entry_name: str | None = None,
    watch: Sequence[int] = (),
    trace: bool = False,
    trace_full_values: bool = False,
    batch: int | None = None,
    native_sections: Mapping[str, Any] | None = None,
    deployment_cores: int | None = None,
    cuda_device: bool = False,
    gl_lanes: bool = False,
) -> CModuleArtifact:
    """Emit ``function_name`` and its call closure as one C module.

    ``gl_lanes``: every outlined lane whose ``compute_lane.ComputeLane`` is
    GL-ready is dispatched as a GL compute shader from the artifact's own
    OpenGL context, ahead of the worker pool and the serial loop.

    ``batch``: the cells per column the host declares for this entry; payload
    of the entry's API_CONTRACT row (the contract has no declared column
    roles to derive it from), None when the host declares none.

    Control flow becomes labels and gotos -- C's goto is exactly the
    unstructured branch the SSA already speaks, so no loop reconstruction is
    needed or wanted. A Phi becomes one mutable local assigned on every
    predecessor edge before the jump, which is the textbook out-of-SSA
    translation and preserves evaluation order exactly.

    The CUDA target emits the same bodies with device linkage and fixed
    activation storage. The compute launcher supplies its resource slots and
    invocation inputs outside this emitter.
    """

    from .ir_identities import precision_backend_shortfalls
    from .ssa_object_operations import validate_object_operations
    validate_object_operations(module, function_name)
    from .runtime_abi import refuse_host_callbacks
    refuse_host_callbacks(module, function_name, "C")
    from .ssa_storage_requirements import module_storage_requirements
    from .identity_concordance import CorrelationTable
    findings = CorrelationTable._native_interface_findings(module)
    if findings:
        raise ValueError(f"native interface emission refused: {findings[:3]}")
    # Plan 100, 4.3: each unit of text is posted beside the append that
    # holds it, on the module's attached book (never the ambient one); the
    # text itself is untouched.
    from .concordance_declarations import (
        EMISSION_C, ArtifactPart, Backend, FUNCTION_TEXT_PENDING,
        VALUE_WITHOUT_IDENTITY_CELL, UnitKind,
    )
    from .emission_concordance import (
        ArtifactEmission, emission_book, emission_recorder,
        imported_kernel_scope, kernel_callers, post_artifact_part,
        post_api_contract, post_program_abi_field_slots, value_cell,
        linked_piece_text_sources as _linked_piece_text_sources,
    )
    from .frame_identity_book import _frame_owner_book as _piece_owner_book

    from .work_contract import active_contract
    if deployment_cores is not None and (not isinstance(deployment_cores, int) or isinstance(deployment_cores, bool) or deployment_cores < 1):
        raise ValueError('deployment_cores must be a positive total execution-slot budget')
    if active_contract().deployment == 'auto':
        from .deployment_outlining import discover_disjoint_store_iterations, outline_independent_iteration_lanes
        discover_disjoint_store_iterations(module)
        outline_independent_iteration_lanes(module)
    emission = emission_book(module, "emit_ssa_module_to_c")
    recorders: dict[str, Any] = {}

    name = str(entry_name or function_name)
    reachable = _module_call_closure(module, function_name)
    function_qualifier = "static __device__" if cuda_device else "static"
    if cuda_device:
        from .ssa_cuda_compute_backend import (
            _shader_float_division, _validate_cuda_device_closure,
        )
        _validate_cuda_device_closure(module, reachable, trace=trace,
                                      native_sections=native_sections)
    from .c_synchronization import NATIVE_PRIMITIVES
    thread_runtime_required = any(
        str(i.op).startswith("Thread") or i.op in NATIVE_PRIMITIVES for fn in reachable
        for block in module.functions[fn].blocks.values() for i in block.instrs
    )
    exception_runtime_required = any(str(i.op).startswith("Exception") for fn in reachable
                                    for block in module.functions[fn].blocks.values() for i in block.instrs)
    # Declared externals (``external_functions``): runtime-slot leaves called
    # through the slot table this module exports and the host fills at load.
    from .external_functions import (
        c_slot_call, c_slot_runtime, external_slot_rows,
        lowered_external_call_cells, runtime_slot_functions,
    )

    slot_functions = runtime_slot_functions(module, reachable)
    external_slot_index = {fn: index for index, fn in enumerate(slot_functions)}

    # A tensor reference kernel the module imported from authored LLVM text
    # (``binary_value``, ``binary_scalar_double``) is no lowering: its row's
    # scope derives from its callers' rows, its call sites' operand cells and
    # the kernel text's own KERNEL_SOURCE root, and its body's values are its
    # own (``emission_concordance``, "Scopes that are not lowerings").
    imported_kernels = kernel_callers(module, reachable)
    kernel_scopes: dict[str, tuple] = {}

    def recorder_for(fn: str) -> Any:
        """The recorder of ``fn``: the one already emitting it, else a new
        one (a caller's cell opened ahead of its header reuses the pending
        row when its header comes)."""

        if fn in recorders:
            return recorders[fn]
        if fn in imported_kernels:
            if fn not in kernel_scopes:
                kernel_scopes[fn] = ()      # a recursive kernel's own call
                kernel_scopes[fn] = imported_kernel_scope(
                    emission, module, fn, imported_kernels[fn], recorder_for,
                    stage=EMISSION_C,
                )
            return emission_recorder(
                emission, module.functions[fn], Backend.C_MODULE,
                stage=EMISSION_C, symbol=_c_symbol(fn),
                scope_cells=kernel_scopes[fn], local_values=True,
            )
        return emission_recorder(
            emission, module.functions[fn], Backend.C_MODULE,
            stage=EMISSION_C, symbol=_c_symbol(fn),
        )
    storage_requirements_by_function = module_storage_requirements(module)
    from .ssa_storage_requirements import (
        public_tensor_capacity_sources, owned_tensor_data_bindings,
    )
    tensor_capacity_relations = public_tensor_capacity_sources(module, function_name)
    owned_tensor_carriers = {
        (fn, binding.data_value_id): binding
        for fn in reachable
        for binding in owned_tensor_data_bindings(module, fn)
    }
    owned_tensor_results = {
        (fn, binding.tensor_id): binding
        for fn in reachable
        for binding in owned_tensor_data_bindings(module, fn)
    }
    # Computed result geometry is ordinary caller SSA. Expose those exact
    # values through the incumbent physical output/watch path; copying their
    # IDs into artifact metadata alone would leave no native-written port.
    watch = tuple(dict.fromkeys((
        *map(int, watch),
        *(value_id for relation in tensor_capacity_relations
          for value_id in (relation.output_shape_id, relation.output_count_id)),
    )))
    aggregate_abi = analyze_aggregate_abi(module, reachable)
    aggregate_calls = {
        id(record.call): record for record in aggregate_abi.calls
    }
    from .ssa_call_storage import call_array_argument_ids
    from .ssa_llvm_backend import _declared_span_rank

    call_array_ids = call_array_argument_ids(module.functions, reachable)
    storage_values = {}
    for owner in reachable:
        function = module.functions[owner]
        declared = {int(value.id): value for value in function.args}
        for block in function.blocks.values():
            for instruction in block.instrs:
                if instruction.res is not None:
                    declared.setdefault(int(instruction.res.id), instruction.res)
        storage_values[owner] = declared

    # Array arguments cross the internal ABI by address. Their physical
    # element type is therefore one call-edge contract even when semantic
    # metadata differs (notably integer-valued gather indices stored in the
    # repository's double-backed tensor arena). Propagate only an explicitly
    # authored physical dtype; scalar call edges retain the normal conversion
    # path below.
    physical_parent: dict[tuple[str, int], tuple[str, int]] = {}

    def physical_find(key: tuple[str, int]) -> tuple[str, int]:
        physical_parent.setdefault(key, key)
        if physical_parent[key] != key:
            physical_parent[key] = physical_find(physical_parent[key])
        return physical_parent[key]

    def physical_union(left: tuple[str, int], right: tuple[str, int]) -> None:
        left_root, right_root = physical_find(left), physical_find(right)
        if left_root != right_root:
            physical_parent[right_root] = left_root

    from .source_evidence_resolver import (
        PhysicalLayoutEvidence, require_physical_layout,
    )
    from .ssa_record_return_state import function_scope_of
    physical_book = (module.metadata or {}).get("identity_book")

    def authored_array_contract(value, owner: str) -> bool:
        """Whether a call operand is physically an array, not just indexed.

        Repository scalar cast helpers index their single input cell with a
        GEP.  ``call_array_argument_ids`` must conservatively notice that use,
        but it is not permission to make a bool caller cell share storage type
        with a double helper formal.  Shape/span metadata is authoritative;
        an explicit physical dtype also makes inferred array use meaningful
        for legacy rankless repository buffers.
        """

        if physical_book is not None:
            layout = require_physical_layout(
                function_scope_of(module.functions[owner]), int(value.id),
                book=physical_book,
            )
            if isinstance(layout, PhysicalLayoutEvidence):
                # An exact SSA physical scalar is not an array call edge;
                # an ABI-backed span is. Resident shape/accounting cannot
                # override either represented layout.
                return layout.storage == "span"
        accounting = dict(value.accounting or {})
        return bool(
            tuple(value.shape or ())
            or _declared_span_rank(value) > 0
            or accounting.get("program_abi_storage") == "span"
            or (
                int(value.id) in call_array_ids.get(owner, ())
                and accounting.get("physical_dtype") is not None
            )
        )

    for caller_name in reachable:
        for block in module.functions[caller_name].blocks.values():
            for instruction in block.instrs:
                if instruction.op not in {"Call", "call"}:
                    continue
                callee_name = str(instruction.attributes.get("callee") or "")
                callee = module.functions.get(callee_name)
                if callee is None or callee_name not in reachable:
                    continue
                for actual, formal in zip(instruction.args, callee.args):
                    # The caller's storage determines whether this edge
                    # aliases an array. A helper's explicit double arena
                    # must not pull a scalar bool input into that arena's
                    # physical-type component: the scalar conversion below
                    # creates a separate cell for precisely that call.
                    actual = storage_values[caller_name].get(int(actual.id), actual)
                    if authored_array_contract(actual, caller_name):
                        physical_union(
                            (caller_name, int(actual.id)),
                            (callee_name, int(formal.id)),
                        )

    explicit_physical: dict[tuple[str, int], set[str]] = {}
    scalar_physical_shortfalls: list[CEmissionShortfall] = []
    from .concordance_declarations import SSA_VALUE, SSAValueFact
    for owner in reachable:
        function = module.functions[owner]
        owner_scope = function_scope_of(function)
        values = [*function.args]
        values.extend(
            instruction.res
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        )
        for value in values:
            physical_row = (owner_scope, int(value.id))
            layout = (require_physical_layout(
                owner_scope, int(value.id), book=physical_book,
            ) if physical_book is not None else None)
            if isinstance(layout, PhysicalLayoutEvidence):
                # The rank-zero scalar's posted row owns its C width. The
                # resident accounting view cannot override this decision.
                physical_dtype = layout.physical_dtype
            else:
                recorded = (physical_book.page(SSA_VALUE).latest(physical_row)
                            if physical_book is not None else None)
                if (isinstance(recorded, SSAValueFact)
                        and recorded.storage == "scalar"
                        and recorded.rank == 0):
                    scalar_physical_shortfalls.append(CEmissionShortfall(
                        "physical_layout",
                        f"scalar-physical-layout-unproven: {owner} value "
                        f"{int(value.id)}: {getattr(layout, 'missing', 'missing_identity_book')}",
                    ))
                    continue
                # Other physical kinds retain their incumbent C contract;
                # this scalar query does not describe their layouts.
                physical_dtype = dict(value.accounting or {}).get("physical_dtype")
            if physical_dtype is None:
                continue
            explicit_physical.setdefault(
                physical_find((owner, int(value.id))), set()
            ).add(_buffer_c_type(physical_dtype))
    native_outputs = {
        fn: tuple(aggregate_abi.outputs_by_callee.get(fn, ()))
        for fn in reachable
    }
    if watch:
        root_function = module.functions[function_name]
        root_values = {int(value.id): value for value in root_function.args}
        root_values.update({
            int(instruction.res.id): instruction.res
            for block in root_function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        })
        existing_output_ids = {
            int(value.id) for value in native_outputs[function_name]
        }
        missing = [int(value_id) for value_id in watch if int(value_id) not in root_values]
        if missing:
            raise ValueError(
                f"C watch value(s) are absent from root {function_name!r}: {missing!r}"
            )
        native_outputs[function_name] = (
            *native_outputs[function_name],
            *(
                root_values[int(value_id)]
                for value_id in watch
                if int(value_id) not in existing_output_ids
            ),
        )
    span_origin: dict[tuple[str, int], tuple[str, int]] = {}
    for caller_name in reachable:
        for block in module.functions[caller_name].blocks.values():
            for instruction in block.instrs:
                if instruction.op not in {"Call", "call"}:
                    continue
                callee_name = str(instruction.attributes.get("callee") or "")
                callee = module.functions.get(callee_name)
                if callee is None:
                    continue
                for actual, formal in zip(instruction.args, callee.args):
                    key = (callee_name, int(formal.id))
                    candidate = (caller_name, int(actual.id))
                    existing = span_origin.get(key)
                    candidate_is_recursive = caller_name == callee_name
                    existing_is_recursive = (
                        existing is not None and existing[0] == callee_name
                    )
                    # A retry expressed as direct recursion passes each span
                    # formal back to itself.  That identity edge contains no
                    # storage-origin information and must never overwrite the
                    # external caller edge that reaches the root ProgramABI.
                    # Conversely, replace an earlier self-edge when an
                    # external callsite is discovered later.
                    if (
                        existing is None
                        or (existing_is_recursive and not candidate_is_recursive)
                    ):
                        span_origin[key] = candidate
    # Planned output slots cross the same physical call edge as formals: the
    # caller owns the destination storage the callee writes through.  Without
    # this edge a callee-internal value that IS a planned output (used before
    # any local definition, e.g. an in-place op slot) can never resolve its
    # extents to a public origin, and the emission dies with "no public
    # storage origin" even though the caller knows the exact runtime shape.
    for record in aggregate_abi.calls:
        for projection in record.projections:
            span_origin.setdefault(
                (record.callee, int(projection.output_id)),
                (record.caller, int(projection.value.id)),
            )

    # Ids the wrapper can actually measure at run time: root formals that
    # stay caller-owned buffers, plus the root's native outputs. An extent
    # slot registered against anything else could never be filled -- the
    # loud KeyError at execution-prepare time -- so origin resolution must
    # refuse instead of registering it.
    _root_record_parameter_ids = {
        int(value_id)
        for parameter_name, value_id in module.functions[function_name]
        .metadata.get("parameter_names", ())
        if str(parameter_name) in dict(
            module.functions[function_name].metadata.get(
                "parameter_record_abi"
            ) or {}
        )
    }

    def _root_public_ids() -> set[int]:
        from .ssa_storage_requirements import is_compiler_owned_storage

        public: set[int] = set()
        for formal in module.functions[function_name].args:
            accounting = dict(formal.accounting or {})
            if (
                int(formal.id) in _root_record_parameter_ids
                or str(formal.dtype or "").casefold() == "ssa.aggregate"
                or accounting.get("program_abi_storage") == "keyed"
                or is_compiler_owned_storage(formal)
                or accounting.get("split_from_unproven_alias") is not None
                or accounting.get("split_from_result_storage") is not None
            ):
                continue
            public.add(int(formal.id))
        for output in native_outputs.get(function_name, ()):
            accounting = dict(output.accounting or {})
            if (
                str(output.dtype or "").casefold() == "ssa.aggregate"
                or accounting.get("program_abi_storage") == "keyed"
                or int(output.id) in _root_record_parameter_ids
            ):
                # Structural values never become wrapper buffers, so an
                # extent slot keyed on one could not be filled at run time.
                continue
            public.add(int(output.id))
        return public

    root_public_ids = _root_public_ids()
    _root_value_by_id = {
        int(value.id): value
        for value in (
            *module.functions[function_name].args,
            *native_outputs.get(function_name, ()),
        )
    }

    def _trusted_declared_shape(value) -> tuple[int, ...] | None:
        """A root value's declared shape, when it IS the runtime shape.

        Rankless repository buffers are declared scalar but fed arrays;
        they always carry span/rank metadata, so a declared shape with no
        such metadata is the wrapper-enforced runtime truth.
        """

        accounting = dict(value.accounting or {})
        if (
            _declared_span_rank(value) > 0
            or int(accounting.get("program_abi_rank", 0) or 0) > 0
            or accounting.get("program_abi_storage") == "span"
        ):
            return None
        shape = tuple(value.shape or ())
        if all(isinstance(item, int) for item in shape):
            return shape
        return None
    #: value-shape transfer steps the origin walk may follow: op -> which
    #: operand carries the result's runtime shape.  These are exact by the
    #: operator contracts (elementwise repository helpers write the shape of
    #: their first tensor operand; cast_like takes the schema of the operand
    #: its attribute names).
    _SHAPE_TRANSFER_ARG0 = frozenset({
        "Cast", "cast", "unary_double", "binary_scalar_double",
        # A broadcast never shrinks its source; the consumer that demanded
        # the broadcast target combines shapes itself (see the
        # binary_double broadcast-combine below), so following the SOURCE
        # is exact.
        "broadcast_double",
    })

    def _broadcast_shapes(
        left: tuple[int, ...], right: tuple[int, ...],
    ) -> tuple[int, ...] | None:
        rank = max(len(left), len(right))
        padded_left = (1,) * (rank - len(left)) + tuple(left)
        padded_right = (1,) * (rank - len(right)) + tuple(right)
        combined: list[int] = []
        for a, b in zip(padded_left, padded_right):
            if a == b or b == 1:
                combined.append(a)
            elif a == 1:
                combined.append(b)
            else:
                return None
        return tuple(combined)

    _owner_value_index: dict[str, dict[int, Any]] = {}

    def _owner_instruction(owner: str, value_id: int):
        index = _owner_value_index.get(owner)
        if index is None:
            index = {}
            owner_function = module.functions.get(owner)
            if owner_function is not None:
                for block in owner_function.blocks.values():
                    for instruction in block.instrs:
                        if instruction.res is not None:
                            index[int(instruction.res.id)] = instruction
            _owner_value_index[owner] = index
        return index.get(int(value_id))

    def resolve_span_origin(
        owner: str, value_id: int,
    ) -> tuple[str, Any] | None:
        """Walk a value to a measurable origin.

        Returns ``("public", root_value_id)`` when a wrapper-visible buffer
        carries the runtime shape, ``("static", shape)`` when a static
        tensor descriptor terminates the walk, or ``None`` (an honest
        refusal) when neither is provable.  Edges walked: callee formal ->
        caller actual, planned output -> caller destination, the linker's
        ``ssa_call_result_from`` identity hops, and exact shape-transfer
        operators (cast_like and elementwise repository helpers).
        """

        current = (str(owner), int(value_id))
        seen: set[tuple[str, int]] = set()
        while True:
            if current in seen:
                return None
            seen.add(current)
            owner_name, vid = current
            if owner_name == function_name and vid in root_public_ids:
                root_value = _root_value_by_id.get(vid)
                if root_value is not None:
                    declared = _trusted_declared_shape(root_value)
                    if declared is not None:
                        # The wrapper enforces this shape on the fed buffer,
                        # so the extents are compile-time constants and no
                        # runtime slot is needed at all.
                        return ("static", declared)
                return ("public", vid)
            table = getattr(module, "tensor_tables", {}).get(owner_name)
            descriptor = table.by_id(vid) if table is not None else None
            if (
                descriptor is not None
                and descriptor.metadata_state == "static"
                and tuple(descriptor.shape or ())
                and all(
                    isinstance(item, int) for item in descriptor.shape
                )
            ):
                return ("static", tuple(int(item) for item in descriptor.shape))
            # The LOCAL definition is the semantic producer and is analyzed
            # first; the caller-side edge is the fallback. Consulting the
            # edge first can close a two-node loop for in-place planned
            # outputs (projection edge to the caller, identity hop straight
            # back) before the producer's shape rule is ever reached.
            instruction = _owner_instruction(owner_name, vid)
            if instruction is None:
                step = span_origin.get(current)
                if step is not None:
                    current = step
                    continue
                return None
            accounting = dict(instruction.res.accounting or {})
            hop = accounting.get("ssa_call_result_from")
            if hop:
                current = (str(hop[0]), int(hop[1]))
                continue
            operation = str(instruction.op)
            attributes = instruction.attributes or {}
            callee = str(attributes.get("callee") or "")
            if operation == "cast_like" or callee == "cast_like":
                position = int(attributes.get("target_from_operand", 1))
                if position < len(instruction.args):
                    current = (
                        owner_name, int(instruction.args[position].id),
                    )
                    continue
                return None
            if (
                operation in _SHAPE_TRANSFER_ARG0
                or callee in _SHAPE_TRANSFER_ARG0
            ) and instruction.args:
                current = (owner_name, int(instruction.args[0].id))
                continue
            extent_operand = _elementwise_extent_operand(instruction)
            if extent_operand is not None:
                # A runtime-sized elementwise result takes its extent
                # operand's extents (the planner's elementwise law).
                current = (owner_name, int(extent_operand.id))
                continue
            if (
                (operation == "binary_double" or callee == "binary_double")
                and len(instruction.args) >= 2
            ):
                # Elementwise binary: the result shape is the numpy
                # broadcast of both operand shapes -- exact even when one
                # operand was materialized by an explicit broadcast to the
                # (circular) destination shape.
                left = resolve_span_origin(
                    owner_name, int(instruction.args[0].id)
                )
                right = resolve_span_origin(
                    owner_name, int(instruction.args[1].id)
                )
                if left is None or right is None:
                    return None
                if left[0] == "static" and right[0] == "static":
                    combined = _broadcast_shapes(
                        tuple(left[1]), tuple(right[1])
                    )
                    if combined is not None:
                        return ("static", combined)
                    return None
                # Broadcasting against a scalar (or an all-ones shape) is
                # shape-identity, so a public origin on the other operand
                # carries the result's runtime shape exactly.
                for shaped, other in ((left, right), (right, left)):
                    if (
                        other[0] == "static"
                        and all(int(item) == 1 for item in other[1])
                    ):
                        return shaped
                return None
            # Local producer has no shape rule; fall back to the caller
            # edge when one exists.
            step = span_origin.get(current)
            if step is not None:
                current = step
                continue
            return None

    def public_span_value(owner: str, value_id: int) -> int | None:
        resolved = resolve_span_origin(owner, value_id)
        if resolved is None or resolved[0] != "public":
            return None
        return int(resolved[1])

    extent_order: list[tuple[int, str, int | None]] = []
    extent_slots: dict[tuple[int, str, int | None], int] = {}

    def extent_slot(
        owner: str, value_id: int, kind: str, axis: int | None,
    ) -> int | None:
        public_id = public_span_value(owner, value_id)
        if public_id is None:
            return None
        key = (public_id, str(kind), axis)
        if key not in extent_slots:
            extent_slots[key] = len(extent_order)
            extent_order.append(key)
        return extent_slots[key]
    shortfalls: list[CEmissionShortfall] = []
    shortfalls.extend(scalar_physical_shortfalls)
    for conflict in (getattr(module, "metadata", {}) or {}).get("call_result_type_conflicts", ()):
        if str(conflict["caller"]) in reachable:
            shortfalls.append(CEmissionShortfall(
                "call_result_contract", str(conflict),
            ))
    shortfalls.extend(
        CEmissionShortfall(
            "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]) + f" in {item['function']}",
        )
        for item in precision_backend_shortfalls(module, "c", reachable)
    )

    # Copy the working LLVM lane's extent ABI: only functions that consume
    # dynamic extents, and callers on paths to them, receive the hidden slot.
    from .ssa_llvm_backend import (
        _declared_span_rank, _elementwise_extent_operand, _runtime_sized_span,
        scalar_likeness,
    )

    extent_users: set[str] = {
        owner for owner in reachable
        for block in module.functions[owner].blocks.values()
        for instruction in block.instrs
        if instruction.op in {"GetElementPtr", "getelementptr"}
        and len(instruction.args) > 2
    }
    extent_users.update(
        owner for owner in reachable
        for block in module.functions[owner].blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
        and _declared_span_rank(instruction.res) > 0
        and scalar_likeness(TENSOR_OPERATION_SCALAR_SPELLING.get(
            str(instruction.op).casefold(), str(instruction.op),
        )) is not None
    )

    # Program: ``def f(x, y): return (x * y).sum()`` over runtime-sized
    # spans.  The product crosses a region boundary as a runtime-sized span:
    # its producer's caller sizes it, and its reducer counts it, from the
    # extents array, so both carry it.
    extent_users.update(
        owner for owner in reachable
        for block in module.functions[owner].blocks.values()
        for instruction in block.instrs
        if any(
            _runtime_sized_span(value)
            for value in (*instruction.args, instruction.res)
            if value is not None
        )
    )

    def _extent_needs_runtime(owner: str, instruction) -> bool:
        """Whether an ``extent`` op will read the runtime extents array.

        Mirrors (as a superset of) the dynamic determination inside the
        emission arm: a non-static descriptor, a dynamic storage
        requirement, or a symbolic source shape all resolve through
        ``extents[slot]``, so the owning function must carry the hidden
        extents parameter. A false positive only adds an unused parameter.
        """

        source = instruction.args[0]
        table = getattr(module, "tensor_tables", {}).get(owner)
        descriptor = (
            table.by_id(int(source.id)) if table is not None else None
        )
        if descriptor is not None and descriptor.metadata_state != "static":
            return True
        requirement = storage_requirements_by_function.get(owner, {}).get(
            int(source.id)
        )
        if requirement is not None and requirement.dynamic:
            return True
        return any(
            not isinstance(item, int)
            for item in tuple(source.shape or ())
        )

    extent_users.update(
        owner for owner in reachable
        for block in module.functions[owner].blocks.values()
        for instruction in block.instrs
        if str(
            instruction.attributes.get("tensor_operation")
            or instruction.op
        ) == "extent"
        and instruction.args
        and _extent_needs_runtime(owner, instruction)
    )
    growing = True
    while growing:
        growing = False
        for owner in reachable:
            if owner in extent_users:
                continue
            calls_extent_user = any(
                instruction.op in {"Call", "call"}
                and str(instruction.attributes.get("callee") or "")
                in extent_users
                for block in module.functions[owner].blocks.values()
                for instruction in block.instrs
            )
            from .c_threading import worker_targets
            calls_extent_user = calls_extent_user or any(
                target in extent_users for target in worker_targets(module, owner))
            if calls_extent_user:
                extent_users.add(owner)
                growing = True
    # Match the working LLVM module lane: internal values cross function
    # boundaries as opaque storage addresses. Concrete C widths are selected
    # only by the operation that loads from or stores to an address.
    def solved_buffer_type(owner: str, value) -> str:
        """Map the working LLVM backend's authored storage-width contract."""

        value = storage_values.get(owner, {}).get(int(value.id), value)
        if str(value.dtype) == "ptr" and (
            (value.accounting or {}).get("heap_owner")
            or (value.accounting or {}).get("heap_element_dtype") is not None
        ):
            # The owned concat result is a pointer CELL. Its int64 physical
            # element contract describes the allocated rows, not the cell's
            # native value type. The incumbent heap ABI keeps that distinction
            # in _value_llvm_type; a numeric physical-component width must not
            # turn its void* value into an int64 value at the public boundary.
            from .ssa_llvm_backend import _value_llvm_type

            return c_lane_storage_for_llvm_type(_value_llvm_type(value))
        physical = explicit_physical.get(
            physical_find((str(owner), int(value.id))), set()
        )
        if len(physical) == 1:
            return next(iter(physical))
        if len(physical) > 1 and os.environ.get("TURING_DEBUG_PHYSICAL"):
            root = physical_find((str(owner), int(value.id)))
            members = sorted(
                key for key in physical_parent
                if physical_find(key) == root
            )
            print(
                f"DEBUG-PHYSICAL conflict owner={owner} value={int(value.id)} "
                f"types={sorted(physical)} members={members[:24]}",
                file=sys.stderr, flush=True,
            )
        # The repository's pointer-array helper ABI is structural storage,
        # not an undeclared scalar dtype. Its slot is a double pointer and
        # must be handled before consulting a numeric LLVM width.
        if str(value.dtype).casefold() == "ptrptr_float64":
            return "double *"
        from .ssa_llvm_backend import _value_llvm_type

        llvm_type = _value_llvm_type(value)
        # uint64 and int64 share LLVM i64, but not the C value domain.
        # The native uint64 Add(2**53+1, 0) audit must retain its declaring
        # dtype after width settlement; reversing i64 alone loses signedness.
        declared = resolve_dtype(str((value.accounting or {}).get(
            "physical_dtype") or _settled_dtype(
                value.dtype, value.id, "SSAValue.dtype")).casefold())
        if declared is not None and declared.llvm_type == llvm_type:
            return declared.c_storage_type
        return c_lane_storage_for_llvm_type(llvm_type)

    def solved_buffer_dtype(owner: str, value, held: str) -> str:
        value = storage_values.get(owner, {}).get(int(value.id), value)
        if str(value.dtype) == "ptr" and held == dtype_layout("ptr").c_storage_type:
            return "ptr"
        if str(value.dtype).casefold() == "ptrptr_float64":
            return "ptrptr_float64"
        # bool and uint8 share uint8_t memory but different public value
        # classes. Preserve the declaring record, not a reverse C lookup.
        layout = resolve_dtype(str((value.accounting or {}).get(
            "physical_dtype") or _settled_dtype(
                value.dtype, value.id, "SSAValue.dtype")).casefold())
        if layout is not None and layout.c_storage_type == held:
            return layout.name
        return _dtype_for_c_storage(held)

    # Internal repository functions publish through caller-owned output
    # storage, exactly like the LLVM module lane. Authored scalar-return C
    # kernels remain external call targets and keep their own signatures.
    function_return_types = {fn: "void" for fn in reachable}

    precision_present = False
    prototypes: list[str] = []
    # A fault exit leaves the whole SSA call chain (ssa_fault_exits).
    from .ssa_fault_exits import (
        fault_exit_functions as _fault_exit_functions,
        propagates_fault_after_call as _propagates_fault_after_call,
    )
    fault_exits = _fault_exit_functions(module)
    definitions: list[str] = []
    # Outlined deployment lanes (deployment_outlining.py) become native span
    # deploys on the persistent turing_pool. Support text is collected here:
    # ctx typedefs and trampoline prototypes precede the function prototypes,
    # trampoline bodies follow the definitions, and the emitted parent keeps
    # its serial loop as the always-correct fallback.
    deployment_support: list[str] = []
    deployment_trampolines: list[str] = []
    pooled_regions: list[tuple[str, int]] = []
    linked_llvm: list[tuple[str, str]] = []
    linked_libraries: list[tuple[str, str]] = []
    linked_objects = []
    needs_validation_runtime = exception_runtime_required
    thread_support: list[str] = []
    thread_trampolines: list[str] = []
    thread_site_count = 0
    effect_guard_used = [False]
    deployment_outlines = {
        key: record
        for key, record in (
            (module.metadata or {}).get("deployment_outlines", {}).items()
        )
    }
    from .compute_lane import compute_lanes
    lane_records = compute_lanes(module) if gl_lanes else {}
    gl_dispatched_lanes: list[Any] = []

    for fn in reachable:
        function = module.functions[fn]
        function_return_type = function_return_types[fn]
        tensor_table = getattr(module, "tensor_tables", {}).get(fn)
        sequence_table = getattr(module, "sequence_tables", {}).get(fn)
        formal_ids = {int(value.id) for value in function.args}
        formal_values_by_id = {
            int(value.id): value for value in function.args
        }
        values_by_id = {int(value.id): value for value in function.args}
        values_by_id.update({
            int(instruction.res.id): instruction.res
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        })
        producers_by_id = {
            int(instruction.res.id): instruction
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        frame_allocations: list[tuple[str, str, int]] = []
        tensor_storage_cells = set()
        owns_threads = any(i.op == "ThreadCreate" for b in function.blocks.values() for i in b.instrs)
        owns_sync = any(i.op in {"MutexCreate", "WaitQueueCreate", "LatchCreate", "BarrierCreate"} for b in function.blocks.values() for i in b.instrs)

        def activation_array(element_type: str, count: int) -> str:
            """Spell LLVM's per-activation alloca as owned C storage."""

            name = f"frame_storage_{len(frame_allocations)}"
            frame_allocations.append((
                element_type, name, max(1, int(count)),
            ))
            return name

        def runtime_activation_array(element_type: str, count: str) -> str:
            """Owned C storage whose element count is read at run time."""

            if cuda_device:
                raise ValueError(f"CUDA device frame requires fixed storage in {fn}")
            name = f"frame_storage_{len(frame_allocations)}"
            frame_allocations.append((
                element_type, name,
                f"((size_t)({count}) > 0 ? (size_t)({count}) : 1)",
            ))
            return name

        token_value_ids = {
            int(value.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.attributes.get("string_compare")
            for value in instruction.args
        } | {
            int(instruction.res.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if str(instruction.op) == "string_token"
            and instruction.res is not None
        }

        aggregate_constant_types: dict[int, str] = {}
        constant_uses: dict[int, list[tuple]] = {}
        for block in function.blocks.values():
            for consumer in block.instrs:
                for position, argument in enumerate(consumer.args):
                    constant_uses.setdefault(int(argument.id), []).append((consumer, position))
        for block in function.blocks.values():
            for instruction in block.instrs:
                result = instruction.res
                payload = instruction.attributes.get("value")
                if (instruction.op != "Const" or result is None
                        or str(result.dtype) != "ssa.aggregate"
                        or not isinstance(payload, (tuple, list))):
                    continue
                uses = constant_uses.get(int(result.id), ())
                if not uses or not all(
                    consumer.op in {"GetElementPtr", "getelementptr"} and position == 0
                    for consumer, position in uses
                ):
                    continue
                try:
                    members = _flatten_numeric_aggregate(payload)
                except TypeError:
                    continue
                kinds = {"bool" if type(item) is bool
                         else "int64" if type(item) is int
                         else "float64" if type(item) is float else None
                         for item in members}
                dtype = (next(iter(kinds)) if len(kinds) == 1 else
                         "int64" if kinds == {"bool", "int64"} else None)
                if dtype is not None:
                    # A specialized iterable Const is a structural handle,
                    # not an array of void pointers. Its exact numeric payload
                    # owns the element type, as in the LLVM Const path. Keep
                    # this view for both initialization and GEP stride.
                    aggregate_constant_types[int(result.id)] = _buffer_c_type(dtype)

        def buffer_type(value) -> str:
            if int(value.id) in token_value_ids:
                return "int64_t"
            if int(value.id) in aggregate_constant_types:
                return aggregate_constant_types[int(value.id)]
            return solved_buffer_type(fn, value)

        def carried_type(value) -> str:
            depth = _pointer_value_depth(value)
            if depth == 2:
                return "double **"
            if depth == 1:
                return "double *"
            return buffer_type(value)

        def storage_expression(value, address: str, owner: str | None = None) -> str:
            # ``owner`` names the function whose id space ``value`` lives
            # in. A callee's output is typed in the callee: its id can name
            # an unrelated value of the caller (issue 0312db00, corpus c795).
            if _pointer_value_depth(value) > 0:
                return f"(({carried_type(value)})({address}))"
            held = (
                buffer_type(value) if owner is None
                else solved_buffer_type(owner, value)
            )
            if _declared_span_rank(value) > 0 or tuple(value.shape or ()):
                return f"(({held} *)({address}))"
            return f"(*(({held} *)({address})))"

        # Match the working LLVM module lane: every semantic input and output
        # crosses an internal call boundary as an opaque storage pointer.
        parameters = [
            f"void *v{formal.id}" for formal in function.args
        ]
        output_destinations: dict[int, str] = {}
        for output in native_outputs[fn]:
            output_id = int(output.id)
            if output_id in formal_ids:
                output_destinations[output_id] = f"v{output_id}"
                continue
            destination = f"out{output_id}"
            output_destinations[output_id] = destination
            parameters.append(f"void *{destination}")
        if fn in extent_users:
            parameters.append("long long *extents")
        header = (
            f"{function_qualifier} {function_return_type} {_c_symbol(fn)}("
            + ", ".join(parameters) + ") {"
        )
        recorder = recorders[fn] = recorder_for(fn)
        recorder.header(header, args=function.args)
        section = (native_sections or {}).get(fn)
        if section is not None:
            from .c_shell_sections import validate_section
            validate_section(module, function_name, fn, section)
        piece = section.piece if section is not None else function.metadata.get("llvm_piece")
        if piece:
            symbol = str(piece["symbol"])
            output_values_by_id = {
                int(output.id): output for output in native_outputs[fn]
            }
            slots: list[str] = []
            for value_id in piece["buffer_order"]:
                value_id = int(value_id)
                if value_id in formal_ids:
                    slots.append(f"v{value_id}")
                elif value_id in output_destinations:
                    slots.append(output_destinations[value_id])
                else:
                    shortfalls.append(CEmissionShortfall(
                        "Call", f"LLVM piece {symbol!r} buffer {value_id} is "
                        f"neither a formal nor an output of {fn}"))
                    slots.append("NULL")
            extent_values: list[str] = []
            for value_id, kind, axis in piece["extent_order"]:
                value = formal_values_by_id.get(int(value_id)) or output_values_by_id.get(int(value_id))
                shape = tuple(int(n) for n in (getattr(value, "shape", None) or ()))
                if kind in {"numel", "element_count"}:
                    count = 1
                    for n in shape:
                        count *= n
                    extent_values.append(str(count))
                elif kind == "rank":
                    extent_values.append(str(len(shape)))
                elif kind in {"dim", "shape"} and axis is not None and axis < len(shape):
                    extent_values.append(str(shape[axis]))
                else:
                    shortfalls.append(CEmissionShortfall(
                        "Call", f"LLVM piece {symbol!r} extent {(value_id, kind, axis)!r} "
                        f"is not static in {fn}"))
                    extent_values.append("0")
            runtime_slot = piece.get("binding") == "runtime-slot"
            if runtime_slot:
                if function_return_type != "void":
                    shortfalls.append(CEmissionShortfall(
                        "Call", f"external {piece['external']!r} leaf returns "
                        f"{function_return_type}, not through its buffers"))
                call_lines = c_slot_call(name, external_slot_index[fn])
            else:
                extern_line = f"extern void {symbol}(void **buffers, int32_t *extents);"
                if extern_line not in prototypes:
                    prototypes.append(extern_line)
                    recorder.unit(UnitKind.PROTOTYPE, extern_line, spelling=symbol)
                if piece.get("linked_objects"):
                    linked_objects.extend(tuple(row) for row in piece["linked_objects"])
                    needs_validation_runtime |= bool(piece.get("needs_validation_runtime"))
                else:
                    linked_llvm.append((symbol, str(piece["llvm_ir"])))
                    linked_libraries.append((symbol, str(piece.get("library_path") or "")))
                call_lines = [f"    {symbol}(piece_buffers, piece_extents);"]
            shim = [
                *([f"    /* {section.backend} compute section; orchestration remains C. */"]
                  if section is not None else []),
                f"    void *piece_buffers[{max(len(slots), 1)}] = {{"
                + ", ".join(slots or ["NULL"]) + "};",
                f"    int32_t piece_extents[{max(len(extent_values), 1)}] = {{"
                + ", ".join(extent_values or ["0"]) + "};",
                *call_lines,
            ]
            prototypes.append(
                f"{function_qualifier} {function_return_type} {_c_symbol(fn)}("
                + ", ".join(parameters) + ");"
            )
            recorder.unit(
                UnitKind.PROTOTYPE, prototypes[-1], spelling=_c_symbol(fn),
            )
            recorder.unit(
                UnitKind.CALL, "\n".join(shim),
                args=(*function.args, *native_outputs[fn]), spelling=symbol,
                # A slot call is the emission of every lowered call of this
                # external leaf: DERIVED from their ``external_call_lowering``
                # rows (which derive from the symbolic callsite rows).
                extra_cells=((section.receipt,) if section is not None else (
                    lowered_external_call_cells(emission, leaf=str(piece.get("leaf") or fn))
                    if runtime_slot else ())),
            )
            recorder.unit(UnitKind.RETURN, "}")
            definitions.append("\n".join((
                header,
                *shim,
                "}",
            )))
            if fn != function_name:
                recorder.finish(definitions[-1])
            else:
                root_definition = definitions[-1]
            continue
        body: list[str] = []
        span = recorder.span(body)
        expressions: dict[int, str] = {
            int(formal.id): storage_expression(formal, f"v{formal.id}")
            for formal in function.args
        }
        addresses: dict[int, str] = {
            int(formal.id): f"v{formal.id}"
            for formal in function.args
        }
        # Integer ids preserve authored identity and may therefore occur on
        # distinct SSAValue objects in different conditional versions.  Keep
        # exact-object bindings for values whose native storage is known here;
        # edge copies must not let a later same-id projection shadow a Phi.
        object_expressions: dict[int, str] = {
            id(formal): expressions[int(formal.id)]
            for formal in function.args
        }
        object_addresses: dict[int, str] = {
            id(formal): addresses[int(formal.id)]
            for formal in function.args
        }
        address_buffer_types: dict[int, str] = {
            int(formal.id): buffer_type(formal)
            for formal in function.args
        }
        # Element type belongs to the addressed storage, not to the value a
        # later Load happens to produce.  Fortran indexes the typed
        # collection and lets assignment convert to the result; LLVM carries
        # the same fact in span_address_types.  Retain it here so an i64
        # induction/result cannot turn an address into an i32 shape vector
        # into an eight-byte read (or write only half of a double slot).
        address_element_types: dict[int, str] = {}
        freshened_synthetic_ids = {
            int(original_id): int(freshened_id)
            for original_id, freshened_id in function.metadata.get(
                "freshened_synthetic_value_ids", ()
            )
        }
        expressions.update({
            int(output.id): storage_expression(
                output, output_destinations[int(output.id)]
            )
            for output in native_outputs[fn]
        })
        addresses.update({
            int(output.id): output_destinations[int(output.id)]
            for output in native_outputs[fn]
        })
        locally_defined_objects = {
            id(instruction.res)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        for output in native_outputs[fn]:
            if id(output) in locally_defined_objects:
                # A returned value remains a local SSA definition until Ret
                # publishes it.  Binding that exact object to outN here makes
                # an earlier internal consumer read the caller's stale output
                # buffer even after expressions[N] has advanced to tN.
                continue
            object_expressions[id(output)] = expressions[int(output.id)]
            object_addresses[id(output)] = addresses[int(output.id)]
        address_buffer_types.update({
            int(output.id): _value_buffer_c_type(output)
            for output in native_outputs[fn]
        })
        # Compiler-frame storage is an allocation declaration, not an SSA
        # computation.  Planned regions may be its first textual consumer,
        # so no defining instruction or formal exists to seed ``addresses``.
        # Materialize the declared activation slot here, from the same
        # backend-neutral storage requirement used for tensor temporaries.
        # This is the C spelling of LLVM's entry-block alloca and keeps the
        # one physical sequence/tensor arena named by the concordance.
        compiler_frame_values: dict[int, object] = {}
        for block in function.blocks.values():
            for instruction in block.instrs:
                for value in instruction.args:
                    accounting = dict(value.accounting or {})
                    if (
                        str(accounting.get("compiler_frame_storage") or "")
                        == str(fn)
                    ):
                        compiler_frame_values.setdefault(int(value.id), value)
        for value_id, value in compiler_frame_values.items():
            if value_id in addresses:
                continue
            requirement = storage_requirements_by_function.get(fn, {}).get(
                value_id
            )
            shape = tuple(value.shape or ())
            if (requirement is not None and requirement.dynamic
                    and requirement.element_count is None
                    and _runtime_sized_span(value)):
                # arange -> cast -> sum: the projected dynamic outputs
                # have no pre-call capacity. Empty display shape cannot
                # authorize a one-cell compiler frame for a runtime span.
                shortfalls.append(CEmissionShortfall(
                    "compiler_frame_storage",
                    f"dynamic tensor %t{value_id} has no native "
                    f"activation-storage capacity in {fn}",
                ))
                continue
            element_count = (
                int(requirement.element_count)
                if requirement is not None
                and requirement.element_count is not None
                else math.prod(shape) if shape else 1
            )
            storage = activation_array(buffer_type(value), element_count)
            addresses[value_id] = storage
            expressions[value_id] = (
                storage
                if (value.accounting or {}).get("sequence_arena")
                else storage_expression(value, storage)
            )
            object_addresses[id(value)] = storage
            object_expressions[id(value)] = expressions[value_id]
            address_buffer_types[value_id] = buffer_type(value)
        local_tensor_declarations: list[str] = []
        if tensor_table is not None:
            for descriptor in tensor_table.tensors.values():
                value_id = int(descriptor.data_value_id)
                if (
                    value_id in expressions
                    or descriptor.storage != "temporary"
                    or not descriptor.owns_allocation
                ):
                    continue
                declared_value = values_by_id.get(value_id)
                if declared_value is None:
                    # Tensor-table planning may retain an arena descriptor
                    # whose SSA value was eliminated. LLVM allocates values
                    # on demand, so an unreferenced descriptor owns nothing.
                    continue
                producer = producers_by_id.get(value_id)
                owned_carrier = owned_tensor_carriers.get((fn, value_id))
                if owned_carrier is not None:
                    if owned_carrier.inherited:
                        # Program: root reads make(count)'s owned arena from
                        # the aggregate's pointer cell.  This Load is the
                        # booked data carrier; the source Call already owns
                        # and allocates the arena.  Treating the Load as an
                        # unallocated dynamic temporary demanded a second
                        # activation buffer.  Its inherited return receipt
                        # proves the one physical carrier and owner.
                        if (
                            owned_carrier.tensor_id == int(descriptor.tensor_id)
                            and descriptor.heap_owner_value_id
                            == owned_carrier.owner_value_id
                            and producer is not None
                            and producer.op == "Load"
                            and producer.attributes.get("source_owned_carrier")
                            and producer.res is not None
                            and int(producer.res.id) == value_id
                            and str(producer.res.dtype) == "ptr"
                            and owned_carrier.proof_cells
                        ):
                            tensor_storage_cells.update(owned_carrier.proof_cells)
                            continue
                        shortfalls.append(CEmissionShortfall(
                            "temporary",
                            f"inherited owned tensor %t{value_id} has no exact "
                            f"loaded pointer carrier in {fn}",
                        ))
                        continue
                    # The broadcast temporary has a distinct logical tensor
                    # and data carrier. Its audited owned-heap Alloca creates
                    # the runtime arena; a static activation buffer would
                    # duplicate that storage and a dynamic-buffer refusal
                    # would ignore the actual producer.
                    if (
                        owned_carrier.tensor_id == int(descriptor.tensor_id)
                        and descriptor.heap_owner_value_id
                        == owned_carrier.owner_value_id
                        and producer is not None
                        and producer.op == "Alloca"
                        and producer.attributes.get("allocation_kind")
                        == "owned_heap"
                        and len(producer.args) == 2
                        and int(producer.args[0].id)
                        == owned_carrier.count_value_id
                        and int(producer.args[1].id)
                        == owned_carrier.owner_value_id
                    ):
                        tensor_storage_cells.update(owned_carrier.proof_cells)
                        continue
                if (
                    producer is not None
                    and str(
                        producer.attributes.get("tensor_operation")
                        or producer.op
                    ) == "extent"
                ):
                    # Extent results are scalar metadata values.  They are
                    # emitted directly by the extent arm below and must not
                    # inherit a temporary tensor allocation merely because
                    # their producer retains the generic repository Call
                    # handler.
                    continue
                if descriptor.metadata_state != "static":
                    # Runtime metadata may stay dynamic while the storage
                    # ARENA is still statically bounded: the requirements
                    # solver aggregates every real call-site binding and is
                    # the authority on the byte obligation.  Semantic shape
                    # keeps flowing through the extents machinery; only the
                    # allocation uses the proven bound.
                    requirement = storage_requirements_by_function.get(
                        fn, {}
                    ).get(value_id)
                    if (
                        requirement is not None
                        and not requirement.dynamic
                        and requirement.element_count
                    ):
                        element_type = buffer_type(declared_value)
                        storage = activation_array(
                            element_type, int(requirement.element_count)
                        )
                        expressions[value_id] = storage
                        addresses[value_id] = storage
                        continue
                    shortfalls.append(CEmissionShortfall(
                        "temporary",
                        f"dynamic temporary %t{value_id} has no native "
                        f"activation-storage contract in {fn}",
                    ))
                    continue
                count = descriptor.static_element_count
                if count is None:
                    continue
                requirement = storage_requirements_by_function.get(
                    fn, {}
                ).get(value_id)
                if (
                    requirement is not None
                    and requirement.element_count is not None
                ):
                    count = max(count, requirement.element_count)
                element_type = buffer_type(declared_value)
                storage = activation_array(element_type, count)
                expressions[value_id] = storage
                addresses[value_id] = storage
        # Explicit output-pointer helpers consume their destination as an
        # argument. Private results therefore need storage before arguments
        # are rendered, including representation-conversion temporaries.
        for block in function.blocks.values():
            for instruction in block.instrs:
                position = instruction.attributes.get("ssa_output_argument")
                if (instruction.op not in {"Call", "call"}
                        or position is None or instruction.res is None
                        or not 0 <= int(position) < len(instruction.args)):
                    continue
                output = instruction.args[int(position)]
                value_id = int(output.id)
                if value_id != int(instruction.res.id) or value_id in addresses:
                    continue
                shape = tuple(output.shape or ())
                if any(not isinstance(extent, int) or extent < 0 for extent in shape):
                    shortfalls.append(CEmissionShortfall(
                        "call_output_storage",
                        f"explicit output %t{value_id} has no static storage bound in {fn}",
                    ))
                    continue
                element_type = buffer_type(output)
                if shape:
                    storage = activation_array(element_type, math.prod(shape))
                    expressions[value_id] = storage
                    addresses[value_id] = storage
                else:
                    storage = f"helperout{value_id}"
                    local_tensor_declarations.append(f"    {element_type} {storage};")
                    expressions[value_id] = storage
                    addresses[value_id] = f"&{storage}"
                address_buffer_types[value_id] = element_type
        # Aggregate projections may be consumed in a merge/header block that
        # is emitted textually before the branch/body containing their Call.
        # Allocate each call-output slot in the function frame up front and
        # bind all projection aliases now; block traversal order must not
        # decide whether a valid SSA value exists.
        aggregate_projection_storage: dict[
            tuple[int, int], tuple[str, str]
        ] = {}
        owned_tensor_projection_sources = []
        for record in aggregate_abi.calls:
            if record.caller != fn or record.callee not in native_outputs:
                continue
            for slot, output in enumerate(native_outputs[record.callee]):
                projections = tuple(
                    projection for projection in record.projections
                    if int(projection.output_id) == int(output.id)
                )
                if not projections:
                    continue
                sparse_output_formal = (
                    int(output.id) in {
                        int(formal.id)
                        for formal in module.functions[record.callee].args
                    }
                    and int(output.id) not in tuple(map(
                        int, record.call.attributes.get("callee_input_ids", ()),
                    ))
                ) if record.call.attributes.get("callee_input_ids") is not None else False
                inout_source = next((
                    int(projection.value.id)
                    for projection in projections
                    if formal_values_by_id.get(
                        int(projection.value.id)
                    ) is projection.value
                ), None)
                if inout_source is None:
                    inout_source = next((
                    int(source_id)
                    for projection in projections
                    for source_id in ((projection.value.accounting or {}).get(
                        "source_value_id"
                    ),)
                    if (
                        (projection.value.accounting or {}).get(
                            "ssa_inout_write_version"
                        )
                        and source_id is not None
                        and int(source_id) in formal_ids
                    )
                    ), None)
                existing = None if inout_source is not None else next((
                    int(projection.value.id)
                    for projection in projections
                    if (
                        int(projection.value.id) in output_destinations
                        or (
                            int(projection.value.id) in addresses
                            and int(projection.value.id) not in formal_ids
                        )
                    )
                ), None)
                if inout_source is not None:
                    projected_address = addresses[inout_source]
                    projected_expression = expressions[inout_source]
                elif existing is not None:
                    projected_address = addresses[existing]
                    projected_expression = expressions.get(
                        existing,
                        projected_address
                        if tuple(output.shape or ())
                        else storage_expression(
                            output, projected_address, record.callee
                        ),
                    )
                else:
                    first_result_id = int(projections[0].value.id)
                    local_name = f"callout{first_result_id}_{slot}"
                    # The callee's output is typed under the CALLEE: its id
                    # is the callee's, and the caller may own an unrelated
                    # value with the same number (a bool region output
                    # typed a double callee result as one byte).
                    element_type = solved_buffer_type(record.callee, output)
                    # An omitted output formal is a physical destination,
                    # while the caller's exact projection declares its extent.
                    # The imported top-k formals are shape-generic; allocating
                    # from that empty formal shape would make a two-element
                    # caller projection a one-element buffer.
                    projection_shapes = {
                        tuple(projection.value.shape or ())
                        for projection in projections
                    }
                    if sparse_output_formal and len(projection_shapes) != 1:
                        shortfalls.append(CEmissionShortfall(
                            "Call", f"aggregate output {output.id} in {fn} "
                            "has conflicting caller projection extents",
                        ))
                        continue
                    shape = (
                        next(iter(projection_shapes))
                        if sparse_output_formal else tuple(output.shape or ())
                    )
                    owned_carrier = owned_tensor_carriers.get(
                        (record.callee, int(output.id))
                    )
                    from .identity_concordance import identity_book
                    projection_bindings = tuple(
                        owned_tensor_results.get((fn, int(projection.value.id)))
                        for projection in projections
                    )
                    inherited_projection = None
                    inherited_semantic_projection = None
                    if any(binding is not None for binding in projection_bindings):
                        # The native named output formal belongs to the
                        # imported kernel. Its exact aggregate projection is
                        # the caller's logical tensor; that tensor's audited
                        # owned binding names the arena the kernel writes.
                        # Reading the callee formal as the storage key lost
                        # the two runtime topk arenas and demanded a second
                        # caller allocation without an element-count origin.
                        inherited_callers = tuple(
                            binding for binding in projection_bindings
                            if binding is not None and binding.inherited
                        )
                        if (owned_carrier is not None and owned_carrier.inherited
                                and len(inherited_callers) == 1
                                and record.call.res is not None):
                            # A source Call transfers one arena through a
                            # pointer output cell. The callee's loaded ptr
                            # and the caller's later loaded ptr are different
                            # SSA values; this exact receipt joins them.
                            from .concordance_declarations import (
                                TENSOR_SOURCE_OWNED_RETURN,
                            )
                            from .ssa_record_return_state import function_scope_of, source_owned_result_position

                            source_owned = owned_carrier
                            caller_owned = inherited_callers[0]
                            authored_position = source_owned_result_position(
                                record.call, source_owned.tensor_id, caller_owned.tensor_id,
                            )
                            semantic_projections = tuple(
                                projection for projection in projections
                                if int(projection.value.id) == caller_owned.tensor_id
                            )
                            carrier_projections = tuple(
                                projection for projection in projections
                                if int(projection.value.id) == caller_owned.data_value_id
                            )
                            owned_page = identity_book(module).page(
                                TENSOR_SOURCE_OWNED_RETURN,
                            )
                            matches = []
                            for relation_row in owned_page.rows():
                                if relation_row[:4] != (
                                    function_scope_of(function), fn,
                                    int(record.call.res.id), record.callee,
                                ):
                                    continue
                                relation = owned_page.latest(relation_row)
                                if (
                                    int(relation_row[4]) == source_owned.tensor_id
                                    and tuple(relation) == (
                                        source_owned.data_value_id,
                                        source_owned.owner_value_id,
                                        caller_owned.data_value_id,
                                        caller_owned.owner_value_id,
                                        caller_owned.tensor_id,
                                        source_owned.count_value_id,
                                        source_owned.element_dtype,
                                    )
                                    and caller_owned.element_dtype
                                        == source_owned.element_dtype
                                    and len(semantic_projections)
                                        == len(carrier_projections) == 1
                                    and semantic_projections[0].position
                                        == carrier_projections[0].position == authored_position
                                    and semantic_projections[0].address
                                        is carrier_projections[0].address
                                ):
                                    matches.append(identity_book(module).latest_ref(
                                        TENSOR_SOURCE_OWNED_RETURN, relation_row,
                                    ))
                            if (len(matches) == 1
                                    and matches[0] in source_owned.proof_cells
                                    and matches[0] in caller_owned.proof_cells):
                                inherited_projection = matches[0]
                                inherited_semantic_projection = semantic_projections[0]
                                owned_carrier = caller_owned
                        if (inherited_projection is None
                                and (not sparse_output_formal
                                     or any(binding is None for binding in projection_bindings)
                                     or len({binding.cell for binding in projection_bindings}) != 1
                                     or owned_carrier is not None)):
                            shortfalls.append(CEmissionShortfall(
                                "Call", f"aggregate output {output.id} in {fn} "
                                "has conflicting owned projection storage",
                            ))
                            continue
                        if inherited_projection is None:
                            owned_carrier = projection_bindings[0]
                        from .ssa_record_return_state import ssa_value_identity_cell
                        native_cell = ssa_value_identity_cell(
                            module.functions[record.callee], int(output.id),
                            book=identity_book(module),
                        )
                        native_fact = (None if native_cell is None else
                                       identity_book(module).page(native_cell.page).cell(
                                           native_cell.row, native_cell.column))
                        if (native_fact is None
                                or native_fact.physical_dtype != (
                                    "ptr" if inherited_projection is not None
                                    else owned_carrier.element_dtype
                                )):
                            shortfalls.append(CEmissionShortfall(
                                "Call", f"aggregate output {output.id} in {fn} "
                                "disagrees with owned projection element type",
                            ))
                            continue
                        tensor_storage_cells.add(native_cell)
                    if owned_carrier is not None:
                        # A computed tensor's owned allocation lives behind
                        # its pointer carrier. The caller allocates one
                        # pointer cell, not an element buffer of logical rank.
                        shape = ()
                        tensor_storage_cells.update(owned_carrier.proof_cells)
                        owned_tensor_projection_sources.extend(
                            (projection.value, owned_carrier)
                            for projection in (
                                (inherited_semantic_projection,)
                                if inherited_semantic_projection is not None
                                else projections
                            )
                        )
                    # Guarded topk returns a runtime logical count, while its
                    # exact output-capacity receipt bounds allocation by the
                    # input span. This is already a storage requirement; do
                    # not demand the output count before the Call computes it.
                    from .concordance_declarations import TENSOR_OUTPUT_CAPACITY_BOUND
                    from .identity_concordance import identity_book
                    from .ssa_record_return_state import function_scope_of
                    capacity_owner = fn if sparse_output_formal else record.callee
                    capacity_id = (int(projections[0].value.id)
                                   if sparse_output_formal else int(output.id))
                    capacity = identity_book(module).page(TENSOR_OUTPUT_CAPACITY_BOUND).latest((
                        function_scope_of(module.functions[capacity_owner]), capacity_id,
                    ))
                    capacity_count = (math.prod(capacity.capacity_shape)
                                      if capacity is not None and capacity.capacity_shape
                                      else None)
                    runtime_slot = (
                        extent_slot(
                            fn if sparse_output_formal else record.callee,
                            int(projections[0].value.id) if sparse_output_formal
                            else int(output.id),
                            "element_count", None,
                        )
                        if owned_carrier is None and capacity_count is None
                        and not shape and _runtime_sized_span(
                            projections[0].value if sparse_output_formal
                            else output
                        ) else None
                    )
                    if (owned_carrier is None and capacity_count is None
                            and not shape and runtime_slot is None
                            and (_runtime_sized_span(output)
                                 or any(_runtime_sized_span(projection.value)
                                        for projection in projections))):
                        shortfalls.append(CEmissionShortfall(
                            "Call", f"aggregate output {output.id} in {fn} "
                            "has no exact caller element-count storage origin",
                        ))
                        continue
                    if projection_bindings and all(
                        binding is owned_carrier for binding in projection_bindings
                    ) and owned_carrier is not None:
                        if inherited_projection is not None:
                            # The caller carrier Load follows this Call. Its
                            # value cannot be passed back as the Call's output
                            # destination before it exists. Allocate the
                            # single pointer cell that the Call writes.
                            local_tensor_declarations.append(
                                f"    void *{local_name} = NULL;"
                            )
                            projected_expression = local_name
                            projected_address = f"&{local_name}"
                            tensor_storage_cells.add(inherited_projection)
                        else:
                            # Alloca emits this arena before the native Call;
                            # the aggregate projection is that same pointer.
                            projected_expression = f"t{owned_carrier.data_value_id}"
                            projected_address = projected_expression
                    elif capacity_count is not None and owned_carrier is None:
                        storage = activation_array(element_type, capacity_count)
                        projected_expression = storage
                        projected_address = storage
                    elif runtime_slot is not None:
                        # A runtime-sized span result is owned storage of
                        # its element count, never one scalar slot.
                        storage = runtime_activation_array(
                            element_type, f"extents[{runtime_slot}]",
                        )
                        projected_expression = storage
                        projected_address = storage
                    elif shape:
                        count = math.prod(shape)
                        requirement = storage_requirements_by_function.get(
                            record.callee, {}
                        ).get(int(output.id))
                        if (
                            requirement is not None
                            and requirement.element_count is not None
                        ):
                            count = max(count, requirement.element_count)
                        storage = activation_array(element_type, count)
                        projected_expression = storage
                        projected_address = storage
                    else:
                        local_tensor_declarations.append(
                            f"    {element_type} {local_name};"
                        )
                        projected_expression = local_name
                        projected_address = f"&{local_name}"
                aggregate_projection_storage[
                    (id(record.call), int(output.id))
                ] = (projected_expression, projected_address)
                for projection in projections:
                    projection_id = int(projection.value.id)
                    object_expressions[id(projection.value)] = projected_expression
                    object_addresses[id(projection.value)] = projected_address
                    # Planner/callee namespaces may reuse an integer id that
                    # is already one of this function's native output ports.
                    # That port's caller-owned destination is authoritative;
                    # a later aggregate record must not rebind it to another
                    # projection's slot merely because their integers match.
                    if (
                        projection_id in output_destinations
                        or projection_id in formal_ids
                    ):
                        continue
                    expressions[projection_id] = projected_expression
                    addresses[projection_id] = projected_address
                    address_buffer_types[projection_id] = solved_buffer_type(record.callee, output)
        integer_ids = {
            int(formal.id) for formal in function.args
            if _is_integer_dtype(formal.dtype)
        }
        phi_declarations: dict[int, str] = {}
        phi_buffer_types: dict[int, str] = {}
        span_phi_ids: set[int] = set()
        for block in function.blocks.values():
            for instruction in block.instrs:
                if str(instruction.op) in {"Phi", "phi"} and instruction.res is not None:
                    result_id = int(instruction.res.id)
                    kind = buffer_type(instruction.res)
                    phi_buffer_types[result_id] = kind
                    if tuple(instruction.res.shape or ()) or _declared_span_rank(instruction.res) > 0:
                        # Array SSA values denote spans. A merge selects the
                        # incoming storage, not its first scalar element.
                        span_phi_ids.add(result_id)
                        kind += " *"
                    phi_declarations[result_id] = kind
        # Every Phi declaration is function-scoped and every incoming edge may
        # reference another Phi in a loop/conditional cycle. Publish all names
        # before visiting any block so textual block order cannot manufacture
        # an unavailable operand.
        expressions.update({
            int(phi_id): f"t{phi_id}" for phi_id in phi_declarations
        })
        addresses.update({
            int(phi_id): f"t{phi_id}" if phi_id in span_phi_ids else f"&t{phi_id}"
            for phi_id in phi_declarations
        })
        address_buffer_types.update(phi_buffer_types)
        for block in function.blocks.values():
            for instruction in block.instrs:
                if str(instruction.op) not in {"Phi", "phi"} or instruction.res is None:
                    continue
                result_id = int(instruction.res.id)
                object_expressions[id(instruction.res)] = f"t{result_id}"
                object_addresses[id(instruction.res)] = (
                    f"t{result_id}" if result_id in span_phi_ids
                    else f"&t{result_id}"
                )

        def is_integer(value) -> bool:
            return (
                int(value.id) in integer_ids
                or _is_integer_dtype(value.dtype)
            )

        emission_context: dict[str, object | None] = {
            "block": None,
            "instruction": None,
        }

        def _operand_shortfall_detail(value, *, address: bool = False) -> str:
            """Describe the physical SSA relation that emission could not bind.

            Integer ids are not globally unique across composed repositories, so
            the object identity and the integer-id candidates are both material
            evidence.  Keep this diagnostic at the point where that distinction
            is still available instead of reducing the failure to ``%tN``.
            """

            consumer = emission_context.get("instruction")
            consumer_block = emission_context.get("block")

            def describe_instruction(instruction) -> str:
                result = (
                    "-" if instruction.res is None
                    else f"%t{int(instruction.res.id)}@{id(instruction.res):x}"
                )
                arguments = ",".join(
                    f"%t{int(argument.id)}@{id(argument):x}"
                    for argument in instruction.args
                )
                return f"{result}={instruction.op}({arguments})"

            consumer_text = (
                "outside-instruction"
                if consumer is None
                else describe_instruction(consumer)
            )
            same_object: list[str] = []
            same_integer: list[str] = []
            for candidate_block, candidate in (
                (name, instruction)
                for name, block in function.blocks.items()
                for instruction in block.instrs
                if instruction.res is not None
            ):
                description = (
                    f"{candidate_block}:{describe_instruction(candidate)}"
                )
                if candidate.res is value:
                    same_object.append(description)
                if int(candidate.res.id) == int(value.id):
                    same_integer.append(description)
            formal_candidates = [
                f"%t{int(formal.id)}@{id(formal):x}"
                for formal in function.args
                if int(formal.id) == int(value.id)
            ]
            accounting = dict(value.accounting or {})
            provenance = {
                key: accounting[key]
                for key in sorted(accounting)
                if key in {
                    "abi_field", "binding", "origin", "parameter",
                    "program_abi_field", "program_abi_parameter",
                    "source", "source_id", "source_name",
                }
            }
            need = "address" if address else "value"
            return (
                f"%t{value.id}@{id(value):x} has no {need} in {fn}; "
                f"consumer={consumer_block}:{consumer_text}; "
                f"dtype={value.dtype!s} shape={tuple(value.shape or ())!r}; "
                f"object_producers={same_object!r}; "
                f"id_producers={same_integer!r}; "
                f"id_formals={formal_candidates!r}; "
                f"provenance={provenance!r}"
            )

        def operand(value) -> str | None:
            held = object_expressions.get(id(value), expressions.get(int(value.id)))
            if held is None:
                shortfalls.append(CEmissionShortfall(
                    "operand", _operand_shortfall_detail(value),
                ))
            return held

        def address_operand(value) -> str | None:
            held = object_addresses.get(
                id(value),
                addresses.get(int(value.id), expressions.get(int(value.id))),
            )
            if held is None:
                shortfalls.append(CEmissionShortfall(
                    "operand", _operand_shortfall_detail(value, address=True),
                ))
            return held

        formals_by_id = {int(value.id): value for value in function.args}

        def bound_tensor_extent_formals(source, descriptor, kind, result_id):
            """Read the existing exact computed-tensor metadata Call binding."""
            from .concordance_declarations import (
                TENSOR_METADATA_CALL_BINDING,
                TENSOR_METADATA_RESULT_BINDING,
            )
            extent_field = (
                "element_count_value_id"
                if kind in {"element_count", "numel"}
                else "shape_value_id" if kind == "shape"
                else "rank_value_id" if kind == "rank"
                else None
            )
            bound_formals = set()
            if (
                extent_field is not None
                and descriptor is not None
                and getattr(descriptor, extent_field) == result_id
                and physical_book is not None
            ):
                binding_page = physical_book.page(
                    TENSOR_METADATA_CALL_BINDING
                )
                formal_positions = {
                    int(formal.id): position
                    for position, formal in enumerate(function.args)
                }
                for binding_row in binding_page.rows():
                    if (
                        not isinstance(binding_row, tuple)
                        or len(binding_row) != 5
                        or str(binding_row[4]) != str(fn)
                    ):
                        continue
                    caller = module.functions.get(str(binding_row[1]))
                    call_block = (
                        caller.blocks.get(str(binding_row[2]))
                        if caller is not None else None
                    )
                    if call_block is None:
                        continue
                    matching_calls = tuple(
                        item for item in call_block.instrs
                        if item.op in {"Call", "call"}
                        and item.res is not None
                        and int(item.res.id) == int(binding_row[3])
                    )
                    if len(matching_calls) != 1:
                        continue
                    bound_call = matching_calls[0]
                    if (
                        bound_call.op not in {"Call", "call"}
                        or bound_call.attributes.get("callee") != fn
                    ):
                        continue
                    binding = binding_page.latest(binding_row)
                    if (
                        not isinstance(binding, tuple)
                        or len(binding) != 2
                        or len(binding[0]) != len(binding[1])
                    ):
                        continue
                    for actual_id, formal_id in zip(*binding):
                        formal_position = formal_positions.get(
                            int(formal_id)
                        )
                        if (
                            formal_position is None
                            or formal_position >= len(bound_call.args)
                            or int(bound_call.args[formal_position].id)
                            != int(actual_id)
                        ):
                            continue
                        formal = function.args[formal_position]
                        accounting = formal.accounting or {}
                        if (
                            int(accounting.get(
                                "tensor_extent_for", -1
                            )) == int(source.id)
                            and accounting.get(
                                "tensor_extent_kind"
                            ) == (
                                "element_count"
                                if kind == "numel" else kind
                            )
                        ):
                            # The metadata actual must be the
                            # projection of this very tensor's
                            # computed result, at the selected
                            # shape/rank/count position. A call
                            # binding alone permits two dynamic
                            # inputs to swap their extent actuals.
                            result_page = physical_book.page(
                                TENSOR_METADATA_RESULT_BINDING
                            )
                            kind_index = {
                                "shape": 0, "rank": 1,
                                "element_count": 2, "numel": 2,
                            }[kind]
                            proven_actuals = tuple(
                                physical_book.latest_ref(
                                    TENSOR_METADATA_RESULT_BINDING, result_row,
                                )
                                for result_row in result_page.scope_rows(
                                    binding_row[0]
                                )
                                for result_fact in (
                                    result_page.latest(result_row),
                                )
                                if isinstance(result_row, tuple)
                                and len(result_row) == 4
                                and result_row[0] == binding_row[0]
                                and int(result_row[3]) == int(source.id)
                                and isinstance(result_fact, tuple)
                                and len(result_fact) == 3
                                and int(result_fact[0]) == int(source.id)
                                and len(result_fact[2]) == 3
                                and int(result_fact[2][kind_index])
                                == int(actual_id)
                            )
                            if proven_actuals:
                                bound_formals.add(int(formal_id))
                                tensor_storage_cells.update(proven_actuals)
                                tensor_storage_cells.add(physical_book.latest_ref(
                                    TENSOR_METADATA_CALL_BINDING, binding_row,
                                ))
            return bound_formals

        def emit_elementwise_span(instruction, op: str) -> None:
            nonlocal needs_validation_runtime
            result = instruction.res
            result_id = int(result.id)
            result_type = buffer_type(result)
            function_scope = function_scope_of(function)

            def exact_layout(value):
                if physical_book is not None:
                    cell = physical_book.latest_ref(
                        SSA_VALUE, (function_scope, int(value.id)),
                    )
                    if cell is not None:
                        fact = physical_book.page(SSA_VALUE).cell(
                            cell.row, cell.column,
                        )
                        if (
                            isinstance(fact, SSAValueFact)
                            and fact.physical_dtype is not None
                            and fact.storage is not None
                            and fact.rank is not None
                        ):
                            tensor_storage_cells.add(cell)
                            return fact
                return None

            def exact_span_rank(value) -> int:
                layout = exact_layout(value)
                if isinstance(layout, SSAValueFact):
                    return int(layout.rank) if layout.storage == "span" else 0
                return _declared_span_rank(value)

            owned_result = None
            broadcast_geometry = None
            if tensor_table is not None:
                result_descriptor = tensor_table.by_id(result_id)
                if result_descriptor is not None:
                    if physical_book is not None:
                        from .concordance_declarations import (
                            TENSOR_ELEMENTWISE_EXTENT_BINDING,
                            TENSOR_RUNTIME_BROADCAST_VALIDITY,
                        )
                        geometry_cell = physical_book.latest_ref(
                            TENSOR_RUNTIME_BROADCAST_VALIDITY,
                            (function_scope, fn, result_id),
                        )
                        if geometry_cell is not None:
                            geometry_fact = physical_book.page(
                                TENSOR_RUNTIME_BROADCAST_VALIDITY
                            ).cell(geometry_cell.row, geometry_cell.column)
                            geometry_ids = tuple(map(int, geometry_fact[12:15]))
                            descriptor_ids = tuple(map(int, (
                                result_descriptor.shape_value_id,
                                result_descriptor.rank_value_id,
                                result_descriptor.element_count_value_id,
                            ))) if all(value is not None for value in (
                                result_descriptor.shape_value_id,
                                result_descriptor.rank_value_id,
                                result_descriptor.element_count_value_id,
                            )) else ()
                            if geometry_ids == descriptor_ids:
                                broadcast_geometry = (geometry_ids, geometry_cell)
                        if geometry_cell is None:
                            # data * scalar has the exact source geometry,
                            # posted by tensor lowering before allocation.
                            # Consume that binding through the same owned span
                            # path as a checked two-span broadcast.
                            geometry_cell = physical_book.latest_ref(
                                TENSOR_ELEMENTWISE_EXTENT_BINDING,
                                (function_scope, fn, result_id),
                            )
                            if geometry_cell is not None:
                                geometry_fact = physical_book.page(
                                    TENSOR_ELEMENTWISE_EXTENT_BINDING,
                                ).cell(geometry_cell.row, geometry_cell.column)
                                geometry_ids = (
                                    tuple(map(int, geometry_fact[-3:]))
                                    if isinstance(geometry_fact, tuple) and len(geometry_fact) in (5, 6, 7)
                                    else ()
                                )
                                descriptor_ids = (
                                    result_descriptor.shape_value_id,
                                    result_descriptor.rank_value_id,
                                    result_descriptor.element_count_value_id,
                                )
                                if geometry_ids == descriptor_ids:
                                    broadcast_geometry = (geometry_ids, geometry_cell)
                    candidate = owned_tensor_carriers.get((
                        fn, int(result_descriptor.data_value_id),
                    ))
                    if (
                        candidate is not None
                        and candidate.tensor_id == result_id
                        and result_descriptor.heap_owner_value_id
                        == candidate.owner_value_id
                        and candidate.data_value_id in heap_allocation_ids
                    ):
                        owned_result = candidate
            static = tuple(result.shape or ())
            if static and not all(isinstance(item, int) for item in static):
                shortfalls.append(CEmissionShortfall(
                    op, f"elementwise {op} over symbolic shape {static!r} in {fn}",
                ))
                return
            if static:
                count = str(math.prod(static))
            elif owned_result is not None:
                if broadcast_geometry is None:
                    shortfalls.append(CEmissionShortfall(
                        op, f"owned elementwise result %t{result_id} "
                        f"lacks its exact broadcast geometry in {fn}",
                    ))
                    return
                count_value = values_by_id.get(
                    owned_result.count_value_id
                )
                count = (
                    scalar_operand(count_value)
                    if count_value is not None else None
                )
                if count is None:
                    shortfalls.append(CEmissionShortfall(
                        op, f"owned elementwise result %t{result_id} has "
                        f"no live count in {fn}",
                    ))
                    return
            else:
                slot = extent_slot(fn, result_id, "element_count", None)
                if slot is None:
                    shortfalls.append(CEmissionShortfall(
                        op, f"elementwise {op} over runtime-sized %t{result_id} "
                        f"has no public storage origin in {fn}",
                    ))
                    return
                count = f"extents[{slot}]"
            index = f"ew_i_{result_id}"
            elements: list[str] = []
            checks: list[str] = []
            for argument in instruction.args:
                shape = tuple(argument.shape or ())
                argument_layout = exact_layout(argument)
                if broadcast_geometry is not None and not isinstance(
                    argument_layout, SSAValueFact,
                ):
                    shortfalls.append(CEmissionShortfall(
                        op, f"owned elementwise operand %t{argument.id} "
                        f"has no exact physical layout in {fn}",
                    ))
                    return
                if exact_span_rank(argument) == 0 and not shape:
                    held = scalar_operand(argument)
                    if held is None:
                        return
                    elements.append(f"({held})")
                    continue
                if static:
                    if shape != static:
                        shortfalls.append(CEmissionShortfall(
                            op, f"elementwise {op} broadcasts {shape!r} to "
                            f"{static!r}; C spells only equal extents in {fn}",
                        ))
                        return
                elif not (
                    _runtime_sized_span(argument)
                    or (
                        broadcast_geometry is not None
                        and isinstance(
                            argument_layout, SSAValueFact,
                        )
                        and argument_layout.storage == "span"
                    )
                ) or (
                    exact_span_rank(argument) != exact_span_rank(result)
                ):
                    shortfalls.append(CEmissionShortfall(
                        op, f"elementwise {op} mixes runtime-sized %t{result_id} "
                        f"with operand %t{argument.id} of shape {shape!r} in {fn}",
                    ))
                    return
                else:
                    if broadcast_geometry is not None:
                        operand_descriptor = (
                            tensor_table.by_id(int(argument.id))
                            if tensor_table is not None else None
                        )
                        operand_ids = (
                            tuple(map(int, (
                                operand_descriptor.shape_value_id,
                                operand_descriptor.rank_value_id,
                                operand_descriptor.element_count_value_id,
                            )))
                            if operand_descriptor is not None
                            and all(value is not None for value in (
                                operand_descriptor.shape_value_id,
                                operand_descriptor.rank_value_id,
                                operand_descriptor.element_count_value_id,
                            )) else ()
                        )
                        if operand_ids != broadcast_geometry[0]:
                            shortfalls.append(CEmissionShortfall(
                                op, f"runtime-sized operand %t{argument.id} "
                                f"disagrees with owned broadcast geometry "
                                f"of %t{result_id} in {fn}",
                            ))
                            return
                        tensor_storage_cells.add(broadcast_geometry[1])
                        source = address_operand(argument)
                        if source is None:
                            return
                        elements.append(
                            f"((const {buffer_type(argument)} *)({source}))[{index}]"
                        )
                        continue
                    # Axis by axis: equal element counts over different
                    # extents ((2, 3) against (3, 2)) are a broadcast error
                    # in Python, not a flat elementwise walk.
                    for axis in range(exact_span_rank(result)):
                        operand_slot = extent_slot(
                            fn, int(argument.id), "dim", axis,
                        )
                        result_slot = extent_slot(fn, result_id, "dim", axis)
                        if operand_slot is None or result_slot is None:
                            shortfalls.append(CEmissionShortfall(
                                op, f"runtime-sized operand %t{argument.id} "
                                f"has no public storage origin in {fn}",
                            ))
                            return
                        if operand_slot != result_slot:
                            checks.append(
                                f"extents[{operand_slot}] != "
                                f"extents[{result_slot}]"
                            )
                source = address_operand(argument)
                if source is None:
                    return
                elements.append(
                    f"((const {buffer_type(argument)} *)({source}))[{index}]"
                )
            integral = all(map(is_integer, instruction.args))
            integer_kinds = {
                layout.kind for argument in instruction.args
                if (layout := resolve_dtype(argument.dtype)) is not None
                and layout.kind in {"int", "uint"}
            }
            if integer_kinds == {"int", "uint"}:
                shortfalls.append(CEmissionShortfall(
                    op, f"mixed signed/unsigned operands require an explicit conversion in {fn}",
                ))
                return
            # The graph's own spellings (``neg``, ``abs``) are the same
            # operations as the tables' capitalized keys.
            op = next((
                key for table in (
                    _BINARY, _C_COMPARISONS, _FLOORED, _UNARY,
                    {"Max": None, "Min": None, "Pow": None},
                )
                for key in table if key.casefold() == op.casefold()
            ), op)
            from .ssa_llvm_backend import python_int_lane_overflow_checked

            lane_checked = (
                integral and result_type == "int64_t"
                and python_int_lane_overflow_checked(instruction)
            )
            # A checked lane is a statement: the overflow builtin reports
            # code 86 (NativeIntOverflow) for the lane Python's ``int``
            # would carry past int64.
            lane_statement = None
            if instruction.failure_arms_for(emission):
                shortfalls.append(CEmissionShortfall(
                    op, f"C shaped operator safety arms require a per-lane failure contract in {fn}",
                ))
                return
            if lane_checked and op in {"Add", "Sub", "Mul", "Neg", "Abs"}:
                prototype = "void turing_validation_error(uint32_t error_code);"
                if prototype not in prototypes:
                    prototypes.append(prototype)
                needs_validation_runtime = True
                lane = f"ew_v_{result_id}"
                report = f"turing_validation_error({_INT_OVERFLOW_CODE}u);"
                if op in {"Add", "Sub", "Mul"} and len(elements) == 2:
                    builtin = {
                        "Add": "__builtin_add_overflow",
                        "Sub": "__builtin_sub_overflow",
                        "Mul": "__builtin_mul_overflow",
                    }[op]
                    lane_statement = (
                        f"int64_t {lane}; if ({builtin}((int64_t)({elements[0]}), "
                        f"(int64_t)({elements[1]}), &{lane})) {report}"
                    )
                elif op in {"Neg", "Abs"} and len(elements) == 1:
                    lane_statement = (
                        f"int64_t {lane}; if (__builtin_sub_overflow((int64_t)0, "
                        f"(int64_t)({elements[0]}), &{lane})) {report}"
                    )
                    if op == "Abs":
                        # |x| leaves int64 only at INT64_MIN, the one lane
                        # whose checked negation reports.
                        lane_statement += (
                            f" if (({elements[0]}) >= 0) {lane} = "
                            f"(int64_t)({elements[0]});"
                        )
            if lane_statement is not None:
                expression = f"ew_v_{result_id}"
            elif op in _BINARY and len(elements) == 2:
                if op == "Div" and not _is_integer_dtype(result.dtype):
                    expression = (
                        f"((double){elements[0]} / (double){elements[1]})"
                    )
                elif integral and op in {"Add", "Sub", "Mul"}:
                    layout = dtype_layout(result.dtype)
                    unsigned = dtype_layout(
                        f"uint{max(32, 8 * layout.byte_size)}"
                    ).c_storage_type
                    expression = (
                        f"({result_type})(({unsigned}){elements[0]} "
                        f"{_BINARY[op]} ({unsigned}){elements[1]})"
                    )
                else:
                    expression = f"({elements[0]} {_BINARY[op]} {elements[1]})"
            elif op in _C_COMPARISONS and len(elements) == 2:
                expression = (
                    f"({elements[0]} {_C_COMPARISONS[op]} {elements[1]})"
                )
            elif op in _FLOORED and len(elements) == 2:
                if integral and all(_is_unsigned_dtype(value.dtype)
                                    for value in instruction.args):
                    symbol = "%" if op == "Mod" else "/"
                    expression = f"({elements[0]} {symbol} {elements[1]})"
                elif integral and any(_is_unsigned_dtype(value.dtype)
                                      for value in instruction.args):
                    shortfalls.append(CEmissionShortfall(
                        op, f"mixed signed/unsigned floor operation requires an explicit conversion in {fn}",
                    ))
                    return
                else:
                    helper = (
                        _floored_integer_helper(op, instruction.args)
                        if integral else _FLOORED[op][1]
                    )
                    expression = f"{helper}({elements[0]}, {elements[1]})"
            elif op in {"Max", "Min"} and len(elements) == 2:
                comparison = ">" if op == "Max" else "<"
                rule = max_step_rule(instruction)
                expression = (
                    c_step(rule, op == "Max", elements[0], elements[1]) if rule
                    else f"(({elements[0]}) {comparison} ({elements[1]}) "
                    f"? ({elements[0]}) : ({elements[1]}))"
                )
            elif op == "Pow" and len(elements) == 2 and not integral:
                expression = f"pow({elements[0]}, {elements[1]})"
            elif (op.casefold() in _BINARY_MATH and len(elements) == 2
                  and not integral):
                expression = (
                    f"{_BINARY_MATH[op.casefold()]}"
                    f"({elements[0]}, {elements[1]})"
                )
            elif op in {"where", "Select"} and len(elements) == 3:
                # A kept selection (its Boolean mask is not a double
                # kernel's operand, rule of 2026-11-18) is one select per
                # element, as the LLVM lane's span loop spells it.
                expression = (
                    f"(({elements[0]}) ? ({result_type})({elements[1]}) "
                    f": ({result_type})({elements[2]}))"
                )
            elif op == "Neg" and len(elements) == 1 and integral:
                # Negation through the unsigned type, as Add/Sub/Mul above:
                # INT64_MIN wraps to itself instead of being undefined.
                layout = dtype_layout(result.dtype)
                unsigned = dtype_layout(
                    f"uint{max(32, 8 * layout.byte_size)}"
                ).c_storage_type
                expression = f"({result_type})(0 - ({unsigned}){elements[0]})"
            elif op == "Neg" and len(elements) == 1:
                expression = f"(-{elements[0]})"
            elif (
                op == "Abs" and len(elements) == 1 and integral
                and _is_integer_dtype(result.dtype)
            ):
                layout = dtype_layout(result.dtype)
                unsigned = dtype_layout(
                    f"uint{max(32, 8 * layout.byte_size)}"
                ).c_storage_type
                expression = (
                    f"(({elements[0]}) < 0 ? ({result_type})(0 - "
                    f"({unsigned})({elements[0]})) : ({elements[0]}))"
                )
            elif (
                op in _UNARY and _UNARY[op] is not None
                and len(elements) == 1 and not integral
            ):
                expression = f"{_UNARY[op]}({elements[0]})"
            else:
                shortfalls.append(CEmissionShortfall(
                    op, f"elementwise {op} over a span has no C loop "
                    f"spelling in {fn}",
                ))
                return
            destination = (
                addresses.get(owned_result.data_value_id)
                if owned_result is not None else output_destinations.get(result_id)
            )
            if owned_result is not None and destination is None:
                shortfalls.append(CEmissionShortfall(
                    op, f"owned elementwise result %t{result_id} has "
                    f"no live carrier in {fn}",
                ))
                return
            if destination is None or (
                owned_result is None and result_id in formals_by_id
            ):
                destination = (
                    activation_array(result_type, int(count)) if static
                    else runtime_activation_array(result_type, count)
                )
            if owned_result is not None:
                tensor_storage_cells.update(owned_result.proof_cells)
            store = (
                f"(({result_type} *)({destination}))[{index}] = "
                f"({result_type})({expression});"
            )
            if lane_statement is not None:
                store = f"{{ {lane_statement} {store} }}"
            loop = (
                f"for (ptrdiff_t {index} = 0; {index} < (ptrdiff_t)({count}); "
                f"++{index}) {store}"
            )
            if checks:
                prototype = "void turing_validation_error(uint32_t error_code);"
                if prototype not in prototypes:
                    prototypes.append(prototype)
                needs_validation_runtime = True
                # A runtime broadcast is not stated by the planner's law:
                # disagreeing extents raise (77), never read past a buffer.
                body.append(
                    f"        if ({' || '.join(checks)}) "
                    f"turing_validation_error(77u); else {loop}"
                )
            else:
                body.append(f"        {loop}")
            expressions[result_id] = destination
            addresses[result_id] = destination
            object_expressions[id(result)] = destination
            object_addresses[id(result)] = destination
            address_buffer_types[result_id] = result_type

        def emit_axis_reduction(instruction, op: str) -> bool:
            """``x.sum(axis=k)`` (and prod/mean/max/min) over a static shape.

            Program: ``def f(y): return y.max(axis=0)`` with y (2, 3).
            Rule: one result per lane of the kept axes, row-major, folded
            along axis k in index order; max/min take numpy's rule (a NaN
            in the lane is the lane's result). Returns False when this is
            not an axis reduction, True once spelled or refused by name.
            """

            axis = instruction.attributes.get("axis")
            if axis is None:
                axis = instruction.attributes.get("dim")
            if axis is None or not instruction.args:
                return False
            source_value = instruction.args[0]
            shape = tuple(source_value.shape or ())
            if not shape and not int(
                (source_value.accounting or {}).get("program_abi_rank") or 0
            ):
                # builtin ``min(n, 3)`` carries its second operand as
                # ``dim``; a scalar has no axis to reduce.
                return False
            result = instruction.res
            if isinstance(axis, (list, tuple)) or not shape or not all(
                isinstance(item, int) for item in shape
            ) or not isinstance(axis, int):
                shortfalls.append(CEmissionShortfall(
                    op, f"{op} over axis {axis!r} of %t{source_value.id} "
                    f"(shape {shape!r}) needs one integer axis of a static "
                    f"shape in {fn}",
                ))
                return True
            rank = len(shape)
            if not -rank <= axis < rank:
                shortfalls.append(CEmissionShortfall(
                    op, f"axis {axis} is out of range for shape {shape!r} in {fn}",
                ))
                return True
            axis %= rank
            length = shape[axis]
            outer = math.prod(shape[:axis])
            inner = math.prod(shape[axis + 1:])
            if math.prod(tuple(result.shape or ())) != outer * inner:
                shortfalls.append(CEmissionShortfall(
                    op, f"{op} over axis {axis} of {shape!r} gives "
                    f"{outer * inner} values but %t{result.id} holds "
                    f"{tuple(result.shape or ())!r} in {fn}",
                ))
                return True
            if length == 0 and op in {"max", "min"}:
                shortfalls.append(CEmissionShortfall(
                    op, f"{op} over an empty axis raises (numpy: zero-size "
                    f"array) in {fn}",
                ))
                return True
            source = address_operand(source_value)
            if source is None:
                return True
            result_id = int(result.id)
            result_type = buffer_type(result)
            floating = not _is_integer_dtype(result.dtype)
            accumulator_type = "double" if floating else result_type
            rows = f"((const {buffer_type(source_value)} *)({source}))"
            lane = f"ax_l_{result_id}"
            step = f"ax_k_{result_id}"
            at = (
                f"({lane} / {inner}) * {length * inner} + ({lane} % {inner})"
                f" + {step} * {inner}"
            )
            element = f"({accumulator_type}){rows}[{at}]"
            if op in {"max", "min"}:
                rule = max_step_rule(instruction) or NUMPY
                first = (
                    f"({accumulator_type}){rows}[({lane} / {inner}) * "
                    f"{length * inner} + ({lane} % {inner})]"
                )
                fold = (
                    f"{accumulator_type} acc = {first}; "
                    f"for (ptrdiff_t {step} = 1; {step} < {length}; ++{step}) "
                    f"acc = " + c_step(rule, op == "max", "acc", element) + ";"
                )
                value = "acc"
            elif op in {"sum", "mean", "prod"}:
                start = "1" if op == "prod" else "0"
                combine = "*" if op == "prod" else "+"
                fold = (
                    f"{accumulator_type} acc = {start}; "
                    f"for (ptrdiff_t {step} = 0; {step} < {length}; ++{step}) "
                    f"acc = acc {combine} {element};"
                )
                value = (
                    f"(acc / (double){length})" if op == "mean" else "acc"
                )
            else:
                shortfalls.append(CEmissionShortfall(
                    op, f"{op} over an axis has no C spelling in {fn}",
                ))
                return True
            destination = output_destinations.get(result_id)
            if destination is None or result_id in formals_by_id:
                destination = activation_array(result_type, int(outer * inner))
            body.append(
                f"        for (ptrdiff_t {lane} = 0; {lane} < {outer * inner}; "
                f"++{lane}) {{ {fold} (({result_type} *)({destination}))"
                f"[{lane}] = ({result_type})({value}); }}"
            )
            expressions[result_id] = destination
            addresses[result_id] = destination
            object_expressions[id(result)] = destination
            object_addresses[id(result)] = destination
            address_buffer_types[result_id] = result_type
            return True

        def heap_element(value) -> str | None:
            """Element layout of a heap arena pointer CELL, else None.

            A generated helper re-creates operand views; its formal with the
            exact identity owns the cell contract (as in the LLVM lane).
            """

            for candidate in (value, formals_by_id.get(int(value.id))):
                if candidate is None:
                    continue
                element = (candidate.accounting or {}).get("heap_element_dtype")
                if element is not None:
                    return str(element)
            return None

        heap_allocation_ids: set[int] = set()

        def heap_data(value) -> str | None:
            """The arena address a heap pointer cell currently holds.

            An owned-heap Alloca result is a C pointer local that already
            holds the arena address.  Every other heap value is a CELL -- a
            formal, or a call's output slot (``ys = make(n)``) -- whose
            storage holds the arena, one load away.
            """

            if int(value.id) in heap_allocation_ids:
                return operand(value)
            cell = address_operand(value)
            return None if cell is None else f"(*((void **)({cell})))"

        def scalar_operand(value) -> str | None:
            """Load one authored scalar from opaque storage when required."""

            held = operand(value)
            if held is None or _pointer_value_depth(value) > 0:
                return held
            home = object_addresses.get(id(value), addresses.get(int(value.id)))
            pointer_view = (
                home is not None
                and (
                    held == home
                    or (
                        held.startswith("((")
                        and held.endswith("))")
                        and " *)(" in held
                    )
                )
            )
            if home is not None and (
                tuple(value.shape or ())
                or _declared_span_rank(value) > 0
                or pointer_view
            ):
                return f"*(({buffer_type(value)} *)({home}))"
            return held

        def sequence_extent_parts(source):
            """Return the live leading extent and static row extents.

            Sequence lowering passes the mutable length cell as an ordinary
            formal whose ``sequence_length_for`` receipt names the same
            descriptor as the arena.  Reading that edge is strictly more
            precise than asking the public-wrapper extent ABI to rediscover
            private compiler-frame storage.
            """

            accounting = dict(source.accounting or {})
            static_length = accounting.get("sequence_static_length")
            if static_length is not None:
                return str(int(static_length)), tuple(map(
                    int, accounting.get("sequence_row_shape") or (),
                ))
            direct_length_id = accounting.get("sequence_length_value_id")
            if direct_length_id is not None:
                direct_lengths = tuple(
                    formal for formal in function.args
                    if int(formal.id) == int(direct_length_id)
                )
                if len(direct_lengths) == 1:
                    length = scalar_operand(direct_lengths[0])
                    if length is not None:
                        return length, tuple(map(
                            int,
                            accounting.get("sequence_row_shape") or (),
                        ))
            descriptors = tuple(
                descriptor
                for descriptor in (
                    sequence_table.sequences.values()
                    if sequence_table is not None else ()
                )
                if (
                    int(descriptor.sequence_id) == int(source.id)
                    or int(source.id) in tuple(map(
                        int, descriptor.column_value_ids
                    ))
                )
            )
            if len(descriptors) == 1:
                descriptor = descriptors[0]
                length_value = values_by_id.get(
                    int(descriptor.length_address_id)
                )
                if length_value is not None:
                    length = scalar_operand(length_value)
                    if length is not None:
                        return length, tuple(map(
                            int, accounting.get("sequence_row_shape") or (),
                        ))
            sequence_ids = {
                int(candidate)
                for candidate in (
                    accounting.get("sequence_id"),
                    accounting.get("compiler_frame_sequence_id"),
                    int(source.id),
                )
                if candidate is not None
            }
            length_values = tuple(
                formal
                for formal in function.args
                if (formal.accounting or {}).get("sequence_length_for")
                is not None
                and int((formal.accounting or {})["sequence_length_for"])
                in sequence_ids
            )
            if len(length_values) != 1:
                return None
            length = scalar_operand(length_values[0])
            if length is None:
                return None
            row_shape = tuple(map(
                int, accounting.get("sequence_row_shape") or (),
            ))
            return length, row_shape

        phi_scalar_cells: set[tuple] = set()

        def phi_edge_assignments(source_block: str, target_block: str) -> list[str]:
            """The out-of-SSA copies owed on one CFG edge."""

            assignments = []
            target = function.blocks.get(target_block)
            if target is None:
                return assignments
            # The Phis of one block read their operands simultaneously. An
            # incoming operand that is itself a Phi of this block, assigned on
            # this same edge, must be read before any assignment: for
            # ``i = -5; for i in range(n): ... ; return i`` the exit carry's
            # latch operand is the header's induction Phi, and copying the
            # induction first made the carry read the next induction (10
            # instead of 9). Snapshot such operands into edge cells first.
            assigned_here = {
                int(instruction.res.id)
                for instruction in target.instrs
                if str(instruction.op) == "Phi" and instruction.res is not None
                and source_block in {
                    str(origin) for origin in
                    instruction.attributes.get("incoming_blocks") or ()
                }
            }
            snapshots: list[str] = []
            for instruction in target.instrs:
                if str(instruction.op) != "Phi" or instruction.res is None:
                    continue
                incoming = tuple(
                    instruction.attributes.get("incoming_blocks") or ()
                )
                for position, origin in enumerate(incoming):
                    if str(origin) == source_block and position < len(
                        instruction.args
                    ):
                        source_id = int(instruction.args[position].id)
                        if (source_id in assigned_here
                                and source_id != int(instruction.res.id)):
                            cell = f"phisnap{source_id}"
                            if ("snap", source_id) not in phi_scalar_cells:
                                local_tensor_declarations.append(
                                    f"    {phi_declarations[source_id]} {cell};"
                                )
                                phi_scalar_cells.add(("snap", source_id))
                            line = f"        {cell} = t{source_id};"
                            if line not in snapshots:
                                snapshots.append(line)
                            assignments.append(
                                f"        t{instruction.res.id} = {cell};"
                            )
                            continue
                        if int(instruction.res.id) in span_phi_ids:
                            source = instruction.args[position]
                            address = (operand(source) if _pointer_value_depth(source) > 0
                                       else address_operand(source))
                            if (not tuple(source.shape or ())
                                    and _pointer_value_depth(source) == 0
                                    and _declared_span_rank(source) == 0):
                                target_type = buffer_type(instruction.res)
                                source_type = address_buffer_types.get(int(source.id))
                                if source_type is None or source_type != target_type:
                                    # A one-element array recurrence can start
                                    # from a scalar literal. Its numeric value
                                    # is not an address (zero would become NULL).
                                    # Give that incoming edge a typed cell with
                                    # function lifetime, just like a scalar call
                                    # conversion, then join the actual address.
                                    if math.prod(instruction.res.shape or (1,)) != 1:
                                        shortfalls.append(CEmissionShortfall(
                                            "Phi", "scalar incoming value needs an explicit broadcast",
                                        ))
                                        continue
                                    key = (int(instruction.res.id), position)
                                    cell = f"phiin{key[0]}_{key[1]}"
                                    if key not in phi_scalar_cells:
                                        local_tensor_declarations.append(f"    {target_type} {cell};")
                                        phi_scalar_cells.add(key)
                                    scalar = scalar_operand(source)
                                    if scalar is None:
                                        continue
                                    assignments.append(f"        {cell} = ({target_type})({scalar});")
                                    address = f"&{cell}"
                            value = None if address is None else (
                                f"({phi_declarations[int(instruction.res.id)]})({address})"
                            )
                        else:
                            value = scalar_operand(instruction.args[position])
                        if value is not None:
                            assignments.append(
                                f"        t{instruction.res.id} = {value};"
                            )
            return snapshots + assignments

        def phi_edge_values(source_block: str, target_block: str) -> tuple:
            """The (Phi result, incoming value) pairs one CFG edge copies,
            read from the same ``incoming_blocks`` attribute
            ``phi_edge_assignments`` reads: the values its unit spells."""

            values: list = []
            target = function.blocks.get(target_block)
            if target is None:
                return ()
            for instruction in target.instrs:
                if str(instruction.op) != "Phi" or instruction.res is None:
                    continue
                incoming = tuple(
                    instruction.attributes.get("incoming_blocks") or ()
                )
                for position, origin in enumerate(incoming):
                    if str(origin) == source_block and position < len(
                        instruction.args
                    ):
                        values.extend((
                            instruction.res, instruction.args[position],
                        ))
            return tuple(values)

        owned_publication_causes: list[Any] = []

        def output_publications(returned_values: Sequence = ()) -> list[str]:
            """Publish results by the same authority as the LLVM lane.

            The Ret operands are the physical values being returned.  A
            carried value can therefore have a different id from the
            declared output port.  Planned regions without Ret instructions
            fall back to the declared output ids, exactly as LLVM does after
            its aggregate-output analysis.
            """
            owned_publication_causes.clear()
            publications = []
            published_ids: set[int] = set()
            for output_index, output in enumerate(native_outputs[fn]):
                output_id = int(output.id)
                published_ids.add(output_id)
                destination = output_destinations.get(output_id)
                source_value = _publication_source_value(
                    output, output_index, returned_values,
                )
                # Program: arange(bit_count) crosses a planned region before
                # its cast and reduction.  Ret names logical tensor 6, while
                # the exact owned-heap binding names native carrier 4001.
                # Wrong record: copying one value from the carrier address
                # reads the first int64 element as a pointer.  The Alloca
                # result is the arena address itself; publish that address
                # into the caller's pointer cell, then let its descriptor
                # carry the separate logical dtype and extent.
                binding = owned_tensor_carriers.get((fn, output_id))
                if binding is not None:
                    if (
                        binding.tensor_id != int(source_value.id)
                        or str(output.dtype) != "ptr"
                        or destination is None
                    ):
                        shortfalls.append(CEmissionShortfall(
                            "Ret", f"owned tensor %{source_value.id} has no "
                            f"exact native carrier publication in {fn}",
                        ))
                        continue
                    carrier = values_by_id.get(binding.data_value_id)
                    producer = producers_by_id.get(binding.data_value_id)
                    if binding.inherited:
                        # A source function returns an arena allocated below
                        # its own frame. Its audited inherited carrier is the
                        # loaded pointer projection of that exact Call output,
                        # already a value. Loading it again would read the
                        # first tensor element as an address.
                        if (carrier is None or producer is None
                                or producer.op != "Load"
                                or str(carrier.dtype) != "ptr"):
                            shortfalls.append(CEmissionShortfall(
                                "Ret", f"inherited tensor %{source_value.id} "
                                f"has no exact loaded pointer carrier in {fn}",
                            ))
                            continue
                        # The aggregate projection retains its pointer CELL
                        # in the C frame.  ``operand(carrier)`` is that cell's
                        # address here, not the loaded arena.  Publishing it
                        # made the caller read pointer-cell bytes as tensor
                        # elements.  The incumbent heap reader performs the
                        # one load from the exact inherited output cell.
                        arena = heap_data(carrier)
                    else:
                        if carrier is None or producer is None or producer.op != "Alloca":
                            shortfalls.append(CEmissionShortfall(
                                "Ret", f"owned tensor %{source_value.id} has no "
                                f"live carrier Alloca in {fn}",
                            ))
                            continue
                        arena = heap_data(carrier)
                    if arena is None:
                        continue
                    from .identity_concordance import identity_book

                    book = identity_book(module)
                    scope = function_scope_of(function)
                    physical_causes = tuple(
                        book.latest_ref(SSA_VALUE, (scope, value_id))
                        for value_id in (
                            binding.data_value_id,
                            binding.owner_value_id,
                            binding.count_value_id,
                        )
                    )
                    if any(cell is None for cell in physical_causes):
                        shortfalls.append(CEmissionShortfall(
                            "Ret", f"owned tensor %{source_value.id} lacks "
                            f"carrier, owner or count SSA evidence in {fn}",
                        ))
                        continue
                    owned_publication_causes.extend(
                        (*binding.proof_cells, *physical_causes)
                    )
                    publications.append(
                        f"        *((void **)({destination})) = (void *)({arena});"
                    )
                    continue
                source_id = freshened_synthetic_ids.get(
                    int(source_value.id), int(source_value.id)
                )
                source_value = values_by_id.get(source_id, source_value)
                source = addresses.get(source_id)
                if source is None:
                    source = addresses.get(output_id)
                if (
                    source_id in formal_ids
                    and destination == f"v{source_id}"
                    and source == destination
                ):
                    # Program: free ``use(s: S, hi)`` stores ``s.check`` then
                    # ``return s.check`` (issue 8a534b86, case 8ff71a32).
                    # Ret names the resident in/out field formal 2 itself,
                    # and its output port is that same caller-owned cell.
                    # Wrong record: the scalar-proof branch below rendered
                    # the formal's expression -- a span pointer under its
                    # call rank -- into its own cell, storing the address
                    # over the written value.  Rule: a formal that still
                    # lives at its incoming address and is published into
                    # that address is already published.
                    continue
                if (
                    (source is None or source == destination)
                    and destination is not None
                    and physical_book is not None
                ):
                    # A dynamic extent is an exact scalar expression (for
                    # example extents[slot]), so it has no address to copy.
                    # Region 0's Ret carries count 3964 to the downstream
                    # reduction. Publish that Ret value into its output cell
                    # using the scoped SSA_VALUE physical scalar proof.
                    source_cell = physical_book.latest_ref(
                        SSA_VALUE,
                        (function_scope_of(function), source_id),
                    )
                    source_fact = (
                        physical_book.page(SSA_VALUE).cell(
                            source_cell.row, source_cell.column,
                        ) if source_cell is not None else None
                    )
                    expression = expressions.get(source_id)
                    if (
                        isinstance(source_fact, SSAValueFact)
                        and source_fact.storage == "scalar"
                        and source_fact.rank == 0
                        and source_fact.physical_dtype is not None
                        and expression is not None
                        and expression != destination
                    ):
                        carried = carried_type(output)
                        publications.append(
                            f"        *(({carried} *)({destination})) = "
                            f"({carried})({expression});"
                        )
                        owned_publication_causes.append(source_cell)
                        continue
                if source is None or destination is None or source == destination:
                    continue

                # The callee's Ret operand is the physical publication
                # authority.  A call-site occurrence can carry a broader
                # (and, while contracts are being reconciled, occasionally
                # stale) view shape than the value the callee actually
                # returns.  Copying by the native output port's shape turns a
                # scalar reduction into an out-of-bounds read from its one
                # stack scalar.  Planned regions without Ret operands already
                # select ``output`` as source_value, preserving their declared
                # aggregate-copy behaviour.
                count = _publication_element_count(source_value, source)
                if count == 1:
                    carried = carried_type(output)
                    publications.append(
                        f"        *(({carried} *)({destination})) = "
                        f"*(({carried} *)({source}));"
                    )
                else:
                    publications.append(
                        f"        (void)memcpy({destination}, {source}, "
                        f"sizeof({buffer_type(output)}) * {count});"
                    )
            # Mutable scalar record fields are caller-owned in/out storage.
            # A planned reduction can deliberately reuse that formal's SSA id
            # for its result.  Scalar emission then changes ``addresses[id]``
            # from the incoming pointer to the produced stack scalar.  Such a
            # field need not also appear in aggregate_abi.outputs_by_callee,
            # so publish it explicitly instead of silently leaving the caller
            # unchanged.  Shaped fields are already mutated through their
            # resident pointer and require no copy here.
            for formal in function.args:
                formal_id = int(formal.id)
                accounting = dict(formal.accounting or {})
                if (
                    formal_id in published_ids
                    or not accounting.get("program_abi_field_written", False)
                    or (
                        tuple(formal.shape or ())
                        and accounting.get("program_abi_storage") != "scalar"
                    )
                ):
                    continue
                destination = f"v{formal_id}"
                source = addresses.get(
                    freshened_synthetic_ids.get(formal_id, formal_id)
                )
                if source is None or source == destination:
                    continue
                carried = carried_type(formal)
                publications.append(
                    f"        *(({carried} *)({destination})) = "
                    f"*(({carried} *)({source}));"
                )
            return publications

        aggregate_projection_instruction_ids = {
            id(instruction)
            for record in aggregate_abi.calls
            if record.caller == fn
            for projection in record.projections
            for instruction in (projection.address, projection.load)
        }
        # The call that binds each skipped projection: its elided unit row
        # reads the call's unit (plan 100, 4.4).
        aggregate_projection_calls = {
            id(instruction): record.call
            for record in aggregate_abi.calls
            if record.caller == fn
            for projection in record.projections
            for instruction in (projection.address, projection.load)
        }
        aggregate_whole_call_ids = {
            id(record.call)
            for record in aggregate_abi.calls
            if record.caller == fn
            and record.call.res is not None
            and any(
                is_storage_view(argument, record.call.res)
                for block in function.blocks.values()
                for instruction in block.instrs
                if id(instruction) not in aggregate_projection_instruction_ids
                for argument in instruction.args
            )
        }

        block_names = _blocks_in_definition_order(function)
        emitted_scalar_locals: set[int] = set()
        effect_guarded_blocks = set(
            function.metadata.get("pool_effect_guarded_blocks") or ()
        )
        # Native execution trace (``trace=True``): every instruction's
        # result is logged after its C statement, deferred to the start of
        # the next instruction so every emission path (each ends in
        # ``continue``) is covered by one hook; branches and returns flush
        # first and log their own outcome.
        pending_trace: list = []

        def instruction_text(instruction) -> str:
            attributes = instruction.attributes or {}
            extra = " ".join(
                f"{key}={str(attributes[key])[-48:]}"
                for key in ("callee", "binding", "source_output_id", "value",
                            "plan_callsite_id", "region_index")
                if key in attributes
            )
            result = "" if instruction.res is None else f"%t{instruction.res.id} = "
            return (
                f"{result}{instruction.op} "
                f"[{', '.join(str(int(a.id)) for a in instruction.args)}]"
                + (f" {{{extra}}}" if extra else "")
            )

        def trace_lines(instruction, block_name: str) -> list[str]:
            fn_text = _trace_text(fn)
            blk_text = _trace_text(block_name)
            text = _trace_text(instruction_text(instruction))
            if instruction.res is None:
                if instruction.op in {"Call", "call"}:
                    lines = [
                        f"        turing_trace_event({fn_text}, {blk_text}, "
                        f"{text});"
                    ]
                    if trace_full_values:
                        for index, argument in enumerate(instruction.args):
                            if (
                                str(argument.dtype or "") == "ssa.aggregate"
                                or _pointer_value_depth(argument) > 0
                            ):
                                continue
                            expression = object_expressions.get(
                                id(argument), expressions.get(int(argument.id))
                            )
                            if expression is None:
                                continue
                            try:
                                ctype = buffer_type(argument)
                            except Exception:  # noqa: BLE001
                                continue
                            argument_text = _trace_text(
                                f"{instruction_text(instruction)} "
                                f"arg[{index}]=%t{int(argument.id)}"
                            )
                            lines.extend(value_trace_lines(
                                fn_text, blk_text, argument_text,
                                argument, expression, ctype,
                            ))
                    return lines
                if instruction.op in {"Store", "store"}:
                    return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
                return []
            result_id = int(instruction.res.id)
            expression = expressions.get(result_id)
            if expression is None:
                return []
            if str(instruction.res.dtype or "") == "ssa.aggregate":
                return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
            try:
                ctype = buffer_type(instruction.res)
            except Exception:  # noqa: BLE001
                return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
            shape = tuple(instruction.res.shape or ())
            static = all(isinstance(extent, int) for extent in shape)
            count = 1
            for extent in shape:
                count *= int(extent) if isinstance(extent, int) else 1
            pointer_result = (
                instruction.op in {"GetElementPtr", "getelementptr"}
                or _pointer_value_depth(instruction.res) > 0
            )
            if pointer_result:
                return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
            return value_trace_lines(fn_text, blk_text, text, instruction.res, expression, ctype)

        def value_trace_lines(fn_text, blk_text, text, value, expression, ctype) -> list[str]:
            """One trace call reading ``value`` through its recorded address.

            Scalars live in locals (address ``&tN``), region/call results in
            output or frame storage (the expression is already a pointer
            cast), shaped values in arenas.  Reading through the address
            covers all three without guessing which the expression is.
            """

            import re as _re
            value_id = int(value.id)
            shape = tuple(value.shape or ())
            static = all(isinstance(extent, int) for extent in shape)
            count = 1
            for extent in shape:
                count *= int(extent) if isinstance(extent, int) else 1
            address = addresses.get(value_id)
            plain_local = bool(_re.fullmatch(r"t\d+", str(expression)))
            literal = bool(_re.fullmatch(r"-?\d+(\.\d*)?([eE][-+]?\d+)?|\d+\.\d*[eE][-+]?\d+|0x[0-9a-fA-F]+p?[-+]?\d*", str(expression)))
            array_trace = (
                "turing_trace_arr_full"
                if trace_full_values else "turing_trace_arr"
            )
            if ctype in {"double", "float"}:
                if address is not None and (static or not shape):
                    return [f"        {array_trace}({fn_text}, {blk_text}, {text}, (const double *)({address}), {count}LL);"]
                if not shape and (plain_local or literal):
                    return [f"        turing_trace_f64({fn_text}, {blk_text}, {text}, (double)({expression}));"]
                if not shape and "(double *)" in str(expression):
                    return [f"        {array_trace}({fn_text}, {blk_text}, {text}, (const double *)({expression}), 1LL);"]
                return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
            if ctype in {"int64_t", "int32_t", "uint8_t", "int"}:
                if not shape and (plain_local or literal):
                    return [f"        turing_trace_i64({fn_text}, {blk_text}, {text}, (long long)({expression}));"]
                if not shape and address is not None:
                    return [f"        turing_trace_i64({fn_text}, {blk_text}, {text}, (long long)(*(({ctype} *)({address}))));"]
                return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]
            return [f"        turing_trace_event({fn_text}, {blk_text}, {text});"]

        # Module-lane helpers (binary_value, index_select_double, ...) log
        # every element of their inner loops and swamp the trace (2 GB and a
        # timeout on the managed DT window).  Trace the authored program:
        # the functions carrying the module's own prefix.
        trace_this_function = bool(trace) and (
            fn.startswith(str(function_name).split("__", 1)[0] + "__")
            if "__" in str(function_name) else True
        )

        def flush_trace() -> None:
            if not trace_this_function or not pending_trace:
                return
            instruction, block_name = pending_trace.pop()
            body.extend(trace_lines(instruction, block_name))

        if trace_this_function:
            body.append(
                f"        turing_trace_event({_trace_text(fn)}, \"entry\", "
                f"{_trace_text('ENTER ' + fn)});"
            )
        if cuda_device:
            from .ssa_cuda_compute_backend import _concorded_device_atomics
            device_atomics, staged_atomic_members = _concorded_device_atomics(
                module, function,
            )
        for block_name in block_names:
            block = function.blocks[block_name]
            flush_trace()
            span.close()
            body.append(f"    {_c_label(block_name)}: (void)0;")
            block_is_guarded = block_name in effect_guarded_blocks
            if block_is_guarded:
                # Order-insensitive shared effect (deployment_outlining.py):
                # the block body runs under the pool's effect lock so
                # concurrent lanes serialize the append without an order.
                effect_guard_used[0] = True
                body.append("        turing_pool_effect_lock();")
            span.take(
                UnitKind.BLOCK_LABEL, spelling=_c_label(block_name),
                block=block_name,
            )
            for position, instruction in enumerate(block.instrs):
                flush_trace()
                # Every path below ends in ``continue``; the lines this
                # instruction appends are posted when the next one opens.
                span.open(instruction)
                emission_context["block"] = block_name
                emission_context["instruction"] = instruction
                if trace_this_function:
                    pending_trace.append((instruction, block_name))
                if cuda_device and id(instruction) in staged_atomic_members:
                    if atomic := device_atomics.get(id(instruction)):
                        method, delta = atomic
                        destination = address_operand(instruction.args[0])
                        value = scalar_operand(delta)
                        if destination is None or value is None:
                            continue
                        result_id = int(instruction.res.id)
                        ctype = buffer_type(instruction.res)
                        body.append(
                            f"        {ctype} t{result_id} = "
                            f"cuda::atomic_ref<{ctype}, cuda::thread_scope_device>("
                            f"*(({ctype} *)({destination}))).{method}("
                            f"{value}, cuda::memory_order_seq_cst);"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        address_buffer_types[result_id] = ctype
                    continue
                if block_is_guarded and position == len(block.instrs) - 1:
                    body.append("        turing_pool_effect_unlock();")
                # Repository tensor intrinsics deliberately retain the generic
                # Call handler while carrying their canonical operation name
                # in ``tensor_operation``.  Dispatch on that semantic name,
                # as the Fortran/LLVM backends do, so scalar metadata calls
                # such as extent are not mistaken for unknown callees or
                # allocated as dynamic tensor temporaries.
                op = str(
                    instruction.attributes.get("tensor_operation")
                    or instruction.op
                )
                if op == "ExceptionPending":
                    # A protected failure site's exit test: read the native
                    # error slot the site's operator reports to.  The source
                    # contract is the reducer's ``source_failure_site`` row.
                    from .concordance_declarations import C_FAILURE_EXIT
                    from .identity_concordance import Derived, Mode
                    site = instruction.attributes.get("failure_site_cell")
                    if site is None:
                        shortfalls.append(CEmissionShortfall(op, "failure exit has no failure-site contract"))
                        continue
                    result_id = int(instruction.res.id)
                    body.append(f"        uint8_t t{result_id} = turing_validation_error_pending() != 0u;")
                    expressions[result_id] = f"t{result_id}"
                    policy_cell = emission.post(C_FAILURE_EXIT, (site, fn, result_id),
                        (op, (), "native_error_slot"), stage=EMISSION_C,
                        provenance=Derived((site,)), mode=Mode.CONCORD)
                    span.take(UnitKind.STATEMENT, result=instruction.res, args=instruction.args,
                              instruction=instruction, extra_cells=(policy_cell,))
                    span.pending = None
                    continue
                if op.startswith("Exception"):
                    from .concordance_declarations import SOURCE_EXCEPTION_OPERATION, C_EXCEPTION_OPERATION
                    from .identity_concordance import Derived, Mode
                    from .ssa_record_return_state import accepted_ssa_component
                    from .frame_identity_book import _frame_owner_book
                    source_cell = instruction.attributes.get("exception_operation_cell")
                    if source_cell is None:
                        shortfalls.append(CEmissionShortfall(op, "exception operation has no source contract"))
                        continue
                    # An accepted _read_header exception carries a source Ref
                    # owned by its retained leaf book. Import that exact
                    # contract into this module's emission transaction before
                    # deriving the C policy; keep the original Ref as the
                    # semantic C_EXCEPTION_OPERATION row identity.
                    accepted = accepted_ssa_component(function)
                    source_book, source_digest = (
                        _frame_owner_book(function) if accepted
                        else (emission, None)
                    )
                    source_receipt = (
                        emission.import_cell(source_book, source_cell, source_digest)
                        if source_book is not emission else source_cell
                    )
                    (operation, exception_type, message, error_code, cause,
                     cause_argument, suppress_context, _normalization,
                     payload) = source_book.page(
                         SOURCE_EXCEPTION_OPERATION
                     ).cell(source_cell.row, source_cell.column)
                    result_id = int(instruction.res.id)
                    policy = "native_record_and_control_edges"
                    try:
                        if op == "ExceptionNone":
                            expressions[result_id] = "INT64_C(0)"
                        elif op in {"ExceptionMake", "ExceptionTake"}:
                            if (op == "ExceptionMake" and cause_argument is not None
                                    and (cause_argument >= len(instruction.args)
                                         or cause is None)):
                                raise ValueError("explicit exception cause lost its exact graph operand")
                            if op == "ExceptionMake" and payload:
                                # turing_error_packet carries a type and a
                                # literal message only; constructor actuals
                                # need a payload ABI the packet does not have.
                                raise ValueError("raised exception constructor payload requires an owned native payload ABI")
                            message_arguments = len(instruction.args) - (1 if cause_argument is not None else 0)
                            if op == "ExceptionMake" and message_arguments:
                                raise ValueError("dynamic raised message requires an owned native message ABI")
                            if op == "ExceptionMake" and cause_argument is not None:
                                raise ValueError("explicit exception cause requires an owned native cause-chain ABI")
                            body.append(f"        turing_error_packet exception_{result_id} = {{0}};")
                            if op == "ExceptionMake":
                                body.append(f"        turing_error_packet_init(&exception_{result_id}, {int(error_code)}u, "
                                            f"{_trace_text(exception_type) if exception_type else 'NULL'}, {_trace_text(message) if message is not None else 'NULL'}, "
                                            f"{1 if suppress_context else 0});")
                            else:
                                body.append(f"        (void)turing_validation_error_take_active(&exception_{result_id});")
                            body.append(f"        int64_t t{result_id} = (int64_t)(uintptr_t)&exception_{result_id};")
                            expressions[result_id] = f"t{result_id}"
                        elif op in {"ExceptionActive", "ExceptionMatch", "ExceptionRaise"}:
                            held = scalar_operand(instruction.args[0])
                            if held is None: continue
                            packet = f"(const turing_error_packet *)(uintptr_t)({held})"
                            if op == "ExceptionActive":
                                body.append(f"        uint8_t t{result_id} = ({held}) != 0 && ({packet})->code != 0;")
                            elif op == "ExceptionMatch":
                                body.append(f"        uint8_t t{result_id} = (uint8_t)turing_error_packet_matches({packet}, {_trace_text(exception_type)});")
                            else:
                                body.append(f"        turing_validation_error_raise_packet({packet});")
                            expressions[result_id] = "INT64_C(0)" if op == "ExceptionRaise" else f"t{result_id}"
                        elif op == "ExceptionIndexType":
                            actual = instruction.args[0]
                            layout = resolve_dtype(str(actual.dtype))
                            integer_index = layout is not None and layout.kind in {"int", "uint", "bool"} and not tuple(actual.shape or ())
                            expressions[result_id] = "1" if integer_index else "0"
                        elif op == "ExceptionLength":
                            descriptor = None if sequence_table is None else sequence_table.by_id(int(instruction.args[0].id))
                            if descriptor is None:
                                raise ValueError("protected indexing requires a bounded sequence storage descriptor")
                            length = values_by_id.get(int(descriptor.length_address_id))
                            if length is None: raise ValueError("protected indexing has no resident length cell")
                            held = scalar_operand(length)
                            if held is None: continue
                            body.append(f"        int64_t t{result_id} = (int64_t)({held});")
                            expressions[result_id] = f"t{result_id}"
                        else:
                            raise ValueError("exception operation has no C materialization")
                        policy_cell = emission.post(C_EXCEPTION_OPERATION, (source_cell, fn, result_id),
                            (op, tuple(v.id for v in instruction.args), policy), stage=EMISSION_C,
                            provenance=Derived((source_receipt,)), mode=Mode.CONCORD)
                        span.take(UnitKind.STATEMENT, result=instruction.res, args=instruction.args,
                                  instruction=instruction, extra_cells=(policy_cell,))
                        span.pending = None
                    except ValueError as error:
                        emission.post(C_EXCEPTION_OPERATION, (source_cell, fn, result_id),
                            (op, tuple(v.id for v in instruction.args), 'refused: ' + str(error)),
                            stage=EMISSION_C, provenance=Derived((source_receipt,)), mode=Mode.CONCORD)
                        shortfalls.append(CEmissionShortfall(op, str(error)))
                    continue
                if op == "ThreadCreate":
                    from .c_threading import activation_plan
                    try:
                        policy_cell, (worker_name, bindings, _lifetime) = activation_plan(module, fn, instruction)
                        worker = module.functions[worker_name]
                        uid = thread_site_count
                        thread_site_count += 1
                        context_type = f"turing_thread_ctx_{uid}"
                        trampoline = f"turing_thread_entry_{uid}"
                        fields = ["    turing_error_packet fault;"]
                        setup = []
                        call_args = []
                        worker_values = {int(v.id): v for v in worker.args}
                        for index, (formal_id, kind, actual_id, pack_index) in enumerate(bindings):
                            formal = worker_values[formal_id]
                            actual = values_by_id.get(actual_id)
                            if actual is None:
                                raise ValueError(f"C thread context member {actual_id} has no resident SSA producer")
                            fields.append(f"    void *a{index};")
                            call_args.append(f"ctx->a{index}")
                            if kind == "alias":
                                held = address_operand(actual)
                                if held is None:
                                    raise ValueError("C thread capture has no emitted storage address")
                                setup.append(f"        ctx_{uid}->a{index} = (void *)({held});")
                            else:
                                if _declared_span_rank(formal) > 0 or tuple(formal.shape or ()):
                                    raise ValueError("C thread copied arguments must be scalar")
                                ctype = solved_buffer_type(worker_name, formal)
                                fields.append(f"    {ctype} c{index};")
                                if kind == "pack":
                                    address = address_operand(actual)
                                    held = None if address is None else f"(({buffer_type(actual)} *)({address}))[{pack_index}]"
                                else:
                                    held = scalar_operand(actual)
                                if held is None:
                                    raise ValueError("C thread copied argument has no emitted value")
                                setup.extend((f"        ctx_{uid}->c{index} = ({ctype})({held});",
                                              f"        ctx_{uid}->a{index} = &ctx_{uid}->c{index};"))
                        formal_ids_worker = {int(v.id) for v in worker.args}
                        for index, output in enumerate(native_outputs[worker_name]):
                            if int(output.id) in formal_ids_worker:
                                continue
                            shape = tuple(output.shape or ())
                            if any(not isinstance(e, int) or e < 0 for e in shape):
                                raise ValueError("C worker returned storage must have a static discard layout")
                            fields.append(f"    {solved_buffer_type(worker_name, output)} out{index}[{max(1, math.prod(shape))}];")
                            call_args.append(f"ctx->out{index}")
                        if worker_name in extent_users:
                            from .concordance_declarations import C_THREAD_EXTENTS
                            from .identity_concordance import Derived, Mode
                            extent_cell = emission.post(C_THREAD_EXTENTS, (policy_cell.row[0],),
                                (fn, worker_name, "borrow_invocation_extents", "join_before_owner_return"),
                                stage=EMISSION_C, provenance=Derived((policy_cell,)), mode=Mode.CONCORD)
                            fields.append("    long long *extents;")
                            setup.append(f"        ctx_{uid}->extents = extents;")
                            call_args.append("ctx->extents")
                            recorder.unit(UnitKind.DECLARATION, fields[-1], extra_cells=(extent_cell,))
                        support = "\n".join((f"typedef struct {{", *fields, f"}} {context_type};",
                                              f"static void {trampoline}(void *raw);"))
                        thread_support.append(support)
                        recorder.unit(UnitKind.DECLARATION, support, extra_cells=(policy_cell,))
                        trampoline_text = "\n".join((f"static void {trampoline}(void *raw) {{",
                            f"    {context_type} *ctx = ({context_type} *)raw;",
                            "    turing_validation_error_set_worker(ctx->fault.worker_token, ctx->fault.worker_function);",
                            "    turing_sync_set_worker_context(ctx->fault.worker_token);",
                            "    turing_validation_error_reset();",
                            f"    {_c_symbol(worker_name)}({', '.join(call_args)});",
                            "    (void)turing_validation_error_take_packet(&ctx->fault);",
                            "    turing_sync_set_worker_context(0);", "}"))
                        thread_trampolines.append(trampoline_text)
                        recorder.unit(UnitKind.KERNEL_TEXT, trampoline_text, extra_cells=(policy_cell,))
                        body.extend((f"        {context_type} *ctx_{uid} = ({context_type} *)calloc(1, sizeof({context_type}));",
                                     f"        if (!ctx_{uid}) {{ turing_validation_error(97); goto cleanup_{_c_symbol(fn)}; }}",
                                     *setup,
                                     f"        ctx_{uid}->fault.worker_function = {_trace_text(worker_name)};",
                                     f"        int64_t t{instruction.res.id} = (int64_t)(uintptr_t)turing_source_thread_create(&source_threads, {trampoline}, ctx_{uid}, &ctx_{uid}->fault);",
                                     f"        if (!t{instruction.res.id}) {{ free(ctx_{uid}); turing_validation_error(97); goto cleanup_{_c_symbol(fn)}; }}"))
                        expressions[int(instruction.res.id)] = f"t{instruction.res.id}"
                        span.take(UnitKind.CALL, result=instruction.res, args=instruction.args,
                                  instruction=instruction, extra_cells=(policy_cell,))
                        span.pending = None
                        needs_validation_runtime = True
                    except ValueError as error:
                        shortfalls.append(CEmissionShortfall(op, str(error)))
                    continue
                if op in {"ThreadStart", "ThreadJoin", "ThreadIsAlive"}:
                    if (len(instruction.args) != 1 or not any(
                        i.op == "ThreadCreate" and i.res.id == instruction.args[0].id
                        for b in function.blocks.values() for i in b.instrs
                    )):
                        shortfalls.append(CEmissionShortfall(op, "C thread lifecycle requires its exact local handle and default wait policy"))
                        continue
                    held = scalar_operand(instruction.args[0])
                    if held is None:
                        continue
                    handle = f"(turing_source_thread *)(uintptr_t)({held})"
                    result_id = int(instruction.res.id)
                    if op == "ThreadIsAlive":
                        body.append(f"        uint8_t t{result_id} = (uint8_t)turing_source_thread_is_alive({handle});")
                    else:
                        intrinsic = "turing_source_thread_start" if op == "ThreadStart" else "turing_source_thread_join"
                        body.extend((f"        int thread_status_{result_id} = {intrinsic}({handle});",
                                     f"        if (thread_status_{result_id} != 0) {{ turing_validation_error(thread_status_{result_id} > 0 ? (uint32_t)thread_status_{result_id} : 97); goto cleanup_{_c_symbol(fn)}; }}",
                                     f"        int64_t t{result_id} = 0;"))
                    expressions[result_id] = f"t{result_id}"
                    needs_validation_runtime = True
                    continue
                if op in NATIVE_PRIMITIVES:
                    from .c_synchronization import native_policy
                    try:
                        policy_cell, policy = native_policy(module, fn, instruction)
                        args = {role: scalar_operand(value) for role, value in zip(instruction.arg_roles, instruction.args)
                                if role != "after"}
                        if any(value is None for value in args.values()):
                            raise ValueError("native synchronization requires scalar ABI operands")
                        result_id = int(instruction.res.id)
                        mutex = f"(turing_dispatch_condition *)(uintptr_t)({args.get('mutex', args.get('wait_queue', '0'))})"
                        latch = f"(turing_sync_latch *)(uintptr_t)({args.get('latch', args.get('barrier', '0'))})"
                        intrinsic = policy[0]
                        error_type = "builtins.RuntimeError"
                        failure = None
                        if op == "WorkerToken":
                            call = f"{intrinsic}()"
                        elif op == "MutexCreate":
                            call = f"(intptr_t){intrinsic}(&source_threads, {args['reentrant']})"
                            failure, error_type = "== 0", "builtins.MemoryError"
                        elif op == "WaitQueueCreate":
                            call = f"(intptr_t){intrinsic}(&source_threads, {mutex})"
                            failure, error_type = "== 0", "builtins.MemoryError"
                        elif op == "WaitQueueMutex":
                            call = f"(intptr_t){intrinsic}({mutex})"
                            failure = "== 0"
                        elif op == "MutexAcquire":
                            call = f"{intrinsic}({mutex}, {args['worker']}, {args['blocking']}, (double)({args['timeout']}))"
                            failure = "< 0"
                        elif op == "MutexAcquired":
                            call = f"({args['acquisition']} > 0)"
                        elif op == "MutexToken":
                            call = f"{intrinsic}({mutex}, {args['worker']})"
                            failure = "== 0"
                        elif op in {"MutexRelease", "MutexSuspend"}:
                            call = f"{intrinsic}({mutex}, {args['worker']}, {args['token']})"
                            failure = "<= 0"
                        elif op == "MutexRestore":
                            call = f"{intrinsic}({mutex}, {args['worker']}, {args['depth']})"
                            failure = "<= 0"
                        elif op == "MutexLocked":
                            call = f"{intrinsic}({mutex})"
                            failure = "< 0"
                        elif op == "LatchCreate":
                            invalid = f"(({args['participants']}) < 0 || ({args['generation']}) < 0)"
                            call = f"({invalid} ? 0 : (intptr_t){intrinsic}(&source_threads, {args['participants']}, {args['generation']}))"
                            failure, error_type = "== 0", "builtins.MemoryError"
                        elif op == 'BarrierCreate':
                            invalid = f"(({args['participants']}) <= 0 || (uint64_t)({args['participants']}) > INT64_MAX)"
                            call = f"({invalid} ? 0 : (intptr_t){intrinsic}(&source_threads, {args['participants']}, (double)({args['timeout']}), {args['finite']}))"
                            failure, error_type = '== 0', 'builtins.MemoryError'
                        elif op == 'BarrierWait':
                            call = f"{intrinsic}({latch}, (double)({args['timeout']}), {args['finite']})"
                            failure = '< 0'
                        elif op in {'BarrierAbort', 'BarrierReset'}:
                            call = f"{intrinsic}({latch})"
                            failure = '< 0'
                        elif op == "LatchArrive":
                            call = f"{intrinsic}({latch}, {args['generation']}, {args['count']})"
                            failure = "< 0"
                        elif op == "LatchReset":
                            call = f"{intrinsic}({latch}, {args['previous_generation']}, {args['generation']}, {args['participants']})"
                            failure = "< 0"
                        elif op == "ControlBarrier":
                            call = f"{intrinsic}({latch}, {args['generation']}, {args['participants']})"
                            if policy[2] == 4:
                                call = f"(({args['participants']}) != 1 ? -1 : ({call}))"
                            failure = "< 0"
                        elif op == "CompletionWait":
                            if not any(item.op == 'ThreadCreate' and item.res.id == instruction.args[0].id
                                       for part in function.blocks.values() for item in part.instrs):
                                raise ValueError('C CompletionWait requires an exact source thread handle')
                            call = f"{intrinsic}((turing_source_thread *)(uintptr_t)({args['handle']}))"
                            failure = "< 0"
                        elif op == "LatchSignal":
                            call = f"{intrinsic}({latch}, {args['generation']})"
                            failure = "< 0"
                        elif op in {"LatchWait", "LatchWaitTimeout"}:
                            call = (f"{intrinsic}({latch}, {args['generation']}, "
                                    f"(double)({args.get('timeout', '0')}), {args.get('finite', '0')})")
                            failure = "< 0"
                        elif op == "LatchDestroy":
                            call = f"{intrinsic}(&source_threads, {latch})"
                            failure = "< 0"
                        elif op == "WaiterRegister":
                            call = f"{intrinsic}({mutex}, {args['worker']}, {args['token']}, {latch})"
                            failure = "< 0"
                        elif op == "WaiterSelect":
                            call = f"(intptr_t){intrinsic}({mutex}, {args['worker']}, {args['token']})"
                        elif op == "WaiterRetire":
                            call = f"{intrinsic}({mutex}, {args['worker']}, {latch})"
                            failure = "< 0"
                        else:
                            raise ValueError("native synchronization primitive has no materialization")
                        if op in {'ControlBarrier', 'LatchArrive', 'LatchReset', 'LatchWait', 'LatchWaitTimeout', 'LatchSignal'}:
                            invalid_counts = [f"(({args[role]}) < 0)" for role in
                                              ('generation', 'previous_generation', 'participants', 'count') if role in args]
                            if invalid_counts:
                                call = f"(({' || '.join(invalid_counts)}) ? -1 : ({call}))"
                        body.append(f"        int64_t sync_status_{result_id} = (int64_t)({call});")
                        if op in {"MutexAcquire", "LatchWaitTimeout"}:
                            body.append(f'        if (sync_status_{result_id} < 0) turing_validation_error_named(97u, sync_status_{result_id} == -2 ? "builtins.OverflowError" : sync_status_{result_id} == -3 ? "builtins.ValueError" : "builtins.RuntimeError", "{op} failed");')
                        elif op in {'BarrierReset', 'LatchReset'}:
                            body.append(f'        if (sync_status_{result_id} < 0) turing_validation_error_named(97u, sync_status_{result_id} == -5 ? "builtins.MemoryError" : sync_status_{result_id} == -2 ? "builtins.OverflowError" : "builtins.RuntimeError", "{op} failed");')
                        elif op == 'BarrierWait':
                            body.append(f'        if (sync_status_{result_id} < 0) turing_validation_error_named(97u, sync_status_{result_id} == -4 ? "threading.BrokenBarrierError" : sync_status_{result_id} == -2 ? "builtins.OverflowError" : sync_status_{result_id} == -3 ? "builtins.ValueError" : sync_status_{result_id} == -5 ? "builtins.MemoryError" : "builtins.RuntimeError", "BarrierWait failed");')
                        elif op in {"LatchCreate", 'BarrierCreate'}:
                            body.append(f'        if (sync_status_{result_id} == 0) turing_validation_error_named(97u, {invalid} ? "builtins.ValueError" : "builtins.MemoryError", "{op} failed");')
                        elif failure is not None:
                            body.append(f'        if (sync_status_{result_id} {failure}) turing_validation_error_named(97u, "{error_type}", "{op} failed");')
                        if op == "MutexAcquire":
                            expression = f"(sync_status_{result_id} > 0 ? sync_status_{result_id} : 0)"
                        elif op in {"WaiterRegister", "MutexLocked"}:
                            expression = f"(sync_status_{result_id} > 0)"
                        elif instruction.res.dtype == "none":
                            expression = "0"
                        else:
                            expression = f"sync_status_{result_id}"
                        body.append(f"        {buffer_type(instruction.res)} t{result_id} = {expression};")
                        expressions[result_id] = f"t{result_id}"
                        integer_ids.add(result_id)
                        needs_validation_runtime = True
                        span.take(UnitKind.STATEMENT, result=instruction.res, args=instruction.args,
                                  instruction=instruction, extra_cells=(policy_cell,))
                        span.pending = None
                    except ValueError as error:
                        shortfalls.append(CEmissionShortfall(op, str(error)))
                    continue
                if op == "MemoryBarrier":
                    from .c_synchronization import fence_policy
                    try:
                        intrinsic, order, _scope, _semantics, _domain = fence_policy(module, instruction)
                    except ValueError as error:
                        shortfalls.append(CEmissionShortfall(op, str(error)))
                        continue
                    body.append(f"        {intrinsic}({order});")
                    # The dependency token is intentionally inert. Ordering
                    # comes from the emitted C11 fence and SSA dependencies.
                    result_id = int(instruction.res.id)
                    body.append(f"        const int64_t t{result_id} = 0;")
                    expressions[result_id] = f"t{result_id}"
                    continue
                if id(instruction) in aggregate_projection_instruction_ids:
                    # The native call binds these abstract tuple projections
                    # directly to caller-owned output storage.
                    span.pending = None
                    recorder.elided(
                        instruction,
                        binding=aggregate_projection_calls.get(id(instruction)),
                    )
                    continue
                if instruction.attributes.get("precision_section"):
                    precision_present = True
                if op in {"Phi", "phi"}:
                    # Defined by edge assignments; the declaration is
                    # hoisted below so every predecessor can reach it.
                    expressions[int(instruction.res.id)] = f"t{instruction.res.id}"
                    if is_integer(instruction.res):
                        integer_ids.add(int(instruction.res.id))
                    continue
                if op in {"Const", "const"}:
                    if "llvm_literal" in instruction.attributes:
                        from .ir_literals import decode_llvm_scalar_literal

                        try:
                            held = decode_llvm_scalar_literal(
                                instruction.attributes["llvm_literal"]
                            )
                        except ValueError as error:
                            shortfalls.append(CEmissionShortfall(
                                op, f"{error} in {fn}",
                            ))
                            continue
                    elif "values" in instruction.attributes:
                        held = instruction.attributes["values"]
                    else:
                        held = instruction.attributes.get(
                            "constant", instruction.attributes.get("value")
                        )
                    if held is None:
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"invalid repository SSA Const %t"
                            f"{instruction.res.id} carries None in {fn}; "
                            "None must use the explicit NoneValue operation",
                        ))
                        continue
                    pointer_depth = _pointer_value_depth(instruction.res)
                    if pointer_depth:
                        if not isinstance(held, int) or held != 0:
                            shortfalls.append(CEmissionShortfall(
                                op, f"pointer Const requires an explicit null literal in {fn}",
                            ))
                            continue
                        result_id = int(instruction.res.id)
                        pointer_type = buffer_type(instruction.res) + " *" * pointer_depth
                        body.append(f"        {pointer_type}t{result_id} = 0;")
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"t{result_id}"
                        continue
                    if isinstance(held, (list, tuple)):
                        if _aggregate_contains_text(held):
                            token_value_ids.add(int(instruction.res.id))
                        try:
                            flattened = _flatten_numeric_aggregate(held)
                        except TypeError as error:
                            shortfalls.append(CEmissionShortfall(
                                op, f"{error} in {fn}",
                            ))
                            continue
                        result_id = int(instruction.res.id)
                        if (
                            len(flattened) == 1
                            and _declared_span_rank(instruction.res) == 0
                            and not tuple(instruction.res.shape or ())
                            and result_id not in aggregate_constant_types
                        ):
                            # Frontend index construction often preserves a
                            # one-limb tuple payload after shape specialization.
                            # Its USE is scalar (arithmetic into a GEP offset),
                            # so retain the value and discard only the obsolete
                            # aggregate wrapper.
                            held = flattened[0]
                        else:
                            element_type = buffer_type(instruction.res)
                            if element_type.rstrip().endswith("*"):
                                shortfalls.append(CEmissionShortfall(
                                    op, "numeric aggregate has no exact scalar "
                                    f"element storage contract in {fn}",
                                ))
                                continue
                            # ISO C has no zero-length arrays.  An empty authored
                            # aggregate has no legal element load, so one inert
                            # backing limb preserves every observable operation.
                            literals = tuple(
                                _c_numeric_literal(value, element_type)
                                for value in flattened
                            ) or (_c_numeric_literal(0, element_type),)
                            body.append(
                                f"        {element_type} t{result_id}[] = {{"
                                + ", ".join(literals) + "};"
                            )
                            expressions[result_id] = f"t{result_id}"
                            addresses[result_id] = f"t{result_id}"
                            continue
                    if isinstance(held, (str, bytes)):
                        # Keys share the runtime container token namespace;
                        # parsing or floating-point conversion loses identity.
                        held = string_token(held)
                        token_value_ids.add(int(instruction.res.id))
                    if isinstance(held, slice):
                        shortfalls.append(CEmissionShortfall(
                            op,
                            "semantic slice selector "
                            f"%t{instruction.res.id} survived tensor/layout "
                            f"settlement in {fn}; its Indexed consumer must "
                            "be normalized with an authoritative source "
                            "shape before C emission",
                        ))
                        continue
                    if is_integer(instruction.res) or isinstance(held, int):
                        expressions[int(instruction.res.id)] = _c_numeric_literal(held, buffer_type(instruction.res))
                        integer_ids.add(int(instruction.res.id))
                    else:
                        numeric = float(held)
                        expressions[int(instruction.res.id)] = (
                            "NAN" if math.isnan(numeric)
                            else "INFINITY" if numeric > 0 and math.isinf(numeric)
                            else "(-INFINITY)" if math.isinf(numeric)
                            else numeric.hex()
                        )
                    result_id = int(instruction.res.id)
                    constant_shape = tuple(instruction.res.shape or ())
                    if constant_shape:
                        if any(not isinstance(extent, int) or extent < 0 for extent in constant_shape):
                            shortfalls.append(CEmissionShortfall(
                                op, f"scalar constant has unresolved tensor shape in {fn}",
                            ))
                            continue
                        # Shape settlement can turn a scalar constant into a
                        # one-element tensor carried by a loop. Its literal is
                        # still a value, never a native storage address. A
                        # scalar Const payload with shape is a tensor splat.
                        count = math.prod(constant_shape)
                        element_type = buffer_type(instruction.res)
                        storage = activation_array(element_type, max(1, count))
                        literal = expressions[result_id]
                        body.append(
                            f"        for (size_t const_i_{result_id} = 0; "
                            f"const_i_{result_id} < {count}; ++const_i_{result_id}) "
                            f"{storage}[const_i_{result_id}] = ({element_type})({literal});"
                        )
                        expressions[result_id] = storage
                        addresses[result_id] = storage
                        address_buffer_types[result_id] = element_type
                    else:
                        # Pointer propagation means a downstream native helper
                        # consumes this scalar by address.  A tensor-table
                        # scratch declaration for the same semantic id is not
                        # its value; passing that zero-initialized scratch loses
                        # the authored constant.  Materialize the scalar itself
                        # and make its address authoritative.
                        literal = expressions[result_id]
                        body.append(
                            f"        {buffer_type(instruction.res)} "
                            f"t{result_id} = {literal};"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        address_buffer_types[result_id] = buffer_type(instruction.res)
                    continue
                if op in {"Br", "br"}:
                    target = str(instruction.attributes.get("target"))
                    if trace_this_function:
                        pending_trace.clear()
                        body.append(
                            f"        turing_trace_event({_trace_text(fn)}, "
                            f"{_trace_text(block_name)}, {_trace_text('Br -> ' + target)});"
                        )
                    span.take_pending()
                    body.extend(phi_edge_assignments(block_name, target))
                    span.take(
                        UnitKind.PHI_EDGE_ASSIGNMENT,
                        args=phi_edge_values(block_name, target),
                    )
                    body.append(f"        goto {_c_label(target)};")
                    continue
                if op in {"CondBr", "condbr"}:
                    on_true = str(instruction.attributes.get("true_target"))
                    on_false = str(instruction.attributes.get("false_target"))
                    # A branch takes ONE truth value; scalar_operand reads
                    # element 0 of a shaped value, so a (4,) mask would branch
                    # every lane on lane 0.  Same refusal as the LLVM lane.
                    condition_shape = tuple(
                        getattr(instruction.args[0], "shape", ()) or ())
                    if (
                        condition_shape
                        and all(hasattr(extent, "__index__")
                                for extent in condition_shape)
                        and math.prod(condition_shape) > 1
                    ):
                        shortfalls.append(CEmissionShortfall(
                            op,
                            "conditional branch on a multi-element condition "
                            f"%t{int(instruction.args[0].id)} shape "
                            f"{condition_shape!r} ({math.prod(condition_shape)} "
                            f"elements) -> {on_true}/{on_false} in {fn}: a "
                            "branch takes one truth value; elementwise "
                            "selection is where",
                        ))
                        continue
                    condition = scalar_operand(instruction.args[0])
                    if condition is None:
                        continue
                    if trace_this_function:
                        pending_trace.clear()
                        body.append(
                            f"        turing_trace_i64({_trace_text(fn)}, "
                            f"{_trace_text(block_name)}, "
                            f"{_trace_text(f'CondBr %t{instruction.args[0].id} ? {on_true} : {on_false}')}, "
                            f"(long long)({condition}));"
                        )
                    body.append(f"        if ({condition}) {{")
                    span.take_pending()
                    body.extend(
                        "    " + line
                        for line in phi_edge_assignments(block_name, on_true)
                    )
                    span.take(
                        UnitKind.PHI_EDGE_ASSIGNMENT,
                        args=phi_edge_values(block_name, on_true),
                    )
                    body.append(f"            goto {_c_label(on_true)};")
                    body.append("        } else {")
                    span.take_pending()
                    body.extend(
                        "    " + line
                        for line in phi_edge_assignments(block_name, on_false)
                    )
                    span.take(
                        UnitKind.PHI_EDGE_ASSIGNMENT,
                        args=phi_edge_values(block_name, on_false),
                    )
                    body.append(f"            goto {_c_label(on_false)};")
                    body.append("        }")
                    continue
                if op == "Trap" and instruction.attributes.get("fault_exit"):
                    # A checked fault already recorded its validation code;
                    # the exit publishes no outputs and leaves through the
                    # activation-storage cleanup.
                    span.take_pending()
                    body.append(f"        goto cleanup_{_c_symbol(fn)};")
                    continue
                if op in {"Ret", "ret", "Return", "return"}:
                    if trace_this_function:
                        pending_trace.clear()
                        for returned in instruction.args:
                            held = expressions.get(int(returned.id))
                            label = _trace_text(f"RET %t{returned.id}")
                            if held is None:
                                body.append(
                                    f"        turing_trace_event({_trace_text(fn)}, "
                                    f"{_trace_text(block_name)}, {label});"
                                )
                                continue
                            try:
                                returned_type = buffer_type(returned)
                            except Exception:  # noqa: BLE001
                                returned_type = "void *"
                            body.extend(value_trace_lines(
                                _trace_text(fn), _trace_text(block_name), label,
                                returned, held, returned_type,
                            ))
                    span.take_pending()
                    body.extend(output_publications(tuple(instruction.args)))
                    span.take(
                        UnitKind.OUTPUT_STORE,
                        args=(*instruction.args, *native_outputs[fn]),
                        extra_cells=tuple(dict.fromkeys(
                            owned_publication_causes,
                        )),
                    )
                    # Outputs live in caller-visible buffers already. Route
                    # every exit through the activation-storage cleanup.
                    body.append(f"        goto cleanup_{_c_symbol(fn)};")
                    continue
                if (
                    op == "stream_publish"
                    or instruction.attributes.get("callee")
                    == "turing_stream_publish"
                ):
                    # This C artifact has no text sink.  Match the LLVM
                    # module lane's sinkless contract: publication is an
                    # optional observation, not a missing native callee.
                    continue
                if (
                    op in {"max", "min", "all", "any", "sum"}
                    and instruction.res is not None
                    and (
                        len(instruction.args) == 1
                        or (op == "sum" and len(instruction.args) == 2)
                    )
                    and not tuple(instruction.res.shape or ())
                ):
                    # Flat tensor reduction to a scalar (the dt controller's
                    # max-wave-speed / all-finite metrics). The SEMANTIC
                    # element count comes from the tensor descriptor, never
                    # the storage arena bound -- scanning the arena would
                    # read unrelated aliased slots.
                    source = instruction.args[0]
                    descriptor = (
                        tensor_table.by_id(int(source.id))
                        if tensor_table is not None else None
                    )
                    count = None
                    if (
                        descriptor is not None
                        and descriptor.metadata_state == "static"
                        and descriptor.static_element_count
                    ):
                        count = int(descriptor.static_element_count)
                    elif heap_element(source) is not None:
                        # Program: ``ys = [5] * (n % 4); ys.append(n);
                        # sum(ys)`` (E22a; lane E).  Wrong record: a heap
                        # sequence's operand is its pointer CELL, shape
                        # (1,), so the cell's extent was read as one row and
                        # the reduction added the arena ADDRESS (silently
                        # wrong for ints, a compile error for floats).  Rule:
                        # a heap cell's rows are its live length, below.
                        pass
                    else:
                        source_shape = tuple(source.shape or ())
                        if source_shape and all(
                            isinstance(item, int) for item in source_shape
                        ):
                            count = math.prod(source_shape)
                        elif not source_shape and (
                            source.accounting or {}
                        ).get("program_abi_storage") not in {
                            "span", "sequence",
                        }:
                            # A shapeless SCALAR reduces to itself.  A span
                            # whose shape is unknown is not one element: it
                            # has no static count and is refused below.
                            count = 1
                    empty_guard = None
                    if count is None:
                        # Program: ``xs = [n, 7, -2, n * 2]; max(xs)`` and
                        # ``sum(collect(n))`` (scratch c104, c116).  Wrong
                        # record: a resident sequence's reduction was refused
                        # for want of a static count, though its live length
                        # is the sequence's own length cell (the formal whose
                        # ``sequence_length_for`` names it).  Rule: a
                        # sequence of scalar rows reduces over its live
                        # length; ``max``/``min`` of no rows raises (Python's
                        # ValueError) through the validation runtime.
                        parts = sequence_extent_parts(source)
                        if parts is not None and not tuple(parts[1]):
                            count = f"(ptrdiff_t)({parts[0]})"
                            if op in {"max", "min"}:
                                empty_guard = count
                    if (count is None and descriptor is not None
                            and descriptor.metadata_state == "dynamic"
                            and descriptor.element_count_value_id is not None):
                        # Program: private mixed broadcast -> sum().item().
                        # Region3 source8 has exact count formal4129 paired
                        # with its producer's projected metadata. Requiring
                        # a public input extent lost that private geometry.
                        # Use the same concorded metadata reader as `extent`.
                        bound = bound_tensor_extent_formals(
                            source, descriptor, "element_count",
                            int(descriptor.element_count_value_id),
                        )
                        if len(bound) == 1:
                            formal = formals_by_id.get(next(iter(bound)))
                            held = (scalar_operand(formal)
                                    if formal is not None else None)
                            if held is not None:
                                count = f"(ptrdiff_t)({held})"
                                if op in {"max", "min"}:
                                    empty_guard = count
                    if count is None and _runtime_sized_span(source):
                        # Program: ``def f(x, y): return (x * y).sum()``
                        # over rank-1 spans of runtime length.  Rule: a
                        # runtime-sized span reduces over its element count,
                        # the extent slot its elementwise producer is sized by.
                        slot = extent_slot(
                            fn, int(source.id), "element_count", None,
                        )
                        if slot is not None:
                            count = f"(ptrdiff_t)(extents[{slot}])"
                            if op in {"max", "min"}:
                                empty_guard = count
                    if count is None:
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"flat {op} reduction over %t{source.id} has no "
                            f"static semantic element count in {fn}",
                        ))
                        continue
                    if empty_guard is not None:
                        prototype = (
                            "void turing_validation_error(uint32_t error_code);"
                        )
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                    result_id = int(instruction.res.id)
                    result_type = buffer_type(instruction.res)
                    # ``builtins.sum(iterable, start)``: the start operand
                    # is the accumulator's initial value (0 when omitted).
                    sum_start = "0"
                    if op == "sum" and len(instruction.args) == 2:
                        sum_start = scalar_operand(instruction.args[1])
                        if sum_start is None:
                            continue
                    # ``sum(xs)`` of Python ints: each step is int ``+``.
                    checked_sum = (
                        op == "sum" and result_type == "int64_t"
                        and _python_int_overflow_checked(instruction)
                    )
                    if checked_sum:
                        prototype = (
                            "void turing_validation_error(uint32_t error_code);"
                        )
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                    if count == 1 and checked_sum:
                        scalar = scalar_operand(source)
                        if scalar is None:
                            continue
                        body.append(
                            f"        int64_t t{result_id} = 0; "
                            f"if (__builtin_add_overflow((int64_t)({sum_start}), "
                            f"(int64_t)({scalar}), &t{result_id})) "
                            f"turing_validation_error({_INT_OVERFLOW_CODE}u);"
                        )
                    elif count == 1:
                        scalar = scalar_operand(source)
                        if scalar is None:
                            continue
                        rendered = (
                            scalar if op in {"max", "min"}
                            else f"(({result_type})({sum_start}) + "
                            f"({result_type})({scalar}))" if op == "sum"
                            else f"((({scalar}) != 0.0) ? 1.0 : 0.0)"
                        )
                        body.append(
                            f"        {result_type} t{result_id} = "
                            f"{rendered};"
                        )
                    else:
                        # A heap-owned sequence's operand is its pointer
                        # CELL; the rows are one load away (``heap_data``).
                        heap_layout = heap_element(source)
                        source_address = (
                            heap_data(source) if heap_layout is not None
                            else address_operand(source)
                        )
                        if source_address is None:
                            continue
                        if heap_layout is not None:
                            from ..transmogrifier.dtype_layout import layout_for
                            element_type = _buffer_c_type(
                                layout_for(heap_layout).name
                            )
                        else:
                            element_type = buffer_type(source)
                        if op in {"max", "min"}:
                            # ``xs.max()`` (and an unstamped reduction) is
                            # numpy's fold: NaN propagates, a tie takes the
                            # later row.  Builtin ``max(xs)`` is CPython's
                            # scan: only a strictly greater row replaces the
                            # running value, so a leading NaN stays.
                            step = (
                                f"turing_red_{result_id} = " + c_step(
                                    max_step_rule(instruction) or NUMPY,
                                    op == "max", f"turing_red_{result_id}",
                                    f"turing_red_{result_id}_v",
                                ) + ";"
                            )
                            initial = f"turing_red_{result_id}_src[0]"
                            start = 1
                        elif op == "sum":
                            # Left to right from ``start``, as Python adds.
                            step = (
                                f"if (__builtin_add_overflow("
                                f"turing_red_{result_id}, "
                                f"(int64_t)turing_red_{result_id}_v, "
                                f"&turing_red_{result_id})) "
                                f"turing_validation_error({_INT_OVERFLOW_CODE}u);"
                                if checked_sum else
                                f"turing_red_{result_id} += "
                                f"({result_type})turing_red_{result_id}_v;"
                            )
                            initial = f"({result_type})({sum_start})"
                            start = 0
                        elif op == "all":
                            # NaN is truthy (NaN != 0), matching Python.
                            step = (
                                f"if (turing_red_{result_id}_v == 0.0) "
                                f"turing_red_{result_id} = 0.0;"
                            )
                            initial = "1.0"
                            start = 0
                        else:  # any
                            step = (
                                f"if (turing_red_{result_id}_v != 0.0) "
                                f"turing_red_{result_id} = 1.0;"
                            )
                            initial = "0.0"
                            start = 0
                        # ``max``/``min`` of no rows records the error and
                        # never reads a row (an empty arena has none).
                        body.extend((
                            f"        {result_type} t{result_id} = 0;",
                            (
                                f"        if ({empty_guard} <= 0) "
                                "turing_validation_error(74u); else {"
                                if empty_guard is not None else "        {"
                            ),
                            f"        const {element_type} *turing_red_"
                            f"{result_id}_src = (const {element_type} *)"
                            f"({source_address});",
                            f"        {result_type} turing_red_{result_id} "
                            f"= {initial};",
                            f"        for (ptrdiff_t turing_red_{result_id}"
                            f"_i = {start}; turing_red_{result_id}_i < "
                            f"{count}; ++turing_red_{result_id}_i) {{",
                            f"            const {element_type} turing_red_"
                            f"{result_id}_v = turing_red_{result_id}_src["
                            f"turing_red_{result_id}_i];",
                            f"            {step}",
                            "        }",
                            f"        t{result_id} = turing_red_{result_id};",
                            "        }",
                        ))
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"&t{result_id}"
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    continue
                if (
                    op.casefold() in {"norm", "dot", "argmin"}
                    and instruction.res is not None
                ):
                    operation = op.casefold()
                    expected_arity = 2 if operation == "dot" else 1
                    if len(instruction.args) != expected_arity:
                        shortfalls.append(CEmissionShortfall(
                            op, f"{operation} has wrong arity in {fn}",
                        ))
                        continue
                    sources = tuple(instruction.args)
                    source_shapes = tuple(
                        tuple(source.shape or ()) for source in sources
                    )
                    if any(
                        not shape
                        or any(not isinstance(extent, int) for extent in shape)
                        for shape in source_shapes
                    ):
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"{operation} requires static source shapes in {fn}",
                        ))
                        continue
                    counts = tuple(math.prod(shape) for shape in source_shapes)
                    if len(set(counts)) != 1:
                        shortfalls.append(CEmissionShortfall(
                            op, f"{operation} operand extents disagree in {fn}",
                        ))
                        continue
                    source_addresses = tuple(
                        address_operand(source) for source in sources
                    )
                    if any(address is None for address in source_addresses):
                        continue
                    count = counts[0]
                    result_id = int(instruction.res.id)
                    result_type = buffer_type(instruction.res)
                    left_type = buffer_type(sources[0])
                    left = (
                        f"((const {left_type} *)({source_addresses[0]}))"
                    )
                    if operation == "argmin":
                        body.extend((
                            f"        {result_type} t{result_id} = 0;",
                            f"        for (ptrdiff_t r{result_id} = 1; "
                            f"r{result_id} < {count}; ++r{result_id}) "
                            f"if ({left}[r{result_id}] < "
                            f"{left}[(ptrdiff_t)t{result_id}]) "
                            f"t{result_id} = ({result_type})r{result_id};",
                        ))
                        integer_ids.add(result_id)
                    else:
                        product = f"({left}[r{result_id}] * {left}[r{result_id}])"
                        if operation == "dot":
                            right_type = buffer_type(sources[1])
                            right = (
                                f"((const {right_type} *)"
                                f"({source_addresses[1]}))"
                            )
                            product = (
                                f"({left}[r{result_id}] * "
                                f"{right}[r{result_id}])"
                            )
                        body.extend((
                            f"        {result_type} t{result_id} = 0;",
                            f"        for (ptrdiff_t r{result_id} = 0; "
                            f"r{result_id} < {count}; ++r{result_id}) "
                            f"t{result_id} += {product};",
                        ))
                        if operation == "norm":
                            body.append(
                                f"        t{result_id} = "
                                f"({result_type})sqrt((double)t{result_id});"
                            )
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"&t{result_id}"
                    continue
                if (
                    op.casefold() == "matmul"
                    and instruction.res is not None
                    and len(instruction.args) == 2
                ):
                    left_value, right_value = instruction.args
                    left_shape = tuple(left_value.shape or ())
                    right_shape = tuple(right_value.shape or ())
                    if not (
                        len(left_shape) == len(right_shape) == 2
                        and all(isinstance(extent, int) for extent in left_shape)
                        and all(isinstance(extent, int) for extent in right_shape)
                        and left_shape[1] == right_shape[0]
                    ):
                        shortfalls.append(CEmissionShortfall(
                            op, f"matmul requires agreeing static rank-two shapes in {fn}",
                        ))
                        continue
                    left_address = address_operand(left_value)
                    right_address = address_operand(right_value)
                    result_id = int(instruction.res.id)
                    destination = addresses.get(
                        result_id, expressions.get(result_id)
                    )
                    if left_address is None or right_address is None:
                        continue
                    m, n = map(int, left_shape)
                    p = int(right_shape[1])
                    result_type = buffer_type(instruction.res)
                    if destination is None:
                        destination = activation_array(result_type, m * p)
                    left_type = buffer_type(left_value)
                    right_type = buffer_type(right_value)
                    body.extend((
                        f"        for (ptrdiff_t mm_i_{result_id} = 0; "
                        f"mm_i_{result_id} < {m}; ++mm_i_{result_id})",
                        f"            for (ptrdiff_t mm_j_{result_id} = 0; "
                        f"mm_j_{result_id} < {p}; ++mm_j_{result_id}) {{",
                        f"                {result_type} mm_v_{result_id} = 0;",
                        f"                for (ptrdiff_t mm_k_{result_id} = 0; "
                        f"mm_k_{result_id} < {n}; ++mm_k_{result_id})",
                        f"                    mm_v_{result_id} += "
                        f"((const {left_type} *)({left_address}))"
                        f"[mm_i_{result_id} * {n} + mm_k_{result_id}] * "
                        f"((const {right_type} *)({right_address}))"
                        f"[mm_k_{result_id} * {p} + mm_j_{result_id}];",
                        f"                (({result_type} *)({destination}))"
                        f"[mm_i_{result_id} * {p} + mm_j_{result_id}] = "
                        f"mm_v_{result_id};",
                        "            }",
                    ))
                    expressions[result_id] = destination
                    addresses[result_id] = destination
                    address_buffer_types[result_id] = result_type
                    continue
                if (
                    op.casefold() == "full"
                    and instruction.res is not None
                    and instruction.args
                ):
                    shape = tuple(instruction.res.shape or ())
                    if not shape or any(
                        not isinstance(extent, int) for extent in shape
                    ):
                        shortfalls.append(CEmissionShortfall(
                            op, f"full requires a static result shape in {fn}",
                        ))
                        continue
                    fill_value = instruction.args[-1]
                    fill = scalar_operand(fill_value)
                    if fill is None:
                        continue
                    result_id = int(instruction.res.id)
                    result_type = buffer_type(instruction.res)
                    count = math.prod(shape)
                    destination = addresses.get(
                        result_id, expressions.get(result_id)
                    )
                    if destination is None:
                        destination = activation_array(result_type, count)
                    body.append(
                        f"        for (ptrdiff_t fill_i_{result_id} = 0; "
                        f"fill_i_{result_id} < {count}; ++fill_i_{result_id}) "
                        f"(({result_type} *)({destination}))"
                        f"[fill_i_{result_id}] = ({result_type})({fill});"
                    )
                    expressions[result_id] = destination
                    addresses[result_id] = destination
                    address_buffer_types[result_id] = result_type
                    continue
                if op == "extent" and instruction.res is not None and instruction.args:
                    source = instruction.args[0]
                    descriptor = (
                        tensor_table.by_id(int(source.id))
                        if tensor_table is not None else None
                    )
                    dynamic = bool(
                        descriptor is not None
                        and descriptor.metadata_state != "static"
                    ) or bool(
                        storage_requirements_by_function.get(fn, {}).get(
                            int(source.id)
                        )
                        and storage_requirements_by_function[fn][
                            int(source.id)
                        ].dynamic
                    ) or any(
                        not isinstance(item, int)
                        for item in tuple(source.shape or ())
                    )
                    resolved_static_shape = None
                    if dynamic:
                        # The origin walk can prove a runtime shape is in
                        # fact static (an identity-ledger chain terminating
                        # at a static descriptor). That downgrade is exact:
                        # the specialized program cannot present any other
                        # shape at this site.
                        resolved_origin = resolve_span_origin(
                            fn, int(source.id)
                        )
                        if (
                            resolved_origin is not None
                            and resolved_origin[0] == "static"
                        ):
                            resolved_static_shape = tuple(resolved_origin[1])
                            dynamic = False
                    if resolved_static_shape is not None:
                        shape = resolved_static_shape
                    elif descriptor is not None and not dynamic:
                        shape = tuple(map(int, descriptor.shape))
                    elif not dynamic:
                        try:
                            shape = tuple(map(int, source.shape or ()))
                        except (TypeError, ValueError):
                            shortfalls.append(CEmissionShortfall(
                                op, f"unresolved extent for %t{source.id} in {fn}",
                            ))
                            continue
                    kind = str(instruction.attributes.get("extent_kind") or "")
                    result_id = int(instruction.res.id)
                    if dynamic:
                        # Program: a computed arange span crosses root ->
                        # cast region -> sum region.  Each private region has
                        # exact shape/rank/count formals on the concorded
                        # metadata call edge.  Its local `extent` result is
                        # a read of that formal, not a new public extent
                        # slot.  Use the call binding and this descriptor's
                        # own extent identity before querying public storage.
                        bound_formals = bound_tensor_extent_formals(
                            source, descriptor, kind, result_id,
                        )
                        if len(bound_formals) == 1:
                            formal_id = next(iter(bound_formals))
                            expressions[result_id] = expressions[formal_id]
                            # arange -> cast -> sum: the cast Alloca read
                            # count4004 through this expression, while its
                            # kernel Call still took the unwritten out4004
                            # address. Both are views of the same exact input
                            # metadata formal and must use its live cell.
                            addresses[result_id] = addresses[formal_id]
                            object_expressions[id(instruction.res)] = expressions[formal_id]
                            object_addresses[id(instruction.res)] = addresses[formal_id]
                            if kind != "shape":
                                integer_ids.add(result_id)
                            continue
                        sequence_extent = sequence_extent_parts(source)
                        if sequence_extent is not None:
                            live_length, row_shape = sequence_extent
                            sequence_shape = (live_length, *map(str, row_shape))
                            sequence_rank = 1 + len(row_shape)
                            if kind == "rank":
                                expressions[result_id] = str(sequence_rank)
                                integer_ids.add(result_id)
                                continue
                            if kind == "shape":
                                values = ", ".join(
                                    f"(int32_t)({item})"
                                    for item in sequence_shape
                                )
                                body.append(
                                    f"        int32_t t{result_id}[] = "
                                    f"{{{values}}};"
                                )
                                expressions[result_id] = f"t{result_id}"
                                addresses[result_id] = f"t{result_id}"
                                continue
                            if kind == "dim":
                                axis = int(instruction.attributes.get(
                                    "axis", 0
                                ))
                                if -sequence_rank <= axis < sequence_rank:
                                    expressions[result_id] = str(
                                        sequence_shape[axis % sequence_rank]
                                    )
                                    integer_ids.add(result_id)
                                    continue
                            if kind in {"element_count", "numel"}:
                                row_width = math.prod(row_shape or (1,))
                                expressions[result_id] = (
                                    f"(({live_length}) * {row_width})"
                                )
                                integer_ids.add(result_id)
                                continue
                        rank = (
                            len(tuple(source.shape or ()))
                            or int((source.accounting or {}).get(
                                "program_abi_rank", 0
                            ))
                            or (
                                int(instruction.res.shape[0])
                                if kind == "shape"
                                and tuple(instruction.res.shape or ())
                                and isinstance(instruction.res.shape[0], int)
                                else 0
                            )
                        )
                        if kind == "rank" and rank:
                            expressions[result_id] = str(rank)
                            integer_ids.add(result_id)
                            continue
                        if kind == "shape" and rank:
                            slots = tuple(
                                extent_slot(fn, int(source.id), "shape", axis)
                                for axis in range(rank)
                            )
                            if any(slot is None for slot in slots):
                                shortfalls.append(CEmissionShortfall(
                                    op, f"dynamic shape for %t{source.id} has no "
                                    f"public storage origin in {fn}",
                                ))
                                continue
                            values = ", ".join(
                                f"(int32_t)extents[{slot}]" for slot in slots
                            )
                            body.append(
                                f"        int32_t t{result_id}[] = "
                                f"{{{values}}};"
                            )
                            expressions[result_id] = f"t{result_id}"
                            addresses[result_id] = f"t{result_id}"
                            continue
                        if kind == "shape":
                            # A whole-shape request with unknown rank has no
                            # per-axis slots to register; a ('shape', None)
                            # row could never be measured by the wrapper.
                            shortfalls.append(CEmissionShortfall(
                                op,
                                f"dynamic shape for %t{source.id} has "
                                f"unknown rank in {fn}",
                            ))
                            continue
                        axis = (
                            int(instruction.attributes.get("axis", 0))
                            if kind == "dim" else None
                        )
                        slot = extent_slot(
                            fn, int(source.id),
                            "dim" if kind == "dim" else kind,
                            axis,
                        )
                        if slot is None:
                            shortfalls.append(CEmissionShortfall(
                                op, f"dynamic extent for %t{source.id} has no "
                                f"public storage origin in {fn}",
                            ))
                            continue
                        # Private rank-one gather's extent(indices) is both
                        # a native index_count actual and a region metadata
                        # output. The output destination is prebound in
                        # addresses, but it is not written until Ret. Passing
                        # that address to index_select read an uninitialized
                        # count. Materialize this SSA int32 result from the
                        # public int64 extent slot now; Ret later publishes
                        # this same cell to the output destination.
                        extent_local = f"t{result_id}"
                        prototype = (
                            "void turing_validation_error(uint32_t error_code);"
                        )
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                        body.append(
                            f"        int32_t {extent_local} = 0;"
                        )
                        body.append(
                            f"        if (extents[{slot}] < 0 || "
                            f"extents[{slot}] > INT32_MAX) "
                            f"turing_validation_error({_INT_OVERFLOW_CODE}u); "
                            f"else {extent_local} = "
                            f"(int32_t)(extents[{slot}]);"
                        )
                        expressions[result_id] = extent_local
                        addresses[result_id] = f"&{extent_local}"
                        object_expressions[id(instruction.res)] = extent_local
                        object_addresses[id(instruction.res)] = f"&{extent_local}"
                        integer_ids.add(result_id)
                        continue
                    if kind == "shape":
                        values = ", ".join(map(str, shape)) or "0"
                        body.append(
                            f"        int32_t t{result_id}[] = {{{values}}};"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"t{result_id}"
                    else:
                        if kind in {"element_count", "numel"}:
                            value = 1
                            for extent in shape:
                                value *= extent
                        elif kind == "rank":
                            value = len(shape)
                        elif kind == "dim":
                            axis = int(instruction.attributes.get("axis", 0))
                            if not shape or not (-len(shape) <= axis < len(shape)):
                                shortfalls.append(CEmissionShortfall(
                                    op, f"axis {axis} is outside shape {shape!r} in {fn}",
                                ))
                                continue
                            value = shape[axis % len(shape)]
                        else:
                            shortfalls.append(CEmissionShortfall(
                                op, f"unknown extent kind {kind!r} in {fn}",
                            ))
                            continue
                        expressions[result_id] = str(int(value))
                        integer_ids.add(result_id)
                    continue
                if (
                    op in {"clone", "copy", "detach", "contiguous"}
                    and instruction.res is not None
                    and len(instruction.args) == 1
                ):
                    source_value = instruction.args[0]
                    result_id = int(instruction.res.id)
                    source = address_operand(source_value)
                    destination = addresses.get(
                        result_id, expressions.get(result_id)
                    )
                    result_shape = tuple(instruction.res.shape or ())
                    source_shape = tuple(source_value.shape or ())
                    count = None
                    if result_shape and all(
                        isinstance(item, int) for item in result_shape
                    ):
                        count = math.prod(result_shape)
                    elif source_shape and all(
                        isinstance(item, int) for item in source_shape
                    ):
                        count = math.prod(source_shape)
                    else:
                        requirement = storage_requirements_by_function.get(
                            fn, {}
                        ).get(result_id)
                        if (
                            requirement is not None
                            and not requirement.dynamic
                            and requirement.element_count is not None
                        ):
                            count = int(requirement.element_count)
                    if source is None:
                        continue
                    if count is None and not result_shape and not source_shape:
                        value = scalar_operand(source_value)
                        if value is None:
                            continue
                        result_type = _scalar_c_type(instruction.res.dtype)
                        body.append(
                            f"        {result_type} t{result_id} = "
                            f"({result_type})({value});"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        if _is_integer_dtype(instruction.res.dtype):
                            integer_ids.add(result_id)
                        continue
                    if (
                        destination is None and count is not None
                        and result_shape
                    ):
                        # A copy no output owns is a value of this frame: it
                        # gets frame storage of its static extent, as an
                        # elementwise span result does
                        # (``emit_elementwise_span``).  Measured on the
                        # signal-core elementwise loop
                        # (``ir_identities.scalarize_elementwise_
                        # transcendentals``), whose intermediate result is a
                        # clone it then fills: "has no bounded destination".
                        destination = activation_array(
                            buffer_type(instruction.res), int(count),
                        )
                        expressions[result_id] = destination
                        addresses[result_id] = destination
                        object_expressions[id(instruction.res)] = destination
                        object_addresses[id(instruction.res)] = destination
                        address_buffer_types[result_id] = buffer_type(
                            instruction.res
                        )
                    if destination is None or count is None:
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"native tensor copy %t{result_id} has no bounded "
                            f"destination in {fn}",
                        ))
                        continue
                    body.append(
                        f"        (void)memcpy({destination}, {source}, "
                        f"(size_t)({int(count)}) * "
                        f"sizeof({buffer_type(instruction.res)}));"
                    )
                    continue
                if op == "PointerArray" and instruction.res is not None:
                    args = [address_operand(value) for value in instruction.args]
                    if any(value is None for value in args):
                        continue
                    if any(
                        buffer_type(value) != "double"
                        for value in instruction.args
                    ):
                        shortfalls.append(CEmissionShortfall(
                            op,
                            "pointer arrays currently require float64 tensor "
                            f"buffers in {fn}",
                        ))
                        continue
                    result_id = int(instruction.res.id)
                    body.append(
                        f"        double *t{result_id}[] = {{"
                        + ", ".join(args) + "};"
                    )
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"t{result_id}"
                    continue
                if op in ("Call", "call"):
                    callee = str(instruction.attributes.get("callee") or "")
                    target = module.functions.get(callee)
                    rendered_intrinsic = _C_MATH_INTRINSICS.get(callee)
                    if rendered_intrinsic is not None:
                        args = [scalar_operand(value) for value in instruction.args]
                        if any(value is None for value in args):
                            continue
                        if instruction.res is None:
                            shortfalls.append(CEmissionShortfall(
                                op, f"math intrinsic {callee!r} has no result in {fn}",
                            ))
                            continue
                        result_id = int(instruction.res.id)
                        result_type = _scalar_c_type(instruction.res.dtype)
                        if _is_integer_dtype(instruction.res.dtype):
                            integer_ids.add(result_id)
                        body.append(
                            f"        "
                            f"{result_type} t{result_id} = "
                            f"{rendered_intrinsic}(" + ", ".join(args) + ");"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        continue
                    if callee in {"llvm.fcmp.ord", "llvm.fcmp.uno"}:
                        args = [scalar_operand(value) for value in instruction.args]
                        if any(value is None for value in args) or len(args) != 2:
                            continue
                        if instruction.res is None:
                            shortfalls.append(CEmissionShortfall(
                                op, f"floating comparison {callee!r} has no result in {fn}",
                            ))
                            continue
                        result_id = int(instruction.res.id)
                        relation = "&&" if callee.endswith("ord") else "||"
                        negate = "!" if callee.endswith("ord") else ""
                        body.append(
                            f"        "
                            f"long long t{result_id} = "
                            f"({negate}isnan({args[0]}) {relation} "
                            f"{negate}isnan({args[1]}));"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        integer_ids.add(result_id)
                        continue
                    if callee.startswith("llvm.memcpy") and len(
                        instruction.args
                    ) >= 3:
                        destination = address_operand(instruction.args[0])
                        source = address_operand(instruction.args[1])
                        count = scalar_operand(instruction.args[2])
                        if None not in {destination, source, count}:
                            body.append(
                                f"        (void)memcpy({destination}, {source}, "
                                f"(size_t)({count}));"
                            )
                        continue
                    if callee.startswith("llvm.memset") and len(
                        instruction.args
                    ) >= 3:
                        destination = address_operand(instruction.args[0])
                        value = scalar_operand(instruction.args[1])
                        count = scalar_operand(instruction.args[2])
                        if None not in {destination, value, count}:
                            body.append(
                                f"        (void)memset({destination}, "
                                f"(int)({value}), (size_t)({count}));"
                            )
                        continue
                    heap_abi = instruction.attributes.get("native_heap_abi")
                    if heap_abi == "copy_elements":
                        from .ssa_heap_allocation import validate_heap_copy
                        try:
                            destination, source, count_value, layout = (
                                validate_heap_copy(instruction)
                            )
                        except (KeyError, ValueError) as error:
                            shortfalls.append(CEmissionShortfall(op, str(error)))
                            continue
                        destination_arena = heap_data(destination)
                        source_arena = heap_data(source)
                        count = scalar_operand(count_value)
                        if None in {destination_arena, source_arena, count}:
                            continue
                        maximum = (2**63 - 1 - 8) // layout.byte_size
                        body.extend((
                            f"        if ((int64_t)({count}) < 0 || "
                            f"(int64_t)({count}) > INT64_C({maximum})) abort();",
                            f"        if ((int64_t)({count}) > 0) (void)memmove("
                            f"{destination_arena}, {source_arena}, (size_t)"
                            f"((int64_t)({count}) * {layout.byte_size}));",
                        ))
                        continue
                    if heap_abi == "release_owner":
                        from .ssa_heap_allocation import (
                            HEAP_RELEASE_SYMBOL, require_heap_owner,
                        )
                        try:
                            if (
                                callee != HEAP_RELEASE_SYMBOL
                                or len(instruction.args) != 1
                                or instruction.res is not None
                            ):
                                raise ValueError(
                                    "heap release requires one owner and no result"
                                )
                            require_heap_owner(instruction.args[0])
                        except ValueError as error:
                            shortfalls.append(CEmissionShortfall(op, str(error)))
                            continue
                        owner_cell = address_operand(instruction.args[0])
                        if owner_cell is not None:
                            body.append(
                                f"        turing_heap_release({owner_cell});"
                            )
                        continue
                    if callee == "turing_validation_error":
                        # Program: ``xs = [5, n, 2]; xs.pop()`` (scratch
                        # c150).  Wrong record: the sequence pop's empty
                        # check calls the validation runtime the LLVM lane
                        # links, and the C lane refused it as an unknown
                        # function.  Rule: the C lane links the same runtime
                        # (``needs_validation_runtime``); execution takes
                        # the code after the run and raises on it.
                        error_code = instruction.attributes.get("error_code")
                        if (
                            instruction.args or instruction.res is not None
                            or not isinstance(error_code, int)
                        ):
                            shortfalls.append(CEmissionShortfall(
                                op, "validation error call takes one literal "
                                "error code and returns nothing",
                            ))
                            continue
                        prototype = (
                            "void turing_validation_error(uint32_t error_code);"
                        )
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                        body.append(
                            f"        turing_validation_error({int(error_code)}u);"
                        )
                        continue
                    if target is None or callee not in reachable:
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"call to unknown function {callee!r} in {fn}; "
                            f"attributes={dict(instruction.attributes or {})!r}",
                        ))
                        continue
                    aggregate_record = aggregate_calls.get(id(instruction))
                    declared_input_ids = instruction.attributes.get(
                        "callee_input_ids"
                    ) if aggregate_record is not None else None
                    formal_positions = {
                        int(formal.id): position
                        for position, formal in enumerate(target.args)
                    }
                    if declared_input_ids is not None:
                        input_ids = tuple(map(int, declared_input_ids))
                        output_formal_ids = {
                            int(output.id) for output in native_outputs[callee]
                        }
                        missing_ids = (
                            set(formal_positions) - set(input_ids)
                        )
                        if (
                            len(input_ids) != len(instruction.args)
                            or len(set(input_ids)) != len(input_ids)
                            or not set(input_ids) <= set(formal_positions)
                            or not missing_ids <= output_formal_ids
                            or any(
                                not aggregate_record.projection_for_output(
                                    output_id
                                )
                                for output_id in missing_ids
                            )
                        ):
                            shortfalls.append(CEmissionShortfall(
                                op,
                                f"call to {callee!r} has an incomplete exact "
                                "callee_input_ids/output projection binding",
                            ))
                            continue
                        input_formals = tuple(
                            target.args[formal_positions[value_id]]
                            for value_id in input_ids
                        )
                    elif len(instruction.args) == len(target.args):
                        input_formals = tuple(target.args)
                    else:
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"call to {callee!r} has {len(instruction.args)} "
                            f"SSA arguments but its contract declares "
                            f"{len(target.args)} in {fn}",
                        ))
                        continue
                    formal_actual_positions = {
                        formal_positions[int(formal.id)]: actual_position
                        for actual_position, formal in enumerate(input_formals)
                    }
                    rendered_args = [None] * len(target.args)
                    call_tensor_storage_cells = set()
                    call_token = instruction.attributes.get(
                        "callsite_id",
                        instruction.res.id
                        if instruction.res is not None else id(instruction),
                    )
                    for argument_index, (actual, formal) in enumerate(zip(
                        instruction.args, input_formals
                    )):
                        formal_slot = formal_positions[int(formal.id)]
                        actual_has_array_contract = bool(
                            tuple(actual.shape or ())
                            or int((actual.accounting or {}).get(
                                "program_abi_rank", 0
                            ) or 0) > 0
                            or (actual.accounting or {}).get(
                                "program_abi_storage"
                            ) == "span"
                        )
                        formal_has_array_contract = bool(
                            tuple(formal.shape or ())
                            or int((formal.accounting or {}).get(
                                "program_abi_rank", 0
                            ) or 0) > 0
                            or (formal.accounting or {}).get(
                                "program_abi_storage"
                            ) == "span"
                        )
                        formal_is_callee_output = int(formal.id) in {
                            int(output.id)
                            for output in native_outputs.get(callee, ())
                        }
                        owned_sources = {
                            binding.cell: binding
                            for projected, binding in owned_tensor_projection_sources
                            if int(actual.id) == int(projected.id)
                            and is_storage_view(actual, projected,
                                                function=function, book=physical_book)
                        }
                        if owned_sources and _pointer_value_depth(formal) == 0:
                            # The region aggregate returns one pointer cell.
                            # A downstream numerical span formal receives its
                            # arena, not the address of that pointer cell.
                            # arange -> cast previously passed &callout6_0 and
                            # cast read the stored pointer bits as int64 data.
                            if len(owned_sources) != 1 or not formal_has_array_contract:
                                shortfalls.append(CEmissionShortfall(
                                    op, f"owned tensor input %{actual.id} has no "
                                    f"unique span binding in {fn} -> {callee}",
                                ))
                                rendered_args = None
                                break
                            binding = next(iter(owned_sources.values()))
                            if buffer_type(formal) != _buffer_c_type(binding.element_dtype):
                                shortfalls.append(CEmissionShortfall(
                                    op, f"owned tensor input %{actual.id} disagrees "
                                    f"with native element storage in {fn} -> {callee}",
                                ))
                                rendered_args = None
                                break
                            cell_address = address_operand(actual)
                            if cell_address is None:
                                rendered_args = None
                                break
                            rendered_args[formal_slot] = f"(*((void **)({cell_address})))"
                            call_tensor_storage_cells.update(binding.proof_cells)
                            continue
                        # The in-place convention: an actual that IS the
                        # call's own result (or one of this function's own
                        # output ports) is the destination the callee
                        # stores through -- a conversion temporary there is
                        # a too-small wrongly-typed cell and the callee's
                        # store shreds the stack.
                        actual_is_destination = (
                            (
                                instruction.res is not None
                                and int(actual.id) == int(instruction.res.id)
                            )
                            or int(actual.id) in {
                                int(output.id)
                                for output in native_outputs.get(fn, ())
                            }
                        )
                        if (
                            # A rankless scalar is sometimes indexed by a
                            # generated one-element cast helper.  GEP use makes
                            # call-array analysis conservatively mark that
                            # pointer as an array, but it does not create an
                            # authored span contract.  Keep scalar conversion
                            # at such call edges; forwarding the one-byte bool
                            # cell to a helper that loads a double is invalid.
                            #
                            # NEVER convert an operand bound to a callee
                            # OUTPUT slot: the callee stores its result dtype
                            # through that pointer, so a converted one-cell
                            # temporary (e.g. a uint8_t minted for a bool
                            # view) hands the callee a too-small, wrongly
                            # typed cell and the store shreds the stack.
                            not formal_is_callee_output
                            and not actual_is_destination
                            and not actual_has_array_contract
                            and not formal_has_array_contract
                            and _pointer_value_depth(actual) == 0
                            and _pointer_value_depth(formal) == 0
                        ):
                            # No storage is shared at a scalar call boundary:
                            # the callee receives a fresh one-cell temporary.
                            # Read the actual cell's emitted storage type. A
                            # repository helper may also serve shaped callers;
                            # its storage contract does not change the scalar
                            # cell that this caller has already produced.
                            actual_type = address_buffer_types.get(
                                int(actual.id), _value_buffer_c_type(actual)
                            )
                            # The callee implementation has one settled input
                            # representation, including constraints from its
                            # native kernels. Convert from the actual scalar's
                            # own storage into that representation; a logical
                            # integer formal may be implemented in double
                            # storage and cannot receive an int32 address.
                            formal_type = solved_buffer_type(callee, formal)
                            if actual_type != formal_type:
                                scalar = scalar_operand(actual)
                                if scalar is None:
                                    rendered_args = None
                                    break
                                local_name = (
                                    f"callarg{call_token}_{argument_index}"
                                )
                                converted = (
                                    f"(({scalar}) != 0)"
                                    if formal_type == "uint8_t"
                                    else f"({formal_type})({scalar})"
                                )
                                body.append(
                                    f"        {formal_type} {local_name} = "
                                    f"{converted};"
                                )
                                rendered_args[formal_slot] = f"&{local_name}"
                                continue
                        value = addresses.get(int(actual.id))
                        if value is None:
                            scalar = operand(actual)
                            if scalar is None:
                                rendered_args = None
                                break
                            local_name = f"callarg{call_token}_{argument_index}"
                            body.append(
                                f"        {solved_buffer_type(callee, formal)} "
                                f"{local_name} = {scalar};"
                            )
                            value = f"&{local_name}"
                        if value is None:
                            rendered_args = None
                            break
                        rendered_args[formal_slot] = value
                    if rendered_args is None:
                        continue
                    if aggregate_record is not None:
                        projected_addresses: dict[int, str] = {}
                        callee_formal_positions = {
                            int(formal.id): position
                            for position, formal in enumerate(target.args)
                        }
                        for slot, output in enumerate(native_outputs[callee]):
                            output_id = int(output.id)
                            projections = tuple(
                                projection
                                for projection in aggregate_record.projections
                                if projection.output_id == output_id
                            )
                            formal_position = callee_formal_positions.get(
                                output_id
                            )
                            prebound_storage = aggregate_projection_storage.get(
                                (id(instruction), output_id)
                            )
                            bound_formal_position = (
                                formal_position is not None
                                and formal_position in formal_actual_positions
                            )
                            if bound_formal_position:
                                actual = instruction.args[
                                    formal_actual_positions[formal_position]
                                ]
                                projected_address = address_operand(actual)
                                if projected_address is None:
                                    rendered_args = None
                                    break
                                projected_expression = (
                                    projected_address
                                    if tuple(output.shape or ())
                                    else storage_expression(
                                        output, projected_address, callee
                                    )
                                )
                                output_argument = None
                            else:
                                # Program: ``v = maybe(row, flag)`` in a root
                                # whose own output is id 8, calling a
                                # specialized ``maybe`` whose payload output
                                # is also id 8.  Wrong record: the callee's
                                # output id was looked up among the CALLER's
                                # output buffers, so the call wrote its
                                # payload straight into the root's result.
                                # Rule: the caller's own projection values
                                # name the caller's storage; the callee's
                                # output ids live in the callee's namespace.
                                caller_destinations = {
                                    output_destinations[int(projection.value.id)]
                                    for projection in projections
                                    if int(projection.value.id)
                                    in output_destinations
                                }
                                destination = (
                                    next(iter(caller_destinations))
                                    if len(caller_destinations) == 1
                                    else None
                                )
                            if not bound_formal_position and destination is not None:
                                output_argument = destination
                                projected_expression = (
                                    destination
                                    if tuple(output.shape or ())
                                    else storage_expression(
                                        output, destination, callee
                                    )
                                )
                                projected_address = destination
                            elif not bound_formal_position and prebound_storage is not None:
                                projected_expression, projected_address = (
                                    prebound_storage
                                )
                                output_argument = projected_address
                            elif not bound_formal_position and projections and all(
                                int(projection.value.id) in addresses
                                for projection in projections
                            ):
                                first_result_id = int(projections[0].value.id)
                                output_argument = addresses[first_result_id]
                                projected_expression = expressions[first_result_id]
                                projected_address = addresses[first_result_id]
                            elif not bound_formal_position:
                                first_result_id = (
                                    int(projections[0].value.id)
                                    if projections else int(instruction.res.id)
                                )
                                existing_address = addresses.get(
                                    first_result_id
                                )
                                if existing_address is not None:
                                    # Same value id already has storage
                                    # from a producer on another control
                                    # path -- write the SAME local (see the
                                    # plain-call arm's rationale).
                                    projected_address = existing_address
                                    projected_expression = expressions.get(
                                        first_result_id, existing_address
                                    )
                                    output_argument = existing_address
                                else:
                                    local_name = (
                                        f"callout{first_result_id}_{slot}"
                                    )
                                    element_type = buffer_type(output)
                                    shape = tuple(output.shape or ())
                                    if shape:
                                        count = 1
                                        for extent in shape:
                                            count *= int(extent)
                                        storage = activation_array(
                                            element_type, count
                                        )
                                        output_argument = storage
                                        projected_expression = storage
                                        projected_address = storage
                                    else:
                                        local_tensor_declarations.append(
                                            f"    {element_type} "
                                            f"{local_name};"
                                        )
                                        output_argument = f"&{local_name}"
                                        projected_expression = local_name
                                        projected_address = f"&{local_name}"
                            if output_argument is not None:
                                if formal_position is None:
                                    rendered_args.append(output_argument)
                                else:
                                    rendered_args[formal_position] = output_argument
                            for projection in projections:
                                expressions[int(projection.value.id)] = (
                                    projected_expression
                                )
                                addresses[int(projection.value.id)] = (
                                    projected_address
                                )
                                projected_addresses[
                                    int(projection.output_id)
                                ] = projected_address
                        if rendered_args is None:
                            continue
                        if id(instruction) in aggregate_whole_call_ids:
                            table_addresses = tuple(
                                projected_addresses.get(int(output_id))
                                for output_id in aggregate_record.output_ids
                            )
                            if any(
                                address is None for address in table_addresses
                            ):
                                shortfalls.append(CEmissionShortfall(
                                    op,
                                    f"aggregate result %t{instruction.res.id} "
                                    "escapes whole but its selected output "
                                    f"record is incomplete in {fn}",
                                ))
                                continue
                            result_id = int(instruction.res.id)
                            table_name = f"aggregate{result_id}"
                            body.append(
                                f"        double *{table_name}[] = {{"
                                + ", ".join(table_addresses) + "};"
                            )
                            expressions[result_id] = table_name
                            addresses[result_id] = table_name
                    elif (
                        native_outputs[callee]
                        and instruction.res is not None
                        and instruction.attributes.get("result_aliases_frame")
                    ):
                        # An identity/coercion call may return storage that is
                        # already carried by its input frame.  Once record
                        # materialization expands that return into several
                        # physical fields, every output must still be an exact
                        # callee formal; those formals are already present in
                        # rendered_args and no second caller result record or
                        # output argument exists.
                        formal_positions = {
                            int(formal.id): position
                            for position, formal in enumerate(target.args)
                        }
                        output_positions = tuple(
                            formal_positions.get(int(output.id))
                            for output in native_outputs[callee]
                        )
                        if any(
                            position is None
                            or position >= len(instruction.args)
                            or address_operand(
                                instruction.args[int(position)]
                            ) is None
                            for position in output_positions
                        ):
                            shortfalls.append(CEmissionShortfall(
                                op,
                                f"call to {callee!r} claims a frame-aliased "
                                "record result but one or more native outputs "
                                "are not exact addressable callee formals",
                            ))
                            continue
                        alias_position = int(
                            instruction.attributes.get("ssa_output_argument", -1)
                        )
                        if not 0 <= alias_position < len(instruction.args):
                            shortfalls.append(CEmissionShortfall(
                                op,
                                f"call to {callee!r} has an invalid aliased "
                                "result argument",
                            ))
                            continue
                        alias_actual = instruction.args[alias_position]
                        alias_address = address_operand(alias_actual)
                        result_id = int(instruction.res.id)
                        addresses[result_id] = alias_address
                        expressions[result_id] = (
                            alias_address
                            if tuple(instruction.res.shape or ())
                            else storage_expression(
                                instruction.res, alias_address
                            )
                        )
                    elif native_outputs[callee] and instruction.res is not None:
                        direct_output_ids = tuple(map(
                            int,
                            (instruction.res.accounting or {}).get(
                                "ssa_aggregate_outputs", (),
                            ),
                        ))
                        if not direct_output_ids and len(native_outputs[callee]) == 1:
                            direct_output_ids = (int(instruction.res.id),)
                        if len(direct_output_ids) != len(native_outputs[callee]):
                            shortfalls.append(CEmissionShortfall(
                                op,
                                f"call to {callee!r} returns "
                                f"{len(native_outputs[callee])} native outputs "
                                "without a matching caller result record",
                            ))
                            continue
                        for slot, (output, result_id) in enumerate(zip(
                            native_outputs[callee], direct_output_ids,
                        )):
                            formal_position = next((
                                position
                                for position, formal in enumerate(target.args)
                                if int(formal.id) == int(output.id)
                            ), None)
                            if formal_position is not None:
                                actual = instruction.args[formal_position]
                                result_address = address_operand(actual)
                                if result_address is None:
                                    rendered_args = None
                                    break
                                result_expression = (
                                    result_address
                                    if tuple(output.shape or ())
                                    else storage_expression(
                                        output, result_address, callee
                                    )
                                )
                                output_argument = None
                            else:
                                destination = output_destinations.get(result_id)
                            if formal_position is None and destination is not None:
                                output_argument = destination
                                result_expression = (
                                    destination
                                    if tuple(output.shape or ())
                                    else storage_expression(
                                        output, destination, callee
                                    )
                                )
                                result_address = destination
                            elif (
                                formal_position is None
                                and addresses.get(result_id) is not None
                            ):
                                # A previous call site on another control
                                # path already owns storage for this value
                                # id. Both producers MUST write the same
                                # local: minting a second one binds later
                                # textual readers to whichever producer was
                                # emitted last, and a path through the
                                # other producer then reads uninitialized
                                # memory.
                                result_address = addresses[result_id]
                                result_expression = expressions.get(
                                    result_id, result_address
                                )
                                output_argument = result_address
                            elif formal_position is None:
                                local_name = f"callout{result_id}_{slot}"
                                element_type = solved_buffer_type(callee, output)
                                shape = tuple(output.shape or ())
                                if shape:
                                    count = 1
                                    for extent in shape:
                                        count *= int(extent)
                                    storage = activation_array(
                                        element_type, count
                                    )
                                    output_argument = storage
                                    result_expression = storage
                                    result_address = storage
                                else:
                                    # Function-scope declaration: a branch-
                                    # local declaration cannot serve a
                                    # reader on the other branch.
                                    local_tensor_declarations.append(
                                        f"    {element_type} {local_name};"
                                    )
                                    output_argument = f"&{local_name}"
                                    result_expression = local_name
                                    result_address = f"&{local_name}"
                            if output_argument is not None:
                                rendered_args.append(output_argument)
                            expressions[result_id] = result_expression
                            addresses[result_id] = result_address
                        if rendered_args is None:
                            continue
                    if any(argument is None for argument in rendered_args):
                        shortfalls.append(CEmissionShortfall(
                            op,
                            f"call to {callee!r} has an unbound native formal",
                        ))
                        continue
                    from .ssa_call_operand_extents import (
                        undersized_call_message, undersized_call_operands,
                    )
                    undersized = undersized_call_operands(
                        module, fn, callee, instruction.args,
                    )
                    if undersized:
                        shortfalls.append(CEmissionShortfall(
                            "Call", undersized_call_message(callee, undersized),
                        ))
                        continue
                    if callee in extent_users:
                        rendered_args.append("extents")
                    invocation = (
                        f"{_c_symbol(callee)}("
                        + ", ".join(rendered_args) + ")"
                    )
                    callee_return_type = function_return_types[callee]
                    # A fault exit leaves the whole SSA call chain
                    # (ssa_fault_exits): the callee may have left without
                    # writing its outputs.
                    fault_check = ()
                    if _propagates_fault_after_call(
                        module, fn, callee, fault_exits,
                    ):
                        prototype = "uint32_t turing_validation_error_pending(void);"
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                        fault_check = (
                            "        if (turing_validation_error_pending()) "
                            f"goto cleanup_{_c_symbol(fn)};",
                        )
                    if callee_return_type != "void" and instruction.res is not None:
                        result_id = int(instruction.res.id)
                        body.append(
                            f"        const {callee_return_type} t{result_id} = "
                            f"{invocation};"
                        )
                        body.extend(fault_check)
                        expressions[result_id] = f"t{result_id}"
                        if _is_integer_dtype(instruction.res.dtype):
                            integer_ids.add(result_id)
                    else:
                        body.append(f"        {invocation};")
                        body.extend(fault_check)
                        if instruction.res is not None:
                            output_position = instruction.attributes.get(
                                "ssa_output_argument"
                            )
                            if (
                                isinstance(output_position, int)
                                and 0 <= output_position < len(instruction.args)
                            ):
                                carrier_id = int(instruction.args[
                                    output_position
                                ].id)
                                binding = owned_tensor_carriers.get(
                                    (fn, carrier_id)
                                )
                                result_id = int(instruction.res.id)
                                descriptor = (
                                    tensor_table.by_id(result_id)
                                    if tensor_table is not None else None
                                )
                                if (
                                    binding is not None
                                    and binding.tensor_id == result_id
                                    and descriptor is not None
                                    and int(descriptor.data_value_id)
                                    == carrier_id
                                    and carrier_id in heap_allocation_ids
                                    and carrier_id in expressions
                                ):
                                    # The void kernel wrote the owned carrier
                                    # passed as its exact output argument.
                                    # Its logical Call result views that arena.
                                    expressions[result_id] = expressions[
                                        carrier_id
                                    ]
                                    addresses[result_id] = addresses[
                                        carrier_id
                                    ]
                                    call_tensor_storage_cells.update(binding.proof_cells)
                    if call_tensor_storage_cells:
                        span.take(UnitKind.CALL, instruction=instruction,
                                  extra_cells=tuple(call_tensor_storage_cells))
                    continue
                if op in {"Deploy", "Join"} and instruction.res is None:
                    # The sequential C lane has already serialized the
                    # deployment frame. A Join is always a receipt; a Deploy
                    # whose lane was outlined becomes a native pool span
                    # deploy with the serial loop kept as the fallback.
                    if op != "Deploy":
                        continue
                    outline_record = deployment_outlines.get((
                        str(fn),
                        int(instruction.attributes.get("region_id", -1)),
                    ))
                    if outline_record is None:
                        continue
                    if emission is not None:
                        from .concordance_declarations import C_DEPLOYMENT_POLICY, SSA_DEPLOYMENT_OUTLINE
                        from .identity_concordance import Derived, Mode
                        outline_cell = emission.latest_ref(SSA_DEPLOYMENT_OUTLINE, (fn, int(outline_record.region_id)))
                        if outline_cell is None:
                            raise ValueError('C pooled deployment lacks its concorded outline')
                        from .deployment_outlining import _geometry_fact
                        accepted_outline = emission.page(SSA_DEPLOYMENT_OUTLINE).cell(outline_cell.row, outline_cell.column)
                        if (accepted_outline[-1] != outline_record
                                or accepted_outline[1] != _geometry_fact(function)
                                or accepted_outline[3] != _geometry_fact(module.functions[outline_record.outline_name])):
                            raise ValueError('C pooled deployment disagrees with its accepted outline and SSA edges')
                    deploy_callee = module.functions.get(
                        outline_record.outline_name
                    )
                    bound_values = tuple(
                        values_by_id.get(value_id)
                        for value_id in (
                            outline_record.start_id,
                            outline_record.stop_id,
                            outline_record.step_id,
                        )
                    )
                    induction_value = values_by_id.get(
                        outline_record.induction_id
                    )
                    argument_addresses = {
                        value_id: addresses.get(value_id)
                        for value_id in outline_record.argument_ids
                        if value_id != outline_record.induction_id
                    }
                    if (
                        deploy_callee is None
                        or induction_value is None
                        or not _is_integer_dtype(induction_value.dtype)
                        or any(value is None for value in bound_values)
                        or any(
                            expressions.get(int(value.id)) is None
                            for value in bound_values
                        )
                        or any(
                            held is None
                            for held in argument_addresses.values()
                        )
                        or outline_record.exit_block not in function.blocks
                    ):
                        body.append(
                            "        /* deployment region "
                            f"{outline_record.region_id} stays serial: an "
                            "operand is unavailable at the deploy site */"
                        )
                        continue
                    start_value, stop_value, step_value = bound_values
                    uid = f"{_c_symbol(fn)}_r{outline_record.region_id}"
                    slot_count = max(1, len(argument_addresses))
                    deployment_support.extend((
                        f"typedef struct {{ long long start; long long step; "
                        f"void *a[{slot_count}]; long long *extents; }} "
                        f"turing_deploy_ctx_{uid};",
                        f"static void turing_deploy_span_{uid}"
                        "(void *raw, long start, long stop);",
                    ))
                    trampoline_args = []
                    slot = 0
                    for value_id in outline_record.argument_ids:
                        if value_id == outline_record.induction_id:
                            trampoline_args.append(
                                "(void *)&turing_induction"
                            )
                        else:
                            trampoline_args.append(f"ctx->a[{slot}]")
                            slot += 1
                    if outline_record.outline_name in extent_users:
                        trampoline_args.append("ctx->extents")
                    deployment_trampolines.append("\n".join((
                        f"static void turing_deploy_span_{uid}"
                        "(void *raw, long start, long stop) {",
                        f"    turing_deploy_ctx_{uid} *ctx = "
                        f"(turing_deploy_ctx_{uid} *)raw;",
                        "    for (long position = start; position < stop; "
                        "++position) {",
                        "        long long turing_induction = ctx->start "
                        "+ ctx->step * (long long)position;",
                        f"        {_c_symbol(outline_record.outline_name)}("
                        + ", ".join(trampoline_args) + ");",
                        "    }",
                        "}",
                    )))
                    slot_initializers = ", ".join(
                        argument_addresses[value_id]
                        for value_id in outline_record.argument_ids
                        if value_id != outline_record.induction_id
                    ) or "0"
                    extents_initializer = (
                        "extents"
                        if outline_record.outline_name in extent_users
                        else "0"
                    )
                    start_scalar = scalar_operand(start_value)
                    stop_scalar = scalar_operand(stop_value)
                    step_scalar = scalar_operand(step_value)
                    if None in (start_scalar, stop_scalar, step_scalar):
                        continue
                    gl_lane = lane_records.get((str(fn), int(outline_record.region_id)))
                    if gl_lane is not None and gl_lane.gl_ready:
                        gl_lines = _gl_lane_dispatch_lines(
                            gl_lane, uid, argument_addresses,
                            {value_id: scalar_operand(values_by_id[value_id])
                             if value_id in values_by_id else None
                             for value_id in gl_lane.shader.scalar_order},
                            (start_scalar, stop_scalar, step_scalar),
                            _c_label(outline_record.exit_block),
                        )
                        if isinstance(gl_lines, str):
                            body.append(f"        /* GL lane {uid} not dispatched: {gl_lines} */")
                        else:
                            deployment_support.append(
                                f"static turing_gl_lane turing_gl_lane_{uid} = {{ "
                                f"{_c_string_literal(gl_lane.outline.outline_name)}, "
                                f"{_c_string_literal(gl_lane.shader.source)}, "
                                f"{int(gl_lane.shader.local_size)}u, 0u, 0 }};"
                            )
                            body.extend(gl_lines)
                            gl_dispatched_lanes.append(gl_lane)
                    from .deployment_lowering import select_deployment_strategy
                    deployment_choice = select_deployment_strategy(
                        backend='c', execution_class='thread-workers', join_mode='barrier',
                        cores=deployment_cores if deployment_cores is not None else _DEFAULT_POOL_WORKERS + 1)
                    parked_workers = deployment_choice.workers
                    if deployment_choice.strategy == 'pool' and parked_workers is None:
                        raise ValueError('C pooled deployment lacks its explicit worker budget')
                    deployment_cells = ()
                    if emission is not None:
                        policy_row = (fn, int(outline_record.region_id))
                        prior_policy = emission.latest_ref(C_DEPLOYMENT_POLICY, policy_row)
                        deployment_cells = (emission.post(C_DEPLOYMENT_POLICY, policy_row,
                            (deployment_choice.strategy, deployment_cores, parked_workers, 'caller_participates'),
                            stage=EMISSION_C, provenance=Derived((outline_cell, *((prior_policy,) if prior_policy else ()))),
                            mode=Mode.REVISE if prior_policy else Mode.CONCORD),)
                    if deployment_choice.strategy != 'pool':
                        body.append('        /* deployment policy retains the serial loop */')
                        span.take(UnitKind.STATEMENT, instruction=instruction, extra_cells=deployment_cells)
                        continue
                    body.extend((
                        "        {",
                        "        static int turing_pool_started = 0;",
                        "        if (!turing_pool_started) { "
                        f"turing_pool_start({parked_workers}); "
                        "turing_pool_started = 1; }",
                        f"        turing_deploy_ctx_{uid} turing_ctx = {{ "
                        f"(long long)({start_scalar}), "
                        f"(long long)({step_scalar}), "
                        f"{{ {slot_initializers} }}, "
                        f"{extents_initializer} }};",
                        "        long long turing_total = 0;",
                        "        if (turing_ctx.step > 0) turing_total = "
                        f"((long long)({stop_scalar}) - turing_ctx.start "
                        "+ turing_ctx.step - 1) / turing_ctx.step;",
                        "        if (turing_total > 1 && "
                        f"turing_pool_deploy_span(turing_deploy_span_{uid}, "
                        "&turing_ctx, (long)turing_total, 1) == 0) "
                        f"goto {_c_label(outline_record.exit_block)};",
                        "        }",
                    ))
                    pooled_regions.append(
                        (str(fn), int(outline_record.region_id))
                    )
                    span.take(UnitKind.CALL, instruction=instruction, extra_cells=deployment_cells)
                    continue
                if op == "string_token" and instruction.res is not None:
                    result_id = int(instruction.res.id)
                    expressions[result_id] = str(int(
                        instruction.attributes.get("token", 0)
                    ))
                    integer_ids.add(result_id)
                    continue
                if op == "StaticRef" and instruction.res is not None:
                    # A static program reference is its integer handle (the
                    # reference table carries the descriptor), as the LLVM and
                    # Fortran lanes spell it.
                    result_id = int(instruction.res.id)
                    expressions[result_id] = str(int(
                        instruction.attributes["reference_handle"]
                    ))
                    integer_ids.add(result_id)
                    continue
                if op == "NoneValue" and instruction.res is not None:
                    # Structural None is the native record/token zero sentinel,
                    # never a retained Python object.
                    result_id = int(instruction.res.id)
                    # Returned values need an address for publication through
                    # the native output ABI, even for the absence singleton.
                    # An expression-only sentinel left the caller's slot
                    # uninitialized when a function returned None.
                    body.append(
                        f"        {buffer_type(instruction.res)} t{result_id} = 0;"
                    )
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"&t{result_id}"
                    integer_ids.add(result_id)
                    continue
                if instruction.res is None:
                    if op in {"Store", "store"} and len(instruction.args) >= 2:
                        stored_value = instruction.args[0]
                        value = scalar_operand(stored_value)
                        addressed_value = instruction.args[1]
                        where = address_operand(addressed_value)
                        if value is not None and where is not None:
                            stored_type = address_element_types.get(
                                int(addressed_value.id),
                                carried_type(stored_value),
                            )
                            source_type = carried_type(stored_value)
                            narrowing = integer_narrowing_c_check(
                                _c_storage_dtype(source_type),
                                _c_storage_dtype(stored_type),
                                source_type, value,
                            )
                            if narrowing is not None:
                                prototype = "void turing_validation_error(uint32_t error_code);"
                                if prototype not in prototypes:
                                    prototypes.append(prototype)
                                needs_validation_runtime = True
                                body.append(f"        {narrowing}")
                            body.append(
                                f"        *(({stored_type} *)({where})) = {value};"
                            )
                        continue
                    shortfalls.append(CEmissionShortfall(
                        op, "instruction has no result",
                    ))
                    continue
                if op in {"Tuple", "tuple"}:
                    # An aggregate constructor has no physical value: its
                    # projections are aliased to member values and a starred
                    # call argument is expanded into members.  A surviving
                    # constructor is dead; emit nothing for it.  Any real use
                    # of it faults loudly as an unavailable operand.
                    continue
                if op == "Alloca":
                    # The C spelling of the LLVM lane's owned-heap Alloca:
                    # checked count, one block ``[previous][elements]``
                    # linked into the owner cell, the result is the element
                    # address.  Overflow and allocation failure abort; a
                    # wrapped size is never a small successful allocation.
                    from .ssa_heap_allocation import validate_heap_allocation
                    try:
                        count_value, owner, layout = validate_heap_allocation(
                            instruction
                        )
                    except (KeyError, ValueError) as error:
                        shortfalls.append(CEmissionShortfall(op, str(error)))
                        continue
                    count = scalar_operand(count_value)
                    owner_cell = address_operand(owner)
                    if count is None or owner_cell is None:
                        continue
                    result_id = int(instruction.res.id)
                    maximum = (2**63 - 1 - 8) // layout.byte_size
                    block = f"heap_block_{result_id}"
                    body.extend((
                        f"        if ((int64_t)({count}) < 0 || "
                        f"(int64_t)({count}) > INT64_C({maximum})) abort();",
                        f"        void *{block} = malloc((size_t)((int64_t)({count}) "
                        f"* {layout.byte_size} + 8));",
                        f"        if ({block} == NULL) abort();",
                        f"        *((void **){block}) = *((void **)({owner_cell}));",
                        f"        *((void **)({owner_cell})) = {block};",
                        # The private gather's owned Alloca declares int64
                        # elements.  A hard-coded double pointer gave that
                        # same arena two C element types even though the
                        # checked heap layout already states its sole type.
                        f"        {layout.c_storage_type} *t{result_id} = "
                        f"({layout.c_storage_type} *)"
                        f"((char *){block} + 8);",
                    ))
                    if instruction.attributes.get("zero_initialize"):
                        body.append(
                            f"        (void)memset(t{result_id}, 0, (size_t)"
                            f"((int64_t)({count}) * {layout.byte_size}));"
                        )
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"t{result_id}"
                    object_expressions[id(instruction.res)] = f"t{result_id}"
                    object_addresses[id(instruction.res)] = f"t{result_id}"
                    heap_allocation_ids.add(result_id)
                    continue
                if (
                    op.casefold() in {"sum", "prod", "mean", "max", "min"}
                    and (
                        instruction.attributes.get("axis") is not None
                        or instruction.attributes.get("dim") is not None
                    )
                    and emit_axis_reduction(instruction, op.casefold())
                ):
                    continue
                span_op = TENSOR_OPERATION_SCALAR_SPELLING.get(
                    op.casefold(), op,
                )
                if (
                    (scalar_likeness(span_op) is not None
                     or (op in {"where", "Select"}
                         and len(instruction.args) == 3))
                    and (
                        _declared_span_rank(instruction.res) > 0
                        or tuple(instruction.res.shape or ())
                    )
                ):
                    # Program: ``def f(x, y): return x * y`` with x, y spans,
                    # declared ``shape: [4]`` or rank-only.  Wrong spelling:
                    # the scalar arm below declared ``const double t2 =
                    # *x * *y`` -- element 0 -- and never wrote the span, so
                    # (4,) returned zeros and the rank-only program one
                    # number, both reported complete.  Rule: an elementwise
                    # operation whose result is a span is a loop over that
                    # span's elements (as in the LLVM lane), sized by its
                    # static shape or its runtime extents; any form this arm
                    # cannot spell is refused by name.
                    emit_elementwise_span(instruction, span_op)
                    continue
                args = [scalar_operand(value) for value in instruction.args]
                if any(value is None for value in args):
                    continue
                result_id = int(instruction.res.id)
                declared = None
                integer_kinds = {
                    layout.kind for argument in instruction.args
                    if (layout := resolve_dtype(argument.dtype)) is not None
                    and layout.kind in {"int", "uint"}
                }
                if (integer_kinds == {"int", "uint"}
                        and op in set(_BINARY) | set(_INTEGER_BINARY)
                        | set(_FLOORED) | set(_C_COMPARISONS) | {"Max", "Min", "Select"}):
                    # C's usual arithmetic conversions reinterpret negative
                    # int64 as uint64. A mixed row needs an authored conversion
                    # before selecting one integer domain; never let the C
                    # printer decide that physical contract implicitly.
                    shortfalls.append(CEmissionShortfall(
                        op, f"mixed signed/unsigned operands require an explicit conversion in {fn}",
                    ))
                    continue
                # An address view carries no scalar dtype of its own; every
                # other result must have its dtype settled by now.
                declared_storage_type = (
                    None if op in {"GetElementPtr", "getelementptr"}
                    else _scalar_c_type(_settled_dtype(
                        instruction.res.dtype, instruction.res.id,
                        f"result dtype of {op}"))
                )
                if op in {"GetElementPtr", "getelementptr"} and len(args) >= 2:
                    # Checked sequence extend passes source length formal 11
                    # (int64[1]) as a ptr-typed address occurrence. The formal
                    # already owns its pointee type; reading the occurrence
                    # proxy instead emitted double* and decoded length 3 as 0.
                    # Address views consult the existing declaring record.
                    base = storage_values[fn].get(
                        int(instruction.args[0].id), instruction.args[0],
                    )
                    pointer_depth = _pointer_value_depth(base)
                    heap_layout = heap_element(base)
                    if heap_layout is not None:
                        # An owned heap arena is reached through its cell:
                        # load the arena address, then index elements of the
                        # declared layout (single flat index, as in LLVM).
                        if len(args) != 2:
                            shortfalls.append(CEmissionShortfall(
                                op, "owned heap arenas require a single flat "
                                f"element index in {fn}",
                            ))
                            continue
                        from ..transmogrifier.dtype_layout import layout_for
                        element = _buffer_c_type(layout_for(heap_layout).name)
                        arena = heap_data(base)
                        if arena is None:
                            continue
                        declared = (
                            f"{element} *t{result_id} = "
                            f"(({element} *)({arena})) + (ptrdiff_t)({args[1]});"
                        )
                        address_element_types[result_id] = element
                    elif pointer_depth >= 2:
                        # ptrptr_float64 indexes a table whose elements are
                        # double pointers. The resulting address is therefore
                        # double ** and Load removes exactly one level.
                        element = "double *"
                    elif pointer_depth == 1:
                        # A ptr value indexes its double payload.
                        element = "double"
                    else:
                        element = buffer_type(base)
                    if heap_layout is None:
                        base_expression = address_operand(base)
                        if base_expression is None:
                            continue
                        indices = args[1:]
                        offset = indices[0]
                        if len(indices) > 1:
                            requirement = storage_requirements_by_function.get(
                                fn, {}
                            ).get(int(base.id))
                            static_shape = tuple(
                                requirement.shape if requirement is not None else ()
                            )
                            if static_shape and len(static_shape) >= len(indices):
                                strides = [
                                    math.prod(static_shape[axis + 1:])
                                    for axis in range(len(indices))
                                ]
                                offset = " + ".join(
                                    f"(({index}) * {int(stride)})"
                                    for index, stride in zip(indices, strides)
                                )
                            else:
                                terms = []
                                unresolved = False
                                for axis, index in enumerate(indices):
                                    trailing = []
                                    for trailing_axis in range(
                                        axis + 1, len(indices)
                                    ):
                                        slot = extent_slot(
                                            fn, int(base.id), "dim", trailing_axis
                                        )
                                        if slot is None:
                                            unresolved = True
                                            break
                                        trailing.append(f"extents[{slot}]")
                                    if unresolved:
                                        break
                                    stride = " * ".join(trailing) or "1"
                                    terms.append(f"(({index}) * ({stride}))")
                                if unresolved:
                                    shortfalls.append(CEmissionShortfall(
                                        op,
                                        f"multi-axis address of %t{base.id} has no "
                                        f"public extent origin in {fn}",
                                    ))
                                    continue
                                offset = " + ".join(terms)
                        declared = (
                            f"{element} *t{result_id} = "
                            f"(({element} *)({base_expression})) "
                            f"+ (ptrdiff_t)({offset});"
                        )
                        address_element_types[result_id] = element
                elif op in {"Load", "load"} and len(args) == 1:
                    addressed_value = instruction.args[0]
                    source_address = address_operand(addressed_value)
                    if source_address is None:
                        continue
                    loaded_type = carried_type(instruction.res)
                    storage_type = address_element_types.get(
                        int(addressed_value.id), loaded_type,
                    )
                    qualifier = ""
                    if (
                        storage_type.rstrip().endswith("*")
                        and not tuple(instruction.res.shape or ())
                        and _declared_span_rank(instruction.res) == 0
                        and _pointer_value_depth(instruction.res) == 0
                    ):
                        # A GEP into a pointer table addresses one pointer
                        # slot. Loading a scalar projection therefore has two
                        # distinct dereferences: table slot -> scalar storage,
                        # then scalar storage -> value. Casting the first
                        # pointer directly to double is invalid C and, where a
                        # compiler accepts an extension, reads pointer bits as
                        # the validator metric.
                        declared = (
                            f"{qualifier}{loaded_type} t{result_id} = "
                            f"*(({loaded_type} *)(*(({storage_type} *)"
                            f"({source_address}))));"
                        )
                    else:
                        declared = (
                            f"{qualifier}{loaded_type} "
                            f"t{result_id} = ({loaded_type})"
                            f"(*(({storage_type} *)({source_address})));"
                        )
                    if loaded_type in {"int32_t", "int64_t"}:
                        integer_ids.add(result_id)
                elif op in {"Cast", "CastLike", "cast_like"} and len(args) >= 1:
                    # ``cast_like(value, reference)`` is the elementwise cast of
                    # ``value`` to the reference's dtype; the result dtype is
                    # already settled on ``instruction.res``.  Before this
                    # branch took it, a SHAPED cast_like (solve's pivot mask,
                    # ``(a >= 0).cast_like(M)``) reached the scalar spelling
                    # below, which declares one double from element 0 and never
                    # writes the result's span: the pivot mask stayed unwritten
                    # and the LU divided by a zero pivot (NaN).  The LLVM lane
                    # emits the same cast as a loop over the span.
                    shape = tuple(instruction.res.shape or ())
                    if (
                        shape
                        and not tuple(instruction.args[0].shape or ())
                        and all(isinstance(extent, int) and extent == 1 for extent in shape)
                        and not _pointer_value_depth(instruction.args[0])
                    ):
                        # A scalar converted to the one-element column its
                        # result descriptor states (``(row * hot).sum(dim=-1)``
                        # narrowed to float32 in solve's back substitution):
                        # one element, so the source IS the value, not a span.
                        target_type = buffer_type(instruction.res)
                        storage = activation_array(target_type, 1)
                        converted = (
                            f"(({args[0]}) != 0)" if instruction.res.dtype == "bool"
                            else f"({target_type})({args[0]})"
                        )
                        body.append(f"        {storage}[0] = {converted};")
                        expressions[result_id] = storage
                        addresses[result_id] = storage
                        address_buffer_types[result_id] = target_type
                        continue
                    if shape:
                        if shape != tuple(instruction.args[0].shape or ()) or any(
                            not isinstance(extent, int) or extent < 0 for extent in shape
                        ):
                            shortfalls.append(CEmissionShortfall(op, f"array cast requires a matching static shape in {fn}"))
                            continue
                        source_address = address_operand(instruction.args[0])
                        if source_address is None:
                            continue
                        count = math.prod(shape)
                        target_type = buffer_type(instruction.res)
                        source_type = buffer_type(instruction.args[0])
                        storage = activation_array(target_type, count)
                        element = f"((const {source_type} *)({source_address}))[cast_i_{result_id}]"
                        converted = f"({element} != 0)" if instruction.res.dtype == "bool" else f"({target_type})({element})"
                        body.append(f"        for (size_t cast_i_{result_id} = 0; cast_i_{result_id} < {count}; ++cast_i_{result_id}) "
                                    f"{storage}[cast_i_{result_id}] = {converted};")
                        expressions[result_id] = storage
                        addresses[result_id] = storage
                        address_buffer_types[result_id] = target_type
                        continue
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    cast_source = f"(({args[0]}) != 0)" if instruction.res.dtype == "bool" else args[0]
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})({cast_source});"
                    )
                    narrowing = (
                        integer_narrowing_c_check(
                            instruction.args[0].dtype, instruction.res.dtype,
                            _scalar_c_type(instruction.args[0].dtype), args[0],
                        )
                        if _contract_integer_narrowing(instruction) else None
                    )
                    if narrowing is not None:
                        prototype = "void turing_validation_error(uint32_t error_code);"
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                        body.append(f"        {narrowing}")
                elif (
                    op.casefold() == "item"
                    and len(args) == 1
                    and not tuple(instruction.args[0].shape or ())
                    and not tuple(instruction.res.shape or ())
                ):
                    # A scalar ``item()`` has already crossed the tensor
                    # boundary during target-neutral lowering.  Its retained
                    # Cast carries ``tensor_operation=item`` for provenance,
                    # so semantic dispatch reaches this branch instead of the
                    # ordinary Cast spelling.  Preserve the exact scalar value
                    # with the declared result type; shaped extraction remains
                    # an explicit unsupported tensor operation.
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})({args[0]});"
                    )
                elif op == "SExt" and len(args) == 1:
                    result_type = _scalar_c_type(instruction.res.dtype)
                    source_layout = dtype_layout(instruction.args[0].dtype)
                    source_type = (dtype_layout(f"int{8 * source_layout.byte_size}").c_storage_type
                                   if source_layout.kind != "bool" else "int8_t")
                    integer_ids.add(result_id)
                    source = f"(({source_type})({args[0]}))"
                    if source_layout.kind == "bool":
                        source = f"(-(({args[0]}) != 0))"
                    declared = f"const {result_type} t{result_id} = ({result_type})({source});"
                elif op == "ZExt" and len(args) == 1:
                    result_type = _scalar_c_type(instruction.res.dtype)
                    source_type = _unsigned_c_type(instruction.args[0].dtype)
                    integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})(({source_type})({args[0]}));"
                    )
                elif op == "Trunc" and len(args) == 1 and _is_integer_dtype(
                    instruction.res.dtype
                ) and is_integer(instruction.args[0]):
                    # Integer narrowing.  A float operand is ``math.trunc``,
                    # which the integer-valued unary branch below spells.
                    result_type = _scalar_c_type(instruction.res.dtype)
                    unsigned_type = _unsigned_c_type(instruction.res.dtype)
                    integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})(({unsigned_type})({args[0]}));"
                    )
                elif op == "BitCast" and len(args) == 1:
                    # Same-width reinterpretation.  The operand is held at its
                    # dtype's own width (a float32 scalar's double register
                    # narrows exactly) and its bytes are copied into the
                    # target type, which is C's defined spelling of a bitcast
                    # (``memcpy``, never pointer punning).
                    source_layout = dtype_layout(str(instruction.args[0].dtype).casefold())
                    bits_layout = dtype_layout(str(instruction.res.dtype).casefold())
                    if source_layout.byte_size != bits_layout.byte_size:
                        shortfalls.append(CEmissionShortfall(
                            op, f"bitcast {instruction.args[0].dtype} to "
                            f"{instruction.res.dtype} changes width in {fn}"))
                        continue
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    held, bits = source_layout.c_storage_type, bits_layout.c_storage_type
                    declared = (
                        f"{held} t{result_id}_held = ({held})({args[0]}); "
                        f"{bits} t{result_id}_bits; "
                        f"(void)memcpy(&t{result_id}_bits, &t{result_id}_held, "
                        f"sizeof t{result_id}_bits); "
                        f"const {result_type} t{result_id} = "
                        f"({result_type})t{result_id}_bits;"
                    )
                elif op in {
                    "UiToFp", "SiToFp", "SIToFP", "FpToSi", "FPToSI",
                    "FpToUi",
                } and len(args) == 1:
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    source = args[0]
                    if op == "UiToFp":
                        source = (
                            f"({_unsigned_c_type(instruction.args[0].dtype)})"
                            f"({source})"
                        )
                    if op == "FpToUi":
                        result_type = _unsigned_c_type(instruction.res.dtype)
                    declared_storage_type = result_type
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})({source});"
                    )
                elif op == "Select" and len(args) == 3:
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({args[0]} ? {args[1]} : {args[2]});"
                    )
                elif (
                    op.casefold() == "indexed"
                    and len(args) == 1
                    and not tuple(instruction.args[0].shape or ())
                    and not tuple(instruction.res.shape or ())
                ):
                    # Aggregate ABI lowering can select a tuple/record leaf
                    # before a planned numerical region is materialized.  In
                    # that form the former projection has one scalar operand:
                    # there is no remaining array base or index to address.
                    # Preserve the selected value with the result's declared
                    # type instead of reporting a tensor-gather shortfall.
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})({args[0]});"
                    )
                elif op == "cast_like" and len(args) == 2:
                    result_type = _scalar_c_type(instruction.res.dtype)
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        f"({result_type})({args[0]});"
                    )
                elif (
                    op.casefold() in {"max", "min"}
                    and len(args) == 1
                    and tuple(instruction.args[0].shape or ())
                    and not tuple(instruction.res.shape or ())
                ):
                    element_count = math.prod(instruction.args[0].shape)
                    result_type = _scalar_c_type(instruction.res.dtype)
                    source = address_operand(instruction.args[0])
                    if source is None:
                        continue
                    initial = (
                        "LLONG_MIN"
                        if _is_integer_dtype(instruction.res.dtype) and op.casefold() == "max"
                        else "LLONG_MAX"
                        if _is_integer_dtype(instruction.res.dtype)
                        else "(-INFINITY)"
                        if op.casefold() == "max"
                        else "INFINITY"
                    )
                    comparison = ">" if op.casefold() == "max" else "<"
                    rule = max_step_rule(instruction)
                    if rule is not None and int(element_count) > 0:
                        # A stamped reduction folds from row 0 with its own
                        # rule (see ``max_semantics``), never from an
                        # infinity a NaN row could not displace.
                        rows = (
                            f"(({buffer_type(instruction.args[0])} *)"
                            f"({source}))"
                        )
                        body.append(
                            f"        {result_type} t{result_id} = {rows}[0];"
                        )
                        body.append(
                            f"        for (ptrdiff_t r{result_id} = 1; "
                            f"r{result_id} < {int(element_count)}; ++r{result_id}) "
                            f"t{result_id} = " + c_step(
                                rule, op.casefold() == "max", f"t{result_id}",
                                f"{rows}[r{result_id}]",
                            ) + ";"
                        )
                        expressions[result_id] = f"t{result_id}"
                        addresses[result_id] = f"&t{result_id}"
                        if _is_integer_dtype(instruction.res.dtype):
                            integer_ids.add(result_id)
                        continue
                    body.append(
                        f"        {result_type} t{result_id} = {initial};"
                    )
                    body.append(
                        f"        for (ptrdiff_t r{result_id} = 0; "
                        f"r{result_id} < {int(element_count)}; ++r{result_id}) "
                        f"if ((({buffer_type(instruction.args[0])} *)"
                        f"({source}))[r{result_id}] {comparison} t{result_id}) "
                        f"t{result_id} = (({buffer_type(instruction.args[0])} *)"
                        f"({source}))[r{result_id}];"
                    )
                    expressions[result_id] = f"t{result_id}"
                    addresses[result_id] = f"&t{result_id}"
                    if _is_integer_dtype(instruction.res.dtype):
                        integer_ids.add(result_id)
                    continue
                elif op.casefold() in {"max", "min"} and len(args) == 2:
                    integral = all(map(is_integer, instruction.args))
                    result_type = _scalar_c_type(instruction.res.dtype)
                    comparison = ">" if op.casefold() == "max" else "<"
                    if integral:
                        integer_ids.add(result_id)
                    rule = max_step_rule(instruction)
                    declared = (
                        f"const {result_type} t{result_id} = "
                        + (
                            c_step(rule, op.casefold() == "max", args[0], args[1])
                            if rule else
                            f"(({args[0]}) {comparison} ({args[1]}) "
                            f"? ({args[0]}) : ({args[1]}))"
                        )
                        + ";"
                    )
                elif (op in {"Div", "FloorDiv", "Mod"}
                      and instruction.failure_arms_for(emission)
                      and not (cuda_device and _shader_float_division(module, function, instruction))):
                    prototype = "void turing_validation_error(uint32_t error_code);"
                    if prototype not in prototypes:
                        prototypes.append(prototype)
                    needs_validation_runtime = True
                    declared_storage_type = _scalar_c_type(instruction.res.dtype)
                    declared = _division_safety_statement(instruction, args, f"t{result_id}", emission)
                    from .concordance_declarations import C_OPERATOR_SAFETY, EMISSION_C
                    from .identity_concordance import Derived, Mode
                    policy = instruction.attributes["operator_safety_policy"]
                    source = value_cell(emission, function, instruction.res)
                    if source is None:
                        raise ValueError("division safety arm lacks its exact SSA identity")
                    emission.post(C_OPERATOR_SAFETY, (source, fn),
                                  (op, tuple(a.id for a in instruction.args), instruction.failure_arms_for(emission), policy),
                                  stage=EMISSION_C, provenance=Derived((source, policy)), mode=Mode.CONCORD)
                elif _python_int_true_division(instruction):
                    prototype = "void turing_validation_error(uint32_t error_code);"
                    if prototype not in prototypes:
                        prototypes.append(prototype)
                    needs_validation_runtime = True
                    declared_storage_type = "double"
                    declared = _python_int_true_division_statement(
                        args, f"t{result_id}",
                    )
                elif (
                    op in _PYTHON_INT_OPERATIONS
                    and len(args) == _PYTHON_INT_OPERATIONS[op]
                    and _python_int_work_kind(instruction) is not None
                    and _python_int_spelled(op, instruction)
                ):
                    prototype = "void turing_validation_error(uint32_t error_code);"
                    if prototype not in prototypes:
                        prototypes.append(prototype)
                    needs_validation_runtime = True
                    integer_ids.add(result_id)
                    kind = _scalar_c_type(instruction.res.dtype)
                    work = _python_int_work_kind(instruction)
                    declared_storage_type = kind
                    if work == kind:
                        declared = _python_int_statement(
                            op, args, f"t{result_id}", kind,
                        )
                    else:
                        declared = _python_int_narrowed_statement(
                            instruction, _python_int_statement(
                                op, args, f"t{result_id}_wide", work,
                            ), f"t{result_id}",
                        )
                elif op == "Pow" and len(args) == 2:
                    if _is_integer_dtype(instruction.res.dtype):
                        shortfalls.append(CEmissionShortfall(
                            op, f"integer Pow requires the shared exact power reduction before C emission in {fn}",
                        ))
                        continue
                    declared_storage_type = "double"
                    # Constant exponents approved by the active work contract
                    # have already been rewritten by
                    # reduce_constant_exponent_pow. A Pow that survives that
                    # shared pass is the generic operation; libm pow is C's
                    # faithful spelling, not a backend-private identity.
                    declared = (
                        f"const double t{result_id} = "
                        f"pow({args[0]}, {args[1]});"
                    )
                elif op.casefold() in _TERNARY and len(args) == 3:
                    declared_storage_type = "double"
                    declared = (
                        f"const double t{result_id} = "
                        f"fma({args[0]}, {args[1]}, {args[2]});"
                    )
                elif op.casefold() in _BINARY_MATH and len(args) == 2:
                    declared_storage_type = "double"
                    declared = (
                        f"const double t{result_id} = "
                        f"{_BINARY_MATH[op.casefold()]}({args[0]}, {args[1]});"
                    )
                elif op in _BINARY and len(args) == 2:
                    integral = all(map(is_integer, instruction.args))
                    kind = _scalar_c_type(instruction.res.dtype)
                    if integral:
                        integer_ids.add(result_id)
                    expression = f"({args[0]} {_BINARY[op]} {args[1]})"
                    if (
                        op == "Div"
                        and any(map(is_integer, instruction.args))
                        and kind in {"double", "float"}
                    ):
                        # Program: ``t = a / b`` with int64 ``a``, ``b``
                        # (Div -> float64).  Wrong spelling: C ``/`` on two
                        # int64_t operands truncates (7 / 2 == 3.0).  Rule:
                        # a Div whose result is floating is true division;
                        # integer operands are converted before dividing.
                        integer_ids.discard(result_id)
                        expression = (
                            f"((double)({args[0]}) / (double)({args[1]}))"
                        )
                    if integral and op in {"Add", "Sub", "Mul"}:
                        layout = dtype_layout(instruction.res.dtype)
                        # C promotes uint8/uint16 to signed int before Mul;
                        # uint16_max**2 would then overflow signed int. Use
                        # the canonical uint32 working type before the final
                        # declared-width cast, matching native integer wrap.
                        unsigned = dtype_layout(
                            f"uint{max(32, 8 * layout.byte_size)}"
                        ).c_storage_type
                        expression = (
                            f"({kind})(({unsigned})({args[0]}) "
                            f"{_BINARY[op]} ({unsigned})({args[1]}))"
                        )
                    declared = (
                        f"const {kind} t{result_id} = "
                        f"{expression};"
                    )
                    from .ssa_llvm_backend import python_int_overflow_checked

                    if (
                        integral and op == "Add" and kind == "int64_t"
                        and (instruction.attributes or {}).get("binding")
                        == "loop_induction_step"
                    ):
                        # A range loop's induction step saturates, as the
                        # LLVM lane's ``llvm.sadd.sat`` (precompile_to_ssa).
                        declared = (
                            f"int64_t t{result_id} = 0; if (__builtin_add_overflow("
                            f"(int64_t)({args[0]}), (int64_t)({args[1]}), "
                            f"&t{result_id})) t{result_id} = "
                            f"((int64_t)({args[1]}) > 0) ? INT64_MAX : INT64_MIN;"
                        )
                    elif (
                        integral and op in {"Add", "Sub", "Mul"}
                        and kind in _PYTHON_INT_C_WIDTHS
                        and python_int_overflow_checked(instruction)
                    ):
                        # The LLVM lane's rule (python_int_overflow_checked):
                        # Python ``int`` arithmetic never wraps.
                        prototype = (
                            "void turing_validation_error(uint32_t error_code);"
                        )
                        if prototype not in prototypes:
                            prototypes.append(prototype)
                        needs_validation_runtime = True
                        builtin = {
                            "Add": "__builtin_add_overflow",
                            "Sub": "__builtin_sub_overflow",
                            "Mul": "__builtin_mul_overflow",
                        }[op]
                        # Each operand enters in its own width: the builtin
                        # computes the exact sum, difference or product and
                        # reports one that leaves the result's width, so an
                        # int128 operand of an int64 result is never
                        # truncated on the way in.
                        left_kind, right_kind = (
                            _scalar_c_type(value.dtype)
                            if str(value.dtype) == "int128" else kind
                            for value in instruction.args
                        )
                        declared = (
                            f"{kind} t{result_id}; if ({builtin}("
                            f"({left_kind})({args[0]}), ({right_kind})({args[1]}), "
                            f"&t{result_id})) "
                            f"turing_validation_error({_INT_OVERFLOW_CODE}u);"
                        )
                elif op in _INTEGER_BINARY and len(args) == 2:
                    integer_ids.add(result_id)
                    kind = _scalar_c_type(instruction.res.dtype)
                    left, right = args
                    # These are integer operations by definition and C
                    # refuses a floating operand outright ("invalid operands
                    # to binary expression ('double' and 'int64_t')"), so
                    # the operands are made integral here rather than relying
                    # on each one arriving that way.  LLVM's own lowering of
                    # the same opcodes does exactly this -- ``fptosi double
                    # %a to i64`` on both sides before the shift, then
                    # ``sitofp`` on the result -- and the declared result
                    # kind below still carries the conversion back.
                    #
                    # ``shl`` reached the C compiler with a double left
                    # operand while the ``shr`` beside it was integral, so
                    # this was decided per operand somewhere upstream; an
                    # integer operation should not depend on that.
                    left_type = (_scalar_c_type(instruction.args[0].dtype)
                                 if is_integer(instruction.args[0]) else "int64_t")
                    left = f"({left_type})({left})"
                    right = f"(int64_t)({right})"
                    if op in {"LShr", "Shr", "Shl"}:
                        layout = dtype_layout(instruction.args[0].dtype)
                        unsigned = dtype_layout(
                            f"uint{max(32, 8 * layout.byte_size)}"
                        ).c_storage_type
                        source_unsigned = _unsigned_c_type(instruction.args[0].dtype)
                        left = f"({unsigned})(({source_unsigned})({left}))"
                    elif op == "AShr":
                        layout = dtype_layout(instruction.args[0].dtype)
                        signed = dtype_layout(f"int{8 * layout.byte_size}").c_storage_type
                        left = f"({signed})({left})"
                    declared = (
                        f"const {kind} t{result_id} = "
                        f"({kind})({left} {_INTEGER_BINARY[op]} {right});"
                    )
                elif op in _LOGICAL_BINARY and len(args) >= 2:
                    integer_ids.add(result_id)
                    logical_expression = f" {_LOGICAL_BINARY[op]} ".join(
                        f"({argument})" for argument in args)
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} t{result_id} = "
                        f"({logical_expression});"
                    )
                elif op in {"LNot", "Not", "logical_not"} and len(args) == 1:
                    integer_ids.add(result_id)
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} t{result_id} = (!({args[0]}));"
                    )
                elif op == "Invert" and len(args) == 1:
                    integer_ids.add(result_id)
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} "
                        f"t{result_id} = (~({args[0]}));"
                    )
                elif op in _FLOORED and len(args) == 2:
                    integral = all(map(is_integer, instruction.args))
                    helper = (
                        _floored_integer_helper(op, instruction.args)
                        if integral else _FLOORED[op][1]
                    )
                    kind = _scalar_c_type(instruction.res.dtype)
                    if integral:
                        integer_ids.add(result_id)
                    if integral and all(_is_unsigned_dtype(value.dtype)
                                        for value in instruction.args):
                        # A uint64 above INT64_MAX must never enter the signed
                        # long-long floor helper. Unsigned division is already
                        # floored because both operands are nonnegative.
                        symbol = "%" if op == "Mod" else "/"
                        expression = f"({args[0]} {symbol} {args[1]})"
                    elif integral and any(_is_unsigned_dtype(value.dtype)
                                          for value in instruction.args):
                        shortfalls.append(CEmissionShortfall(
                            op, f"mixed signed/unsigned floor operation requires an explicit conversion in {fn}",
                        ))
                        continue
                    else:
                        expression = f"{helper}({args[0]}, {args[1]})"
                    declared = f"const {kind} t{result_id} = {expression};"
                elif op in _C_UNSIGNED_COMPARISONS and len(args) == 2:
                    integer_ids.add(result_id)
                    left_type = _unsigned_c_type(instruction.args[0].dtype)
                    right_type = _unsigned_c_type(instruction.args[1].dtype)
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} t{result_id} = "
                        f"(({left_type})({args[0]}) "
                        f"{_C_UNSIGNED_COMPARISONS[op]} "
                        f"({right_type})({args[1]}));"
                    )
                elif op in _C_COMPARISONS and len(args) == 2:
                    integer_ids.add(result_id)
                    comparison = f"({args[0]} {_C_COMPARISONS[op]} {args[1]})"
                    operand_types = tuple(str(value.dtype or "").casefold()
                                          for value in instruction.args)
                    scalar_types = {
                        "none", "bool", "i1", "int", "long", "int8", "int16",
                        "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                        "i8", "i16", "i32", "i64", "float", "float32", "float64",
                        "f32", "f64", "double",
                    }
                    if (
                        op in {"Eq", "Ne"} and "none" in operand_types
                        and all(dtype in scalar_types for dtype in operand_types)
                        and all((value.accounting or {}).get("program_abi_storage")
                                not in {"reference", "record"} for value in instruction.args)
                    ):
                        # None's storage cell is not a numeric value. Its
                        # equality follows the semantic SSA type, so 0.0 is
                        # never mistaken for absence merely because both
                        # native cells contain zero. Tagged optional/reference
                        # representations must use their own presence tests.
                        equal = operand_types == ("none", "none")
                        comparison = str(int(equal if op == "Eq" else not equal))
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} t{result_id} = "
                        f"{comparison};"
                    )
                elif op == "Neg" and len(args) == 1:
                    kind = (
                        _scalar_c_type(instruction.res.dtype)
                    )
                    # Program: ``return -n`` declared int128 (the int
                    # overflow union's exact arm).  Wrong record: ``-n`` ran
                    # in n's int64 and -(-2**63) wrapped before widening.
                    # Rule: negate in the declared domain (an exact widening
                    # of the operand), as the binary ops do.
                    declared = (
                        f"const {kind} t{result_id} = (-({kind})({args[0]}));"
                    )
                elif (
                    op.casefold() in _UNARY_PREDICATES
                    and len(args) == 1
                ):
                    integer_ids.add(result_id)
                    declared = (
                        f"const {_scalar_c_type(instruction.res.dtype)} "
                        f"t{result_id} = "
                        f"{_UNARY_PREDICATES[op.casefold()]}({args[0]});"
                    )
                elif (
                    op.casefold() == "abs" and len(args) == 1
                    and is_integer(instruction.args[0])
                    and _is_integer_dtype(instruction.res.dtype)
                ):
                    # Program: ``c0 = abs(n - 5); return c0 + sum(ws)``
                    # (fuzz p11_63, corpus c420).  Wrong record: ``Abs``
                    # was spelled ``fabs`` into a double local whatever its
                    # dtype, and the int64 result slot took that double's
                    # bits: 21 came back as 4620693217682128909.  Rule: an
                    # integer ``Abs`` is integer magnitude in the result's
                    # own type, as the LLVM lane spells it (negation wraps
                    # through the unsigned type, as LLVM's ``sub`` does).
                    kind = _scalar_c_type(instruction.res.dtype)
                    declared_storage_type = kind
                    integer_ids.add(result_id)
                    declared = (
                        f"const {kind} t{result_id} = "
                        f"(({args[0]}) < 0 ? ({kind})(0 - "
                        f"({_unsigned_c_type(instruction.res.dtype)})"
                        f"({args[0]})) : ({args[0]}));"
                    )
                elif (
                    op == "BitLength" and len(args) == 1
                    and is_integer(instruction.args[0])
                    and _is_integer_dtype(instruction.res.dtype)
                ):
                    kind = _scalar_c_type(instruction.res.dtype)
                    declared_storage_type = kind
                    integer_ids.add(result_id)
                    declared = (
                        f"const {kind} t{result_id} = "
                        f"({kind})turing_bit_length((long long)({args[0]}));"
                    )
                elif (
                    op.casefold() in _INTEGER_VALUED_UNARY and len(args) == 1
                    and _is_integer_dtype(instruction.res.dtype)
                ):
                    # Program: ``x = n * 0.75; return round(x) + 3`` (silent
                    # lane D6, corpus c436).  Wrong record: an int64
                    # ``round`` was spelled into a double local whatever its
                    # dtype, and the integer ``Add`` reading it converted
                    # that double through ``uint64_t`` (undefined for a
                    # negative double): n=-3 returned 2, not 1.  Rule: an
                    # integer-valued unary with an integer result is
                    # declared in the result's own type.  An integer operand
                    # is already integral (Python's ``round``/``floor`` of an
                    # int is the int) and never passes through double.
                    kind = _scalar_c_type(instruction.res.dtype)
                    declared_storage_type = kind
                    integer_ids.add(result_id)
                    rounded = (
                        args[0] if is_integer(instruction.args[0])
                        else f"{_UNARY_FOLDED[op.casefold()]}({args[0]})"
                    )
                    declared = f"const {kind} t{result_id} = ({kind})({rounded});"
                elif op.casefold() in _UNARY_FOLDED and len(args) == 1:
                    if _is_integer_dtype(instruction.res.dtype):
                        shortfalls.append(CEmissionShortfall(
                            op, f"no integer-result C spelling in {fn}",
                        ))
                        continue
                    declared_storage_type = _scalar_c_type(instruction.res.dtype)
                    function_name_in_c = _UNARY_FOLDED[op.casefold()]
                    if declared_storage_type == "float":
                        function_name_in_c += "f"
                    declared = (
                        f"const {declared_storage_type} t{result_id} = "
                        f"{function_name_in_c}({args[0]});"
                    )
                if declared is None:
                    shortfalls.append(CEmissionShortfall(
                        op, f"no module-lane C spelling in {fn}",
                    ))
                    continue
                expressions[result_id] = f"t{result_id}"
                if op in {"GetElementPtr", "getelementptr"}:
                    addresses[result_id] = f"t{result_id}"
                elif _pointer_value_depth(instruction.res) > 0:
                    # This produced value is itself an address. GEP and call
                    # consumers need that address, not the address of the
                    # local pointer variable which happens to hold it.
                    addresses[result_id] = f"t{result_id}"
                elif not tuple(instruction.res.shape or ()) or all(
                    isinstance(extent, int) and extent == 1
                    for extent in instruction.res.shape
                ):
                    # A scalar producer forwarded to a pointer formal must use
                    # the produced scalar's address, never a tensor-table tmp
                    # that merely shares its semantic id. Singleton shaped
                    # values emitted here also live in the scalar just declared;
                    # their output buffer has not yet been written.
                    if declared.startswith("const "):
                        declared = declared[len("const "):]
                    addresses[result_id] = f"&t{result_id}"
                    # This address belongs to the C local just emitted. A
                    # logical predicate can carry a double-valued repository
                    # buffer contract while its scalar instruction creates a
                    # uint8_t cell. Call conversions must use the actual cell.
                    address_buffer_types[result_id] = (
                        loaded_type if op == "Load" else declared_storage_type
                    )
                if (
                    result_id in emitted_scalar_locals
                    and not tuple(instruction.res.shape or ())
                    and _pointer_value_depth(instruction.res) == 0
                ):
                    # Mutable source identities can be loaded repeatedly
                    # after stores while retaining one SSA/storage id.  C has
                    # one function scope around all emitted labels, so the
                    # incumbent local is assigned on later definitions rather
                    # than redeclared.  This also makes branch/loop replay a
                    # finite overwrite of one physical scalar cell.
                    separator = declared.find("=")
                    if separator >= 0:
                        declared = f"t{result_id} {declared[separator:]}"
                elif (
                    not tuple(instruction.res.shape or ())
                    and _pointer_value_depth(instruction.res) == 0
                ):
                    emitted_scalar_locals.add(result_id)
                body.append("        " + declared)

        flush_trace()
        span.close()
        # Planner regions commonly have no Ret instruction: their declared
        # output record is the terminator contract.  Publish scalar results
        # at the lexical end as well; shaped results were written directly
        # into their caller-owned buffers throughout the body.
        if not any(
            instruction.op in {"Ret", "ret", "Return", "return"}
            for block in function.blocks.values()
            for instruction in block.instrs
        ):
            body.extend(output_publications())
            span.take(
                UnitKind.OUTPUT_STORE, args=native_outputs[fn],
                extra_cells=tuple(dict.fromkeys(owned_publication_causes)),
            )

        declarations = [
            f"    {kind} t{phi_id};"
            for phi_id, kind in sorted(phi_declarations.items())
        ]
        # A Phi is spelled by its hoisted declaration (plan 100, 4.4).
        for (phi_id, _kind), line in zip(
            sorted(phi_declarations.items()), declarations,
        ):
            recorder.unit(
                UnitKind.DECLARATION, line, result=phi_id,
                spelling=f"t{phi_id}",
            )
        declarations.extend(local_tensor_declarations)
        if owns_threads or owns_sync:
            declarations.append("    turing_thread_scope source_threads = {0};")
        declarations.extend(
            f"    {element_type} {storage_name}[{count}] = {{0}};"
            if cuda_device else f"    {element_type} *{storage_name} = NULL;"
            for element_type, storage_name, count in frame_allocations
        )
        # Tensor temporaries and frame storage: declared storage, no value
        # of their own in the line (derived from the function cell only).
        for line in declarations[len(phi_declarations):]:
            recorder.unit(UnitKind.DECLARATION, line,
                          extra_cells=tuple(tensor_storage_cells))
        allocation_setup = [
            line
            for element_type, storage_name, count in frame_allocations
            if not cuda_device
            for line in (
                f"    {storage_name} = calloc({count}, "
                f"sizeof(*{storage_name}));",
                f"    if ({storage_name} == NULL) "
                f"goto cleanup_{_c_symbol(fn)};",
            )
        ]
        cleanup = [
            f"cleanup_{_c_symbol(fn)}:",
            *(("    turing_thread_scope_clear(&source_threads);",) if owns_threads or owns_sync else ()),
            *(
                f"    free({storage_name});"
                for _element_type, storage_name, _count
                in reversed(frame_allocations)
                if not cuda_device
            ),
            "    return;",
        ]
        for line in allocation_setup:
            recorder.unit(UnitKind.STATEMENT, line,
                          extra_cells=tuple(tensor_storage_cells))
        recorder.unit(UnitKind.RETURN, "\n".join((*cleanup, "}")))
        prototypes.append(
            f"{function_qualifier} {function_return_type} {_c_symbol(fn)}("
            + ", ".join(parameters) + ");"
        )
        recorder.unit(
            UnitKind.PROTOTYPE, prototypes[-1], spelling=_c_symbol(fn),
        )
        definitions.append("\n".join((
            header,
            *declarations,
            *allocation_setup,
            *body,
            *cleanup,
            "}",
        )))
        if fn != function_name:
            recorder.finish(definitions[-1])
        else:
            # The root's row also holds the public wrapper's units
            # (plan 100, 4.3); it is finished after the wrapper.
            root_definition = definitions[-1]

    # -- the public wrapper: same buffer ABI as the LLVM lane ---------------
    root = module.functions[function_name]
    from .ssa_storage_requirements import (
        function_storage_requirements,
        is_compiler_owned_storage,
        is_structural_abi_value as _is_structural_abi_value,
        public_sequence_capacity_sources,
        public_sequence_input_ports,
        public_owned_sequence_returns,
    )

    storage_requirements = function_storage_requirements(module, function_name)
    buffer_order: list[int] = []
    buffer_shapes: list[tuple[int, ...]] = []
    output_extent_sources: list[tuple[int, int]] = []
    sequence_capacity_relations = public_sequence_capacity_sources(module, function_name)
    sequence_input_ports = public_sequence_input_ports(module, function_name)
    # These exact proof-backed descriptor ports are scalar cells, even
    # when a helper's one-cell storage view contributes shape (1,).
    bounded_extent_members = {
        int(value_id)
        for relation in sequence_capacity_relations
        for value_id in (relation.output_length_id, relation.output_capacity_id)
    }
    bounded_public_members = {
        int(value_id)
        for relation in sequence_capacity_relations
        for value_id in (relation.output_data_id, relation.output_length_id,
                         relation.output_capacity_id)
    }
    owned_sequence_ports = public_owned_sequence_returns(module, function_name)
    output_heap_sequences = tuple(
        (ports.data_id, ports.length_id, ports.capacity_id, ports.owner_id,
         ports.element_dtype) for ports in owned_sequence_ports
    )
    owned_port_ids = {
        value_id for sequence in output_heap_sequences for value_id in sequence[:4]
    }
    release_entry_name = f"{name}_release_owned_results" if owned_sequence_ports else None
    # Match LLVM: a selected native pointer cell is not an owned public
    # sequence until the exact escape/length/release contract exists.
    from .ir_sequence_tables import SSASequenceCapacityPolicy
    root_sequence_table = getattr(module, "sequence_tables", {}).get(function_name)
    if root_sequence_table is not None:
        for value in native_outputs[function_name]:
            descriptor = root_sequence_table.sequences.get(int(value.id))
            if (descriptor is not None
                    and descriptor.capacity_policy is SSASequenceCapacityPolicy.DYNAMIC
                    and descriptor.heap_owner_value_id is not None
                    and is_compiler_owned_storage(value)
                    and int(value.id) not in owned_port_ids
                    and int(value.id) not in {r.output_data_id for r in sequence_capacity_relations}):
                shortfalls.append(CEmissionShortfall(
                    "Ret", f"owned sequence {value.id} has no validated public ownership escape contract"))
    # Guarded topk(values, k).indices has a dynamic logical extent even
    # when its allocation is bounded by the input tensor. The bound and
    # result binding identify that storage separately from the computed
    # count (rank one) or shape vector (higher ranks); none is an input
    # extent copied onto the returned tensor.
    output_capacity_sources = tuple(
        (item.output_data_id, item.input_data_id)
        for item in sequence_capacity_relations
    ) + tuple((item.output_data_id, item.input_data_id)
              for item in tensor_capacity_relations)
    returned_values = {
        int(value.id): value
        for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
        for value in instruction.args
    }
    output_length_sources = tuple(
        (item.output_data_id, item.output_length_id)
        for item in sequence_capacity_relations
    ) + tuple((item.output_data_id, item.output_count_id)
              for item in tensor_capacity_relations
              if _declared_span_rank(returned_values[item.output_data_id]) == 1)
    output_shape_sources = tuple(
        (item.output_data_id, item.output_shape_id)
        for item in tensor_capacity_relations
        if item.output_data_id not in dict(output_length_sources)
    )
    bounded_tensor_output_ids = {item.output_data_id for item in tensor_capacity_relations}
    buffer_dtypes: list[str] = []
    entry_lines: list[str] = []
    root_allocations: list[tuple[str, str, int]] = []
    root_allocation_proofs: dict[str, tuple] = {}
    # The wrapper's units are posted under the root function's row.
    wrapper = recorders.get(function_name) or emission_recorder(
        emission, root, Backend.C_MODULE, stage=EMISSION_C,
        symbol=_c_symbol(function_name),
    )
    entry_span = wrapper.span(entry_lines)
    #: The wrapper's FORMAL units, one per public buffer slot.
    formal_units: list[Any] = []

    def activation_array(element_type: str, count: int) -> str:
        """Allocate wrapper-owned storage with LLVM alloca lifetime."""

        name = f"root_storage_{len(root_allocations)}"
        root_allocations.append((element_type, name, max(1, int(count))))
        return name
    rendered_actuals: list[str] = []
    owned_storage_names: dict[int, str] = {}
    record_parameter_ids = {
        int(value_id)
        for parameter_name, value_id in root.metadata.get(
            "parameter_names", ()
        )
        if str(parameter_name) in dict(
            root.metadata.get("parameter_record_abi") or {}
        )
    }

    def is_structural_abi_value(value) -> bool:
        """Whether *value* is a descriptor rather than physical storage."""

        return _is_structural_abi_value(root, value)

    def is_private_root_storage(value) -> bool:
        if int(value.id) in owned_port_ids | bounded_public_members:
            return False
        accounting = dict(value.accounting or {})
        return (
            is_compiler_owned_storage(value)
            or is_structural_abi_value(value)
            or accounting.get("split_from_unproven_alias") is not None
            or accounting.get("split_from_result_storage") is not None
        )

    def rendered_root_value(value_id: int) -> str | None:
        if value_id in owned_storage_names:
            return owned_storage_names[value_id]
        if value_id in buffer_order:
            return f"b{buffer_order.index(value_id)}"
        return None

    for slot, formal in enumerate(root.args):
        value_id = int(formal.id)
        requirement = storage_requirements.get(value_id)
        if is_private_root_storage(formal):
            if value_id not in owned_storage_names:
                owned = f"frame_{value_id}"
                owned_storage_names[value_id] = owned
                held = solved_buffer_type(function_name, formal)
                split_source = (formal.accounting or {}).get(
                    "split_from_unproven_alias"
                )
                authored_shape = tuple(formal.shape or ())
                element_count = (
                    math.prod(authored_shape)
                    if split_source is not None and authored_shape
                    else requirement.element_count
                    if requirement is not None
                    and requirement.element_count is not None
                    # A rank-0, non-dynamic storage requirement is a proven
                    # single cell (``element_count`` is ``None`` only
                    # because the shape is empty).
                    else 1
                    if requirement is not None
                    and tuple(requirement.shape) == ()
                    and not requirement.dynamic
                    and authored_shape == ()
                    else None
                )
                if value_id in record_parameter_ids:
                    # A record parameter's arena is its cell table: one
                    # 8-byte cell per declared field, initialized by the
                    # relocation prologue below. A storage requirement of a
                    # single handle cell would make those writes a heap
                    # overrun.
                    record_descriptor = (
                        getattr(module, "record_tables", {})
                        .get(function_name)
                    )
                    if record_descriptor is not None:
                        record_entry = record_descriptor.records.get(value_id)
                        if record_entry is not None:
                            element_count = max(
                                int(element_count or 0),
                                len(record_entry.fields),
                            )
                pointer_cell = None
                if element_count is None:
                    from .source_sequence_pointer_cells import (
                        sequence_pointer_cell, sequence_child_pointer_cell,
                    )
                    pointer_cell = sequence_pointer_cell(module, function_name, value_id)
                    if pointer_cell is None:
                        pointer_cell = sequence_child_pointer_cell(module, function_name, value_id)
                    if pointer_cell is None:
                        pointer_cell = _linked_sequence_pointer_cell(
                            module, function_name, value_id,
                        )
                    if pointer_cell is not None:
                        # The dynamic payload keeps its unknown extent. Only
                        # its exact descriptor's native pointer CELL is sized.
                        element_count = pointer_cell.element_count
                        held = c_lane_storage_for_llvm_type("ptr")
                if element_count is None:
                    # Lane D, item D1. Wrong record: a private root arena
                    # with no storage requirement (or a dynamic or ranked
                    # one with no element count), no split-source shape and
                    # no record cell table was sized ``else 1``. One element
                    # is a default, not a proof; a formal that is really a
                    # row or a table would overrun it silently. Rule: a
                    # private root arena's extent comes from its storage
                    # requirement, the authored shape of its split source,
                    # or its record cell table; otherwise the artifact is
                    # refused by name. The one-cell arena below exists only
                    # so the rest of the wrapper renders; a shortfall makes
                    # the artifact incomplete, so it is never compiled.
                    shortfalls.append(CEmissionShortfall(
                        "storage",
                        "private-root-storage-unproven: root formal "
                        f"{value_id} of {function_name} has no storage "
                        "requirement, split-source shape or record cell "
                        "table that proves its extent",
                    ))
                    element_count = 1
                owned = activation_array(held, element_count)
                if pointer_cell is not None:
                    root_allocation_proofs[owned] = pointer_cell.proof_cells
                owned_storage_names[value_id] = owned
                copied_from = (
                    rendered_root_value(int(split_source))
                    if split_source is not None else None
                )
                if copied_from is None:
                    allocation_count = next(
                        count for _kind, name, count in root_allocations
                        if name == owned
                    )
                    entry_lines.append(
                        f"    memset({owned}, 0, sizeof(*{owned}) "
                        f"* {allocation_count});"
                    )
                    entry_span.take(
                        UnitKind.STATEMENT, args=(value_id,), spelling=owned,
                    )
                else:
                    allocation_count = next(
                        count for _kind, name, count in root_allocations
                        if name == owned
                    )
                    entry_lines.append(
                        f"    memcpy({owned}, {copied_from}, "
                        f"sizeof(*{owned}) * {allocation_count});"
                    )
                    entry_span.take(
                        UnitKind.STATEMENT,
                        args=(value_id, int(split_source)), spelling=owned,
                    )
            rendered_actuals.append(owned_storage_names[value_id])
            continue
        if value_id in buffer_order:
            rendered_actuals.append(f"b{buffer_order.index(value_id)}")
            continue
        buffer_order.append(value_id)
        buffer_shapes.append(tuple(
            () if value_id in bounded_extent_members and _declared_span_rank(formal) == 0
            else requirement.shape if requirement is not None else formal.shape or ()
        ))
        held = solved_buffer_type(function_name, formal)
        buffer_dtypes.append(_public_buffer_dtype(solved_buffer_dtype(function_name, formal, held)))
        index = len(buffer_order) - 1
        entry_lines.append(
            f"    {held} *b{index} = "
            f"({held} *)buffers[{index}];"
        )
        formal_units.append(entry_span.take(
            UnitKind.FORMAL, args=(value_id,), spelling=f"b{index}",
        ))
        rendered_actuals.append(f"b{index}")
    root_formal_ids = {int(formal.id) for formal in root.args}
    watched_private_copies = []
    for output in native_outputs[function_name]:
        output_id = int(output.id)
        if is_structural_abi_value(output) and output_id not in set(map(int, watch)):
            owned = f"frame_output_{output_id}"
            element_type = solved_buffer_type(function_name, output)
            shape = tuple(output.shape or ())
            if shape:
                owned = activation_array(element_type, math.prod(shape))
                rendered_actuals.append(owned)
            else:
                entry_lines.append(f"    {element_type} {owned} = 0;")
                entry_span.take(
                    UnitKind.DECLARATION, args=(output_id,), spelling=owned,
                )
                rendered_actuals.append(f"&{owned}")
            continue
        if output_id in root_formal_ids and output_id not in owned_storage_names:
            continue
        # Program: ``s = S(); return use(s, n)`` where ``use`` writes and
        # returns ``s.check``.  Wrong record: root returned its private
        # record-slot formal, the wrapper skipped it as unwatched frame
        # storage, freed it, and the artifact reported complete with no
        # buffer carrying the answer.  Rule: a private frame formal that
        # root RETURNS is a public result; it is copied out like a watched
        # one.  Other unwatched private formals stay frame business.
        if (
            output_id in root_formal_ids
            and output_id not in set(map(int, watch))
            and output_id not in returned_values
        ):
            continue
        if output_id in buffer_order:
            rendered_actuals.append(f"b{buffer_order.index(output_id)}")
            continue
        if _runtime_sized_span(output) and output_id not in bounded_tensor_output_ids:
            # A runtime-sized public result is allocated from the public
            # input whose extents it takes (``output_extent_sources``),
            # followed from the call-result hop through the shape edges.
            # One with no such input is refused, never sized one element.
            hop = (output.accounting or {}).get("ssa_call_result_from")
            origin = (
                None if not hop
                else resolve_span_origin(str(hop[0]), int(hop[1]))
            )
            if (
                origin is None or origin[0] != "public"
                or int(origin[1]) not in buffer_order
                or int(origin[1]) not in root_formal_ids
            ):
                shortfalls.append(CEmissionShortfall(
                    "Ret", f"runtime-sized result %t{output_id} takes its "
                    "extents from no public input; refusing to size it as "
                    "one element",
                ))
            else:
                output_extent_sources.append((output_id, int(origin[1])))
        buffer_order.append(output_id)
        buffer_shapes.append(tuple(
            () if output_id in bounded_extent_members and _declared_span_rank(output) == 0
            else storage_requirements.get(output_id).shape
            if output_id in storage_requirements else output.shape or ()
        ))
        element_type = solved_buffer_type(function_name, output)
        buffer_dtypes.append(_public_buffer_dtype(solved_buffer_dtype(function_name, output, element_type)))
        index = len(buffer_order) - 1
        entry_lines.append(
            f"    {element_type} *b{index} = "
            f"({element_type} *)buffers[{index}];"
        )
        formal_units.append(entry_span.take(
            UnitKind.FORMAL, args=(output_id,), spelling=f"b{index}",
        ))
        if output_id in root_formal_ids:
            # A private frame formal is already passed to the function. Watch
            # copies its final contents out without changing its initialization
            # or lifetime, and without adding another function argument.
            count = math.prod(buffer_shapes[-1]) if buffer_shapes[-1] else 1
            watched_private_copies.append(
                f"    memcpy(b{index}, {owned_storage_names[output_id]}, sizeof(*b{index}) * {count});"
            )
        else:
            rendered_actuals.append(f"b{index}")
    # Private sequence arenas and their capacity cells share this activation.
    # calloc establishes empty contents, but zero is not the capacity of an
    # allocated arena. Publish the actual column allocation bound before any
    # native append can test it. Caller-owned descriptors retain their input.
    from ..transmogrifier.ssa import SSASequenceCapacityPolicy
    root_sequences = getattr(module, "sequence_tables", {}).get(function_name)
    allocation_counts = {name: count for _kind, name, count in root_allocations}
    heap_releases: list[str] = []
    if root_sequences is not None or _linked_frame_sequences(
        module, function_name,
    ):
        for sequence in (
            *(root_sequences.sequences.values()
              if root_sequences is not None else ()),
            *_linked_frame_sequences(module, function_name),
        ):
            capacity = owned_storage_names.get(int(sequence.capacity_value_id))
            columns = [owned_storage_names.get(int(value_id))
                       for value_id in sequence.column_value_ids]
            owner = (
                None if sequence.heap_owner_value_id is None
                else owned_storage_names.get(int(sequence.heap_owner_value_id))
            )
            if (
                sequence.capacity_policy is SSASequenceCapacityPolicy.DYNAMIC
                and owner is not None and capacity is not None
            ):
                # A frame-owned DYNAMIC sequence starts empty: calloc gives
                # null arena cells, capacity 0 and a null owner (the LLVM
                # wrapper stores the same three explicitly).  A column that
                # is a call's output slot (``ys = make(n)``) is never read
                # before the first append reserves it: capacity 0 makes
                # that append grow and publish the arena first.  Its arenas
                # live until the entry call returns; then the owner chain is
                # released.
                release = f"    turing_heap_release({owner});"
                if release not in heap_releases:
                    heap_releases.append(release)
                continue
            # Program: ``ys = make(n)`` where ``make`` appends to its own
            # list.  The root view's column is the call's output slot, not a
            # wrapper allocation, so the check below (which required every
            # column to be one) skipped it: capacity stayed 0 and every
            # append reported "full" (n=6 returned 0).  A root-owned capacity
            # cell over any unproven column is the same refusal.
            if sequence.capacity_policy is SSASequenceCapacityPolicy.DYNAMIC:
                # A caller-provided owner (an object context's tables) keeps
                # its incoming arena, capacity and lifetime.
                continue
            if capacity is not None and capacity in allocation_counts and columns and any(
                storage_requirements.get(int(value_id)) is None
                or storage_requirements[int(value_id)].element_count is None
                for value_id in sequence.column_value_ids
            ):
                # Program: ``xs = []; while i < n: xs.append(i * 2)``;
                # ``return len(xs)`` returned 1 for n=5.  Wrong record: a
                # private arena whose element count nothing proves was
                # allocated with one element and its capacity cell set to
                # 1, so every later append reported "full" into a private
                # status cell nobody reads.  Rule: a resident sequence's
                # capacity is a proven static extent or a caller-provided
                # arena; dynamic growth is the explicit unsupported
                # boundary (``DYNAMIC_GROWTH_UNAVAILABLE``), never 1.
                shortfalls.append(CEmissionShortfall(
                    "sequence",
                    "dynamic-growth-unavailable: private sequence "
                    f"{int(sequence.sequence_id)} of {function_name} has no "
                    "proven capacity; a caller-provided arena or a static "
                    "producer extent is required",
                ))
                continue
            if capacity is not None and columns and all(
                column in allocation_counts for column in columns
            ):
                row_shapes = sequence.column_shapes or tuple(
                    () for _column in sequence.column_value_ids
                )
                count = min(
                    allocation_counts[column]
                    // max(1, math.prod(row_shape or (1,)))
                    for column, row_shape in zip(
                        columns, row_shapes, strict=True,
                    )
                )
                entry_lines.append(f"    ((int64_t *){capacity})[0] = {count};")
                entry_span.take(
                    UnitKind.STATEMENT,
                    args=(int(sequence.capacity_value_id),), spelling=capacity,
                )
    # A root-owned list of lists keeps its row slices in a child-table pool:
    # publish the pool's proven capacity and stride, as the outer capacity
    # cell above is, before any row is allocated.
    if root_sequences is not None:
        for outer_id, rows, stride in tuple(
            root.metadata.get("child_pool_static_extents", ())
        ):
            outer = root_sequences.sequences.get(int(outer_id))
            pool = None if outer is None else outer.child_table_pool
            if pool is None:
                continue
            for member_id, value in (
                (pool.capacity_value_id, int(rows) * int(stride)),
                (pool.row_stride_value_id, int(stride)),
            ):
                cell = owned_storage_names.get(int(member_id))
                if cell is None:
                    continue
                entry_lines.append(f"    ((int64_t *){cell})[0] = {value};")
                entry_span.take(
                    UnitKind.STATEMENT, args=(int(member_id),), spelling=cell,
                )
    # Program: return packet[:at], packet[at:at+n], packet[at+n:]. Each
    # returned arena reserves at most packet's rows, while the clipped-copy
    # helper writes its actual length. Initialize the caller-owned capacity
    # from that exact public input, as proved by SOURCE_SEQUENCE_CAPACITY_BOUND;
    # neither the host nor this wrapper evaluates the source slice again.
    # Every public bytes input describes its full runtime span, independently
    # of whether the function returns a slice. _read_header(packet,count)
    # previously saw zero length when no returned-slice bound initialized its
    # descriptor. Read the exact descriptor/class chain, never a parameter name.
    for ports in sequence_input_ports:
        source_extent = extent_slot(function_name, ports.data_id, "dim", 0)
        if source_extent is None:
            raise ValueError("public bytes descriptor has no native extent source")
        for member_id in (ports.length_id, ports.capacity_id):
            member = rendered_root_value(member_id)
            if member is None:
                raise ValueError("public bytes descriptor has no native extent port")
            entry_lines.append(
                f"    ((int64_t *){member})[0] = extents[{source_extent}];"
            )
            entry_span.take(
                UnitKind.STATEMENT, args=(member_id, ports.data_id),
                spelling=member,
                extra_cells=(ports.descriptor_cell, ports.contract_cell,
                             ports.source_identity_cell, ports.source_class_cell),
            )
    for relation in sequence_capacity_relations:
        capacity = rendered_root_value(relation.output_capacity_id)
        source_extent = extent_slot(function_name, relation.input_data_id, "dim", 0)
        if capacity is None or source_extent is None:
            raise ValueError("proved public sequence capacity has no native ABI port")
        entry_lines.append(
            f"    ((int64_t *){capacity})[0] = extents[{source_extent}];"
        )
        entry_span.take(
            UnitKind.STATEMENT,
            args=(relation.output_capacity_id, relation.input_data_id),
            spelling=capacity,
            extra_cells=(relation.bound_cell, relation.output_descriptor_cell,
                         relation.input_descriptor_cell),
        )
    # -- record-parameter relocation prologue -------------------------------
    # Record parameters are runtime cell arenas (the program mutates scalar
    # cells in place), but their private storage starts calloc-zeroed, so
    # every record-navigated read returned 0.0 -- dead inputs, verified on
    # the vehicle program (hub 0 m vs 5 m: bit-identical physics). Before
    # the entry call, initialize each parameter record's cells from the
    # live bindings: SPAN/SEQUENCE cells receive the field storage POINTER,
    # SCALAR cells copy the bound value. Cells are 8-byte slots in field
    # declaration order, matching the emitted GEP offsets.
    record_table = getattr(module, "record_tables", {}).get(function_name)
    if record_table is not None:
        from ..transmogrifier.ssa import SSARecordFieldStorage

        for formal in root.args:
            record_id = int(formal.id)
            descriptor = record_table.records.get(record_id)
            if descriptor is None or record_id not in record_parameter_ids:
                continue
            arena = rendered_root_value(record_id)
            if arena is None:
                continue
            for slot_index, field in enumerate(descriptor.fields):
                value_ids = tuple(field.value_ids or ())
                if not value_ids:
                    continue
                bound = rendered_root_value(int(value_ids[0]))
                if bound is None:
                    continue
                if field.storage == SSARecordFieldStorage.SCALAR:
                    entry_lines.append(
                        f"    ((double *){arena})[{slot_index}] = "
                        f"((double *)({bound}))[0];"
                        f"  /* {field.name} */"
                    )
                else:
                    entry_lines.append(
                        f"    ((void **){arena})[{slot_index}] = "
                        f"(void *)({bound});"
                        f"  /* {field.name} */"
                    )
                entry_span.take(
                    UnitKind.STATEMENT,
                    args=(record_id, int(value_ids[0])), spelling=arena,
                )
    entry_lines.append(
        f"    {_c_symbol(function_name)}("
        + ", ".join((
            *rendered_actuals,
            *(("extents",) if function_name in extent_users else ()),
        )) + ");"
    )
    entry_span.take(
        UnitKind.CALL, args=(*root.args, *native_outputs[function_name]),
        spelling=_c_symbol(function_name),
    )
    entry_lines.extend(watched_private_copies)
    entry_span.take(
        UnitKind.OUTPUT_STORE, args=tuple(int(item) for item in watch),
    )
    entry_lines.extend(heap_releases)
    wrapper_body_count = len(entry_lines)
    entry_lines = [
        *(
            f"    {element_type} {storage_name}[{count}] = {{0}};"
            if cuda_device else f"    {element_type} *{storage_name} = NULL;"
            for element_type, storage_name, count in root_allocations
        ),
        *(
            line
            for _element_type, storage_name, count in root_allocations
            if not cuda_device
            for line in (
                f"    {storage_name} = calloc({count}, "
                f"sizeof(*{storage_name}));",
                f"    if ({storage_name} == NULL) "
                f"goto cleanup_{_c_symbol(name)};",
            )
        ),
        *entry_lines,
        f"cleanup_{_c_symbol(name)}:" + (" (void)0;" if cuda_device else ""),
        *(
            f"    free({storage_name});"
            for _element_type, storage_name, _count
            in reversed(root_allocations)
            if not cuda_device
        ),
    ]
    # The reassembled wrapper: its allocation prologue and cleanup lines
    # surround the lines already posted above.
    wrapper_qualifier = function_qualifier if cuda_device else "TURING_EXPORT"
    wrapper_header = f"{wrapper_qualifier} void {name}(void **buffers, long long *extents) {{"
    wrapper_tail = 1 if cuda_device else 1 + len(root_allocations)
    wrapper_prefix = len(entry_lines) - wrapper_body_count - wrapper_tail
    wrapper_header_unit = wrapper.unit(
        UnitKind.FUNCTION_HEADER, wrapper_header, spelling=name,
    )
    for index, line in enumerate(entry_lines[:wrapper_prefix]):
        allocation_index = (index if index < len(root_allocations)
                            else (index - len(root_allocations)) // 2)
        allocation_name = root_allocations[allocation_index][1]
        wrapper.unit(UnitKind.DECLARATION, line,
                     extra_cells=root_allocation_proofs.get(allocation_name, ()))
    wrapper.unit(
        UnitKind.RETURN, "\n".join((*entry_lines[len(entry_lines) - wrapper_tail:], "}")),
    )
    release_lines = []
    release_units = []
    if owned_sequence_ports:
        from .ssa_heap_allocation import require_heap_owner
        root_values = {int(value.id): value for value in root.args}
        release_lines.append(f"TURING_EXPORT void {release_entry_name}(void **buffers) {{")
        release_units.append(wrapper.unit(
            UnitKind.FUNCTION_HEADER, release_lines[-1], spelling=release_entry_name,
            extra_cells=tuple(ports.public_cell for ports in owned_sequence_ports),
        ))
        released_owners = set()
        for ports in owned_sequence_ports:
            require_heap_owner(root_values[ports.owner_id])
            owner_index = buffer_order.index(ports.owner_id)
            if ports.owner_id not in released_owners:
                line = f"    turing_heap_release((void **)buffers[{owner_index}]);"
                release_lines.append(line)
                release_units.append(wrapper.unit(
                    UnitKind.CALL, line, args=(ports.owner_id,),
                    spelling="turing_heap_release",
                    extra_cells=(ports.public_cell, ports.descriptor_cell, ports.owner_cell),
                ))
                released_owners.add(ports.owner_id)
            for value_id in (ports.data_id, ports.length_id, ports.capacity_id):
                index = buffer_order.index(value_id)
                line = (f"    *((void **)buffers[{index}]) = NULL;" if value_id == ports.data_id
                        else f"    *((int64_t *)buffers[{index}]) = 0;")
                release_lines.append(line)
                release_units.append(wrapper.unit(
                    UnitKind.STATEMENT, line, args=(value_id,),
                    extra_cells=(ports.public_cell, ports.descriptor_cell),
                ))
        release_lines.append("}")
        release_units.append(wrapper.unit(UnitKind.RETURN, "}", spelling=release_entry_name))
    wrapper_finished = wrapper.finish("\n".join((
        *((root_definition,) if function_name in recorders else ()),
        wrapper_header, *entry_lines, "}",
        *release_lines,
    )))

    if cuda_device:
        from .ssa_cuda_compute_backend import _cuda_device_module_prelude
        non_device_prototypes = [line for line in prototypes
                                 if not line.startswith(function_qualifier + " ")
                                 and line != "void turing_validation_error(uint32_t error_code);"]
        if non_device_prototypes:
            shortfalls.append(CEmissionShortfall(
                "cuda_device", f"host prototypes in device closure: {non_device_prototypes!r}",
            ))
        prototypes = [line for line in prototypes if line.startswith(function_qualifier + " ")]
    source = "\n".join((
        "#include <math.h>",
        "#include <limits.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        *(_cuda_device_module_prelude(_FLOORED_HELPERS, _HEAP_HELPERS)
          if cuda_device else ("#include <stdatomic.h>",)),
        "#include <stdlib.h>",
        "#include <string.h>",
        # Same rationale as the scalar lane: C grants no reassociation
        # licence, so withdrawing contraction is the whole of
        # SECTION_ISOLATION, and every fma() still present is deliberate.
        "#pragma STDC FP_CONTRACT OFF",
        "#if defined(_WIN32)",
        "#define TURING_EXPORT __declspec(dllexport)",
        "#else",
        "#define TURING_EXPORT __attribute__((visibility(\"default\")))",
        "#endif",
        "",
        *(() if cuda_device else (*_FLOORED_HELPERS, *_HEAP_HELPERS)),
        *(("#include \"turing_validation_runtime.h\"",) if exception_runtime_required and not thread_runtime_required else ()),
        *(("#include \"turing_thread_table.h\"",
           "extern void turing_validation_error(uint32_t);",
           "extern void turing_validation_error_reset(void);",
           "extern uint32_t turing_validation_error_take(void);") if thread_runtime_required else ()),
        "",
        *(_TRACE_HELPERS if trace else ()),
        "",
        *(
            _POOL_DECLARATIONS
            if pooled_regions or effect_guard_used[0] else ()
        ),
        *(('#include "turing_gl_lane.h"',) if gl_dispatched_lanes else ()),
        *deployment_support,
        *thread_support,
        "",
        *(c_slot_runtime(name, len(slot_functions)) if slot_functions else ()),
        "",
        *prototypes,
        "",
        *definitions,
        "",
        *deployment_trampolines,
        *thread_trampolines,
        "",
        wrapper_header,
        *entry_lines,
        "}",
        *release_lines,
        "",
    ))
    # MODULE_TEXT derives from every reachable function's finished row (the
    # root's holds the wrapper); BUFFER_ORDER from each slot value's cell.
    module_text = post_artifact_part(
        emission, name, Backend.C_MODULE, ArtifactPart.MODULE_TEXT,
        data=source,
        sources=tuple(
            wrapper_finished if fn == function_name else recorders[fn].finished
            for fn in reachable if fn in recorders
        ),
        reason=FUNCTION_TEXT_PENDING, stage=EMISSION_C,
        module=module, what="emit_ssa_module_to_c",
    )
    buffer_order_cell = None if emission is None else post_artifact_part(
        emission, name, Backend.C_MODULE, ArtifactPart.BUFFER_ORDER,
        data=repr((
            tuple(buffer_order), tuple(buffer_dtypes), tuple(buffer_shapes),
            tuple(extent_order),
        )),
        location=tuple(buffer_order),
        sources=tuple(
            value_cell(emission, root, value_id) for value_id in buffer_order
        ),
        reason=VALUE_WITHOUT_IDENTITY_CELL, stage=EMISSION_C,
    )
    # The host-facing layout is a book fact first: one row per ProgramABI
    # slot, DERIVED from the slot values' cells and BUFFER_ORDER.
    post_program_abi_field_slots(
        emission, root, name, Backend.C_MODULE, buffer_order=buffer_order,
        buffer_dtypes=buffer_dtypes, buffer_shapes=buffer_shapes,
        buffer_order_cell=buffer_order_cell, stage=EMISSION_C,
    )
    # The entry's API as a host sees it: DERIVED from the wrapper's header
    # and formal units, the root's function_output cells, BUFFER_ORDER and
    # the slot rows above.
    api_contract_cell = post_api_contract(
        emission, root, name, Backend.C_MODULE, batch=batch,
        buffer_order=buffer_order, buffer_dtypes=buffer_dtypes,
        buffer_shapes=buffer_shapes, buffer_order_cell=buffer_order_cell,
        unit_cells=(wrapper_header_unit, *formal_units), stage=EMISSION_C,
    )
    release_cell = None
    if owned_sequence_ports:
        release_cell = post_artifact_part(
            emission, name, Backend.C_MODULE, ArtifactPart.OWNED_RESULT_RELEASE,
            data="\n".join(release_lines),
            location=(release_entry_name, output_heap_sequences),
            sources=(*release_units, *(ports.public_cell for ports in owned_sequence_ports)),
            stage=EMISSION_C,
        )
    from .runtime_abi import public_buffer_contract, runtime_abi_description

    public_ranks, public_roles = public_buffer_contract(
        buffer_order, root.args, native_outputs[function_name],
        _declared_span_rank,
    )
    native_written_members = {
        value_id for item in sequence_capacity_relations
        for value_id in (item.output_length_id, item.output_capacity_id)
    } | {
        value_id for ports in sequence_input_ports
        for value_id in (ports.length_id, ports.capacity_id)
    } | owned_port_ids
    public_roles = tuple(
        "inout" if value_id in native_written_members else role
        for value_id, role in zip(buffer_order, public_roles, strict=True)
    )
    if sequence_capacity_relations or tensor_capacity_relations or owned_sequence_ports:
        description = runtime_abi_description(
            entry=name, backend="c", extent_type="int64_t",
            buffer_order=buffer_order, buffer_dtypes=buffer_dtypes,
            buffer_shapes=buffer_shapes, buffer_ranks=public_ranks,
            buffer_roles=public_roles, extent_order=extent_order,
            output_extent_sources=output_extent_sources,
            output_capacity_sources=output_capacity_sources,
            output_length_sources=output_length_sources,
            output_shape_sources=output_shape_sources,
            output_heap_sequences=output_heap_sequences,
            release_entry=release_entry_name,
        )
        post_artifact_part(
            emission, name, Backend.C_MODULE, ArtifactPart.RUNTIME_ABI,
            data=repr(description), location=(description,),
            sources=(buffer_order_cell, api_contract_cell,
                     *((release_cell,) if release_cell is not None else ()), *(
                cell for item in sequence_capacity_relations
                for cell in (item.bound_cell, item.output_descriptor_cell,
                             item.input_descriptor_cell)
            ), *(
                cell for ports in owned_sequence_ports
                for cell in (ports.public_cell, ports.source_cell, ports.descriptor_cell,
                             ports.owner_cell, ports.return_slot_cell)
            ), *(
                cell for item in tensor_capacity_relations
                for cell in (item.bound_cell, item.metadata_binding_cell,
                             *(value_cell(emission, root, value_id) for value_id in (
                                 item.output_data_id, item.input_data_id,
                                 item.output_shape_id, item.output_count_id)))
            )), stage=EMISSION_C,
        )
    return CModuleArtifact(
        private_root_formals=tuple(
            int(formal.id) for formal in root.args
            if int(formal.id) in owned_storage_names
            and int(formal.id) not in buffer_order
        ),
        external_slots=external_slot_rows(module, slot_functions),
        linked_llvm=tuple(linked_llvm),
        linked_libraries=tuple(linked_libraries),
        linked_objects=tuple(dict.fromkeys(linked_objects)),
        needs_validation_runtime=needs_validation_runtime,
        name=name,
        source=source,
        buffer_order=tuple(buffer_order),
        buffer_dtypes=tuple(buffer_dtypes),
        shortfalls=tuple(shortfalls),
        buffer_shapes=tuple(buffer_shapes),
        extent_order=tuple(extent_order),
        output_extent_sources=tuple(output_extent_sources),
        output_capacity_sources=output_capacity_sources,
        output_length_sources=output_length_sources,
        output_shape_sources=output_shape_sources,
        output_heap_sequences=output_heap_sequences,
        release_entry_name=release_entry_name,
        buffer_ranks=public_ranks,
        buffer_roles=public_roles,
        precision_sections=precision_present,
        pool_required=bool(pooled_regions) or effect_guard_used[0],
        thread_runtime_required=thread_runtime_required,
        pooled_regions=tuple(pooled_regions),
        gl_lanes=tuple(gl_dispatched_lanes),
        emission=(
            None if emission is None
            else ArtifactEmission(
                emission, Backend.C_MODULE, module_text, buffer_order_cell,
                api_contract=api_contract_cell,
                # A linked LLVM piece's text derives from its build book's
                # MODULE_TEXT row (``linked_piece_text_sources``), as the
                # LLVM lane's PIECE_FILE does; a C-shell section's from its
                # section receipt.
                piece_sources={
                    **{
                        str(record["symbol"]): _linked_piece_text_sources(
                            emission, str(record["symbol"]),
                            str(record["llvm_ir"]), *_piece_owner_book(function),
                        )
                        for function in module.functions.values()
                        for record in (function.metadata.get("llvm_piece") or {},)
                        if record.get("symbol") and record.get("llvm_ir")
                        and function.metadata.get("accepted_ssa_component")
                    },
                    **{str(section.piece['symbol']): (section.receipt,)
                       for section in (native_sections or {}).values()},
                },
            )
        ),
    )


_C_COMPARISONS = {
    "Lt": "<", "Le": "<=", "Gt": ">", "Ge": ">=", "Eq": "==", "Ne": "!=",
}

_C_UNSIGNED_COMPARISONS = {
    "ULt": "<", "ULe": "<=", "UGt": ">", "UGe": ">=",
}


def _c_symbol(name: str) -> str:
    # The "impl_" prefix keeps every internal static distinct from the
    # exported entry, whose spelling the harness owns.
    return "impl_" + "".join(
        ch if ch.isalnum() or ch == "_" else "_" for ch in str(name)
    )


def _c_label(name: str) -> str:
    return "L_" + _c_symbol(name)


def emit_ssa_to_c(
    module: IRModule,
    function_name: str,
    *,
    entry_name: str | None = None,
    watch: Sequence[int] = (),
    trace: bool = False,
    trace_full_values: bool = False,
) -> CModuleArtifact:
    """Canonical C backend entry: preserve the complete repository module.

    ``emit_ssa_function_to_c`` remains as the legacy scalar ABI adapter for
    existing callers that explicitly need ``double* in/out``. New compiler
    products must use this module-preserving route.
    """

    return emit_ssa_module_to_c(
        module, function_name, entry_name=entry_name, watch=watch,
        trace=trace, trace_full_values=trace_full_values,
    )


__all__ = [
    "CEmissionShortfall",
    "CFunctionArtifact",
    "CModuleArtifact",
    "CModuleExecution",
    "emit_ssa_to_c",
    "emit_ssa_function_to_c",
    "emit_ssa_module_to_c",
    "supported_scalar_operations",
    "supported_tensor_operations",
]
