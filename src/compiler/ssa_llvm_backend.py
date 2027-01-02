"""Deterministic likeness between Turing SSA operations and LLVM SSA.

The LLVM sibling of :mod:`ssa_fortran_backend`'s operation tables, and
nothing more: one table entry per SSA operation, giving the exact LLVM
spelling that operation reduces to. ``{0}`` and ``{1}`` are the operand
registers, ``{out}`` the result register. Anything absent is reported as an
unsupported operation by consumers rather than guessed at -- the same
contract every other backend table in this repository carries.

Scalar operations are pure LLVM instructions. Tensor operations name the
authored C-kernel LLVM definitions (``c_backend_llvm_ssa.TRANSLATIONS``);
their likeness is the kernel symbol, and their calling convention is the
authored signature -- both already catalogued there. This module does not
re-state kernel bodies or signatures; it states which symbol each SSA tensor
operation is deterministically alike to.
"""

from __future__ import annotations


# --- scalar likeness: SSA opcode -> LLVM instruction template ---------------
# Floating (double) domain first; the integer columns join as the type
# vocabulary fills out, exactly as everywhere else in the matrix.
_BINARY: dict[str, str] = {
    "Add": "{out} = fadd double {0}, {1}",
    "Sub": "{out} = fsub double {0}, {1}",
    "Mul": "{out} = fmul double {0}, {1}",
    "Div": "{out} = fdiv double {0}, {1}",
    # The intrinsic, deliberately NOT the `contract` flag on a separate
    # fmul/fadd. A flag PERMITS fusion, so whether it happens depends on the
    # named target and the optimizer; `@llvm.fma.f64` is the operation
    # itself and rounds once wherever it lands. `Fma` is absent from
    # _CONTRACT_ELIGIBLE for the same reason -- it is already fused, and
    # there is nothing left to license.
    "Fma": (
        "{out} = call double @llvm.fma.f64"
        "(double {0}, double {1}, double {2})"
    ),
    # Python's % is FLOORED for floats too; frem alone is C sign semantics.
    "Mod": (
        "{out}.rem = frem double {0}, {1}\n"
        "{out}.mix = fmul double {out}.rem, {1}\n"
        "{out}.opposed = fcmp olt double {out}.mix, 0.0\n"
        "{out}.adjust = select i1 {out}.opposed, double {1}, double 0.0\n"
        "{out} = fadd double {out}.rem, {out}.adjust"
    ),
    "Pow": "{out} = call double @llvm.pow.f64(double {0}, double {1})",
    "Atan2": "{out} = call double @atan2(double {0}, double {1})",
    # ``math.copysign``: exact, the IEEE sign-bit operation (-0.0 keeps
    # its sign), so the intrinsic is the operation itself.
    "Copysign": "{out} = call double @llvm.copysign.f64(double {0}, double {1})",
    "FloorDiv": (
        "{out}.q = fdiv double {0}, {1}\n"
        "{out} = call double @llvm.floor.f64(double {out}.q)"
    ),
    "Eq": "{out} = fcmp oeq double {0}, {1}",
    # Python: a NaN is unequal to everything, itself included (unordered).
    "Ne": "{out} = fcmp une double {0}, {1}",
    "Lt": "{out} = fcmp olt double {0}, {1}",
    "Le": "{out} = fcmp ole double {0}, {1}",
    "Gt": "{out} = fcmp ogt double {0}, {1}",
    "Ge": "{out} = fcmp oge double {0}, {1}",
    # Unsigned bit-sequence comparisons (the Fortran table's blt/ble): the
    # operands are integer-typed values, compared as unsigned.
    "ULt": "{out} = icmp ult i64 {0}, {1}",
    "ULe": "{out} = icmp ule i64 {0}, {1}",
    "And": "{out} = and i1 {0}, {1}",
    "Or": "{out} = or i1 {0}, {1}",
    "Xor": "{out} = xor i1 {0}, {1}",
    "LAnd": "{out} = and i1 {0}, {1}",
    "LOr": "{out} = or i1 {0}, {1}",
    "BitAnd": "{out} = and i64 {0}, {1}",
    "BitOr": "{out} = or i64 {0}, {1}",
    "BitXor": "{out} = xor i64 {0}, {1}",
    "Shl": "{out} = shl i64 {0}, {1}",
    "Shr": "{out} = lshr i64 {0}, {1}",
    "Min": "{out} = call double @llvm.minnum.f64(double {0}, double {1})",
    "Max": "{out} = call double @llvm.maxnum.f64(double {0}, double {1})",
}

_UNARY: dict[str, str] = {
    "Neg": "{out} = fneg double {0}",
    "Abs": "{out} = call double @llvm.fabs.f64(double {0})",
    "Sqrt": "{out} = call double @llvm.sqrt.f64(double {0})",
    "Exp": "{out} = call double @llvm.exp.f64(double {0})",
    "Log": "{out} = call double @llvm.log.f64(double {0})",
    "Sin": "{out} = call double @llvm.sin.f64(double {0})",
    "Cos": "{out} = call double @llvm.cos.f64(double {0})",
    # No LLVM intrinsic exists for tanh; it is the same libm call the C
    # backend makes, declared from this template like the intrinsics are.
    "Tanh": "{out} = call double @tanh(double {0})",
    # The same for the rest of ``math``'s scalar functions: a ``compute``
    # contract
    # (``transcendentals: backend_intrinsic``) spells them as the libm calls
    # the C backend makes; ``atan``/``asin`` were refused here ("operation
    # has no repository LLVM emission").  Under ``signal_cores`` none of
    # these reaches the backend (``lower_transcendentals_to_signal_cores``).
    "Tan": "{out} = call double @tan(double {0})",
    "Asin": "{out} = call double @asin(double {0})",
    "Acos": "{out} = call double @acos(double {0})",
    "Atan": "{out} = call double @atan(double {0})",
    "Sinh": "{out} = call double @sinh(double {0})",
    "Cosh": "{out} = call double @cosh(double {0})",
    "Floor": "{out} = call double @llvm.floor.f64(double {0})",
    "Ceil": "{out} = call double @llvm.ceil.f64(double {0})",
    "Trunc": "{out} = call double @llvm.trunc.f64(double {0})",
    "Round": "{out} = call double @llvm.roundeven.f64(double {0})",
    "IsFinite": (
        "{out}.abs = call double @llvm.fabs.f64(double {0})\n"
        "{out} = fcmp one double {out}.abs, 0x7FF0000000000000"
    ),
    "IsNaN": "{out} = fcmp uno double {0}, {0}",
    "IsInf": (
        "{out}.abs = call double @llvm.fabs.f64(double {0})\n"
        "{out} = fcmp oeq double {out}.abs, 0x7FF0000000000000"
    ),
    "Not": "{out} = xor i1 {0}, true",
    "LNot": "{out} = xor i1 {0}, true",
    "Invert": "{out} = xor i64 {0}, -1",
    # Python's ``int.bit_length``: an integer opcode like ``Invert``, spelled
    # through ``turing_bit_length`` -- the LLVM text of the C backend's own
    # helper (c695, c696; lane G).  Its integer domain is spelled by
    # ``integer_scalar_lines``.
    "BitLength": "{out} = call i64 @turing_bit_length(i64 {0})",
    "SIToFP": "{out} = sitofp i32 {0} to double",
    "FPToSI": "{out} = fptosi double {0} to i32",
    "SiToFp": "{out} = sitofp i32 {0} to double",
    "UiToFp": "{out} = uitofp i32 {0} to double",
    "FpToSi": "{out} = fptosi double {0} to i32",
    "FpToUi": "{out} = fptoui double {0} to i32",
    "SExt": "{out} = sext i32 {0} to i64",
    "ZExt": "{out} = zext i32 {0} to i64",
}

# --- fused elementwise lanes -------------------------------------------------
# A batched law lowers to hundreds of repository calls (binary_double,
# binary_scalar_double, unary_double), each one full pass over the batch
# through a per-element switch on an opcode that is a CONSTANT at the call
# site, with a heap buffer for every intermediate.  That is numpy's execution
# structure restated in C, and it measured slower than numpy.  A run of such
# calls over one element count is instead emitted as ONE loop: each element's
# chain is computed in registers with the scalar spelling below, and only the
# values something outside the run reads are ever stored.  The spellings are
# the C ones from ctensor_ops.c, operation by operation (maximum is the
# ``a > b ? a : b`` conditional, not maxnum; mod is ``a - floor(a/b)*b``), so
# the fused lane is bit-identical to the kernel it replaces.  Opcodes without
# a spelling here end a run and keep the kernel call.
_FUSED_BINARY: dict[str, str] = {
    "ADD": "{out} = fadd double {0}, {1}",
    "SUB": "{out} = fsub double {0}, {1}",
    "MUL": "{out} = fmul double {0}, {1}",
    "DIV": "{out} = fdiv double {0}, {1}",
    "POW": "{out} = call double @llvm.pow.f64(double {0}, double {1})",
    "MOD": (
        "{out}.q = fdiv double {0}, {1}\n"
        "{out}.f = call double @llvm.floor.f64(double {out}.q)\n"
        "{out}.m = fmul double {out}.f, {1}\n"
        "{out} = fsub double {0}, {out}.m"
    ),
    "FLOORDIV": (
        "{out}.q = fdiv double {0}, {1}\n"
        "{out} = call double @llvm.floor.f64(double {out}.q)"
    ),
    "LT": "{out}.c = fcmp olt double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "LE": "{out}.c = fcmp ole double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "GT": "{out}.c = fcmp ogt double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "GE": "{out}.c = fcmp oge double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "EQ": "{out}.c = fcmp oeq double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "NE": "{out}.c = fcmp une double {0}, {1}\n{out} = uitofp i1 {out}.c to double",
    "MAXIMUM": (
        "{out}.c = fcmp ogt double {0}, {1}\n"
        "{out} = select i1 {out}.c, double {0}, double {1}"
    ),
    "MINIMUM": (
        "{out}.c = fcmp olt double {0}, {1}\n"
        "{out} = select i1 {out}.c, double {0}, double {1}"
    ),
    "LOGICAL_AND": (
        "{out}.a = fcmp une double {0}, 0.0\n"
        "{out}.b = fcmp une double {1}, 0.0\n"
        "{out}.c = and i1 {out}.a, {out}.b\n"
        "{out} = uitofp i1 {out}.c to double"
    ),
    "ATAN2": "{out} = call double @atan2(double {0}, double {1})",
    "COPYSIGN": "{out} = call double @llvm.copysign.f64(double {0}, double {1})",
    "LOGICAL_OR": (
        "{out}.a = fcmp une double {0}, 0.0\n"
        "{out}.b = fcmp une double {1}, 0.0\n"
        "{out}.c = or i1 {out}.a, {out}.b\n"
        "{out} = uitofp i1 {out}.c to double"
    ),
}

_FUSED_UNARY: dict[str, str] = {
    "SQRT": "{out} = call double @llvm.sqrt.f64(double {0})",
    "EXP": "{out} = call double @llvm.exp.f64(double {0})",
    "LOG": "{out} = call double @llvm.log.f64(double {0})",
    "NEG": "{out} = fneg double {0}",
    "ABS": "{out} = call double @llvm.fabs.f64(double {0})",
    "ROUND": "{out} = call double @llvm.roundeven.f64(double {0})",
    "TRUNC": "{out} = call double @llvm.trunc.f64(double {0})",
    "FLOOR": "{out} = call double @llvm.floor.f64(double {0})",
    "CEIL": "{out} = call double @llvm.ceil.f64(double {0})",
    "TANH": "{out} = call double @tanh(double {0})",
    "SIN": "{out} = call double @llvm.sin.f64(double {0})",
    "COS": "{out} = call double @llvm.cos.f64(double {0})",
    "LOGICAL_NOT": (
        "{out}.c = fcmp oeq double {0}, 0.0\n"
        "{out} = uitofp i1 {out}.c to double"
    ),
}


def _settled_dtype(dtype, value_id, record):
    """Return a dtype the pipeline settled, or refuse by name."""

    if dtype is None or str(dtype) == "":
        raise ValueError(
            f"backend: value {value_id} has no settled dtype; missing "
            f"record: {record}"
        )
    return dtype


def _fused_opcode_name(opcode: int) -> str | None:
    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        C_TENSOR_OPCODE_ORDER,
    )

    try:
        return str(C_TENSOR_OPCODE_ORDER[int(opcode)])
    except (IndexError, ValueError, TypeError):
        return None


from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    F32_KERNELS as _F32_REPOSITORY_KERNELS,
    float32_llvm_spelling as _float32_llvm_spelling,
)


def _fusable_elementwise(
    instruction: _Any,
    constants: dict[int, str],
) -> tuple[str, str, list[_Any], list[_Any], int, bool] | None:
    """Describe one repository elementwise call as a fusable lane step.

    Returns ``(kind, spelling, array_operands, scalar_operands, count,
    reverse)`` or ``None`` when the call is not a constant-opcode elementwise
    step over a single floating format with a scalar spelling.  ``kind`` is "binary",
    "scalar" or "unary".  Array operands carry ``count`` elements; scalar
    operands are single cells read once before the loop.
    """

    callee = instruction.attributes.get("callee")
    result = instruction.res
    if result is None:
        return None
    lane_type = _value_llvm_type(result)
    kernels = {"binary_double", "binary_scalar_double", "unary_double"}
    if lane_type == "float":
        callee = next(
            (wide for wide in kernels if _F32_REPOSITORY_KERNELS[wide] == callee),
            None,
        )
    elif lane_type != "double":
        return None
    if callee not in kernels:
        return None

    def lane_spelling(spelling: str) -> str:
        return _float32_llvm_spelling(spelling) if lane_type == "float" else spelling
    output_argument = instruction.attributes.get("ssa_output_argument")
    arguments = list(instruction.args)
    if output_argument is not None:
        position = int(output_argument)
        if position >= len(arguments) or int(arguments[position].id) != int(result.id):
            return None
        del arguments[position]
    else:
        return None

    def constant(value: _Any) -> int | None:
        text = constants.get(int(value.id))
        if text is None:
            return None
        try:
            return int(float(text))
        except ValueError:
            return None

    count = _value_element_count(result)
    if callee == "unary_double":
        if len(arguments) != 3:
            return None
        source, count_value, opcode_value = arguments
        if constant(count_value) != count:
            return None
        opcode_name = _fused_opcode_name(constant(opcode_value))
        spelling = _FUSED_UNARY.get(opcode_name or "")
        if spelling is None or _value_llvm_type(source) != lane_type:
            return None
        if _value_element_count(source) != count:
            return None
        return "unary", lane_spelling(spelling), [source], [], count, False
    if callee == "binary_double":
        if len(arguments) != 4:
            return None
        left, right, count_value, opcode_value = arguments
        if constant(count_value) != count:
            return None
        opcode_name = _fused_opcode_name(constant(opcode_value))
        spelling = _FUSED_BINARY.get(opcode_name or "")
        if spelling is None:
            return None
        if _value_llvm_type(left) != lane_type or _value_llvm_type(right) != lane_type:
            return None
        if _value_element_count(left) != count or _value_element_count(right) != count:
            return None
        return "binary", lane_spelling(spelling), [left, right], [], count, False
    if len(arguments) != 5:
        return None
    source, scalar, count_value, opcode_value, reverse_value = arguments
    if constant(count_value) != count:
        return None
    opcode_name = _fused_opcode_name(constant(opcode_value))
    spelling = _FUSED_BINARY.get(opcode_name or "")
    reverse = constant(reverse_value)
    if spelling is None or reverse is None:
        return None
    if _value_llvm_type(source) != lane_type or _value_llvm_type(scalar) != lane_type:
        return None
    if _value_element_count(source) != count or _value_element_count(scalar) != 1:
        return None
    return "scalar", lane_spelling(spelling), [source], [scalar], count, bool(reverse)


def _intrinsic_declarations_from_templates(
    *tables: dict[str, str],
) -> dict[str, str]:
    """Derive `declare` lines for the callees the tables actually call.

    A target intrinsic belongs to the LLVM language itself, not to the
    repository's authored kernels, so it has no extractable definition. Its
    signature is nevertheless already stated exactly by the authored call
    template above, so the declaration is read back from that same text rather
    than restated as a second, drift-prone signature table.  The same holds
    for a libm function such as ``tanh`` that LLVM has no intrinsic for.
    """

    declarations: dict[str, str] = {}
    call = _re.compile(
        r"call\s+(?P<ret>[\w.]+)\s+@(?P<symbol>[A-Za-z_][\w.]*)\((?P<args>[^)]*)\)"
    )
    for table in tables:
        for template in table.values():
            for match in call.finditer(template):
                symbol = match.group("symbol")
                operands = []
                for operand in match.group("args").split(","):
                    operand = operand.strip()
                    if not operand:
                        continue
                    # "double {0}" / "double {out}.q" -> the declared type only.
                    operands.append(operand.split()[0])
                declarations[symbol] = (
                    f"declare {match.group('ret')} @{symbol}"
                    f"({', '.join(operands)})"
                )
    return declarations


# --- tensor likeness: SSA tensor operation -> authored kernel symbol --------
# The symbol is the deterministic likeness; body and signature live with the
# authored kernels in c_backend_llvm_ssa and are not restated here.
_TENSOR: dict[str, str] = {
    "add": "binary_double",
    "sub": "binary_double",
    "mul": "binary_double",
    "truediv": "binary_double",
    "pow": "binary_double",
    "mod": "binary_double",
    "floordiv": "binary_double",
    "eq": "binary_double",
    "ne": "binary_double",
    "lt": "binary_double",
    "le": "binary_double",
    "gt": "binary_double",
    "ge": "binary_double",
    "maximum": "binary_double",
    "minimum": "binary_double",
    "logical_and": "binary_double",
    "logical_or": "binary_double",
    "atan2": "binary_double",
    "copysign": "binary_double",
    "add_scalar": "binary_scalar_double",
    "abs": "unary_double",
    "neg": "unary_double",
    "sqrt": "unary_double",
    "exp": "unary_double",
    "log": "unary_double",
    "floor": "unary_double",
    "ceil": "unary_double",
    "round": "unary_double",
    "trunc": "unary_double",
    "isfinite": "unary_double",
    "isnan": "unary_double",
    "isinf": "unary_double",
    "logical_not": "unary_double",
    "tanh": "unary_double",
    "sigmoid": "unary_double",
    "sin": "unary_double",
    "cos": "unary_double",
    "tan": "unary_double",
    "asin": "unary_double",
    "acos": "unary_double",
    "atan": "unary_double",
    "sinh": "unary_double",
    "cosh": "unary_double",
    "asinh": "unary_double",
    "acosh": "unary_double",
    "atanh": "unary_double",
    "sign": "sign_double",
    "matmul": "matmul_double",
    "unfold2d": "unfold2d_double",
    "fold2d": "fold2d_double",
    "transpose": "transpose_double",
    "swapaxes": "transpose_double",
    "permute": "transpose_double",
    "sum": "sum_double",
    "mean": "sum_double",          # flat mean = sum likeness + scalar Div
    "sum_dim": "reduce_dim_double",
    "prod": "reduce_dim_double",
    "min": "reduce_dim_double",
    "max": "reduce_dim_double",
    "any": "reduce_dim_double",
    "all": "reduce_dim_double",
    "cumsum": "cumsum_dim_double",
    "where": "where_double",
    "broadcast": "broadcast_double",
    "broadcast_to": "broadcast_double",
    "expand": "broadcast_double",
    "gather": "index_select_double",
    "scatter": "index_assign_double",
    "pad": "pad_double_nd",
    "stack": "stack_double",
    "cat": "cat_double",
    "concat": "cat_double",
    "concatenate": "cat_double",
    "fill": "fill_double",
    "zeros": "fill_double",
    "zeros_like": "fill_double",
    "empty": "fill_double",
    "ones": "fill_double",
    "ones_like": "fill_double",
    "full": "fill_double",
    "full_like": "fill_double",
    # Value-precision casts; reference is the numpy backend's ``_cast_`` map.
    # ``double`` is float64 values -- a copying identity under the double
    # working type, never the narrowing kernel.
    "float": "cast_double_to_float_values",
    "double": "cast_double_to_double_values",
    "bool": "cast_double_to_bool_values",
    "long": "cast_double_to_int_values",
    "int": "cast_double_to_int_values",
    "arange": "create_arange",
    "extent": "extent",            # runtime metadata read; each target's own
}

# --- shape-only operations: no runtime existence, alias in every target -----
_SHAPE_ONLY = frozenset({
    "reshape", "view", "flatten", "unsqueeze", "squeeze", "contiguous",
})


def supported_scalar_operations() -> frozenset[str]:
    return frozenset(_BINARY) | frozenset(_UNARY)


def supported_tensor_operations() -> frozenset[str]:
    from .ssa_numeric_operators import TENSOR_SSA_OPERATORS

    scalar = supported_scalar_operations()
    direct = {
        row.name
        for row in TENSOR_SSA_OPERATORS
        if row.is_direct and row.handler.value in scalar
    }
    # Const is a first-class repository instruction handled by the emitter,
    # not a scalar likeness-table entry.  tensor_from_list is its canonical
    # tensor spelling.
    direct.add("tensor_from_list")
    return frozenset(_TENSOR) | _SHAPE_ONLY | frozenset(direct)


# Multiply-add contraction is opt-in and OFF by default: an fma rounds once
# where fmul+fadd round twice, so contracted results differ bitwise from every
# other backend's and from the reference evaluator's. `contract` alone only
# PERMITS fusion; the emitted module names no target, so the toolchain also
# needs `-march=native` (added under the same switch at the zig cc invocation)
# before the host's FMA units are reachable. Audit 2026-08-19: every float op
# in the emitted kernel reads its operands from memory slots (`%load.*`), so
# there are no textual producer->consumer chains to fuse at emission time --
# contraction is decided entirely inside LLVM after mem2reg, which is why the
# switch is a flag on the instruction and not a rewrite of the SSA.
_CONTRACT_ELIGIBLE = frozenset({"Add", "Sub", "Mul"})


def _fma_contract_enabled() -> bool:
    from .work_contract import active_contract

    return active_contract().contract_multiply_add


_HOST_TARGET_LINES: tuple[str, ...] | None = None


def _host_target_lines() -> tuple[str, ...]:
    """``target datalayout`` + ``target triple`` for the host, asked of the
    toolchain itself.

    Emitted modules previously named no target at all, so LLVM optimized
    with a generic cost model -- vector widths, alignments and addressing
    costs all guessed. The lines are read from what the SAME bundled
    clang produces for a trivial C file (dynamic reference, no
    hand-mirrored platform strings), probed once per process and cached.
    An unavailable toolchain degrades to the previous behavior: no target
    lines, generic model.
    """

    global _HOST_TARGET_LINES
    if _HOST_TARGET_LINES is not None:
        return _HOST_TARGET_LINES
    import subprocess as _probe_subprocess
    import sys as _probe_sys
    import tempfile as _probe_tempfile
    from pathlib import Path as _ProbePath

    lines: tuple[str, ...] = ()
    try:
        with _probe_tempfile.TemporaryDirectory() as scratch:
            probe_source = _ProbePath(scratch) / "probe.c"
            probe_source.write_text("int turing_target_probe;\n")
            probe_output = _ProbePath(scratch) / "probe.ll"
            completed = _probe_subprocess.run(
                [_probe_sys.executable, "-m", "ziglang", "cc",
                 "-S", "-emit-llvm",
                 "-o", str(probe_output), str(probe_source)],
                capture_output=True, text=True, timeout=180, check=False,
            )
            if completed.returncode == 0 and probe_output.is_file():
                lines = tuple(
                    line
                    for line in probe_output.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line.startswith("target datalayout")
                    or line.startswith("target triple")
                )
    except Exception:
        lines = ()
    _HOST_TARGET_LINES = lines
    return lines


def _target_declaration(module: _IRModule, symbol: str, declaration: str) -> str:
    """A ``declare`` line as the module's build target spells it.

    Native targets keep the declaration exactly.  A wasm32 target has no
    libm, so each libm callee of ``ssa_wasm_backend._MATH_IMPORTS`` (the one
    table the module lane imports and the page's ``TURING_MATH_IMPORTS``
    supplies) is declared as an import from the host ``math`` module.
    """

    from .native_code_retention import build_target_from_metadata

    target = build_target_from_metadata(module.metadata)
    if target is None or target.architecture != "wasm32":
        return declaration
    if symbol == "turing_validation_error":
        # The scalar Wasm emitter already publishes this runtime import.
        # Whole-source LLVM products need the same fault channel, including
        # checked integer arithmetic used by native traversal loops.
        return (f'{declaration} "wasm-import-module"="turing" '
                f'"wasm-import-name"="{symbol}"')
    from .ssa_wasm_backend import _MATH_IMPORTS

    if symbol not in _MATH_IMPORTS:
        return declaration
    return (f'{declaration} "wasm-import-module"="math" '
            f'"wasm-import-name"="{symbol}"')


def _module_target_lines(module: _IRModule) -> tuple[str, ...]:
    """LLVM header owned by the module's verified build-target receipt."""

    from .native_code_retention import build_target_from_metadata

    target = build_target_from_metadata(module.metadata)
    if target is None:
        return _host_target_lines()
    if target.llvm_triple is None:
        return ()
    # LLVM derives the target data layout from the named triple.  Do not copy
    # a host layout into a cross-target module or maintain a second layout
    # table beside the toolchain.
    return (f'target triple = "{target.llvm_triple}"',)


import re as _noalias_re

_FORMAL_ACTUAL = _noalias_re.compile(r"^%(arg|out)\.(\d+)$")
_WRAPPER_STORAGE = _noalias_re.compile(r"^%(public|root\.frame)\.\d+$")
_DEFINE_LINE = _noalias_re.compile(
    r"^define (?P<linkage>internal )?void "
    r"@(?P<symbol>[\w$.]+)\((?P<params>[^)]*)\)"
)


def _annotate_noalias(
    emitted_functions: list[str],
    internal_call_records: list[tuple[str | None, str, tuple[str, ...]]],
) -> list[str]:
    """Add ``noalias`` to parameter positions proven distinct BY STORAGE.

    The authority is the EMITTED POINTER STRING at every internal call
    site, never the SSA value id: aliased IO through the pointer ABI is a
    design feature here (a carried value's initial and updated ids share
    one buffer across a call boundary), so distinct ids do not imply
    distinct storage -- an id-based version of this pass miscompiled a
    five-element accumulation to its last element. Strings are judged
    conservatively, whitelist only:

    * the wrapper's actuals (``%public.N`` per public value id,
      ``%root.frame.N`` allocas) are terminal storage -- distinct names
      are distinct allocations, so a position is safe there when its
      string is unique in the call. Externally, authored array parameters
      follow the BLAS restrict convention (a caller may alias two
      READ-ONLY arrays; in-place input/output overlap arrives as the same
      ``%public.N`` on both positions and is caught by the dup check);
    * a caller's own formal (``%arg.K`` / ``%out.K``) inherits that
      caller position's verdict, to a fixed point over the call graph;
    * anything else -- derived addresses, aggregate tables, locals whose
      provenance this pass has not proven -- disqualifies its position.

    A position must be safe at EVERY call site to earn the attribute; a
    function nobody calls (dead but emitted) earns nothing.
    """

    position_count: dict[str, int] = {}
    sites: dict[str, list[tuple[str | None, tuple[str, ...]]]] = {}
    for caller, callee, actuals in internal_call_records:
        sites.setdefault(callee, []).append((caller, actuals))
        count = position_count.get(callee)
        if count is None or len(actuals) < count:
            position_count[callee] = len(actuals)

    safe: dict[str, set[int]] = {
        symbol: set(range(count))
        for symbol, count in position_count.items()
    }
    changed = True
    while changed:
        changed = False
        for symbol, call_sites in sites.items():
            for caller, actuals in call_sites:
                for position in tuple(safe[symbol]):
                    if position >= len(actuals):
                        safe[symbol].discard(position)
                        changed = True
                        continue
                    actual = actuals[position]
                    if actuals.count(actual) > 1:
                        safe[symbol].discard(position)
                        changed = True
                        continue
                    if _FORMAL_ACTUAL.match(actual) is not None:
                        # A caller formal: verdict inherited in the second
                        # fixed point below, once direct disqualifiers are
                        # settled everywhere.
                        continue
                    if caller is None and _WRAPPER_STORAGE.match(actual):
                        continue
                    safe[symbol].discard(position)
                    changed = True

    # Second fixed point for formal inheritance, now that direct
    # disqualifiers are settled: a caller formal's flat position is its
    # index among (args..., outs...), which is exactly how the actual
    # strings %arg.K / %out.K were numbered at emission -- but %out.K's
    # flat position needs the caller's arg count, recovered from its own
    # define line.
    argument_counts: dict[str, int] = {}
    for text in emitted_functions:
        match = _DEFINE_LINE.match(text.splitlines()[0])
        if match is None:
            continue
        params = match.group("params").split(", ") if match.group("params") else []
        argument_counts[match.group("symbol")] = sum(
            1 for parameter in params if "%arg." in parameter
        )
    changed = True
    while changed:
        changed = False
        for symbol, call_sites in sites.items():
            for caller, actuals in call_sites:
                if caller is None:
                    continue
                for position in tuple(safe[symbol]):
                    if position >= len(actuals):
                        continue
                    formal = _FORMAL_ACTUAL.match(actuals[position])
                    if formal is None:
                        continue
                    flat = int(formal.group(2)) + (
                        argument_counts.get(caller, 0)
                        if formal.group(1) == "out" else 0
                    )
                    if flat not in safe.get(caller, set()):
                        safe[symbol].discard(position)
                        changed = True

    annotated: list[str] = []
    for text in emitted_functions:
        lines = text.splitlines()
        match = _DEFINE_LINE.match(lines[0])
        if match is None or match.group("symbol") not in safe:
            annotated.append(text)
            continue
        symbol = match.group("symbol")
        parameters = (
            match.group("params").split(", ")
            if match.group("params") else []
        )
        rewritten = []
        for position, parameter in enumerate(parameters):
            if (
                position in safe[symbol]
                and parameter.startswith("ptr %")
                and "%extents" not in parameter
            ):
                parameter = parameter.replace("ptr %", "ptr noalias %", 1)
            rewritten.append(parameter)
        lines[0] = (
            f"define {match.group('linkage') or ''}void "
            f"@{symbol}({', '.join(rewritten)})"
            + lines[0][match.end():]
        )
        annotated.append("\n".join(lines))
    return annotated


#: The same tables keyed by casefolded name, for operations whose emitted
#: spelling differs in case from the canonical one.
_BINARY_FOLDED: dict[str, str] = {
    key.casefold(): value for key, value in _BINARY.items()
}
_UNARY_FOLDED: dict[str, str] = {
    key.casefold(): value for key, value in _UNARY.items()
}


def _max_template(rule: str, greatest: bool) -> str:
    """``Max``/``Min`` under a stamped ``max_semantics`` rule.

    ``llvm.maxnum`` drops a NaN on either side, which neither Python's
    builtin nor numpy does (see ``max_semantics``).  ``{0}`` is the running
    value, ``{1}`` the next one.
    """

    better = "ogt" if greatest else "olt"
    if rule == PYTHON:
        return (
            f"{{out}}.wins = fcmp {better} double {{1}}, {{0}}\n"
            "{out} = select i1 {out}.wins, double {1}, double {0}"
        )
    return (
        "{out}.nan0 = fcmp uno double {0}, {0}\n"
        "{out}.nan1 = fcmp uno double {1}, {1}\n"
        f"{{out}}.keeps = fcmp {better} double {{0}}, {{1}}\n"
        "{out}.pick = select i1 {out}.keeps, double {0}, double {1}\n"
        "{out}.next = select i1 {out}.nan1, double {1}, double {out}.pick\n"
        "{out} = select i1 {out}.nan0, double {0}, double {out}.next"
    )


def scalar_likeness(
    operation: str, *, precision_section: bool = False,
    max_rule: str | None = None,
) -> str | None:
    """The LLVM spelling of one scalar operation.

    ``precision_section`` withholds the ``contract`` flag no matter what the
    work contract licenses. This is the precision SECTION surviving into
    emission, and it has to: the operator that identified the arithmetic --
    ``precision_mul`` and its siblings -- is expanded away before a backend
    sees anything, so what arrives here is plain Add/Sub/Mul that looks
    exactly like everyone else's.

    Contraction there is not an optimisation, it is a wrong answer. An
    error-free transformation requires its primal to be the correctly
    rounded result of exactly its two operands; fuse it with whatever
    produced one of them and the residual is computed against a value the
    primal no longer represents. The flag was already per-instruction, so
    honouring the section costs one condition.
    """

    # Looked up by the SPELLING THE SSA EMITS, which is not the spelling
    # these tables are keyed by: the reducer plants ``floor`` where the
    # table says ``Floor``, and an exact match therefore reports a
    # capability that is present as missing. That is the same failure the
    # C lane's casefolded tables were built to end -- "a capability that
    # exists but is spelled differently is indistinguishable from a
    # missing one" -- and it kept range reduction, and with it every
    # full-domain transcendental, from compiling at all.
    if max_rule is not None and str(operation).casefold() in {"max", "min"}:
        return _max_template(max_rule, str(operation).casefold() == "max")
    template = _BINARY.get(operation) or _UNARY.get(operation)
    if template is None:
        folded = str(operation).casefold()
        template = _BINARY_FOLDED.get(folded) or _UNARY_FOLDED.get(folded)
    if (
        template is not None
        and operation in _CONTRACT_ELIGIBLE
        and not precision_section
        and _fma_contract_enabled()
    ):
        template = template.replace(" double ", " contract double ", 1)
    return template


# Integer-domain scalar emission. The templates above are the double column of
# the same table; an integer-typed value must not be quietly widened to double
# and stored back into a narrower ABI slot, so the integer spelling lives here
# as one shared rule both module emitters consult.
_INTEGER_BINARY: dict[str, str] = {
    "Add": "add", "Sub": "sub", "Mul": "mul",
    "Div": "sdiv", "Mod": "srem",
    "And": "and", "Or": "or", "Xor": "xor",
    "LAnd": "and", "LOr": "or",
    "BitAnd": "and", "BitOr": "or", "BitXor": "xor",
    "Shl": "shl", "Shr": "lshr",
}
# Python ``int`` arithmetic no interval proves inside int64
# (``python_int_overflow_checked``): the signed overflow intrinsics.
_CHECKED_INTEGER_INTRINSICS: dict[str, str] = {
    "Add": "sadd", "Sub": "ssub", "Mul": "smul",
}
_INTEGER_COMPARISON: dict[str, str] = {
    "Eq": "eq", "Ne": "ne", "Lt": "slt",
    "Le": "sle", "Gt": "sgt", "Ge": "sge",
    "ULt": "ult", "ULe": "ule",
}
# The double column reaches minnum/maxnum, which have no integer form.
# Compare-and-select is the exact integer equivalent and needs no intrinsic.
# Unsigned selection stays absent until an unsigned opcode names itself,
# exactly as ULt/ULe already do for comparison.
_INTEGER_SELECTION: dict[str, str] = {"Max": "sgt", "Min": "slt"}


_INTEGER_LLVM_TYPES = frozenset({"i1", "i8", "i16", "i32", "i64", "i128"})
#: Floating storage types.  A rank-0 ``half``/``float`` lives in the lane's
#: double register (``_value_llvm_type``); spans keep their own element.
_FLOAT_LLVM_TYPES = frozenset({"half", "float", "double"})
#: Floating storage narrower than the double register.
_NARROW_FLOAT_LLVM_TYPES = frozenset({"half", "float"})


def _unsigned_value(value: _Any) -> bool:
    # audit(uint64 Add(9007199254740993, 0)) previously reached floating
    # addition and lost one. Width alone also cannot distinguish uint64
    # from int64 once i64 storage is correct. Read the same physical dtype
    # record which owns the value's LLVM storage spelling.
    from ..transmogrifier.dtype_layout import resolve
    accounting = getattr(value, "accounting", None) or {}
    layout = resolve(accounting.get("physical_dtype") or getattr(value, "dtype", None))
    return layout is not None and layout.kind in {"uint", "bool"}


_PYTHON_INT_BUILTINS = frozenset({"builtins.abs", "builtins.sum", "builtins.pow"})


_INT64_BOUNDS = (-(1 << 63), (1 << 63) - 1)
_INT128_BOUNDS = (-(1 << 127), (1 << 127) - 1)
#: The signed widths Python ``int`` arithmetic lowers to, with the ints each
#: holds: int64 by class, int128 where an operand is proven past int64.
_PYTHON_INT_WIDTH_BOUNDS = {"int64": _INT64_BOUNDS, "int128": _INT128_BOUNDS}
_PYTHON_INT_LLVM_WIDTH = {"i64": "int64", "i128": "int128"}


def python_int_proven_range(instruction: _Any) -> tuple[int, int] | None:
    """The interval the solver proved for this op's result, else ``None``.

    ``_solve_int_ranges`` stamps it on the source node
    (``python_int_range``), which the lowered instruction carries.
    """

    attributes = getattr(instruction, "attributes", None) or {}
    interval = attributes.get("python_int_range")
    if interval is None or len(tuple(interval)) != 2:
        return None
    low, high = (int(bound) for bound in interval)
    return (low, high) if low <= high else None


def python_int_proven_within(instruction: _Any, bounds: tuple[int, int]) -> bool:
    """Whether the proven result interval lies inside ``bounds``."""

    interval = python_int_proven_range(instruction)
    return (
        interval is not None
        and bounds[0] <= interval[0] and interval[1] <= bounds[1]
    )


def python_int_overflow_checked(instruction: _Any) -> bool:
    """Whether a scalar op is Python ``int`` arithmetic that must not wrap.

    Program: ``a * b`` on ints the interval solver does not bound.  Wrong
    record: the native op wrapped at int64 and returned a value Python never
    computes.  Rule: authored scalar int64 arithmetic with no proven int64
    interval (``python_int_proven_range``) is overflow-checked; a proven
    interval inside int64 needs no check, a proven wider one picks a wider
    dtype.  Compiler-made index and extent arithmetic carries no
    ``source_type``.
    """

    if not python_int_operation(instruction) or not _python_int_exact():
        return False
    width = str(getattr(instruction.res, "dtype", ""))
    return not python_int_proven_within(
        instruction, _PYTHON_INT_WIDTH_BOUNDS[width],
    )


def python_int_operation(instruction: _Any) -> bool:
    """Whether a scalar int64/int128 op is authored Python ``int`` arithmetic.

    Proven or not, it keeps Python's semantics: ``>>`` floors, ``//`` and
    ``%`` by zero raise, a negative shift count raises.  An int128 result
    is Python arithmetic over an operand proven past int64
    (``_planned_scalar_dtypes_from_graph``): the same rules, at its width.
    """

    result = getattr(instruction, "res", None)
    attributes = getattr(instruction, "attributes", None) or {}
    return (
        result is not None
        and str(getattr(result, "dtype", "")) in _PYTHON_INT_WIDTH_BOUNDS
        and not tuple(getattr(result, "shape", None) or ())
        and (
            str(attributes.get("source_type") or "")
            in {"BinOp", "AugAssign", "UnaryOp"}
            # Authored builtins whose int result is Python arithmetic:
            # ``abs(-2**63)``, ``sum(xs)`` and ``pow(n, 2)`` leave int64.
            or attributes.get("extraction_identity") in _PYTHON_INT_BUILTINS
        )
    )


_INT64_MIN = "-9223372036854775808"


def _python_int_lines(
    operation: str, operands: list[str], register: str, ty: str = "i64",
) -> list[str] | None:
    """Python's ``<< >> // %`` and ``abs`` on a checked ``ty``, else ``None``.

    ``ty`` is i64, or i128 for arithmetic over an operand proven past int64.

    Program: ``a << b``, ``a >> b``, ``a // b``, ``a % b``, ``abs(a)`` on
    ints no interval bounds.  Wrong records: ``shl`` wrapped (and is poison
    past 63), ``>>`` was ``lshr`` (``-8 >> 1`` gave 2**63 - 4), ``sdiv`` by
    zero or of ``-2**63 // -1`` trapped the host, ``abs(-2**63)`` wrapped.
    Rule: Python's value or a named fault -- ``NEGATIVE_SHIFT_COUNT``,
    ``INT_ZERO_DIVISION``, ``INT_OVERFLOW``; the faulting lanes compute on
    a safe operand so no instruction is undefined.
    """

    from .native_faults import INT_ZERO_DIVISION, NEGATIVE_SHIFT_COUNT

    r = register
    bits = int(ty[1:])
    minimum = str(_PYTHON_INT_WIDTH_BOUNDS[_PYTHON_INT_LLVM_WIDTH[ty]][0])
    if operation in {"Shl", "Shr"} and len(operands) == 2:
        value, count = operands
        lines = [
            f"{r}.negative = icmp slt {ty} {count}, 0",
            f"call void @turing_int_fault(i1 {r}.negative, "
            f"i32 {NEGATIVE_SHIFT_COUNT})",
            f"{r}.inrange = icmp ult {ty} {count}, {bits}",
        ]
        if operation == "Shr":
            # Python ``>>`` floors: arithmetic, and 0 / -1 past 63 bits.
            return lines + [
                f"{r}.amount = select i1 {r}.inrange, {ty} {count}, {ty} {bits - 1}",
                f"{r} = ashr {ty} {value}, {r}.amount",
            ]
        return lines + [
            f"{r}.amount = select i1 {r}.inrange, {ty} {count}, {ty} 0",
            f"{r} = shl {ty} {value}, {r}.amount",
            f"{r}.back = ashr {ty} {r}, {r}.amount",
            f"{r}.lost = icmp ne {ty} {r}.back, {value}",
            f"{r}.nonzero = icmp ne {ty} {value}, 0",
            f"{r}.far = select i1 {r}.inrange, i1 {r}.lost, i1 {r}.nonzero",
            f"{r}.counted = xor i1 {r}.negative, true",
            f"{r}.overflow = and i1 {r}.far, {r}.counted",
            f"call void @turing_int_overflow(i1 {r}.overflow)",
        ]
    if operation in {"FloorDiv", "Mod"} and len(operands) == 2:
        dividend, divisor = operands
        lines = [
            f"{r}.zero = icmp eq {ty} {divisor}, 0",
            f"call void @turing_int_fault(i1 {r}.zero, "
            f"i32 {INT_ZERO_DIVISION})",
            f"{r}.minimum = icmp eq {ty} {dividend}, {minimum}",
            f"{r}.minus_one = icmp eq {ty} {divisor}, -1",
            f"{r}.wide = and i1 {r}.minimum, {r}.minus_one",
        ]
        if operation == "FloorDiv":
            # -2**63 // -1 == 2**63.  (-2**63 % -1 == 0 needs no report:
            # the safe divisor 1 below gives exactly that remainder.)
            lines.append(f"call void @turing_int_overflow(i1 {r}.wide)")
        lines += [
            f"{r}.unsafe = or i1 {r}.zero, {r}.wide",
            f"{r}.divisor = select i1 {r}.unsafe, {ty} 1, {ty} {divisor}",
        ]
        floored = integer_scalar_lines(
            operation, ty, [dividend, f"{r}.divisor"], r,
        )
        assert floored is not None
        return lines + floored[0]
    if operation in {"Abs", "abs"} and len(operands) == 1:
        magnitude = integer_scalar_lines(operation, ty, operands, r)
        assert magnitude is not None
        return magnitude[0] + [
            f"{r}.overflow = icmp eq {ty} {operands[0]}, {minimum}",
            f"call void @turing_int_overflow(i1 {r}.overflow)",
        ]
    return None


def python_int_narrowing_lines(
    instruction: _Any, register: str, computed: str, declared: str,
    tag: str,
) -> list[str]:
    """Checks that a Python ``int`` computed wider fits its declared slot.

    Program: ``(d * 1000003 + b) % m`` with the product proven int128: the
    op computes in i128 and its result is declared int64.  Wrong record:
    the i128 result was truncated into the int64 slot, so a value past
    int64 came back as its low bits.  Rule: unless an interval proves the
    result inside the declared width, a value outside it reports
    ``INT_OVERFLOW``; the conversion after the check is exact.
    """

    if (
        computed == declared
        or computed not in _PYTHON_INT_LLVM_WIDTH
        or declared not in _PYTHON_INT_LLVM_WIDTH
        or int(declared[1:]) >= int(computed[1:])
        or not python_int_operation(instruction)
        or not _python_int_exact()
    ):
        return []
    low, high = _PYTHON_INT_WIDTH_BOUNDS[_PYTHON_INT_LLVM_WIDTH[declared]]
    if python_int_proven_within(instruction, (low, high)):
        return []
    return [
        f"{tag}.low = icmp slt {computed} {register}, {low}",
        f"{tag}.high = icmp sgt {computed} {register}, {high}",
        f"{tag}.outside = or i1 {tag}.low, {tag}.high",
        f"call void @turing_int_overflow(i1 {tag}.outside)",
    ]


#: The ints a target's integer storage holds exactly.
INT32_EXACT = (-(1 << 31), (1 << 31) - 1)
DOUBLE_EXACT = (-(1 << 53), 1 << 53)


def python_int_unchecked_refusal(
    instruction: _Any, target: str, exact: tuple[int, int],
) -> str | None:
    """Why ``target`` refuses ``instruction``: Python int arithmetic it can't hold.

    A target whose int storage is 32-bit ``int`` or a double holds exactly
    the ints in ``exact``.  Python int arithmetic whose result no interval
    proves inside ``exact`` would return a value Python never computes, so
    it refuses by name; a proven one lowers as before.
    """

    if not python_int_operation(instruction) or python_int_proven_within(
        instruction, exact,
    ):
        return None
    return (
        f"Python int arithmetic with no interval proven inside {target}'s "
        f"exact ints [{exact[0]}, {exact[1]}] must not wrap, and {target} has "
        "no checked int64 spelling (python_int_overflow_checked)"
    )


def _python_int_exact() -> bool:
    """The numeric contract asks int64 results to stay Python ``int``.

    ``integer_arithmetic`` in the numeric contract
    (``ssa_call_input_adapters._NUMERIC_CONVERSION_MODES``) is the one switch:
    ``python_exact`` checks, ``wrap`` computes NumPy's two's-complement lane.
    """

    from .ssa_call_input_adapters import integer_arithmetic_policy

    return integer_arithmetic_policy() == "python_exact"


def _integer_layout_bounds(dtype: _Any) -> tuple[int, int] | None:
    from ..transmogrifier.dtype_layout import resolve

    layout = resolve(dtype)
    if layout is None or layout.kind not in {"int", "uint"}:
        return None
    bits = 8 * int(layout.byte_size)
    if layout.kind == "uint":
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def integer_narrowing_bounds(
    source_dtype: _Any, target_dtype: _Any,
) -> tuple[int | None, int | None] | None:
    """The ``(low, high)`` an int must lie in to enter ``target_dtype``.

    Program: a record field settled int64 that one method assigns a uint64
    (``self.v = h * 2**32 + h``).  Wrong record: the store wrote the uint64
    bits into the int64 slot and the field read back ``v - 2**64``.  Rule:
    an integer value stored into, or converted to, an integer layout that
    does not hold every value of its own layout is range-checked under the
    numeric contract's ``integer_narrowing`` (``trap`` reports
    ``INT_OVERFLOW``).  A side the target holds is ``None``; ``None`` when
    no check is needed (either side not an integer layout, the target holds
    the source, or the contract says ``wrap``).
    """

    source = _integer_layout_bounds(source_dtype)
    target = _integer_layout_bounds(target_dtype)
    if source is None or target is None:
        return None
    from .ssa_call_input_adapters import integer_narrowing_policy

    if integer_narrowing_policy() != "trap":
        return None
    low = target[0] if source[0] < target[0] else None
    high = target[1] if source[1] > target[1] else None
    return None if low is None and high is None else (low, high)


def python_int_true_division(instruction: _Any) -> bool:
    """Whether ``Div`` is Python's ``int / int`` on two int64 scalars.

    Program: ``a / b`` on ints.  Wrong records: ``1 / 0`` returned ``inf``
    (Python raises ``ZeroDivisionError``), and ``(2**53 + 1) / 3`` returned
    ``float(a) / float(b)`` -- rounded twice, one ulp from Python's
    correctly rounded quotient of the exact ints.  Rule: a zero divisor
    reports ``INT_ZERO_DIVISION``; when both operands are exactly float64
    the one IEEE division is Python's quotient, otherwise
    ``INT_TRUE_DIVISION_INEXACT`` is reported (``python_int_true_division_lines``).
    """

    result = getattr(instruction, "res", None)
    attributes = getattr(instruction, "attributes", None) or {}
    arguments = tuple(getattr(instruction, "args", None) or ())
    return (
        getattr(instruction, "op", None) in {"Div", "TrueDiv"}
        and result is not None
        and str(getattr(result, "dtype", "")) == "float64"
        and not tuple(getattr(result, "shape", None) or ())
        and len(arguments) == 2
        and all(
            str(getattr(argument, "dtype", "")) == "int64"
            and not tuple(getattr(argument, "shape", None) or ())
            for argument in arguments
        )
        and str(attributes.get("source_type") or "") in {"BinOp", "AugAssign"}
        and _python_int_exact()
    )


#: 2**63 as a float64, in LLVM's hexadecimal spelling.
_DOUBLE_TWO_63 = "0x43E0000000000000"


def python_int_true_division_lines(
    integers: list[str], doubles: list[str], register: str,
) -> list[str]:
    """LLVM checks for ``python_int_true_division`` ahead of its ``fdiv``.

    ``integers`` are the i64 operands, ``doubles`` their ``sitofp``.  A
    double is the int exactly when it is below 2**63 and converts back to
    it; ``fptosi`` reads a guarded operand, so nothing is poison.
    """

    from .native_faults import INT_TRUE_DIVISION_INEXACT, INT_ZERO_DIVISION

    r = register
    lines = [
        f"{r}.zero = icmp eq i64 {integers[1]}, 0",
        f"call void @turing_int_fault(i1 {r}.zero, i32 {INT_ZERO_DIVISION})",
    ]
    for position, (integer, double) in enumerate(zip(integers, doubles)):
        p = f"{r}.exact{position}"
        lines += [
            f"{p}.fits = fcmp olt double {double}, {_DOUBLE_TWO_63}",
            f"{p}.safe = select i1 {p}.fits, double {double}, double 0.0",
            f"{p}.back = fptosi double {p}.safe to i64",
            f"{p}.same = icmp eq i64 {p}.back, {integer}",
            f"{p} = and i1 {p}.fits, {p}.same",
        ]
    lines += [
        f"{r}.exact = and i1 {r}.exact0, {r}.exact1",
        f"{r}.inexact = xor i1 {r}.exact, true",
        f"{r}.counted = xor i1 {r}.zero, true",
        f"{r}.report = and i1 {r}.inexact, {r}.counted",
        f"call void @turing_int_fault(i1 {r}.report, "
        f"i32 {INT_TRUE_DIVISION_INEXACT})",
    ]
    return lines


def contract_integer_narrowing(instruction: _Any) -> bool:
    """Whether a Cast is an integer conversion the numeric contract traps.

    The call-input adapter stamps every numeric conversion edge with the
    contract's attributes (``_numeric_conversion_attributes``); an
    ``integer_conversion`` carries ``overflow = integer_narrowing``.
    """

    attributes = getattr(instruction, "attributes", None) or {}
    return (
        attributes.get("conversion_kind") == "integer_conversion"
        and attributes.get("overflow") == "trap"
    )


def _integer_storage_dtype(llvm_type: str, unsigned: bool) -> str | None:
    """The integer dtype an ``iN`` slot of the given signedness spells."""

    widths = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128}
    bits = widths.get(str(llvm_type))
    if bits is None:
        return None
    return f"{'uint' if unsigned else 'int'}{bits}"


def integer_narrowing_lines(
    source_dtype: _Any, target_dtype: _Any, llvm_type: str, value: str,
    register: str,
) -> list[str]:
    """LLVM lines reporting ``INT_OVERFLOW`` when ``value`` leaves the target.

    ``value`` is the source in its own ``llvm_type``; see
    ``integer_narrowing_bounds``.
    """

    bounds = integer_narrowing_bounds(source_dtype, target_dtype)
    if bounds is None:
        return []
    low, high = bounds
    source = _integer_layout_bounds(source_dtype)
    unsigned = source is not None and source[0] == 0
    lines, tests = [], []
    if low is not None:
        lines.append(
            f"{register}.below = icmp {'ult' if unsigned else 'slt'} "
            f"{llvm_type} {value}, {low}"
        )
        tests.append(f"{register}.below")
    if high is not None:
        lines.append(
            f"{register}.above = icmp {'ugt' if unsigned else 'sgt'} "
            f"{llvm_type} {value}, {high}"
        )
        tests.append(f"{register}.above")
    if len(tests) == 2:
        lines.append(f"{register}.outside = or i1 {tests[0]}, {tests[1]}")
        tests = [f"{register}.outside"]
    lines.append(f"call void @turing_int_overflow(i1 {tests[0]})")
    return lines


def integer_narrowing_c_check(
    source_dtype: _Any, target_dtype: _Any, c_type: str, value: str,
) -> str | None:
    """The C statement reporting ``INT_OVERFLOW`` for a narrowing ``value``.

    The C spelling of ``integer_narrowing_lines``: ``value`` is compared in
    its own ``c_type``, into which every target bound converts exactly.
    """

    bounds = integer_narrowing_bounds(source_dtype, target_dtype)
    if bounds is None:
        return None
    low, high = bounds

    def literal(bound: int) -> str:
        # ``INT64_C(-9223372036854775808)`` is the negation of a constant
        # too large for ``long``: GCC types it unsigned, so the bound read
        # +2**63 and every int128 -> int64 narrowing reported overflow.
        # That one bound is spelled ``-INT64_C(2**63 - 1) - 1``.
        if bound == -(1 << 63):
            return f"(({c_type})(-INT64_C({(1 << 63) - 1}) - 1))"
        if -(1 << 63) <= bound < (1 << 63):
            return f"(({c_type})INT64_C({bound}))"
        if 0 <= bound < (1 << 64):
            return f"(({c_type})UINT64_C({bound}))"
        bits = bound & ((1 << 128) - 1)
        return (
            f"(({c_type})(((__uint128_t)UINT64_C({bits >> 64}) << 64) "
            f"| (__uint128_t)UINT64_C({bits & ((1 << 64) - 1)})))"
        )

    tests = []
    if low is not None:
        tests.append(f"(({c_type})({value})) < {literal(low)}")
    if high is not None:
        tests.append(f"(({c_type})({value})) > {literal(high)}")
    return f"if ({' || '.join(tests)}) turing_validation_error({_INT_OVERFLOW_CODE}u);"


_LANE_CHECKED_OPERATIONS = frozenset({"add", "sub", "mul", "neg", "abs"})


def python_int_lane_overflow_checked(
    instruction: _Any, *, operation: str | None = None,
) -> bool:
    """Whether an elementwise int64 tensor op must fault instead of wrapping.

    Program: ``token * 1103515245 + 12345`` on an int64 AbstractTensor.
    Wrong record: every lane wrapped at int64 on C and LLVM, so a lane
    leaving int64 returned a value Python's ``int`` never computes.  Rule:
    under the numeric contract's ``integer_arithmetic: python_exact``, authored (``source_type``)
    signed int64 Add/Sub/Mul/Neg/Abs over a span checks every lane and
    reports code 86.  No interval proves a lane's range, so every such lane
    is checked.  The scalar rule is ``python_int_overflow_checked``.
    """

    result = getattr(instruction, "res", None)
    attributes = getattr(instruction, "attributes", None) or {}
    from .hierarchical_plan import TENSOR_OPERATION_SCALAR_SPELLING

    operation = str(operation or getattr(instruction, "op", "") or "")
    operation = TENSOR_OPERATION_SCALAR_SPELLING.get(
        operation.casefold(), operation,
    )
    return (
        result is not None
        and operation.casefold() in _LANE_CHECKED_OPERATIONS
        and str(getattr(result, "dtype", "")).casefold() == "int64"
        and not _unsigned_value(result)
        and bool(
            tuple(getattr(result, "shape", None) or ())
            or _declared_span_rank(result) > 0
        )
        and (
            str(attributes.get("source_type") or "")
            in {"BinOp", "AugAssign", "UnaryOp", "Call"}
            # ``abs(tokens)`` is the authored builtin, ingested as such.
            or attributes.get("extraction_identity") == "builtins.abs"
        )
        and _python_int_exact()
    )


def integer_scalar_lines(
    operation: str,
    operand_type: str,
    operands: list[str],
    register: str,
    *, unsigned: bool = False, checked: bool = False, proven: bool = False,
    saturating: bool = False,
) -> tuple[list[str], str] | None:
    """(lines, result type) for an integer-domain scalar op, else ``None``.

    ``None`` means this opcode has no exact integer spelling; the caller
    decides whether that is a shortfall or a documented double-domain
    evaluation converted back to the declared integer type.  ``checked``
    (``python_int_operation``) spells Python's ``<< >> // %`` on a signed
    i64, and -- unless ``proven`` (an interval inside int64) -- signed
    ``Add``/``Sub``/``Mul``/``Neg``/``Abs`` with the overflow intrinsics,
    reporting an overflow.
    """

    if (
        saturating and not unsigned and operand_type == "i64"
        and operation == "Add" and len(operands) == 2
    ):
        # A range loop's induction step (``loop_induction_step``).
        return ([
            f"{register} = call i64 @llvm.sadd.sat.i64"
            f"(i64 {operands[0]}, i64 {operands[1]})",
        ], operand_type)
    if checked and not unsigned and operand_type in _PYTHON_INT_LLVM_WIDTH and not (
        proven and operation in {"Abs", "abs"}
    ):
        python_lines = _python_int_lines(
            operation, operands, register, operand_type,
        )
        if python_lines is not None:
            return python_lines, operand_type
    if (
        checked and not proven and not unsigned
        and operand_type in _PYTHON_INT_LLVM_WIDTH
        and (
            (operation in _CHECKED_INTEGER_INTRINSICS and len(operands) == 2)
            or (operation == "Neg" and len(operands) == 1)
        )
    ):
        intrinsic = _CHECKED_INTEGER_INTRINSICS.get(operation, "ssub")
        left, right = (
            ("0", operands[0]) if operation == "Neg" else tuple(operands)
        )
        ty = operand_type
        return ([
            f"{register}.pair = call {{{ty}, i1}} "
            f"@llvm.{intrinsic}.with.overflow.{ty}({ty} {left}, {ty} {right})",
            f"{register} = extractvalue {{{ty}, i1}} {register}.pair, 0",
            f"{register}.overflow = extractvalue {{{ty}, i1}} {register}.pair, 1",
            f"call void @turing_int_overflow(i1 {register}.overflow)",
        ], operand_type)

    if (
        str(operation).casefold() in {"floor", "ceil", "round", "trunc"}
        and len(operands) == 1
    ):
        # ``math.floor(n)``/``round(n)`` of an int is the int itself (corpus
        # c437); a round trip through double would lose bits above 2**53.
        return ([f"{register} = add {operand_type} {operands[0]}, 0"], operand_type)
    if unsigned and operation in {"Div", "FloorDiv", "Mod"} and len(operands) == 2:
        opcode = "urem" if operation == "Mod" else "udiv"
        return ([f"{register} = {opcode} {operand_type} {operands[0]}, {operands[1]}"], operand_type)
    if unsigned and operation in {"Abs", "abs"} and len(operands) == 1:
        return ([f"{register} = add {operand_type} {operands[0]}, 0"], operand_type)
    if operation == "FloorDiv" and len(operands) == 2:
        # Heap-parent indexing in the compiler's own graph kernel uses
        # (position - 1) // 2, including -1 // 2 at the root. LLVM sdiv
        # truncates toward zero. Subtract one iff the remainder is nonzero
        # and has the opposite sign to the divisor: Python's floor rule,
        # in the integer domain, with no round trip through double.
        return ([
            f"{register}.quot = sdiv {operand_type} {operands[0]}, {operands[1]}",
            f"{register}.rem = srem {operand_type} {operands[0]}, {operands[1]}",
            f"{register}.mix = xor {operand_type} {register}.rem, {operands[1]}",
            f"{register}.opposed = icmp slt {operand_type} {register}.mix, 0",
            f"{register}.nonzero = icmp ne {operand_type} {register}.rem, 0",
            f"{register}.fix = and i1 {register}.opposed, {register}.nonzero",
            f"{register}.adjust = zext i1 {register}.fix to {operand_type}",
            f"{register} = sub {operand_type} {register}.quot, {register}.adjust",
        ], operand_type)
    if operation == "Mod" and len(operands) == 2:
        # Python ``%`` is FLOORED: the result carries the divisor's sign.
        # ``srem`` is C semantics -- ``-1 % 16`` gave -1 instead of 15, and a
        # periodic wrap like ``(row - 1) % height`` addressed sixteen doubles
        # BEFORE its span for the whole first row.
        return ([
            f"{register}.rem = srem {operand_type} "
            f"{operands[0]}, {operands[1]}",
            f"{register}.mix = xor {operand_type} "
            f"{register}.rem, {operands[1]}",
            f"{register}.opposed = icmp slt {operand_type} "
            f"{register}.mix, 0",
            f"{register}.nonzero = icmp ne {operand_type} "
            f"{register}.rem, 0",
            f"{register}.fix = and i1 {register}.opposed, "
            f"{register}.nonzero",
            f"{register}.adjust = select i1 {register}.fix, "
            f"{operand_type} {operands[1]}, {operand_type} 0",
            f"{register} = add {operand_type} {register}.rem, "
            f"{register}.adjust",
        ], operand_type)
    if operation in {"LAnd", "LOr"} and len(operands) >= 2:
        opcode = _INTEGER_BINARY[operation]
        lines = []
        prior = operands[0]
        for position, operand in enumerate(operands[1:], 1):
            target = register if position == len(operands) - 1 else (
                f"{register}.{position}"
            )
            lines.append(
                f"{target} = {opcode} {operand_type} {prior}, {operand}"
            )
            prior = target
        return lines, operand_type
    if operation in _INTEGER_BINARY and len(operands) == 2:
        return ([
            f"{register} = {_INTEGER_BINARY[operation]} "
            f"{operand_type} {operands[0]}, {operands[1]}"
        ], operand_type)
    if operation in _INTEGER_SELECTION and len(operands) == 2:
        predicate = _INTEGER_SELECTION[operation]
        if unsigned:
            predicate = "u" + predicate[1:]
        return ([
            f"{register}.cmp = icmp {predicate} "
            f"{operand_type} {operands[0]}, {operands[1]}",
            f"{register} = select i1 {register}.cmp, "
            f"{operand_type} {operands[0]}, {operand_type} {operands[1]}",
        ], operand_type)
    if operation in _INTEGER_COMPARISON and len(operands) == 2:
        predicate = _INTEGER_COMPARISON[operation]
        if unsigned and predicate.startswith("s"):
            predicate = "u" + predicate[1:]
        return ([
            f"{register} = icmp {predicate} "
            f"{operand_type} {operands[0]}, {operands[1]}"
        ], "i1")
    if operation == "Neg" and len(operands) == 1:
        return ([f"{register} = sub {operand_type} 0, {operands[0]}"],
                operand_type)
    if operation in {"Abs", "abs"} and len(operands) == 1:
        # ``abs(n - 3)`` on an int stayed loud in LLVM (lane E fuzz, 3 of
        # 30 programs).  Integer magnitude, no round trip through double.
        return ([
            f"{register}.neg = sub {operand_type} 0, {operands[0]}",
            f"{register}.below = icmp slt {operand_type} {operands[0]}, 0",
            f"{register} = select i1 {register}.below, "
            f"{operand_type} {register}.neg, {operand_type} {operands[0]}",
        ], operand_type)
    if operation == "BitLength" and len(operands) == 1:
        # Program: ``a.bit_length() * 100 + b.bit_length()`` (c695) and a
        # loop-carried ``v.bit_length()`` (c696).  Wrong record: LLVM had no
        # spelling and refused what C runs through ``turing_bit_length``.
        # Rule: the same helper, called the way C calls it -- the operand
        # converted to ``long long`` (sign- or zero-extended from a narrower
        # integer), an i64 bit count back.  No wider operand has a C form.
        width = int(operand_type[1:])
        if width > 64:
            return None
        if width == 64:
            argument, lines = operands[0], []
        else:
            argument = f"{register}.wide"
            lines = [
                f"{argument} = {'zext' if unsigned else 'sext'} "
                f"{operand_type} {operands[0]} to i64"
            ]
        return ([
            *lines,
            f"{register} = call i64 @turing_bit_length(i64 {argument})",
        ], "i64")
    if operation == "Invert" and len(operands) == 1:
        # The canonical authored ``~mask`` opcode preserves its integer
        # domain. The old double fallback rejected it, despite an i64
        # likeness entry, then left the consuming branch Phi mismatched.
        return ([f"{register} = xor {operand_type} {operands[0]}, -1"],
                operand_type)
    if operation in {"Not", "LNot"} and len(operands) == 1:
        return ([f"{register} = xor {operand_type} {operands[0]}, 1"],
                operand_type)
    return None


def tensor_likeness(operation: str) -> str | None:
    return _TENSOR.get(operation)


# --- the table wired as an emitter ------------------------------------------
#
# The emitter renders one SSA function through the likeness tables above:
# every instruction either has a table entry or becomes a named shortfall.
# Kernel calling conventions are parsed from the authored kernel definitions
# themselves (c_backend_llvm_ssa), never restated. Compilation is a separate
# step through an LLVM compiler ahead of time -- Zig's embedded clang, the
# toolchain this repository already builds C with. No JIT.

import ctypes as _ctypes
import math as _math
import operator as _operator
import re as _re
import struct as _struct
import subprocess as _subprocess
import tempfile as _tempfile
from dataclasses import dataclass as _dataclass, field as _field
from pathlib import Path as _Path
from typing import (
    Any as _Any, Mapping as _Mapping, Sequence as _Sequence,
)

from ..transmogrifier.dtype_layout import (
    llvm_abi_numpy_table as _llvm_abi_numpy_table,
    llvm_type_bytes_table as _llvm_type_bytes_table,
    llvm_type_for_dtype as _llvm_type_for_dtype,
)
from ..transmogrifier.ssa import IRModule as _IRModule, SSAValue as _SSAValue

# Synthetic buffer ids for history watches.  These used to be numeric bases
# (1e9 and 2e9) chosen to sit "deliberately far above any real SSA
# numbering" -- but ``GLOBAL_MONOTONIC_IDS`` issues compiler-minted values
# starting at exactly 1_000_000_000 and counting up, so the ring buffer for
# authored value 263 and the minted value 1_000_000_263 were the same
# number.  The ranges were never disjoint; nothing enforced the gap the
# comment claimed.  A flag bit cannot overlap another group's numbering by
# construction, so the property is now structural instead of hoped for.
from .max_semantics import NUMPY, PYTHON, max_step_rule
from .id_space import (
    HISTORY as _HISTORY_FLAG,
    HISTORY_COUNT as _HISTORY_COUNT_FLAG,
    compose as _compose_id,
    serial_of as _serial_of_id,
)


def history_ids(value_id: int) -> tuple[int, int]:
    """Buffer ids carrying ``value_id``'s history ring and its sample count."""
    serial = _serial_of_id(value_id)
    return (
        _compose_id(serial, _HISTORY_FLAG),
        _compose_id(serial, _HISTORY_FLAG | _HISTORY_COUNT_FLAG),
    )
from .output_publication import (
    function_output_publications,
    publication_surface_plan,
)
from .ssa_aggregate_abi import is_storage_view
from .native_faults import INT_OVERFLOW as _INT_OVERFLOW_CODE
from .ssa_features import PRNG_KERNELS as _PRNG_KERNELS, PRNG_SEED as _PRNG_SEED


# Target intrinsics reached by the scalar tables, plus the block-copy the
# arena/aggregate paths emit directly. This is the one home for intrinsic
# declarations; both module emitters seed from it.
_LLVM_INTRINSIC_DECLARATIONS: dict[str, str] = {
    _PRNG_SEED: f"declare i32 @{_PRNG_SEED}(ptr)",
    **_intrinsic_declarations_from_templates(
        _BINARY, _UNARY,
        *({key: _float32_llvm_spelling(spelling) for key, spelling in table.items()}
          for table in (_FUSED_BINARY, _FUSED_UNARY)),
    ),
    "llvm.memcpy.p0.p0.i64": (
        "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)"
    ),
    "llvm.memmove.p0.p0.i64": (
        "declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1 immarg)"
    ),
    # Zero fills reach this from the BACKWARD side: the derivative of any
    # step-like operation is zero almost everywhere, and the authored rule
    # spells that ``zeros_like``.
    "llvm.memset.p0.i64": (
        "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)"
    ),
    # Entry-frame storage past ``_FRAME_HEAP_BYTES`` lives on the heap.
    "malloc": "declare ptr @malloc(i64)",
    "free": "declare void @free(ptr)",
    "llvm.trap": "declare void @llvm.trap() cold noreturn nounwind",
    # Returned heap arenas live through their caller's explicit owner, not
    # the allocating helper's entry-frame cleanup. The owner cell is reset
    # before releasing the chain, making empty/repeated release well-defined.
    "turing_heap_release": """define internal void @turing_heap_release(ptr %owner) {
entry:
  %first = load ptr, ptr %owner, align 8
  store ptr null, ptr %owner, align 8
  br label %scan
scan:
  %block = phi ptr [ %first, %entry ], [ %next, %release ]
  %done = icmp eq ptr %block, null
  br i1 %done, label %exit, label %release
release:
  %next = load ptr, ptr %block, align 8
  call void @free(ptr %block)
  br label %scan
exit:
  ret void
}""",
    "turing_validation_error": (
        "declare void @turing_validation_error(i32)"
    ),
    # The SSA exception record operators (ExceptionMake/Take/Match/Raise):
    # the C lane's turing_error_packet ABI of turing_validation_runtime.h,
    # linked by the same rule as turing_validation_error.
    "turing_error_packet_init": (
        "declare void @turing_error_packet_init(ptr, i32, ptr, ptr, i8)"
    ),
    "turing_validation_error_take_active": (
        "declare i32 @turing_validation_error_take_active(ptr)"
    ),
    # ssa_fault_exits: a caller reads whether its callee left by a fault.
    "turing_validation_error_pending": (
        "declare i32 @turing_validation_error_pending()"
    ),
    "turing_validation_error_raise_packet": (
        "declare void @turing_validation_error_raise_packet(ptr)"
    ),
    "turing_error_packet_matches": (
        "declare i32 @turing_error_packet_matches(ptr, ptr)"
    ),
    # A range loop's induction step saturates (``loop_induction_step``).
    "llvm.sadd.sat.i64": "declare i64 @llvm.sadd.sat.i64(i64, i64)",
    # Python's ``int.bit_length``, the C backend's ``turing_bit_length``
    # statement for statement: the unsigned magnitude (``0 - v`` for a
    # negative v, so INT64_MIN answers 64), then count shifts to zero.
    # (c695, c696; lane G)
    "turing_bit_length": """define internal i64 @turing_bit_length(i64 %v) {
entry:
  %negative = icmp slt i64 %v, 0
  %negated = sub i64 0, %v
  %magnitude = select i1 %negative, i64 %negated, i64 %v
  br label %scan
scan:
  %m = phi i64 [ %magnitude, %entry ], [ %shifted, %count ]
  %n = phi i64 [ 0, %entry ], [ %counted, %count ]
  %done = icmp eq i64 %m, 0
  br i1 %done, label %exit, label %count
count:
  %counted = add i64 %n, 1
  %shifted = lshr i64 %m, 1
  br label %scan
exit:
  ret i64 %n
}""",
    **{
        f"llvm.{name}.with.overflow.{ty}": (
            f"declare {{{ty}, i1}} @llvm.{name}.with.overflow.{ty}({ty}, {ty})"
        )
        for name in ("sadd", "ssub", "smul")
        for ty in ("i64", "i128")
    },
    # Python ``int`` never wraps.  An unproven int64 result that left int64
    # is reported (native_faults.INT_OVERFLOW) instead of returned wrapped.
    # Python's other int exceptions (native_faults NEGATIVE_SHIFT_COUNT,
    # INT_ZERO_DIVISION): report ``code`` when ``fault`` holds.
    "turing_int_fault": """define internal void @turing_int_fault(i1 %fault, i32 %code) {
entry:
  br i1 %fault, label %report, label %exit
report:
  call void @turing_validation_error(i32 %code)
  br label %exit
exit:
  ret void
}""",
    "turing_int_overflow": f"""define internal void @turing_int_overflow(i1 %overflow) {{
entry:
  br i1 %overflow, label %report, label %exit
report:
  call void @turing_validation_error(i32 {_INT_OVERFLOW_CODE})
  br label %exit
exit:
  ret void
}}""",
}


@_dataclass(frozen=True)
class LLVMEmissionShortfall:
    function: str
    operation: str
    reason: str


def _kernel_signature(symbol: str) -> tuple[str, tuple[str, ...]]:
    """(return type, argument types) parsed from the authored definition."""

    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        extract_llvm_function,
    )

    from .tensor_kernel_lanes import lane_declaration

    # A symbol the active tensor-kernel lane defines outside the module has
    # only its declaration; its signature is read from that.
    lane = lane_declaration(symbol)
    text = lane or _PRNG_KERNELS.get(symbol) or extract_llvm_function(symbol)
    match = _re.search(
        r"(?:define|declare)\s+([\w<>\s\*]+?)\s*@" + _re.escape(symbol) + r"\((.*?)\)",
        text, _re.DOTALL,
    )
    if match is None:
        raise ValueError(f"authored kernel {symbol!r} has no parseable define")
    # Everything between ``define`` and the symbol is captured, and that span
    # holds more than the type: a definition may carry linkage and attributes
    # first (``define internal void @k``).  Those belong to the definition, not
    # to a call, and keeping them made the return type the string
    # "internal void" -- which is a syntax error where a call renders its type,
    # and which also failed the ``== "void"`` test, so a void kernel was
    # emitted as if it produced a value.  The type is the last token.
    returns = match.group(1).strip().split()[-1]
    arguments = tuple(
        parameter.strip().split()[0]
        for parameter in match.group(2).split(",")
        if parameter.strip()
    )
    return returns, arguments


def _scalar_i64_equality_literal(instruction: _Any, symbol: str) -> int | None:
    """An exact integer predicate cannot use the double tensor storage ABI."""
    result = instruction.res
    if (symbol != "binary_scalar_double" or instruction.attributes.get("tensor_operation") != "equal"
            or len(instruction.args) != 1 or result is None
            or result.shape or _value_llvm_type(result) != "i1"):
        return None
    operand = instruction.args[0]
    literal = instruction.attributes.get("right_scalar")
    # The tensor IR may have normalized the literal through a double. Inside
    # this range an integral value still identifies the exact authored integer.
    if (operand.shape or operand.dtype != "int64" or _value_llvm_type(operand) != "i64"
            or type(literal) not in (int, float) or not -(2 ** 53) < literal < 2 ** 53
            or literal != int(literal)):
        return None
    return int(literal)


def _double_literal(value: _Any) -> str:
    bits = _struct.unpack(">Q", _struct.pack(">d", float(value)))[0]
    return f"0x{bits:016X}"


def _float_literal(value: _Any) -> str:
    """An LLVM ``float`` constant: the hex double of the float32-rounded value.

    LLVM's textual ``float`` constant is a double bit pattern that must be
    exactly representable in float32; rounding through binary32 first makes
    it so (the value a float32 store of ``value`` holds).
    """

    rounded = _struct.unpack(">f", _struct.pack(">f", float(value)))[0]
    return _double_literal(rounded)


#: Bytes one element of each LLVM ABI type occupies in a buffer. This is the
#: SAME set ``prepare_artifact_execution`` allocates from -- double/f64,
#: i32, i64, i1 as one byte (numpy bool_), ptr as a machine word -- so a block
#: copy or fill sized from here matches what the runtime actually allocated.
#:
#: Sizing bulk memory as "elements * 8" is only correct while every buffer is
#: a double. It silently writes FOUR TIMES the allocation for an i32 buffer
#: and eight times for an i1 one, past the end, into whatever follows.
_LLVM_TYPE_BYTES: dict[str, int] = _llvm_type_bytes_table()


def _value_bytes(value: _Any) -> int:
    """Bytes one element of ``value`` occupies, from its declared type."""

    llvm_type = _value_llvm_type(value)
    try:
        return _LLVM_TYPE_BYTES[llvm_type]
    except KeyError as error:
        raise ValueError(
            f"no ABI byte width declared for LLVM type {llvm_type!r}"
        ) from error


def _value_block_bytes(value: _Any) -> int:
    """Bytes the whole buffer behind ``value`` occupies."""

    return _value_element_count(value) * _value_bytes(value)


def _align(llvm_type: _Any) -> int:
    """Natural alignment of one LLVM ABI value, in bytes.

    ``align 8`` is a PROMISE to LLVM, not a formatting detail. It is true for
    double, i64 and ptr, and false for an element inside an i32 or i1 buffer:
    element one of an i32 array sits at offset 4. LLVM is entitled to act on
    the claim -- widening or vectorising the access -- so an over-stated
    alignment on an under-aligned address is a miscompile waiting for the
    right optimisation pass, not a cosmetic wart.

    An ``alloca`` requests at least this alignment (and retains the historical
    minimum of 8). Internal i128 cells require 16 before a load may promise 16.
    """

    return _LLVM_TYPE_BYTES.get(str(llvm_type), 8)


#: Largest entry-frame value kept on the stack.  A value whose element count
#: follows the contract's batch axis (every intermediate of a batched law) is
#: batch-sized, and a kernel holds many of them at once: a hundred temporaries
#: of 25 600 doubles is 20 MB, twenty times the Windows main-thread stack, and
#: the call faulted with "stack overflow" on the first batched tyre bead step.
#: Past this size the slot is malloc'd in the entry block -- which dominates
#: every use exactly as an alloca would -- and freed before every return.
_FRAME_HEAP_BYTES = 16 * 1024


def _frame_slot(
    register: str, llvm_type: str, count: int,
    allocas: list[str], frees: list[str],
) -> None:
    """Emit entry-frame storage for one value: stack when small, heap when large."""

    byte_count = int(count) * _LLVM_TYPE_BYTES.get(str(llvm_type), 8)
    if byte_count <= _FRAME_HEAP_BYTES:
        allocas.append(f"  {register} = alloca {llvm_type}, i64 {count}, align {max(8, _align(llvm_type))}")
        return
    allocas.append(f"  {register} = call ptr @malloc(i64 {byte_count})")
    frees.append(f"  call void @free(ptr {register})")


def _release_frame_before_returns(lines: list[str], frees: list[str]) -> None:
    """Place the frame's heap releases before every ``ret`` of a body, in place."""

    if not frees:
        return
    released: list[str] = []
    for line in lines:
        if line.strip().startswith("ret "):
            released.extend(frees)
        released.append(line)
    lines[:] = released


def _public_numpy_dtype(value: _Any) -> str:
    """Host element type derived from the public SSA physical dtype record."""
    from ..transmogrifier.dtype_layout import resolve
    llvm_type = _value_llvm_type(value)
    accounting = getattr(value, "accounting", None) or {}
    layout = resolve(accounting.get("physical_dtype") or getattr(value, "dtype", None))
    if llvm_type == "ptr":
        return "uintp"
    if layout is not None and layout.kind in {"int", "uint", "bool"}:
        if layout.numpy_dtype is None:
            raise ValueError(f"internal dtype {layout.name!r} has no public buffer ABI")
        return str(layout.numpy_dtype)
    return _llvm_abi_numpy_table()[llvm_type]


def _llvm_bit_width(llvm_type: str) -> int | None:
    """Bits in a scalar LLVM type (``bitcast`` requires equal widths)."""

    floats = {"half": 16, "bfloat": 16, "float": 32, "double": 64, "fp128": 128}
    if llvm_type in floats:
        return floats[llvm_type]
    if llvm_type.startswith("i") and llvm_type[1:].isdigit():
        return int(llvm_type[1:])
    return None


def _value_llvm_type(value: _Any) -> str:
    accounting = getattr(value, "accounting", {}) or {}
    # Existing structural carriers are address tables, not scalar dtype
    # names. Resolve them before consulting the scalar layout catalogue.
    if str(getattr(value, "dtype", "")) in {"ssa.aggregate", "ptrptr_float64"}:
        return "ptr"
    if (
        str(getattr(value, "dtype", "")).casefold() == "none"
        and not accounting.get("physical_dtype")
    ):
        # Structural absence is not a numeric dtype: it is the inert scalar
        # carrier cell the C emitter spells ``double`` for ``none`` (see
        # ``_scalar_c_type``), holding the zero sentinel.
        return "double"
    if accounting.get("heap_owner") or accounting.get("heap_element_dtype") is not None:
        # These are declared native pointer CELLS, not a typed address whose
        # dtype names the pointee. Raw ptr spelling alone historically means
        # the latter in SSA; the explicit heap ABI states the former.
        return "ptr"
    if tuple(
        accounting.get(
            "ssa_aggregate_outputs", ()
        )
    ):
        return "ptr"
    llvm_type = _llvm_type_for_dtype(
        accounting.get("physical_dtype") or getattr(value, "dtype", None)
    )
    # A float32 SPAN is stored as ``float`` (its public buffer is float32).  A
    # float32 scalar's register is the work contract's
    # ``float32_scalar_register``: ``float32`` (the default) computes it as
    # ``float``; ``float64`` keeps the earlier double register, where scalar
    # arithmetic is double throughout and rounds at the store.  A narrower
    # float scalar (``half``) keeps the lane's double register width.
    if llvm_type in _NARROW_FLOAT_LLVM_TYPES and _declared_span_rank(value) == 0:
        if llvm_type != "float":
            return "double"
        from .work_contract import active_contract

        if active_contract().float32_scalar_register == "float64":
            return "double"
    return llvm_type


def _declared_span_rank(value: _Any) -> int:
    """How many axes this value has, by the same authority Fortran uses.

    `.shape` alone is not that authority: these arrays are sized at run
    time, so a rank-2 record field routinely carries an EMPTY static shape
    while its accounting states `program_abi_rank: 2`. The Fortran backend
    reads the accounting and therefore declares `t(e1, e2)` and copies the
    whole array; a backend consulting `.shape` sees a scalar.
    """
    accounting = getattr(value, "accounting", None) or {}
    return max(
        len(tuple(getattr(value, "shape", ()) or ())),
        int(accounting.get("program_abi_rank", 0) or 0),
        int(accounting.get("ssa_call_rank", 0) or 0),
    )


def _reduction_read_as_selector(operation: str, instruction: _Any) -> str | None:
    """Why a ``max``/``min`` reduction must not reach the elementwise table.

    Program: ``y.max(axis=0)`` over a (2, 3) span returned row 0 (the
    reduced axis read as a second operand of ``maxnum``), and ``max(y)`` of
    a (2, 3) span raised IndexError in the binary template.  Rule: a
    ``max``/``min`` that names an axis, or reduces ONE operand to an array,
    is a reduction this emitter has no array spelling for; Python's builtin
    ``max`` of a rank-2 tensor raises outright.
    """

    if str(operation).casefold() not in {"max", "min"}:
        return None
    result = instruction.res
    if result is None or not tuple(result.shape or ()):
        return None
    attributes = instruction.attributes or {}
    if attributes.get("axis") is not None or attributes.get("dim") is not None:
        return (
            f"{operation} over an axis has no LLVM array spelling; "
            "only whole-array reductions are emitted"
        )
    if len(instruction.args) == 1:
        return (
            f"{operation} of one operand into an array is a reduction, not "
            "an elementwise selector (builtin max/min of a rank-2 tensor "
            "raises in Python)"
        )
    return None


def _runtime_sized_span(value: _Any) -> bool:
    """A span that states its rank but not its extents (they arrive with the
    call): ``program_abi_rank > 0`` over an empty static shape."""

    return (
        value is not None
        and not tuple(getattr(value, "shape", ()) or ())
        and _declared_span_rank(value) > 0
    )


def _elementwise_extent_operand(instruction: _Any) -> _Any:
    """The operand whose runtime extents an elementwise result takes.

    The planner's elementwise law states a runtime-sized result only when its
    span operands are runtime-sized spans of the result's rank and the rest
    are rank-0 scalars.  The first such operand is the result's extent
    source; every other span operand must agree with it at run time.
    Returns None for anything else (a static result, a non-elementwise op).
    """

    result = getattr(instruction, "res", None)
    if not _runtime_sized_span(result):
        return None
    operation = str(instruction.op)
    operation = TENSOR_OPERATION_SCALAR_SPELLING.get(
        operation.casefold(), operation,
    )
    if scalar_likeness(operation) is None:
        return None
    rank = _declared_span_rank(result)
    return next((
        argument for argument in instruction.args
        if _runtime_sized_span(argument)
        and _declared_span_rank(argument) == rank
    ), None)


def _span_element_count(
    function_name: str,
    value: _Any,
    tag: str,
    body: list,
    public_span_value: _Any,
    module_extent_slot: _Any,
    descriptor_count: _Any = None,
) -> str | None:
    """An i32 register (or literal) holding this span's element count.

    Static extents fold to a literal; dynamic ones are measured from the
    artifact's own extents vector, the same mechanism multi-axis addressing
    already uses. Returns None when neither is available, so the caller can
    refuse rather than invent a size.
    """
    static = tuple(getattr(value, "shape", ()) or ())
    rank = _declared_span_rank(value)
    if static and all(isinstance(item, int) for item in static):
        total = 1
        for extent in static:
            total *= int(extent)
        return str(total)
    public_id = public_span_value(function_name, int(value.id))
    if public_id is None or not rank:
        # Program: declared Sum(f(k, x), (k, 1, n)). Its index axis is
        # ``arange(count)`` over a count computed in the program, so no
        # program parameter's extents vector states it. Its dynamic tensor
        # descriptor does: the exact element-count SSA value. Read that.
        if descriptor_count is not None and rank:
            return descriptor_count(value, tag, body)
        return None
    running: str | None = None
    for axis in range(rank):
        slot = module_extent_slot(public_id, axis)
        address = f"%ew.extent.addr.{tag}.{axis}"
        register = f"%ew.extent.{tag}.{axis}"
        body.append(
            f"  {address} = getelementptr i32, ptr %extents, i64 {slot}"
        )
        body.append(f"  {register} = load i32, ptr {address}, align 4")
        if running is None:
            running = register
        else:
            product = f"%ew.extent.prod.{tag}.{axis}"
            body.append(f"  {product} = mul i32 {running}, {register}")
            running = product
    return running


def _value_element_count(value: _Any) -> int:
    from math import prod

    aggregate = tuple(
        (getattr(value, "accounting", {}) or {}).get(
            "ssa_aggregate_outputs", ()
        )
    )
    if aggregate:
        return len(aggregate)
    shape = tuple(getattr(value, "shape", ()) or ())
    return max(1, int(prod(map(int, shape)))) if shape else 1


def _internal_call_closure(
    module: _IRModule, root: str,
) -> tuple[tuple[str, ...], set[str]]:
    """Repository functions (module order) and authored kernel leaves.

    Which calls are edges is this backend's policy -- a callee with an
    authored kernel signature is a leaf, not an edge -- but the ORDER of
    the result is the module's own, via ``IRModule.reachable_functions``.
    """

    kernels: set[str] = set()

    def follow(instruction: _Any) -> str | None:
        callee = instruction.attributes.get("callee")
        if callee is None:
            return None
        symbol = str(callee)
        target = module.functions.get(symbol)
        if target is not None and target.metadata.get("llvm_piece"):
            # An LLVM piece is called by its exported entry and its module
            # is linked in whole; its SSA body is a signature, not an edge.
            return None
        try:
            _kernel_signature(symbol)
        except (KeyError, ValueError):
            return symbol if symbol in module.functions else None
        kernels.add(symbol)
        return None

    return module.reachable_functions(str(root), follow_call=follow), kernels


def _piece_symbols(module: _IRModule) -> dict[str, dict]:
    """Function name -> llvm_piece record for every linked LLVM piece."""

    return {
        name: dict(function.metadata["llvm_piece"])
        for name, function in module.functions.items()
        if function.metadata.get("llvm_piece")
    }


_PIECE_SYMBOL = _re.compile(r"@([A-Za-z_$.-][\w$.-]*)\s*\(")


def _piece_module_parts(llvm_ir: str) -> tuple[dict[str, str], dict[str, str]]:
    """A piece module's ``declare`` lines and ``define`` blocks, by symbol.

    The module header (source_filename, datalayout, triple) is the host's to
    write once; only the functions travel.
    """

    declarations: dict[str, str] = {}
    definitions: dict[str, str] = {}
    lines = llvm_ir.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("declare "):
            match = _PIECE_SYMBOL.search(line)
            if match:
                declarations[match.group(1)] = line
            index += 1
            continue
        if line.startswith("define "):
            match = _PIECE_SYMBOL.search(line)
            block = [line]
            index += 1
            while index < len(lines) and lines[index] != "}":
                block.append(lines[index])
                index += 1
            block.append("}")
            index += 1
            if match:
                definitions[match.group(1)] = chr(10).join(block)
            continue
        index += 1
    return declarations, definitions


from .hierarchical_plan import (  # noqa: E402
    TENSOR_OPERATION_SCALAR_SPELLING,
    is_predicate_operation,
)


def _emit_repository_call_module(
    module: _IRModule,
    function_name: str,
    *,
    entry_name: str,
    text_sink: bool,
    watch: _Sequence[int] = (),
    history: int = 0,
) -> "LLVMFunctionArtifact":
    """Emit a repository-SSA call closure with a pointer-only internal ABI.

    Every internal function receives one pointer per SSA argument followed by
    one pointer per result.  Aggregate call results remain explicit arrays of
    pointers, so the repository's GetElementPtr/Load projections retain their
    meaning without flattening or call-site substitution.
    """

    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        extract_llvm_declaration,
        extract_llvm_function,
    )

    # Plan 100, 4.3: each unit of text is posted beside the append that
    # holds it, on the module's attached book (never the ambient one); the
    # text itself is untouched.
    from .concordance_declarations import (
        EMISSION_LLVM, LLVM_NOALIAS_ANNOTATION, ArtifactPart, Backend,
        FUNCTION_TEXT_PENDING, VALUE_WITHOUT_IDENTITY_CELL, UnitKind,
    )
    from .emission_concordance import (
        ArtifactEmission, call_demands, calling_units, emission_book,
        emission_recorder, kernel_source_cell, piece_source_cell,
        post_artifact_part, post_program_abi_field_slots, value_cell,
    )

    emission = emission_book(module, "_emit_repository_call_module")
    recorders: dict[str, _Any] = {}
    # SSA exception record operators: their literal type/message texts are
    # module constants (one per distinct text), and any such operator links
    # turing_validation_runtime exactly as the C lane does.
    exception_texts: dict[str, str] = {}
    exception_globals: list[str] = []
    exception_runtime_used = False

    reachable, kernels_used = _internal_call_closure(module, function_name)
    piece_records = _piece_symbols(module)
    from .shell_external_references import (
        external_reference_thunk_symbol, llvm_binary_reference_plan, llvm_entropy_plan,
    )

    external_thunks = {}
    for piece in piece_records.values():
        for thunk in piece.get("external_reference_thunks", ()):
            previous = external_thunks.setdefault(thunk["symbol"], thunk)
            if previous != thunk:
                raise ValueError("conflicting linked LLVM external reference thunks")
    entropy_plan = None
    # Declared externals (``external_functions``): runtime-slot leaves called
    # through the slot table this module exports and the host fills at load.
    from .external_functions import (
        external_slot_rows, llvm_slot_call, llvm_slot_runtime,
        lowered_external_call_cells, runtime_slot_functions,
    )

    slot_functions = runtime_slot_functions(module, tuple(piece_records))
    external_slot_index = {fn: index for index, fn in enumerate(slot_functions)}
    linked_pieces: dict[str, str] = {}
    shortfalls: list[LLVMEmissionShortfall] = []
    from .ir_identities import precision_backend_shortfalls
    shortfalls.extend(
        LLVMEmissionShortfall(
            item["function"], "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]),
        )
        for item in precision_backend_shortfalls(module, "llvm", reachable)
    )

    values_by_function: dict[str, dict[int, _Any]] = {}
    for name in reachable:
        function = module.functions[name]
        values: dict[int, _Any] = {int(value.id): value for value in function.args}
        for block in function.blocks.values():
            for instruction in block.instrs:
                for value in instruction.args:
                    current = values.get(int(value.id))
                    if current is None or (
                        not tuple(getattr(current, "shape", ()) or ())
                        and tuple(getattr(value, "shape", ()) or ())
                    ):
                        values[int(value.id)] = value
                if instruction.res is not None:
                    value = instruction.res
                    current = values.get(int(value.id))
                    if current is None or (
                        not tuple(getattr(current, "shape", ()) or ())
                        and tuple(getattr(value, "shape", ()) or ())
                    ):
                        values[int(value.id)] = value
        values_by_function[name] = values

    # Determine which aggregate projections are actually consumed.  This
    # shrinks planned-region ABIs and removes descriptor getters made dead by
    # structural specialization before target emission.
    aggregate_output_positions: dict[str, list[int]] = {}
    aggregate_output_ids: dict[str, list[int]] = {}
    aggregate_output_values: dict[str, dict[int, _Any]] = {}
    aggregate_escapes_whole: set[tuple[str, int]] = set()
    aggregate_positions: dict[tuple[str, int], tuple[int, ...]] = {}
    for caller_name in reachable:
        function = module.functions[caller_name]
        uses: dict[int, int] = {}
        instructions = [
            instruction
            for block in function.blocks.values()
            for instruction in block.instrs
        ]
        for instruction in instructions:
            for argument in instruction.args:
                uses[int(argument.id)] = uses.get(int(argument.id), 0) + 1
        for instruction in instructions:
            if (
                instruction.op not in {"Call", "call"}
                or instruction.res is None
                or instruction.attributes.get("result_convention")
                != "ssa.aggregate"
            ):
                continue
            callee = str(instruction.attributes.get("callee") or "")
            declared = tuple(map(
                int, instruction.attributes.get("output_ids", ())
            ))
            declared_positions = tuple(map(
                int,
                instruction.attributes.get(
                    "output_positions", range(len(declared))
                ),
            ))
            declared_slots = tuple(map(
                int,
                instruction.attributes.get(
                    "output_slots", range(len(declared))
                ),
            ))
            declared_callee_ids = tuple(map(
                int,
                instruction.attributes.get("callee_output_ids", declared),
            ))
            live_positions: list[int] = []
            address_position: dict[int, int] = {}
            projected_values: dict[int, _Any] = {}
            for follower in instructions:
                if (
                    follower.op in {"GetElementPtr", "getelementptr"}
                    and follower.res is not None
                    and follower.args
                    and int(follower.args[0].id) == int(instruction.res.id)
                ):
                    position = follower.attributes.get("aggregate_index")
                    if position is not None:
                        address_position[int(follower.res.id)] = int(position)
                elif (
                    follower.op in {"Load", "load"}
                    and follower.res is not None
                    and follower.args
                    and int(follower.args[0].id) in address_position
                    and uses.get(int(follower.res.id), 0) > 0
                ):
                    projected_position = address_position[int(follower.args[0].id)]
                    live_positions.append(projected_position)
                    projected_values[projected_position] = follower.res
            consumed_whole = any(
                follower is not instruction
                and follower.op not in {"GetElementPtr", "getelementptr"}
                and any(
                    is_storage_view(argument, instruction.res)
                    for argument in follower.args
                )
                for follower in instructions
            )
            # The authored program declares these outputs; ALL of them are
            # published.  Shrinking the ABI to a use-count snapshot created
            # a 7-of-11 pairing problem every later pass tripped over -- a
            # dead output costs one store to a cell nobody reads, which is
            # nothing.  Removal belongs to the planner's proof, never to an
            # emitter-local count.
            selected = declared_positions
            if consumed_whole:
                aggregate_escapes_whole.add(
                    (caller_name, int(instruction.res.id))
                )
            aggregate_positions[(caller_name, int(instruction.res.id))] = selected
            if callee in reachable and declared:
                existing = aggregate_output_positions.setdefault(callee, [])
                existing_ids = aggregate_output_ids.setdefault(callee, [])
                typed = aggregate_output_values.setdefault(callee, {})
                for selected_index, position in enumerate(selected):
                    slot = declared_slots[selected_index]
                    caller_id = declared[selected_index]
                    callee_id = declared_callee_ids[selected_index]
                    if slot not in existing:
                        existing.append(slot)
                        existing_ids.append(callee_id)
                    value = projected_values.get(position)
                    if value is None:
                        value = values_by_function[caller_name].get(
                            caller_id
                        )
                    if value is not None:
                        typed[callee_id] = value

    # Which of a callee's OWN formal parameters does its body treat as a
    # pointer TABLE (a `ptr[N]` of other buffers' addresses), rather than a
    # single tensor/scalar buffer? A parameter is unpacked this way when the
    # callee's own instructions GetElementPtr off it at a nonzero constant
    # offset (offset 0 is indistinguishable from ordinary single-value
    # indexing, so it is not by itself evidence of aggregate use) AND the
    # loaded slot is then used as an ADDRESS. Both halves matter: a flat
    # array indexed at a compile-time-constant offset -- the shape every
    # size-specialized kernel takes once its strides are baked -- produces
    # the same GEP+Const, but what it loads is a NUMBER that flows into
    # arithmetic, never a pointer that gets dereferenced. This is a purely
    # structural, callee-local fact -- independent of any one call site --
    # used below to check that whoever calls in with that position actually
    # built a table there.
    def _gep_result_is_dereferenced(
        callee_function: _Any, gep_result_id: int
    ) -> bool:
        loaded = [
            instruction.res
            for block in callee_function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Load", "load"}
            and instruction.args
            and int(instruction.args[0].id) == gep_result_id
            and instruction.res is not None
        ]
        if not loaded:
            return False
        # A table slot holds another buffer's ADDRESS, so loading it yields
        # a whole tensor -- a NON-scalar value whose storage is the loaded
        # pointer (measured: the MSE-family unpacks load (2,2)/(2,)/(3,2)
        # values). A flat array indexed at a constant offset loads a single
        # NUMBER (shape ()) that flows into arithmetic.
        if any(tuple(value.shape or ()) != () for value in loaded):
            return True
        loaded_ids = {int(value.id) for value in loaded}
        for block in callee_function.blocks.values():
            for instruction in block.instrs:
                if not instruction.args:
                    continue
                if (
                    instruction.op in {
                        "GetElementPtr", "getelementptr", "Load", "load",
                    }
                    and int(instruction.args[0].id) in loaded_ids
                ):
                    return True
                if (
                    instruction.op in {"Store", "store"}
                    and len(instruction.args) == 2
                    and int(instruction.args[1].id) in loaded_ids
                ):
                    return True
        return False

    callee_aggregate_parameter_positions: dict[str, set[int]] = {}

    def integral_offset(value: _Any) -> int | None:
        """Return an exact integral selector without coercing other records."""

        try:
            return int(_operator.index(value))
        except TypeError:
            return None

    def positive_integral_offset(value: _Any) -> bool:
        """Whether a constant is an addressable aggregate slot ordinal."""

        offset = integral_offset(value)
        return offset is not None and offset >= 1

    for callee_name in reachable:
        callee_function = module.functions[callee_name]
        parameter_ids = [int(parameter.id) for parameter in callee_function.args]
        if not parameter_ids:
            continue
        callee_const_values: dict[int, _Any] = {}
        for block in callee_function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op in {"Const", "const"}
                    and instruction.res is not None
                ):
                    callee_const_values[int(instruction.res.id)] = (
                        instruction.attributes.get("value")
                    )
        positions: set[int] = set()
        for block in callee_function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.op not in {"GetElementPtr", "getelementptr"}
                    or not instruction.args
                ):
                    continue
                base_id = int(instruction.args[0].id)
                if base_id not in parameter_ids:
                    continue
                offset = instruction.attributes.get("aggregate_index")
                if offset is None and len(instruction.args) > 1:
                    # No explicit aggregate_index: a constant index operand
                    # is only evidence of TABLE unpacking when the loaded
                    # slot is itself dereferenced as an address (the memcpy
                    # -through-loaded-pointer shape this guard was built
                    # for).  A flat array indexed at a compile-time-constant
                    # offset -- which is what every size-specialized kernel
                    # produces once its strides are baked to literals --
                    # emits the same GEP+Const shape but LOADS A NUMBER,
                    # not a pointer, so it must not be classified as an
                    # aggregate parameter (that misclassification refused
                    # every size-baked nested-loop kernel).
                    constant_offset = callee_const_values.get(
                        int(instruction.args[1].id)
                    )
                    if (
                        constant_offset is not None
                        and positive_integral_offset(constant_offset)
                        and instruction.res is not None
                        and _gep_result_is_dereferenced(
                            callee_function, int(instruction.res.id)
                        )
                    ):
                        positions.add(parameter_ids.index(base_id))
                    continue
                if offset is not None and positive_integral_offset(offset):
                    positions.add(parameter_ids.index(base_id))
        if positions:
            callee_aggregate_parameter_positions[callee_name] = positions

    function_outputs: dict[str, tuple[_Any, ...]] = {}
    function_output_ret_positions: dict[str, tuple[int, ...]] = {}
    # A linked LLVM piece is not emitted, but its call sites need its
    # outputs: the piece root's Ret names them, in the artifact's order.
    for name in piece_records:
        function_outputs[name] = next((
            tuple(instruction.args)
            for block in module.functions[name].blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Ret", "ret", "Return", "return"}
        ), tuple(module.functions[name].metadata.get("declared_native_outputs", ())))
    for name in reachable:
        function = module.functions[name]
        returned = next((
            tuple(instruction.args)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.op in {"Ret", "ret", "Return", "return"}
        ), ())
        physical_returned = returned
        if len(returned) == 1:
            aggregate_ids = tuple(map(
                int,
                (returned[0].accounting or {}).get(
                    "ssa_aggregate_outputs", ()
                ),
            ))
            if aggregate_ids and all(
                value_id in values_by_function[name]
                for value_id in aggregate_ids
            ):
                physical_returned = tuple(
                    values_by_function[name][value_id]
                    for value_id in aggregate_ids
                )
        positions = aggregate_output_positions.get(name)
        if physical_returned:
            selects_positions = positions is not None and all(
                position < len(physical_returned) for position in positions
            )
            function_outputs[name] = (
                tuple(physical_returned[position] for position in positions)
                if selects_positions
                else physical_returned
            )
            # Declared output i is the Ret's argument at position
            # positions[i], not at i: the publication must read that same
            # record.  c467: make(k, m) returns (closure, k, m); the call
            # selects slots (0, 2), and reading Ret position 1 (the
            # passed-through k) for output 1 overwrote m with k, so
            # 3*5 - 5*2 came back -10 on LLVM while C returned 5.
            if selects_positions and returned is physical_returned:
                function_output_ret_positions[name] = tuple(positions)
        else:
            declared_ids = aggregate_output_ids.get(name, ())
            function_outputs[name] = tuple(
                (
                    values_by_function[name][value_id]
                    if value_id in values_by_function[name]
                    else aggregate_output_values[name][value_id]
                )
                for value_id in declared_ids
                if (
                    value_id in values_by_function[name]
                    or value_id in aggregate_output_values.get(name, {})
                )
            )

    # A source wrapper may return a callee's aggregate unchanged (the
    # canonical backward ``bw_matmul -> matmul_vjp`` shape).  Returning an
    # array of pointers to callee temporaries is not a valid native ABI: those
    # pointees die with the wrapper's stack frame.  Spell the wrapper as the
    # same multiple-output ABI as its callee, so its caller owns every output
    # buffer and no ephemeral pointer escapes.
    forwarded_aggregate_calls: dict[str, tuple[int, str]] = {}
    changed = True
    while changed:
        changed = False
        for name in reachable:
            function = module.functions[name]
            returned = next((
                tuple(instruction.args)
                for block in function.blocks.values()
                for instruction in block.instrs
                if instruction.op in {"Ret", "ret", "Return", "return"}
            ), ())
            if len(returned) != 1 or not tuple(
                (returned[0].accounting or {}).get(
                    "ssa_aggregate_outputs", ()
                )
            ):
                continue
            producer = next((
                instruction
                for block in function.blocks.values()
                for instruction in block.instrs
                if instruction.op in {"Call", "call"}
                and instruction.res is not None
                and int(instruction.res.id) == int(returned[0].id)
                and str(instruction.attributes.get("callee") or "")
                in reachable
            ), None)
            if producer is None:
                continue
            callee = str(producer.attributes["callee"])
            callee_outputs = function_outputs.get(callee, ())
            if len(callee_outputs) <= 1:
                continue
            forwarded_aggregate_calls[name] = (
                int(producer.res.id), callee,
            )
            if function_outputs.get(name) != callee_outputs:
                function_outputs[name] = callee_outputs
                changed = True

    # --- diagnostic watches ------------------------------------------------
    # Appended AFTER the output fixed point has settled, so a watch can never
    # influence what the program decided its real outputs are, and BEFORE
    # emission, so the extra slots are allocated by the ordinary path rather
    # than by a second mechanism that could disagree with it. Everything
    # downstream -- the internal signature, the public wrapper, buffer_order
    # -- then treats a watched value exactly like any other output.
    watched_ids: list[int] = []
    watch_shortfalls: list[tuple[int, str]] = []
    phi_backed: dict[int, tuple[int, ...]] = {}
    if watch:
        root_values = values_by_function.get(function_name, {})
        already = {int(value.id) for value in function_outputs[function_name]}
        root_function = module.functions[function_name]
        # A value whose storage is selected by a Phi lives in an SSA register
        # defined inside the loop, not in a frame slot, so a return-site copy
        # would reference a register that does not dominate the return --
        # which LLVM rejects, correctly. Those get a shadow frame slot at
        # emission instead (see `watch_shadows`), which is what makes a
        # loop-carried accumulator watchable at all: the slot keeps whatever
        # the phi last selected, i.e. the converged value at loop exit.
        phi_backed.update({
            int(instruction.res.id): tuple(
                int(argument.id) for argument in instruction.args
            )
            for block in root_function.blocks.values()
            for instruction in block.instrs
            if str(instruction.op) in {"Phi", "phi"}
            and instruction.res is not None
        })
        appended = []
        for raw_id in dict.fromkeys(int(item) for item in watch):
            if raw_id in already:
                # Already public. Not an error: the caller gets what they
                # asked for, and saying so beats silently doing nothing.
                watched_ids.append(raw_id)
                continue
            value = root_values.get(raw_id)
            if value is None:
                watch_shortfalls.append((
                    raw_id,
                    f"no value {raw_id} in {function_name}'s own frame; "
                    "region-local ids are a different numbering space",
                ))
                continue
            appended.append(value)
            watched_ids.append(raw_id)
        if appended:
            function_outputs[function_name] = (
                *function_outputs[function_name], *appended,
            )
    # Phi-backed watches need a frame slot of their own; see `watch_shadows`
    # at the emission site. Recorded here so emission knows which ones.
    phi_watch_ids = frozenset(
        raw_id for raw_id in watched_ids
        if raw_id in (phi_backed if watch else {})
    )
    # A history watch keeps every value the phi selected, not just the last
    # one, in a ring. A final value proves an accumulator ended wrong; only
    # the per-iteration series shows WHICH step it went wrong on, which is
    # the difference between knowing there is a bug and knowing where.
    #
    # The ring is written with `urem`, so it is branch-free and cannot run
    # off its end no matter how many iterations execute. The companion
    # counter records how many samples were taken, so a reader can tell a
    # full ring from a partly-filled one and can recover ordering when the
    # count exceeds the depth.
    history_slots: dict[int, tuple[int, int]] = {}
    if watch and history:
        depth = max(1, int(history))
        root_values = values_by_function.get(function_name, {})
        appended_history = []
        # Every watched value, not only the phi-backed ones. A phi is where a
        # loop-carried accumulator is visible, but the value that CORRUPTED it
        # is usually an ordinary result computed in the loop body, and a ring
        # on the accumulator alone can only say "it was already wrong by the
        # end". Ordinary results live in frame slots that are rewritten each
        # iteration, so they are ringed at the block terminator -- once per
        # execution of the block that defines them, which is once per
        # iteration, the same cadence the phi ring records at.
        for raw_id in sorted(watched_ids):
            value = root_values.get(raw_id)
            if value is None:
                continue
            ring_id, count_id = history_ids(raw_id)
            appended_history.append(_SSAValue(
                ring_id,
                dtype=_settled_dtype(
                    getattr(value, "dtype", None), raw_id,
                    "watched history value dtype"),
                shape=(depth,),
            ))
            appended_history.append(_SSAValue(count_id, dtype="int64"))
            history_slots[raw_id] = (ring_id, count_id)
        if appended_history:
            function_outputs[function_name] = (
                *function_outputs[function_name], *appended_history,
            )

    internal_symbols = {
        name: "__ssa_" + _re.sub(r"[^A-Za-z0-9_$.-]", "_", name)
        for name in reachable
    }
    # A fault exit leaves the whole SSA call chain (ssa_fault_exits).
    from .ssa_fault_exits import (
        fault_exit_functions as _fault_exit_functions,
        propagates_fault_after_call as _propagates_fault_after_call,
    )
    fault_exits = _fault_exit_functions(module)

    def literal(payload: _Any, llvm_type: str) -> str:
        if llvm_type == "double":
            return _double_literal(0.0 if payload is None else payload)
        if llvm_type == "float":
            # A float32 register (``float32_scalar_register="float32"``):
            # LLVM spells a ``float`` constant as the hex double of its
            # float32-exact value.
            return _float_literal(0.0 if payload is None else payload)
        if llvm_type == "i1":
            return "true" if bool(payload) else "false"
        return str(int(0 if payload is None else payload))

    # --- runtime span extents across the internal call frames ---------------
    # A rank-N span is addressed inside a region, but only the public boundary
    # knows how large the real buffer is. Resolve each internal span parameter
    # back to the public value it came from by walking the argument bindings
    # the caller already computed -- the same binding the record-field identity
    # travels on -- then measure that buffer's axis once through the artifact's
    # existing extents vector. Nothing is inferred from names or positions.
    span_origin: dict[tuple[str, int], tuple[str, int]] = {}
    shape_extent_origin: dict[
        tuple[str, int], tuple[str, int]
    ] = {}
    # Runtime-sized elementwise results: the locals among them are frames
    # allocated from their measured extents.
    elementwise_runtime_results: set[tuple[str, int]] = set()
    internal_callers: dict[str, set[str]] = {}
    for caller_name in reachable:
        caller_function = module.functions[caller_name]
        for value in (
            *tuple(caller_function.args),
            *tuple(
                instruction.res
                for block in caller_function.blocks.values()
                for instruction in block.instrs
                if instruction.res is not None
            ),
        ):
            source_id = (value.accounting or {}).get(
                "precision_extent_source_id"
            )
            if source_id is not None:
                shape_extent_origin[(
                    str(caller_name), int(value.id)
                )] = (str(caller_name), int(source_id))
        for block in module.functions[caller_name].blocks.values():
            for instruction in block.instrs:
                # A numeric Cast preserves axes. Its SSA operand is the
                # exact shape edge (also used by the C origin resolver),
                # not a new public buffer whose extents must be guessed.
                # Without this edge a planned region's local cast result
                # is unreachable from the real public span, despite its
                # source formal having an exact caller binding.
                if (instruction.op == "Cast" and instruction.res is not None
                        and instruction.args
                        and _declared_span_rank(instruction.res) > 0
                        and _declared_span_rank(instruction.args[0]) ==
                            _declared_span_rank(instruction.res)):
                    shape_extent_origin.setdefault(
                        (str(caller_name), int(instruction.res.id)),
                        (str(caller_name), int(instruction.args[0].id)),
                    )
                # A runtime-sized elementwise result has the extents of its
                # runtime-sized operand of the same rank (the planner's
                # elementwise law, ``_tensor_descriptor_rule``): that operand
                # is its exact shape edge.  The other span operands are
                # checked against it at run time where the loop is emitted.
                extent_operand = _elementwise_extent_operand(instruction)
                if extent_operand is not None:
                    elementwise_runtime_results.add(
                        (str(caller_name), int(instruction.res.id)),
                    )
                    shape_extent_origin.setdefault(
                        (str(caller_name), int(instruction.res.id)),
                        (str(caller_name), int(extent_operand.id)),
                    )
                if instruction.op != "Call":
                    continue
                callee_name = str(instruction.attributes.get("callee") or "")
                callee_function = module.functions.get(callee_name)
                if callee_function is None:
                    continue
                internal_callers.setdefault(callee_name, set()).add(caller_name)
                if len(callee_function.args) != len(instruction.args):
                    continue
                for fed, formal in zip(instruction.args, callee_function.args):
                    span_origin[(callee_name, int(formal.id))] = (
                        caller_name, int(fed.id),
                    )

    def public_span_value(name: str, value_id: int) -> int | None:
        """The root's own value id for a span reached through call frames."""

        seen: set[tuple[str, int]] = set()
        current = (str(name), int(value_id))
        root_formals = {
            int(value.id) for value in module.functions[function_name].args
        }
        while True:
            if current[0] == function_name:
                if current[1] in root_formals:
                    return current[1]
                # Program: ``(x * y).sum()`` over runtime-sized spans.  The
                # product is a region's result that the root projects under
                # the same id and feeds to the reducing region: its extents
                # are its producer's, so follow the producing region's edge.
                produced = next((
                    key for key in elementwise_runtime_results
                    if key[1] == current[1] and key[0] != function_name
                    and key in shape_extent_origin
                ), None)
                if produced is None:
                    return current[1]
                current = produced
            if current in seen:
                return None
            seen.add(current)
            origin = shape_extent_origin.get(current)
            if origin is None:
                origin = span_origin.get(current)
            if origin is None:
                return None
            current = origin

    # Functions that address a span across more than one axis need the extents
    # vector, and so does every function that calls one.
    extent_users: set[str] = {
        name for name in reachable
        for block in module.functions[name].blocks.values()
        for instruction in block.instrs
        if instruction.op in {"GetElementPtr", "getelementptr"}
        and len(instruction.args) > 2
    }
    # An elementwise operation whose result is a span expands into a loop
    # over that span's elements, and the trip count is measured from the
    # extents vector. Such a function needs %extents even when it never
    # addresses an element itself -- region_4 does exactly this: four
    # whole-array assignments and not one GetElementPtr.
    # A reduction of a runtime-sized span counts it from the extents vector.
    extent_users.update(
        name for name in reachable
        for block in module.functions[name].blocks.values()
        for instruction in block.instrs
        if instruction.args and _runtime_sized_span(instruction.args[0])
    )
    extent_users.update(
        name for name in reachable
        for block in module.functions[name].blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
        and _declared_span_rank(instruction.res) > 0
        and (scalar_likeness(TENSOR_OPERATION_SCALAR_SPELLING.get(
                str(instruction.op).casefold(), str(instruction.op),
             )) is not None
             or instruction.op in {"Cast", "CastLike", "cast_like"})
    )
    growing = True
    while growing:
        growing = False
        for callee_name in tuple(extent_users):
            for caller_name in internal_callers.get(callee_name, ()):  # noqa: B007
                if caller_name in reachable and caller_name not in extent_users:
                    extent_users.add(caller_name)
                    growing = True

    module_extent_order: list[tuple[int, str, int | None]] = []
    module_extent_slots: dict[tuple[int, str, int | None], int] = {}

    def module_extent_slot(public_id: int, axis: int) -> int:
        key = (int(public_id), "dim", int(axis))
        slot = module_extent_slots.get(key)
        if slot is None:
            slot = len(module_extent_order)
            module_extent_order.append(key)
            module_extent_slots[key] = slot
        return slot

    # (caller internal symbol or None for the wrapper, callee internal
    # symbol, actual pointer strings in position order). Collected at
    # every internal call emission; consumed by _annotate_noalias after
    # all bodies exist -- pointer STRINGS are the storage authority here,
    # value ids are not (a carried value's initial and updated ids share
    # one buffer across a call boundary; marking on ids miscompiled a
    # five-element accumulation to its last element).
    internal_call_records: list[tuple[str | None, str, tuple[str, ...]]] = []
    emitted_functions: list[str] = []
    emitted_names: list[str] = []
    from .ssa_storage_requirements import module_storage_requirements
    from .concordance_declarations import (
        TENSOR_METADATA_RESULT_BINDING, TENSOR_RUNTIME_RESHAPE_VALIDITY,
    )
    from .identity_concordance import identity_book
    from .ssa_record_return_state import function_scope_of, metadata_result_caller_value

    frame_storage_requirements = module_storage_requirements(module)
    tensor_book = identity_book(module)
    reshape_page = tensor_book.page(TENSOR_RUNTIME_RESHAPE_VALIDITY)
    returned_reshape_views = {}
    for row in reshape_page.rows():
        _scope, callee_name, view_id = row
        if callee_name == function_name or callee_name not in function_outputs:
            continue
        callee = module.functions[callee_name]
        fact = reshape_page.latest(row)
        table = module.tensor_tables.get(callee_name)
        view = None if table is None else table.by_id(view_id)
        source_id = int(fact[0])
        output_slots = tuple(
            position for position, output in enumerate(function_outputs[callee_name])
            if int(output.id) == source_id
        )
        if (
            view is not None and view.storage == "view"
            and view.alias_of == view.data_value_id == source_id
            and len(output_slots) == 1
            and any(int(value.id) == source_id for value in callee.args)
        ):
            returned_reshape_views.setdefault(callee_name, {})[output_slots[0]] = (
                int(view_id), source_id,
            )
    for name in reachable:
        function = module.functions[name]
        outputs = function_outputs[name]
        parameters = [
            *(f"ptr %arg.{index}" for index in range(len(function.args))),
            *(f"ptr %out.{index}" for index in range(len(outputs))),
            *(("ptr %extents",) if name in extent_users else ()),
        ]
        header = (
            f"define internal void @{internal_symbols[name]}"
            f"({', '.join(parameters)}) {{"
        )
        recorder = recorders[name] = emission_recorder(
            emission, function, Backend.LLVM_MODULE, stage=EMISSION_LLVM,
            symbol=internal_symbols[name],
        )
        recorder.header(header, args=(*function.args, *outputs))
        body: list[str] = []
        span = recorder.span(body)
        fused_heads: dict[int, _Any] = {}
        entry_allocas: list[str] = []
        entry_frees: list[str] = []
        pointers: dict[int, str] = {
            int(value.id): f"%arg.{index}"
            for index, value in enumerate(function.args)
        }
        formal_positions: dict[int, int] = {
            int(value.id): index
            for index, value in enumerate(function.args)
        }
        aggregate_members: dict[int, dict[int, str]] = {}
        address_members: dict[int, str] = {}
        address_slots: dict[int, str] = {}
        owned_heap_addresses: set[int] = set()
        # Dynamic tensor metadata crosses planned-region calls as ordinary SSA
        # formals.  A ``shape`` formal is an i32 span address, so a Load from
        # it reads the first extent just as a GEP-derived span address does.
        # Rank and element-count formals remain scalar cells.
        span_addresses: dict[int, str] = {
            int(value.id): pointers[int(value.id)]
            for value in function.args
            if (value.accounting or {}).get("tensor_extent_kind") == "shape"
        }
        span_address_types: dict[int, str] = {
            int(value.id): "i32"
            for value in function.args
            if (value.accounting or {}).get("tensor_extent_kind") == "shape"
        }
        span_address_unsigned: dict[int, bool] = {}
        # Element storage of a static aggregate constant read only through
        # element addresses: the payload's own scalar kind, not the
        # ``ssa.aggregate`` result's default ``double``.
        aggregate_constant_types: dict[int, str] = {}
        allocated: set[int] = set()
        output_pointer = {
            int(value.id): f"%out.{index}"
            for index, value in enumerate(outputs)
        }
        # Owned-heap tensors cross a region boundary as the C module lane
        # carries them (``ssa_c_backend``: ``owned_tensor_data_bindings``).
        # Program: declared ``Sum(k*x, (k, 1, n))`` over scalar ``n, x``
        # (owner, 2026-11-25).  Wrong record: region 4 wrote its runtime
        # ``arange`` into a private heap arena and never published it, and
        # the caller sized each runtime span result as ONE element, so the
        # consumers wrote whole spans into it and the sum read 0.0.  Rule:
        # (1) in the allocating region, the logical tensor is a view of its
        # carrier's arena and the output port is the carrier's: the Alloca
        # stores the arena address into the caller's pointer cell; (2) a
        # caller value the Call names (``output_ids``) for a callee carrier
        # (``callee_output_ids``) is one pointer cell, and every later reader
        # receives the arena it holds.
        from .ssa_storage_requirements import owned_tensor_data_bindings
        local_owned_views: dict[int, int] = {
            int(binding.tensor_id): int(binding.data_value_id)
            for binding in owned_tensor_data_bindings(module, name)
            if not binding.inherited
        }
        local_owned_carriers = set(local_owned_views.values())
        for output_index_, output_ in enumerate(outputs):
            carrier_id_ = local_owned_views.get(int(output_.id))
            if carrier_id_ is not None:
                output_pointer.pop(int(output_.id), None)
                output_pointer[carrier_id_] = f"%out.{output_index_}"
        caller_heap_cells: dict[int, str] = {}
        caller_heap_producers: dict[int, int] = {}
        for block_ in function.blocks.values():
            for instruction_ in block_.instrs:
                callee_name_ = str(instruction_.attributes.get("callee") or "")
                if (instruction_.op != "Call" or callee_name_ not in module.functions
                        or callee_name_ == name):
                    continue
                caller_ids_ = tuple(map(int, instruction_.attributes.get(
                    "output_ids", ()) or ()))
                callee_ids_ = tuple(map(int, instruction_.attributes.get(
                    "callee_output_ids", ()) or ()))
                if not caller_ids_ or len(caller_ids_) != len(callee_ids_):
                    continue
                callee_carriers_ = {
                    int(binding.data_value_id)
                    for binding in owned_tensor_data_bindings(module, callee_name_)
                    if not binding.inherited
                }
                for slot_, (caller_id_, callee_id_) in enumerate(zip(caller_ids_, callee_ids_)):
                    reshape_ = returned_reshape_views.get(callee_name_, {}).get(slot_)
                    if reshape_ is not None:
                        view_id_, source_id_ = reshape_
                        result_cell_ = tensor_book.latest_ref(TENSOR_METADATA_RESULT_BINDING, (
                            function_scope_of(function), int(instruction_.res.id),
                            callee_name_, view_id_,
                        ))
                        projected_ = metadata_result_caller_value(
                            module, function, instruction_, result_cell_, book=tensor_book,
                        )
                        if (callee_id_ != source_id_ or projected_ is None
                                or projected_[0] != caller_id_):
                            shortfalls.append(LLVMEmissionShortfall(
                                name, "Call", "reshape view has no exact caller storage binding",
                            ))
                            continue
                    if callee_id_ in callee_carriers_ or reshape_ is not None:
                        caller_heap_cells[caller_id_] = f"%heapcell.{caller_id_}"
                        caller_heap_producers[caller_id_] = id(instruction_)
        heap_view_loads = [0]
        current_instruction: list = [None]
        for heap_cell_ in caller_heap_cells.values():
            entry_allocas.append(f"  {heap_cell_} = alloca ptr, i64 1, align 8")
            entry_allocas.append(f"  store ptr null, ptr {heap_cell_}, align 8")

        def heap_arena(cell: str, value_id: int) -> str:
            """The arena address a pointer cell holds, loaded where it is read."""
            heap_view_loads[0] += 1
            register = f"%heap.view.{value_id}.{heap_view_loads[0]}"
            body.append(f"  {register} = load ptr, ptr {cell}, align 8")
            return register
        # A watched value whose storage is a Phi register cannot be copied at
        # the return -- the register does not dominate it. Give it a slot in
        # the entry frame (which dominates everything) and copy the phi's
        # CONTENT into that slot each time the phi executes. The slot then
        # holds whatever the phi last selected, which for a loop-carried
        # accumulator is exactly its converged value at loop exit.
        watch_shadows: dict[int, str] = {}
        if name == function_name:
            for watched_id in sorted(phi_watch_ids):
                watched_value = values_by_function[name].get(watched_id)
                if watched_value is None:
                    continue
                llvm_type = _value_llvm_type(watched_value)
                count = _value_element_count(watched_value)
                slot = f"%watch.{watched_id}"
                _frame_slot(slot, llvm_type, count, entry_allocas, entry_frees)
                watch_shadows[watched_id] = slot
        # The ring and its counter are ordinary outputs, so they already have
        # %out slots; bind them by id here so the phi capture can address them.
        history_pointers: dict[int, tuple[str, str, int]] = {}
        if name == function_name and history_slots:
            depth = max(1, int(history))
            for watched_id, (ring_id, count_id) in history_slots.items():
                ring_pointer = output_pointer.get(ring_id)
                count_pointer = output_pointer.get(count_id)
                if ring_pointer is None or count_pointer is None:
                    continue
                history_pointers[watched_id] = (
                    ring_pointer, count_pointer, depth,
                )

        # Which ordinary (non-phi) history values each block defines. Phis are
        # excluded because the phi path already rings them at the phi itself.
        history_by_block: dict[str, list[int]] = {}
        if history_pointers:
            for block_name_, block_ in function.blocks.items():
                for instruction_ in block_.instrs:
                    if instruction_.res is None:
                        continue
                    if str(instruction_.op) in {"Phi", "phi"}:
                        continue
                    result_id_ = int(instruction_.res.id)
                    if result_id_ in history_pointers:
                        history_by_block.setdefault(
                            str(block_name_), [],
                        ).append(result_id_)

        def descriptor_element_count(
            value: _Any, label: str, lines: list, *, at_entry: bool = False,
        ) -> str | None:
            """The span's runtime element count from its dynamic descriptor.

            ``tensor_ssa_lowering`` gives a runtime-sized span a dynamic
            descriptor whose element count is an exact int32 SSA value (a
            metadata formal across a region call, or the local value that
            computed it). In the entry frame only a formal is defined.
            """

            table = (getattr(module, "tensor_tables", {}) or {}).get(name)
            descriptor = None if table is None else table.by_id(int(value.id))
            if (descriptor is None or descriptor.metadata_state != "dynamic"
                    or descriptor.element_count_value_id is None):
                return None
            count_id = int(descriptor.element_count_value_id)
            count_value = values_by_function.get(name, {}).get(count_id)
            if at_entry:
                if count_id not in formal_positions:
                    return None
                address = pointers[count_id]
            elif count_id in pointers:
                address = pointers[count_id]
            elif count_value is not None:
                address = pointer(count_value)
            else:
                return None
            register = f"%dcount.{label}"
            lines.append(f"  {register} = load i32, ptr {address}, align 4")
            return register

        def pointer(value: _Any) -> str:
            value_id = int(value.id)
            heap_cell = caller_heap_cells.get(value_id)
            if heap_cell is not None:
                # The producing Call writes the arena address into the cell;
                # every other reader receives the arena.
                if id(current_instruction[0]) == caller_heap_producers[value_id]:
                    return heap_cell
                return heap_arena(heap_cell, value_id)
            carrier_id = local_owned_views.get(value_id)
            if carrier_id is not None:
                carrier = values_by_function.get(name, {}).get(carrier_id)
                if carrier is not None:
                    return heap_arena(pointer(carrier), value_id)
            known = pointers.get(value_id)
            if known is not None:
                return known
            known = output_pointer.get(value_id)
            if known is not None:
                pointers[value_id] = known
                return known
            llvm_type = _value_llvm_type(value)
            count = _value_element_count(value)
            register = f"%value.{value_id}"
            # Program: ``len(f"v={int(x)}")`` in a callee (c62, lane E).
            # Wrong record: compiler-frame storage this function owns (the
            # f-string's glyph-token arena) was sized by its SSA shape, one
            # cell, while its literal glyphs wrote two; the second store
            # overran the stack frame and the process died.  Rule: as in
            # the C lane's activation arrays, owned frame storage takes the
            # solved storage requirement and starts zeroed.
            owned_frame = (
                str((value.accounting or {}).get("compiler_frame_storage") or "")
                == str(name)
            )
            if owned_frame:
                requirement = frame_storage_requirements.get(name, {}).get(value_id)
                if requirement is not None and requirement.element_count is not None:
                    count = max(count, int(requirement.element_count))
            if value_id not in allocated and (
                (str(name), value_id) in elementwise_runtime_results
                # A region's runtime-sized span result, projected here and
                # fed on to its consumer (``(x * y).sum()``).
                or (_runtime_sized_span(value) and any(
                    key[1] == value_id and key[0] != str(name)
                    for key in elementwise_runtime_results
                ))
            ):
                # Program: ``x + y * 2.0`` over runtime-sized rank-2 spans.
                # Wrong record: the intermediate ``y * 2.0`` is a local span
                # with no static extents, so its frame slot was one element
                # and every row of the loop overwrote it (LLVM returned
                # x + 2*y[-1]).  Rule: a runtime-sized local is allocated
                # from its own runtime extents, measured in the entry frame;
                # one with no measurable origin is refused.
                runtime_count = _span_element_count(
                    name, value, f"frame.{value_id}", entry_allocas,
                    public_span_value, module_extent_slot,
                    lambda counted, label, lines: descriptor_element_count(
                        counted, label, lines, at_entry=True,
                    ),
                )
                if runtime_count is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, "frame",
                        f"runtime-sized local %t{value_id} has no measurable "
                        "extents; refusing a one-element frame slot",
                    ))
                else:
                    width = _LLVM_TYPE_BYTES.get(str(llvm_type), 8)
                    entry_allocas.append(
                        f"  %frame.bytes.{value_id} = mul i64 "
                        f"{width}, %frame.count64.{value_id}"
                    )
                    entry_allocas.insert(
                        len(entry_allocas) - 1,
                        f"  %frame.count64.{value_id} = sext i32 "
                        f"{runtime_count} to i64",
                    )
                    entry_allocas.append(
                        f"  {register} = call ptr @malloc("
                        f"i64 %frame.bytes.{value_id})"
                    )
                    entry_frees.append(f"  call void @free(ptr {register})")
                allocated.add(value_id)
            if value_id not in allocated:
                _frame_slot(register, llvm_type, count, entry_allocas, entry_frees)
                if owned_frame:
                    entry_allocas.append(
                        f"  call void @llvm.memset.p0.i64(ptr {register}, i8 0, "
                        f"i64 {count * _LLVM_TYPE_BYTES.get(str(llvm_type), 8)}, i1 false)"
                    )
                allocated.add(value_id)
            pointers[value_id] = register
            return register

        # Same-block register reuse, keyed by SLOT NAME, not value id. The
        # storage design composes operations in place over pre-allotted pool
        # slots, so two value ids may legitimately view one slot (a carried
        # value read under one id and rewritten under another); the slot name
        # is the one honest currency for "same storage". A slot's key holds
        # the register (or literal) known to be its current content; a store
        # to that slot replaces its key, so an in-place write is coherent by
        # construction and every OTHER key stays valid. The stores themselves
        # always still happen -- slot contents, the ABI, watches and the
        # in-place discipline are byte-identical; only redundant loads
        # evaporate. Cacheable keys are the static scalar homes (%value.N,
        # %out.N, %arg.N); loads through phi-selected pointers or span/array
        # addresses are never cached (dynamic targets). All keys drop at
        # every scheduled block label (no cross-block dominance question can
        # arise), at every call (a callee may write caller storage through
        # the pointer ABI), and at every scatter Store (array writes stay
        # ordered against every read).
        # The "prove" work contract turns reuse off wholesale: every read
        # comes from real storage, which is the shape two backends are
        # diffed over value by value.
        from .work_contract import active_contract

        _reuse_registers = active_contract().register_reuse
        register_cache: dict[str, tuple[str, str]] = {}
        _CACHEABLE_SLOT = ("%value.", "%out.", "%arg.")

        def convert_loaded(
            loaded: str, source_type: str, wanted: str, tag: str,
            *, source_unsigned: bool = False, target_unsigned: bool = False,
        ) -> str:
            """Convert one exact physical scalar, preserving its signedness."""
            if source_type == wanted:
                return loaded
            converted = f"%convert.{tag}"
            if source_type in _NARROW_FLOAT_LLVM_TYPES:
                # The widened register and the recursive conversion's own
                # register (``%convert.{tag}.wide``) must be distinct names:
                # both were ``%convert.{tag}.wide`` ("multiple definition of
                # local value") once float32 scalars were held as ``float``
                # (``float32_scalar_register="float32"``).
                widened = f"{converted}.f64"
                body.append(f"  {widened} = fpext {source_type} {loaded} to double")
                return convert_loaded(widened, "double", wanted, f"{tag}.wide",
                                      target_unsigned=target_unsigned)
            if wanted in _NARROW_FLOAT_LLVM_TYPES:
                narrow = convert_loaded(loaded, source_type, "double", f"{tag}.n",
                                        source_unsigned=source_unsigned)
                body.append(f"  {converted} = fptrunc double {narrow} to {wanted}")
                return converted
            if wanted == "i1":
                zero = "0.0" if source_type == "double" else "0"
                comparison = "fcmp une" if source_type == "double" else "icmp ne"
                body.append(f"  {converted} = {comparison} {source_type} {loaded}, {zero}")
                return converted
            if wanted == "double" and source_type in _INTEGER_LLVM_TYPES:
                opcode = "uitofp" if source_unsigned or source_type == "i1" else "sitofp"
            elif wanted in _INTEGER_LLVM_TYPES and source_type == "double":
                opcode = "fptoui" if target_unsigned else "fptosi"
            elif wanted in _INTEGER_LLVM_TYPES and source_type in _INTEGER_LLVM_TYPES:
                opcode = ("trunc" if int(wanted[1:]) < int(source_type[1:])
                          else "zext" if source_unsigned or source_type == "i1" else "sext")
            else:
                raise ValueError(f"unsupported exact LLVM scalar conversion {source_type} -> {wanted}")
            body.append(f"  {converted} = {opcode} {source_type} {loaded} to {wanted}")
            return converted

        def load_as(value: _Any, wanted: str, tag: str, *, target_unsigned: bool = False) -> str:
            slot_home = pointer(value)
            cached = (
                register_cache.get(slot_home) if _reuse_registers else None
            )
            if cached is not None:
                loaded, source_type = cached
            else:
                source_type = _value_llvm_type(value)
                loaded = f"%load.{tag}"
                body.append(
                    f"  {loaded} = load {source_type}, ptr {slot_home}, "
                    f"align {_align(source_type)}"
                )
                if _reuse_registers and slot_home.startswith(_CACHEABLE_SLOT):
                    register_cache[slot_home] = (loaded, source_type)
            return convert_loaded(loaded, source_type, wanted, tag,
                                  source_unsigned=_unsigned_value(value),
                                  target_unsigned=target_unsigned)

        def scalar_pointer_receipt(value):
            # Native pointer VALUE, not an aggregate/address alias. The
            # physical ledger, not ptr spelling alone, owns this distinction.
            if _value_llvm_type(value) != "ptr" or tuple(value.shape or ()):
                return False
            from .concordance_declarations import SSA_VALUE, SSAValueFact
            from .ssa_record_return_state import function_scope_of
            book = (getattr(module, "metadata", {}) or {}).get("identity_book")
            cell = (None if book is None else book.latest_ref(
                SSA_VALUE, (function_scope_of(function), int(value.id))))
            fact = (None if cell is None else book.page(SSA_VALUE).cell(cell.row, cell.column))
            return (isinstance(fact, SSAValueFact) and fact.physical_dtype == "ptr"
                    and fact.storage == "scalar" and fact.rank == 0
                    and tuple(fact.shape or ()) == () and not fact.arena)

        scheduled_instructions = [
            (block_name, instruction)
            for block_name, block in function.blocks.items()
            for instruction in block.instrs
        ]
        # Span/reference identity is shared storage; scalar SSA identity is a
        # value. Include ranked call occurrences, not only result.shape (a
        # dynamic heap span's static shape is empty), then follow exact Phi
        # edges so a reference never becomes a one-element snapshot.
        reference_ids = {
            int(value.id)
            for value in (*function.args, *(
                value for _block, item in scheduled_instructions
                for value in (*item.args, *((item.res,) if item.res is not None else ()))
            ))
            if _declared_span_rank(value) > 0 or _value_llvm_type(value) == "ptr"
            or (value.accounting or {}).get("sequence_arena")
            # Untyped IndexedStore loops also prove an arena identity. Taking
            # a scalar snapshot of rotate's a-phi allocated one double, then
            # nested row indexing wrote past it. The control builder already
            # posted the storage backedge proof; carry that reference through
            # the existing Phi dependency cone even without static extents.
            or (value.accounting or {}).get("ssa_storage_identity_backedge")
        }
        phi_dependents: dict[int, list[int]] = {}
        for _block, item in scheduled_instructions:
            if item.op in {"Phi", "phi"} and item.res is not None:
                for value in item.args:
                    phi_dependents.setdefault(int(value.id), []).append(int(item.res.id))
        frontier = list(reference_ids)
        while frontier:
            for result_id in phi_dependents.get(frontier.pop(), ()):
                if result_id not in reference_ids:
                    reference_ids.add(result_id)
                    frontier.append(result_id)
        scalar_phi_ids = {
            int(item.res.id)
            for _block, item in scheduled_instructions
            if item.op in {"Phi", "phi"} and item.res is not None
            and int(item.res.id) not in reference_ids
        }
        # Phi registers must be visible to every block regardless of render
        # order: a loop exit may render before a nested header (dict order),
        # and an outer phi's latch operand references the inner phi.  Left
        # unregistered, pointer() fabricated a dead alloca for the
        # not-yet-rendered phi and cached it -- the outer phi then read a
        # cell nothing ever wrote, which zeroed every nested carried
        # reduction.  LLVM accepts forward references; pre-register them all.
        for _block_name, instruction in scheduled_instructions:
            if (
                str(instruction.op) in {"Phi", "phi"}
                and instruction.res is not None
            ):
                phi_id = int(instruction.res.id)
                if phi_id in scalar_phi_ids:
                    home = f"%phi.value.{phi_id}"
                    _frame_slot(home, _value_llvm_type(instruction.res), 1, entry_allocas, entry_frees)
                    pointers[phi_id] = home
                else:
                    pointers[phi_id] = f"%phi.{phi_id}"
        # A dead unpack pair -- GEP(aggregate_index) plus the Load of its
        # address whose result nothing consumes -- reads a slot the callee
        # never publishes (only live positions have out cells).  Skip both;
        # a CONSUMED projection without a member stays a named shortfall.
        function_use_counts: dict[int, int] = {}
        # Scalar constants by value id, for the fused elementwise lanes: a
        # repository call's element count, opcode and direction are Const
        # operands, constant at the call site even though the generic call
        # path renders them through memory cells.
        fused_constants: dict[int, str] = {}
        fused_handled: set[int] = set()
        fused_groups = 0
        for _pre_block, pre_instruction in scheduled_instructions:
            if (
                str(pre_instruction.op) == "Const"
                and pre_instruction.res is not None
                and pre_instruction.attributes.get("constant") is not None
                and not isinstance(
                    pre_instruction.attributes.get("constant"), (tuple, list))
            ):
                fused_constants[int(pre_instruction.res.id)] = str(
                    pre_instruction.attributes["constant"])
            for argument in pre_instruction.args:
                function_use_counts[int(argument.id)] = (
                    function_use_counts.get(int(argument.id), 0) + 1
                )
        dead_unpack_results: set[int] = set()
        address_consumers: dict[int, list[_Any]] = {}
        for _pre_block, pre_instruction in scheduled_instructions:
            if (
                str(pre_instruction.op) in {"Load", "load"}
                and pre_instruction.args
                and pre_instruction.res is not None
            ):
                address_consumers.setdefault(
                    int(pre_instruction.args[0].id), []
                ).append(pre_instruction)
        for _pre_block, pre_instruction in scheduled_instructions:
            if (
                str(pre_instruction.op) in {"GetElementPtr", "getelementptr"}
                and pre_instruction.res is not None
                and pre_instruction.attributes.get("aggregate_index")
                is not None
            ):
                gep_result = int(pre_instruction.res.id)
                paired_loads = address_consumers.get(gep_result, ())
                if all(
                    function_use_counts.get(int(load.res.id), 0) == 0
                    for load in paired_loads
                    if load.res is not None
                ) and function_use_counts.get(gep_result, 0) == len(
                    tuple(paired_loads)
                ):
                    dead_unpack_results.add(gep_result)
                    dead_unpack_results.update(
                        int(load.res.id)
                        for load in paired_loads
                        if load.res is not None
                    )
        projection_values: dict[int, dict[int, _Any]] = {}
        projection_addresses: dict[int, tuple[int, int]] = {}
        constant_values = {
            int(projected.res.id): (
                projected.attributes.get("constant")
                if projected.attributes.get("constant") is not None
                else projected.attributes.get("value")
            )
            for _block_name, projected in scheduled_instructions
            if projected.op == "Const" and projected.res is not None
        }
        for _block_name, projected in scheduled_instructions:
            if (
                projected.op in {"GetElementPtr", "getelementptr"}
                and projected.res is not None
                and projected.args
                and projected.attributes.get("aggregate_index") is not None
            ):
                projection_addresses[int(projected.res.id)] = (
                    int(projected.args[0].id),
                    int(projected.attributes["aggregate_index"]),
                )
            elif (
                projected.op in {"Load", "load"}
                and projected.res is not None
                and projected.args
                and int(projected.args[0].id) in projection_addresses
            ):
                aggregate_id, position = projection_addresses[
                    int(projected.args[0].id)
                ]
                projection_values.setdefault(aggregate_id, {})[position] = (
                    projected.res
                )

        def emit_return_values(
            returned_values: tuple = (),
        ) -> None:
            ret_positions = function_output_ret_positions.get(name)
            for output_index, output in enumerate(outputs):
                destination = f"%out.{output_index}"
                if (local_owned_views.get(int(output.id)) is not None
                        and output_pointer.get(local_owned_views[int(output.id)])
                        == destination):
                    # The carrier's Alloca stored the arena address into the
                    # caller's pointer cell; there is nothing else to copy.
                    continue
                ret_position = (
                    ret_positions[output_index]
                    if ret_positions is not None and returned_values
                    else output_index
                )
                # The Ret instruction's own arguments are the authoritative
                # publication objects: a carried reduction returns its PHI,
                # whose id differs from the declared output id (the port /
                # field slot).  Publishing by declared id alone read the
                # port's unwritten cell and returned zero for every carried
                # maximum.
                source = None
                if ret_position < len(returned_values):
                    source = pointers.get(
                        int(returned_values[ret_position].id)
                    )
                if source is None:
                    # A watch shadow, when one exists, is the ONLY readable
                    # storage for that value at the return; prefer it over
                    # the phi register it mirrors.
                    source = watch_shadows.get(int(output.id))
                if source is None:
                    source = pointers.get(int(output.id))
                if source is None:
                    # A callee output is rendered through `output_pointer`,
                    # not through `pointer()`, so it never enters `pointers`.
                    # That map is exactly the record of where this value's
                    # storage is; the publication has to consult it or a
                    # value that IS written looks like one that has no
                    # storage at all.
                    for candidate in (
                        *(
                            (int(returned_values[ret_position].id),)
                            if ret_position < len(returned_values) else ()
                        ),
                        int(output.id),
                    ):
                        source = output_pointer.get(candidate)
                        if source is not None:
                            break
                if source is None:
                    tensor_table = getattr(module, "tensor_tables", {}).get(name)
                    descriptor = (
                        tensor_table.by_id(int(output.id))
                        if tensor_table is not None else None
                    )
                    if descriptor is not None:
                        source = pointers.get(int(descriptor.data_value_id))
                if source is None:
                    # Refusing to publish a declared output is not a
                    # formatting detail: the caller is handed a buffer nobody
                    # wrote, which reads as a plausible zero rather than as a
                    # failure.  Name it like any other emission gap.
                    shortfalls.append(LLVMEmissionShortfall(
                        name, "Ret",
                        f"declared output {output_index} (value "
                        f"{int(output.id)}) has no readable storage; "
                        "returned values were "
                        + repr([
                            int(value.id) for value in returned_values
                        ])
                    ))
                    continue
                if output_index in returned_reshape_views.get(name, {}):
                    # The checked view has its own geometry but its data is
                    # the input's arena. Return that address through the same
                    # pointer-cell convention as a computed owned carrier.
                    body.append(f"  store ptr {source}, ptr {destination}, align 8")
                    continue
                if source == destination:
                    continue
                llvm_type = _value_llvm_type(output)
                count = _value_element_count(output)
                if count == 1:
                    loaded = f"%return.load.{output_index}.{len(body)}"
                    body.append(
                        f"  {loaded} = load {llvm_type}, ptr {source}, "
                        f"align {_align(llvm_type)}"
                    )
                    body.append(
                        f"  store {llvm_type} {loaded}, ptr {destination}, "
                        f"align {_align(llvm_type)}"
                    )
                else:
                    body.append(
                        "  call void @llvm.memcpy.p0.p0.i64("
                        f"ptr {destination}, ptr {source}, "
                        f"i64 {count * _LLVM_TYPE_BYTES[llvm_type]}, i1 false)"
                    )
        active_block: str | None = None
        # An elementwise op over a span expands into its own loop, which ends
        # the SSA block early and continues in a new LLVM label. A later phi
        # naming this SSA block as a predecessor must name the label control
        # actually arrives from, so record where each SSA block currently
        # exits. Identity until something splits the block.
        block_exit_label: dict[str, str] = {}
        emitted_return = False
        # Watch-shadow copies wait here until the phi group they follow has
        # been emitted in full; see the Phi branch below.
        pending_shadow: list[str] = []
        pending_phi_loads: list[str] = []
        pending_phi_stores: list[str] = []

        def capture_phi_values() -> None:
            # All merge reads precede all merge writes: Phi assignment is
            # simultaneous, including a loop exchanging two carried values.
            body.extend(pending_phi_loads)
            body.extend(pending_phi_stores)
            pending_phi_loads.clear()
            pending_phi_stores.clear()

        def capture_block_history(block_name: str, tag: str) -> None:
            """Ring every ordinary history value this block defines.

            Emitted at the terminator, so each execution of the block
            contributes exactly one sample -- the value's final content for
            that pass. Reading the slot rather than a register keeps this
            free of dominance concerns: the slot is in the entry frame.
            """
            for ringed_id in history_by_block.get(block_name, ()):
                ringed = values_by_function[name].get(ringed_id)
                if ringed is None:
                    continue
                ring_pointer, count_pointer, depth = history_pointers[ringed_id]
                ringed_type = _value_llvm_type(ringed)
                mark = f"{tag}.{ringed_id}"
                body.extend((
                    f"  %hist.val.{mark} = load {ringed_type}, ptr "
                    f"{pointer(ringed)}, align 8",
                    f"  %hist.seen.{mark} = load i64, ptr {count_pointer}, "
                    "align 8",
                    f"  %hist.slot.{mark} = urem i64 %hist.seen.{mark}, {depth}",
                    f"  %hist.at.{mark} = getelementptr {ringed_type}, ptr "
                    f"{ring_pointer}, i64 %hist.slot.{mark}",
                    f"  store {ringed_type} %hist.val.{mark}, ptr "
                    f"%hist.at.{mark}, align 8",
                    f"  %hist.next.{mark} = add i64 %hist.seen.{mark}, 1",
                    f"  store i64 %hist.next.{mark}, ptr {count_pointer}, "
                    "align 8",
                ))

        for instruction_index, (block_name, instruction) in enumerate(
            scheduled_instructions
        ):
            # Every path below ends in ``continue``; the lines an instruction
            # appends are posted when the next one opens.
            span.close()
            if block_name != active_block:
                capture_phi_values()
                if pending_shadow:
                    body.extend(pending_shadow)
                    pending_shadow.clear()
                body.append(f"{block_name}:")
                active_block = block_name
                block_exit_label[block_name] = block_name
                register_cache.clear()
                span.take(UnitKind.BLOCK_LABEL, spelling=block_name, block=block_name)
            span.open(instruction)
            current_instruction[0] = instruction
            operation = str(instruction.op)
            # Source loop bounds and shape projections carry the existing
            # extent semantic on a callee-less Call. Fortran/C already read
            # that metadata; do not mistake this query for a missing function.
            if (operation == "Call" and instruction.attributes.get("tensor_operation") == "extent"
                    and not instruction.attributes.get("callee")):
                operation = "extent"
            if operation not in {"Phi", "phi"}:
                capture_phi_values()
            if pending_shadow and operation not in {"Phi", "phi"}:
                body.extend(pending_shadow)
                pending_shadow.clear()
            result = instruction.res
            result_id = int(result.id) if result is not None else None
            tag = f"{instruction_index}.{result_id if result_id is not None else 'v'}"

            if instruction_index in fused_handled:
                # Spelled inside the fused run its head emitted.
                span.pending = None
                recorder.elided(
                    instruction, binding=fused_heads.get(instruction_index),
                )
                continue
            fused_step = _fusable_elementwise(instruction, fused_constants)
            if fused_step is not None:
                # Gather the maximal run of fusable steps over this element
                # count that follows in the same block.
                run: list[tuple[int, _Any, tuple]] = [
                    (instruction_index, instruction, fused_step)]
                lane_count = int(fused_step[4])
                lane_type = _value_llvm_type(instruction.res)
                lane_alignment = 4 if lane_type == "float" else 8
                probe = instruction_index + 1
                while probe < len(scheduled_instructions):
                    probe_block, probe_instruction = scheduled_instructions[probe]
                    if probe_block != block_name:
                        break
                    probe_step = _fusable_elementwise(
                        probe_instruction, fused_constants)
                    if (probe_step is None or int(probe_step[4]) != lane_count
                            or _value_llvm_type(probe_instruction.res) != lane_type):
                        break
                    run.append((probe, probe_instruction, probe_step))
                    probe += 1
                run_ids = {int(step_instruction.res.id) for _i, step_instruction, _s in run}
                # Uses of each produced value INSIDE the run (excluding its
                # own out-argument self reference): what remains is read by
                # something outside, and only that needs a store.
                inside_uses: dict[int, int] = {}
                for _i, step_instruction, step in run:
                    for operand in (*step[2], *step[3]):
                        operand_id = int(operand.id)
                        if operand_id in run_ids:
                            inside_uses[operand_id] = inside_uses.get(operand_id, 0) + 1
                fused_groups += 1
                lane = f"fuse.{fused_groups}"
                predecessor = next(
                    (line[:-1] for line in reversed(body) if line.endswith(":")),
                    None,
                )
                if predecessor is None:
                    body.insert(0, "entry:")
                    predecessor = "entry"
                # Scalar operands read once, before the loop.
                hoisted: dict[int, str] = {}
                for _i, step_instruction, step in run:
                    for operand in step[3]:
                        operand_id = int(operand.id)
                        if operand_id in run_ids or operand_id in hoisted:
                            continue
                        hoisted[operand_id] = load_as(
                            operand, lane_type, f"{lane}.s{operand_id}")
                body.append(f"  br label %{lane}.header")
                body.append(f"{lane}.header:")
                body.append(
                    f"  %{lane}.i = phi i64 [ 0, %{predecessor} ], "
                    f"[ %{lane}.next, %{lane}.body ]"
                )
                body.append(f"  %{lane}.go = icmp ult i64 %{lane}.i, {lane_count}")
                body.append(
                    f"  br i1 %{lane}.go, label %{lane}.body, label %{lane}.exit")
                body.append(f"{lane}.body:")
                registers: dict[int, str] = {}

                def lane_element(operand: _Any) -> str:
                    operand_id = int(operand.id)
                    known = registers.get(operand_id)
                    if known is not None:
                        return known
                    known = hoisted.get(operand_id)
                    if known is not None:
                        return known
                    address = f"%{lane}.p{operand_id}"
                    loaded = f"%{lane}.v{operand_id}"
                    body.append(
                        f"  {address} = getelementptr {lane_type}, ptr "
                        f"{pointer(operand)}, i64 %{lane}.i"
                    )
                    body.append(f"  {loaded} = load {lane_type}, ptr {address}, align {lane_alignment}")
                    registers[operand_id] = loaded
                    return loaded

                for step_index, step_instruction, step in run:
                    kind, spelling, arrays, scalars, _count, reverse = step
                    step_result = step_instruction.res
                    step_id = int(step_result.id)
                    if kind == "unary":
                        operands = [lane_element(arrays[0])]
                    elif kind == "binary":
                        operands = [lane_element(arrays[0]), lane_element(arrays[1])]
                    else:
                        operands = [lane_element(arrays[0]), lane_element(scalars[0])]
                        if reverse:
                            operands.reverse()
                    out = f"%{lane}.r{step_id}"
                    for line in spelling.format(*operands, out=out).split("\n"):
                        body.append("  " + line)
                    registers[step_id] = out
                    outside_uses = (
                        function_use_counts.get(step_id, 0)
                        - inside_uses.get(step_id, 0)
                        - 1  # the out-argument self reference
                    )
                    if outside_uses > 0 or step_id in output_pointer:
                        address = f"%{lane}.o{step_id}"
                        body.append(
                            f"  {address} = getelementptr {lane_type}, ptr "
                            f"{pointer(step_result)}, i64 %{lane}.i"
                        )
                        body.append(f"  store {lane_type} {out}, ptr {address}, align {lane_alignment}")
                    fused_handled.add(step_index)
                    fused_heads[step_index] = instruction
                body.append(f"  %{lane}.next = add i64 %{lane}.i, 1")
                body.append(f"  br label %{lane}.header")
                body.append(f"{lane}.exit:")
                block_exit_label[active_block] = f"{lane}.exit"
                register_cache.clear()
                # The run's text spells every step's result and operands.
                span.take_pending(args=tuple(
                    value
                    for _index, step_instruction, _step in run
                    for value in (*step_instruction.args,)
                ) + tuple(
                    step_instruction.res
                    for _index, step_instruction, _step in run[1:]
                ))
                continue

            if operation == "Alloca" and result is not None:
                from .ssa_heap_allocation import validate_heap_allocation
                try:
                    count_value, owner, layout = validate_heap_allocation(instruction)
                except (KeyError, ValueError) as error:
                    shortfalls.append(LLVMEmissionShortfall(name, operation, str(error)))
                    continue
                count = load_as(count_value, "i64", f"heap.count.{tag}")
                prefix = f"heap.{tag}"
                # Check before multiplication. Negative and overflow counts
                # fail rather than wrapping into a tiny successful allocation.
                maximum = (2**63 - 1 - 8) // layout.byte_size
                body.extend((
                    f"  %{prefix}.valid = icmp ule i64 {count}, {maximum}",
                    f"  br i1 %{prefix}.valid, label %{prefix}.allocate, label %{prefix}.failure",
                    f"{prefix}.allocate:",
                    f"  %{prefix}.bytes = mul i64 {count}, {layout.byte_size}",
                    f"  %{prefix}.total = add i64 %{prefix}.bytes, 8",
                    f"  %{prefix}.block = call ptr @malloc(i64 %{prefix}.total)",
                    f"  %{prefix}.present = icmp ne ptr %{prefix}.block, null",
                    f"  br i1 %{prefix}.present, label %{prefix}.ready, label %{prefix}.failure",
                    f"{prefix}.failure:",
                    "  call void @llvm.trap()",
                    "  unreachable",
                    f"{prefix}.ready:",
                    f"  %{prefix}.previous = load ptr, ptr {pointer(owner)}, align 8",
                    f"  store ptr %{prefix}.previous, ptr %{prefix}.block, align 8",
                    f"  store ptr %{prefix}.block, ptr {pointer(owner)}, align 8",
                    f"  %{prefix}.data = getelementptr i8, ptr %{prefix}.block, i64 8",
                    f"  store ptr %{prefix}.data, ptr {pointer(result)}, align 8",
                ))
                if instruction.attributes.get("zero_initialize"):
                    body.append("  call void @llvm.memset.p0.i64("
                                f"ptr %{prefix}.data, i8 0, i64 %{prefix}.bytes, i1 false)")
                block_exit_label[active_block] = f"{prefix}.ready"
                register_cache.clear()
                continue

            if operation in {"Const", "StaticRef"} and result is not None:
                if operation == "StaticRef":
                    payload = int(instruction.attributes["reference_handle"])
                else:
                    payload = instruction.attributes.get("constant")
                if payload is None and "values" in instruction.attributes:
                    payload = instruction.attributes.get("values")
                if payload is None and "value" in instruction.attributes:
                    payload = instruction.attributes.get("value")
                if _value_llvm_type(result) == "ptr" and not tuple(result.shape or ()):
                    has_payload = any(key in instruction.attributes for key in ("constant", "values", "value"))
                    if (not scalar_pointer_receipt(result) or not has_payload
                            or not (type(payload) is int and payload == 0)):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            "native pointer constant requires an explicit null and scalar physical receipt",
                        ))
                        continue
                    target = pointer(result)
                    body.append(f"  store ptr null, ptr {target}, align {_align('ptr')}")
                    register_cache.clear()
                    continue
                if payload is Ellipsis:
                    # ``...`` selects the full extent of a rank the program
                    # ABI declared; it is resolved into the normalized axes
                    # of the basic-index helper before emission.  One that
                    # reaches here had no declared extent to resolve against.
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        "structural ellipsis selector reached LLVM without "
                        "a declared extent to resolve against",
                    ))
                    continue
                if isinstance(payload, slice):
                    uses = tuple(
                        (consumer, position)
                        for candidate_block in function.blocks.values()
                        for consumer in candidate_block.instrs
                        for position, argument in enumerate(consumer.args)
                        if int(argument.id) == result_id
                    )
                    if (
                        uses
                        and all(
                            consumer.op in {"GetElementPtr", "getelementptr"}
                            and position == 1
                            for consumer, position in uses
                        )
                        and payload.start in {None, 0}
                        and payload.step in {None, 1}
                    ):
                        # Structural sequence slicing carries its resulting
                        # length in the sequence descriptor.  The SSA value
                        # consumed by GEP is only the contiguous slice's start
                        # address; ``[:-1]`` and ``[:-2]`` both begin at zero.
                        payload = 0
                    else:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            "structural slice selector reached LLVM without "
                            "a contiguous sequence-address use",
                        ))
                        continue
                if isinstance(payload, str):
                    if (_value_llvm_type(result) != "i64" or _declared_span_rank(result)
                            or tuple(result.shape or ())):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation, "a string constant needs a scalar i64 token slot",
                        ))
                        continue
                    # Repository scalar string constants and explicit
                    # string_token instructions share the native token ABI.
                    from .string_table import string_token

                    payload = string_token(payload)
                # A tuple payload is an aggregate constant: one element per
                # payload item, of the result's own element type, in storage
                # sized by the payload -- the C lane's rule.  Writing every
                # item as ``i32 int(item)`` into storage sized by the declared
                # shape turned the static iterable ``(0.7, 1.9)`` (dtype
                # ``ssa.aggregate``, shape ``()``, read back as double) into
                # zeros, so a ``for boundary in (0.7, 1.9)`` clamp never fired.
                aggregate_items = None
                if isinstance(payload, (tuple, list)):
                    from .ssa_c_backend import _flatten_numeric_aggregate

                    try:
                        flattened = _flatten_numeric_aggregate(payload)
                    except TypeError as error:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation, str(error),
                        ))
                        continue
                    if (
                        len(flattened) == 1
                        and _declared_span_rank(result) == 0
                        and not tuple(result.shape or ())
                        and _value_llvm_type(result) in (
                            *_INTEGER_LLVM_TYPES, *_FLOAT_LLVM_TYPES,
                        )
                    ):
                        # A one-limb index tuple used as a scalar offset.
                        # A static iterable (1.5,) is instead ssa.aggregate:
                        # its empty shape names an address carrier, not a
                        # scalar. Collapsing it discarded its double element
                        # layout and made the following GEP address i64.
                        payload = flattened[0]
                    else:
                        aggregate_items = tuple(flattened) or (0,)
                        # A tuple of ints stored as doubles and read back
                        # through an element address as ``load i64`` is the
                        # double's bit pattern: ``for x in (1, 5, 9)`` saw
                        # 4607182418800017408.  When every use is an element
                        # address, store the payload's own kind so the
                        # address stride and the readers' loads agree.
                        if all(
                            consumer.op in {"GetElementPtr", "getelementptr"}
                            and position == 0
                            for candidate_block in function.blocks.values()
                            for consumer in candidate_block.instrs
                            for position, argument in enumerate(consumer.args)
                            if int(argument.id) == result_id
                        ):
                            aggregate_constant_types[result_id] = (
                                "i1" if all(isinstance(item, bool) for item in flattened)
                                else "i64" if all(isinstance(item, int) for item in flattened)
                                else "double"
                            )
                        if (
                            result_id not in pointers
                            and result_id not in output_pointer
                            and result_id not in allocated
                        ):
                            register = f"%value.{result_id}"
                            _frame_slot(
                                register,
                                aggregate_constant_types.get(
                                    result_id, _value_llvm_type(result),
                                ),
                                len(aggregate_items),
                                entry_allocas, entry_frees,
                            )
                            allocated.add(result_id)
                            pointers[result_id] = register
                target = pointer(result)
                if aggregate_items is not None:
                    llvm_type = aggregate_constant_types.get(
                        result_id, _value_llvm_type(result),
                    )
                    for index, item in enumerate(aggregate_items):
                        slot = f"%const.slot.{tag}.{index}"
                        body.append(
                            f"  {slot} = getelementptr {llvm_type}, "
                            f"ptr {target}, i64 {index}"
                        )
                        body.append(
                            f"  store {llvm_type} {literal(item, llvm_type)}, "
                            f"ptr {slot}, align {_align(llvm_type)}"
                        )
                    register_cache.clear()
                elif _declared_span_rank(result) > 0:
                    # A scalar payload with a span result is a fill, not a
                    # one-cell constant. Precision ABI expansion exposes the
                    # sharpest form of this contract: an appended low limb is
                    # ``+0`` at every lane. Initialising only lane zero leaves
                    # the remaining limb values undefined and poisons the
                    # exact section as soon as they are consumed. Measure the
                    # span through the same concorded public-origin path used
                    # by elementwise operations and materialise every cell.
                    total = _span_element_count(
                        name, result, tag, body,
                        public_span_value, module_extent_slot,
                        descriptor_element_count,
                    )
                    if total is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"span constant %t{result_id} needs its extents; "
                            "refusing to initialise only one element",
                        ))
                        continue
                    llvm_type = _value_llvm_type(result)
                    entry_label = block_exit_label.get(
                        active_block or "", active_block or "entry",
                    )
                    head = f"const.head.{tag}"
                    loop_body = f"const.body.{tag}"
                    done = f"const.done.{tag}"
                    index = f"%const.i.{tag}"
                    nxt = f"%const.next.{tag}"
                    body.append(f"  br label %{head}")
                    body.append(f"{head}:")
                    body.append(
                        f"  {index} = phi i32 [ 0, %{entry_label} ], "
                        f"[ {nxt}, %{loop_body} ]"
                    )
                    body.append(
                        f"  %const.more.{tag} = icmp slt i32 {index}, {total}"
                    )
                    body.append(
                        f"  br i1 %const.more.{tag}, label %{loop_body}, "
                        f"label %{done}"
                    )
                    body.append(f"{loop_body}:")
                    body.append(
                        f"  %const.dst.{tag} = getelementptr {llvm_type}, "
                        f"ptr {target}, i32 {index}"
                    )
                    body.append(
                        f"  store {llvm_type} {literal(payload, llvm_type)}, "
                        f"ptr %const.dst.{tag}, align {_align(llvm_type)}"
                    )
                    body.append(f"  {nxt} = add i32 {index}, 1")
                    body.append(f"  br label %{head}")
                    body.append(f"{done}:")
                    if active_block is not None:
                        block_exit_label[active_block] = done
                    register_cache.clear()
                else:
                    llvm_type = _value_llvm_type(result)
                    body.append(
                        f"  store {llvm_type} {literal(payload, llvm_type)}, ptr {target}, "
                        f"align {_align(llvm_type)}"
                    )
                    if _reuse_registers and target.startswith(_CACHEABLE_SLOT):
                        register_cache[target] = (
                            literal(payload, llvm_type), llvm_type,
                        )
                    else:
                        register_cache.clear()
                continue

            if operation == "string_token" and result is not None:
                target = pointer(result)
                llvm_type = _value_llvm_type(result)
                body.append(
                    f"  store {llvm_type} "
                    f"{literal(int(instruction.attributes.get('token', 0)), llvm_type)}, "
                    f"ptr {target}, align {_align(llvm_type)}"
                )
                register_cache.clear()
                continue

            if operation in {"NoneValue", "nonevalue"} and result is not None:
                # Structural absence uses the same zero sentinel as the C
                # repository emitter. It is an ordinary ABI cell, not a
                # retained Python object.
                target = pointer(result)
                llvm_type = _value_llvm_type(result)
                body.append(
                    f"  store {llvm_type} {literal(0, llvm_type)}, "
                    f"ptr {target}, align {_align(llvm_type)}"
                )
                register_cache.clear()
                continue

            if operation in {"Phi", "phi"} and result is not None:
                incoming_blocks = tuple(
                    instruction.attributes.get("incoming_blocks") or ()
                )
                incoming = tuple(instruction.attributes.get("incoming") or ())
                if incoming:
                    incoming_blocks = tuple(str(item[0]) for item in incoming)
                    incoming_values = tuple(item[1] for item in incoming)
                else:
                    incoming_values = tuple(instruction.args)
                if len(incoming_blocks) != len(incoming_values):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        "phi incoming blocks do not match incoming values",
                    ))
                    continue
                element_type = _value_llvm_type(result)
                incompatible = tuple(
                    (int(value.id), _value_llvm_type(value))
                    for value in incoming_values
                    if _value_llvm_type(value) != element_type
                )
                if incompatible:
                    # The compiler heap's int64 size Phi selected a double
                    # backedge buffer. A ptr Phi compiled successfully but
                    # its next i64 load interpreted 1.0 as 4607182418800017408
                    # and indexed outside the arena. A selected pointer must
                    # have the result's physical element representation on
                    # EVERY edge. Only a preceding explicit conversion can
                    # authorize a different representation, never this Phi.
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"phi {result_id} physical element {element_type} "
                        f"disagrees with incoming {incompatible}",
                    ))
                    continue
                register = f"%phi.{result_id}"
                body.append(
                    f"  {register} = phi ptr "
                    + ", ".join(
                        f"[ {pointer(value)}, "
                        f"%{block_exit_label.get(predecessor, predecessor)} ]"
                        for predecessor, value in zip(
                            incoming_blocks, incoming_values
                        )
                    )
                )
                if result_id in scalar_phi_ids:
                    # ``heap[position] = target; size = size + 1`` may be
                    # scheduled with the increment first under SSA value
                    # semantics. A pointer Phi left position aliasing the
                    # reusable size output slot and changed its value after
                    # selection. Capture the scalar NOW into its own home;
                    # span Phis above still select the original arena.
                    captured_value = f"%phi.capture.{result_id}"
                    pending_phi_loads.append(
                        f"  {captured_value} = load {element_type}, ptr {register}, align {_align(element_type)}"
                    )
                    pending_phi_stores.append(
                        f"  store {element_type} {captured_value}, ptr {pointers[result_id]}, align {_align(element_type)}"
                    )
                else:
                    pointers[result_id] = register
                shadow = watch_shadows.get(result_id)
                if shadow is not None:
                    # Diagnostic copy only: reads what the phi already
                    # selected and writes a slot nothing else observes.
                    # DEFERRED, not emitted here: LLVM requires every phi in
                    # a block to be grouped at its top, and a block with two
                    # carried values has two phis. These flush at the first
                    # non-phi instruction of the same block.
                    shadow_type = _value_llvm_type(result)
                    captured = f"%watch.load.{tag}"
                    pending_shadow.append(
                        f"  {captured} = load {shadow_type}, ptr {pointers[result_id]}, "
                        "align 8"
                    )
                    pending_shadow.append(
                        f"  store {shadow_type} {captured}, ptr {shadow}, "
                        "align 8"
                    )
                    ring = history_pointers.get(result_id)
                    if ring is not None:
                        ring_pointer, count_pointer, depth = ring
                        seen = f"%watch.seen.{tag}"
                        slot_index = f"%watch.slot.{tag}"
                        slot_address = f"%watch.at.{tag}"
                        advanced = f"%watch.next.{tag}"
                        pending_shadow.extend((
                            f"  {seen} = load i64, ptr {count_pointer}, "
                            "align 8",
                            # urem, not a bounds branch: straight-line code
                            # cannot run off the ring and cannot disturb the
                            # block structure the phi group depends on.
                            f"  {slot_index} = urem i64 {seen}, {depth}",
                            f"  {slot_address} = getelementptr {shadow_type}, "
                            f"ptr {ring_pointer}, i64 {slot_index}",
                            f"  store {shadow_type} {captured}, ptr "
                            f"{slot_address}, align 8",
                            f"  {advanced} = add i64 {seen}, 1",
                            f"  store i64 {advanced}, ptr {count_pointer}, "
                            "align 8",
                        ))
                continue

            if operation in {"Br", "br"}:
                target = str(instruction.attributes.get("target") or "")
                if target not in function.blocks:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation, f"unknown branch target {target!r}",
                    ))
                    continue
                capture_block_history(block_name, tag)
                body.append(f"  br label %{target}")
                continue

            if operation in {"CondBr", "condbr"} and instruction.args:
                true_target = str(
                    instruction.attributes.get("true")
                    or instruction.attributes.get("true_target")
                    or ""
                )
                false_target = str(
                    instruction.attributes.get("false")
                    or instruction.attributes.get("false_target")
                    or ""
                )
                if true_target not in function.blocks or false_target not in function.blocks:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation, "conditional branch has an unknown target",
                    ))
                    continue
                # A branch takes ONE truth value.  A multi-element condition
                # (authored `a if column else b` at batch 4: CondBr on a (4,)
                # mask) used to load element 0 and branch every lane on it;
                # the merge then copied a full column out of a one-element
                # arm.  Refuse it by name; elementwise selection is `where`.
                condition_shape = tuple(
                    getattr(instruction.args[0], "shape", ()) or ())
                if (
                    condition_shape
                    and all(hasattr(extent, "__index__") for extent in condition_shape)
                    and _math.prod(condition_shape) > 1
                ):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        "conditional branch on a multi-element condition "
                        f"%{int(instruction.args[0].id)} shape "
                        f"{condition_shape!r} ({_math.prod(condition_shape)} "
                        f"elements) -> {true_target}/{false_target}: a branch "
                        "takes one truth value; elementwise selection is where",
                    ))
                    continue
                condition = load_as(instruction.args[0], "i1", f"{tag}.condition")
                capture_block_history(block_name, tag)
                body.append(
                    f"  br i1 {condition}, label %{true_target}, label %{false_target}"
                )
                continue

            if operation == "extent" and result is not None and instruction.args:
                source = instruction.args[0]
                shape = tuple(getattr(source, "shape", ()) or ())
                kind = str(instruction.attributes.get("extent_kind") or "")
                target = pointer(result)
                rank = _declared_span_rank(source)
                if rank and (len(shape) != rank or not all(isinstance(extent, int) for extent in shape)):
                    # Program: runtime_float_scatter's declared destination,
                    # selector and updates. The ABI records rank, with an
                    # empty static shape. The whole-module emitter previously
                    # treated that tuple as scalar geometry (rank 0, count
                    # 1, no axis writes). Read the public span's actual axes
                    # through the existing call-frame extent origin instead.
                    public_id = public_span_value(name, int(source.id))
                    public_formals = {int(formal.id): formal for formal in module.functions[function_name].args}
                    if kind != "rank" and (
                        public_id not in public_formals
                        or _declared_span_rank(public_formals[public_id]) != rank
                    ):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation, f"runtime extent for %t{source.id} has no exact public span origin",
                        ))
                        continue

                    def measured_extent(axis):
                        slot = module_extent_slot(public_id, axis)
                        address = f"%extent.runtime.addr.{tag}.{axis}"
                        value = f"%extent.runtime.{tag}.{axis}"
                        body.extend((
                            f"  {address} = getelementptr i32, ptr %extents, i64 {slot}",
                            f"  {value} = load i32, ptr {address}, align 4",
                        ))
                        return value

                    if kind == "shape":
                        for axis in range(rank):
                            value = measured_extent(axis)
                            slot = f"%extent.shape.slot.{tag}.{axis}"
                            body.extend((
                                f"  {slot} = getelementptr i32, ptr {target}, i64 {axis}",
                                f"  store i32 {value}, ptr {slot}, align 4",
                            ))
                    else:
                        if kind == "rank":
                            value = str(rank)
                        elif kind in {"element_count", "numel"}:
                            value = _span_element_count(name, source, tag, body,
                                                        public_span_value, module_extent_slot)
                        elif kind == "dim":
                            axis = int(instruction.attributes.get("axis", instruction.attributes.get("dim", 0)))
                            if not -rank <= axis < rank:
                                shortfalls.append(LLVMEmissionShortfall(name, operation, f"extent axis {axis} is outside rank {rank}"))
                                continue
                            value = measured_extent(axis % rank)
                        else:
                            shortfalls.append(LLVMEmissionShortfall(name, operation, f"unknown extent kind {kind!r}"))
                            continue
                        if value is None or _value_llvm_type(result) != "i32":
                            shortfalls.append(LLVMEmissionShortfall(name, operation, "runtime extent lacks its int32 metadata contract"))
                            continue
                        body.append(f"  store i32 {value}, ptr {target}, align 4")
                    continue
                try:
                    concrete_shape = tuple(int(extent) for extent in shape)
                except (TypeError, ValueError):
                    shortfalls.append(LLVMEmissionShortfall(
                        name,
                        operation,
                        "internal dynamic extent has no static repository "
                        "shape contract",
                    ))
                    continue
                if kind == "shape":
                    for axis, extent in enumerate(concrete_shape):
                        slot = f"%extent.shape.slot.{tag}.{axis}"
                        body.append(
                            f"  {slot} = getelementptr i32, ptr {target}, "
                            f"i64 {axis}"
                        )
                        body.append(
                            f"  store i32 {extent}, ptr {slot}, align 4"
                        )
                else:
                    if kind in {"element_count", "numel"}:
                        from math import prod as _shape_product

                        extent_value = int(_shape_product(concrete_shape))
                    elif kind == "rank":
                        extent_value = len(concrete_shape)
                    elif kind == "dim":
                        axis = int(instruction.attributes.get(
                            "axis", instruction.attributes.get("dim", 0)
                        ))
                        extent_value = concrete_shape[axis]
                    else:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation, f"unknown extent kind {kind!r}",
                        ))
                        continue
                    llvm_type = _value_llvm_type(result)
                    body.append(
                        f"  store {llvm_type} "
                        f"{literal(extent_value, llvm_type)}, ptr {target}, "
                        "align 8"
                    )
                continue

            if operation == "Trap" and instruction.attributes.get("fault_exit"):
                # A checked fault already recorded its validation code; the
                # exit publishes no outputs.
                span.take_pending()
                body.append("  ret void")
                continue

            if operation in {"Ret", "ret", "Return", "return"}:
                span.take_pending()
                emit_return_values(tuple(instruction.args))
                span.take(
                    UnitKind.OUTPUT_STORE,
                    args=(*instruction.args, *outputs),
                )
                body.append("  ret void")
                emitted_return = True
                continue

            if operation in _SHAPE_ONLY and result is not None and instruction.args:
                source_pointer = pointer(instruction.args[0])
                destination = output_pointer.get(result_id)
                if destination is not None and destination != source_pointer:
                    body.append(
                        "  call void @llvm.memcpy.p0.p0.i64("
                        f"ptr {destination}, ptr {source_pointer}, "
                        f"i64 {_value_block_bytes(result)}, i1 false)"
                    )
                    pointers[result_id] = destination
                else:
                    pointers[result_id] = source_pointer
                continue

            if (
                operation in {"clone", "copy", "detach"}
                and result is not None
                and len(instruction.args) == 1
            ):
                source = instruction.args[0]
                body.append(
                    "  call void @llvm.memcpy.p0.p0.i64("
                    f"ptr {pointer(result)}, ptr {pointer(source)}, "
                    f"i64 {_value_block_bytes(result)}, i1 false)"
                )
                register_cache.clear()
                continue

            if operation in {"zeros_like", "zeros"} and result is not None:
                # A zero fill is the whole emission. This arrives from the
                # BACKWARD side: the derivative of a step-like operation --
                # `floor`, `ceil`, `round`, any comparison -- is zero almost
                # everywhere, and the authored rule states that as
                # ``zeros_like(x)``. Without this the reverse of every such
                # operation stops with "no repository LLVM emission" while its
                # forward compiles perfectly, which is exactly the asymmetry
                # that made `floor` uncompilable backwards.
                destination = output_pointer.get(result_id) or pointer(result)
                body.append(
                    "  call void @llvm.memset.p0.i64("
                    f"ptr {destination}, i8 0, "
                    f"i64 {_value_block_bytes(result)}, i1 false)"
                )
                pointers[result_id] = destination
                continue

            if operation == "PointerArray" and result is not None:
                # PointerArray is the SSA-level argument record used by
                # stack/cat kernels.  Its elements are addresses, not tensor
                # values: materialize the same pointer table the C backend
                # emits and retain the compile-time member map for any local
                # projections.
                table = f"%aggregate.pointer_array.{tag}"
                body.append(
                    f"  {table} = alloca ptr, i64 {len(instruction.args)}, align 8"
                )
                members: dict[int, str] = {}
                for position, argument in enumerate(instruction.args):
                    argument_pointer = pointer(argument)
                    slot = f"%pointer.array.slot.{tag}.{position}"
                    body.append(
                        f"  {slot} = getelementptr ptr, ptr {table}, "
                        f"i64 {position}"
                    )
                    body.append(
                        f"  store ptr {argument_pointer}, ptr {slot}, align 8"
                    )
                    members[position] = argument_pointer
                pointers[result_id] = table
                aggregate_members[result_id] = members
                continue

            if operation in {"GetElementPtr", "getelementptr"} and result is not None:
                base_id = int(instruction.args[0].id) if instruction.args else -1
                members = aggregate_members.get(base_id)
                position = instruction.attributes.get("aggregate_index")
                if position is None and len(instruction.args) > 1:
                    position = constant_values.get(int(instruction.args[1].id))
                if members is not None and position is not None and int(position) in members:
                    address_members[result_id] = members[int(position)]
                    continue
                if members is not None and position is not None:
                    # The projection map is the whole truth about this
                    # aggregate.  A projection it does not answer is a
                    # compile-time contradiction and must refuse by name --
                    # the raw-slot fallback read past the table and returned
                    # different garbage every run.
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"aggregate projection {int(position)} of "
                        f"%t{base_id} has no compile-time member "
                        f"(known: {sorted(members)})",
                    ))
                    continue
                if (
                    position is not None
                    and instruction.args
                    and len(instruction.args) <= 2
                    and int(instruction.args[0].id) in pointers
                    # A literal constant index alone is NOT evidence of a
                    # pointer table: a flat coefficient buffer read at
                    # c[13] emits the identical GEP+Const shape and loads a
                    # NUMBER. Only a formal the classifier PROVED is
                    # treated as a table -- its loaded slots dereferenced
                    # as addresses -- may take the slot/load-ptr protocol.
                    # Without this gate the signal kernels' coefficient
                    # buffer was unpacked as fourteen pointers and each
                    # double dereferenced as an address: an access
                    # violation whose program was oracle-exact, which is
                    # branch three of the diagnostic decision tree.
                    and (formal_positions.get(int(instruction.args[0].id))
                         in callee_aggregate_parameter_positions.get(name, set())
                         or str(instruction.args[0].dtype) == "ptrptr_float64")
                ):
                    slot = f"%aggregate.slot.{tag}"
                    body.append(
                        f"  {slot} = getelementptr ptr, ptr {pointer(instruction.args[0])}, i64 {int(position)}"
                    )
                    address_slots[result_id] = slot
                    continue
                # A single index is already the offset and touches no extent
                # slot, so it must not require membership in extent_users --
                # that set names functions with MULTI-axis addresses.  A
                # rank-1 span walk (a keyed lookup helper) is single-index.
                if len(instruction.args) > 1 and (
                    name in extent_users or len(instruction.args) == 2
                ):
                    base = instruction.args[0]
                    # Generated sequence helpers recreate operand views, but
                    # their formal with this EXACT identity owns the storage
                    # contract. In particular a heap column formal is a
                    # pointer cell, not a directly passed element arena.
                    declared_base = values_by_function[name].get(int(base.id))
                    # checked extend(float32 <- int64) recreates column 0
                    # as a shape-less operand. Its formal owns the rank-1
                    # float storage. Reading the weaker occurrence selected
                    # double stride/stores and overwrote adjacent rows.
                    if declared_base is not None:
                        base = declared_base
                    heap_element = (base.accounting or {}).get("heap_element_dtype")
                    if heap_element is not None and len(instruction.args) != 2:
                        shortfalls.append(LLVMEmissionShortfall(name, operation,
                            "owned heap arenas require a single flat element index"))
                        continue
                    index_type = "i64" if heap_element is not None else "i32"
                    indices = [
                        load_as(argument, index_type, f"{tag}.{position}")
                        for position, argument in enumerate(
                            instruction.args[1:]
                        )
                    ]
                    declared_rank = int(
                        (getattr(base, "accounting", None) or {}).get(
                            "program_abi_rank"
                        ) or 0
                    )
                    static = tuple(base.shape or ())
                    rank = len(static) or declared_rank
                    public_id = public_span_value(name, int(base.id))
                    # A single index is already the offset; only a multi-axis
                    # address has to know the axis it is striding over.
                    if len(indices) == 1 or (
                        rank == len(indices)
                        and (
                            public_id is not None
                            # Vacuously-true all() over an empty static shape
                            # walked a declared-rank span into extent slots
                            # for a public origin that does not exist.
                            or (
                                len(static) >= len(indices)
                                and all(
                                    isinstance(item, int) for item in static
                                )
                            )
                        )
                    ):
                        offset = indices[0]
                        for axis, index in enumerate(indices[1:], start=1):
                            if axis < len(static) and isinstance(
                                static[axis], int
                            ):
                                stride = str(int(static[axis]))
                            else:
                                measured = module_extent_slot(public_id, axis)
                                address = f"%extent.addr.{tag}.{axis}"
                                register = f"%extent.{tag}.{axis}"
                                body.append(
                                    f"  {address} = getelementptr i32, "
                                    f"ptr %extents, i64 {measured}"
                                )
                                body.append(
                                    f"  {register} = load i32, ptr {address}, "
                                    "align 4"
                                )
                                stride = register
                            scaled = f"%address.{tag}.scale.{axis}"
                            body.append(
                                f"  {scaled} = mul i32 {offset}, {stride}"
                            )
                            summed = f"%address.{tag}.sum.{axis}"
                            body.append(
                                f"  {summed} = add i32 {scaled}, {index}"
                            )
                            offset = summed
                        element_type = aggregate_constant_types.get(
                            int(base.id), _value_llvm_type(base),
                        )
                        base_pointer = pointer(base)
                        element_unsigned = _unsigned_value(base)
                        heap_element = (base.accounting or {}).get("heap_element_dtype")
                        if heap_element is not None:
                            from ..transmogrifier.dtype_layout import layout_for
                            # Program: ``values = array("Q");
                            # values.append(18446744073709551615)`` (LLVM
                            # only).  Wrong record: a heap cell's base is a
                            # pointer, so its signedness read the pointer's
                            # dtype, the uint64 element was taken as int64,
                            # and the store's narrowing check faulted 86 on
                            # a value Python accepts.  Rule: the element is
                            # the heap cell's element class, width and
                            # signedness alike.
                            element_layout = layout_for(heap_element)
                            element_type = element_layout.llvm_type
                            element_unsigned = element_layout.kind in {"uint", "bool"}
                            base_pointer = load_as(base, "ptr", f"heap.base.{tag}")
                        if element_type == "ptr":
                            element_type = "i64"
                        computed = f"%address.{tag}"
                        body.append(
                            f"  {computed} = getelementptr {element_type}, "
                            f"ptr {base_pointer}, {index_type} {offset}"
                        )
                        # The addressed element *is* the storage; a later Load
                        # aliases it rather than copying, exactly as the
                        # aggregate-member path already does.
                        pointers[result_id] = computed
                        span_addresses[result_id] = computed
                        span_address_types[result_id] = element_type
                        span_address_unsigned[result_id] = element_unsigned
                        if heap_element is not None:
                            owned_heap_addresses.add(result_id)
                        continue
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"{len(indices)}-axis address for %t{int(base.id)} "
                        f"has rank {rank} and no public span origin",
                    ))
                    continue

            if operation in {"Load", "load"} and result is not None and instruction.args:
                address_argument = instruction.args[0]
                address_accounting = dict(address_argument.accounting or {})
                addressed = span_addresses.get(int(address_argument.id))
                if (
                    addressed is None
                    and address_accounting.get("compiler_frame_sequence_id")
                    is not None
                    and address_accounting.get("compiler_frame_member")
                    is not None
                ):
                    # A resident sequence member is already a physical
                    # caller-owned address.  The concordance stamps its
                    # sequence/member identity on the formal; requiring a
                    # preceding GEP would discard that proven address and
                    # leave direct length/status loads unrenderable.
                    addressed = pointer(address_argument)
                formal_index = formal_positions.get(int(address_argument.id))
                declared_formal = (
                    None if formal_index is None
                    else function.args[formal_index]
                )
                if addressed is None and declared_formal is not None:
                    # A physical member of this function's own sequence
                    # descriptor is a caller-owned address by the table's
                    # claim, whatever accounting a linking pass stamped on
                    # the formal.  A constructor call (``Bag(a)``) hands the
                    # caller's frame slots to ``__init__``, so the formal
                    # carries ``linked_call_frame_storage`` and not the
                    # ``compiler_frame_*`` identity; the descriptor still
                    # names it.  The C emitter reads every shaped formal as
                    # its buffer; this reads the same fact from the table.
                    function_sequences = getattr(
                        module, "sequence_tables", {},
                    ).get(name)
                    for descriptor in (
                        () if function_sequences is None
                        else function_sequences.sequences.values()
                    ):
                        if int(address_argument.id) in {
                            int(member) for member in (
                                *descriptor.column_value_ids,
                                descriptor.length_address_id,
                                descriptor.capacity_value_id,
                                descriptor.status_address_id,
                                descriptor.live_flags_value_id,
                            ) if member is not None
                        }:
                            addressed = pointer(address_argument)
                            break
                if (
                    addressed is None
                    and declared_formal is not None
                    and str((declared_formal.accounting or {}).get(
                        "program_abi_storage"
                    )) == "span"
                    and _declared_span_rank(declared_formal) > 0
                    and (declared_formal.accounting or {}).get(
                        "heap_element_dtype"
                    ) is None
                ):
                    # Program: ``def size(xs): return len(xs) * 10 + xs[0]``
                    # called with a grown caller list (corpus c188).  Wrong
                    # record: the callee loads its list's length cell, a
                    # rank-1 span formal, with no element address before it,
                    # and only GEP results had a span address, so the load
                    # was refused.  Rule: a load from a span formal itself
                    # reads its first element, the address a zero GEP gives.
                    addressed = pointer(address_argument)
                    span_address_types.setdefault(
                        int(address_argument.id),
                        _value_llvm_type(declared_formal),
                    )
                if addressed is not None:
                    loaded_type = _value_llvm_type(result)
                    heap_address = int(address_argument.id) in owned_heap_addresses
                    if heap_address and span_address_types.get(int(address_argument.id)) != loaded_type:
                        shortfalls.append(LLVMEmissionShortfall(name, operation,
                            "heap load result disagrees with its declared element layout; explicit conversion required"))
                        continue
                    stored_type = span_address_types.get(int(address_argument.id))
                    if (
                        stored_type is not None
                        and stored_type != loaded_type
                        and not (stored_type in _NARROW_FLOAT_LLVM_TYPES
                                 and loaded_type == "double")
                    ):
                        # Loading an integer from a double cell (or the
                        # reverse) reads the other kind's bit pattern.
                        shortfalls.append(LLVMEmissionShortfall(name, operation,
                            f"{loaded_type} load of %t{result_id} from a "
                            f"{stored_type} element of %t{int(address_argument.id)}; "
                            "explicit conversion required"))
                        continue
                    scalar_pointer_snapshot = scalar_pointer_receipt(result)
                    if (loaded_type in {*_FLOAT_LLVM_TYPES, *_INTEGER_LLVM_TYPES}
                            or scalar_pointer_snapshot
                            or int(address_argument.id) in owned_heap_addresses
                            or (result.dtype in {'int64', 'uint64', 'opaque_ref'} and not result.shape)):
                        # Pin the loaded scalar to its own slot.
                        #
                        # Aliasing the result to the ADDRESS instead (what
                        # this did) makes the value mean "whatever that
                        # element holds when a use is reached" rather than
                        # "what it held here". Array addresses are
                        # deliberately never register-cached, so every use
                        # re-emitted its own load; with an intervening store
                        # to the same element, later uses read the NEW
                        # contents. Reading a pair, combining them, and
                        # writing both back -- every plane rotation, every
                        # in-place swap -- then silently computed with the
                        # already-overwritten operand, while emitting
                        # cleanly. See tests/test_llvm_inplace_store_aliasing.
                        #
                        # Exact scalar int64/opaque_ref is also a VALUE. The
                        # native collection base loaded before collect must
                        # not reread the length cell after collect: that made
                        # end-base zero and silently skipped every body call.
                        # Aggregate/address representations remain below;
                        # LLVM i64 alone is not the semantic discriminator.
                        pinned = f"%pinned.load.{tag}"
                        # float32 row storage is float even when its scalar
                        # SSA result uses the documented double register.
                        # Read four bytes, then widen; never load eight bytes
                        # from a four-byte row to obtain the scalar policy.
                        read_type = stored_type or loaded_type
                        body.append(
                            f"  {pinned} = load {read_type}, ptr "
                            f"{addressed}, align {_align(read_type)}"
                        )
                        pinned = convert_loaded(pinned, read_type, loaded_type,
                                                f"pinned.{tag}",
                                                target_unsigned=_unsigned_value(result))
                        body.append(
                            f"  store {loaded_type} {pinned}, ptr "
                            f"{pointer(result)}, align {_align(loaded_type)}"
                        )
                        continue
                    pointers[result_id] = addressed
                    continue
                member = address_members.get(int(instruction.args[0].id))
                if member is not None:
                    pointers[result_id] = member
                    continue
                slot = address_slots.get(int(instruction.args[0].id))
                if slot is not None:
                    if _value_llvm_type(result) == "i64":
                        loaded_value = f"%reference.load.{tag}"
                        body.append(
                            f"  {loaded_value} = load i64, ptr {slot}, align 8"
                        )
                        body.append(
                            f"  store i64 {loaded_value}, ptr {pointer(result)}, align 8"
                        )
                        continue
                    loaded_pointer = f"%aggregate.load.{tag}"
                    body.append(
                        f"  {loaded_pointer} = load ptr, ptr {slot}, align 8"
                    )
                    pointers[result_id] = loaded_pointer
                    continue
                address = instruction.args[0]
                shortfalls.append(LLVMEmissionShortfall(
                    name,
                    operation,
                    f"address value {int(address.id)} for result "
                    f"{result_id} has no concorded span, aggregate member, "
                    "or aggregate slot; address dtype="
                    f"{str(address.dtype)!r}, accounting="
                    f"{dict(address.accounting or {})!r}, instruction "
                    f"attributes={dict(instruction.attributes or {})!r}",
                ))
                continue

            if operation in {"Store", "store"} and len(instruction.args) == 2:
                source, address = instruction.args
                # A scatter writes through a computed address; every cached
                # register must yield to the ordering of real memory. The
                # source's own read below may still be served from cache
                # first -- reading precedes the write.
                destination = address_slots.get(int(address.id), pointer(address))
                # An indexed destination has the element type of its base
                # span, not necessarily the scalar expression stored into
                # it.  Python commonly writes an integer loop/index value to
                # a default float work array.  Loading/storing in the source
                # type writes only four bytes of an eight-byte element and is
                # both numerically wrong and ABI-corrupting.  Reconcile at
                # the store boundary exactly as scalar result cells do.
                destination_type = span_address_types.get(
                    int(address.id), _value_llvm_type(source),
                )
                source_dtype = _integer_storage_dtype(
                    _value_llvm_type(source), _unsigned_value(source),
                )
                destination_dtype = _integer_storage_dtype(
                    destination_type,
                    span_address_unsigned.get(int(address.id), _unsigned_value(source)),
                )
                if integer_narrowing_bounds(source_dtype, destination_dtype) is not None:
                    own_type = _value_llvm_type(source)
                    body.extend(
                        f"  {line}" for line in integer_narrowing_lines(
                            source_dtype, destination_dtype, own_type,
                            load_as(source, own_type, f"store.narrow.{tag}"),
                            f"%store.narrow.{tag}",
                        )
                    )
                loaded_value = load_as(
                    source, destination_type, f"store.{tag}",
                    target_unsigned=span_address_unsigned.get(int(address.id), False),
                )
                body.append(
                    f"  store {destination_type} {loaded_value}, "
                    f"ptr {destination}, align {_align(destination_type)}"
                )
                register_cache.clear()
                continue

            callee = instruction.attributes.get("callee")
            if callee is not None:
                # A callee may write caller storage through the pointer ABI
                # (aliased IO is a design feature); registers read before the
                # call must not serve reads after it.
                register_cache.clear()
                symbol = str(callee)
                if (instruction.attributes.get("external_reference")
                        and instruction.attributes.get("external_result_sequence") == "bytes"):
                    attrs = instruction.attributes
                    plan = llvm_binary_reference_plan(
                        module.metadata.get("shell_io", {}),
                        frozenset((attrs["external_identity"],)),
                    )
                    sequences = tuple(attrs.get("external_argument_sequences") or ())
                    encodings = tuple((int(item["position"]), str(item["encoding"]))
                                      for item in sequences)
                    if (attrs["external_identity"] != plan["identity"]
                            or attrs["extraction_identity"] != plan["identity"]
                            or "llvm" not in attrs["shell_profiles"]
                            or any(attrs.get(key) != plan[key] for key in (
                                "external_domain", "native_abi", "shell_abi", "runtime_owner"))
                            or attrs.get("external_result_length") != plan["result_length"]
                            or attrs.get("external_result_length_argument") != plan["result_length_argument"]
                            or encodings != plan["argument_sequences"]
                            or encodings not in {(), ((0, "octets"),)}
                            or attrs.get("keyword_names")
                            or len(instruction.args) != 1 or result is None
                            or (not sequences and _value_llvm_type(instruction.args[0]) != "i64")
                            or _value_llvm_type(result) != "ptr"):
                        raise ValueError("LLVM binary call disagrees with its external reference plan")
                    table = module.sequence_tables.get(name)
                    descriptor = None if table is None else table.by_id(
                        int(attrs["external_result_sequence_id"])
                    )
                    if (descriptor is None or len(descriptor.column_value_ids) != 1
                            or tuple(descriptor.column_dtypes) != ("int64",)
                            or descriptor.key_columns or descriptor.child_pools
                            or descriptor.live_flags_value_id is not None or any(descriptor.column_shapes)
                            or descriptor.status_address_id is None):
                        raise ValueError("binary external result requires one resident int64 column and status")
                    data, length, capacity, status = (
                        values_by_function[name][int(member)] for member in (
                            *descriptor.column_value_ids, descriptor.length_address_id,
                            descriptor.capacity_value_id, descriptor.status_address_id,
                        )
                    )
                    if tuple(map(_value_llvm_type, (length, capacity, status))) != ("i64", "i64", "i32"):
                        raise ValueError("binary external result has incompatible sequence counters")
                    callsite = int(attrs["external_callsite_id"])
                    thunk = external_reference_thunk_symbol(name, callsite, plan["identity"])
                    record = {
                        **plan, "symbol": thunk, "function": name, "callsite_id": callsite,
                        "argument_sequences": sequences,
                        "argument_dtypes": ("int64",), "result_dtype": "bytes_sequence",
                    }
                    if external_thunks.setdefault(thunk, record) != record:
                        raise ValueError("conflicting LLVM external reference occurrence")
                    if plan["native_abi"] == "turing-system-v1":
                        entropy_plan = llvm_entropy_plan(module.metadata["shell_io"])
                    # Reserve can relocate the arena. Acquire the column from
                    # its own cell here, after reserve, on the authored edge.
                    column = pointer(data)
                    if descriptor.heap_owner_value_id is not None:
                        column = heap_arena(column, int(data.id))
                    if sequences:
                        source = table.by_id(int(sequences[0]["sequence_id"]))
                        if (source is None or len(source.column_value_ids) != 1
                                or tuple(source.column_dtypes) != ("int64",)
                                or source.key_columns or source.child_pools
                                or source.live_flags_value_id is not None or any(source.column_shapes)):
                            raise ValueError("binary external argument requires a dense int64 octet column")
                        source_data, source_length = (
                            values_by_function[name][int(member)]
                            for member in (*source.column_value_ids, source.length_address_id)
                        )
                        if _value_llvm_type(source_length) != "i64":
                            raise ValueError("binary external argument requires int64 length")
                        source_column = pointer(source_data)
                        if source.heap_owner_value_id is not None:
                            source_column = heap_arena(source_column, int(source_data.id))
                        inputs = (source_column, pointer(source_length))
                    else:
                        inputs = (pointer(instruction.args[0]),)
                    args = (*inputs, column, pointer(length),
                            pointer(capacity), pointer(status))
                    operands = ", ".join(f"ptr {arg}" for arg in args)
                    body.append(f"  call void @{thunk}({operands})")
                    body.append(f"  store ptr {column}, ptr {pointer(result)}, align 8")
                    continue
                if instruction.attributes.get("native_heap_abi") == "copy_elements":
                    from .ssa_heap_allocation import validate_heap_copy, HEAP_COPY_SYMBOL
                    try:
                        destination, source, count_value, layout = validate_heap_copy(instruction)
                    except (KeyError, ValueError) as error:
                        shortfalls.append(LLVMEmissionShortfall(name, symbol, str(error)))
                        continue
                    count = load_as(count_value, "i64", f"heap.copy.count.{tag}")
                    prefix = f"heap.copy.{tag}"
                    maximum = (2**63 - 1 - 8) // layout.byte_size
                    source_address = load_as(source, "ptr", f"heap.copy.source.{tag}")
                    destination_address = load_as(destination, "ptr", f"heap.copy.destination.{tag}")
                    body.extend((
                        f"  %{prefix}.valid = icmp ule i64 {count}, {maximum}",
                        f"  br i1 %{prefix}.valid, label %{prefix}.ready, label %{prefix}.failure",
                        f"{prefix}.failure:",
                        "  call void @llvm.trap()",
                        "  unreachable",
                        f"{prefix}.ready:",
                        f"  %{prefix}.bytes = mul i64 {count}, {layout.byte_size}",
                        f"  call void @{HEAP_COPY_SYMBOL}(ptr {destination_address}, ptr {source_address}, "
                        f"i64 %{prefix}.bytes, i1 false)",
                    ))
                    block_exit_label[active_block] = f"{prefix}.ready"
                    register_cache.clear()
                    continue
                from .ssa_heap_allocation import HEAP_RELEASE_SYMBOL, require_heap_owner
                if instruction.attributes.get("native_heap_abi") == "release_owner":
                    try:
                        if symbol != HEAP_RELEASE_SYMBOL or len(instruction.args) != 1 or result is not None:
                            raise ValueError("heap release requires one owner and no result")
                        require_heap_owner(instruction.args[0])
                    except ValueError as error:
                        shortfalls.append(LLVMEmissionShortfall(name, symbol, str(error)))
                        continue
                    body.append(f"  call void @{HEAP_RELEASE_SYMBOL}(ptr {pointer(instruction.args[0])})")
                    register_cache.clear()
                    continue
                if symbol == "turing_validation_error":
                    error_code = int(instruction.attributes.get(
                        "error_code", 0
                    ))
                    body.append(
                        "  call void @turing_validation_error"
                        f"(i32 {error_code})"
                    )
                    kernels_used.add(symbol)
                    continue
                tensor_operation = instruction.attributes.get("tensor_operation")
                exact_literal = _scalar_i64_equality_literal(instruction, symbol)
                if exact_literal is not None:
                    integer = load_as(instruction.args[0], "i64", f"scalar.eq.{tag}")
                    comparison = f"%scalar.eq.result.{tag}"
                    body.extend((
                        f"  {comparison} = icmp eq i64 {integer}, {exact_literal}",
                        f"  store i1 {comparison}, ptr {pointer(result)}, align 1",
                    ))
                    continue
                if (
                    instruction.res is not None
                    and tensor_operation is not None
                    and symbol in {
                        "binary_double", "binary_scalar_double", "unary_double",
                    }
                ):
                    # Repository SSA keeps tensor calls semantic: operands and
                    # result are SSA values, while element count, C opcode and
                    # scalar direction remain attributes/shape facts. Expand
                    # that boundary here instead of requiring precompile SSA
                    # to carry one backend's private C ABI as fake operands.
                    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
                        c_tensor_opcode,
                    )

                    opcode = c_tensor_opcode(str(tensor_operation))
                    result_count = _value_element_count(instruction.res)
                    if opcode is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name,
                            symbol,
                            f"no C tensor opcode for {tensor_operation!r}",
                        ))
                        continue
                    opcode_kind, opcode_value = opcode
                    destination = pointer(instruction.res)
                    if symbol == "unary_double":
                        if opcode_kind != "unary" or len(instruction.args) != 1:
                            shortfalls.append(LLVMEmissionShortfall(
                                name,
                                symbol,
                                "semantic unary call has an invalid operand layout",
                            ))
                            continue
                        source = pointer(instruction.args[0])
                        body.append(
                            f"  call void @unary_double(ptr {source}, "
                            f"ptr {destination}, i32 {result_count}, "
                            f"i32 {opcode_value})"
                        )
                        kernels_used.add(symbol)
                        continue
                    if opcode_kind != "binary":
                        shortfalls.append(LLVMEmissionShortfall(
                            name,
                            symbol,
                            "semantic binary call resolved to a non-binary opcode",
                        ))
                        continue
                    if symbol == "binary_double":
                        if len(instruction.args) != 2:
                            shortfalls.append(LLVMEmissionShortfall(
                                name,
                                symbol,
                                "semantic binary call requires two operands",
                            ))
                            continue
                        left = pointer(instruction.args[0])
                        right = pointer(instruction.args[1])
                        body.append(
                            f"  call void @binary_double(ptr {left}, ptr {right}, "
                            f"ptr {destination}, i32 {result_count}, "
                            f"i32 {opcode_value})"
                        )
                        kernels_used.add(symbol)
                        continue

                    reverse = bool(instruction.attributes.get("reverse", False))
                    scalar_literal = instruction.attributes.get("right_scalar")
                    array_argument = None
                    scalar_rendering = None
                    if scalar_literal is not None and len(instruction.args) == 1:
                        array_argument = instruction.args[0]
                        scalar_rendering = _double_literal(float(scalar_literal))
                    elif len(instruction.args) == 2:
                        left, right = instruction.args
                        left_count = _value_element_count(left)
                        right_count = _value_element_count(right)
                        if left_count == result_count and right_count == 1:
                            array_argument, scalar_argument = left, right
                        elif left_count == 1 and right_count == result_count:
                            array_argument, scalar_argument = right, left
                            reverse = not reverse
                        else:
                            scalar_argument = None
                        if array_argument is not None and scalar_argument is not None:
                            scalar_rendering = load_as(
                                scalar_argument,
                                "double",
                                f"semantic.scalar.{result_id}",
                            )
                    if array_argument is None or scalar_rendering is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name,
                            symbol,
                            "semantic scalar binary call has an invalid operand layout",
                        ))
                        continue
                    if _value_llvm_type(array_argument) != "double" or _value_llvm_type(result) != "double":
                        shortfalls.append(LLVMEmissionShortfall(
                            name, symbol,
                            "double tensor kernel requires double input and output storage",
                        ))
                        continue
                    source = pointer(array_argument)
                    body.append(
                        f"  call void @binary_scalar_double(ptr {source}, "
                        f"double {scalar_rendering}, ptr {destination}, "
                        f"i32 {result_count}, i32 {opcode_value}, "
                        f"i32 {int(reverse)})"
                    )
                    kernels_used.add(symbol)
                    continue
                try:
                    returns, argument_types = _kernel_signature(symbol)
                except (KeyError, ValueError):
                    returns = ""
                    argument_types = ()
                if symbol in {
                    "cast_double_to_int_values",
                    "cast_double_to_float_values",
                    "cast_double_to_double_values",
                    "cast_double_to_bool_values",
                }:
                    arguments = list(instruction.args)
                    output_argument = instruction.attributes.get(
                        "ssa_output_argument"
                    )
                    if output_argument is not None:
                        position = int(output_argument)
                        if (
                            position < len(arguments)
                            and result is not None
                            and int(arguments[position].id) == int(result.id)
                        ):
                            del arguments[position]
                    if len(arguments) not in {1, 2} or result is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, symbol,
                            "semantic cast call requires one source and an "
                            "optional explicit element count",
                        ))
                        continue
                    destination = (
                        output_pointer.get(result_id) or pointer(result)
                    )
                    count = (
                        str(result_count)
                        if len(arguments) == 1 else
                        load_as(
                            arguments[1], "i32",
                            f"semantic.cast.count.{result_id}",
                        )
                    )
                    body.append(
                        f"  call void @{symbol}(ptr {pointer(arguments[0])}, "
                        f"ptr {destination}, i32 {count})"
                    )
                    kernels_used.add(symbol)
                    continue
                if argument_types or returns:
                    kernels_used.add(symbol)
                    arguments = list(instruction.args)
                    output_argument = instruction.attributes.get("ssa_output_argument")
                    if output_argument is not None and len(arguments) < len(argument_types):
                        arguments.insert(int(output_argument), result)
                    rendered: list[str] = []
                    for position, (argument_type, argument) in enumerate(zip(argument_types, arguments)):
                        # An owned carrier holds its arena's address; the
                        # kernel's span formal receives that arena (as the C
                        # module lane passes the carrier local).
                        rendered.append(
                            f"ptr {heap_arena(pointer(argument), int(argument.id))}"
                            if argument_type == "ptr"
                            and int(argument.id) in local_owned_carriers
                            else f"ptr {pointer(argument)}"
                            if argument_type == "ptr"
                            else f"{argument_type} {load_as(argument, argument_type, f'{tag}.{position}')}"
                        )
                    if len(rendered) != len(argument_types):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, symbol, "authored call arity does not match its definition",
                        ))
                        continue
                    joined = ", ".join(rendered)
                    if returns == "void":
                        body.append(f"  call void @{symbol}({joined})")
                    elif result is not None:
                        call_result = f"%call.{tag}"
                        body.append(f"  {call_result} = call {returns} @{symbol}({joined})")
                        body.append(
                            f"  store {returns} {call_result}, ptr {pointer(result)}, "
                            f"align {_align(returns)}"
                        )
                    continue

                if symbol in reachable or symbol in piece_records:
                    callee_outputs = function_outputs[symbol]
                    declared_ids = tuple(map(
                        int, instruction.attributes.get("output_ids", ())
                    ))
                    declared_positions = tuple(map(
                        int,
                        instruction.attributes.get(
                            "output_positions", range(len(declared_ids))
                        ),
                    ))
                    declared_slots = tuple(map(
                        int,
                        instruction.attributes.get(
                            "output_slots", range(len(declared_ids))
                        ),
                    ))
                    selected = aggregate_positions.get(
                        (name, result_id), tuple(range(len(callee_outputs)))
                    )
                    # Program: declared Sum over a tensor; region 5 returns
                    # (view storage, shape, rank) and the folded view leaves
                    # the call selecting Ret slots (1, 2).  Wrong record: the
                    # callee's outputs are those selected Ret positions
                    # renumbered 0..k-1 (function_output_ret_positions), but
                    # the call read result_ptrs[slot] by the raw Ret slot, so
                    # the shape (slot 1) took the rank cell and both region 6
                    # operands were the rank: the runtime broadcast guard
                    # failed (code 100).  Rule: a slot names a Ret position;
                    # its out parameter is that position's index among the
                    # callee's published outputs.
                    callee_ret_positions = function_output_ret_positions.get(
                        symbol
                    )

                    def callee_output_index(slot: int) -> int:
                        if callee_ret_positions is None:
                            return int(slot)
                        if int(slot) in callee_ret_positions:
                            return callee_ret_positions.index(int(slot))
                        return -1
                    projections = projection_values.get(result_id, {})
                    forwarded = forwarded_aggregate_calls.get(name)
                    if (
                        forwarded is not None
                        and int(forwarded[0]) == result_id
                        and str(forwarded[1]) == symbol
                    ):
                        # Forwarding maps by OUTPUT ID -- output_pointer is
                        # that map.  Positional %out.i handed the wrapper's
                        # 7 selected out params the callee's FIRST seven
                        # outputs (velocity_x into the wave slot) and wrote
                        # the rest past the parameter list.
                        result_ptrs = []
                        for output_index, value in enumerate(callee_outputs):
                            known = output_pointer.get(int(value.id))
                            if known is not None:
                                result_ptrs.append(known)
                                continue
                            llvm_type = _value_llvm_type(value)
                            count = _value_element_count(value)
                            temporary = (
                                f"%forward.output.{tag}.{output_index}"
                            )
                            body.append(
                                f"  {temporary} = alloca {llvm_type}, "
                                f"i64 {count}, align {max(8, _align(llvm_type))}"
                            )
                            result_ptrs.append(temporary)
                    elif (
                        declared_ids
                        and "output_slots" in instruction.attributes
                        and len(declared_ids) == len(declared_positions)
                        == len(declared_slots)
                        and all(
                            0 <= callee_output_index(slot) < len(callee_outputs)
                            for slot in declared_slots
                        )
                    ):
                        selected_position_by_slot = dict(zip(
                            map(callee_output_index, declared_slots),
                            declared_positions,
                        ))
                        result_ptrs = []
                        for output_index, value in enumerate(callee_outputs):
                            position = selected_position_by_slot.get(
                                output_index
                            )
                            projected = (
                                None if position is None
                                else projections.get(position)
                            )
                            if projected is not None:
                                result_ptrs.append(pointer(projected))
                            else:
                                llvm_type = _value_llvm_type(value)
                                count = _value_element_count(value)
                                temporary = (
                                    f"%call.output.{tag}.{output_index}"
                                )
                                body.append(
                                    f"  {temporary} = alloca {llvm_type}, "
                                    f"i64 {count}, align {max(8, _align(llvm_type))}"
                                )
                                result_ptrs.append(temporary)
                    elif declared_ids:
                        if len(selected) != len(callee_outputs):
                            # SAY WHICH ONES, AND SAY WHY THIS BRANCH RAN.
                            # The branch above resolves exactly this case by
                            # mapping declared positions onto real callee
                            # output indices, but it is only reachable when
                            # the call carries `output_slots`. Without that
                            # attribute control arrives here, where the only
                            # rule is exact equality -- so the actionable
                            # facts are that the correlation is ABSENT, and
                            # which declared entries have no callee output.
                            # Printing two id lists and leaving the reader to
                            # diff them costs an afternoon; caller and callee
                            # ids are independent numbering domains, so the
                            # diff is not even meaningful by value.
                            had_slots = "output_slots" in instruction.attributes
                            surplus = tuple(
                                declared_ids[position]
                                for position in selected
                                if position >= len(callee_outputs)
                                and position < len(declared_ids)
                            )
                            shortfalls.append(LLVMEmissionShortfall(
                                name,
                                symbol,
                                f"the call selects {len(selected)} aggregate "
                                f"position(s) but the callee produces "
                                f"{len(callee_outputs)} output(s), and the "
                                f"call carries no output_slots correlation "
                                f"({'present' if had_slots else 'ABSENT'}) "
                                f"to say which position is which output. "
                                f"Positions beyond the callee's outputs: "
                                f"{surplus!r}. Emit `output_slots` at the "
                                f"call (see fortran_c_shell's physical "
                                f"result bindings) so declared positions map "
                                f"onto callee output indices; caller and "
                                f"callee ids are independent numbering "
                                f"domains and must not be matched by value. "
                                f"declared={declared_ids!r} selected="
                                f"{selected!r}",
                            ))
                            continue
                        result_ptrs = []
                        for output_index, position in enumerate(selected):
                            projected = projections.get(position)
                            if projected is not None:
                                result_ptrs.append(pointer(projected))
                            else:
                                value = callee_outputs[output_index]
                                llvm_type = _value_llvm_type(value)
                                count = _value_element_count(value)
                                temporary = (
                                    f"%call.output.{tag}.{output_index}"
                                )
                                body.append(
                                    f"  {temporary} = alloca {llvm_type}, "
                                    f"i64 {count}, align {max(8, _align(llvm_type))}"
                                )
                                result_ptrs.append(temporary)
                    else:
                        if len(callee_outputs) == 1 and result is not None:
                            result_ptrs = [pointer(result)]
                        else:
                            result_ptrs = []
                            for output_index, value in enumerate(callee_outputs):
                                llvm_type = _value_llvm_type(value)
                                count = _value_element_count(value)
                                temporary = f"%call.output.{tag}.{output_index}"
                                body.append(
                                    f"  {temporary} = alloca {llvm_type}, i64 {count}, align {max(8, _align(llvm_type))}"
                                )
                                result_ptrs.append(temporary)
                    semantic_arguments = list(instruction.args)
                    expected_argument_count = len(
                        module.functions[symbol].args
                    )
                    if len(semantic_arguments) > expected_argument_count:
                        surplus = semantic_arguments[expected_argument_count:]
                        if all(
                            (value.accounting or {}).get(
                                "linked_call_frame_storage"
                            )
                            for value in surplus
                        ):
                            # Source linking can retain caller-owned storage
                            # placeholders after the callee has internalized
                            # those temporaries.  They are neither semantic
                            # operands nor callee outputs.  Passing them
                            # positionally shifts the real output pointers and
                            # silently writes results into the caller frame.
                            semantic_arguments = semantic_arguments[
                                :expected_argument_count
                            ]
                        else:
                            shortfalls.append(LLVMEmissionShortfall(
                                name,
                                symbol,
                                "repository call has surplus non-frame "
                                f"arguments: actual={len(semantic_arguments)}, "
                                f"expected={expected_argument_count}",
                            ))
                            continue
                    if len(semantic_arguments) != expected_argument_count:
                        callee_formals = module.functions[symbol].args
                        row_receipts = {
                            key: instruction.attributes.get(key)
                            for key in (
                                "ssa_deferred_record_row",
                                "ssa_deferred_record_slots",
                                "ssa_record_row_expanded_from",
                                "ssa_record_slots_expanded",
                                "ssa_record_row_identity",
                                "sequence_id",
                            )
                            if key in instruction.attributes
                        }
                        shortfalls.append(LLVMEmissionShortfall(
                            name,
                            symbol,
                            "repository call argument count does not match "
                            f"callee ABI: actual={len(semantic_arguments)}, "
                            f"expected={expected_argument_count}; actual ids="
                            f"{tuple(int(value.id) for value in semantic_arguments)!r}; "
                            f"formal ids={tuple(int(value.id) for value in callee_formals)!r}; "
                            f"row receipts={row_receipts!r}; unresolved rows="
                            f"{tuple(function.metadata.get('unresolved_record_sequence_rows', ()))!r}",
                        ))
                        continue
                    # A pointer ABI does not erase the pointed-to type.
                    # uint64 and int64 share i64 but differ at every signed
                    # operation in the callee. Require an explicit conversion
                    # before the call rather than reinterpret its caller slot.
                    call_type_disagreements = []
                    for position, (argument, formal) in enumerate(zip(
                        semantic_arguments, module.functions[symbol].args,
                    )):
                        actual = values_by_function[name].get(int(argument.id), argument)
                        actual_type, formal_type = _value_llvm_type(actual), _value_llvm_type(formal)
                        if actual_type in _INTEGER_LLVM_TYPES and formal_type in _INTEGER_LLVM_TYPES:
                            if (actual_type != formal_type
                                    or _unsigned_value(actual) != _unsigned_value(formal)):
                                call_type_disagreements.append((position, actual.dtype, formal.dtype))
                    if call_type_disagreements:
                        shortfalls.append(LLVMEmissionShortfall(name, symbol,
                            "call integer storage requires explicit conversion: "
                            + repr(call_type_disagreements)))
                        continue
                    from .ssa_call_operand_extents import (
                        undersized_call_message, undersized_call_operands,
                    )
                    undersized = undersized_call_operands(
                        module, name, symbol, semantic_arguments,
                    )
                    if undersized:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, symbol,
                            undersized_call_message(symbol, undersized),
                        ))
                        continue
                    required_positions = callee_aggregate_parameter_positions.get(
                        symbol, ()
                    )
                    if required_positions:
                        # The callee will GetElementPtr past this argument's
                        # first pointer-sized slot, so it must already be a
                        # materialized `%aggregate.NN` table (built earlier
                        # in THIS emission when its producer's aggregate
                        # result escapes whole -- see above). Anything else
                        # -- most dangerously, an ordinary scalar/tensor
                        # buffer that merely happens to be the semantically
                        # "right" argument -- has no second pointer-sized
                        # slot to read: the callee loads whatever bytes
                        # follow that one buffer's allocation, dereferences
                        # them as a pointer, and writes through it. That is
                        # heap corruption with no Python-visible cause, and
                        # it is exactly what a native access violation deep
                        # inside compiled code, with no informative
                        # traceback, looks like from here.
                        unresolved = [
                            (position, int(argument.id))
                            for position, argument in enumerate(semantic_arguments)
                            if position in required_positions
                            and not str(
                                pointers.get(int(argument.id), "")
                            ).startswith("%aggregate.")
                        ]
                        if unresolved:
                            shortfalls.append(LLVMEmissionShortfall(
                                name,
                                symbol,
                                "call argument position(s) "
                                f"{[position for position, _ in unresolved]!r} "
                                f"feed {symbol}, whose body unpacks that "
                                "parameter as a pointer table, but the "
                                "supplied value id(s) "
                                f"{[value_id for _, value_id in unresolved]!r} "
                                "were never materialized as one in this "
                                "caller -- the producer that should have "
                                "built this aggregate is missing or its "
                                "result was not linked through",
                            ))
                            continue
                    call_args = [
                        pointer(argument) for argument in semantic_arguments
                    ]
                    if len(result_ptrs) != len(callee_outputs):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, symbol,
                            "live aggregate projections do not match callee "
                            f"outputs: pointers={len(result_ptrs)}, "
                            f"outputs={len(callee_outputs)}, "
                            f"selected={selected!r}, declared={declared_ids!r}",
                        ))
                        continue
                    piece = piece_records.get(symbol)
                    if piece is not None:
                        # The piece's exported entry takes one pointer table
                        # in its own buffer order (inputs then outputs, by
                        # the piece's value ids) and one int32 extent table.
                        callee_function = module.functions[symbol]
                        callee_arg_ids = [int(v.id) for v in callee_function.args]
                        callee_out_ids = [int(v.id) for v in callee_outputs]
                        piece_values = {int(v.id): v for v in callee_function.args}
                        piece_values.update({int(v.id): v for v in callee_outputs})
                        slots: list[str] = []
                        for value_id in piece["buffer_order"]:
                            value_id = int(value_id)
                            if value_id in callee_arg_ids:
                                slots.append(call_args[callee_arg_ids.index(value_id)])
                            elif value_id in callee_out_ids:
                                slots.append(result_ptrs[callee_out_ids.index(value_id)])
                            else:
                                shortfalls.append(LLVMEmissionShortfall(
                                    name, symbol,
                                    f"LLVM piece buffer {value_id} is neither a "
                                    "formal nor an output of the piece",
                                ))
                                slots.append("null")
                        extent_values: list[int] = []
                        for value_id, kind, axis in piece["extent_order"]:
                            value = piece_values.get(int(value_id))
                            shape = tuple(int(n) for n in (getattr(value, "shape", None) or ()))
                            if kind in {"numel", "element_count"}:
                                count = 1
                                for n in shape:
                                    count *= n
                                extent_values.append(count)
                            elif kind == "rank":
                                extent_values.append(len(shape))
                            elif kind in {"dim", "shape"} and axis is not None and axis < len(shape):
                                extent_values.append(shape[axis])
                            else:
                                shortfalls.append(LLVMEmissionShortfall(
                                    name, symbol,
                                    f"LLVM piece extent {(value_id, kind, axis)!r} is not static",
                                ))
                                extent_values.append(0)
                        table = f"%piece.buffers.{tag}"
                        extents_table = f"%piece.extents.{tag}"
                        body.append(f"  {table} = alloca ptr, i64 {max(len(slots), 1)}, align 8")
                        for slot_index, slot in enumerate(slots):
                            body.append(
                                f"  %piece.slot.{tag}.{slot_index} = getelementptr ptr, "
                                f"ptr {table}, i64 {slot_index}")
                            body.append(
                                f"  store ptr {slot}, ptr %piece.slot.{tag}.{slot_index}, align 8")
                        body.append(
                            f"  {extents_table} = alloca i32, i64 {max(len(extent_values), 1)}, align 4")
                        for extent_index, extent in enumerate(extent_values):
                            body.append(
                                f"  %piece.extent.{tag}.{extent_index} = getelementptr i32, "
                                f"ptr {extents_table}, i64 {extent_index}")
                            body.append(
                                f"  store i32 {extent}, ptr %piece.extent.{tag}.{extent_index}, align 4")
                        if piece.get("binding") == "runtime-slot":
                            body.extend(llvm_slot_call(
                                entry_name, external_slot_index[symbol], len(slot_functions),
                                tag, table, extents_table))
                            # The slot call is this lowered external call's
                            # emission: DERIVED from its
                            # ``external_call_lowering`` row, which derives
                            # from the symbolic callsite rows.
                            span.take(
                                UnitKind.CALL, result=instruction.res,
                                args=tuple(instruction.args or ()),
                                spelling=f"{piece['external']} slot "
                                f"{external_slot_index[symbol]}",
                                instruction=instruction,
                                extra_cells=lowered_external_call_cells(
                                    emission, name, instruction),
                            )
                        else:
                            body.append(
                                f"  call void @{piece['symbol']}(ptr {table}, ptr {extents_table})")
                            linked_pieces[str(piece["symbol"])] = str(piece["llvm_ir"])
                    else:
                        internal_call_records.append((
                            internal_symbols.get(name),
                            internal_symbols[symbol],
                            (*call_args, *result_ptrs),
                        ))
                        body.append(
                            f"  call void @{internal_symbols[symbol]}("
                            + ", ".join(f"ptr {value}" for value in (
                                *call_args, *result_ptrs,
                                *(("%extents",) if symbol in extent_users else ()),
                            ))
                            + ")"
                        )
                        if _propagates_fault_after_call(
                            module, name, symbol, fault_exits,
                        ):
                            # The callee may have left through its fault
                            # exit without writing its outputs: leave as
                            # this function's own fault exit does.
                            prefix = f"fault.propagate.{tag}"
                            body.extend((
                                f"  %{prefix}.code = call i32 "
                                "@turing_validation_error_pending()",
                                f"  %{prefix}.set = icmp ne i32 %{prefix}.code, 0",
                                f"  br i1 %{prefix}.set, label %{prefix}.exit, "
                                f"label %{prefix}.continue",
                                f"{prefix}.exit:",
                                "  ret void",
                                f"{prefix}.continue:",
                            ))
                            block_exit_label[active_block] = f"{prefix}.continue"
                            register_cache.clear()
                    if result is not None:
                        if forwarded is not None and int(forwarded[0]) == result_id:
                            # The call already wrote the wrapper's public
                            # outputs.  Its aggregate result has no independent
                            # storage and must not be reconstructed from local
                            # pointers.
                            pass
                        elif len(callee_outputs) == 1 and not declared_ids:
                            pointers[result_id] = result_ptrs[0]
                        else:
                            if "output_slots" in instruction.attributes:
                                aggregate_members[result_id] = {
                                    position: result_ptrs[callee_output_index(slot)]
                                    for position, slot in zip(
                                        declared_positions, declared_slots
                                    )
                                    if 0 <= callee_output_index(slot) < len(result_ptrs)
                                }
                            else:
                                aggregate_members[result_id] = {
                                    original_position: result_ptrs[index]
                                    for index, original_position in enumerate(
                                        selected
                                    )
                                    if index < len(result_ptrs)
                                }
                            # An in/out-aliased output has no distinct out
                            # parameter -- the callee writes through the
                            # argument's own storage.  Its aggregate position
                            # must still resolve, or the unpack walks past
                            # the alloca and reads garbage (the fluid wave
                            # chain read exactly that).
                            declared_output_ids = tuple(
                                int(output_id) for output_id in (
                                    instruction.attributes.get("output_ids")
                                    or ()
                                )
                            )
                            output_positions = tuple(map(
                                int,
                                instruction.attributes.get(
                                    "output_positions",
                                    range(len(declared_output_ids)),
                                ),
                            ))
                            for original_position, output_id in zip(
                                output_positions, declared_output_ids
                            ):
                                known = pointers.get(int(output_id))
                                if known is not None:
                                    aggregate_members[result_id].setdefault(
                                        original_position, known,
                                    )
                            # The projection map above IS the aggregate: a
                            # runtime pointer table restates compile-time
                            # knowledge as memory indirection, and every
                            # projection that missed the map read past the
                            # table -- undefined behavior varying run to
                            # run.  Materialize the table ONLY when the
                            # aggregate value itself escapes whole.
                            if (name, result_id) in aggregate_escapes_whole:
                                aggregate_result_ptrs = (
                                    [result_ptrs[slot] for slot in declared_slots]
                                    if "output_slots" in instruction.attributes
                                    and len(declared_slots) == len(declared_ids)
                                    and all(
                                        0 <= slot < len(result_ptrs)
                                        for slot in declared_slots
                                    )
                                    else result_ptrs
                                )
                                aggregate = f"%aggregate.{tag}"
                                body.append(
                                    f"  {aggregate} = alloca ptr, i64 "
                                    f"{len(aggregate_result_ptrs)}, align 8"
                                )
                                for output_index, result_pointer in enumerate(
                                    aggregate_result_ptrs
                                ):
                                    slot = (
                                        f"%aggregate.output.slot.{tag}."
                                        f"{output_index}"
                                    )
                                    body.append(
                                        f"  {slot} = getelementptr ptr, ptr "
                                        f"{aggregate}, i64 {output_index}"
                                    )
                                    body.append(
                                        f"  store ptr {result_pointer}, ptr "
                                        f"{slot}, align 8"
                                    )
                                pointers[result_id] = aggregate
                    continue

            if (
                (
                    operation in {"Cast", "CastLike", "cast_like"}
                    # Program: ``AbstractTensor.all(ep == t, dim=1).to(dtype=
                    # "int64")`` (scratch lit2w/c5).  Wrong record: the
                    # tensor-op cast spellings (``_CAST_OPERATIONS``: ``to``,
                    # ``to_dtype``, ``astype``) reached LLVM under their own
                    # names with no emission.  Rule: with one source they are
                    # the span cast to the result's declared dtype.
                    or (
                        operation in {"to", "to_dtype", "astype"}
                        and len(instruction.args) == 1
                    )
                )
                and result is not None
                and instruction.args
                and _declared_span_rank(result) > 0
            ):
                result_type = _value_llvm_type(result)
                source = instruction.args[0]
                source_type = _value_llvm_type(source)
                total = _span_element_count(
                    name, result, tag, body,
                    public_span_value, module_extent_slot,
                    descriptor_element_count,
                )
                if total is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"elementwise {operation} over span %t{result_id} "
                        "needs its extents, and no public origin declares "
                        "them; refusing to emit a one-element stand-in",
                    ))
                    continue
                entry_label = block_exit_label.get(
                    active_block or "", active_block or "entry",
                )
                head = f"cast.head.{tag}"
                loop_body = f"cast.body.{tag}"
                done = f"cast.done.{tag}"
                index = f"%cast.i.{tag}"
                nxt = f"%cast.next.{tag}"
                body.extend((
                    f"  br label %{head}",
                    f"{head}:",
                    f"  {index} = phi i32 [ 0, %{entry_label} ], "
                    f"[ {nxt}, %{loop_body} ]",
                    f"  %cast.more.{tag} = icmp slt i32 {index}, {total}",
                    f"  br i1 %cast.more.{tag}, label %{loop_body}, "
                    f"label %{done}",
                    f"{loop_body}:",
                ))
                loaded = f"%cast.source.{tag}"
                if _declared_span_rank(source) > 0:
                    body.append(
                        f"  {loaded}.addr = getelementptr {source_type}, "
                        f"ptr {pointer(source)}, i32 {index}"
                    )
                    body.append(
                        f"  {loaded} = load {source_type}, "
                        f"ptr {loaded}.addr, align {_align(source_type)}"
                    )
                else:
                    body.append(
                        f"  {loaded} = load {source_type}, "
                        f"ptr {pointer(source)}, align {_align(source_type)}"
                    )
                converted = convert_loaded(
                    loaded, source_type, result_type, f"cast.{tag}",
                    source_unsigned=_unsigned_value(source), target_unsigned=_unsigned_value(result),
                )
                body.extend((
                    f"  %cast.dst.{tag} = getelementptr {result_type}, "
                    f"ptr {pointer(result)}, i32 {index}",
                    f"  store {result_type} {converted}, "
                    f"ptr %cast.dst.{tag}, align {_align(result_type)}",
                    f"  {nxt} = add i32 {index}, 1",
                    f"  br label %{head}",
                    f"{done}:",
                ))
                if active_block is not None:
                    block_exit_label[active_block] = done
                register_cache.clear()
                continue

            if operation == "BitCast" and result is not None and len(instruction.args) == 1:
                # Same-width reinterpretation.  The bits are the DTYPE's: a
                # float32 scalar lives in a double slot, so the operand is
                # loaded at its dtype's own width (exact, it was a float32),
                # retyped by LLVM's ``bitcast``, and the result converted
                # into its slot (an fpext for a float32 result, also exact).
                source_type = _llvm_type_for_dtype(instruction.args[0].dtype)
                bits_type = _llvm_type_for_dtype(result.dtype)
                result_type = _value_llvm_type(result)
                if (_llvm_bit_width(source_type) is None
                        or _llvm_bit_width(source_type) != _llvm_bit_width(bits_type)):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"bitcast {instruction.args[0].dtype} to {result.dtype} "
                        "changes width",
                    ))
                    continue
                operand = load_as(
                    instruction.args[0], source_type, f"bitcast.{tag}",
                )
                register = f"%bitcast.{tag}"
                body.append(
                    f"  {register} = bitcast {source_type} {operand} to {bits_type}"
                )
                stored = convert_loaded(
                    register, bits_type, result_type, f"bitcast.store.{tag}",
                )
                body.append(
                    f"  store {result_type} {stored}, ptr {pointer(result)}, "
                    f"align {_align(result_type)}"
                )
                register_cache.clear()
                continue

            if operation in {"Cast", "CastLike", "cast_like"} and result is not None and instruction.args:
                result_type = _value_llvm_type(result)
                if contract_integer_narrowing(instruction):
                    own_type = _value_llvm_type(instruction.args[0])
                    body.extend(
                        f"  {line}" for line in integer_narrowing_lines(
                            instruction.args[0].dtype, result.dtype, own_type,
                            load_as(instruction.args[0], own_type, f"cast.narrow.{tag}"),
                            f"%cast.narrow.{tag}",
                        )
                    )
                rendered = load_as(
                    instruction.args[0], result_type, f"cast.{tag}",
                    target_unsigned=_unsigned_value(result)
                )
                cast_target = pointer(result)
                body.append(
                    f"  store {result_type} {rendered}, ptr {cast_target}, "
                    f"align {_align(result_type)}"
                )
                if _reuse_registers and cast_target.startswith(_CACHEABLE_SLOT):
                    register_cache[cast_target] = (rendered, result_type)
                else:
                    register_cache.clear()
                continue

            if (
                operation in {"Select", "where"}
                and result is not None
                and len(instruction.args) == 3
            ):
                # Select(mask, when_true, when_false); the mask reaches i1
                # through the same truthiness conversion every other target
                # applies, so a numeric mask needs no separate opcode.
                result_type = _value_llvm_type(result)
                if _declared_span_rank(result) > 0:
                    # A Select is elementwise over every declared span,
                    # including a static (4,) Precision limb. The prior
                    # runtime-only guard stored one scalar in that limb and
                    # collapse then read three uninitialized elements.
                    # _span_element_count reads the posted extent for dynamic
                    # spans and the stated shape for static ones.
                    total = _span_element_count(
                        name, result, tag, body,
                        public_span_value, module_extent_slot,
                        descriptor_element_count,
                    )
                    if total is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"select over span %t{result_id} needs its "
                            "extents; refusing a one-element stand-in",
                        ))
                        continue
                    if any(
                        _declared_span_rank(argument) not in {
                            0, _declared_span_rank(result),
                        }
                        for argument in instruction.args
                    ):
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"select over span %t{result_id} "
                            "mixes operand ranks; a runtime broadcast is not stated",
                        ))
                        continue
                    scalar_sides = {
                        position: (
                            load_as(argument, "i1", f"select.{tag}.s{position}")
                            if position == 0 else
                            load_as(argument, result_type, f"select.{tag}.s{position}")
                        )
                        for position, argument in enumerate(instruction.args)
                        if _declared_span_rank(argument) == 0
                    }
                    span_sides = {
                        position: pointer(argument)
                        for position, argument in enumerate(instruction.args)
                        if position not in scalar_sides
                    }
                    destination = pointer(result)
                    entry_label = block_exit_label.get(
                        active_block or "", active_block or "entry",
                    )
                    head, loop_body, done = (
                        f"sel.head.{tag}", f"sel.body.{tag}", f"sel.done.{tag}",
                    )
                    index, nxt = f"%sel.i.{tag}", f"%sel.next.{tag}"
                    body.append(f"  br label %{head}")
                    body.append(f"{head}:")
                    body.append(
                        f"  {index} = phi i32 [ 0, %{entry_label} ], "
                        f"[ {nxt}, %{loop_body} ]"
                    )
                    body.append(f"  %sel.more.{tag} = icmp slt i32 {index}, {total}")
                    body.append(
                        f"  br i1 %sel.more.{tag}, label %{loop_body}, label %{done}"
                    )
                    body.append(f"{loop_body}:")
                    lanes = []
                    for position, argument in enumerate(instruction.args):
                        if position in scalar_sides:
                            lanes.append(scalar_sides[position])
                            continue
                        stored_type = _value_llvm_type(argument)
                        address = f"%sel.op.{tag}.{position}.addr"
                        loaded = f"%sel.op.{tag}.{position}"
                        body.append(
                            f"  {address} = getelementptr {stored_type}, "
                            f"ptr {span_sides[position]}, i32 {index}"
                        )
                        body.append(
                            f"  {loaded} = load {stored_type}, ptr {address}, "
                            f"align {_align(stored_type)}"
                        )
                        wanted = "i1" if position == 0 else result_type
                        lanes.append(convert_loaded(
                            loaded, stored_type, wanted, f"sel.{tag}.{position}",
                            source_unsigned=_unsigned_value(argument),
                        ))
                    chosen = f"%sel.val.{tag}"
                    body.append(
                        f"  {chosen} = select i1 {lanes[0]}, "
                        f"{result_type} {lanes[1]}, {result_type} {lanes[2]}"
                    )
                    body.append(
                        f"  %sel.dst.{tag} = getelementptr {result_type}, "
                        f"ptr {destination}, i32 {index}"
                    )
                    body.append(
                        f"  store {result_type} {chosen}, ptr %sel.dst.{tag}, "
                        f"align {_align(result_type)}"
                    )
                    body.append(f"  {nxt} = add i32 {index}, 1")
                    body.append(f"  br label %{head}")
                    body.append(f"{done}:")
                    if active_block is not None:
                        block_exit_label[active_block] = done
                    register_cache.clear()
                    continue
                mask = load_as(instruction.args[0], "i1", f"select.{tag}")
                when_true = load_as(
                    instruction.args[1], result_type, f"select.{tag}.true",
                )
                when_false = load_as(
                    instruction.args[2], result_type, f"select.{tag}.false",
                )
                register = f"%select.{tag}"
                body.append(
                    f"  {register} = select i1 {mask}, "
                    f"{result_type} {when_true}, {result_type} {when_false}"
                )
                body.append(
                    f"  store {result_type} {register}, "
                    f"ptr {pointer(result)}, align 8"
                )
                continue

            axis = (instruction.attributes or {}).get("axis")
            if axis is None:
                axis = (instruction.attributes or {}).get("dim")
            if (
                str(operation).casefold() in {"sum", "prod", "mean", "max", "min"}
                and axis is not None
                and result is not None
                and instruction.args
                # builtin ``min(n, 3)`` carries its second operand as
                # ``dim``; a scalar has no axis to reduce.
                and (
                    tuple(instruction.args[0].shape or ())
                    or int((instruction.args[0].accounting or {}).get(
                        "program_abi_rank"
                    ) or 0)
                )
            ):
                # Program: ``def f(y): return y.max(axis=0)`` with y (2, 3).
                # Rule (as in C): one result per lane of the kept axes,
                # row-major, folded along the axis in index order; max/min
                # take numpy's rule, so a NaN in the lane is its result.
                reduced_op = str(operation).casefold()
                source = instruction.args[0]
                shape = tuple(source.shape or ())
                if (
                    not isinstance(axis, int) or not shape
                    or not all(isinstance(item, int) for item in shape)
                    or not -len(shape) <= axis < len(shape)
                ):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"{operation} over axis {axis!r} of shape {shape!r} "
                        "needs one in-range integer axis of a static shape",
                    ))
                    continue
                axis %= len(shape)
                length = shape[axis]
                inner = _math.prod(shape[axis + 1:])
                lanes = _math.prod(shape[:axis]) * inner
                if _math.prod(tuple(result.shape or ())) != lanes or (
                    length == 0 and reduced_op in {"max", "min"}
                ):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"{operation} over axis {axis} of {shape!r} into "
                        f"{tuple(result.shape or ())!r} (an empty max/min "
                        "axis raises in numpy)",
                    ))
                    continue
                source_type = _value_llvm_type(source)
                result_type = _value_llvm_type(result)
                accumulator_type = "double" if (
                    result_type == "double" or reduced_op == "mean"
                ) else result_type
                if accumulator_type not in {"i32", "i64", "double"}:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"{operation} over an axis into {accumulator_type}",
                    ))
                    continue
                floating = accumulator_type == "double"
                entry_label = block_exit_label.get(
                    active_block or "", active_block or "entry",
                )
                lane, lane_next = f"%ax.l.{tag}", f"%ax.l.next.{tag}"
                step, step_next = f"%ax.k.{tag}", f"%ax.k.next.{tag}"
                acc, acc_next = f"%ax.acc.{tag}", f"%ax.acc.next.{tag}"
                outer_head, outer_body = f"ax.oh.{tag}", f"ax.ob.{tag}"
                inner_head, inner_body = f"ax.ih.{tag}", f"ax.ib.{tag}"
                inner_done, done = f"ax.id.{tag}", f"ax.done.{tag}"

                def lane_element(at: str, label: str) -> str:
                    body.append(
                        f"  %ax.addr.{label}.{tag} = getelementptr "
                        f"{source_type}, ptr {pointer(source)}, i64 {at}"
                    )
                    body.append(
                        f"  %ax.v.{label}.{tag} = load {source_type}, ptr "
                        f"%ax.addr.{label}.{tag}, align {_align(source_type)}"
                    )
                    return convert_loaded(
                        f"%ax.v.{label}.{tag}", source_type, accumulator_type,
                        f"ax.{label}.{tag}",
                    )

                ordered = reduced_op in {"max", "min"}
                body.append(f"  br label %{outer_head}")
                body.append(f"{outer_head}:")
                body.append(
                    f"  {lane} = phi i64 [ 0, %{entry_label} ], "
                    f"[ {lane_next}, %{inner_done} ]"
                )
                body.append(f"  %ax.omore.{tag} = icmp slt i64 {lane}, {lanes}")
                body.append(
                    f"  br i1 %ax.omore.{tag}, label %{outer_body}, label %{done}"
                )
                body.append(f"{outer_body}:")
                body.append(f"  %ax.lo.{tag} = udiv i64 {lane}, {inner}")
                body.append(f"  %ax.li.{tag} = urem i64 {lane}, {inner}")
                body.append(
                    f"  %ax.lb.{tag} = mul i64 %ax.lo.{tag}, {length * inner}"
                )
                body.append(f"  %ax.base.{tag} = add i64 %ax.lb.{tag}, %ax.li.{tag}")
                if ordered:
                    initial = lane_element(f"%ax.base.{tag}", "first")
                    first = "1"
                else:
                    initial = literal(1 if reduced_op == "prod" else 0, accumulator_type)
                    first = "0"
                body.append(f"  br label %{inner_head}")
                body.append(f"{inner_head}:")
                body.append(
                    f"  {step} = phi i64 [ {first}, %{outer_body} ], "
                    f"[ {step_next}, %{inner_body} ]"
                )
                body.append(
                    f"  {acc} = phi {accumulator_type} [ {initial}, %{outer_body} ], "
                    f"[ {acc_next}, %{inner_body} ]"
                )
                body.append(f"  %ax.imore.{tag} = icmp slt i64 {step}, {length}")
                body.append(
                    f"  br i1 %ax.imore.{tag}, label %{inner_body}, label %{inner_done}"
                )
                body.append(f"{inner_body}:")
                body.append(f"  %ax.ko.{tag} = mul i64 {step}, {inner}")
                body.append(f"  %ax.at.{tag} = add i64 %ax.base.{tag}, %ax.ko.{tag}")
                item = lane_element(f"%ax.at.{tag}", "row")
                if reduced_op in {"sum", "mean"}:
                    body.append(
                        f"  {acc_next} = {'fadd' if floating else 'add'} "
                        f"{accumulator_type} {acc}, {item}"
                    )
                elif reduced_op == "prod":
                    body.append(
                        f"  {acc_next} = {'fmul' if floating else 'mul'} "
                        f"{accumulator_type} {acc}, {item}"
                    )
                else:
                    greatest = reduced_op == "max"
                    if floating:
                        for rendered_line in _max_template(
                            max_step_rule(instruction) or NUMPY, greatest,
                        ).format(acc, item, out=acc_next).splitlines():
                            body.append(f"  {rendered_line}")
                    else:
                        body.append(
                            f"  %ax.keep.{tag} = icmp {'sgt' if greatest else 'slt'} "
                            f"{accumulator_type} {item}, {acc}"
                        )
                        body.append(
                            f"  {acc_next} = select i1 %ax.keep.{tag}, "
                            f"{accumulator_type} {item}, {accumulator_type} {acc}"
                        )
                body.append(f"  {step_next} = add i64 {step}, 1")
                body.append(f"  br label %{inner_head}")
                body.append(f"{inner_done}:")
                value = acc
                if reduced_op == "mean":
                    body.append(
                        f"  %ax.mean.{tag} = fdiv double {acc}, "
                        f"{literal(float(length), 'double')}"
                    )
                    value = f"%ax.mean.{tag}"
                stored = convert_loaded(
                    value, accumulator_type, result_type, f"ax.store.{tag}",
                )
                body.append(
                    f"  %ax.dst.{tag} = getelementptr {result_type}, "
                    f"ptr {pointer(result)}, i64 {lane}"
                )
                body.append(
                    f"  store {result_type} {stored}, ptr %ax.dst.{tag}, "
                    f"align {_align(result_type)}"
                )
                body.append(f"  {lane_next} = add i64 {lane}, 1")
                body.append(f"  br label %{outer_head}")
                body.append(f"{done}:")
                if active_block is not None:
                    block_exit_label[active_block] = done
                register_cache.clear()
                continue

            selector = _reduction_read_as_selector(operation, instruction)
            if selector is not None:
                shortfalls.append(LLVMEmissionShortfall(name, operation, selector))
                continue
            # The fused-module emitter and the reference evaluator both
            # resolve graph-native scalar names (``equal``, ``less_equal``,
            # and their siblings) through this shared vocabulary.  Keep the
            # single-function path on the same spelling before asking its
            # likeness table; otherwise valid scalar comparisons have no
            # entry even though Eq/Le/etc. are already defined below.
            operation = TENSOR_OPERATION_SCALAR_SPELLING.get(
                operation.casefold(), operation,
            )
            template = scalar_likeness(
                operation,
                precision_section=bool(
                    instruction.attributes.get("precision_section")
                ),
                max_rule=max_step_rule(instruction),
            )
            if (
                template is not None
                and result is not None
                and _declared_span_rank(result) > 0
            ):
                # An elementwise operation whose RESULT is a span is an array
                # operation, and rendering it as one scalar load/op/store
                # writes exactly one element of it. Fortran gets this right
                # from the same SSA because its declaration carries the rank
                # (`t122 = t120 + 0.0` over `t122(e1, e2)` is a whole-array
                # assignment); the rank lives in accounting, not in `.shape`,
                # so a backend that sizes from `.shape` alone silently
                # degrades a whole-array assignment to its first cell. That
                # is what left `state.height = state.next_height + 0.0`
                # updating 1 of 16 cells.
                element_type = _value_llvm_type(result)
                total = _span_element_count(
                    name, result, tag, body,
                    public_span_value, module_extent_slot,
                    descriptor_element_count,
                )
                if total is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"elementwise {operation} over span %t{result_id} "
                        "needs its extents, and no public origin declares "
                        "them; refusing to emit a one-element stand-in",
                    ))
                    continue
                # Every other runtime-sized operand is read over the result's
                # trip count, so its own extents must agree at run time.  A
                # runtime broadcast is not stated by the planner's law; a
                # mismatch raises (77) instead of reading past a buffer.
                if _runtime_sized_span(result) and any(
                    _declared_span_rank(argument) not in {
                        0, _declared_span_rank(result),
                    }
                    for argument in instruction.args
                ):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"elementwise {operation} over runtime-sized span "
                        f"%t{result_id} mixes operand ranks; a runtime "
                        "broadcast is not stated",
                    ))
                    continue
                extent_operand = _elementwise_extent_operand(instruction)
                geometry_table = (getattr(module, "tensor_tables", {}) or {}).get(name)

                def shared_geometry(argument: _Any) -> bool:
                    # Tensors sharing one geometry name the same exact shape/
                    # rank/count SSA values in their dynamic descriptors
                    # (``tensor_ssa_lowering``): equal by construction, as
                    # region 7's mask and term over the Sum's index axis.
                    if geometry_table is None:
                        return False
                    left = geometry_table.by_id(int(argument.id))
                    right = geometry_table.by_id(int(result.id))
                    triple = ("shape_value_id", "rank_value_id",
                              "element_count_value_id")
                    return (
                        left is not None and right is not None
                        and left.metadata_state == right.metadata_state == "dynamic"
                        and all(getattr(left, key) is not None for key in triple)
                        and tuple(getattr(left, key) for key in triple)
                        == tuple(getattr(right, key) for key in triple)
                    )

                checked = [
                    argument for argument in instruction.args
                    if _runtime_sized_span(argument)
                    and argument is not extent_operand
                    and not shared_geometry(argument)
                ]
                # Axis by axis: equal element counts over different extents
                # ((2, 3) against (3, 2)) are a broadcast error in Python.
                result_public = public_span_value(name, int(result.id))
                checked_publics = [
                    public_span_value(name, int(argument.id))
                    for argument in checked
                ]
                if checked and (
                    result_public is None
                    or any(public is None for public in checked_publics)
                ):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"elementwise {operation} over span %t{result_id} "
                        "reads a runtime-sized operand whose extents no "
                        "public origin declares",
                    ))
                    continue
                operand_counts = []
                for position, argument_public in enumerate(checked_publics):
                    if int(argument_public) == int(result_public):
                        continue
                    for axis in range(_declared_span_rank(result)):
                        pair = []
                        for side, public_id in (
                            ("op", argument_public), ("res", result_public),
                        ):
                            slot = module_extent_slot(public_id, axis)
                            register = f"%ew.chk.{tag}.{position}.{axis}.{side}"
                            body.append(
                                f"  {register}.addr = getelementptr i32, "
                                f"ptr %extents, i64 {slot}"
                            )
                            body.append(
                                f"  {register} = load i32, ptr "
                                f"{register}.addr, align 4"
                            )
                            pair.append(register)
                        operand_counts.append(tuple(pair))
                if operand_counts:
                    entry_label = block_exit_label.get(
                        active_block or "", active_block or "entry",
                    )
                    agree = None
                    for position, (left, right) in enumerate(operand_counts):
                        same = f"%ew.same.{tag}.{position}"
                        body.append(f"  {same} = icmp eq i32 {left}, {right}")
                        if agree is not None:
                            joined = f"%ew.agree.{tag}.{position}"
                            body.append(f"  {joined} = and i1 {agree}, {same}")
                            same = joined
                        agree = same
                    mismatch = f"ew.mismatch.{tag}"
                    checked_label = f"ew.checked.{tag}"
                    body.append(
                        f"  br i1 {agree}, label %{checked_label}, "
                        f"label %{mismatch}"
                    )
                    body.append(f"{mismatch}:")
                    body.append("  call void @turing_validation_error(i32 77)")
                    body.append(f"  br label %{checked_label}")
                    body.append(f"{checked_label}:")
                    zero_trip = f"%ew.trip.{tag}"
                    body.append(
                        f"  {zero_trip} = phi i32 [ 0, %{mismatch} ], "
                        f"[ {total}, %{entry_label} ]"
                    )
                    total = zero_trip
                    if active_block is not None:
                        block_exit_label[active_block] = checked_label
                entry_label = block_exit_label.get(
                    active_block or "", active_block or "entry",
                )
                head = f"ew.head.{tag}"
                loop_body = f"ew.body.{tag}"
                done = f"ew.done.{tag}"
                index = f"%ew.i.{tag}"
                nxt = f"%ew.next.{tag}"
                body.append(f"  br label %{head}")
                body.append(f"{head}:")
                body.append(
                    f"  {index} = phi i32 [ 0, %{entry_label} ], "
                    f"[ {nxt}, %{loop_body} ]"
                )
                body.append(
                    f"  %ew.more.{tag} = icmp slt i32 {index}, {total}"
                )
                body.append(
                    f"  br i1 %ew.more.{tag}, label %{loop_body}, "
                    f"label %{done}"
                )
                body.append(f"{loop_body}:")
                # Rank changes the sweep, not the integer promotion law.
                # x:uint64[dynamic] + 2:int64 must not bypass the scalar
                # common-dtype refusal and reinterpret x's high bit as signed.
                integer_sides = [argument for argument in instruction.args
                                 if _value_llvm_type(argument) in _INTEGER_LLVM_TYPES
                                 and _value_llvm_type(argument) != "i1"]
                if (len({_unsigned_value(argument) for argument in integer_sides}) > 1
                        and not any(_value_llvm_type(argument) in _FLOAT_LLVM_TYPES
                                    for argument in instruction.args)):
                    shortfalls.append(LLVMEmissionShortfall(name, operation,
                        "mixed signed/unsigned arithmetic requires an explicit common dtype conversion"))
                    continue
                # A comparison computes in its operands' domain and stores
                # truth: an i1 element type would compare doubles as bits.
                compute_type = element_type
                predicate = is_predicate_operation(operation)
                if predicate:
                    operand_types = {
                        _value_llvm_type(argument)
                        for argument in instruction.args
                    }
                    compute_type = (
                        max(operand_types, key=lambda t: int(t[1:])) if operand_types <= _INTEGER_LLVM_TYPES
                        and operation in _INTEGER_COMPARISON
                        else "double"
                    )
                    # The logical templates are spelled over i1, as the scalar
                    # lane already computes them.  Program: ``a.logical_not()``
                    # on a bool tensor: the operand was converted to double
                    # and fed to ``xor i1`` ("defined with type 'double' but
                    # expected 'i1'", 2026-11-18, case 6393486c).  An operand in
                    # another storage is coerced to its truth value.
                    if operation in {"LAnd", "LOr", "LNot"}:
                        compute_type = "i1"
                # Program: ``(ep + t).sum()`` with ``ep`` (3, 2) and ``t``
                # (2,) (scratch lit2r/c2).  Wrong record: every span operand
                # was loaded at the result's flat index, so the (2,) row was
                # read at 0..5 -- past its buffer -- and LLVM returned 0 for
                # 135 with a clean audit.  Rule: an operand whose static
                # shape differs from the result's is indexed by NumPy's
                # broadcast law (axes aligned from the right; an extent-1 or
                # absent axis contributes 0); any other mismatch, or a rank
                # mismatch whose extents are not static, is refused.
                result_shape = tuple(map(int, getattr(result, "shape", ()) or ()))
                broadcast_index: dict[int, str] = {}
                refused_broadcast = False
                for position, argument in enumerate(instruction.args):
                    argument_rank = _declared_span_rank(argument)
                    if argument_rank <= 0:
                        continue
                    argument_shape = tuple(map(int, getattr(argument, "shape", ()) or ()))
                    if argument_shape == result_shape:
                        continue
                    if (
                        not result_shape or not argument_shape
                        or len(argument_shape) != argument_rank
                        or len(result_shape) != _declared_span_rank(result)
                        or len(argument_shape) > len(result_shape)
                        or any(
                            extent not in {1, result_shape[axis + len(result_shape) - len(argument_shape)]}
                            for axis, extent in enumerate(argument_shape)
                        )
                    ):
                        refused_broadcast = True
                        break
                    offset = len(result_shape) - len(argument_shape)
                    terms = []
                    operand_stride = 1
                    for axis in reversed(range(len(argument_shape))):
                        if argument_shape[axis] != 1:
                            result_axis = axis + offset
                            result_stride = 1
                            for later in result_shape[result_axis + 1:]:
                                result_stride *= int(later)
                            register = f"%ew.bc.{tag}.{position}.{axis}"
                            body.append(
                                f"  {register}.q = sdiv i32 {index}, {result_stride}"
                            )
                            body.append(
                                f"  {register}.c = srem i32 {register}.q, "
                                f"{int(result_shape[result_axis])}"
                            )
                            body.append(
                                f"  {register} = mul i32 {register}.c, {operand_stride}"
                            )
                            terms.append(register)
                        operand_stride *= int(argument_shape[axis])
                    current = "0" if not terms else terms[0]
                    for term_position, term in enumerate(terms[1:]):
                        summed = f"%ew.bcidx.{tag}.{position}.{term_position}"
                        body.append(f"  {summed} = add i32 {current}, {term}")
                        current = summed
                    broadcast_index[position] = current
                if refused_broadcast:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"elementwise {operation} over span %t{result_id} "
                        "has an operand whose shape does not broadcast to the "
                        "result by static extents; refusing to read it at the "
                        "result's flat index",
                    ))
                    continue
                operands = []
                for position, argument in enumerate(instruction.args):
                    slot = f"%ew.op.{tag}.{position}"
                    source_type = _value_llvm_type(argument)
                    if _declared_span_rank(argument) > 0:
                        body.append(
                            f"  {slot}.addr = getelementptr {source_type}, "
                            f"ptr {pointer(argument)}, i32 "
                            f"{broadcast_index.get(position, index)}"
                        )
                        body.append(
                            f"  {slot} = load {source_type}, "
                            f"ptr {slot}.addr, align {_align(source_type)}"
                        )
                    else:
                        # A rank-0 operand broadcasts, which is what `+ 0.0`
                        # over an array means. Load its own physical type;
                        # interpreting an i64 literal's bits as a double makes
                        # ``-1 * span`` a NaN before arithmetic even begins.
                        body.append(
                            f"  {slot} = load {source_type}, "
                            f"ptr {pointer(argument)}, align {_align(source_type)}"
                        )
                    operands.append(convert_loaded(
                        slot, source_type, compute_type,
                        f"ew.{tag}.{position}", source_unsigned=_unsigned_value(argument),
                        target_unsigned=_unsigned_value(result),
                    ))
                computed = f"%ew.val.{tag}"
                if compute_type in _INTEGER_LLVM_TYPES:
                    # token_kind_batch and c620: a rank-one integer span
                    # times a scalar reached ``fmul double`` with i64
                    # operands. The scalar emitter already owns the integer
                    # law; span rank changes the sweep, not the declared dtype.
                    lane_checked = (
                        compute_type == "i64"
                        and python_int_lane_overflow_checked(instruction)
                    )
                    if lane_checked and operation in {"Abs", "abs"}:
                        # |x| leaves int64 only at INT64_MIN, the one lane
                        # whose checked negation reports.
                        negated = integer_scalar_lines(
                            "Neg", compute_type, operands,
                            f"{computed}.neg", checked=True,
                        )
                        integer = None if negated is None else ([
                            *negated[0],
                            f"{computed}.below = icmp slt i64 "
                            f"{operands[0]}, 0",
                            f"{computed} = select i1 {computed}.below, "
                            f"i64 {computed}.neg, i64 {operands[0]}",
                        ], compute_type)
                    else:
                        integer = integer_scalar_lines(
                            operation, compute_type, operands, computed,
                            unsigned=_unsigned_value(instruction.args[0]),
                            checked=lane_checked,
                        )
                    if integer is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"integer elementwise {operation} has no "
                            f"LLVM emission for {compute_type}",
                        ))
                        continue
                    rendered = "\n".join(integer[0])
                else:
                    rendered = template.format(*operands, out=computed)
                for rendered_line in rendered.splitlines():
                    body.append(f"  {rendered_line}")
                if predicate and element_type != "i1":
                    computed = convert_loaded(
                        computed, "i1", element_type, f"ew.{tag}.truth",
                    )
                body.append(
                    f"  %ew.dst.{tag} = getelementptr {element_type}, "
                    f"ptr {pointer(result)}, i32 {index}"
                )
                body.append(
                    f"  store {element_type} {computed}, "
                    f"ptr %ew.dst.{tag}, align {_align(element_type)}"
                )
                body.append(f"  {nxt} = add i32 {index}, 1")
                body.append(f"  br label %{head}")
                body.append(f"{done}:")
                if active_block is not None:
                    block_exit_label[active_block] = done
                continue

            reduction_axis = instruction.attributes.get(
                "dim", instruction.attributes.get("axis"),
            )
            if (
                operation in {"all", "any", "sum"}
                and result is not None
                and instruction.args
                and type(reduction_axis) is int
                and tuple(result.shape or ())
                and tuple(instruction.args[0].shape or ())
                and all(
                    type(extent) is int and extent > 0
                    for extent in tuple(instruction.args[0].shape)
                )
            ):
                # Program: ``AbstractTensor.all(ep == t, dim=1)`` over a static
                # (6, 2) bool span (scratch lit2w/c5; YoungMan ``_edge_lookup``'s
                # ``all(edge_pairs == edge_tensor, dim=1)``).  Wrong record: only
                # the flat reduction to a scalar had LLVM emission; an axis
                # reduction whose result keeps a shape was refused ("operation
                # has no repository LLVM emission").  Rule: over static extents,
                # each result element o * inner + i reduces source elements
                # o * extent * inner + k * inner + i for k over the axis, with
                # the flat reduction's accumulators (and/or truth, add).
                source = instruction.args[0]
                source_shape = tuple(map(int, source.shape))
                rank = len(source_shape)
                axis_index = int(reduction_axis) % rank if rank else 0
                extent = source_shape[axis_index]
                inner = _math.prod(source_shape[axis_index + 1:]) or 1
                outer = _math.prod(source_shape[:axis_index]) or 1
                result_count = outer * inner
                if _math.prod(tuple(map(int, result.shape))) != result_count:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"axis {operation} over %t{int(source.id)}: result shape "
                        f"{tuple(result.shape)} is not the source {source_shape} "
                        f"reduced on axis {axis_index}",
                    ))
                    continue
                element_type = _value_llvm_type(source)
                result_type = _value_llvm_type(result)
                accumulator_type = (
                    "i1" if operation in {"any", "all"} else result_type
                )
                if accumulator_type not in {*_INTEGER_LLVM_TYPES, "double"}:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"axis {operation} reduction into {accumulator_type}",
                    ))
                    continue
                floating = accumulator_type == "double"
                entry_label = block_exit_label.get(
                    active_block or "", active_block or "entry",
                )
                ohead, obody, odone = (
                    f"axr.ohead.{tag}", f"axr.obody.{tag}", f"axr.odone.{tag}",
                )
                ihead, ibody, idone = (
                    f"axr.ihead.{tag}", f"axr.ibody.{tag}", f"axr.idone.{tag}",
                )
                j, jn = f"%axr.j.{tag}", f"%axr.jn.{tag}"
                k, kn = f"%axr.k.{tag}", f"%axr.kn.{tag}"
                acc, acc_next = f"%axr.acc.{tag}", f"%axr.accn.{tag}"
                if operation == "all":
                    initial = "true"
                elif operation == "any":
                    initial = "false"
                else:
                    initial = literal(0, accumulator_type)
                body.append(f"  br label %{ohead}")
                body.append(f"{ohead}:")
                body.append(
                    f"  {j} = phi i64 [ 0, %{entry_label} ], [ {jn}, %{idone} ]"
                )
                body.append(f"  %axr.more.{tag} = icmp slt i64 {j}, {result_count}")
                body.append(
                    f"  br i1 %axr.more.{tag}, label %{obody}, label %{odone}"
                )
                body.append(f"{obody}:")
                body.append(f"  %axr.o.{tag} = sdiv i64 {j}, {inner}")
                body.append(f"  %axr.i.{tag} = srem i64 {j}, {inner}")
                body.append(
                    f"  %axr.base.{tag} = mul i64 %axr.o.{tag}, {extent * inner}"
                )
                body.append(
                    f"  %axr.base2.{tag} = add i64 %axr.base.{tag}, %axr.i.{tag}"
                )
                body.append(f"  br label %{ihead}")
                body.append(f"{ihead}:")
                body.append(
                    f"  {k} = phi i64 [ 0, %{obody} ], [ {kn}, %{ibody} ]"
                )
                body.append(
                    f"  {acc} = phi {accumulator_type} [ {initial}, %{obody} ], "
                    f"[ {acc_next}, %{ibody} ]"
                )
                body.append(f"  %axr.kmore.{tag} = icmp slt i64 {k}, {extent}")
                body.append(
                    f"  br i1 %axr.kmore.{tag}, label %{ibody}, label %{idone}"
                )
                body.append(f"{ibody}:")
                body.append(f"  %axr.koff.{tag} = mul i64 {k}, {inner}")
                body.append(
                    f"  %axr.src.{tag} = add i64 %axr.base2.{tag}, %axr.koff.{tag}"
                )
                body.append(
                    f"  %axr.addr.{tag} = getelementptr {element_type}, "
                    f"ptr {pointer(source)}, i64 %axr.src.{tag}"
                )
                body.append(
                    f"  %axr.v.{tag} = load {element_type}, ptr %axr.addr.{tag}, "
                    f"align {_align(element_type)}"
                )
                if operation in {"any", "all"}:
                    if element_type in _FLOAT_LLVM_TYPES:
                        body.append(
                            f"  %axr.t.{tag} = fcmp une {element_type} %axr.v.{tag}, 0.0"
                        )
                    else:
                        body.append(
                            f"  %axr.t.{tag} = icmp ne {element_type} %axr.v.{tag}, 0"
                        )
                    joiner = "and" if operation == "all" else "or"
                    body.append(f"  {acc_next} = {joiner} i1 {acc}, %axr.t.{tag}")
                else:
                    item = convert_loaded(
                        f"%axr.v.{tag}", element_type, accumulator_type,
                        f"axr.cv.{tag}", source_unsigned=_unsigned_value(source),
                        target_unsigned=_unsigned_value(result),
                    )
                    if accumulator_type == "i64" and not _unsigned_value(result) and (
                        python_int_overflow_checked(instruction)
                    ):
                        body.extend(
                            f"  {line}" for line in integer_scalar_lines(
                                "Add", "i64", [acc, item], acc_next, checked=True,
                            )[0]
                        )
                    else:
                        body.append(
                            f"  {acc_next} = {'fadd' if floating else 'add'} "
                            f"{accumulator_type} {acc}, {item}"
                        )
                body.append(f"  {kn} = add i64 {k}, 1")
                body.append(f"  br label %{ihead}")
                body.append(f"{idone}:")
                stored = convert_loaded(
                    acc, accumulator_type, result_type, f"axr.store.{tag}",
                )
                body.append(
                    f"  %axr.dst.{tag} = getelementptr {result_type}, "
                    f"ptr {pointer(result)}, i64 {j}"
                )
                body.append(
                    f"  store {result_type} {stored}, ptr %axr.dst.{tag}, "
                    f"align {_align(result_type)}"
                )
                body.append(f"  {jn} = add i64 {j}, 1")
                body.append(f"  br label %{ohead}")
                body.append(f"{odone}:")
                if active_block is not None:
                    block_exit_label[active_block] = odone
                continue

            if (
                operation in {"max", "min", "all", "any", "sum"}
                and result is not None
                and (
                    len(instruction.args) == 1
                    or (operation == "sum" and len(instruction.args) == 2)
                )
                and not tuple(result.shape or ())
                and (
                    tuple(instruction.args[0].shape or ())
                    or (instruction.args[0].accounting or {}).get(
                        "program_abi_storage"
                    ) in {"span", "sequence"}
                    or (instruction.args[0].accounting or {}).get(
                        "heap_element_dtype"
                    ) is not None
                )
            ):
                # Program: ``xs = [6, 3, 6, n]; sum(xs)`` and ``max(xs)``
                # (c278, c150-c154; lane E).  Wrong record: a flat reduction
                # of a sequence to a scalar had no LLVM emission (``sum``) or
                # died in a binary template (``max``), so the C lane's rule
                # stood alone.  Rule, as in C: reduce over the static extent
                # or the sequence's own live length cell, left to right;
                # ``max``/``min`` of no rows raises error 74.
                source = instruction.args[0]
                accounting = dict(source.accounting or {})
                heap_layout = accounting.get("heap_element_dtype")
                if heap_layout is not None:
                    from ..transmogrifier.dtype_layout import layout_for
                    element_type = layout_for(heap_layout).llvm_type
                    base_pointer = load_as(source, "ptr", f"red.base.{tag}")
                else:
                    element_type = aggregate_constant_types.get(
                        int(source.id), _value_llvm_type(source),
                    )
                    base_pointer = pointer(source)
                if element_type == "ptr":
                    element_type = "i64"
                static_shape = tuple(source.shape or ())
                count = None
                if accounting.get("sequence_static_length") is not None:
                    count = str(int(accounting["sequence_static_length"]))
                elif static_shape and all(
                    isinstance(item, int) for item in static_shape
                ) and accounting.get("program_abi_storage") != "sequence" and (
                    # Program: ``ys = [5] * (n % 4); ys.append(n);
                    # sum(ys)`` (c407, E22a).  A heap cell's (1,) shape is
                    # the cell, not its rows; they are its live length.
                    heap_layout is None
                ):
                    # A span declared with a static shape has exactly that
                    # many elements (``y.max()`` over a (5,) span, as C
                    # reads it); a sequence's shape is its arena bound.
                    count = str(_math.prod(static_shape))
                else:
                    sequence_ids = {
                        int(candidate)
                        for candidate in (
                            accounting.get("sequence_id"),
                            accounting.get("compiler_frame_sequence_id"),
                            int(source.id),
                        )
                        if candidate is not None
                    }
                    lengths = tuple(
                        formal for formal in function.args
                        if (formal.accounting or {}).get("sequence_length_for")
                        is not None
                        and int(formal.accounting["sequence_length_for"])
                        in sequence_ids
                    )
                    direct = accounting.get("sequence_length_value_id")
                    if direct is not None:
                        lengths = tuple(
                            formal for formal in function.args
                            if int(formal.id) == int(direct)
                        ) or lengths
                    if len(lengths) == 1:
                        count = load_as(lengths[0], "i64", f"red.n.{tag}")
                if count is None and _runtime_sized_span(source):
                    # ``(x * y).sum()`` over runtime-sized spans: the span
                    # reduces over its element count, read from the extents
                    # vector as its elementwise producer is sized.
                    measured = _span_element_count(
                        name, source, f"red.{tag}", body,
                        public_span_value, module_extent_slot,
                        descriptor_element_count,
                    )
                    if measured is not None:
                        body.append(f"  %red.n64.{tag} = sext i32 {measured} to i64")
                        count = f"%red.n64.{tag}"
                if count is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"flat {operation} reduction over %t{int(source.id)} "
                        "has no static extent or live length cell",
                    ))
                    continue
                result_type = _value_llvm_type(result)
                accumulator_type = (
                    "i1" if operation in {"any", "all"} else result_type
                )
                if accumulator_type not in {*_INTEGER_LLVM_TYPES, "double"}:
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation,
                        f"flat {operation} reduction into {accumulator_type}",
                    ))
                    continue
                floating = accumulator_type == "double"
                entry_label = block_exit_label.get(
                    active_block or "", active_block or "entry",
                )
                fail = f"red.fail.{tag}"
                init = f"red.init.{tag}"
                head = f"red.head.{tag}"
                loop_body = f"red.body.{tag}"
                done = f"red.done.{tag}"
                index = f"%red.i.{tag}"
                nxt = f"%red.next.{tag}"
                acc = f"%red.acc.{tag}"
                acc_next = f"%red.acc.next.{tag}"
                ordered = operation in {"max", "min"}

                def element(at: str, label: str) -> str:
                    body.append(
                        f"  %red.addr.{label}.{tag} = getelementptr "
                        f"{element_type}, ptr {base_pointer}, i64 {at}"
                    )
                    body.append(
                        f"  %red.v.{label}.{tag} = load {element_type}, "
                        f"ptr %red.addr.{label}.{tag}, align {_align(element_type)}"
                    )
                    loaded = f"%red.v.{label}.{tag}"
                    if operation in {"any", "all"}:
                        truth = f"%red.t.{label}.{tag}"
                        if element_type in _FLOAT_LLVM_TYPES:
                            # NaN is truthy, as in Python.
                            body.append(
                                f"  {truth} = fcmp une {element_type} {loaded}, 0.0"
                            )
                        else:
                            body.append(
                                f"  {truth} = icmp ne {element_type} {loaded}, 0"
                            )
                        return truth
                    return convert_loaded(
                        loaded, element_type, accumulator_type,
                        f"red.{label}.{tag}", source_unsigned=_unsigned_value(source),
                        target_unsigned=_unsigned_value(result),
                    )

                if ordered:
                    body.append(f"  %red.empty.{tag} = icmp sle i64 {count}, 0")
                    body.append(
                        f"  br i1 %red.empty.{tag}, label %{fail}, label %{init}"
                    )
                    body.append(f"{fail}:")
                    body.append("  call void @turing_validation_error(i32 74)")
                    body.append(f"  br label %{done}")
                else:
                    body.append(f"  br label %{init}")
                body.append(f"{init}:")
                if ordered:
                    initial = element("0", "first")
                    first_index = "1"
                elif operation == "sum":
                    initial = (
                        load_as(instruction.args[1], accumulator_type, f"red.start.{tag}")
                        if len(instruction.args) == 2
                        else literal(0, accumulator_type)
                    )
                    first_index = "0"
                else:
                    initial = "true" if operation == "all" else "false"
                    first_index = "0"
                body.append(f"  br label %{head}")
                body.append(f"{head}:")
                body.append(
                    f"  {index} = phi i64 [ {first_index}, %{init} ], "
                    f"[ {nxt}, %{loop_body} ]"
                )
                body.append(
                    f"  {acc} = phi {accumulator_type} [ {initial}, %{init} ], "
                    f"[ {acc_next}, %{loop_body} ]"
                )
                body.append(f"  %red.more.{tag} = icmp slt i64 {index}, {count}")
                body.append(
                    f"  br i1 %red.more.{tag}, label %{loop_body}, label %{done}"
                )
                body.append(f"{loop_body}:")
                item = element(index, "row")
                if (
                    operation == "sum" and accumulator_type == "i64"
                    and not _unsigned_value(result)
                    and python_int_overflow_checked(instruction)
                ):
                    # ``sum(xs)`` of Python ints: each step is int ``+``.
                    body.extend(
                        f"  {line}" for line in integer_scalar_lines(
                            "Add", "i64", [acc, item], acc_next, checked=True,
                        )[0]
                    )
                elif operation == "sum":
                    body.append(
                        f"  {acc_next} = {'fadd' if floating else 'add'} "
                        f"{accumulator_type} {acc}, {item}"
                    )
                elif operation == "any":
                    body.append(f"  {acc_next} = or i1 {acc}, {item}")
                elif operation == "all":
                    body.append(f"  {acc_next} = and i1 {acc}, {item}")
                else:
                    keep = f"%red.take.{tag}"
                    if floating and max_step_rule(instruction) == PYTHON:
                        # Builtin ``max(xs)``: CPython's scan, where only a
                        # strictly greater row replaces the running value,
                        # so a leading NaN stays and a later one never wins.
                        body.append(
                            f"  {keep} = fcmp {'ogt' if operation == 'max' else 'olt'} "
                            f"double {item}, {acc}"
                        )
                    elif floating:
                        # NaN propagates, as in the C lane: once NaN no
                        # comparison displaces it, and a NaN row enters.
                        body.append(
                            f"  {keep}.cmp = fcmp {'ogt' if operation == 'max' else 'olt'} "
                            f"double {item}, {acc}"
                        )
                        body.append(f"  {keep}.nan = fcmp uno double {item}, {item}")
                        body.append(f"  {keep} = or i1 {keep}.cmp, {keep}.nan")
                    else:
                        body.append(
                            f"  {keep} = icmp {('u' if _unsigned_value(result) else 's') + ('gt' if operation == 'max' else 'lt')} "
                            f"{accumulator_type} {item}, {acc}"
                        )
                    body.append(
                        f"  {acc_next} = select i1 {keep}, "
                        f"{accumulator_type} {item}, {accumulator_type} {acc}"
                    )
                body.append(f"  {nxt} = add i64 {index}, 1")
                body.append(f"  br label %{head}")
                body.append(f"{done}:")
                reduced = f"%red.out.{tag}"
                incoming = [f"[ {acc}, %{head} ]"]
                if ordered:
                    incoming.insert(0, f"[ {literal(0, accumulator_type)}, %{fail} ]")
                body.append(
                    f"  {reduced} = phi {accumulator_type} " + ", ".join(incoming)
                )
                stored = convert_loaded(
                    reduced, accumulator_type, result_type, f"red.store.{tag}",
                )
                body.append(
                    f"  store {result_type} {stored}, ptr {pointer(result)}, "
                    f"align {_align(result_type)}"
                )
                if active_block is not None:
                    block_exit_label[active_block] = done
                register_cache.clear()
                continue

            if template is not None and result is not None:
                result_type = _value_llvm_type(result)
                operand_argument_types = [
                    _value_llvm_type(argument)
                    for argument in instruction.args
                ]
                # Promote, never demote. Taking the domain from args[0] alone
                # made a mixed operation run in whatever domain its FIRST
                # operand happened to have, so `Mul(int -1, float64 x)` --
                # how the lowering spells negation -- ran as an integer
                # multiply and `load_as` reached it by fptosi. Every
                # fractional operand truncated to zero, which silently
                # deleted whole terms from an expression rather than failing:
                # the compiled fluid step ignored six of its inputs and
                # never saw a tracer go negative.
                #
                # If any operand is floating point the operation is floating
                # point. That is the ordinary promotion rule, and it is the
                # safe direction: widening an integer operand is exact, while
                # narrowing a float discards its value. Where the DECLARED
                # result is integral the reconciliation below still converts
                # the result back.
                integer_arguments = [argument for argument in instruction.args
                                     if _value_llvm_type(argument) in _INTEGER_LLVM_TYPES
                                     and _value_llvm_type(argument) != "i1"]
                integer_signs = {_unsigned_value(argument) for argument in integer_arguments}
                if len(integer_signs) > 1 and not any(t in _FLOAT_LLVM_TYPES for t in operand_argument_types):
                    shortfalls.append(LLVMEmissionShortfall(name, operation,
                        "mixed signed/unsigned arithmetic requires an explicit common dtype conversion"))
                    continue
                compute_unsigned = next(iter(integer_signs), False)
                operand_type = (
                    "double" if any(t in _FLOAT_LLVM_TYPES for t in operand_argument_types)
                    else max(operand_argument_types, key=lambda t: int(t[1:]))
                    if operand_argument_types else result_type
                )
                if (
                    result_type in _INTEGER_LLVM_TYPES and result_type != "i1"
                    and operand_argument_types
                    and all(kind == "i1" for kind in operand_argument_types)
                ):
                    # Authored Python bool arithmetic has an integer result:
                    # True + True is int64 2, not add i1 followed by extension
                    # of the wrapped zero. The declared result owns this
                    # arithmetic domain; predicates and logical ops keep i1.
                    operand_type = result_type
                if (
                    operation in {"Add", "Sub", "Mul", "Neg"}
                    and result_type in _INTEGER_LLVM_TYPES
                    and operand_type in _INTEGER_LLVM_TYPES
                    and int(result_type[1:]) > int(operand_type[1:])
                ):
                    # Program: ``def root(n): return n * n`` whose product
                    # is declared int128 (an int64 x int64 interval, or the
                    # int overflow union's exact arm).  Wrong record: the
                    # multiply ran in the operands' i64 and its wrapped
                    # result was sign-extended, so 3037000500**2 came back
                    # negative.  Rule: the declared integer result is the
                    # domain; widening each operand first is exact, which is
                    # the module lane's rule.
                    operand_type = result_type
                # The logical templates are spelled over i1; an operand that
                # arrives in its double storage type must be coerced to a
                # boolean, not passed through in whatever width it was
                # stored (`or i1 <double>` fails LLVM verification).
                if operation in {"LAnd", "LOr", "LNot"}:
                    operand_type = "i1"
                if operation == "Div" and result_type in _FLOAT_LLVM_TYPES:
                    # Python ``/`` is true division: ``Div(i64, i64) ->
                    # float64`` divides the converted operands (``sdiv``
                    # truncated 7 / 2 to 3), as the module lane's
                    # declared-result rule already does.
                    operand_type = "double"
                operands = [
                    load_as(argument, operand_type, f"{tag}.{position}",
                            target_unsigned=compute_unsigned)
                    for position, argument in enumerate(instruction.args)
                ]
                register = f"%scalar.{tag}"
                if operand_type == "double" and python_int_true_division(instruction):
                    body.extend(
                        f"  {line}" for line in python_int_true_division_lines(
                            [
                                load_as(argument, "i64", f"{tag}.int.{position}")
                                for position, argument in enumerate(instruction.args)
                            ],
                            operands, register,
                        )
                    )
                integer_cast = {
                    "SiToFp": "sitofp",
                    "UiToFp": "uitofp",
                    "SExt": "sext",
                    "ZExt": "zext",
                }
                float_cast = {"FpToSi": "fptosi", "FpToUi": "fptoui"}
                if operation in integer_cast and len(operands) == 1:
                    body.append(
                        f"  {register} = {integer_cast[operation]} "
                        f"{operand_type} {operands[0]} to {result_type}"
                    )
                elif operation in float_cast and len(operands) == 1:
                    body.append(
                        f"  {register} = {float_cast[operation]} "
                        f"{operand_type} {operands[0]} to {result_type}"
                    )
                elif operand_type in _INTEGER_LLVM_TYPES:
                    integer = integer_scalar_lines(
                        operation, operand_type, operands, register,
                        unsigned=compute_unsigned,
                        checked=python_int_operation(instruction),
                        proven=not python_int_overflow_checked(instruction),
                        saturating=(instruction.attributes or {}).get("binding")
                        == "loop_induction_step",
                    )
                    if integer is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"integer scalar operation has no LLVM emission for {operand_type}",
                        ))
                        continue
                    integer_lines, result_type = integer
                    body.extend(f"  {line}" for line in integer_lines)
                else:
                    try:
                        rendered = template.format(*operands, out=register)
                    except IndexError:
                        # A flat tensor reduction (max/all/any over one
                        # operand) reached a scalar template of higher
                        # arity. The C module lane spells these directly;
                        # this lane records the missing emission instead of
                        # dying inside str.format.
                        shortfalls.append(LLVMEmissionShortfall(
                            name, operation,
                            f"{len(operands)}-operand {operation} does not "
                            "fit its scalar template; flat reduction "
                            "emission is not implemented on this lane",
                        ))
                        continue
                    for rendered_line in rendered.splitlines():
                        body.append(f"  {rendered_line}")
                    # Scalar likeness templates operate in the promoted
                    # operand domain.  Keep that actual register type until
                    # the declared-result reconciliation below.  Retaining
                    # the result's declared integer type here emitted, for
                    # example, ``store i32 %double_register`` when an integer
                    # compiler index was gated by a floating predicate.
                    result_type = (
                        "i1" if is_predicate_operation(operation)
                        else operand_type
                    )
                # The cell was alloca'd with the value's DECLARED type; a
                # narrower computed result stored raw left garbage bytes that
                # a later declared-type load reinterpreted (an i32 mul result
                # read back as double turned row*4 into a denormal ~0).
                declared_type = _value_llvm_type(result)
                body.extend(
                    f"  {line}" for line in python_int_narrowing_lines(
                        instruction, register, result_type, declared_type,
                        f"%narrow.{tag}",
                    )
                )
                if declared_type != result_type:
                    register = convert_loaded(
                        register, result_type, declared_type, f"declared.{tag}",
                        source_unsigned=compute_unsigned and not is_predicate_operation(operation),
                        target_unsigned=_unsigned_value(result),
                    )
                    result_type = declared_type
                scalar_target = pointer(result)
                body.append(
                    f"  store {result_type} {register}, ptr {scalar_target}, "
                    f"align {_align(result_type)}"
                )
                if _reuse_registers and scalar_target.startswith(_CACHEABLE_SLOT):
                    register_cache[scalar_target] = (register, result_type)
                else:
                    register_cache.clear()
                continue

            if operation.startswith("Exception"):
                # Program: ``raise ValueError("authored failure")`` under
                # ``try/finally`` (tests/test_source_c_exceptions.py), emitted
                # to LLVM. Wrong record: the backend-neutral SSA exception
                # operators (ssa_operator_failure_arms_and_thread_exceptions_
                # 2026-10-31) were materialized by C alone; this lane reported
                # ExceptionNone/Make/Take/Active/Raise as "operation has no
                # repository LLVM emission". Rule: the same operator, read from
                # the same SOURCE_EXCEPTION_OPERATION fact, materializes the
                # same turing_validation_runtime packet ABI as the C lane
                # (ssa_c_backend.py, its ``op.startswith("Exception")`` block),
                # refuses the same unowned payloads by the same names, and
                # posts its policy on LLVM_EXCEPTION_OPERATION, which the
                # audit reads exactly as it reads C_EXCEPTION_OPERATION.
                from .concordance_declarations import (
                    LLVM_EXCEPTION_OPERATION, SOURCE_EXCEPTION_OPERATION,
                )
                from .identity_concordance import Derived, Mode
                from .ssa_record_return_state import accepted_ssa_component
                from .frame_identity_book import _frame_owner_book
                from ..transmogrifier.dtype_layout import resolve as _resolve_dtype
                source_cell = instruction.attributes.get("exception_operation_cell")
                accepted = accepted_ssa_component(function)
                if source_cell is None or (emission is None and not accepted):
                    shortfalls.append(LLVMEmissionShortfall(
                        name, operation, "exception operation has no source contract",
                    ))
                    continue
                # An accepted component's exception carries a source Ref owned
                # by its retained leaf book: import that exact contract into
                # this emission before deriving the policy (as the C lane).
                source_book, source_digest = (
                    _frame_owner_book(function) if accepted else (emission, None)
                )
                source_receipt = (
                    emission.import_cell(source_book, source_cell, source_digest)
                    if emission is not None and source_book is not emission
                    else source_cell
                )
                fact = tuple(source_book.page(SOURCE_EXCEPTION_OPERATION).cell(
                    source_cell.row, source_cell.column,
                ))
                (_source_operation, exception_type, message, error_code, cause,
                 cause_argument, suppress_context, _normalization) = fact[:8]
                # Field 8 (constructor payload), where the record carries it.
                payload = fact[8] if len(fact) > 8 else ()

                def exception_text(text: str) -> str:
                    # The bytes of the C lane's ``_trace_text`` literal: a
                    # newline becomes a space, anything outside printable
                    # ASCII becomes ``?``; NUL-terminated module constant.
                    spelled = "".join(
                        " " if ch == "\n" else ch if 32 <= ord(ch) < 127 else "?"
                        for ch in str(text)
                    )
                    symbol = exception_texts.get(spelled)
                    if symbol is None:
                        symbol = f"@turing.exception.text.{len(exception_texts)}"
                        exception_texts[spelled] = symbol
                        encoded = "".join(
                            ch if ch not in {'"', "\\"} else f"\\{ord(ch):02X}"
                            for ch in spelled
                        )
                        exception_globals.append(
                            f"{symbol} = private unnamed_addr constant "
                            f"[{len(spelled) + 1} x i8] c\"{encoded}\\00\", align 1"
                        )
                        recorder.unit(
                            UnitKind.DECLARATION, exception_globals[-1],
                            result=result, spelling=symbol, instruction=instruction,
                        )
                    return symbol

                def store_exception_result(register: str, source_type: str) -> None:
                    if result is None:
                        return
                    declared = _value_llvm_type(result)
                    stored = convert_loaded(
                        register, source_type, declared, f"exception.{tag}",
                        target_unsigned=_unsigned_value(result),
                    )
                    body.append(
                        f"  store {declared} {stored}, ptr {pointer(result)}, "
                        f"align {_align(declared)}"
                    )

                prefix = f"exception.{tag}"
                policy = "native_record_and_control_edges"
                try:
                    if operation == "ExceptionNone":
                        store_exception_result("0", "i64")
                    elif operation in {"ExceptionMake", "ExceptionTake"}:
                        if (operation == "ExceptionMake" and cause_argument is not None
                                and (cause_argument >= len(instruction.args)
                                     or cause is None)):
                            raise ValueError("explicit exception cause lost its exact graph operand")
                        if operation == "ExceptionMake" and payload:
                            raise ValueError("raised exception constructor payload requires an owned native payload ABI")
                        message_arguments = len(instruction.args) - (1 if cause_argument is not None else 0)
                        if operation == "ExceptionMake" and message_arguments:
                            raise ValueError("dynamic raised message requires an owned native message ABI")
                        if operation == "ExceptionMake" and cause_argument is not None:
                            raise ValueError("explicit exception cause requires an owned native cause-chain ABI")
                        # turing_error_packet {u32 code, u64 worker_token,
                        # worker_function, exception_type, message, u8
                        # suppress_context}; zeroed as C's ``= {0}``.
                        packet_type = "{ i32, i64, ptr, ptr, ptr, i8 }"
                        entry_allocas.append(f"  %{prefix}.packet = alloca {packet_type}, align 8")
                        body.append(f"  store {packet_type} zeroinitializer, ptr %{prefix}.packet, align 8")
                        if operation == "ExceptionMake":
                            type_text = exception_text(exception_type) if exception_type else "null"
                            message_text = exception_text(message) if message is not None else "null"
                            body.append(
                                f"  call void @turing_error_packet_init(ptr %{prefix}.packet, "
                                f"i32 {int(error_code)}, ptr {type_text}, ptr {message_text}, "
                                f"i8 {1 if suppress_context else 0})"
                            )
                        else:
                            body.append(
                                f"  %{prefix}.taken = call i32 "
                                f"@turing_validation_error_take_active(ptr %{prefix}.packet)"
                            )
                        body.append(f"  %{prefix}.handle = ptrtoint ptr %{prefix}.packet to i64")
                        store_exception_result(f"%{prefix}.handle", "i64")
                    elif operation in {"ExceptionActive", "ExceptionMatch", "ExceptionRaise"}:
                        held = load_as(instruction.args[0], "i64", f"{prefix}.held")
                        body.append(f"  %{prefix}.packet = inttoptr i64 {held} to ptr")
                        if operation == "ExceptionActive":
                            # ``held != 0 && packet->code != 0``: the code is
                            # read only on the non-null edge.
                            entry_label = block_exit_label[active_block]
                            body.extend((
                                f"  %{prefix}.present = icmp ne i64 {held}, 0",
                                f"  br i1 %{prefix}.present, label %{prefix}.read, label %{prefix}.done",
                                f"{prefix}.read:",
                                f"  %{prefix}.code = load i32, ptr %{prefix}.packet, align 8",
                                f"  %{prefix}.coded = icmp ne i32 %{prefix}.code, 0",
                                f"  br label %{prefix}.done",
                                f"{prefix}.done:",
                                f"  %{prefix}.active = phi i1 [ false, %{entry_label} ], "
                                f"[ %{prefix}.coded, %{prefix}.read ]",
                            ))
                            block_exit_label[active_block] = f"{prefix}.done"
                            register_cache.clear()
                            store_exception_result(f"%{prefix}.active", "i1")
                        elif operation == "ExceptionMatch":
                            body.extend((
                                f"  %{prefix}.matches = call i32 @turing_error_packet_matches("
                                f"ptr %{prefix}.packet, ptr {exception_text(exception_type)})",
                                f"  %{prefix}.matched = icmp ne i32 %{prefix}.matches, 0",
                            ))
                            store_exception_result(f"%{prefix}.matched", "i1")
                        else:
                            body.append(
                                f"  call void @turing_validation_error_raise_packet(ptr %{prefix}.packet)"
                            )
                            store_exception_result("0", "i64")
                    elif operation == "ExceptionIndexType":
                        actual = instruction.args[0]
                        layout = _resolve_dtype(str(actual.dtype))
                        integer_index = (layout is not None and layout.kind in {"int", "uint", "bool"}
                                         and not tuple(actual.shape or ()))
                        store_exception_result("true" if integer_index else "false", "i1")
                    elif operation == "ExceptionLength":
                        sequence_table = getattr(module, "sequence_tables", {}).get(name)
                        descriptor = (None if sequence_table is None
                                      else sequence_table.by_id(int(instruction.args[0].id)))
                        if descriptor is None:
                            raise ValueError("protected indexing requires a bounded sequence storage descriptor")
                        length = values_by_function[name].get(int(descriptor.length_address_id))
                        if length is None:
                            raise ValueError("protected indexing has no resident length cell")
                        store_exception_result(load_as(length, "i64", f"{prefix}.length"), "i64")
                    else:
                        raise ValueError("exception operation has no LLVM materialization")
                except ValueError as error:
                    if emission is not None:
                        emission.post(LLVM_EXCEPTION_OPERATION, (source_cell, name, result_id),
                            (operation, tuple(v.id for v in instruction.args), "refused: " + str(error)),
                            stage=EMISSION_LLVM, provenance=Derived((source_receipt,)), mode=Mode.CONCORD)
                    shortfalls.append(LLVMEmissionShortfall(name, operation, str(error)))
                    continue
                exception_runtime_used = True
                if emission is not None:
                    policy_cell = emission.post(LLVM_EXCEPTION_OPERATION, (source_cell, name, result_id),
                        (operation, tuple(v.id for v in instruction.args), policy), stage=EMISSION_LLVM,
                        provenance=Derived((source_receipt,)), mode=Mode.CONCORD)
                    span.take(UnitKind.STATEMENT, result=result, args=instruction.args,
                              instruction=instruction, extra_cells=(policy_cell,))
                    span.pending = None
                continue

            if operation in {"Deploy", "Join"}:
                # A deployment boundary describes scheduling around the
                # numerical program, not a computation inside it. One native
                # module executes that program serially, so the marker has no
                # instruction of its own; it stays as a comment so the
                # structural boundary remains visible in the emitted IR. This
                # matches the Fortran lane exactly.
                body.append(f"  ; {operation} deployment boundary")
                continue

            # Descriptor getters can be present as dead planned outputs after
            # call specialization. They are omitted only when no selected ABI
            # result or live instruction consumes them.
            if operation == "getattr" and result is not None and result_id not in output_pointer:
                continue
            shortfalls.append(LLVMEmissionShortfall(
                name, operation, "operation has no repository LLVM emission",
            ))

        span.close()
        if not emitted_return:
            emit_return_values()
            span.take(UnitKind.OUTPUT_STORE, args=outputs)
            body.append("  ret void")
            span.take(UnitKind.RETURN)
        if not any(line.endswith(":") for line in body):
            body.insert(0, "entry:")
            recorder.unit(
                UnitKind.BLOCK_LABEL, body[0], spelling="entry",
                block=next(iter(function.blocks), None),
            )
        entry_label_index = next(
            (index for index, line in enumerate(body) if line.endswith(":")),
            0,
        )
        body[entry_label_index + 1:entry_label_index + 1] = entry_allocas
        # Frame storage spliced after the entry label, and its releases
        # spliced before every return: declared storage, no value of its own.
        for line in entry_allocas:
            recorder.unit(UnitKind.DECLARATION, line)
        if entry_frees:
            recorder.unit(UnitKind.STATEMENT, "\n".join(entry_frees))
        _release_frame_before_returns(body, entry_frees)
        recorder.unit(UnitKind.RETURN, "}")
        emitted_functions.append("\n".join((
            # ``internal``: these helpers exist only for the exported entry
            # wrapper below, and saying so is what LETS the optimizer inline
            # a single-caller region into its loop. Left external, a region
            # invoked once per element pays a full ABI call each time --
            # seventeen stack-argument stores per element on Win64 -- which
            # measured 3.6x the whole kernel's arithmetic at two limbs.
            header,
            *body,
            "}",
        )))
        # Finished (hashed) after ``_annotate_noalias`` rewrites the define
        # line, below: the function row hashes the text that ships.
        emitted_names.append(name)

    root = module.functions[function_name]
    root_outputs = function_outputs[function_name]
    from .ssa_storage_requirements import (
        function_storage_requirements,
        is_compiler_owned_storage,
        public_sequence_capacity_sources,
        public_sequence_input_ports,
        public_owned_sequence_returns,
    )

    sequence_capacity_relations = public_sequence_capacity_sources(module, function_name)
    sequence_input_ports = public_sequence_input_ports(module, function_name)
    owned_sequence_ports = public_owned_sequence_returns(module, function_name)
    output_heap_sequences = tuple(
        (p.data_id, p.length_id, p.capacity_id, p.owner_id, p.element_dtype)
        for p in owned_sequence_ports
    )
    owned_port_ids = {value_id for ports in output_heap_sequences for value_id in ports[:4]}
    release_entry_name = f"{entry_name}_release_owned_results" if owned_sequence_ports else None
    # A returned pointer cell is not a published owned value.  A descriptor
    # without the exact escape/owner receipt must not masquerade as a one-
    # element public array (in particular, a selected branch handle).
    from .ir_sequence_tables import SSASequenceCapacityPolicy
    root_sequence_table = getattr(module, "sequence_tables", {}).get(function_name)
    if root_sequence_table is not None:
        for value in root_outputs:
            descriptor = root_sequence_table.sequences.get(int(value.id))
            if (descriptor is not None
                    and descriptor.capacity_policy is SSASequenceCapacityPolicy.DYNAMIC
                    and descriptor.heap_owner_value_id is not None
                    and is_compiler_owned_storage(value)
                    and int(value.id) not in owned_port_ids
                    and int(value.id) not in {r.output_data_id for r in sequence_capacity_relations}):
                return LLVMFunctionArtifact(
                    name=entry_name, llvm_ir="", buffer_order=(), buffer_shapes=(),
                    extent_order=(), shortfalls=(LLVMEmissionShortfall(
                        function_name, "Ret", f"owned sequence {value.id} has no validated public ownership escape contract"),))
    output_capacity_sources = tuple(
        (item.output_data_id, item.input_data_id) for item in sequence_capacity_relations
    )
    output_length_sources = tuple(
        (item.output_data_id, item.output_length_id) for item in sequence_capacity_relations
    )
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
    storage_requirements = function_storage_requirements(module, function_name)
    # Storage introduced while linking a nested repository call belongs to
    # the root function's native frame, not to the authored program ABI.  It
    # remains an ordinary pointer argument of the internal root function so
    # call-frame linkage stays uniform, but the public wrapper owns and
    # allocates it locally.
    root_public_args = tuple(
        value for value in root.args
        if not (
            int(value.id) not in bounded_public_members | owned_port_ids
            and is_compiler_owned_storage(value)
            and storage_requirements.get(int(value.id)) is not None
            and (
                storage_requirements[int(value.id)].element_count is not None
                or not storage_requirements[int(value.id)].dynamic
            )
        )
    )
    root_internal_storage = tuple(
        value for value in root.args
        if (
            int(value.id) not in bounded_public_members | owned_port_ids
            and is_compiler_owned_storage(value)
            and storage_requirements.get(int(value.id)) is not None
            and (
                storage_requirements[int(value.id)].element_count is not None
                or not storage_requirements[int(value.id)].dynamic
            )
        )
    )
    public_values = [*root_public_args, *root_outputs]
    # Internal exact arithmetic may use wider integers, but the host buffer
    # contract has no NumPy/ctypes 128-bit integer cell. Refuse that boundary
    # explicitly; internal calls retain their existing pointer-only ABI.
    unsupported_public = [value for value in public_values
                          if _value_llvm_type(value) == "i128"]
    if unsupported_public:
        return LLVMFunctionArtifact(
            name=entry_name, llvm_ir="", buffer_order=(), buffer_shapes=(),
            extent_order=(), shortfalls=tuple(LLVMEmissionShortfall(
                function_name, "ProgramABI",
                f"internal dtype {value.dtype!r} value {value.id} has no public 128-bit buffer ABI",
            ) for value in unsupported_public),
        )
    buffer_order: list[int] = []
    buffer_shapes: list[tuple[_Any, ...]] = []
    buffer_dtypes: list[str] = []
    buffer_element_dtypes: list[str] = []
    public_pointer: dict[int, str] = {}
    wrapper: list[str] = ["entry:"]
    # The wrapper's units are posted under the root function's row.
    wrapper_header = f"define void @{entry_name}(ptr %buffers, ptr %extents) {{"
    entry_recorder = recorders.get(function_name) or emission_recorder(
        emission, root, Backend.LLVM_MODULE, stage=EMISSION_LLVM,
        symbol=internal_symbols[function_name],
    )
    wrapper_header_unit = entry_recorder.unit(UnitKind.FUNCTION_HEADER, wrapper_header, spelling=entry_name)
    wrapper_formal_units = []
    # The public wrapper's one block is authored here, not by the control
    # builder: its label derives from the root's function cell.
    entry_recorder.unit(
        UnitKind.BLOCK_LABEL, wrapper[0], spelling="entry",
        block_cell=entry_recorder.open_function(),
    )
    entry_span = entry_recorder.span(wrapper)
    for value in public_values:
        value_id = int(value.id)
        if value_id in public_pointer:
            continue
        slot = len(buffer_order)
        buffer_order.append(value_id)
        requirement = storage_requirements.get(value_id)
        # A statically shaped public value's authored ROOT-function shape is
        # its ABI, for outputs as well as arguments. Storage requirements also
        # scan linked helper functions, whose SSA ids live in independent
        # namespaces; using their union here can let a helper's coincident id
        # widen a singleton-batch base-bias gradient (1,99) to an unrelated
        # dendrite-weight buffer (381,198). Result-type settlement has already
        # correlated aggregate returns by physical position, so a nonempty
        # root output shape is authoritative. Retain inferred storage only for
        # genuinely shapeless/dynamic root outputs.
        root_shape = tuple(value.shape or ())
        buffer_shapes.append(tuple(
            () if value_id in bounded_extent_members and _declared_span_rank(value) == 0
            else root_shape
            if root_shape
            else requirement.shape
            if requirement is not None
            else ()
        ))
        buffer_dtypes.append(_value_llvm_type(value))
        buffer_element_dtypes.append(_public_numpy_dtype(value))
        address = f"%public.addr.{slot}"
        loaded = f"%public.{slot}"
        wrapper.append(f"  {address} = getelementptr ptr, ptr %buffers, i64 {slot}")
        wrapper.append(f"  {loaded} = load ptr, ptr {address}, align 8")
        wrapper_formal_units.append(entry_span.take(UnitKind.FORMAL, args=(value,), spelling=loaded))
        public_pointer[value_id] = loaded
    # Program: ``def f(x, y): return x * y`` with x, y runtime-sized rank-1
    # spans.  Wrong record: the public result had rank 1 and no extents, the
    # caller allocated it from its empty authored shape (one element), and
    # the region's elementwise loop wrote x's length into it.  Rule: a
    # runtime-sized public result is allocated from the public input whose
    # extents it takes, followed through the call-result hop and the shape
    # edges; one with no such input is refused, never sized one.
    public_input_ids = {int(value.id) for value in root_public_args}
    output_extent_sources: list[tuple[int, int]] = []
    for value in root_outputs:
        if (not _runtime_sized_span(value) or int(value.id) in public_input_ids
                or int(value.id) in dict(output_capacity_sources)):
            continue
        hop = (value.accounting or {}).get("ssa_call_result_from")
        source = (
            None if not hop
            else public_span_value(str(hop[0]), int(hop[1]))
        )
        if source is None or int(source) not in public_input_ids:
            shortfalls.append(LLVMEmissionShortfall(
                function_name, "Ret",
                f"runtime-sized result %t{int(value.id)} takes its extents "
                "from no public input; refusing to size it as one element",
            ))
            continue
        output_extent_sources.append((int(value.id), int(source)))
    # The exact input descriptor owns its runtime length. A bounded result
    # reserves those rows but keeps the separately written output length.
    # These are the same source/descriptor proofs consumed by the C wrapper.
    def publish_sequence_extent(member_id, data_id, causes):
        slot = module_extent_slot(int(data_id), 0)
        stem = f"%sequence.extent.{int(member_id)}"
        wrapper.append(f"  {stem}.addr = getelementptr i32, ptr %extents, i64 {slot}")
        wrapper.append(f"  {stem}.i32 = load i32, ptr {stem}.addr, align 4")
        wrapper.append(f"  {stem} = sext i32 {stem}.i32 to i64")
        wrapper.append(f"  store i64 {stem}, ptr {public_pointer[int(member_id)]}, align 8")
        entry_span.take(UnitKind.STATEMENT, args=(int(member_id), int(data_id)),
                        spelling=public_pointer[int(member_id)], extra_cells=causes)

    wrapper_frees: list[str] = []
    allocated_counts: dict[int, int] = {}
    for storage_index, value in enumerate(root_internal_storage):
        llvm_type = _value_llvm_type(value)
        requirement = storage_requirements.get(int(value.id))
        count = (
            int(requirement.element_count)
            if requirement is not None and requirement.element_count is not None
            else _value_element_count(value)
        )
        local = f"%root.frame.{storage_index}"
        _frame_slot(local, llvm_type, count, wrapper, wrapper_frees)
        entry_span.take(UnitKind.DECLARATION, args=(value,), spelling=local)
        # Program: ``xs = [5, n, 2, 9]; xs.sort()`` (lane E, c275).  Wrong
        # record: the root frame's private cells were bare allocas, so the
        # sort's scratch length read garbage, its reserve refused, and the
        # list came back unsorted in LLVM while C was right.  Rule: as in
        # the C wrapper (``memset`` of every owned activation), root-owned
        # frame storage starts zeroed before any publication below.
        wrapper.append(
            f"  call void @llvm.memset.p0.i64(ptr {local}, i8 0, i64 "
            f"{int(count) * _LLVM_TYPE_BYTES.get(str(llvm_type), 8)}, i1 false)"
        )
        entry_span.take(UnitKind.STATEMENT, args=(value,), spelling=local)
        public_pointer[int(value.id)] = local
        allocated_counts[int(value.id)] = count
    published_extent_members = set()
    for ports in sequence_input_ports:
        for member_id in (ports.length_id, ports.capacity_id):
            if member_id in published_extent_members:
                continue
            publish_sequence_extent(member_id, ports.data_id, (
                ports.descriptor_cell, ports.contract_cell,
                ports.source_identity_cell, ports.source_class_cell,
            ))
            published_extent_members.add(member_id)
    for relation in sequence_capacity_relations:
        if relation.output_capacity_id in published_extent_members:
            continue
        publish_sequence_extent(relation.output_capacity_id, relation.input_data_id, (
            relation.bound_cell, relation.output_descriptor_cell,
            relation.input_descriptor_cell,
        ))
        published_extent_members.add(relation.output_capacity_id)
    # [10,20].append(30) emitted all three row writes correctly, but LLVM's
    # root frame left the private capacity cell uninitialized. In the repro
    # append read zero and reported full. Publish the ACTUAL bound, as the C
    # wrapper already does; borrowed arenas and dynamic pointer cells retain
    # their incoming ownership/capacity contract.
    from .ir_sequence_tables import SSASequenceCapacityPolicy
    root_sequences = getattr(module, "sequence_tables", {}).get(function_name)
    root_arguments = {int(value.id): value for value in root.args}
    heap_releases: list[str] = []
    # Program: c271's ``merged(n)`` called from ``root`` (lane E).  Wrong
    # record: as in the C wrapper before c217, only the entry's own
    # sequence table was published, so a callee's hoisted capacity cell
    # stayed 0, every append reported "full" and ``len(t)`` read 0 in LLVM
    # while C was right.  Rule: the same linked descriptors the C wrapper
    # publishes (``_linked_frame_sequences``), respelled in entry ids.
    from .ssa_c_backend import _linked_frame_sequences

    published_sequences = (
        *(() if root_sequences is None else root_sequences.sequences.values()),
        *_linked_frame_sequences(module, function_name),
    )
    if published_sequences:
        for sequence in published_sequences:
            capacity_id = int(sequence.capacity_value_id)
            if (sequence.capacity_policy == SSASequenceCapacityPolicy.FIXED
                    and capacity_id in published_extent_members):
                continue  # The public extent proof already initialized this member.
            owner_id = sequence.heap_owner_value_id
            if (sequence.capacity_policy == SSASequenceCapacityPolicy.DYNAMIC
                    and owner_id is not None and int(owner_id) in allocated_counts
                    and capacity_id in allocated_counts):
                # Program: ``xs = []; for i in range(n): xs.append(i * i)``.
                # Wrong record: the frame-owned DYNAMIC arena's pointer
                # cells, capacity and owner were bare allocas, so the first
                # append read a garbage capacity and stored through a garbage
                # arena (n=5 segfaulted).  Rule: a frame-owned dynamic
                # sequence starts EMPTY -- null arena cells, capacity 0, null
                # owner -- and its owner is released after the entry call.
                # A column that is a call's output slot (``ys = make(n)``)
                # lives in the entry function's frame; capacity 0 makes its
                # first append reserve and publish the arena before any read.
                for column in dict.fromkeys(map(int, sequence.column_value_ids)):
                    if column in allocated_counts:
                        wrapper.append(f"  store ptr null, ptr {public_pointer[column]}, align 8")
                capacity = root_arguments[capacity_id]
                capacity_type = _value_llvm_type(capacity)
                wrapper.append(f"  store {capacity_type} 0, ptr {public_pointer[capacity_id]}, align {_align(capacity_type)}")
                wrapper.append(f"  store ptr null, ptr {public_pointer[int(owner_id)]}, align 8")
                release = f"  call void @turing_heap_release(ptr {public_pointer[int(owner_id)]})"
                if release not in heap_releases:
                    heap_releases.append(release)
                entry_span.take(UnitKind.STATEMENT, args=(capacity, root_arguments[int(owner_id)], *(root_arguments[int(column)]
                    for column in sequence.column_value_ids if int(column) in root_arguments)), spelling=public_pointer[capacity_id])
                continue
            if sequence.capacity_policy == SSASequenceCapacityPolicy.DYNAMIC:
                # A caller-provided owner (an object context's tables) keeps
                # its incoming arena, capacity and lifetime.
                continue
            if (sequence.capacity_policy == SSASequenceCapacityPolicy.FIXED
                    and capacity_id in allocated_counts
                    and any(storage_requirements.get(int(column)) is None
                            or storage_requirements[int(column)].element_count is None
                            for column in sequence.column_value_ids)):
                # Program: ``xs = []; fill(xs, n)`` / ``ys = make(n)``.  Wrong
                # record: a frame-owned FIXED sequence whose rows nothing
                # proves got a one-element arena (or a call's output slot)
                # and capacity 1 or an uninitialized cell; every append past
                # it reported "full" into a status nobody reads.  Rule: as in
                # the C wrapper, unproven fixed capacity is the explicit
                # ``dynamic-growth-unavailable`` refusal, never a guess.
                shortfalls.append(LLVMEmissionShortfall(
                    function_name, "sequence",
                    "dynamic-growth-unavailable: private sequence "
                    f"{int(sequence.sequence_id)} of {function_name} has no "
                    "proven capacity; a caller-provided arena or a static "
                    "producer extent is required",
                ))
                continue
            if (sequence.capacity_policy != SSASequenceCapacityPolicy.FIXED
                    or capacity_id not in allocated_counts
                    or not all(int(column) in allocated_counts for column in sequence.column_value_ids)):
                continue
            row_shapes = sequence.column_shapes or tuple(() for _ in sequence.column_value_ids)
            rows = min(allocated_counts[int(column)] // max(1, _math.prod(shape or (1,)))
                       for column, shape in zip(sequence.column_value_ids, row_shapes, strict=True))
            capacity = root_arguments[capacity_id]
            llvm_type = _value_llvm_type(capacity)
            wrapper.append(f"  store {llvm_type} {rows}, ptr {public_pointer[capacity_id]}, align {_align(llvm_type)}")
            entry_span.take(UnitKind.STATEMENT, args=(capacity, *(root_arguments[int(column)]
                for column in sequence.column_value_ids)), spelling=public_pointer[capacity_id])
    # Program: ``g = [[1, 2], [3, 4]]; return g[i][j]`` (c860-c869e; lane
    # G).  Wrong record: the C wrapper publishes a root-owned list of lists'
    # child-table pool capacity and row stride from the root's
    # ``child_pool_static_extents``; this wrapper never read that record, so
    # both cells stayed 0 and the first row allocation reported code 75
    # (capacity exhausted) where C ran.  Rule: publish the same two cells
    # from the same record before the entry call.
    if root_sequences is not None:
        for outer_id, rows, stride in tuple(
            root.metadata.get("child_pool_static_extents", ())
        ):
            outer = root_sequences.sequences.get(int(outer_id))
            pool = None if outer is None else outer.child_table_pool
            if pool is None:
                continue
            for member_id, member_value in (
                (pool.capacity_value_id, int(rows) * int(stride)),
                (pool.row_stride_value_id, int(stride)),
            ):
                if int(member_id) not in allocated_counts:
                    continue
                member = root_arguments[int(member_id)]
                member_type = _value_llvm_type(member)
                wrapper.append(
                    f"  store {member_type} {member_value}, ptr "
                    f"{public_pointer[int(member_id)]}, align {_align(member_type)}"
                )
                entry_span.take(
                    UnitKind.STATEMENT, args=(member,),
                    spelling=public_pointer[int(member_id)],
                )
    internal_call_records.append((
        None,
        internal_symbols[function_name],
        tuple(
            public_pointer[int(value.id)]
            for value in (*root.args, *root_outputs)
        ),
    ))
    wrapper.append(
        f"  call void @{internal_symbols[function_name]}("
        + ", ".join((
            *(
                f"ptr {public_pointer[int(value.id)]}"
                for value in (*root.args, *root_outputs)
            ),
            *(("ptr %extents",) if function_name in extent_users else ()),
        ))
        + ")"
    )
    entry_span.take(
        UnitKind.CALL, args=(*root.args, *root_outputs),
        spelling=internal_symbols[function_name],
    )
    wrapper.extend(heap_releases)
    wrapper.extend(wrapper_frees)
    wrapper.append("  ret void")
    entry_span.take(UnitKind.RETURN)
    entry_recorder.unit(UnitKind.RETURN, "}")

    release_lines = []
    release_units = []
    if owned_sequence_ports:
        from .ssa_heap_allocation import require_heap_owner
        root_values = {int(v.id): v for v in root.args}
        release_lines = [f"define void @{release_entry_name}(ptr %buffers) {{", "entry:"]
        release_units.append(entry_recorder.unit(
            UnitKind.FUNCTION_HEADER, release_lines[0], spelling=release_entry_name,
            extra_cells=tuple(p.public_cell for p in owned_sequence_ports)))
        reset_members = set()
        for ports in owned_sequence_ports:
            require_heap_owner(root_values[ports.owner_id])
            for value_id in dict.fromkeys((ports.owner_id, ports.data_id, ports.length_id, ports.capacity_id)):
                if value_id in reset_members:
                    continue
                reset_members.add(value_id)
                slot = buffer_order.index(value_id)
                stem = f"%release.{value_id}"
                lines = [f"  {stem}.slot = getelementptr ptr, ptr %buffers, i64 {slot}",
                         f"  {stem} = load ptr, ptr {stem}.slot, align 8"]
                if value_id == ports.owner_id:
                    lines.append(f"  call void @turing_heap_release(ptr {stem})")
                else:
                    ty, zero = ("ptr", "null") if value_id == ports.data_id else ("i64", "0")
                    lines.append(f"  store {ty} {zero}, ptr {stem}, align 8")
                release_lines.extend(lines)
                release_units.append(entry_recorder.unit(
                    UnitKind.CALL if value_id == ports.owner_id else UnitKind.STATEMENT,
                    "\n".join(lines), args=(value_id,),
                    spelling="turing_heap_release" if value_id == ports.owner_id else stem,
                    extra_cells=(ports.public_cell, ports.descriptor_cell, ports.owner_cell)))
        release_lines.extend(("  ret void", "}"))
        release_units.append(entry_recorder.unit(UnitKind.RETURN, "  ret void\n}", spelling=release_entry_name))

    definitions: dict[str, str] = {}
    declarations: dict[str, str] = {}
    unresolved: set[str] = set()
    # Where each symbol's text came from, for its KERNEL_TEXT unit: the
    # linked piece that carried it, the intrinsic table, or the authored
    # kernel library (``extract_llvm_function`` / ``_declaration``).
    symbol_origins: dict[str, tuple] = {}
    for thunk, record in external_thunks.items():
        arity = len(record["argument_dtypes"]) + len(record["argument_sequences"]) + 4
        declarations[thunk] = f"declare void @{thunk}({', '.join(['ptr'] * arity)})"
        symbol_origins[thunk] = ("external_reference",)
    if slot_functions:
        for symbol, text in llvm_slot_runtime(
                entry_name, len(slot_functions)).items():
            definitions[symbol] = text
            symbol_origins[symbol] = ("intrinsic",)
    for piece_symbol, piece_ir in linked_pieces.items():
        piece_declarations, piece_definitions = _piece_module_parts(piece_ir)
        declarations.update(piece_declarations)
        definitions.update(piece_definitions)
        for symbol in (*piece_declarations, *piece_definitions):
            symbol_origins[symbol] = ("piece", piece_symbol)
    # The scalar tables reach target intrinsics from the emitted bodies and the
    # wrapper, not only from authored kernels, so the closure starts at every
    # symbol this module actually references.
    module_text = "\n".join((*emitted_functions, *wrapper, *release_lines))
    pending_kernels = set(kernels_used) | set(_re.findall(
        r"@([A-Za-z_$.-][\w$.-]*)\s*\(", module_text,
    ))
    # Functions this module defines itself are not external references.
    pending_kernels -= set(_re.findall(
        r"define\s+[^@]*@([A-Za-z_$.-][\w$.-]*)\s*\(", module_text,
    ))
    pending_kernels.discard(entry_name)
    lane_objects: list[tuple[str, str]] = []
    while pending_kernels:
        symbol = pending_kernels.pop()
        if symbol in definitions or symbol in declarations:
            continue
        if symbol in _LLVM_INTRINSIC_DECLARATIONS:
            declarations[symbol] = _target_declaration(
                module, symbol, _LLVM_INTRINSIC_DECLARATIONS[symbol])
            symbol_origins[symbol] = ("intrinsic",)
            pending_kernels.update(set(_re.findall(
                r"@([A-Za-z_$.-][\w$.-]*)\s*\(", declarations[symbol],
            )) - set(declarations) - set(definitions))
            continue
        from .tensor_kernel_lanes import eigen_object, lane_declaration
        lane = lane_declaration(symbol)
        if lane is not None:
            # The active work contract's tensor-kernel lane defines this
            # symbol outside the module; its object is linked in.
            declarations[symbol] = lane
            symbol_origins[symbol] = ("tensor_kernel_lane",)
            lane_objects.append(eigen_object())
            continue
        try:
            definition = _PRNG_KERNELS.get(symbol) or extract_llvm_function(symbol)
        except KeyError:
            try:
                declarations[symbol] = _target_declaration(
                    module, symbol, extract_llvm_declaration(symbol))
                symbol_origins[symbol] = ("library",)
            except KeyError:
                unresolved.add(symbol)
                shortfalls.append(LLVMEmissionShortfall(
                    function_name, symbol,
                    "referenced LLVM symbol has no authored definition or declaration",
                ))
            continue
        definitions[symbol] = definition
        symbol_origins[symbol] = ("library",)
        for dependency in _re.findall(r"@([A-Za-z_$.-][\w$.-]*)\s*\(", definition):
            if dependency != symbol:
                pending_kernels.add(dependency)

    annotated_functions = _annotate_noalias(
        emitted_functions, internal_call_records,
    )
    llvm_ir = "\n\n".join(part for part in (
        f'source_filename = "turing.ssa-llvm.{entry_name}"',
        "\n".join(_module_target_lines(module)),
        "\n".join(declarations[symbol] for symbol in sorted(declarations)),
        "\n".join(exception_globals),
        "\n\n".join(definitions[symbol] for symbol in sorted(definitions)),
        "\n\n".join(annotated_functions),
        "\n".join((
            wrapper_header,
            *wrapper,
            "}",
        )),
        "\n".join(release_lines),
    ) if part)

    # Kernel / library text pulled in by symbol: one KERNEL_TEXT unit per
    # symbol under the root's row, from its origin row, the call
    # instructions that name it and every unit whose text calls it.
    kernel_texts = {**declarations, **definitions}
    # A linked piece's owner is the book recorded on its root at link time
    # (``accepted_ssa_component``); its text is cited from that book.
    from .frame_identity_book import _frame_owner_book as _piece_owner_book

    piece_owners = {
        str(function.metadata["llvm_piece"]["symbol"]): _piece_owner_book(function)
        for function in module.functions.values()
        if (function.metadata.get("llvm_piece") or {}).get("symbol")
        and function.metadata.get("accepted_ssa_component")
    }
    piece_cells = {
        piece_symbol: piece_source_cell(
            emission, entry_name, piece_symbol, piece_ir, stage=EMISSION_LLVM,
            owner_book=piece_owners.get(piece_symbol, (None, None))[0],
            artifact_sha256=piece_owners.get(piece_symbol, (None, None))[1],
        )
        for piece_symbol, piece_ir in linked_pieces.items()
    } if emission is not None else {}
    kernel_origins: dict[str, _Any] = {}
    if emission is not None:
        for symbol, text in kernel_texts.items():
            origin = symbol_origins.get(symbol, ("library",))
            kernel_origins[symbol] = (
                piece_cells.get(origin[1]) if origin[0] == "piece"
                else kernel_source_cell(
                    emission, symbol, text, stage=EMISSION_LLVM,
                    origin=(
                        (__name__, "_LLVM_INTRINSIC_DECLARATIONS")
                        if origin[0] == "intrinsic"
                        else (f"{__package__}.shell_external_references",
                              "emit_native_external_reference_adapter")
                        if origin[0] == "external_reference"
                        else (f"{__package__}.ssa_features", "PRNG_KERNELS")
                        if symbol in _PRNG_KERNELS
                        else (extract_llvm_function.__module__, "LLVM_SSA_MODULE")
                    ),
                )
            )
    entry_recorder.kernel_texts(
        kernel_texts, origins=kernel_origins,
        demands=call_demands(
            emission, (module.functions[fn] for fn in reachable), kernel_texts,
        ),
        scan=tuple(
            recorders[fn] for fn in reachable
            if fn in recorders and recorders[fn] is not entry_recorder
        ),
    )
    # ``_annotate_noalias`` rewrote define lines after their FUNCTION_HEADER
    # units were posted: each rewritten header unit is revised to the line
    # that ships, under the annotation's stage, from its previous cell and
    # every unit that calls the function (the verdict reads every call
    # site).  Then each function row is finished on the shipped text.
    all_recorders = tuple(dict.fromkeys((*recorders.values(), entry_recorder)))
    for fn, original, annotated in zip(
        emitted_names, emitted_functions, annotated_functions,
    ):
        if annotated != original:
            recorders[fn].revise_unit(
                0, annotated.split("\n", 1)[0],
                sources=calling_units(all_recorders, internal_symbols[fn]),
                stage=LLVM_NOALIAS_ANNOTATION,
            )
        if fn != function_name:
            recorders[fn].finish(annotated)
    root_definitions = tuple(
        annotated for fn, annotated in zip(emitted_names, annotated_functions)
        if fn == function_name
    )
    wrapper_finished = entry_recorder.finish("\n".join((
        *root_definitions,
        wrapper_header, *wrapper, "}", *release_lines,
        *(kernel_texts[symbol] for symbol in sorted(kernel_texts)),
    )))
    publications = function_output_publications(module.functions[function_name])
    # MODULE_TEXT derives from every reachable function's finished row (the
    # root's holds the wrapper and the kernel text).  BUFFER_ORDER from each
    # slot value's cell.
    module_text = post_artifact_part(
        emission, entry_name, Backend.LLVM_MODULE, ArtifactPart.MODULE_TEXT,
        data=llvm_ir + "\n",
        sources=tuple(
            wrapper_finished if fn == function_name else recorders[fn].finished
            for fn in reachable if fn in recorders
        ),
        reason=FUNCTION_TEXT_PENDING, stage=EMISSION_LLVM,
        module=module, what="_emit_repository_call_module",
    )
    buffer_order_cell = None if emission is None else post_artifact_part(
        emission, entry_name, Backend.LLVM_MODULE, ArtifactPart.BUFFER_ORDER,
        data=repr((
            tuple(buffer_order), tuple(buffer_dtypes), tuple(buffer_shapes),
            tuple(module_extent_order),
        )),
        location=tuple(buffer_order),
        sources=tuple(
            value_cell(emission, root, value_id) for value_id in buffer_order
        ),
        reason=VALUE_WITHOUT_IDENTITY_CELL, stage=EMISSION_LLVM,
    )
    from .runtime_abi import public_buffer_contract

    public_ranks, public_roles = public_buffer_contract(
        buffer_order, root_public_args, root_outputs, _declared_span_rank,
    )
    post_program_abi_field_slots(
        emission, root, entry_name, Backend.LLVM_MODULE,
        buffer_order=buffer_order,
        buffer_dtypes=buffer_dtypes, buffer_shapes=buffer_shapes,
        buffer_order_cell=buffer_order_cell, stage=EMISSION_LLVM,
    )
    native_written_members = {
        value_id for item in sequence_capacity_relations
        for value_id in (item.output_length_id, item.output_capacity_id)
    } | {
        value_id for ports in sequence_input_ports
        for value_id in (ports.length_id, ports.capacity_id)
    }
    native_written_members |= owned_port_ids
    public_roles = tuple(
        "inout" if value_id in native_written_members else role
        for value_id, role in zip(buffer_order, public_roles, strict=True)
    )
    release_cell = None
    if owned_sequence_ports:
        release_cell = post_artifact_part(
            emission, entry_name, Backend.LLVM_MODULE, ArtifactPart.OWNED_RESULT_RELEASE,
            data="\n".join(release_lines),
            location=(release_entry_name, output_heap_sequences),
            sources=(*release_units, *(ports.public_cell for ports in owned_sequence_ports)),
            stage=EMISSION_LLVM,
        )
    if sequence_capacity_relations or owned_sequence_ports:
        from .runtime_abi import runtime_abi_description
        from .emission_concordance import post_api_contract
        api_contract_cell = post_api_contract(
            emission, root, entry_name, Backend.LLVM_MODULE, batch=None,
            buffer_order=buffer_order, buffer_dtypes=buffer_element_dtypes,
            buffer_shapes=buffer_shapes, buffer_order_cell=buffer_order_cell,
            unit_cells=(wrapper_header_unit, *wrapper_formal_units), stage=EMISSION_LLVM,
        )
        description = runtime_abi_description(
            entry=entry_name, backend="llvm", extent_type="int32_t",
            buffer_order=buffer_order, buffer_dtypes=buffer_element_dtypes,
            buffer_shapes=buffer_shapes, buffer_ranks=public_ranks,
            buffer_roles=public_roles, extent_order=module_extent_order,
            output_extent_sources=output_extent_sources,
            output_capacity_sources=output_capacity_sources,
            output_length_sources=output_length_sources,
            output_heap_sequences=output_heap_sequences,
            release_entry=release_entry_name,
        )
        post_artifact_part(
            emission, entry_name, Backend.LLVM_MODULE, ArtifactPart.RUNTIME_ABI,
            data=repr(description), location=(description,),
            sources=(buffer_order_cell, api_contract_cell, *(
                cell for item in sequence_capacity_relations
                for cell in (item.bound_cell, item.output_descriptor_cell,
                             item.input_descriptor_cell)
            ), *((release_cell,) if release_cell is not None else ()), *(
                cell for ports in owned_sequence_ports
                for cell in (ports.public_cell, ports.source_cell, ports.descriptor_cell,
                             ports.owner_cell, ports.return_slot_cell)
            )),
            stage=EMISSION_LLVM,
        )
    for piece in piece_records.values():
        if piece.get("needs_prng_runtime") or piece.get("entropy_plan"):
            declared_plan = piece.get("entropy_plan")
            if not declared_plan or (entropy_plan is not None and declared_plan != entropy_plan):
                raise ValueError("missing or conflicting linked LLVM entropy broker plan")
            entropy_plan = declared_plan
    if _PRNG_SEED in declarations and entropy_plan is None:
        entropy_plan = llvm_entropy_plan(module.metadata.get("shell_io", {}))
    return LLVMFunctionArtifact(
        name=entry_name,
        entropy_plan=entropy_plan,
        external_reference_thunks=tuple(external_thunks.values()),
        linked_objects=tuple(dict.fromkeys((
            *(tuple(obj) for piece in piece_records.values()
              for obj in piece.get("linked_objects", ())),
            *lane_objects,
        ))),
        needs_prng_runtime=_PRNG_SEED in declarations or any(
            piece.get("needs_prng_runtime", False) for piece in piece_records.values()),
        needs_validation_runtime=exception_runtime_used or "turing_validation_error" in declarations or any(
            piece.get("needs_validation_runtime", False)
            for piece in piece_records.values()),
        external_slots=external_slot_rows(module, slot_functions),
        llvm_ir=llvm_ir + "\n",
        buffer_order=tuple(buffer_order),
        buffer_shapes=tuple(buffer_shapes),
        extent_order=tuple(module_extent_order),
        shortfalls=tuple(shortfalls),
        buffer_dtypes=tuple(buffer_dtypes),
        buffer_element_dtypes=tuple(buffer_element_dtypes),
        output_extent_sources=tuple(output_extent_sources),
        output_capacity_sources=output_capacity_sources,
        output_length_sources=output_length_sources,
        output_heap_sequences=output_heap_sequences,
        release_entry_name=release_entry_name,
        buffer_ranks=public_ranks,
        buffer_roles=public_roles,
        needs_text_sink=bool(text_sink),
        output_publications=publications,
        output_surfaces=publication_surface_plan(publications, target="llvm"),
        watched=tuple(watched_ids),
        watch_shortfalls=tuple(watch_shortfalls),
        emission=(
            None if emission is None
            else ArtifactEmission(
                emission, Backend.LLVM_MODULE, module_text, buffer_order_cell,
                root=root, function_cell=wrapper_finished,
            )
        ),
    )


@_dataclass
class LLVMFunctionArtifact:
    """One SSA function emitted through the likeness table."""

    name: str
    llvm_ir: str
    buffer_order: tuple[int, ...]
    buffer_shapes: tuple[tuple[_Any, ...], ...]
    extent_order: tuple[tuple[int, str, int | None], ...]
    shortfalls: tuple[LLVMEmissionShortfall, ...]
    buffer_dtypes: tuple[str, ...] = ()
    # Derived publication of each public SSA value's physical dtype. LLVM
    # i64 alone cannot tell the host whether its bytes are int64 or uint64.
    buffer_element_dtypes: tuple[str, ...] = ()
    #: The registry-owned platform contract selected before lowering.  This
    #: is not inferred from the emitted text when the object compiler runs.
    build_target: _Any = None
    linked_objects: tuple[tuple[str, str], ...] = ()
    #: ``(symbol, LLVM module text)`` for each module this artifact's own
    #: module calls and that is compiled as a separate translation unit and
    #: linked with it: the bounded parts of a long straight-line function
    #: (``_emit_bounded_llvm_parts``).  ``llvm_ir`` is then only the entry
    #: that calls them; ``module_texts`` lists the whole product.
    linked_llvm: tuple[tuple[str, str], ...] = ()
    object_path: _Path | None = None
    needs_validation_runtime: bool = False
    needs_prng_runtime: bool = False
    entropy_plan: _Mapping[str, _Any] | None = None
    external_reference_thunks: tuple[_Mapping[str, _Any], ...] = ()
    needs_text_sink: bool = False
    output_publications: tuple[_Mapping[str, _Any], ...] = ()
    output_surfaces: _Mapping[str, _Any] | None = None
    library_path: _Path | None = None
    training_steps_value_id: int | None = None
    learning_rate_value_id: int | None = None
    #: Optional state ABI added by a native optimizer-cycle wrapper.  The
    #: mapping is deliberately backend-neutral data so cached contracts can
    #: reconstruct it without importing an optimizer runtime.
    optimizer_state_value_ids: _Mapping[str, _Any] | None = None
    #: Value ids additionally exposed because a caller asked to watch them.
    #: Diagnostics only: a watch appends an output slot and one copy of a
    #: value that was already computed, so it cannot change what the program
    #: computes. Empty unless asked for, and absent by default.
    watched: tuple[int, ...] = ()
    #: Watch requests that could not be honoured, with the reason. Never
    #: silently dropped -- a watch that vanishes reads as "this value is
    #: fine", which is the failure mode this whole mechanism exists to end.
    watch_shortfalls: tuple[tuple[int, str], ...] = ()
    #: Declared externals this module calls through its exported slot table
    #: (``external_functions.external_slot_rows``); the host fills them at
    #: load with ``external_functions.bind_external_slots``.
    external_slots: tuple = ()
    #: ``(output id, input id)``: a runtime-sized result whose extents are
    #: that public input's, axis for axis.  The caller allocates it so.
    output_extent_sources: tuple[tuple[int, int], ...] = ()
    #: Allocation bounds and written logical lengths are different contracts.
    output_capacity_sources: tuple[tuple[int, int], ...] = ()
    output_length_sources: tuple[tuple[int, int], ...] = ()
    #: Exact public-owned descriptor ports: data cell, length, capacity,
    #: owner cell and element dtype. Host copies all results before release.
    output_heap_sequences: tuple[tuple[int, int, int, int, str], ...] = ()
    release_entry_name: str | None = None
    #: Per public buffer: its rank (independent of any static shape) and its
    #: role (input / output / inout / other).  Read by ``runtime_abi``.
    buffer_ranks: tuple[int, ...] = ()
    buffer_roles: tuple[str, ...] = ()
    _entry: _Any = _field(default=None, repr=False)
    _library: _Any = _field(default=None, repr=False)
    _validation_error_reset: _Any = _field(default=None, repr=False)
    _validation_error_take: _Any = _field(default=None, repr=False)
    _validation_source: _Any = _field(default=None, init=False, repr=False, compare=False)
    _validation_flag: _Any = _field(default=None, init=False, repr=False, compare=False)
    _validation_required: bool = _field(default=False, init=False, repr=False, compare=False)
    #: ``emission_concordance.ArtifactEmission``: the book and the
    #: MODULE_TEXT / BUFFER_ORDER cells ``compile_artifact`` derives its
    #: file, command and library rows from (plan 100, 4.2).  None when the
    #: module had no book.  ``dataclasses.replace`` copies it: a replaced
    #: ``llvm_ir`` then shows as a SOURCE_FILE hash that differs from its
    #: MODULE_TEXT row.
    emission: _Any = _field(default=None, repr=False, compare=False)

    @property
    def complete(self) -> bool:
        return not self.shortfalls

    def module_texts(self) -> tuple[tuple[str, str], ...]:
        """Every LLVM module of this product, the artifact's own first: its
        whole text, whether or not it was emitted as bounded parts."""

        return ((self.name, self.llvm_ir), *self.linked_llvm)

    def entry(self):
        if self.library_path is None:
            raise RuntimeError("artifact was not compiled")
        if self._entry is None:
            from .native_residency import resident_library

            self._library = resident_library(self.library_path)
            function = getattr(self._library, self.name)
            function.restype = None
            function.argtypes = [
                _ctypes.POINTER(_ctypes.c_void_p),
                _ctypes.POINTER(_ctypes.c_int32),
            ]
            self._entry = function
        return self._entry

    def runtime_abi(self) -> dict:
        """The buffer/extent calling contract (``runtime_abi``), as data."""

        from .runtime_abi import runtime_abi_description

        # Element types in the host's vocabulary (float64, int64, ...), the
        # same table ``prepare_artifact_execution`` allocates with.
        numpy_names = _llvm_abi_numpy_table()
        description = runtime_abi_description(
            entry=self.name, backend="llvm", extent_type="int32_t",
            buffer_order=self.buffer_order,
            buffer_dtypes=tuple(
                self.buffer_element_dtypes[position]
                if position < len(self.buffer_element_dtypes)
                else numpy_names.get(str(dtype), str(dtype))
                for position, dtype in enumerate(self.buffer_dtypes or tuple(
                    "double" for _ in self.buffer_order
                ))
            ),
            buffer_shapes=self.buffer_shapes,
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
            output_heap_sequences=self.output_heap_sequences,
            release_entry=self.release_entry_name,
        )
        if self.output_capacity_sources or self.output_length_sources or self.output_heap_sequences:
            from .concordance_declarations import EMISSION_ARTIFACT, ArtifactPart, Backend
            from .identity_concordance import ConcordanceRefusal
            import hashlib
            recorded = (None if self.emission is None else
                        self.emission.book.page(EMISSION_ARTIFACT).latest(
                            (self.name, Backend.LLVM_MODULE, ArtifactPart.RUNTIME_ABI)))
            payload = repr(description).encode("utf-8")
            if (recorded is None or recorded.location != (description,)
                    or recorded.sha256 != hashlib.sha256(payload).hexdigest()
                    or recorded.byte_length != len(payload)):
                raise ConcordanceRefusal(
                    "computed output ABI disagrees with its emission concordance"
                )
        return description

    def release_owned_results(self, pointers) -> None:
        if not self.release_entry_name:
            raise ValueError("owned results have no native release entry")
        self.entry()
        release = getattr(self._library, self.release_entry_name)
        release.argtypes = [_ctypes.POINTER(_ctypes.c_void_p)]
        release.restype = None
        release(pointers)

    def _uses_validation_runtime(self) -> bool:
        # The prepared object pocket was still scanning its 71,996-byte IR
        # TWICE per native invocation (20 observed searches for 10 calls).
        # This capability is an artifact fact, not runtime object work. Cache
        # against the exact text object AND declared flag; a changed text,
        # flag or dataclasses.replace artifact recomputes the original rule.
        if (self._validation_source is not self.llvm_ir
                or self._validation_flag != self.needs_validation_runtime):
            self._validation_required = bool(self.needs_validation_runtime
                or "@turing_validation_error(" in self.llvm_ir)
            self._validation_source = self.llvm_ir
            self._validation_flag = self.needs_validation_runtime
        return self._validation_required

    def reset_validation_error(self) -> None:
        if not self._uses_validation_runtime():
            return
        self.entry()
        if self._validation_error_reset is None:
            reset = getattr(self._library, "turing_validation_error_reset")
            reset.restype = None
            reset.argtypes = []
            self._validation_error_reset = reset
        self._validation_error_reset()

    def take_validation_error(self) -> int:
        if not self._uses_validation_runtime():
            return 0
        self.entry()
        if self._validation_error_take is None:
            take = getattr(self._library, "turing_validation_error_take")
            take.restype = _ctypes.c_uint32
            take.argtypes = []
            self._validation_error_take = take
        return int(self._validation_error_take())


@_dataclass
class LLVMExecution:
    """Allocated runtime state for one compiled LLVM artifact."""

    artifact: LLVMFunctionArtifact
    buffers: dict[int, _Any]
    pointers: _Any
    extents: _Any
    #: One contiguous array per scalar dtype, and each scalar's slot in it.
    scalar_arena: dict = _field(default_factory=dict)
    scalar_index: dict = _field(default_factory=dict)

    _capacity_buffers: dict[int, _Any] = _field(default_factory=dict, repr=False)
    _owned_result_cells: dict[int, _Any] = _field(default_factory=dict, repr=False)

    def run(self) -> "LLVMExecution":
        self.buffers.update(self._capacity_buffers)
        self.buffers.update(self._owned_result_cells)
        seed_binding = None
        try:
            self.artifact.reset_validation_error()
            if self.artifact.needs_prng_runtime:
                from ..common.tensors.abstraction_methods.random import _MODULE_SEED

                # This is a host input, like a feed. Draws and expansion are
                # native and the artifact retains no Python callback.
                if _MODULE_SEED is not None:
                    base = ((_MODULE_SEED & ((1 << 64) - 1)).to_bytes(8, "little")
                            if isinstance(_MODULE_SEED, int) else bytes(_MODULE_SEED))
                    self.artifact.entry()
                    seed_binding = self.artifact._library.turing_prng_bind
                    seed_binding.argtypes = [_ctypes.c_char_p, _ctypes.c_size_t]
                    seed_binding.restype = None
                    seed_binding(base, len(base))
            self.artifact.entry()(self.pointers, self.extents)
            if self.artifact._uses_validation_runtime():
                from .native_faults import check_native_validation

                check_native_validation(
                    self.artifact._library, self.artifact.take_validation_error,
                    "LLVM runtime",
                )
            if self.artifact.external_slots:
                from .external_functions import check_external_faults

                check_external_faults(self.artifact)
            if self.artifact.output_length_sources:
                from .runtime_abi import apply_native_result_extents
                self.artifact.runtime_abi()
                apply_native_result_extents(
                    self.buffers, self._capacity_buffers,
                    length_sources=self.artifact.output_length_sources,
                )
            if self.artifact.output_heap_sequences:
                from .runtime_abi import copy_owned_sequence_results
                self.artifact.runtime_abi()
                self.buffers.update(copy_owned_sequence_results(
                    self.buffers, self.artifact.output_heap_sequences))
        finally:
            if seed_binding is not None:
                seed_binding(None, 0)
            if self.artifact.output_heap_sequences:
                self.artifact.release_owned_results(self.pointers)
        return self


def prepare_artifact_execution(
    artifact: LLVMFunctionArtifact,
    feeds: _Any,
    *,
    shapes: _Any = None,
) -> LLVMExecution:
    """Allocate the public ABI and derive runtime extents from real buffers."""

    import numpy as np

    feed_values = {int(key): value for key, value in dict(feeds or {}).items()}
    shape_overrides = {
        int(key): tuple(value) for key, value in dict(shapes or {}).items()
    }
    llvm_dtypes = artifact.buffer_dtypes or tuple(
        "double" for _value_id in artifact.buffer_order
    )
    if len(llvm_dtypes) != len(artifact.buffer_order):
        raise ValueError("artifact buffer dtype metadata does not match its ABI")
    numpy_dtypes = {
        llvm_type: np.dtype(numpy_name)
        for llvm_type, numpy_name in _llvm_abi_numpy_table().items()
    }
    buffers: dict[int, _Any] = {}
    extent_sources = dict(artifact.output_extent_sources or ())
    if artifact.output_capacity_sources or artifact.output_length_sources or artifact.output_heap_sequences:
        artifact.runtime_abi()
    for output_id, source_id in artifact.output_capacity_sources:
        source = feed_values.get(int(source_id))
        if source is None:
            raise ValueError(f"output capacity {output_id} requires public input {source_id}")
        capacity = tuple(np.atleast_1d(np.asarray(source)).shape)
        declared = shape_overrides.get(int(output_id))
        if declared is not None and declared != capacity:
            raise ValueError("output capacity override disagrees with its proven input")
        shape_overrides[int(output_id)] = capacity
    for position, (value_id, authored_shape, llvm_dtype) in enumerate(zip(
        artifact.buffer_order, artifact.buffer_shapes, llvm_dtypes
    )):
        value_id = int(value_id)
        if value_id in extent_sources and value_id not in shape_overrides:
            source = feed_values.get(int(extent_sources[value_id]))
            if source is None:
                raise ValueError(
                    f"runtime-sized result {value_id} takes its extents from "
                    f"input {extent_sources[value_id]}, which was not fed"
                )
            shape_overrides[value_id] = tuple(np.shape(source))
        dtype = (np.dtype(artifact.buffer_element_dtypes[position])
                 if position < len(artifact.buffer_element_dtypes)
                 else numpy_dtypes.get(str(llvm_dtype)))
        if dtype is None:
            raise ValueError(f"unsupported LLVM ABI dtype {llvm_dtype!r}")
        if value_id in feed_values:
            value = np.asarray(feed_values[value_id], dtype=dtype)
            if value.ndim and not value.flags.c_contiguous:
                value = np.ascontiguousarray(value)
            expected = shape_overrides.get(value_id)
            if expected is not None and tuple(value.shape) != expected:
                raise ValueError(
                    f"feed {value_id} shape {value.shape!r} != {expected!r}"
                )
            buffers[value_id] = value
            continue
        runtime_shape = shape_overrides.get(value_id)
        if runtime_shape is None:
            try:
                runtime_shape = tuple(int(extent) for extent in authored_shape)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"buffer {value_id} has dynamic shape {authored_shape!r}; "
                    "provide a runtime shape"
                ) from error
        buffers[value_id] = np.zeros(runtime_shape or (), dtype=dtype)

    # Scalars are the overwhelming majority of a stencil ABI and were each an
    # independent allocation, so a caller could only fill them one element at a
    # time. Re-seat them as views into one contiguous arena per dtype: the
    # addresses in the pointer table are unchanged in kind, but a caller can
    # now write or read the whole set with a single indexed operation.
    scalar_arena: dict[_Any, _Any] = {}
    scalar_index: dict[int, int] = {}
    for wanted in {
        buffers[int(value_id)].dtype
        for value_id in artifact.buffer_order
        if buffers[int(value_id)].ndim == 0
    }:
        members = [
            int(value_id) for value_id in artifact.buffer_order
            if buffers[int(value_id)].ndim == 0
            and buffers[int(value_id)].dtype == wanted
        ]
        arena = np.zeros(len(members), dtype=wanted)
        for slot, value_id in enumerate(members):
            arena[slot] = buffers[value_id]
            buffers[value_id] = arena[slot:slot + 1].reshape(())
            scalar_index[value_id] = slot
        scalar_arena[wanted] = arena

    pointers = (_ctypes.c_void_p * len(artifact.buffer_order))(*(
        _ctypes.c_void_p(int(buffers[int(value_id)].ctypes.data))
        for value_id in artifact.buffer_order
    ))
    extent_values: list[int] = []
    for value_id, kind, axis in artifact.extent_order:
        shape = tuple(buffers[int(value_id)].shape)
        if kind in {"numel", "element_count"}:
            extent_values.append(int(buffers[int(value_id)].size))
        elif kind == "rank":
            extent_values.append(len(shape))
        elif kind in {"dim", "shape"} and axis is not None:
            extent_values.append(int(shape[int(axis)]))
        elif kind == "shape" and not shape:
            extent_values.append(0)
        else:
            raise ValueError(
                f"extent ({value_id}, {kind!r}, {axis!r}) cannot be measured"
            )
    extents = (_ctypes.c_int32 * len(extent_values))(*extent_values)
    return LLVMExecution(
        artifact=artifact,
        buffers=buffers,
        pointers=pointers,
        extents=extents,
        scalar_arena=scalar_arena,
        scalar_index=scalar_index,
        _capacity_buffers={int(output_id): buffers[int(output_id)]
                           for output_id, _ in artifact.output_length_sources},
        _owned_result_cells={int(value_id): buffers[int(value_id)]
                             for ports in artifact.output_heap_sequences for value_id in ports[:4]},
    )


def with_native_sgd_loop(
    artifact: LLVMFunctionArtifact,
    *,
    parameter_gradient_pairs: _Any,
    entry_name: str | None = None,
) -> LLVMFunctionArtifact:
    """Wrap one native motion in a repeated in-process SGD update loop.

    The wrapped motion remains the compiled forward/loss/backward authority.
    This adds only the outer iteration and parameter update. Step count and
    learning rate are ordinary caller-owned ABI buffers, so the loop performs
    no Python callback and can be invoked repeatedly with new controls.
    """

    if artifact.shortfalls:
        raise ValueError("cannot wrap an incomplete LLVM artifact")
    if artifact.library_path is not None:
        raise ValueError("wrap the LLVM artifact before native compilation")
    pairs = tuple((int(parameter), int(gradient)) for parameter, gradient in (
        parameter_gradient_pairs or ()
    ))
    if not pairs:
        raise ValueError("native SGD loop requires parameter/gradient pairs")
    positions = {
        int(value_id): index
        for index, value_id in enumerate(artifact.buffer_order)
    }
    shapes = {
        int(value_id): tuple(shape or ())
        for value_id, shape in zip(artifact.buffer_order, artifact.buffer_shapes)
    }
    parameter_counts: dict[int, int] = {}
    for parameter, gradient in pairs:
        if parameter not in positions or gradient not in positions:
            raise ValueError(
                f"parameter/gradient pair ({parameter}, {gradient}) is not public"
            )
        if shapes[parameter] != shapes[gradient]:
            raise ValueError(
                f"parameter {parameter} shape {shapes[parameter]!r} does not "
                f"match gradient {gradient} shape {shapes[gradient]!r}"
            )
        count_value = 1
        try:
            for extent in shapes[parameter]:
                count_value *= int(extent)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "native SGD loop requires static parameter shapes"
            ) from error
        parameter_counts[parameter] = max(1, count_value)

    occupied = set(positions)
    steps_id = min((*occupied, 0)) - 1
    while steps_id in occupied:
        steps_id -= 1
    learning_rate_id = steps_id - 1
    while learning_rate_id in occupied:
        learning_rate_id -= 1
    steps_slot = len(artifact.buffer_order)
    learning_rate_slot = steps_slot + 1
    original_name = str(artifact.name)
    selected_name = str(entry_name or original_name)
    base_dtypes = artifact.buffer_dtypes or tuple(
        "double" for _value_id in artifact.buffer_order
    )
    once_name = "__" + _re.sub(r"[^A-Za-z0-9_$.-]", "_", selected_name) + "_motion_once"
    definition = _re.compile(
        r"define\s+void\s+@" + _re.escape(original_name)
        + r"\(ptr %buffers, ptr %extents\)\s*\{"
    )
    renamed, count = definition.subn(
        f"define internal void @{once_name}(ptr %buffers, ptr %extents) {{",
        artifact.llvm_ir,
        count=1,
    )
    if count != 1:
        raise ValueError(
            f"LLVM artifact has no unique public entry @{original_name}"
        )

    # Plan 100, 4.1 item 2: the wrapper's own ids are NOVEL rows
    # (NATIVE_LOOP_WRAPPER_VALUE) and its text units derive from the wrapped
    # root's row, on the wrapped artifact's book; the text is untouched.
    from .concordance_declarations import NativeLoop
    from .emission_concordance import NativeLoopEmission

    loop_emission = NativeLoopEmission(
        getattr(artifact, "emission", None), NativeLoop.SGD, selected_name,
    )
    loop_emission.value(steps_id, "steps")
    loop_emission.value(learning_rate_id, "learning_rate")
    lines = [
        f"define void @{selected_name}(ptr %buffers, ptr %extents) {{",
        "entry:",
        f"  %steps.addr = getelementptr ptr, ptr %buffers, i64 {steps_slot}",
        "  %steps.ptr = load ptr, ptr %steps.addr, align 8",
        "  %steps = load i32, ptr %steps.ptr, align 4",
        f"  %lr.addr = getelementptr ptr, ptr %buffers, i64 {learning_rate_slot}",
        "  %lr.ptr = load ptr, ptr %lr.addr, align 8",
        "  %lr = load double, ptr %lr.ptr, align 8",
    ]
    loop_emission.header(lines[0])
    loop_emission.renamed(
        f"define internal void @{once_name}(ptr %buffers, ptr %extents) {{",
        once_name,
    )
    loop_emission.lines(lines, 1, 2)
    loop_emission.formal(lines[2:5], minted=(steps_id,), spelling="%steps")
    loop_emission.formal(lines[5:8], minted=(learning_rate_id,), spelling="%lr")
    for pair_index, (parameter, gradient) in enumerate(pairs):
        lines.extend((
            f"  %parameter.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {positions[parameter]}",
            f"  %parameter.ptr.{pair_index} = load ptr, ptr %parameter.addr.{pair_index}, align 8",
            f"  %gradient.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {positions[gradient]}",
            f"  %gradient.ptr.{pair_index} = load ptr, ptr %gradient.addr.{pair_index}, align 8",
        ))
        loop_emission.formal(
            lines[-4:], values=(parameter, gradient),
            spelling=f"%parameter.ptr.{pair_index}",
        )
    body_start = len(lines)
    lines.extend((
        "  br label %training.header",
        "training.header:",
        "  %training.iteration = phi i32 [ 0, %entry ], [ %training.next, %training.latch ]",
        "  %training.active = icmp slt i32 %training.iteration, %steps",
        "  br i1 %training.active, label %training.motion, label %training.exit",
        "training.motion:",
        f"  call void @{once_name}(ptr %buffers, ptr %extents)",
        "  br label %update.0.header",
    ))
    for pair_index, (parameter, _gradient) in enumerate(pairs):
        count_value = parameter_counts[parameter]
        next_header = (
            f"update.{pair_index + 1}.header"
            if pair_index + 1 < len(pairs) else "training.latch"
        )
        lines.extend((
            f"update.{pair_index}.header:",
            f"  %update.index.{pair_index} = phi i64 [ 0, %training.motion ], "
            f"[ %update.next.{pair_index}, %update.{pair_index}.body ]"
            if pair_index == 0 else
            f"  %update.index.{pair_index} = phi i64 [ 0, %update.{pair_index - 1}.exit ], "
            f"[ %update.next.{pair_index}, %update.{pair_index}.body ]",
            f"  %update.active.{pair_index} = icmp ult i64 %update.index.{pair_index}, {count_value}",
            f"  br i1 %update.active.{pair_index}, label %update.{pair_index}.body, label %update.{pair_index}.exit",
            f"update.{pair_index}.body:",
            f"  %parameter.element.{pair_index} = getelementptr double, ptr %parameter.ptr.{pair_index}, i64 %update.index.{pair_index}",
            f"  %gradient.element.{pair_index} = getelementptr double, ptr %gradient.ptr.{pair_index}, i64 %update.index.{pair_index}",
            f"  %parameter.value.{pair_index} = load double, ptr %parameter.element.{pair_index}, align 8",
            f"  %gradient.value.{pair_index} = load double, ptr %gradient.element.{pair_index}, align 8",
            f"  %scaled.gradient.{pair_index} = fmul double %lr, %gradient.value.{pair_index}",
            f"  %updated.parameter.{pair_index} = fsub double %parameter.value.{pair_index}, %scaled.gradient.{pair_index}",
            f"  store double %updated.parameter.{pair_index}, ptr %parameter.element.{pair_index}, align 8",
            f"  %update.next.{pair_index} = add i64 %update.index.{pair_index}, 1",
            f"  br label %update.{pair_index}.header",
            f"update.{pair_index}.exit:",
            f"  br label %{next_header}",
        ))
    lines.extend((
        "training.latch:",
        "  %training.next = add i32 %training.iteration, 1",
        "  br label %training.header",
        "training.exit:",
        "  ret void",
        "}",
    ))
    loop_emission.lines(lines, body_start)
    llvm_ir = renamed.rstrip() + "\n\n" + "\n".join(lines) + "\n"
    return LLVMFunctionArtifact(
        name=selected_name,
        llvm_ir=llvm_ir,
        emission=loop_emission.artifact(
            selected_name, llvm_ir,
            (*artifact.buffer_order, steps_id, learning_rate_id),
        ),
        buffer_order=(*artifact.buffer_order, steps_id, learning_rate_id),
        buffer_shapes=(*artifact.buffer_shapes, (), ()),
        extent_order=artifact.extent_order,
        shortfalls=(),
        buffer_dtypes=(*base_dtypes, "i32", "double"),
        needs_text_sink=artifact.needs_text_sink,
        output_publications=artifact.output_publications,
        output_surfaces=artifact.output_surfaces,
        training_steps_value_id=steps_id,
        learning_rate_value_id=learning_rate_id,
    )


def with_native_adam_loop(
    artifact: LLVMFunctionArtifact,
    *,
    parameter_gradient_pairs: _Any,
    entry_name: str | None = None,
    cycled_value_ids: _Sequence[int] = (),
    cycle_length: int = 1,
    gradient_accumulation_steps: int = 1,
    max_global_gradient_norm: float | None = None,
) -> LLVMFunctionArtifact:
    """Wrap a compiled forward/loss/VJP motion in a stateful Adam cycle.

    ``cycled_value_ids`` name ordinary motion inputs whose public buffers gain
    a leading ``cycle_length`` axis.  Before each motion call the wrapper
    points those slots at the matching slice, so one native invocation can
    consume genuinely different minibatches without a Python callback.
    Parameters, first/second moments, bias-correction powers, and iteration
    count remain caller-owned in/out buffers. Gradients are averaged over
    ``gradient_accumulation_steps`` motions (including a trailing partial
    group), then optionally clipped to ``max_global_gradient_norm`` before
    each Adam update.
    """
    if artifact.shortfalls:
        raise ValueError("cannot wrap an incomplete LLVM artifact")
    if artifact.library_path is not None:
        raise ValueError("wrap the LLVM artifact before native compilation")
    pairs = tuple((int(parameter), int(gradient)) for parameter, gradient in (
        parameter_gradient_pairs or ()
    ))
    if not pairs:
        raise ValueError("native Adam loop requires parameter/gradient pairs")
    cycle_length = int(cycle_length)
    if cycle_length < 1:
        raise ValueError("native Adam loop cycle_length must be positive")
    gradient_accumulation_steps = int(gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if max_global_gradient_norm is not None:
        max_global_gradient_norm = float(max_global_gradient_norm)
        if not _math.isfinite(max_global_gradient_norm) or max_global_gradient_norm <= 0.0:
            raise ValueError("max_global_gradient_norm must be finite and positive")

    positions = {
        int(value_id): index for index, value_id in enumerate(artifact.buffer_order)
    }
    shapes = {
        int(value_id): tuple(shape or ())
        for value_id, shape in zip(artifact.buffer_order, artifact.buffer_shapes)
    }
    dtypes = {
        int(value_id): dtype
        for value_id, dtype in zip(
            artifact.buffer_order,
            artifact.buffer_dtypes or tuple("double" for _ in artifact.buffer_order),
        )
    }

    def static_count(value_id: int) -> int:
        count = 1
        try:
            for extent in shapes[value_id]:
                count *= int(extent)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"native Adam loop requires static shape for value {value_id}"
            ) from error
        return max(1, count)

    parameter_counts: dict[int, int] = {}
    for parameter, gradient in pairs:
        if parameter not in positions or gradient not in positions:
            raise ValueError(
                f"parameter/gradient pair ({parameter}, {gradient}) is not public"
            )
        if shapes[parameter] != shapes[gradient]:
            raise ValueError(
                f"parameter {parameter} shape {shapes[parameter]!r} does not "
                f"match gradient {gradient} shape {shapes[gradient]!r}"
            )
        if dtypes[parameter] != "double" or dtypes[gradient] != "double":
            raise ValueError("native Adam loop currently requires float64 parameters")
        parameter_counts[parameter] = static_count(parameter)

    cycled = tuple(dict.fromkeys(map(int, cycled_value_ids)))
    for value_id in cycled:
        if value_id not in positions:
            raise ValueError(f"cycled value {value_id} is not public")
        if dtypes[value_id] != "double":
            raise ValueError("native Adam loop currently cycles float64 buffers")
        static_count(value_id)

    occupied = set(positions)

    def fresh_id() -> int:
        candidate = min((*occupied, 0)) - 1
        while candidate in occupied:
            candidate -= 1
        occupied.add(candidate)
        return candidate

    first_moment_ids = {parameter: fresh_id() for parameter, _ in pairs}
    second_moment_ids = {parameter: fresh_id() for parameter, _ in pairs}
    gradient_accumulator_ids = {parameter: fresh_id() for parameter, _ in pairs}
    steps_id = fresh_id()
    learning_rate_id = fresh_id()
    beta1_id = fresh_id()
    beta2_id = fresh_id()
    epsilon_id = fresh_id()
    beta1_power_id = fresh_id()
    beta2_power_id = fresh_id()
    iteration_id = fresh_id()

    buffer_order = list(artifact.buffer_order)
    buffer_shapes = list(artifact.buffer_shapes)
    buffer_dtypes = list(
        artifact.buffer_dtypes or tuple("double" for _ in artifact.buffer_order)
    )
    for value_id in cycled:
        slot = positions[value_id]
        buffer_shapes[slot] = (cycle_length, *shapes[value_id])
    for parameter, _gradient in pairs:
        buffer_order.extend((first_moment_ids[parameter], second_moment_ids[parameter],
                             gradient_accumulator_ids[parameter]))
        buffer_shapes.extend((shapes[parameter], shapes[parameter], shapes[parameter]))
        buffer_dtypes.extend(("double", "double", "double"))
    scalar_records = (
        (steps_id, "i32"),
        (learning_rate_id, "double"),
        (beta1_id, "double"),
        (beta2_id, "double"),
        (epsilon_id, "double"),
        (beta1_power_id, "double"),
        (beta2_power_id, "double"),
        (iteration_id, "i32"),
    )
    for value_id, dtype in scalar_records:
        buffer_order.append(value_id)
        buffer_shapes.append(())
        buffer_dtypes.append(dtype)
    wrapped_positions = {
        int(value_id): index for index, value_id in enumerate(buffer_order)
    }

    original_name = str(artifact.name)
    selected_name = str(entry_name or f"{original_name}__adam")
    once_name = "__" + _re.sub(
        r"[^A-Za-z0-9_$.-]", "_", selected_name
    ) + "_motion_once"
    definition = _re.compile(
        r"define\s+void\s+@" + _re.escape(original_name)
        + r"\(ptr %buffers, ptr %extents\)\s*\{"
    )
    renamed, count = definition.subn(
        f"define internal void @{once_name}(ptr %buffers, ptr %extents) {{",
        artifact.llvm_ir,
        count=1,
    )
    if count != 1:
        raise ValueError(f"LLVM artifact has no unique public entry @{original_name}")

    # Plan 100, 4.1 item 2: every ``fresh_id()`` is a NOVEL row
    # (NATIVE_LOOP_WRAPPER_VALUE) and the wrapper's text units derive from
    # the wrapped root's row, on the wrapped artifact's book; the text is
    # untouched.
    from .concordance_declarations import NativeLoop
    from .emission_concordance import NativeLoopEmission

    loop_emission = NativeLoopEmission(
        getattr(artifact, "emission", None), NativeLoop.ADAM, selected_name,
    )
    for parameter, _gradient in pairs:
        loop_emission.value(first_moment_ids[parameter], "first_moment", parameter)
        loop_emission.value(second_moment_ids[parameter], "second_moment", parameter)
        loop_emission.value(
            gradient_accumulator_ids[parameter], "gradient_accumulator", parameter,
        )
    for value_id, role in (
        (steps_id, "steps"), (learning_rate_id, "learning_rate"),
        (beta1_id, "beta1"), (beta2_id, "beta2"), (epsilon_id, "epsilon"),
        (beta1_power_id, "beta1_power"), (beta2_power_id, "beta2_power"),
        (iteration_id, "iteration"),
    ):
        loop_emission.value(value_id, role)

    def load_scalar(lines, value_id: int, llvm_type: str, label: str) -> None:
        slot = wrapped_positions[value_id]
        lines.extend((
            f"  %{label}.addr = getelementptr ptr, ptr %buffers, i64 {slot}",
            f"  %{label}.ptr = load ptr, ptr %{label}.addr, align 8",
            f"  %{label} = load {llvm_type}, ptr %{label}.ptr, align "
            f"{4 if llvm_type == 'i32' else 8}",
        ))
        loop_emission.formal(lines[-3:], minted=(value_id,), spelling=f"%{label}")

    gradient_norm_id = fresh_id()
    clipped_gradient_norm_id = fresh_id()
    loop_emission.value(gradient_norm_id, "gradient_norm")
    loop_emission.value(clipped_gradient_norm_id, "clipped_gradient_norm")
    for value_id in (gradient_norm_id, clipped_gradient_norm_id):
        buffer_order.append(value_id)
        buffer_shapes.append(())
        buffer_dtypes.append("double")
    wrapped_positions = {
        int(value_id): index for index, value_id in enumerate(buffer_order)
    }

    lines = [
        f"define void @{selected_name}(ptr %buffers, ptr %extents) {{",
        "entry:",
        "  %gradient.norm.square.ptr = alloca double, align 8",
        "  store double 0.0, ptr %gradient.norm.square.ptr, align 8",
    ]
    loop_emission.header(lines[0])
    loop_emission.renamed(
        f"define internal void @{once_name}(ptr %buffers, ptr %extents) {{",
        once_name,
    )
    loop_emission.lines(lines, 1, 4)
    load_scalar(lines, steps_id, "i32", "steps")
    load_scalar(lines, learning_rate_id, "double", "lr")
    load_scalar(lines, beta1_id, "double", "beta1")
    load_scalar(lines, beta2_id, "double", "beta2")
    load_scalar(lines, epsilon_id, "double", "epsilon")
    beta1_power_slot = wrapped_positions[beta1_power_id]
    beta2_power_slot = wrapped_positions[beta2_power_id]
    iteration_slot = wrapped_positions[iteration_id]
    lines.extend((
        f"  %beta1.power.addr = getelementptr ptr, ptr %buffers, i64 {beta1_power_slot}",
        "  %beta1.power.ptr = load ptr, ptr %beta1.power.addr, align 8",
        f"  %beta2.power.addr = getelementptr ptr, ptr %buffers, i64 {beta2_power_slot}",
        "  %beta2.power.ptr = load ptr, ptr %beta2.power.addr, align 8",
        f"  %iteration.addr = getelementptr ptr, ptr %buffers, i64 {iteration_slot}",
        "  %iteration.ptr = load ptr, ptr %iteration.addr, align 8",
        f"  %gradient.norm.addr = getelementptr ptr, ptr %buffers, i64 {wrapped_positions[gradient_norm_id]}",
        "  %gradient.norm.ptr = load ptr, ptr %gradient.norm.addr, align 8",
        f"  %clipped.gradient.norm.addr = getelementptr ptr, ptr %buffers, i64 {wrapped_positions[clipped_gradient_norm_id]}",
        "  %clipped.gradient.norm.ptr = load ptr, ptr %clipped.gradient.norm.addr, align 8",
    ))
    for offset, value_id, spelling in (
        (10, beta1_power_id, "%beta1.power.ptr"),
        (8, beta2_power_id, "%beta2.power.ptr"),
        (6, iteration_id, "%iteration.ptr"),
        (4, gradient_norm_id, "%gradient.norm.ptr"),
        (2, clipped_gradient_norm_id, "%clipped.gradient.norm.ptr"),
    ):
        loop_emission.formal(
            lines[len(lines) - offset:len(lines) - offset + 2],
            minted=(value_id,), spelling=spelling,
        )
    for pair_index, (parameter, gradient) in enumerate(pairs):
        lines.extend((
            f"  %parameter.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {positions[parameter]}",
            f"  %parameter.ptr.{pair_index} = load ptr, ptr %parameter.addr.{pair_index}, align 8",
            f"  %gradient.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {positions[gradient]}",
            f"  %gradient.ptr.{pair_index} = load ptr, ptr %gradient.addr.{pair_index}, align 8",
            f"  %moment1.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {wrapped_positions[first_moment_ids[parameter]]}",
            f"  %moment1.ptr.{pair_index} = load ptr, ptr %moment1.addr.{pair_index}, align 8",
            f"  %moment2.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {wrapped_positions[second_moment_ids[parameter]]}",
            f"  %moment2.ptr.{pair_index} = load ptr, ptr %moment2.addr.{pair_index}, align 8",
            f"  %gradient.accumulator.addr.{pair_index} = getelementptr ptr, ptr %buffers, i64 {wrapped_positions[gradient_accumulator_ids[parameter]]}",
            f"  %gradient.accumulator.{pair_index} = load ptr, ptr %gradient.accumulator.addr.{pair_index}, align 8",
        ))
        loop_emission.formal(
            lines[-10:-6], values=(parameter, gradient),
            spelling=f"%parameter.ptr.{pair_index}",
        )
        loop_emission.formal(
            lines[-6:], minted=(
                first_moment_ids[parameter], second_moment_ids[parameter],
                gradient_accumulator_ids[parameter],
            ),
            spelling=f"%moment1.ptr.{pair_index}",
        )
    for cycle_index, value_id in enumerate(cycled):
        lines.extend((
            f"  %cycle.addr.{cycle_index} = getelementptr ptr, ptr %buffers, i64 {positions[value_id]}",
            f"  %cycle.bank.{cycle_index} = load ptr, ptr %cycle.addr.{cycle_index}, align 8",
        ))
        loop_emission.formal(
            lines[-2:], values=(value_id,), spelling=f"%cycle.bank.{cycle_index}",
        )
    body_start = len(lines)
    lines.extend((
        "  br label %training.header",
        "training.header:",
        "  %training.iteration = phi i32 [ 0, %entry ], [ %training.next, %training.continue ]",
        "  %training.active = icmp slt i32 %training.iteration, %steps",
        "  br i1 %training.active, label %training.motion, label %training.exit",
        "training.motion:",
        f"  %cycle.index = urem i32 %training.iteration, {cycle_length}",
        "  %cycle.index64 = zext i32 %cycle.index to i64",
    ))
    for cycle_index, value_id in enumerate(cycled):
        lines.extend((
            f"  %cycle.offset.{cycle_index} = mul i64 %cycle.index64, {static_count(value_id)}",
            f"  %cycle.slice.{cycle_index} = getelementptr double, ptr %cycle.bank.{cycle_index}, i64 %cycle.offset.{cycle_index}",
            f"  store ptr %cycle.slice.{cycle_index}, ptr %cycle.addr.{cycle_index}, align 8",
        ))
    lines.extend((
        f"  call void @{once_name}(ptr %buffers, ptr %extents)",
        "  br label %accumulate.0.header",
    ))
    for pair_index, (parameter, _gradient) in enumerate(pairs):
        count_value = parameter_counts[parameter]
        predecessor = ("%training.motion" if pair_index == 0
                       else f"%accumulate.{pair_index - 1}.exit")
        next_block = (f"accumulate.{pair_index + 1}.header"
                      if pair_index + 1 < len(pairs) else "accumulate.decide")
        lines.extend((
            f"accumulate.{pair_index}.header:",
            f"  %accumulate.index.{pair_index} = phi i64 [ 0, {predecessor} ], [ %accumulate.next.{pair_index}, %accumulate.{pair_index}.body ]",
            f"  %accumulate.active.{pair_index} = icmp ult i64 %accumulate.index.{pair_index}, {count_value}",
            f"  br i1 %accumulate.active.{pair_index}, label %accumulate.{pair_index}.body, label %accumulate.{pair_index}.exit",
            f"accumulate.{pair_index}.body:",
            f"  %accumulate.gradient.element.{pair_index} = getelementptr double, ptr %gradient.ptr.{pair_index}, i64 %accumulate.index.{pair_index}",
            f"  %accumulate.gradient.value.{pair_index} = load double, ptr %accumulate.gradient.element.{pair_index}, align 8",
            f"  %accumulate.element.{pair_index} = getelementptr double, ptr %gradient.accumulator.{pair_index}, i64 %accumulate.index.{pair_index}",
            f"  %accumulate.value.{pair_index} = load double, ptr %accumulate.element.{pair_index}, align 8",
            f"  %accumulate.sum.{pair_index} = fadd double %accumulate.value.{pair_index}, %accumulate.gradient.value.{pair_index}",
            f"  store double %accumulate.sum.{pair_index}, ptr %accumulate.element.{pair_index}, align 8",
            f"  %accumulate.next.{pair_index} = add i64 %accumulate.index.{pair_index}, 1",
            f"  br label %accumulate.{pair_index}.header",
            f"accumulate.{pair_index}.exit:",
            f"  br label %{next_block}",
        ))
    lines.extend((
        "accumulate.decide:",
        f"  %group.position = urem i32 %training.iteration, {gradient_accumulation_steps}",
        "  %group.count = add i32 %group.position, 1",
        f"  %group.full = icmp eq i32 %group.count, {gradient_accumulation_steps}",
        "  %training.next.preview = add i32 %training.iteration, 1",
        "  %training.final = icmp eq i32 %training.next.preview, %steps",
        "  %optimizer.ready = or i1 %group.full, %training.final",
        "  br i1 %optimizer.ready, label %norm.0.header, label %training.continue",
    ))
    for pair_index, (parameter, _gradient) in enumerate(pairs):
        count_value = parameter_counts[parameter]
        predecessor = ("%accumulate.decide" if pair_index == 0
                       else f"%norm.{pair_index - 1}.exit")
        next_block = (f"norm.{pair_index + 1}.header"
                      if pair_index + 1 < len(pairs) else "optimizer.prepare")
        lines.extend((
            f"norm.{pair_index}.header:",
            f"  %norm.index.{pair_index} = phi i64 [ 0, {predecessor} ], [ %norm.next.{pair_index}, %norm.{pair_index}.body ]",
            f"  %norm.active.{pair_index} = icmp ult i64 %norm.index.{pair_index}, {count_value}",
            f"  br i1 %norm.active.{pair_index}, label %norm.{pair_index}.body, label %norm.{pair_index}.exit",
            f"norm.{pair_index}.body:",
            f"  %norm.accumulator.element.{pair_index} = getelementptr double, ptr %gradient.accumulator.{pair_index}, i64 %norm.index.{pair_index}",
            f"  %norm.accumulator.value.{pair_index} = load double, ptr %norm.accumulator.element.{pair_index}, align 8",
            f"  %norm.group.count.{pair_index} = sitofp i32 %group.count to double",
            f"  %norm.gradient.average.{pair_index} = fdiv double %norm.accumulator.value.{pair_index}, %norm.group.count.{pair_index}",
            f"  %norm.gradient.square.{pair_index} = fmul double %norm.gradient.average.{pair_index}, %norm.gradient.average.{pair_index}",
            f"  %norm.square.current.{pair_index} = load double, ptr %gradient.norm.square.ptr, align 8",
            f"  %norm.square.next.{pair_index} = fadd double %norm.square.current.{pair_index}, %norm.gradient.square.{pair_index}",
            f"  store double %norm.square.next.{pair_index}, ptr %gradient.norm.square.ptr, align 8",
            f"  %norm.next.{pair_index} = add i64 %norm.index.{pair_index}, 1",
            f"  br label %norm.{pair_index}.header",
            f"norm.{pair_index}.exit:",
            f"  br label %{next_block}",
        ))
    clip_literal = ("0.0" if max_global_gradient_norm is None
                    else repr(max_global_gradient_norm))
    lines.extend((
        "optimizer.prepare:",
        "  %gradient.norm.square = load double, ptr %gradient.norm.square.ptr, align 8",
        "  %gradient.norm = call double @llvm.sqrt.f64(double %gradient.norm.square)",
        f"  %clip.enabled = fcmp ogt double {clip_literal}, 0.0",
        f"  %clip.required = fcmp ogt double %gradient.norm, {clip_literal}",
        "  %clip.active = and i1 %clip.enabled, %clip.required",
        "  %clip.denominator = fadd double %gradient.norm, 1.0e-9",
        f"  %clip.candidate = fdiv double {clip_literal}, %clip.denominator",
        "  %clip.scale = select i1 %clip.active, double %clip.candidate, double 1.0",
        "  %clipped.gradient.norm = fmul double %gradient.norm, %clip.scale",
        "  store double %gradient.norm, ptr %gradient.norm.ptr, align 8",
        "  store double %clipped.gradient.norm, ptr %clipped.gradient.norm.ptr, align 8",
        "  %beta1.power.current = load double, ptr %beta1.power.ptr, align 8",
        "  %beta2.power.current = load double, ptr %beta2.power.ptr, align 8",
        "  %beta1.power.next = fmul double %beta1.power.current, %beta1",
        "  %beta2.power.next = fmul double %beta2.power.current, %beta2",
        "  %one.minus.beta1 = fsub double 1.0, %beta1",
        "  %one.minus.beta2 = fsub double 1.0, %beta2",
        "  %one.minus.beta1.power = fsub double 1.0, %beta1.power.next",
        "  %one.minus.beta2.power = fsub double 1.0, %beta2.power.next",
        "  br label %update.0.header",
    ))
    for pair_index, (parameter, _gradient) in enumerate(pairs):
        count_value = parameter_counts[parameter]
        next_block = (f"update.{pair_index + 1}.header"
                      if pair_index + 1 < len(pairs) else "optimizer.latch")
        predecessor = ("%optimizer.prepare" if pair_index == 0
                       else f"%update.{pair_index - 1}.exit")
        lines.extend((
            f"update.{pair_index}.header:",
            f"  %update.index.{pair_index} = phi i64 [ 0, {predecessor} ], [ %update.next.{pair_index}, %update.{pair_index}.body ]",
            f"  %update.active.{pair_index} = icmp ult i64 %update.index.{pair_index}, {count_value}",
            f"  br i1 %update.active.{pair_index}, label %update.{pair_index}.body, label %update.{pair_index}.exit",
            f"update.{pair_index}.body:",
            f"  %parameter.element.{pair_index} = getelementptr double, ptr %parameter.ptr.{pair_index}, i64 %update.index.{pair_index}",
            f"  %gradient.element.{pair_index} = getelementptr double, ptr %gradient.accumulator.{pair_index}, i64 %update.index.{pair_index}",
            f"  %moment1.element.{pair_index} = getelementptr double, ptr %moment1.ptr.{pair_index}, i64 %update.index.{pair_index}",
            f"  %moment2.element.{pair_index} = getelementptr double, ptr %moment2.ptr.{pair_index}, i64 %update.index.{pair_index}",
            f"  %parameter.value.{pair_index} = load double, ptr %parameter.element.{pair_index}, align 8",
            f"  %gradient.sum.{pair_index} = load double, ptr %gradient.element.{pair_index}, align 8",
            f"  %gradient.group.count.{pair_index} = sitofp i32 %group.count to double",
            f"  %gradient.average.{pair_index} = fdiv double %gradient.sum.{pair_index}, %gradient.group.count.{pair_index}",
            f"  %gradient.value.{pair_index} = fmul double %gradient.average.{pair_index}, %clip.scale",
            f"  %moment1.value.{pair_index} = load double, ptr %moment1.element.{pair_index}, align 8",
            f"  %moment2.value.{pair_index} = load double, ptr %moment2.element.{pair_index}, align 8",
            f"  %moment1.old.{pair_index} = fmul double %beta1, %moment1.value.{pair_index}",
            f"  %moment1.grad.{pair_index} = fmul double %one.minus.beta1, %gradient.value.{pair_index}",
            f"  %moment1.new.{pair_index} = fadd double %moment1.old.{pair_index}, %moment1.grad.{pair_index}",
            f"  %gradient.square.{pair_index} = fmul double %gradient.value.{pair_index}, %gradient.value.{pair_index}",
            f"  %moment2.old.{pair_index} = fmul double %beta2, %moment2.value.{pair_index}",
            f"  %moment2.grad.{pair_index} = fmul double %one.minus.beta2, %gradient.square.{pair_index}",
            f"  %moment2.new.{pair_index} = fadd double %moment2.old.{pair_index}, %moment2.grad.{pair_index}",
            f"  %moment1.hat.{pair_index} = fdiv double %moment1.new.{pair_index}, %one.minus.beta1.power",
            f"  %moment2.hat.{pair_index} = fdiv double %moment2.new.{pair_index}, %one.minus.beta2.power",
            f"  %moment2.sqrt.{pair_index} = call double @llvm.sqrt.f64(double %moment2.hat.{pair_index})",
            f"  %adam.denom.{pair_index} = fadd double %moment2.sqrt.{pair_index}, %epsilon",
            f"  %adam.ratio.{pair_index} = fdiv double %moment1.hat.{pair_index}, %adam.denom.{pair_index}",
            f"  %adam.scaled.{pair_index} = fmul double %lr, %adam.ratio.{pair_index}",
            f"  %parameter.new.{pair_index} = fsub double %parameter.value.{pair_index}, %adam.scaled.{pair_index}",
            f"  store double %parameter.new.{pair_index}, ptr %parameter.element.{pair_index}, align 8",
            f"  store double %moment1.new.{pair_index}, ptr %moment1.element.{pair_index}, align 8",
            f"  store double %moment2.new.{pair_index}, ptr %moment2.element.{pair_index}, align 8",
            f"  store double 0.0, ptr %gradient.element.{pair_index}, align 8",
            f"  %update.next.{pair_index} = add i64 %update.index.{pair_index}, 1",
            f"  br label %update.{pair_index}.header",
            f"update.{pair_index}.exit:",
            f"  br label %{next_block}",
        ))
    lines.extend((
        "optimizer.latch:",
        "  store double %beta1.power.next, ptr %beta1.power.ptr, align 8",
        "  store double %beta2.power.next, ptr %beta2.power.ptr, align 8",
        "  %iteration.current = load i32, ptr %iteration.ptr, align 4",
        "  %iteration.next = add i32 %iteration.current, 1",
        "  store i32 %iteration.next, ptr %iteration.ptr, align 4",
        "  store double 0.0, ptr %gradient.norm.square.ptr, align 8",
        "  br label %training.continue",
        "training.continue:",
        "  %training.next = add i32 %training.iteration, 1",
        "  br label %training.header",
        "training.exit:",
    ))
    for cycle_index, _value_id in enumerate(cycled):
        lines.append(
            f"  store ptr %cycle.bank.{cycle_index}, ptr %cycle.addr.{cycle_index}, align 8"
        )
    lines.extend(("  ret void", "}"))
    loop_emission.lines(lines, body_start)
    sqrt_declaration = (
        "" if "@llvm.sqrt.f64" in renamed
        else "\ndeclare double @llvm.sqrt.f64(double)\n"
    )
    if sqrt_declaration:
        loop_emission.kernel_declaration(
            "llvm.sqrt.f64", sqrt_declaration.strip("\n"),
            origin=(__name__, "with_native_adam_loop"),
        )
    state = {
        "kind": "adam",
        "first_moment": first_moment_ids,
        "second_moment": second_moment_ids,
        "gradient_accumulator": gradient_accumulator_ids,
        "steps": steps_id,
        "learning_rate": learning_rate_id,
        "beta1": beta1_id,
        "beta2": beta2_id,
        "epsilon": epsilon_id,
        "beta1_power": beta1_power_id,
        "beta2_power": beta2_power_id,
        "iteration": iteration_id,
        "gradient_norm": gradient_norm_id,
        "clipped_gradient_norm": clipped_gradient_norm_id,
        "cycled_value_ids": cycled,
        "cycle_length": cycle_length,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_global_gradient_norm": max_global_gradient_norm,
    }
    llvm_ir = renamed.rstrip() + sqrt_declaration + "\n" + "\n".join(lines) + "\n"
    return LLVMFunctionArtifact(
        name=selected_name,
        llvm_ir=llvm_ir,
        emission=loop_emission.artifact(selected_name, llvm_ir, buffer_order),
        buffer_order=tuple(buffer_order),
        buffer_shapes=tuple(buffer_shapes),
        extent_order=artifact.extent_order,
        shortfalls=(),
        buffer_dtypes=tuple(buffer_dtypes),
        needs_text_sink=artifact.needs_text_sink,
        output_publications=artifact.output_publications,
        output_surfaces=artifact.output_surfaces,
        training_steps_value_id=steps_id,
        learning_rate_value_id=learning_rate_id,
        optimizer_state_value_ids=state,
    )


def emit_ssa_function_to_llvm(
    module: _IRModule, function_name: str, *, entry_name: str | None = None,
    text_sink: bool = False,
    pi_solver: str | None = None,
    pi_epsilon: float | None = None,
    watch: _Sequence[int] = (),
    history: int = 0,
    c_shell_control=None,
    _bounded_part: _Any = None,
) -> LLVMFunctionArtifact:
    """Render one SSA function of table-covered instructions as LLVM IR.

    A straight-line function longer than the work contract's region bound is
    emitted as bounded parts (``ssa_bounded_parts``): one LLVM module per
    part, listed on the artifact's ``linked_llvm``, and an entry that calls
    them in order over one shared buffer table.  ``_bounded_part`` is that
    shared table while a part is being emitted; callers do not pass it.

    ``c_shell_control=CShellControl(...)`` explicitly selects a mixed AOT
    product and returns a CModuleArtifact: C orchestration with the named
    scalar numerical sections emitted as LLVM. The default stays pure LLVM.

    ``text_sink`` states the target's publication capability. A shell-class
    target links ``turing_stream_buffer.c`` and takes publications as calls
    into it; a bare native artifact has no sink, so publications are elided
    -- they are never load-bearing for the numerics, and the same SSA runs
    either way.

    ``watch`` names value ids of ``function_name`` to expose in the public
    buffer ABI in addition to the program's own outputs, purely so a
    diagnostic can read them. Only the root function's own values can be
    watched, and only values that survive to its frame.

    This is deliberately the *non-perturbing* way to observe an internal
    value. It appends an output slot and copies a value the program already
    computed; it introduces no new arithmetic, reorders nothing, and renames
    nothing. The alternative people reach for -- adding an expression to the
    authored source to make a value reachable -- shifts value ids and can
    rebind the very thing being measured, which has produced false readings
    in this tree more than once.

    A watch is absent unless asked for: with ``watch=()`` the emitted module
    is byte-identical to what it would otherwise be, so nothing about a
    shipped artifact depends on this existing.
    """

    if c_shell_control is not None:
        if watch or history or text_sink or pi_solver is not None or pi_epsilon is not None:
            raise ValueError('C-shell control does not accept LLVM-only diagnostic/solver options')
        from .c_shell_sections import emit_c_shell_sections
        return emit_c_shell_sections(module, function_name, 'llvm', c_shell_control,
                                     entry_name=entry_name)
    from .native_code_retention import build_target_from_metadata
    artifact_build_target = build_target_from_metadata(module.metadata)
    from .ssa_object_operations import validate_object_operations
    validate_object_operations(module, function_name)
    from .runtime_abi import refuse_host_callbacks
    refuse_host_callbacks(module, function_name, "LLVM")
    function = module.functions[function_name]
    if function.metadata.get("native_interface"):
        from .identity_concordance import CorrelationTable
        findings = CorrelationTable._native_interface_findings(module)
        if findings:
            raise ValueError(f"native interface emission refused: {findings[:3]}")
        if watch or history or text_sink:
            raise ValueError("native interface has no body to watch or publish")
        piece = function.metadata["llvm_piece"]
        symbol = str(piece["symbol"])
        exported = entry_name or function_name
        if exported == symbol:
            raise ValueError("native interface entry must differ from its object symbol")
        # The public buffer ABI is unchanged. Only assembly remains here:
        # forward the two ABI pointers to the accepted object, not a graph.
        return LLVMFunctionArtifact(name=exported,
            llvm_ir=(f"declare void @{symbol}(ptr, ptr)\n"
                     f"define void @{exported}(ptr %buffers, ptr %extents) {{\n"
                     f"  call void @{symbol}(ptr %buffers, ptr %extents)\n  ret void\n}}\n"),
            buffer_order=tuple(piece["buffer_order"]),
            buffer_shapes=tuple(piece["buffer_shapes"]),
            buffer_dtypes=tuple(piece["buffer_dtypes"]),
            buffer_element_dtypes=tuple(piece.get("buffer_element_dtypes", ())),
            buffer_ranks=tuple(piece.get("buffer_ranks", ())),
            buffer_roles=tuple(piece.get("buffer_roles", ())),
            extent_order=tuple(piece["extent_order"]), shortfalls=(),
            build_target=artifact_build_target,
            linked_objects=tuple(piece["linked_objects"]),
            needs_prng_runtime=bool(piece.get("needs_prng_runtime")),
            entropy_plan=piece.get("entropy_plan"),
            external_reference_thunks=tuple(piece.get("external_reference_thunks", ())),
            needs_validation_runtime=bool(piece.get("needs_validation_runtime")))

    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        extract_llvm_declaration,
        extract_llvm_function,
    )

    repository_closure, _authored_leaves = _internal_call_closure(
        module, function_name
    )
    # A linked LLVM piece (or runtime-slot external) is a leaf the closure
    # deliberately does not follow, so a root whose only callee is a piece
    # has a closure of one; only the module emitter renders a piece call.
    # Observed: ``initial_condition_lhs`` (root = three calls to the
    # externals r1/r2/r3 at a literal 0, no planned region) reached the
    # single-function path and asked the kernel library for the leaf.
    calls_piece = any(
        bool(callee.metadata.get("llvm_piece"))
        for block in module.functions[function_name].blocks.values()
        for instruction in block.instrs
        if instruction.op in {"Call", "call"}
        for callee in (module.functions.get(
            str(instruction.attributes.get("callee") or "")),)
        if callee is not None
    )
    if (
        len(repository_closure) > 1
        or len(module.functions[function_name].blocks) > 1
        or calls_piece
        or any(_value_llvm_type(value) in _NARROW_FLOAT_LLVM_TYPES
               for value in function.args)
        # The repository module emitter owns exact physical integer widths
        # and signedness; the legacy register-only leaf path has no such ABI.
        or any(_value_llvm_type(v) in {"i8", "i16", "i128"}
               or (_unsigned_value(v) and _value_llvm_type(v) != "i1")
               for v in (*function.args, *(v
                   for b in function.blocks.values() for i in b.instrs
                   for v in (*i.args, *((i.res,) if i.res is not None else ())))))
        or any(str(i.op) == "Alloca" or i.attributes.get("native_heap_abi")
               for b in module.functions[function_name].blocks.values() for i in b.instrs)
        # The repository module emitter has the elementwise span Select.
        # The legacy scalar leaf emitter cannot render its span operands.
        or any(str(i.op) in {"Select", "where"} and i.res is not None
               and _declared_span_rank(i.res) > 0
               for b in module.functions[function_name].blocks.values()
               for i in b.instrs)
    ):
        if _bounded_part is not None:
            # A part is cut from a function this lane accepted; the module
            # emitter knows nothing of the shared buffer table.
            raise ValueError(
                f"bounded part {function_name!r} does not fit the "
                "single-function lane its program was emitted in"
            )
        artifact = _emit_repository_call_module(
            module,
            function_name,
            entry_name=entry_name or function_name,
            text_sink=text_sink,
            watch=watch,
            history=history,
        )
        artifact.build_target = artifact_build_target
        return artifact

    function = module.functions[function_name]
    name = entry_name or function_name
    shortfalls: list[LLVMEmissionShortfall] = []
    from .ir_identities import precision_backend_shortfalls
    shortfalls.extend(
        LLVMEmissionShortfall(
            item["function"], "precision_section",
            "backend cannot honour precision obligations "
            + repr(item["missing"]),
        )
        for item in precision_backend_shortfalls(
            module, "llvm", (function_name,)
        )
    )
    lines: list[str] = []
    globals_out: list[str] = []
    # A bounded part shares its program's one buffer table, extent table and
    # buffer aliases with every other part: a value has one slot whichever
    # part reads it.  What is per function is only which pointers this
    # function has loaded (``loaded_buffers``) and its scalar registers.
    shared_table = _bounded_part or {}
    buffer_ids: list[int] = shared_table.get("buffer_ids", [])
    buffer_index: dict[int, int] = shared_table.get("buffer_index", {})
    extent_order: list[tuple[int, str, int | None]] = shared_table.get(
        "extent_order", [])
    extent_slots: dict[tuple[int, str, int | None], int] = shared_table.get(
        "extent_slots", {})
    loaded_buffers: set[int] = set()
    scalars: dict[int, tuple[str, str]] = {}   # value id -> (rendering, type)
    kernels_used: set[str] = set()
    bounded_definitions: dict[str, str] = {}
    publishes_text = False
    value_shapes: dict[int, tuple[_Any, ...]] = {
        int(argument.id): tuple(argument.shape or ())
        for argument in function.args
    }
    value_llvm_types: dict[int, str] = {
        int(argument.id): _value_llvm_type(argument)
        for argument in function.args
    }
    for block in function.blocks.values():
        for instruction in block.instrs:
            for argument in instruction.args:
                value_shapes.setdefault(
                    int(argument.id), tuple(argument.shape or ()),
                )
            if instruction.res is not None:
                value_shapes[int(instruction.res.id)] = tuple(
                    instruction.res.shape or ()
                )
                value_llvm_types[int(instruction.res.id)] = _value_llvm_type(
                    instruction.res
                )
    # A part's own Ret lists its boundary values; what the PROGRAM returns
    # is its undivided function's Ret, and only those results must own a
    # buffer of their own (a shape-only result that merely crosses a part
    # boundary stays the alias it is in the undivided function).
    returned_ids = shared_table["returned_ids"] if _bounded_part else {
        int(argument.id)
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op in {"Ret", "ret", "Return", "return"}
        for argument in instruction.args
    }
    buffer_aliases: dict[int, int] = shared_table.get("buffer_aliases", {})
    #: value id -> its ``@const.vec`` definition line, shared by every part.
    constant_globals: dict[int, str] = shared_table.setdefault(
        "constant_globals", {})

    # Plan 100, 4.3: the single-block lane posts each unit beside the lines
    # that hold it, on the module's attached book; the text is untouched.
    from .concordance_declarations import (
        EMISSION_LLVM, ArtifactPart, Backend, FUNCTION_TEXT_PENDING,
        VALUE_WITHOUT_IDENTITY_CELL, UnitKind,
    )
    from .emission_concordance import (
        ArtifactEmission, call_demands, emission_book, emission_recorder,
        kernel_source_cell, post_artifact_part, value_cell,
    )

    emission = emission_book(module, "emit_ssa_function_to_llvm")
    if (
        _bounded_part is None and emission is None
        and not watch and not history
    ):
        # A module with an attached book is not divided here: the division
        # would have to be posted on that book, and no page records it yet.
        divided = _emit_bounded_llvm_parts(
            module, function, name, text_sink=text_sink,
            pi_solver=pi_solver, pi_epsilon=pi_epsilon,
            value_shapes=value_shapes, value_llvm_types=value_llvm_types,
            returned_ids=returned_ids,
            artifact_build_target=artifact_build_target,
            shortfalls=shortfalls,
        )
        if divided is not None:
            return divided
    header = f"define void @{name}(ptr %buffers, ptr %extents) {{"
    recorder = emission_recorder(
        emission, function, Backend.LLVM_SCALAR, stage=EMISSION_LLVM,
        symbol=name,
    )
    recorder.header(header, args=function.args, spelling=name)
    recorder.unit(
        UnitKind.BLOCK_LABEL, "entry:", spelling="entry",
        block=next(iter(function.blocks), None),
    )
    span = recorder.span(lines)

    def buffer(value_id: int) -> str:
        # The instruction stream is already scheduled by the compiler; a
        # buffer pointer is loaded inline at its first use, in stream order,
        # never collected and reordered.
        value_id = int(value_id)
        seen = set()
        while value_id in buffer_aliases:
            if value_id in seen:
                raise ValueError("cyclic SSA buffer alias")
            seen.add(value_id)
            value_id = int(buffer_aliases[value_id])
        # Program: ``k = tensor([5., 1., 2., 3.]); k.unsqueeze(0) + row``.
        # Wrong record: the view aliased the Const's value id, and this
        # resolver gave that id a runtime buffer slot; the Const's data lives
        # in its ``@const.vec`` global, so the slot was never written and the
        # sum read zeros.  Rule: a value whose storage is a constant global
        # is that global -- the alias chain ends at its storage, not at a
        # new slot (as the clone path and call arguments already read it).
        known = scalars.get(value_id)
        if known is not None and known[1] == "ptr" and str(known[0]).startswith("@const.vec."):
            return str(known[0])
        # Program: a (32, 1) literal assembled from one scalar Const per row
        # (``tensor([[s + 1.] for s in range(32)])``), in a program the
        # bounded emission divides into parts.  Wrong record: rows whose
        # Const was emitted in an earlier part were read in a later one
        # through the shared buffer table, as slots nothing wrote, and the
        # literal came out partly or wholly zero (32 rows: 21 nonzero; 64:
        # none).  Rule: a constant global is the value's storage in every
        # part that reads it; each part is its own module and the global is
        # private, so the reading part states the same definition.
        definition = constant_globals.get(value_id)
        if definition is not None:
            symbol = f"@const.vec.{value_id}"
            if definition not in globals_out:
                globals_out.append(definition)
            scalars[value_id] = (symbol, "ptr")
            return symbol
        if value_id not in buffer_index:
            buffer_index[value_id] = len(buffer_ids)
            buffer_ids.append(value_id)
        if value_id not in loaded_buffers:
            loaded_buffers.add(value_id)
            index = buffer_index[value_id]
            lines.append(
                f"  %buffer.addr.{value_id} = getelementptr ptr, ptr %buffers, "
                f"i64 {index}"
            )
            lines.append(
                f"  %buffer.{value_id} = load ptr, ptr %buffer.addr.{value_id}, "
                "align 8"
            )
        return f"%buffer.{value_id}"

    def runtime_extent(value_id: int, axis: int, tag: str) -> str:
        """An i32 register holding one axis length, measured at call time.

        The public ABI already carries an ``%extents`` vector that the executor
        fills from the real buffers, so a runtime axis length needs a slot in
        that vector rather than a compile-time constant. Slots are memoised so
        one axis is measured once per function.
        """

        key = (int(value_id), "dim", int(axis))
        slot = extent_slots.get(key)
        if slot is None:
            slot = len(extent_order)
            extent_order.append(key)
            extent_slots[key] = slot
        address = f"%extent.addr.{tag}.{slot}"
        register = f"%extent.{tag}.{slot}"
        lines.append(
            f"  {address} = getelementptr i32, ptr %extents, i64 {slot}"
        )
        lines.append(f"  {register} = load i32, ptr {address}, align 4")
        return register

    def as_type(value_id: int, wanted: str, tag: str) -> str | None:
        known = scalars.get(int(value_id))
        if known is None:
            return None
        rendering, kind = known
        if kind == wanted:
            return rendering
        if wanted in {"i32", "i64"} and kind == "i1":
            # A single-leaf Python bool Add has an int64 result just as a
            # repository call does. Preserve that declared domain by extending
            # its bool operands before arithmetic, rather than refusing the
            # exact i1 -> integer conversion as an unavailable operand.
            if not rendering.startswith("%"):
                return str(int(rendering))
            register = f"%conv.{tag}"
            lines.append(f"  {register} = zext {kind} {rendering} to {wanted}")
            return register
        if wanted == "double" and kind in {"i1", "i32", "i64"}:
            if not rendering.startswith("%"):
                return _double_literal(float(int(rendering)))
            register = f"%conv.{tag}"
            opcode = "uitofp" if kind == "i1" else "sitofp"
            lines.append(f"  {register} = {opcode} {kind} {rendering} to double")
            return register
        if wanted in {"i32", "i64"} and kind == "double":
            if not rendering.startswith("%"):
                return str(int(float.fromhex(rendering)))
            register = f"%conv.{tag}"
            lines.append(f"  {register} = fptosi double {rendering} to {wanted}")
            return register
        if wanted == "i1" and kind != "ptr":
            zero = "0.0" if kind == "double" else "0"
            comparison = "fcmp une" if kind == "double" else "icmp ne"
            register = f"%conv.{tag}"
            lines.append(
                f"  {register} = {comparison} {kind} {rendering}, {zero}"
            )
            return register
        return None

    def emit_semantic_tensor_call(instruction, symbol: str) -> str | None:
        """Expand a semantic tensor Call into the private C-kernel ABI.

        Returns ``None`` when this is not one of the elementwise kernels,
        an empty string on success, or a diagnostic string on malformed
        semantic operands.
        """

        tensor_operation = instruction.attributes.get("tensor_operation")
        if (
            instruction.res is None
            or tensor_operation is None
            or symbol not in {
                "binary_double", "binary_scalar_double", "unary_double",
            }
        ):
            return None
        from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
            c_tensor_opcode,
        )

        exact_literal = _scalar_i64_equality_literal(instruction, symbol)
        if exact_literal is not None:
            result_id = int(instruction.res.id)
            operand = as_type(int(instruction.args[0].id), "i64", f"scalar.eq.{result_id}")
            if operand is None:
                return "integer predicate has no scalar i64 operand"
            comparison = f"%scalar.eq.{result_id}"
            lines.append(f"  {comparison} = icmp eq i64 {operand}, {exact_literal}")
            scalars[result_id] = (comparison, "i1")
            return ""

        opcode = c_tensor_opcode(str(tensor_operation))
        if opcode is None:
            return f"no C tensor opcode for {tensor_operation!r}"
        opcode_kind, opcode_value = opcode
        result_id = int(instruction.res.id)
        result_count = _value_element_count(instruction.res)
        destination = buffer(result_id)
        if symbol == "unary_double":
            if opcode_kind != "unary" or len(instruction.args) != 1:
                return "semantic unary call has an invalid operand layout"
            source = buffer(int(instruction.args[0].id))
            lines.append(
                f"  call void @unary_double(ptr {source}, ptr {destination}, "
                f"i32 {result_count}, i32 {opcode_value})"
            )
            kernels_used.add(symbol)
            return ""
        if opcode_kind != "binary":
            return "semantic binary call resolved to a non-binary opcode"
        if symbol == "binary_double":
            if len(instruction.args) != 2:
                return "semantic binary call requires two operands"
            left = buffer(int(instruction.args[0].id))
            right = buffer(int(instruction.args[1].id))
            lines.append(
                f"  call void @binary_double(ptr {left}, ptr {right}, "
                f"ptr {destination}, i32 {result_count}, i32 {opcode_value})"
            )
            kernels_used.add(symbol)
            return ""

        reverse = bool(instruction.attributes.get("reverse", False))
        scalar_literal = instruction.attributes.get("right_scalar")
        array_argument = None
        scalar_rendering = None
        if scalar_literal is not None and len(instruction.args) == 1:
            array_argument = instruction.args[0]
            scalar_rendering = _double_literal(float(scalar_literal))
        elif len(instruction.args) == 2:
            left, right = instruction.args
            left_count = _value_element_count(left)
            right_count = _value_element_count(right)
            if left_count == result_count and right_count == 1:
                array_argument, scalar_argument = left, right
            elif left_count == 1 and right_count == result_count:
                array_argument, scalar_argument = right, left
                reverse = not reverse
            else:
                scalar_argument = None
            if array_argument is not None and scalar_argument is not None:
                scalar_rendering = as_type(
                    int(scalar_argument.id),
                    "double",
                    f"semantic.scalar.{result_id}",
                )
                if scalar_rendering is None:
                    scalar_pointer = buffer(int(scalar_argument.id))
                    scalar_rendering = f"%semantic.scalar.{result_id}"
                    lines.append(
                        f"  {scalar_rendering} = load double, "
                        f"ptr {scalar_pointer}, align 8"
                    )
        if array_argument is None or scalar_rendering is None:
            return "semantic scalar binary call has an invalid operand layout"
        if _value_llvm_type(array_argument) != "double" or _value_llvm_type(instruction.res) != "double":
            return "double tensor kernel requires double input and output storage"
        source = buffer(int(array_argument.id))
        lines.append(
            f"  call void @binary_scalar_double(ptr {source}, "
            f"double {scalar_rendering}, ptr {destination}, "
            f"i32 {result_count}, i32 {opcode_value}, i32 {int(reverse)})"
        )
        kernels_used.add(symbol)
        return ""

    # Scalar public arguments are ordinary resident buffers just like tensor
    # arguments. Load them once at entry so scalar SSA can use the same
    # likeness table instead of requiring a Python-side scalar evaluator.
    for argument in function.args:
        argument_pointer = buffer(int(argument.id))
        if tuple(argument.shape or ()):
            accounting = dict(argument.accounting or {})
            if (
                accounting.get("compiler_frame_sequence_id") is not None
                and accounting.get("compiler_frame_member") is not None
            ):
                scalars[int(argument.id)] = (argument_pointer, "ptr")
            span.take(UnitKind.FORMAL, args=(argument,), spelling=argument_pointer)
            continue
        llvm_type = _value_llvm_type(argument)
        register = f"%argument.{int(argument.id)}"
        lines.append(
            f"  {register} = load {llvm_type}, ptr {argument_pointer}, "
            f"align {_align(llvm_type)}"
        )
        scalars[int(argument.id)] = (register, llvm_type)
        span.take(UnitKind.FORMAL, args=(argument,), spelling=register)

    for block in function.blocks.values():
        for instruction in block.instrs:
            # Every path below ends in ``continue``; the lines an
            # instruction appends are posted when the next one opens.
            span.open(instruction)
            operation = instruction.op
            if (operation == "Call" and instruction.attributes.get("tensor_operation") == "extent"
                    and not instruction.attributes.get("callee")):
                operation = "extent"
            result_id = int(instruction.res.id) if instruction.res is not None else None

            if operation == "extent":
                kind = str(instruction.attributes.get("extent_kind"))
                axis = instruction.attributes.get("axis")
                slot = len(extent_order)
                source_id = int(instruction.args[0].id)
                if kind == "shape":
                    rank = len(value_shapes.get(source_id, ()))
                    extent_order.extend(
                        (source_id, "shape", shape_axis)
                        for shape_axis in range(rank)
                    )
                    if rank == 0:
                        extent_order.append((source_id, "shape", None))
                else:
                    extent_order.append((
                        source_id, kind,
                        int(axis) if axis is not None else None,
                    ))
                address = f"%extent.addr.{slot}"
                lines.append(
                    f"  {address} = getelementptr i32, ptr %extents, i64 {slot}"
                )
                if kind == "shape":
                    scalars[result_id] = (address, "ptr")
                else:
                    register = f"%extent.{slot}"
                    lines.append(f"  {register} = load i32, ptr {address}, align 4")
                    scalars[result_id] = (register, "i32")
                continue

            if operation == "Pi":
                from .bounded_constants import materialize_pi

                selected_solver = (
                    pi_solver
                    or instruction.attributes.get("constant_solver")
                    or "literal"
                )
                selected_epsilon = (
                    pi_epsilon
                    if pi_epsilon is not None
                    else instruction.attributes.get("requested_epsilon")
                )
                materialization = materialize_pi(
                    selected_solver, selected_epsilon,
                )
                if materialization.value is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, "Pi",
                        "pi materialization rejected by caller policy",
                    ))
                elif materialization.llvm_symbol is None:
                    scalars[result_id] = (
                        _double_literal(materialization.value), "double",
                    )
                else:
                    register = f"%pi.{result_id}"
                    lines.append(
                        f"  {register} = call double "
                        f"@{materialization.llvm_symbol}()"
                    )
                    scalars[result_id] = (register, "double")
                    bounded_definitions[materialization.llvm_symbol] = (
                        materialization.llvm_function
                    )
                continue

            if operation == "Const":
                payload = instruction.attributes.get("constant")
                if payload is None:
                    payload = instruction.attributes.get("values")
                if payload is None and "value" in instruction.attributes:
                    payload = instruction.attributes.get("value")
                if isinstance(payload, (tuple, list)):
                    symbol = f"@const.vec.{result_id}"
                    # The element type is the value's declared dtype: a
                    # float64 tensor literal (a broadcast scalar, a table)
                    # is doubles; shape/axis vectors declare int32.
                    element_dtype = str(getattr(instruction.res, "dtype", "") or "")
                    if element_dtype in {"float64", "double", "f64"}:
                        element_type = "double"
                        elements = ", ".join(
                            f"double {_double_literal(float(item))}" for item in payload
                        )
                    else:
                        element_type = "i32"
                        elements = ", ".join(f"i32 {int(item)}" for item in payload)
                    globals_out.append(
                        f"{symbol} = private constant [{len(payload)} x {element_type}] [{elements}]"
                    )
                    constant_globals[result_id] = globals_out[-1]
                    recorder.unit(
                        UnitKind.DECLARATION, globals_out[-1],
                        result=instruction.res, spelling=symbol,
                        instruction=instruction,
                    )
                    scalars[result_id] = (symbol, "ptr")
                elif isinstance(payload, float) and not payload.is_integer():
                    scalars[result_id] = (_double_literal(payload), "double")
                elif payload is not None:
                    scalars[result_id] = (str(int(payload)), "i32")
                else:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, "Const", "constant without payload",
                    ))
                continue

            if operation == "StaticRef":
                scalars[result_id] = (
                    str(int(instruction.attributes["reference_handle"])),
                    "i64",
                )
                continue

            if operation == "string_token" and instruction.res is not None:
                scalars[result_id] = (
                    str(int(instruction.attributes.get("token", 0))),
                    _value_llvm_type(instruction.res),
                )
                continue

            if operation in {"NoneValue", "nonevalue"} and (
                instruction.res is not None
            ):
                scalars[result_id] = (
                    "0", _value_llvm_type(instruction.res),
                )
                continue

            if operation in {"GetElementPtr", "getelementptr"} and (
                instruction.res is not None and len(instruction.args) >= 2
            ):
                base = instruction.args[0]
                base_value = scalars.get(int(base.id))
                base_pointer = (
                    base_value[0]
                    if base_value is not None and base_value[1] == "ptr"
                    else buffer(int(base.id))
                )
                indices = []
                trouble = None
                for position, argument in enumerate(instruction.args[1:]):
                    rendered = as_type(
                        int(argument.id), "i32",
                        f"gep.{result_id}.{position}",
                    )
                    if rendered is None:
                        trouble = (
                            "address index is not an emitted integer scalar"
                        )
                        break
                    indices.append(rendered)
                if trouble is not None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, operation, trouble,
                    ))
                    continue
                # The element type is the span's own dtype. A fixed i64 stride
                # silently addresses the wrong element for any span that is
                # not eight bytes wide.
                element_type = _value_llvm_type(base)
                if element_type == "ptr":
                    element_type = "i64"
                extents = value_shapes.get(int(base.id), ())
                if not extents:
                    # A span whose extents are only known at call time still
                    # declares its rank through its record-field identity.
                    declared_rank = int(
                        (getattr(base, "accounting", None) or {}).get(
                            "program_abi_rank"
                        ) or 0
                    )
                    if declared_rank:
                        extents = (None,) * declared_rank
                if len(indices) == 1:
                    offset = indices[0]
                elif len(extents) == len(indices):
                    # Row-major linearisation. A declared integer axis folds to
                    # a constant; a symbolic one is measured from the real
                    # buffer through the extents vector, so a runtime grid
                    # size needs no compile-time specialisation.
                    offset = indices[0]
                    for axis, index in enumerate(indices[1:], start=1):
                        extent = extents[axis]
                        stride = (
                            str(int(extent)) if isinstance(extent, int)
                            else runtime_extent(
                                int(base.id), axis, f"gep{result_id}",
                            )
                        )
                        scaled = f"%address.{result_id}.scale.{axis}"
                        lines.append(
                            f"  {scaled} = mul i32 {offset}, {stride}"
                        )
                        summed = f"%address.{result_id}.sum.{axis}"
                        lines.append(
                            f"  {summed} = add i32 {scaled}, {index}"
                        )
                        offset = summed
                else:
                    # Multi-axis addressing needs this span's declared extents.
                    # Folding the trailing indices away would silently read the
                    # wrong element, so the storage identity is named instead.
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, operation,
                        f"{len(indices)}-axis address needs declared extents "
                        f"for %t{int(base.id)}; its storage carries {extents!r}",
                    ))
                    continue
                address = f"%address.{result_id}"
                lines.append(
                    f"  {address} = getelementptr {element_type}, "
                    f"ptr {base_pointer}, i32 {offset}"
                )
                scalars[result_id] = (address, "ptr")
                continue

            if operation in {"Store", "store"} and len(instruction.args) == 2:
                source, address = instruction.args
                stored = scalars.get(int(source.id))
                destination = scalars.get(int(address.id))
                if stored is None or destination is None or destination[1] != "ptr":
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, operation,
                        "store source or destination address has no emitted producer",
                    ))
                    continue
                lines.append(
                    f"  store {stored[1]} {stored[0]}, ptr {destination[0]}, "
                    f"align {_align(stored[1])}"
                )
                continue

            if operation in {"Load", "load"} and (
                instruction.res is not None and len(instruction.args) == 1
            ):
                address = scalars.get(int(instruction.args[0].id))
                if address is None or address[1] != "ptr":
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, operation,
                        "load address has no emitted pointer producer",
                    ))
                    continue
                llvm_type = _value_llvm_type(instruction.res)
                register = f"%load.{result_id}"
                lines.append(
                    f"  {register} = load {llvm_type}, ptr {address[0]}, "
                    f"align {_align(llvm_type)}"
                )
                scalars[result_id] = (register, llvm_type)
                continue

            if operation in {"Ret", "ret", "Return", "return"}:
                for position, argument in enumerate(instruction.args):
                    value_id = int(argument.id)
                    known = scalars.get(value_id)
                    if known is None or known[1] == "ptr":
                        # Tensor-producing kernels already write to this
                        # buffer. Calling buffer() here also exposes an output
                        # that otherwise had no downstream consumer.
                        buffer(value_id)
                        continue
                    # The public buffer for this output is allocated with the
                    # value's declared dtype, so the store must use that same
                    # type. Widening to double here would write eight bytes
                    # into a four-byte slot and read back as noise.
                    declared = _value_llvm_type(argument)
                    rendering = as_type(
                        value_id, declared, f"return.{position}"
                    )
                    if rendering is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            function_name, "return",
                            f"output %t{value_id} cannot render as {declared}",
                        ))
                        continue
                    destination = buffer(value_id)
                    lines.append(
                        f"  store {declared} {rendering}, ptr {destination}, "
                        "align 8"
                    )
                continue

            if (
                operation in _SHAPE_ONLY
                and instruction.res is not None
                and instruction.args
            ):
                source_id = int(instruction.args[0].id)
                if result_id in returned_ids:
                    source_pointer = buffer(source_id)
                    destination = buffer(result_id)
                    if destination != source_pointer:
                        lines.append(
                            "  call void @llvm.memcpy.p0.p0.i64("
                            f"ptr {destination}, ptr {source_pointer}, "
                            f"i64 {_value_element_count(instruction.res) * 8}, "
                            "i1 false)"
                        )
                    scalars[result_id] = (destination, "ptr")
                else:
                    buffer_aliases[result_id] = source_id
                    scalars[result_id] = (buffer(source_id), "ptr")
                continue

            if (
                operation in {"clone", "copy", "detach"}
                and instruction.res is not None
                and len(instruction.args) == 1
            ):
                source_id = int(instruction.args[0].id)
                known = scalars.get(source_id)
                if known is not None and known[1] != "ptr":
                    scalars[result_id] = known
                else:
                    source_pointer = (
                        known[0]
                        if known is not None and known[1] == "ptr"
                        else buffer(source_id)
                    )
                    destination = buffer(result_id)
                    lines.append(
                        "  call void @llvm.memcpy.p0.p0.i64("
                        f"ptr {destination}, ptr {source_pointer}, "
                        f"i64 {_value_block_bytes(instruction.res)}, i1 false)"
                    )
                    scalars[result_id] = (destination, "ptr")
                continue

            callee = instruction.attributes.get("callee")
            if (
                operation == "stream_publish"
                or callee == "turing_stream_publish"
            ):
                if not text_sink:
                    continue        # no sink on this target: elide
                payload = instruction.args[0] if instruction.args else None
                if payload is None:
                    continue
                value_id = int(payload.id)
                known = scalars.get(value_id)
                if known is not None and known[1] == "double":
                    rendered = known[0]
                else:
                    pointer = buffer(value_id)
                    rendered = f"%publish.{value_id}.{len(lines)}"
                    lines.append(
                        f"  {rendered} = load double, ptr {pointer}, align 8"
                    )
                stream_id = int(instruction.attributes.get("stream_id", 0))
                final = 1 if instruction.attributes.get("final") else 0
                lines.append(
                    f"  call void @turing_stream_publish_double("
                    f"i32 {stream_id}, double {rendered}, i32 {final})"
                )
                publishes_text = True
                continue
            if callee is not None:
                symbol = str(callee)
                if (
                    symbol in {
                        "acos", "acosh", "asin", "asinh", "atan", "atanh",
                        "cos", "cosh", "exp", "log", "sin", "sinh", "sqrt",
                        "tan", "tanh",
                    }
                    and instruction.res is not None
                    and not tuple(getattr(instruction.res, "shape", ()) or ())
                    and len(instruction.args) == 1
                ):
                    argument = as_type(
                        int(instruction.args[0].id), "double",
                        f"libm.{result_id}",
                    )
                    if argument is None:
                        shortfalls.append(LLVMEmissionShortfall(
                            function_name, symbol,
                            "scalar libm operand cannot render as double",
                        ))
                    else:
                        register = f"%libm.{symbol}.{result_id}"
                        lines.append(
                            f"  {register} = call double @{symbol}(double {argument})"
                        )
                        scalars[result_id] = (register, "double")
                    continue
                semantic_diagnostic = emit_semantic_tensor_call(
                    instruction, symbol,
                )
                if semantic_diagnostic is not None:
                    if semantic_diagnostic:
                        shortfalls.append(LLVMEmissionShortfall(
                            function_name, symbol, semantic_diagnostic,
                        ))
                    continue
                try:
                    returns, argument_types = _kernel_signature(symbol)
                except ValueError as error:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, symbol, str(error),
                    ))
                    continue
                kernels_used.add(symbol)
                arguments = list(instruction.args)
                output_argument = instruction.attributes.get("ssa_output_argument")
                if output_argument is not None and len(arguments) < len(argument_types):
                    arguments.insert(int(output_argument), instruction.res)
                if len(arguments) != len(argument_types):
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, symbol,
                        f"call has {len(arguments)} operands for "
                        f"{len(argument_types)} parameters",
                    ))
                    continue
                rendered: list[str] = []
                trouble: str | None = None
                for position, (argument_type, argument) in enumerate(
                    zip(argument_types, arguments)
                ):
                    value_id = int(argument.id)
                    if argument_type == "ptr":
                        known = scalars.get(value_id)
                        if known is not None and known[1] == "ptr":
                            rendered.append(f"ptr {known[0]}")
                        else:
                            rendered.append(f"ptr {buffer(value_id)}")
                    else:
                        rendering = as_type(
                            value_id, argument_type,
                            f"{result_id}.{position}",
                        )
                        if rendering is None and argument_type == "double":
                            pointer = buffer(value_id)
                            register = f"%load.{value_id}.{len(lines)}"
                            lines.append(
                                f"  {register} = load double, ptr {pointer}, align 8"
                            )
                            rendering = register
                        if rendering is None:
                            trouble = (
                                f"operand %t{value_id} cannot render as "
                                f"{argument_type}"
                            )
                            break
                        rendered.append(f"{argument_type} {rendering}")
                if trouble is not None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, symbol, trouble,
                    ))
                    continue
                joined = ", ".join(rendered)
                if returns == "void":
                    lines.append(f"  call void @{symbol}({joined})")
                else:
                    register = f"%call.{result_id}"
                    lines.append(
                        f"  {register} = call {returns} @{symbol}({joined})"
                    )
                    scalars[result_id] = (register, returns)
                    destination = buffer(result_id)
                    lines.append(
                        f"  store {returns} {register}, ptr {destination}, "
                        f"align {_align(returns)}"
                    )
                continue

            if operation == "BitCast" and instruction.res is not None and len(instruction.args) == 1:
                # Same-width reinterpretation at the dtypes' own widths (see
                # the module lane above); the register carries that type and
                # consumers convert from it.
                source_type = _llvm_type_for_dtype(instruction.args[0].dtype)
                target_type = _llvm_type_for_dtype(instruction.res.dtype)
                own = as_type(
                    int(instruction.args[0].id), source_type,
                    f"bitcast.src.{result_id}",
                )
                if (own is None or _llvm_bit_width(source_type) is None
                        or _llvm_bit_width(source_type) != _llvm_bit_width(target_type)):
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, str(operation),
                        f"bitcast {source_type} to {target_type} is not a same-width "
                        f"reinterpretation of %t{int(instruction.args[0].id)}",
                    ))
                    continue
                register = f"%bitcast.{result_id}"
                lines.append(
                    f"  {register} = bitcast {source_type} {own} to {target_type}"
                )
                scalars[result_id] = (register, target_type)
                continue

            if operation in {"Cast", "CastLike", "cast_like"} and instruction.res is not None and instruction.args:
                target_type = _value_llvm_type(instruction.res)
                if contract_integer_narrowing(instruction):
                    own_type = _value_llvm_type(instruction.args[0])
                    own = as_type(
                        int(instruction.args[0].id), own_type,
                        f"cast.narrow.{result_id}",
                    )
                    if own is not None:
                        lines.extend(
                            f"  {line}" for line in integer_narrowing_lines(
                                instruction.args[0].dtype, instruction.res.dtype,
                                own_type, own, f"%cast.narrow.{result_id}",
                            )
                        )
                rendering = as_type(
                    int(instruction.args[0].id), target_type,
                    f"cast.{result_id}",
                )
                if rendering is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, str(operation),
                        f"operand %t{int(instruction.args[0].id)} cannot cast to {target_type}",
                    ))
                    continue
                scalars[result_id] = (rendering, target_type)
                continue

            if operation in {"Deploy", "Join"}:
                # See the whole-module emitter: a deployment boundary is
                # scheduling around the program, not an instruction in it.
                lines.append(f"  ; {operation} deployment boundary")
                continue

            if (
                operation in {"Select", "where"}
                and instruction.res is not None
                and len(instruction.args) == 3
            ):
                # Select(mask, when_true, when_false). The mask carries its own
                # type; `as_type(..., "i1", ...)` is the same truthiness rule
                # the other targets apply, so a numeric or reference mask does
                # not need a separate opcode.
                target_type = _value_llvm_type(instruction.res)
                mask = as_type(
                    int(instruction.args[0].id), "i1", f"select.{result_id}",
                )
                when_true = as_type(
                    int(instruction.args[1].id), target_type,
                    f"select.{result_id}.true",
                )
                when_false = as_type(
                    int(instruction.args[2].id), target_type,
                    f"select.{result_id}.false",
                )
                if mask is None or when_true is None or when_false is None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, str(operation),
                        f"select operands cannot render as {target_type}",
                    ))
                    continue
                register = f"%select.{result_id}"
                lines.append(
                    f"  {register} = select i1 {mask}, "
                    f"{target_type} {when_true}, {target_type} {when_false}"
                )
                scalars[result_id] = (register, target_type)
                continue

            # Ingested scalar SSA keeps graph-native spellings
            # (``maximum``/``minimum``); the scalar lookup reads them through
            # the one table every SSA reader shares, as
            # ``ssa_reference_evaluator._operation_name`` does.
            operation = TENSOR_OPERATION_SCALAR_SPELLING.get(
                str(operation).casefold(), operation,
            )
            template = scalar_likeness(
                str(operation),
                precision_section=bool(
                    instruction.attributes.get("precision_section")
                ),
                max_rule=max_step_rule(instruction),
            )
            if template is not None:
                # The declared result type is the authority on the evaluation
                # domain. Widening an integer result to double and storing it
                # back into the narrower declared slot is a real type/rank
                # defect, not a harmless promotion, so the integer column is
                # used whenever the result is an integer. Comparisons produce
                # i1 and follow their operands instead.
                declared = (
                    _value_llvm_type(instruction.res)
                    if instruction.res is not None else "double"
                )
                operand_types = [
                    (scalars.get(int(argument.id)) or (None, "double"))[1]
                    for argument in instruction.args
                ]
                if declared in {"i32", "i64"}:
                    domain = declared
                elif (
                    declared == "i1"
                    and operand_types
                    and all(
                        kind in {"i1", "i32", "i64"} for kind in operand_types
                    )
                ):
                    domain = "i64" if "i64" in operand_types else (
                        "i32" if "i32" in operand_types else "i1"
                    )
                else:
                    domain = "double"
                # Program: ``round(x)``, ``math.floor(x)``, ``math.ceil(x)``
                # of a float, declared int (c920, c921).  Wrong record: the
                # declared i64 became the compute type, so the double operand
                # was truncated by ``fptosi`` first and the rounding op on
                # the int was ``add x, 0``: round(2.7) gave 2, round(-1.5)
                # -1, math.floor(-1.5) -1.  Rule: an integer-valued rounding
                # of a double rounds in the double column
                # (``llvm.roundeven/floor/ceil/trunc``, exact IEEE ops) and
                # only its integral result converts to the declared int.
                rounds_double = (
                    domain in {"i32", "i64"}
                    and str(operation).casefold()
                    in {"floor", "ceil", "round", "trunc"}
                    and "double" in operand_types
                )
                operand_domain = "double" if rounds_double else domain

                operands = []
                trouble = None
                for position, argument in enumerate(instruction.args):
                    rendering = as_type(
                        int(argument.id), operand_domain,
                        f"{result_id}.{position}",
                    )
                    if rendering is None:
                        trouble = (
                            f"scalar operand %t{int(argument.id)} unavailable"
                        )
                        break
                    operands.append(rendering)
                if trouble is not None:
                    shortfalls.append(LLVMEmissionShortfall(
                        function_name, str(operation), trouble,
                    ))
                    continue
                register = f"%scalar.{result_id}"
                integer = (
                    None if domain == "double" or rounds_double
                    else integer_scalar_lines(
                        str(operation), domain, operands, register,
                        checked=python_int_operation(instruction),
                        proven=not python_int_overflow_checked(instruction),
                        saturating=(instruction.attributes or {}).get("binding")
                        == "loop_induction_step",
                    )
                )
                if integer is not None:
                    integer_lines, produced = integer
                    lines.extend(f"  {line}" for line in integer_lines)
                    scalars[result_id] = (register, produced)
                    continue
                if domain == "double" and python_int_true_division(instruction):
                    integers = [
                        as_type(int(argument.id), "i64", f"{result_id}.int.{position}")
                        for position, argument in enumerate(instruction.args)
                    ]
                    if any(value is None for value in integers):
                        shortfalls.append(LLVMEmissionShortfall(
                            function_name, str(operation),
                            "int / int operand has no i64 rendering",
                        ))
                        continue
                    lines.extend(
                        f"  {line}" for line in
                        python_int_true_division_lines(integers, operands, register)
                    )
                # What the TEMPLATE yields, which is not always the declared
                # type. `Lt` renders as `fcmp`, and fcmp yields i1 no matter
                # what the value was declared as. Recording "double" below
                # made the register disagree with its own type, and the first
                # consumer of it emitted `fcmp one double` against an i1 --
                # rejected by the verifier. Nothing consumed a comparison in
                # this path until Piecewise did, so it sat unnoticed.
                if is_predicate_operation(operation):
                    for rendered in template.format(
                        *operands, out=register
                    ).splitlines():
                        lines.append(f"  {rendered}")
                    scalars[result_id] = (register, "i1")
                    continue
                if domain != "double":
                    # No exact integer spelling. Evaluate in the double column
                    # and convert back, so the value still reaches its declared
                    # slot with the declared type rather than a wider one.
                    operands = []
                    for position, argument in enumerate(instruction.args):
                        rendering = as_type(
                            int(argument.id), "double",
                            f"{result_id}.wide.{position}",
                        )
                        if rendering is None:
                            trouble = (
                                f"scalar operand %t{int(argument.id)} unavailable"
                            )
                            break
                        operands.append(rendering)
                    if trouble is not None:
                        shortfalls.append(LLVMEmissionShortfall(
                            function_name, str(operation), trouble,
                        ))
                        continue
                    wide = f"%scalar.wide.{result_id}"
                    for line in template.format(*operands, out=wide).splitlines():
                        lines.append(f"  {line}")
                    lines.append(
                        f"  {register} = fptosi double {wide} to {domain}"
                    )
                    scalars[result_id] = (register, domain)
                    continue
                for line in template.format(
                    *operands, out=register
                ).splitlines():
                    lines.append(f"  {line}")
                scalars[result_id] = (register, "double")
                continue

            shortfalls.append(LLVMEmissionShortfall(
                function_name, str(operation),
                "operation has no likeness-table entry",
            ))
    span.close()

    # Authored kernels can call other authored helpers as well as external
    # math/intrinsic symbols.  Carry their definition closure and exact
    # canonical declarations into this otherwise standalone module.
    from .tensor_kernel_lanes import eigen_object, lane_declaration
    definitions = dict(bounded_definitions)
    external_declarations: dict[str, str] = {}
    lane_objects: list[tuple[str, str]] = []
    for symbol in kernels_used:
        lane = lane_declaration(symbol)
        if lane is not None:
            # The active work contract's tensor-kernel lane defines this
            # symbol outside the module; its object is linked in.
            external_declarations[symbol] = lane
            lane_objects.append(eigen_object())
        else:
            definitions[symbol] = _PRNG_KERNELS.get(symbol) or extract_llvm_function(symbol)
    unresolved_symbols: set[str] = set()
    while True:
        dependency_text = "\n".join((*definitions.values(), *lines))
        referenced = set(_re.findall(
            r"@([A-Za-z_$.-][\w$.-]*)\s*\(", dependency_text,
        ))
        pending = referenced - set(definitions) - set(external_declarations)
        pending.discard("turing_stream_publish_double")
        pending -= unresolved_symbols
        if not pending:
            break
        for symbol in sorted(pending):
            if symbol in _LLVM_INTRINSIC_DECLARATIONS:
                external_declarations[symbol] = _target_declaration(
                    module, symbol, _LLVM_INTRINSIC_DECLARATIONS[symbol])
                continue
            lane = lane_declaration(symbol)
            if lane is not None:
                external_declarations[symbol] = lane
                lane_objects.append(eigen_object())
                continue
            try:
                definitions[symbol] = _PRNG_KERNELS.get(symbol) or extract_llvm_function(symbol)
                continue
            except KeyError:
                pass
            try:
                external_declarations[symbol] = _target_declaration(
                    module, symbol, extract_llvm_declaration(symbol))
            except KeyError:
                unresolved_symbols.add(symbol)
                shortfalls.append(LLVMEmissionShortfall(
                    function_name, symbol,
                    "referenced LLVM symbol has no authored definition or declaration",
                ))

    kernel_texts = "\n\n".join(
        definitions[symbol] for symbol in sorted(definitions)
    )
    declarations = [
        external_declarations[symbol]
        for symbol in sorted(external_declarations)
    ]
    if publishes_text:
        # Resolved by linking turing_stream_buffer.c -- the shell-class sink.
        declarations.append(
            "declare void @turing_stream_publish_double(i32, double, i32)"
        )
    llvm_ir = "\n".join((
        f'source_filename = "turing.ssa-llvm.{name}"',
        *_module_target_lines(module),
        *globals_out,
        *declarations,
        "",
        kernel_texts,
        "",
        f"define void @{name}(ptr %buffers, ptr %extents) {{",
        "entry:",
        *lines,
        "  ret void",
        "}",
        "",
    ))
    recorder.unit(UnitKind.RETURN, "  ret void")
    recorder.unit(UnitKind.RETURN, "}")
    # Kernel / library text pulled in by symbol: one KERNEL_TEXT unit each,
    # from its origin row (the authored library, the intrinsic table, the
    # bounded constant's helper, the stream sink's declaration), the call
    # instructions that name it and every unit whose text calls it.
    pulled_texts = {
        **external_declarations, **definitions,
        **(
            {"turing_stream_publish_double": declarations[-1]}
            if publishes_text else {}
        ),
    }
    pulled_origins: dict[str, _Any] = {}
    if emission is not None:
        for symbol, text in pulled_texts.items():
            origin = (
                (__name__, "_LLVM_INTRINSIC_DECLARATIONS")
                if symbol in external_declarations
                and symbol in _LLVM_INTRINSIC_DECLARATIONS
                else (f"{__package__}.bounded_constants", "materialize_pi")
                if symbol in bounded_definitions
                else (__name__, "turing_stream_publish_double")
                if symbol == "turing_stream_publish_double"
                else (f"{__package__}.ssa_features", "PRNG_KERNELS")
                if symbol in _PRNG_KERNELS
                else (extract_llvm_function.__module__, "LLVM_SSA_MODULE")
            )
            pulled_origins[symbol] = kernel_source_cell(
                emission, symbol, text, origin=origin, stage=EMISSION_LLVM,
            )
    recorder.kernel_texts(
        pulled_texts, origins=pulled_origins,
        demands=call_demands(emission, (function,), pulled_texts),
    )
    finished = recorder.finish("\n".join((
        header, "entry:", *lines, "  ret void", "}",
        *globals_out,
        *(pulled_texts[symbol] for symbol in sorted(pulled_texts)),
    )))
    module_text = post_artifact_part(
        emission, name, Backend.LLVM_SCALAR, ArtifactPart.MODULE_TEXT,
        data=llvm_ir, sources=(finished,), reason=FUNCTION_TEXT_PENDING,
        stage=EMISSION_LLVM, module=module, what="emit_ssa_function_to_llvm",
    )
    buffer_order_cell = None if emission is None else post_artifact_part(
        emission, name, Backend.LLVM_SCALAR, ArtifactPart.BUFFER_ORDER,
        data=repr((tuple(buffer_ids), tuple(extent_order))),
        location=tuple(buffer_ids),
        sources=tuple(
            value_cell(emission, function, value_id) for value_id in buffer_ids
        ),
        reason=VALUE_WITHOUT_IDENTITY_CELL, stage=EMISSION_LLVM,
    )
    publications = function_output_publications(function)
    from .shell_external_references import llvm_entropy_plan

    return LLVMFunctionArtifact(
        name=name,
        llvm_ir=llvm_ir,
        entropy_plan=(llvm_entropy_plan(module.metadata.get("shell_io", {}))
                      if _PRNG_SEED in external_declarations else None),
        linked_objects=tuple(dict.fromkeys(lane_objects)),
        buffer_order=tuple(buffer_ids),
        buffer_shapes=tuple(value_shapes.get(value_id, ()) for value_id in buffer_ids),
        extent_order=tuple(extent_order),
        shortfalls=tuple(shortfalls),
        buffer_dtypes=tuple(
            value_llvm_types.get(value_id, "double") for value_id in buffer_ids
        ),
        build_target=artifact_build_target,
        needs_text_sink=publishes_text,
        needs_prng_runtime=_PRNG_SEED in external_declarations,
        needs_validation_runtime="turing_validation_error" in external_declarations,
        output_publications=publications,
        output_surfaces=publication_surface_plan(publications, target="llvm"),
        watched=tuple(
            int(item) for item in watch if int(item) in set(buffer_ids)
        ),
        # This is the single-block path, whose buffer set is already every
        # value the function has. A watch for anything else is reported
        # rather than dropped: a request that quietly disappears reads as
        # "nothing to see here", which is exactly the false reassurance the
        # watch mechanism exists to prevent.
        watch_shortfalls=tuple(
            (
                int(item),
                "single-block emission publishes its own value set; this id "
                "is not among them",
            )
            for item in watch if int(item) not in set(buffer_ids)
        ),
        emission=(
            None if emission is None
            else ArtifactEmission(
                emission, Backend.LLVM_SCALAR, module_text, buffer_order_cell,
                root=function, function_cell=finished,
            )
        ),
    )


#: Characters of part-object names a link command carries directly; a longer
#: list goes through a response file.
_LINKED_PART_COMMAND_CHARACTERS = 16000


def _emit_bounded_llvm_parts(
    module: _IRModule, function: _Any, name: str, *, text_sink: bool,
    pi_solver: str | None, pi_epsilon: float | None,
    value_shapes: _Mapping[int, tuple], value_llvm_types: _Mapping[int, str],
    returned_ids: _Any, artifact_build_target: _Any, shortfalls: list,
) -> "LLVMFunctionArtifact | None":
    """Emit a long straight-line function as bounded parts, or ``None``.

    Program: the pose fountain law traced by ``SSATensorProgram`` -- one
    function, one block, 85,506 kernel calls.  Wrong record: the whole block
    was written as one LLVM function.  The backend compiler inlines every
    small kernel into it and its loop passes then pay for the whole function
    once per loop: 12.3 s for the first 2,000 calls, 29.6 s for 4,000,
    122.7 s for 8,000, an hour and more for the law.  The planner's region
    bound never saw this program (a traced function is not planned).  Rule:
    the single-function lane applies that same bound
    (``WorkContract.graph_region_node_limit``) itself.  ``bounded_parts``
    cuts the block; each part is emitted by this same lane as its own module
    over ONE shared buffer table, so every value has one slot whichever part
    reads it and a cut carries no register; the entry calls the parts in
    order.  The parts are separate translation units (``linked_llvm``), so
    the backend compiler optimizes and vectorizes each at full strength and
    never sees them as one function.
    """

    from .ssa_bounded_parts import bounded_parts
    from .work_contract import active_contract

    parts = bounded_parts(
        function, active_contract().graph_region_node_limit,
        part_name=lambda index: f"{name}__part_{index}",
    )
    if not parts or any(
        _value_llvm_type(value) in _NARROW_FLOAT_LLVM_TYPES
        for part in parts for value in part.function.args
    ):
        # A narrow-float boundary value would be a narrow-float formal, which
        # this lane does not take (the module emitter owns that ABI).
        return None
    shared = {
        "buffer_ids": [], "buffer_index": {},
        "extent_order": [], "extent_slots": {},
        "buffer_aliases": {}, "returned_ids": set(map(int, returned_ids)),
    }
    # The program's own formals keep the first slots, in their order, as in
    # the undivided function, whether or not any part reads them.
    for argument in function.args:
        shared["buffer_index"][int(argument.id)] = len(shared["buffer_ids"])
        shared["buffer_ids"].append(int(argument.id))
    emitted: list[LLVMFunctionArtifact] = []
    for part in parts:
        part_name = str(part.function.name)
        if part_name in module.functions:
            raise ValueError(f"bounded part name is already a function: {part_name}")
        module.functions[part_name] = part.function
        try:
            emitted.append(emit_ssa_function_to_llvm(
                module, part_name, text_sink=text_sink, pi_solver=pi_solver,
                pi_epsilon=pi_epsilon, _bounded_part=shared,
            ))
        finally:
            del module.functions[part_name]
    buffer_ids = tuple(shared["buffer_ids"])
    llvm_ir = "\n".join((
        f'source_filename = "turing.ssa-llvm.{name}"',
        *_module_target_lines(module),
        *(f"declare void @{part.name}(ptr, ptr)" for part in emitted),
        "",
        f"define void @{name}(ptr %buffers, ptr %extents) {{",
        "entry:",
        *(
            f"  call void @{part.name}(ptr %buffers, ptr %extents)"
            for part in emitted
        ),
        "  ret void",
        "}",
        "",
    ))
    publications = function_output_publications(function)
    return LLVMFunctionArtifact(
        name=name,
        llvm_ir=llvm_ir,
        linked_llvm=tuple((part.name, part.llvm_ir) for part in emitted),
        linked_objects=tuple(dict.fromkeys(
            linked for part in emitted for linked in part.linked_objects
        )),
        buffer_order=buffer_ids,
        buffer_shapes=tuple(value_shapes.get(value_id, ()) for value_id in buffer_ids),
        extent_order=tuple(shared["extent_order"]),
        shortfalls=tuple((
            *shortfalls, *(item for part in emitted for item in part.shortfalls),
        )),
        buffer_dtypes=tuple(
            value_llvm_types.get(value_id, "double") for value_id in buffer_ids
        ),
        build_target=artifact_build_target,
        needs_text_sink=any(part.needs_text_sink for part in emitted),
        needs_prng_runtime=any(part.needs_prng_runtime for part in emitted),
        entropy_plan=next((part.entropy_plan for part in emitted if part.entropy_plan), None),
        external_reference_thunks=tuple(
            thunk for part in emitted for thunk in part.external_reference_thunks
        ),
        needs_validation_runtime=any(
            part.needs_validation_runtime for part in emitted
        ),
        output_publications=publications,
        output_surfaces=publication_surface_plan(publications, target="llvm"),
    )


def _compile_linked_llvm(
    artifact: "LLVMFunctionArtifact", build_dir: _Path, command: list,
    source: _Path, library: _Path, object_extension: str,
) -> tuple[tuple[str, str], ...]:
    """Compile each of the artifact's linked LLVM modules to its own object.

    Every module is one translation unit, compiled with exactly the flags the
    artifact's own module is compiled with (the ``command`` built for it),
    several at a time.  Returns ``(object path, sha256)`` rows, in order.
    """

    import hashlib
    import os as _os
    from concurrent.futures import ThreadPoolExecutor

    link_only = {str(source), str(library)}
    flags = [
        "-c" if item == "-shared" else item
        for item in command
        if item not in link_only and item != "-o"
        and not str(item).endswith((".def", ".c", ".o", ".obj"))
    ]
    jobs = []
    for symbol, llvm_ir in artifact.linked_llvm:
        part_source = build_dir / f"{symbol}.ll"
        part_source.write_text(llvm_ir, encoding="utf-8")
        part_object = build_dir / f"{symbol}{object_extension}"
        jobs.append((part_source, part_object, [
            *flags, "-o", str(part_object), str(part_source),
        ]))

    def build(job):
        _part_source, part_object, part_command = job
        completed = None
        for _attempt in range(2):
            completed = _subprocess.run(
                part_command, capture_output=True, text=True, check=False,
            )
            if completed.returncode == 0 and part_object.is_file():
                return None
            if "sub-compilation" not in (completed.stderr or ""):
                break
        return (
            f"LLVM compile of linked module {part_object.stem} failed "
            f"({completed.returncode}):\n" + (completed.stderr or "")[-2000:]
        )

    workers = max(1, min(len(jobs), _os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = [failure for failure in pool.map(build, jobs) if failure]
    if failures:
        raise RuntimeError(failures[0])
    rows = []
    for _part_source, part_object, _part_command in jobs:
        with part_object.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append((str(part_object), digest))
    return tuple(rows)


def compile_artifact(
    artifact: LLVMFunctionArtifact, *, directory: _Path | None = None,
    optimization: str = "O3",
    _object_only: bool = False,
) -> LLVMFunctionArtifact:
    """Build the emitted module with the LLVM compiler, ahead of time."""

    if not artifact.complete:
        raise ValueError(
            "artifact has shortfalls: "
            + "; ".join(
                f"{s.function}: {s.operation}: {s.reason}"
                for s in artifact.shortfalls[:5]
            )
        )
    build_dir = _Path(directory) if directory is not None else _Path(
        _tempfile.mkdtemp(prefix=f"ssa_llvm_{artifact.name}_")
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    if artifact.linked_llvm:
        # The link of a divided product runs in its build directory.
        build_dir = build_dir.resolve()
    source = build_dir / f"{artifact.name}.ll"
    source.write_text(artifact.llvm_ir, encoding="utf-8")
    target = artifact.build_target
    object_extension = (
        ".o"
        if target is not None and target.object_formats & {
            "macho-object", "elf-object",
        }
        else ".obj"
    )
    if target is not None and target.operating_system == "ios" and not _object_only:
        raise ValueError(
            "ios-arm64 LLVM emission produces a Mach-O object here; final "
            "linking and signing require the iPhoneOS SDK on an Xcode host"
        )
    library = build_dir / f"{artifact.name}{object_extension if _object_only else '.dll'}"
    # Same LLVM toolchain resolution the C backend uses: the ziglang package
    # bundles clang, invoked through the interpreter, no PATH assumptions.
    import importlib.util as _importlib_util
    import sys as _sys
    optimization = str(optimization)
    if optimization not in {"O0", "O1", "O2", "O3", "Os", "Oz"}:
        raise ValueError(f"unsupported LLVM optimization level {optimization!r}")
    optimization_flag = f"-{optimization}"
    ziglang_spec = _importlib_util.find_spec("ziglang")
    zig_binary = None
    if ziglang_spec is not None and ziglang_spec.submodule_search_locations:
        package_root = _Path(next(iter(
            ziglang_spec.submodule_search_locations
        )))
        candidate = package_root / (
            "zig.exe" if _sys.platform == "win32" else "zig"
        )
        if candidate.is_file():
            zig_binary = candidate
    command = (
        [str(zig_binary)]
        if zig_binary is not None
        else [_sys.executable, "-m", "ziglang"]
    ) + [
        "cc", "-c" if _object_only else "-shared", optimization_flag,
        "-o", str(library), str(source),
    ]
    if target is not None and (
        target.toolchain_target is not None or target.llvm_triple is not None
    ):
        command[command.index("cc") + 1:command.index("cc") + 1] = [
            "-target", target.toolchain_target or target.llvm_triple,
        ]
    if not _object_only and _sys.platform == "win32":
        # The validation runtime deliberately exports its inspection API with
        # __declspec(dllexport).  MinGW then stops auto-exporting the LLVM
        # module's plain IR definitions, which left the descriptor-named row
        # entry absent from otherwise valid Windows products.  A module-
        # definition file makes the artifact's canonical entry identity an
        # explicit input to the same link, independent of auto-export policy.
        export_definition = build_dir / f"{artifact.name}.def"
        exports = [artifact.name, artifact.release_entry_name]
        if artifact.external_slots:
            exports.extend((f"{artifact.name}__bind_external",
                            f"{artifact.name}__external_fault_take"))
        export_definition.write_text(
            "EXPORTS\n" + "".join(
                f"    {symbol}\n" for symbol in exports
                if symbol is not None
            ), encoding="utf-8",
        )
        command.append(str(export_definition))
    if _fma_contract_enabled():
        # The module names no target, so contraction permission alone reaches
        # no FMA unit; name the host. Same switch as the `contract` flag.
        command.insert(command.index(optimization_flag) + 1, "-march=native")
    from .work_contract import active_contract as _active_work_contract

    import platform as _platform
    host_os = (
        "windows" if _sys.platform == "win32"
        else "macos" if _sys.platform == "darwin"
        else "linux" if _sys.platform.startswith("linux")
        else _sys.platform
    )
    host_architecture = {
        "amd64": "amd64", "x86_64": "amd64",
        "arm64": "arm64", "aarch64": "arm64",
    }.get(_platform.machine().casefold(), _platform.machine().casefold())
    cross_target = target is not None and (
        target.operating_system.casefold() != host_os
        or target.architecture.casefold() != host_architecture
    )
    for extra_flag in _active_work_contract().compiler_flags:
        if cross_target and str(extra_flag) == "-march=native":
            # ``native`` names the build host, which is not the selected
            # platform during a cross build.  The registered target triple is
            # authoritative and its toolchain chooses that architecture's
            # baseline CPU.  Other explicit -march/-mcpu values are refused
            # below rather than silently rewritten.
            continue
        if cross_target and str(extra_flag).startswith(("-march=", "-mcpu=")):
            raise ValueError(
                f"compiler flag {extra_flag!r} conflicts with explicit "
                f"build target {target.identity!r}"
            )
        command.insert(command.index(optimization_flag) + 1, str(extra_flag))
    link_directory = None
    if artifact.linked_llvm:
        # Each linked module is its own translation unit, compiled with this
        # module's own flags, then linked with it.
        part_objects = _compile_linked_llvm(
            artifact, build_dir, command, source, library, object_extension,
        )
        if _object_only:
            # An object-only product does not link: its parts' objects travel
            # with it, as a tile's objects do.
            artifact.linked_objects = tuple(dict.fromkeys((
                *artifact.linked_objects, *part_objects,
            )))
        else:
            # Named relative to the build directory, and through a response
            # file once the list is long: a Windows command line holds about
            # 32,000 characters and a large program has thousands of parts.
            link_directory = build_dir
            names = [_Path(path).name for path, _digest in part_objects]
            if sum(len(item) + 1 for item in names) > _LINKED_PART_COMMAND_CHARACTERS:
                response = build_dir / f"{artifact.name}.parts.rsp"
                response.write_text(
                    "\n".join(f'"{item}"' for item in names) + "\n",
                    encoding="utf-8",
                )
                command.append(f"@{response.name}")
            else:
                command.extend(names)
    if not _object_only:
        import hashlib
        for object_path, digest in artifact.linked_objects:
            path = _Path(object_path)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"native tile object digest changed: {path}")
            command.append(str(path))
    if not _object_only and (artifact.external_reference_thunks or artifact.needs_prng_runtime):
        from .shell_external_references import emit_native_external_reference_adapter

        if artifact.needs_prng_runtime and not artifact.entropy_plan:
            raise ValueError("LLVM OS entropy requires the native-process shell broker")
        adapter = build_dir / f"{artifact.name}.external_references.c"
        adapter.write_text(emit_native_external_reference_adapter(
            artifact.external_reference_thunks, entropy_plan=artifact.entropy_plan,
        ), encoding="utf-8")
        command.extend(("-I", str(_Path(__file__).parent / "runtime"), str(adapter)))
    if not _object_only and artifact.needs_prng_runtime:
        command.append(str(_Path(__file__).parent / "runtime" / "prng_seed.c"))
    if artifact.needs_text_sink and not _object_only:
        command.append(str(
            _Path(__file__).resolve().parents[1]
            / "common" / "tensors" / "accelerator_backends" / "c_backend"
            / "turing_stream_buffer.c"
        ))
    if not _object_only and (artifact.needs_validation_runtime or "@turing_validation_error(" in artifact.llvm_ir):
        command.append(str(
            _Path(__file__).resolve().parents[1]
            / "common" / "tensors" / "accelerator_backends" / "c_backend"
            / "turing_validation_runtime.c"
        ))
    # zig's bundled runtimes (compiler_rt, mingw CRT) build on demand into a
    # shared cache, and back-to-back invocations occasionally lose that race
    # ("sub-compilation of ... failed"). The failure is in the toolchain's
    # own bookkeeping, not in the module being compiled, so one retry is
    # honest; a second failure is reported as real. The C lane carries the
    # same policy.
    completed = None
    for _attempt in range(2):
        completed = _subprocess.run(
            command, capture_output=True, text=True, check=False,
            cwd=None if link_directory is None else str(link_directory),
        )
        if completed.returncode == 0 and library.is_file():
            if _object_only:
                artifact.object_path = library
            else:
                artifact.library_path = library
            if artifact.emission is not None:
                artifact.emission.build(
                    artifact.name, source_text=artifact.llvm_ir,
                    source_path=source, command=command,
                    library_path=library,
                )
            return artifact
        if "sub-compilation" not in (completed.stderr or ""):
            break
    raise RuntimeError(
        f"LLVM compile failed ({completed.returncode}):\n"
        + completed.stderr[-2000:]
    )


def compile_object_artifact(artifact: LLVMFunctionArtifact, *, directory: _Path,
                            optimization: str = "O2") -> _Path:
    """Compile one tile with the existing target lane, without linking callees."""
    compile_artifact(artifact, directory=directory, optimization=optimization, _object_only=True)
    return artifact.object_path
