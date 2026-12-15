"""Execute repository SSA directly, as a reference.

Every backend claims to preserve the meaning of the SSA it renders. Nothing
in this tree could check that claim, so a wrong number left two candidate
owners -- the lowering that produced the SSA, or the emission that rendered
it -- and no way to tell them apart without reading both. That routing
question has been the expensive one in every hard defect here.

This evaluator answers it. It runs the SSA itself, on the same inputs the
ABI binder hands a compiled artifact, so:

* if it reproduces the **artifact's** numbers, the SSA already says what the
  artifact does, and the defect is upstream in lowering/planning;
* if it reproduces the **authored oracle's** numbers, the SSA is right and
  emission changed the meaning.

Deliberately naive. It is a reference, so it favours the obvious reading of
every instruction over any cleverness: no fixed points, no caching, no
reordering, no vectorisation. If this and a backend disagree, the backend
is the thing that needs explaining.

Unsupported instructions raise rather than guessing. A reference that
silently invents a value for an op it does not know is worse than no
reference at all -- that failure mode has already cost this tree a day.

CALIBRATED, and what it now routes
----------------------------------
Verified in ``tests/test_ssa_reference_evaluator.py``:

* on a pure single-block function it reproduces both the authored SymPy
  equations and the compiled LLVM artifact to 1e-9;
* on a synthetic traversal -- loop-carried phi, region call, aggregate
  projection, neighbour address by wrapping arithmetic, array store -- it
  produces the hand-computable answer;
* on the REAL fluid traversal it reproduces the authored SymPy equations
  EXACTLY (max absolute difference 0.0).

So it may now be cited for routing, and its first result is that the fluid
traversal's SSA carries the authored meaning while the compiled LLVM
artifact does not: ssa-vs-oracle is 0.0 and llvm-vs-oracle is 6.66e-03.
The defect is in EMISSION, not in lowering or planning.

The bug that had made this look like an evaluator failure is worth
remembering, because it was silent and it was mine: ``dt`` carries no
per-argument accounting, so a binder that matched it by dtype-and-rank
found two float64 scalar candidates, correctly refused the ambiguity --
and then let it fall through to a scratch fill that bound it to 0.0. Every
other value stayed plausible while every timestep did nothing, which is
indistinguishable from a compiler that drops its flux terms. It is now
identified the way the compiled runtime binder identifies it, through the
callee formal it feeds, by name.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _field
from typing import Any, Callable, Iterable, Mapping

import numpy as np


def _settled_dtype(dtype, value_id, record):
    """Return a dtype the pipeline settled, or refuse by name."""

    if dtype is None or str(dtype) == "":
        raise ValueError(
            f"backend: value {value_id} has no settled dtype; missing "
            f"record: {record}"
        )
    return dtype


class SSAEvaluationError(RuntimeError):
    """An instruction this evaluator cannot execute faithfully."""


@dataclass
class _Pointer:
    """An address: a container plus the index path taken into it.

    Kept explicit rather than collapsed to a Python reference, because the
    SSA distinguishes "the array" from "a place inside the array", and a
    Store must write through to storage the caller shares.
    """

    container: Any
    path: tuple[Any, ...] = ()

    def read(self) -> Any:
        target = self.container
        if not self.path:
            return target[0] if isinstance(target, list) else target
        if isinstance(target, list):          # aggregate (call result)
            return target[int(self.path[0])]
        array = np.asarray(target)
        return array[self._index(array)]

    def write(self, value: Any) -> None:
        target = self.container
        if isinstance(target, list):
            target[int(self.path[0]) if self.path else 0] = value
            return
        array = np.asarray(target)
        array[self._index(array)] = value

    def _index(self, array: np.ndarray) -> Any:
        path = tuple(int(item) for item in self.path)
        if array.ndim == 0:
            return ()
        if len(path) == 1 and array.ndim > 1:
            # A flat offset into a multidimensional arena.
            return np.unravel_index(path[0], array.shape)
        return path[: array.ndim]


@dataclass
class EvaluationResult:
    returned: tuple[Any, ...]
    values: dict[int, Any] = _field(default_factory=dict)
    steps: int = 0


# The opcode VOCABULARY is not restated here. `ssa_llvm_backend` already
# owns the scalar likeness table -- SSA opcode -> target template -- and a
# second, hand-written list of "ops the evaluator knows" would be exactly
# the drift-prone duplicate this tree keeps paying for. The tables below
# supply only SEMANTICS, keyed to that vocabulary, and `_audit_vocabulary`
# refuses to let the two disagree.
from .hierarchical_plan import (  # noqa: E402
    TENSOR_OPERATION_SCALAR_SPELLING,
)
from .ssa_llvm_backend import _BINARY as _LIKENESS_BINARY  # noqa: E402
from .ssa_llvm_backend import _UNARY as _LIKENESS_UNARY  # noqa: E402
from .ssa_llvm_backend import python_int_operation  # noqa: E402
from ..transmogrifier.ssa import Function, Instr, SSAValue  # noqa: E402

_BINARY = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b,
    "Max": lambda a, b: np.maximum(a, b),
    "Min": lambda a, b: np.minimum(a, b),
    "Lt": lambda a, b: a < b,
    "Le": lambda a, b: a <= b,
    "Gt": lambda a, b: a > b,
    "Ge": lambda a, b: a >= b,
    "ULt": lambda a, b: np.uint64(a) < np.uint64(b),
    "ULe": lambda a, b: np.uint64(a) <= np.uint64(b),
    "Eq": lambda a, b: a == b,
    "Ne": lambda a, b: a != b,
    "And": lambda a, b: np.logical_and(a, b),
    "Or": lambda a, b: np.logical_or(a, b),
    "Xor": lambda a, b: np.logical_xor(a, b),
    "LAnd": lambda a, b: np.logical_and(a, b),
    "LOr": lambda a, b: np.logical_or(a, b),
    "BitAnd": lambda a, b: np.bitwise_and(np.int64(a), np.int64(b)),
    "BitOr": lambda a, b: np.bitwise_or(np.int64(a), np.int64(b)),
    "BitXor": lambda a, b: np.bitwise_xor(np.int64(a), np.int64(b)),
    "Shl": lambda a, b: np.left_shift(np.int64(a), np.int64(b)),
    "Shr": lambda a, b: np.right_shift(np.int64(a), np.int64(b)),
    # Floored, matching the likeness table's explicit note that Python's %
    # is floored for floats too and that a bare frem is C sign semantics.
    "Mod": lambda a, b: np.mod(a, b),
    "FloorDiv": lambda a, b: np.floor(np.divide(a, b)),
    "Pow": lambda a, b: np.power(a, b),
    "Copysign": lambda a, b: np.copysign(a, b),
}

_UNARY = {
    "Neg": lambda a: -a,
    "Abs": np.abs,
    "Sqrt": np.sqrt,
    "Exp": np.exp,
    "Log": np.log,
    "Sin": np.sin,
    "Cos": np.cos,
    "Floor": np.floor,
    "Ceil": np.ceil,
    "Trunc": np.trunc,
    "Round": np.round,
    "Not": np.logical_not,
    "LNot": np.logical_not,
    "Invert": lambda a: np.bitwise_not(np.int64(a)),
    "SIToFP": lambda a: np.float64(a),
    "SiToFp": lambda a: np.float64(a),
    "UiToFp": lambda a: np.float64(a),
    "FPToSI": lambda a: np.int32(a),
    "FpToSi": lambda a: np.int32(a),
    "FpToUi": lambda a: np.uint32(a),
    "SExt": lambda a: np.int64(a),
    "ZExt": lambda a: np.uint64(a),
}


def _audit_vocabulary() -> tuple[frozenset[str], frozenset[str]]:
    """Compare these semantics against the authoritative likeness table.

    Returns ``(invented, unimplemented)``. ``invented`` must always be
    empty: an opcode this evaluator claims to know but the compiler's own
    table does not is a vocabulary this file made up, and it would silently
    diverge from every backend. ``unimplemented`` is allowed and is simply
    the honest edge of the reference -- those opcodes raise when reached.
    """
    ours = set(_BINARY) | set(_UNARY)
    theirs = set(_LIKENESS_BINARY) | set(_LIKENESS_UNARY)
    return frozenset(ours - theirs), frozenset(theirs - ours)


_INVENTED, _UNIMPLEMENTED = _audit_vocabulary()
if _INVENTED:
    raise ImportError(
        "ssa_reference_evaluator defines semantics for opcodes absent from "
        f"the compiler's own likeness table: {sorted(_INVENTED)}. The table "
        "in ssa_llvm_backend owns the vocabulary; this file may only supply "
        "meanings for what it already lists."
    )


# -- lifted machine code ---------------------------------------------------
#
# A function that declares ``machine_state_model`` was lifted from machine
# code (machine_code_lifting).  Its integer values are fixed-width bit
# patterns read from each value's ``intN`` dtype, which is how the C and
# Fortran backends already render these spellings on integers: ``And`` is a
# bitwise AND modulo 2**N, ``Trunc`` keeps the low bits of the result width,
# ``Shr`` is the logical shift the lifter emits for SHR (``AShr`` is SAR).
# The Python frontend's meanings above (logical ``And``, float ``Trunc``) do
# not apply to such a function, and its machine names are the IR registry's
# own handlers, audited below.
#
# Its ``memory`` value is the machine semantics' own ``PagedByteMemory``
# (``map_elf_image`` builds one from a loaded image).  A ``Load``/``Store``
# that names a ``machine_state`` reads or writes ``width`` bits little-endian
# at its pointer; each ``Store`` yields a new memory value, as the SSA
# threads it.  An unmapped address is refused by name.
#
# A lifted ``Call`` carries the caller's complete register state
# (``state_layout``).  It runs the module function whose
# ``machine_entry_address`` is the target: the return address is pushed,
# the callee's formals are bound by name from that state, and its ``Ret``
# yields RAX and the memory.  Every other caller-saved register the
# convention lets the callee change is clobbered: using one raises.  A jump
# out of the function (``transfer_state_layout``) enters the destination
# with the complete state, flags included, and its return is the jumper's.
_MACHINE_INTEGER_OPERATIONS = frozenset({
    "Const", "Cast", "Trunc", "ZExt", "SExt",
    "Add", "Sub", "Mul", "And", "Or", "Xor", "Shl", "Shr", "AShr",
    "Eq", "Ne", "ULt", "ULe", "LNot", "LAnd", "LOr", "Select",
    "SMulLow", "SMulHigh", "SMulOverflow", "UMulLow", "UMulHigh",
})
_MACHINE_MEMORY_OPERATIONS = frozenset({"Load", "Store"})
_MACHINE_CALL_OPERATIONS = frozenset({"Call"})
_MACHINE_MEMORY_STATES = frozenset({"memory", "stack-push", "stack-pop"})


def _audit_machine_vocabulary() -> None:
    from ..transmogrifier.ssa_registry import Handler

    unknown = (
        _MACHINE_INTEGER_OPERATIONS | _MACHINE_MEMORY_OPERATIONS
        | _MACHINE_CALL_OPERATIONS
    ) - {item.value for item in Handler}
    if unknown:
        raise ImportError(
            "ssa_reference_evaluator gives machine semantics to names the IR "
            f"registry does not define: {sorted(unknown)}"
        )


_audit_machine_vocabulary()


def _machine_width(dtype: Any) -> int | None:
    text = str(dtype)
    if text == "bool":
        return None
    if text.startswith("int") and text[3:].isdigit():
        return int(text[3:])
    raise SSAEvaluationError(f"no machine integer width for dtype {text!r}")


def _machine_typed(value: Any, dtype: Any) -> int | bool:
    width = _machine_width(dtype)
    if width is None:
        return bool(value)
    return int(value) & ((1 << width) - 1)


def _machine_signed(value: int, width: int) -> int:
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) & 1 else value


def _machine_integer_value(
    function: Any, instruction: Any, values: Mapping[int, Any],
) -> int | bool:
    op = str(instruction.op)
    attributes = instruction.attributes or {}
    result = instruction.res
    args = [values[int(item.id)] for item in instruction.args]
    arg_dtypes = [str(item.dtype) for item in instruction.args]
    width = _machine_width(result.dtype)
    if op == "Const":
        return _machine_typed(attributes["value"], result.dtype)
    if op in {"Cast", "Trunc"}:
        return _machine_typed(args[0], result.dtype)
    if op in {"ZExt", "SExt"}:
        source = int(attributes.get("from_width") or _machine_width(arg_dtypes[0]))
        value = int(args[0]) & ((1 << source) - 1)
        if op == "SExt":
            value = _machine_signed(value, source)
        return _machine_typed(value, result.dtype)
    if op in {"And", "Or", "Xor"} and width is None:
        left, right = bool(args[0]), bool(args[1])
        return {"And": left and right, "Or": left or right, "Xor": left != right}[op]
    if op in {"Add", "Sub", "Mul", "And", "Or", "Xor"}:
        left, right = int(args[0]), int(args[1])
        raw = {
            "Add": left + right, "Sub": left - right, "Mul": left * right,
            "And": left & right, "Or": left | right, "Xor": left ^ right,
        }[op]
        return raw & ((1 << width) - 1)
    if op in {"Shl", "Shr", "AShr"}:
        value, count = int(args[0]), int(args[1])
        mask = (1 << width) - 1
        if op == "Shl":
            return (value << count) & mask
        if op == "Shr":
            return ((value & mask) >> count) & mask
        return (_machine_signed(value, width) >> count) & mask
    if op in {"Eq", "Ne"} and all(item == "bool" for item in arg_dtypes):
        return (bool(args[0]) == bool(args[1])) is (op == "Eq")
    if op in {"Eq", "Ne", "ULt", "ULe"}:
        widths = [_machine_width(item) for item in arg_dtypes]
        if None in widths:
            raise SSAEvaluationError(
                f"{function.name}: {op} compares a bool with an integer"
            )
        mask = (1 << max(widths)) - 1
        left, right = int(args[0]) & mask, int(args[1]) & mask
        return {"Eq": left == right, "Ne": left != right,
                "ULt": left < right, "ULe": left <= right}[op]
    if op == "LNot":
        return not bool(args[0])
    if op in {"LAnd", "LOr"}:
        left, right = bool(args[0]), bool(args[1])
        return (left and right) if op == "LAnd" else (left or right)
    if op == "Select":
        return _machine_typed(args[1] if bool(args[0]) else args[2], result.dtype)
    # The fixed-width multiply halves: their ``width`` attribute is the
    # operand width, independent of the result dtype.
    bits = int(attributes["width"])
    if op.startswith("S"):
        product = _machine_signed(int(args[0]), bits) * _machine_signed(int(args[1]), bits)
    else:
        product = (int(args[0]) & ((1 << bits) - 1)) * (int(args[1]) & ((1 << bits) - 1))
    low = product & ((1 << bits) - 1)
    if op.endswith("Low"):
        return _machine_typed(low, result.dtype)
    if op.endswith("High"):
        return _machine_typed(product >> bits, result.dtype)
    return product != _machine_signed(low, bits)


def _machine_memory_value(
    function: Any, instruction: Any, values: Mapping[int, Any],
) -> Any:
    from .amd64_machine_semantics import PagedByteMemory

    op = str(instruction.op)
    attributes = instruction.attributes or {}
    memory = values[int(instruction.args[0].id)]
    if not isinstance(memory, PagedByteMemory):
        raise SSAEvaluationError(
            f"{function.name}: {op} at {attributes.get('machine_address')!r} "
            f"needs a PagedByteMemory machine memory, got {type(memory).__name__}"
        )
    width = int(attributes["width"])
    pointer = int(values[int(instruction.args[1].id)]) & ((1 << 64) - 1)
    try:
        if op == "Load":
            return _machine_typed(
                memory.read_unsigned(pointer, width), instruction.res.dtype,
            )
        stored = int(values[int(instruction.args[2].id)])
        for offset in range(width // 8):
            memory[pointer + offset]  # a store maps no new memory
        return memory.write_unsigned(pointer, width, stored)
    except KeyError as error:
        raise SSAEvaluationError(
            f"{function.name}: {op} of {width} bits at {pointer:#x} "
            f"(machine address {attributes.get('machine_address')!r}) "
            "touches unmapped memory"
        ) from error


class _MachineClobbered:
    """A caller-saved register after a call: no record gives its value."""

    __slots__ = ("register", "address")

    def __init__(self, register: str, address: Any) -> None:
        self.register = register
        self.address = address

    def _refuse(self, *_args: Any) -> Any:
        raise SSAEvaluationError(
            f"{self.register} is undefined across the call at machine "
            f"address {self.address!r}; the calling convention gives it no "
            "value"
        )

    __int__ = __index__ = __bool__ = _refuse


@dataclass(frozen=True, slots=True)
class _MachineCallState:
    rax: int
    memory: Any
    address: Any


# Incoming flags a callee may rely on by convention: DF is clear.
_MACHINE_CALL_ENTRY_FLAGS = {"__machine_df": False}
_MACHINE_FLAG_FORMALS = frozenset(
    f"__machine_{flag}" for flag in ("cf", "pf", "af", "zf", "sf", "of")
)


def _declared_formal_names(function: Any) -> dict[str, int]:
    """Formal name -> position, from whichever record the function carries.

    A callee states its own port names; which key it uses depends on how
    it was produced, so all three spellings are read here rather than one
    being assumed present.
    """
    metadata = getattr(function, "metadata", None) or {}
    declared = tuple(metadata.get("argument_names") or ())
    if declared:
        return {str(name): index for index, name in enumerate(declared)}
    formals = [int(argument.id) for argument in getattr(function, "args", ())]
    by_id: dict[int, str] = {}
    for key in ("parameter_names", "value_names"):
        for name, value_id in (metadata.get(key) or ()):
            by_id.setdefault(int(value_id), str(name))
    return {
        by_id[value_id]: position
        for position, value_id in enumerate(formals)
        if value_id in by_id
    }


def bind_program_abi_arguments(
    function: Any,
    *,
    record: Any = None,
    record_parameter: str = "state",
    named: Mapping[str, Any] | None = None,
    scratch: bool = True,
    functions: Mapping[str, Any] | None = None,
) -> tuple[dict[int, Any], tuple[int, ...]]:
    """Bind a function's formals the way the compiled ABI binder does.

    Returns ``(arguments, unbound)``. Binding is by DECLARED IDENTITY --
    ``program_abi_parameter``/``program_abi_field`` accounting, then
    ``value_names`` -- never by position, because a formal list's order is
    an emission detail and pairing by position is how this tree has
    repeatedly bound the wrong value to the right-looking slot.

    ``scratch`` fills the remaining formals with zeros. Those are cells a
    callee writes before anything reads them (a linked function's outputs
    used as in-place storage). They are reported in ``unbound`` regardless,
    so a caller can refuse rather than quietly accept a zero that was never
    meant to be read -- an unbound formal is not the same claim as a zero.
    """
    arguments: dict[int, Any] = {}
    unbound: list[int] = []
    names = {
        str(label): int(value)
        for label, value in (function.metadata.get("value_names") or ())
    }
    by_name = {value: label for label, value in names.items()}
    supplied = dict(named or {})

    for argument in function.args:
        value_id = int(argument.id)
        accounting = argument.accounting or {}
        field = accounting.get("program_abi_field")
        parameter = accounting.get("program_abi_parameter")
        if (
            record is not None
            and parameter == record_parameter
            and field
            and hasattr(record, str(field))
        ):
            held = getattr(record, str(field))
            arguments[value_id] = (
                np.asarray(held, dtype=float) if np.ndim(held) else float(held)
            )
            continue
        label = by_name.get(value_id)
        if label is not None and label in supplied:
            arguments[value_id] = supplied[label]
            continue
        unbound.append(value_id)

    # A declared scalar parameter (dt is the standing example) reaches the
    # frame through parameter_value_abi and may carry NO per-argument
    # accounting of its own. It is still identifiable without guessing:
    # the functions this one calls name their own formals, so the operand
    # feeding a callee formal called "dt" IS this function's dt.
    #
    # This is the rule the compiled runtime binder already uses -- see
    # `_named_stencil_operand` in symbolic_fluid_native_runtime, which
    # reaches for exactly this when dt has no record accounting. Matching
    # by dtype-and-rank instead was tried here and is actively dangerous:
    # two float64 scalars were both candidates, the match was correctly
    # refused as ambiguous, and dt then fell through to the scratch fill
    # and was silently bound to 0.0 -- which does not crash, it simply
    # makes every timestep do nothing while every other value stays
    # plausible.
    for parameter_name in supplied:
        if names.get(parameter_name) in arguments:
            continue
        found: int | None = None
        for block in function.blocks.values():
            for instruction in block.instrs:
                if str(instruction.op) not in {"Call", "call"}:
                    continue
                callee = functions.get(
                    str((instruction.attributes or {}).get("callee") or "")
                ) if functions else None
                if callee is None:
                    continue
                formal_names = _declared_formal_names(callee)
                position = formal_names.get(str(parameter_name))
                if position is None or position >= len(instruction.args):
                    continue
                candidate = int(instruction.args[position].id)
                if candidate in arguments and candidate not in unbound:
                    continue
                found = candidate
                break
            if found is not None:
                break
        if found is not None:
            arguments[found] = supplied[parameter_name]
            if found in unbound:
                unbound.remove(found)

    if scratch:
        for value_id in list(unbound):
            argument = next(
                a for a in function.args if int(a.id) == value_id
            )
            shape = tuple(argument.shape or ())
            dtype = str(_settled_dtype(argument.dtype, argument.id, "function argument dtype"))
            if shape:
                arguments[value_id] = np.zeros(
                    int(np.prod(shape)),
                    dtype=np.int64 if "int" in dtype else float,
                )
            elif dtype in {"unknown", "ptr"}:
                arguments[value_id] = np.zeros(8, dtype=np.int64)
            else:
                arguments[value_id] = 0.0
    return arguments, tuple(unbound)


def _cast_to(payload: Any, dtype: str) -> Any:
    """Produce ``payload`` in ``dtype``, as the backends' casts do.

    Both backends render a cast as "the operand in the RESULT's type" and
    neither consults the operand's own type, so this does not either.
    """
    name = str(dtype).lower()
    if name in {"bool", "i1"}:
        return np.asarray(payload).astype(bool)
    if name in {"int", "int32", "i32"}:
        return np.asarray(payload).astype(np.int32)
    if name in {"int64", "i64", "long"}:
        return np.asarray(payload).astype(np.int64)
    return np.asarray(payload).astype(np.float64)


class SSAReferenceEvaluator:
    """Executes one repository-SSA module."""

    def __init__(
        self,
        module: Any,
        *,
        step_limit: int = 5_000_000,
        history: Iterable[int] = (),
        external_reference_host: Any = None,
        trace: "Callable[[str, Any, dict[int, Any]], None] | None" = None,
    ) -> None:
        self.module = module
        self.functions = dict(getattr(module, "functions", {}) or {})
        self.step_limit = int(step_limit)
        self.steps = 0
        # The counterpart of the backend's `history=` ring. A final value
        # proves an accumulator ended wrong; only the per-iteration series
        # says WHICH iteration it went wrong on -- and a series is only
        # comparable against the artifact's ring if both sides record the
        # same thing, so this records exactly what the ring records: every
        # value the id took in the ROOT frame, in execution order.
        self.history_ids = frozenset(int(value) for value in history)
        self.history: dict[int, list[Any]] = {}
        self._root_frame: dict[int, Any] | None = None
        self.external_reference_host = external_reference_host
        self._external_reference_ids: dict[str, int] = {}
        self._external_request_id = 0
        # A whole-program trace, unlike ``history``, is not scoped to the
        # root frame: it fires for every instruction in every recursively
        # executed callee too, with that callee's own local frame. This is
        # how a defect that only appears inside a called function (not the
        # entry) is located without editing the evaluator per-hunt -- the
        # caller supplies the callback and can raise from it to unwind with
        # the exact function/instruction/frame that reached the moment it
        # was watching for, rather than guessing which frame to inspect
        # after the fact.
        self.trace = trace

    # -- public -----------------------------------------------------------

    def run(
        self,
        function_name: str,
        arguments: Mapping[int, Any],
    ) -> EvaluationResult:
        """Execute ``function_name`` with ``arguments`` keyed by SSA value id.

        Array arguments are NOT copied: the SSA mutates caller-owned storage
        through Store, exactly as the compiled ABI does, so the caller sees
        those writes and can compare them against an artifact's.
        """
        function = self.functions.get(function_name)
        if function is None:
            raise SSAEvaluationError(f"no function {function_name!r} in module")
        values: dict[int, Any] = {}
        self._root_frame = values
        self.history = {int(value): [] for value in self.history_ids}
        for value in function.args:
            key = int(value.id)
            if key in arguments:
                values[key] = arguments[key]
        returned = self._execute(function, values)
        return EvaluationResult(
            returned=returned, values=values, steps=self.steps,
        )

    # -- internals --------------------------------------------------------

    def _execute(self, function: Function, values: dict[int, Any]) -> tuple:
        blocks = dict(function.blocks)
        order = list(blocks)
        current = order[0]
        previous: str | None = None
        returned: tuple = ()

        while current is not None:
            block = blocks[current]
            next_block: str | None = None
            for instruction in block.instrs:
                self.steps += 1
                if self.steps > self.step_limit:
                    raise SSAEvaluationError(
                        f"step limit {self.step_limit} exceeded in "
                        f"{function.name}; the SSA may not terminate"
                    )
                operation = str(instruction.op)

                if operation in {"Br", "br"}:
                    if (
                        "target" not in instruction.attributes
                        and "transfer_state_layout" in instruction.attributes
                    ):
                        returned = self._machine_transfer(
                            function, instruction, values,
                            instruction.attributes.get("target_address"),
                        )
                        next_block = None
                        break
                    if "target" not in instruction.attributes:
                        # A lifted direct jump into another function hands
                        # it the live machine state, which no Br carries.
                        raise SSAEvaluationError(
                            f"{function.name}: Br has no target block "
                            f"(machine transfer to "
                            f"{instruction.attributes.get('target_address')!r} "
                            "needs machine address linking)"
                        )
                    next_block = str(instruction.attributes.get("target"))
                    break
                if operation in {"CondBr", "condbr"}:
                    predicate = self._operand(values, instruction.args[0])
                    side = (
                        "true" if bool(np.asarray(predicate).reshape(-1)[0])
                        else "false"
                    )
                    if (
                        instruction.attributes.get(f"{side}_target") is None
                        and "transfer_state_layout" in instruction.attributes
                    ):
                        returned = self._machine_transfer(
                            function, instruction, values,
                            instruction.attributes.get(f"{side}_target_address"),
                        )
                        next_block = None
                        break
                    next_block = str(instruction.attributes[f"{side}_target"])
                    break
                if operation in {"Ret", "ret", "Return", "return"}:
                    returned = tuple(
                        self._operand(values, argument)
                        for argument in instruction.args
                    )
                    next_block = None
                    break

                self._step(function, instruction, values, previous)
                if self.trace is not None:
                    self.trace(str(function.name), instruction, values)
                if self.history_ids and values is self._root_frame:
                    result = instruction.res
                    if result is not None:
                        recorded = self.history.get(int(result.id))
                        if recorded is not None:
                            recorded.append(
                                self._operand(values, result),
                            )

            else:
                successors = list(getattr(block, "successors", ()) or ())
                next_block = successors[0] if len(successors) == 1 else None

            previous, current = current, next_block
        return returned

    @staticmethod
    def _operation_name(instruction: Instr) -> str:
        """The instruction's operation, resolved the way backends resolve it.

        Two conventions meet here and both are already established in the
        tree, so neither is reinvented:

        * ``attributes["tensor_operation"] or op`` is how every backend
          reads an instruction's operation (see ssa_fortran_backend, which
          spells exactly this in several passes);
        * a tensor operation acting on scalars is respelled by the planner
          through ``TENSOR_OPERATION_SCALAR_SPELLING``, and one acting on
          arrays keeps its lowercase name. The two spellings are the same
          operation at different ranks, so reading them through that one
          table is what keeps this evaluator from drifting away from the
          planner's own idea of what an op means.

        NumPy supplies the rank difference for free: the same semantics
        applied to arrays broadcast elementwise, which is precisely what
        the tensor likeness table's ``binary_double``/``unary_double``
        kernels do.
        """
        operation = str(
            (instruction.attributes or {}).get("tensor_operation")
            or instruction.op
        )
        return TENSOR_OPERATION_SCALAR_SPELLING.get(
            operation.casefold(), operation,
        )

    def _machine_function_at(self, address: int) -> Any:
        entries = getattr(self, "_machine_entries", None)
        if entries is None:
            entries = self._machine_entries = {
                int(item.metadata["machine_entry_address"]): item
                for item in self.functions.values()
                if (getattr(item, "metadata", None) or {}).get(
                    "machine_entry_address",
                ) is not None
            }
        return entries.get(int(address) & ((1 << 64) - 1))

    def _machine_call(
        self, function: Any, instruction: Any, values: dict[int, Any],
    ) -> _MachineCallState:
        attributes = instruction.attributes or {}
        address = attributes.get("machine_address")
        layout = attributes.get("state_layout")
        if not layout:
            raise SSAEvaluationError(
                f"{function.name}: call at machine address {address!r} "
                "carries no register state"
            )
        state = {
            name: values[int(argument.id)]
            for name, argument in zip(layout, instruction.args)
        }
        target = int(state["target"]) & ((1 << 64) - 1)
        callee = self._machine_function_at(target)
        if callee is None:
            raise SSAEvaluationError(
                f"{function.name}: call at machine address {address!r} to "
                f"{target:#x}, which no lifted function in the module enters "
                "(needs machine address linking)"
            )
        if callee.metadata.get("calling_convention") != attributes.get(
            "calling_convention",
        ):
            raise SSAEvaluationError(
                f"{function.name}: call at {address!r} uses "
                f"{attributes.get('calling_convention')!r} but {callee.name} "
                f"was lifted for {callee.metadata.get('calling_convention')!r}"
            )
        stack = (int(state["register.rsp"]) - 8) & ((1 << 64) - 1)
        try:
            for offset in range(8):
                state["memory"][stack + offset]  # a push maps no new memory
        except KeyError as error:
            raise SSAEvaluationError(
                f"{function.name}: call at {address!r} pushes its return "
                f"address to unmapped memory at {stack:#x}"
            ) from error
        memory = state["memory"].write_unsigned(
            stack, 64, int(attributes["return_address"]),
        )
        returned = self._machine_enter(
            callee, state, memory=memory, stack=stack, address=address,
            flags=None,
        )
        return _MachineCallState(returned[0], returned[1], address)

    def _machine_enter(
        self, callee: Any, state: Mapping[str, Any], *, memory: Any,
        stack: int, address: Any, flags: Mapping[str, Any] | None,
    ) -> tuple:
        """Run ``callee`` from a carried machine state, bound by name.

        ``flags`` is the carried flag state of a jump; a call carries none,
        so a callee's flag formals are then undefined (DF clear aside).
        """

        names = tuple(callee.metadata["argument_names"])
        registers = tuple(callee.metadata["argument_registers"])
        frame: dict[int, Any] = {}
        for index, (name, formal) in enumerate(zip(names, callee.args)):
            if name == "__machine_memory":
                bound = memory
            elif name == "__machine_rsp":
                bound = stack
            elif flags is not None and name in flags:
                bound = flags[name]
            elif name in _MACHINE_CALL_ENTRY_FLAGS:
                bound = _MACHINE_CALL_ENTRY_FLAGS[name]
            elif name in _MACHINE_FLAG_FORMALS:
                # A lifted body names every flag it may merge; the caller's
                # flags do not cross a call, so one that is used is refused.
                bound = _MachineClobbered(
                    f"flag {name[len('__machine_'):].upper()} on entry to "
                    f"{callee.name}", address,
                )
            elif name == "__machine_mxcsr":
                bound = state["system.amd64.mxcsr"]
            elif name.startswith("__machine_"):
                register = name[len("__machine_"):]
                key = (
                    f"vector-register.{register}"
                    if register.startswith(("xmm", "ymm"))
                    else f"register.{register}"
                )
                if key not in state:
                    raise SSAEvaluationError(
                        f"{callee.name} reads {name} on entry, which the "
                        f"transfer at {address!r} does not carry"
                    )
                bound = state[key]
            else:
                bound = state[f"register.{registers[index]}"]
            frame[int(formal.id)] = bound
        returned = self._execute(callee, frame)
        if len(returned) != 2:
            raise SSAEvaluationError(
                f"{callee.name} returns no machine memory to its caller"
            )
        return returned

    def _machine_transfer(
        self, function: Any, instruction: Any, values: dict[int, Any],
        target: Any,
    ) -> tuple:
        """A jump out of a lifted function: the destination returns for it."""

        attributes = instruction.attributes or {}
        address = attributes.get("machine_address")
        layout = attributes.get("transfer_state_layout")
        if not layout or target is None:
            raise SSAEvaluationError(
                f"{function.name}: transfer at machine address {address!r} to "
                f"{target!r} carries no machine state (needs machine address "
                "linking)"
            )
        carried = instruction.args[len(instruction.args) - len(layout):]
        state = {
            name: values[int(argument.id)]
            for name, argument in zip(layout, carried)
        }
        callee = self._machine_function_at(int(target))
        if callee is None:
            raise SSAEvaluationError(
                f"{function.name}: transfer at machine address {address!r} to "
                f"{int(target):#x}, which no lifted function in the module "
                "enters (needs machine address linking)"
            )
        flags = {
            f"__machine_{name[len('flag.'):]}": value
            for name, value in state.items() if name.startswith("flag.")
        }
        return self._machine_enter(
            callee, state, memory=state["memory"],
            stack=int(state["register.rsp"]) & ((1 << 64) - 1),
            address=address, flags=flags,
        )

    def _step(
        self,
        function: Function,
        instruction: Instr,
        values: dict[int, Any],
        previous: str | None,
    ) -> None:
        operation = self._operation_name(instruction)
        result = instruction.res

        if (getattr(function, "metadata", None) or {}).get(
            "machine_state_model",
        ) is not None:
            if operation in _MACHINE_INTEGER_OPERATIONS:
                values[int(result.id)] = _machine_integer_value(
                    function, instruction, values,
                )
                return
            if operation in _MACHINE_CALL_OPERATIONS:
                values[int(result.id)] = self._machine_call(
                    function, instruction, values,
                )
                return
            projection = (instruction.attributes or {}).get(
                "machine_call_projection",
            )
            if operation == "Load" and projection is not None:
                state = values[int(instruction.args[0].id)]
                if projection == "RAX":
                    values[int(result.id)] = state.rax
                elif projection == "MEMORY":
                    values[int(result.id)] = state.memory
                else:
                    values[int(result.id)] = _MachineClobbered(
                        str(projection), state.address,
                    )
                return
            if (
                operation in _MACHINE_MEMORY_OPERATIONS
                and (instruction.attributes or {}).get("machine_state")
                in _MACHINE_MEMORY_STATES
            ):
                values[int(result.id)] = _machine_memory_value(
                    function, instruction, values,
                )
                return
            if operation not in {"Phi", "phi"}:
                raise SSAEvaluationError(
                    f"{function.name}: no machine semantics for "
                    f"{operation!r} in lifted code. Add it deliberately "
                    "rather than letting the evaluator guess."
                )

        if operation in {"Const", "const"}:
            attributes = instruction.attributes
            if (
                ("constant" in attributes and attributes["constant"] is None
                 and "values" not in attributes)
                or ("value" in attributes and attributes["value"] is None)
            ):
                raise SSAEvaluationError(
                    "None must use the explicit NoneValue operation"
                )
            payload = attributes.get("constant")
            if payload is None:
                payload = attributes.get("value")
            if payload is None and "values" in attributes:
                payload = attributes.get("values")
            if payload is None and "llvm_literal" in attributes:
                from .ir_literals import decode_llvm_scalar_literal

                payload = decode_llvm_scalar_literal(
                    str(attributes["llvm_literal"]),
                )
            values[int(result.id)] = payload
            return

        if operation in {"NoneValue", "nonevalue"}:
            if result is None or instruction.args or instruction.attributes:
                raise SSAEvaluationError(
                    "NoneValue requires one result and no operands or attributes"
                )
            values[int(result.id)] = None
            return

        if operation in {"string_token", "StringToken"}:
            token = instruction.attributes.get("token")
            if token is None:
                from .string_table import string_token

                text = instruction.attributes.get("text")
                if not isinstance(text, str):
                    raise SSAEvaluationError(
                        "string_token requires either an exact token or text"
                    )
                token = string_token(text)
            values[int(result.id)] = np.int64(token)
            return

        if operation in {"Phi", "phi"}:
            incoming = tuple(instruction.attributes.get("incoming_blocks") or ())
            if previous is None or previous not in incoming:
                raise SSAEvaluationError(
                    f"phi {int(result.id)} reached from {previous!r}, which is "
                    f"not among {incoming!r}"
                )
            chosen = instruction.args[incoming.index(previous)]
            values[int(result.id)] = self._operand(values, chosen)
            return

        if operation in {"GetElementPtr", "getelementptr"}:
            base = self._value(values, instruction.args[0])
            aggregate_index = instruction.attributes.get("aggregate_index")
            if aggregate_index is not None:
                values[int(result.id)] = _Pointer(base, (int(aggregate_index),))
                return
            path = tuple(
                int(np.asarray(self._operand(values, argument)).reshape(-1)[0])
                for argument in instruction.args[1:]
            )
            container = base.container if isinstance(base, _Pointer) else base
            values[int(result.id)] = _Pointer(container, path)
            return

        if operation in {"Load", "load"}:
            pointer = self._value(values, instruction.args[0])
            values[int(result.id)] = (
                pointer.read() if isinstance(pointer, _Pointer) else pointer
            )
            return

        if operation in {"Store", "store"}:
            payload = self._operand(values, instruction.args[0])
            pointer = self._value(values, instruction.args[1])
            if not isinstance(pointer, _Pointer):
                raise SSAEvaluationError(
                    f"Store target {int(instruction.args[1].id)} is not an "
                    "address"
                )
            pointer.write(payload)
            return

        if operation in {"Call", "call"}:
            self._call(instruction, values)
            return

        if operation in {"Cast", "CastLike", "cast_like"} and instruction.args:
            # Both backends render a cast as "produce the operand in the
            # RESULT's type" -- ssa_llvm_backend loads the operand as
            # `_value_llvm_type(result)`, ssa_fortran_backend converts to
            # the declared result kind. Neither consults the operand's own
            # type, so neither does this.
            payload = self._operand(values, instruction.args[0])
            values[int(result.id)] = _cast_to(
                payload,
                str(
                    (instruction.attributes or {}).get("target_dtype")
                    or _settled_dtype(
                        getattr(result, "dtype", None), result.id,
                        "Cast target_dtype attribute or result dtype")
                ),
            )
            return

        if operation in {"Select", "where"} and len(instruction.args) == 3:
            # Select(mask, when_true, when_false), with the same truthiness
            # conversion every target applies to a numeric mask.
            mask = self._operand(values, instruction.args[0])
            when_true = self._operand(values, instruction.args[1])
            when_false = self._operand(values, instruction.args[2])
            values[int(result.id)] = np.where(
                np.asarray(mask).astype(bool), when_true, when_false,
            )
            return

        if operation in _BINARY:
            left = self._operand(values, instruction.args[0])
            right = self._operand(values, instruction.args[1])
            # A source int shift consumes a signed count. NumPy's shift
            # ufunc returns zero for a negative count on this scalar ABI.
            if (operation in {"Shl", "Shr"} and python_int_operation(instruction)
                    and int(np.asarray(right).item()) < 0):
                raise ValueError("negative shift count")
            values[int(result.id)] = _BINARY[operation](left, right)
            return

        if operation in _UNARY:
            values[int(result.id)] = _UNARY[operation](
                self._operand(values, instruction.args[0])
            )
            return

        if operation in {"Deploy", "Join"}:
            # Deployment markers (deployment_ssa_binding): serial semantics
            # are untouched by them -- a Join performs no numeric work and
            # every consumer keeps reading the lane values.  The reference
            # lane is the serial lane, so the markers are receipts here; a
            # token result is defined as the marker itself.
            if result is not None:
                values[int(result.id)] = None
            return

        if operation == "extent" and instruction.args:
            # ``extent(source)`` is the structural row/element count the
            # shell emits for a span whose static shape it could not prove
            # (``tensor_numel``): with ``extent_kind == "numel"`` it is the
            # total element count, otherwise the size along ``dim``.  A
            # projected keyed-mapping row (``for k, v in m.items()``) is a
            # Python list here, so the count is its length.
            payload = self._operand(values, instruction.args[0])
            attributes = instruction.attributes or {}
            array = np.asarray(payload)
            if str(attributes.get("extent_kind") or "numel") == "numel":
                extent = int(array.size)
            else:
                dim = int(attributes.get("dim", 0))
                extent = int(array.shape[dim]) if array.ndim else 0
            values[int(result.id)] = np.int64(extent)
            return

        if operation in {"clone", "copy", "identity"} and instruction.args:
            # A tensor-shaped structural op with no scalar spelling in
            # TENSOR_OPERATION_SCALAR_SPELLING -- it is a genuine copy at
            # every rank, not an arithmetic operator, so it has no entry
            # there. Every backend allocates fresh storage for a clone; the
            # evaluator must too, or a later Store into the "clone" would
            # alias and mutate the source it was cloned from, which no
            # compiled backend does.
            values[int(result.id)] = np.array(
                self._operand(values, instruction.args[0]), copy=True,
            )
            return

        raise SSAEvaluationError(
            f"{function.name}: no reference semantics for {operation!r}. "
            "Add it deliberately rather than letting the evaluator guess."
        )

    def _call(self, instruction: Instr, values: dict[int, Any]) -> None:
        if instruction.attributes.get("external_reference"):
            self._external_call(instruction, values)
            return
        callee_name = str(instruction.attributes.get("callee") or "")
        callee = self.functions.get(callee_name)
        if callee is None:
            intrinsic = {
                "pow": np.power,
                "llvm.floor.f64": np.floor,
                "llvm.sqrt.f64": np.sqrt,
                "llvm.fabs.f64": np.abs,
                "llvm.round.f64": np.round,
                "llvm.trunc.f64": np.trunc,
                "llvm.ceil.f64": np.ceil,
                "exp": np.exp,
                "log": np.log,
                "tanh": np.tanh,
                "sin": np.sin,
                "cos": np.cos,
                "tan": np.tan,
                "asin": np.arcsin,
                "acos": np.arccos,
                "atan": np.arctan,
                "sinh": np.sinh,
                "cosh": np.cosh,
                "asinh": np.arcsinh,
                "acosh": np.arccosh,
                "atanh": np.arctanh,
            }.get(callee_name)
            if intrinsic is not None and instruction.res is not None:
                operands = tuple(
                    self._operand(values, argument)
                    for argument in instruction.args
                )
                values[int(instruction.res.id)] = intrinsic(*operands)
                return
            raise SSAEvaluationError(f"call to unknown function {callee_name!r}")

        # Formals bind positionally to the caller's operands. Arrays bind by
        # reference so a Store inside the callee is visible to the caller,
        # which is what the compiled out-param convention also does.
        inner: dict[int, Any] = {}
        output_position = instruction.attributes.get("ssa_output_argument")
        if output_position is None:
            output_position = callee.metadata.get("ssa_output_argument")
        output_position = (
            int(output_position) if output_position is not None else None
        )
        declared_names = tuple(callee.metadata.get("llvm_argument_names") or ())
        count_position = (
            declared_names.index("n") if "n" in declared_names else None
        )
        output_storage: Any = None
        for position, (formal, actual) in enumerate(
            zip(callee.args, instruction.args)
        ):
            if int(actual.id) in values:
                held = self._value(values, actual)
            elif position == output_position:
                shape = tuple(actual.shape or formal.shape or ())
                count = int(np.prod(shape)) if shape else 0
                if count <= 0 and count_position is not None:
                    count = int(np.asarray(self._operand(
                        values, instruction.args[count_position],
                    )).reshape(-1)[0])
                count = max(1, count)
                dtype = str(formal.dtype or _settled_dtype(actual.dtype, actual.id, "actual argument dtype")).lower()
                held = np.zeros(
                    count,
                    dtype=(
                        np.int32 if dtype in {"bool", "int32", "i1", "i32"}
                        else np.int64 if dtype in {"int64", "i64"}
                        else np.float64
                    ),
                )
                # Output-argument calls name their destination before it has
                # a numerical definition. Backends allocate that slot in the
                # call frame; the evaluator must model the same storage rather
                # than reporting an ordinary undefined-value read.
                values[int(actual.id)] = held
            else:
                held = self._value(values, actual)
            inner[int(formal.id)] = held
            if position == output_position:
                output_storage = held

        returned = self._execute(callee, inner)

        output_ids = tuple(map(int, instruction.attributes.get("output_ids", ())))
        if output_ids:
            # Two different callee shapes publish results, and confusing
            # them silently reads the wrong values:
            #
            # * a planner REGION is carved out of the caller and keeps the
            #   caller's numbering, so its outputs are values in its own
            #   body carrying the caller's ids;
            # * a linked FUNCTION has its own numbering entirely and
            #   publishes through Ret. Its Ret args correspond to
            #   `output_ids` POSITIONALLY.
            #
            # Reading `output_ids` out of a linked function's namespace is
            # the classic same-number-different-space error: for the fluid
            # step, 10 of its 11 caller ids happen to exist inside the
            # callee as unrelated values, so the read succeeds and returns
            # nonsense.
            # Prefer the callee's DECLARED output contract over the order
            # its Ret happens to list. `named_outputs` states (name, id)
            # for each published result, so reading through it removes the
            # assumption that Ret order is output order -- an assumption
            # about an emission detail, which is the kind this tree keeps
            # being wrong about. Ret is the fallback, for a callee that
            # declares nothing.
            # The linker can publish only a projection of a callee's Ret.
            # In that case it writes the exact callee-side identities beside
            # the caller-side identities.  This is the concordance-backed
            # mapping; neither Ret position nor a coincident numeric id can
            # recover a projected member once the other members are omitted.
            callee_output_ids = tuple(map(
                int, instruction.attributes.get("callee_output_ids", ()),
            ))
            declared = tuple(callee.metadata.get("named_outputs") or ())
            if (
                callee_output_ids
                and len(callee_output_ids) == len(output_ids)
            ):
                published = [
                    inner.get(value_id) for value_id in callee_output_ids
                ]
            elif declared and len(declared) == len(output_ids):
                published = [
                    inner.get(int(value_id)) for _name, value_id in declared
                ]
            elif returned and len(returned) == len(output_ids):
                published = list(returned)
            else:
                published = [inner.get(value_id) for value_id in output_ids]
            if instruction.res is not None:
                values[int(instruction.res.id)] = list(published)
            for position, value_id in enumerate(output_ids):
                if published[position] is not None:
                    # OVERWRITE, never setdefault. These carry the caller's
                    # ids, so on the second and later loop iterations they
                    # are already present -- keeping the first value would
                    # freeze every carried result at its first-iteration
                    # value while the loop appeared to run.
                    values[value_id] = published[position]
            return
        if instruction.res is not None and output_storage is not None:
            values[int(instruction.res.id)] = output_storage
        elif instruction.res is not None:
            values[int(instruction.res.id)] = (
                returned[0] if len(returned) == 1 else list(returned)
            )

    def _external_call(self, instruction: Instr, values: dict[int, Any]) -> None:
        """Execute one SSA capability call through the physical shell records."""

        from .shell_external_references import (
            EXTERNAL_CALL, EXTERNAL_OK, EXTERNAL_RESOLVE,
            PythonModuleExternalReferenceHost,
            ExternalReferenceRequestRecord,
        )

        host = self.external_reference_host
        if host is None:
            host = PythonModuleExternalReferenceHost()
            self.external_reference_host = host
        identity = str(instruction.attributes.get("external_identity") or "")
        reference_id = self._external_reference_ids.get(identity)

        def service(operation: int, payload: bytes, reference: int = 0) -> Any:
            self._external_request_id += 1
            argument_offset = 64
            result_offset = argument_offset + len(payload) + 64
            memory = bytearray(result_offset + max(4096, len(payload) * 4 + 64))
            memory[argument_offset:argument_offset + len(payload)] = payload
            request = ExternalReferenceRequestRecord(
                operation=operation,
                request_id=self._external_request_id,
                reference_id=int(reference),
                arguments_offset=argument_offset,
                arguments_length=len(payload),
                result_offset=result_offset,
                result_capacity=len(memory) - result_offset,
            )
            completion = host.service(request, memory)
            if completion.status != EXTERNAL_OK:
                raise SSAEvaluationError(
                    f"external reference {identity!r} completed with status "
                    f"{completion.status}"
                )
            result = bytes(memory[
                result_offset:result_offset + completion.result_length
            ])
            return None if not result else host.values.decode(result)

        if reference_id is None:
            reference_id = int(service(EXTERNAL_RESOLVE, host.values.encode(identity)))
            self._external_reference_ids[identity] = reference_id
        positional_count = len(instruction.args) - len(tuple(
            instruction.attributes.get("keyword_names") or ()
        ))
        positional = tuple(
            self._operand(values, argument)
            for argument in instruction.args[:positional_count]
        )
        keyword_names = tuple(
            map(str, instruction.attributes.get("keyword_names") or ())
        )
        keywords = {
            name: self._operand(values, argument)
            for name, argument in zip(
                keyword_names,
                instruction.args[positional_count:],
                strict=True,
            )
        }
        result = service(
            EXTERNAL_CALL,
            host.values.encode_arguments(positional, keywords),
            reference_id,
        )
        if instruction.res is not None:
            values[int(instruction.res.id)] = result

    def _value(self, values: dict[int, Any], value: SSAValue) -> Any:
        """The stored object, address included -- no dereference."""
        key = int(value.id)
        if key in values:
            return values[key]
        raise SSAEvaluationError(
            f"value {key} was read before it was defined; the SSA reached a "
            "use its own definition does not dominate"
        )

    def _operand(self, values: dict[int, Any], value: SSAValue) -> Any:
        """The stored object as an arithmetic operand, dereferenced.

        The repository IR does NOT insert a Load before every use of an
        address: the backends dereference implicitly, because there every
        value lives in a slot and an operand is fetched with
        ``load <ty>, ptr <slot>`` whether or not the SSA said Load. An
        address reaching an Add is therefore ordinary and means "the value
        at that address", not a pointer arithmetic error.

        Reproducing that implicit load here is what keeps this a reference
        for the SSA as the compiler actually interprets it, rather than for
        a stricter IR nobody emits.
        """
        stored = self._value(values, value)
        return stored.read() if isinstance(stored, _Pointer) else stored


__all__ = [
    "SSAEvaluationError",
    "SSAReferenceEvaluator",
    "EvaluationResult",
]
