"""Hierarchical, printable planning objects.

Text is a view, never the authority.  Each logical line is a typed item and
each nested scope is an explicit closure with an explicit capture set.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections import OrderedDict
from collections.abc import MutableMapping
from functools import cached_property
from typing import Any, Mapping

from .monotonic_ids import GLOBAL_MONOTONIC_IDS
from ..transmogrifier.dtype_layout import python_float_result_dtype
from ..transmogrifier.ssa import Instr, SSAValue


def static_trailing_cross_shape(left, right, *, component_axis_from_left=False):
    """Three-vector cross geometry for settled trailing-axis shapes."""
    if not left or not right or left[-1] != 3 or right[-1] != 3:
        return None
    # AbstractTensor stacks at the original left axis. A leading batch
    # added by the right operand would move that axis off the end.
    if component_axis_from_left and len(left) < len(right):
        return None
    from ..common.tensors.abstraction import AbstractTensor
    return (*AbstractTensor.broadcast_shapes(left[:-1], right[:-1]), 3)


def trailing_einsum_rank(equation, left_rank, right_rank):
    """Rank of a two-input explicit trailing contraction, without diagonal axes."""
    if not isinstance(equation, str):
        return None
    import re
    match = re.fullmatch(r"([a-zA-Z]+),([a-zA-Z]+)->([a-zA-Z]*)", equation)
    if match is None:
        return None
    left_labels, right_labels, output_labels = match.groups()
    if (
        len(left_labels) != left_rank or len(right_labels) != right_rank
        or len(set(left_labels)) != len(left_labels)
        or len(set(right_labels)) != len(right_labels)
    ):
        return None
    long_labels, short_labels = sorted(
        (left_labels, right_labels), key=len, reverse=True,
    )
    if not long_labels.endswith(short_labels) or output_labels != long_labels[:-1]:
        return None
    return len(output_labels)


def static_trailing_einsum_shape(equation, left, right):
    if trailing_einsum_rank(equation, len(left), len(right)) is None:
        return None
    from ..common.tensors.abstraction import AbstractTensor
    return AbstractTensor.broadcast_shapes(left, right)[:-1]


@dataclass(frozen=True)
class PlanLine:
    opcode: str
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    attributes: tuple[tuple[str, Any], ...] = ()
    input_roles: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        opcode: str,
        *,
        inputs=(),
        outputs=(),
        attributes: Mapping[str, Any] | None = None,
        input_roles=(),
    ) -> "PlanLine":
        return cls(
            str(opcode),
            tuple(int(value) for value in inputs),
            tuple(int(value) for value in outputs),
            tuple(sorted((attributes or {}).items())),
            tuple(str(role) for role in input_roles),
        )


@dataclass(frozen=True)
class PlanClosure:
    name: str
    captures: tuple[int, ...]
    items: tuple["PlanItem", ...]
    closure_id: int = -1
    # Shape (and dtype) of the region's values, carried from the process graph's
    # per-node domain so the lowered SSA values are the arrays they are, not
    # shapeless scalars. ``(value_id, shape, dtype)`` per value.
    value_shapes: tuple[tuple[int, tuple[int, ...], str], ...] = ()
    # Dynamic spans have declared rank while their concrete extents remain
    # ordinary runtime SSA. Keep that fact separate from the static shape so
    # an empty tuple cannot silently turn a span into rank-zero arithmetic.
    value_ranks: tuple[tuple[int, int], ...] = ()
    # A captured value made by a shape-only operation outside the region
    # (``t1.unsqueeze(-1)``) is fed the storage of its source; the formal is a
    # VIEW of that storage with its own extents.  ``(value_id,
    # storage_value_id, view_shape, operation)`` per such capture: the formal
    # declares ``ssa_storage_view`` so call-metadata propagation keeps the
    # view's shape instead of restamping the storage owner's.
    value_views: tuple[tuple[int, int, tuple[int, ...], str], ...] = ()


@dataclass(frozen=True)
class PlanCall:
    """A typed call edge between two planned closures.

    The call owns its argument/result correlation.  Backend lowering may
    inline the callee, retain a native call, or split deployment, but it must
    never rediscover this relationship from source names or runtime values.
    """

    callsite_id: int
    callee: PlanClosure
    argument_value_ids: tuple[int, ...] = ()
    result_value_ids: tuple[int, ...] = ()
    argument_bindings: tuple[tuple[int, int], ...] = ()
    result_bindings: tuple[tuple[int, int], ...] = ()
    enclosing_loop_ids: tuple[int, ...] = ()


PlanItem = PlanLine | PlanClosure | PlanCall


#: How a tensor operation is spelled once it is known to act on scalars.
#:
#: The planner applies this ONLY when the result and every operand have an
#: empty shape; a genuinely tensor-shaped operation keeps its lowercase
#: name and is resolved through the tensor likeness table instead. The two
#: spellings are therefore the same operation at different ranks, which is
#: why anything interpreting repository SSA -- a backend, or the reference
#: evaluator -- must read them through this one table rather than keep a
#: private copy that can drift from it.
TENSOR_OPERATION_SCALAR_SPELLING: dict[str, str] = {
    "add": "Add", "sub": "Sub", "mul": "Mul",
    "truediv": "Div", "div": "Div", "floordiv": "FloorDiv",
    "mod": "Mod", "pow": "Pow", "neg": "Neg", "abs": "Abs",
    "equal": "Eq", "not_equal": "Ne", "less": "Lt",
    "less_equal": "Le", "greater": "Gt", "greater_equal": "Ge",
    "logical_and": "LAnd", "logical_or": "LOr",
    "logical_not": "LNot", "maximum": "Max", "minimum": "Min",
    "emax": "Max", "emin": "Min",
    "bitand": "BitAnd", "bitor": "BitOr", "bitxor": "BitXor",
    "shl": "Shl", "shr": "Shr", "invert": "Invert",
    "sqrt": "Sqrt", "exp": "Exp", "log": "Log",
    # ``math.copysign``: exact, one scalar opcode in every backend table.
    "copysign": "Copysign",
    "isfinite": "IsFinite", "isnan": "IsNaN", "isinf": "IsInf",
}

#: Operations whose result is a truth value rather than a number.
#:
#: This is a fact about the vocabulary, so it lives with the vocabulary and
#: not inside whichever backend noticed it first. A relation lowered as
#: float64 tells every consumer the wrong thing, and the consumer cannot
#: recover it: the LLVM template for `Lt` emits `fcmp`, which yields i1
#: whatever the SSA claims, so a value declared double and rendered i1
#: disagrees with itself and the verifier rejects the first instruction
#: that consumes it. Fortran and SPIR-V have the same exposure.
PREDICATE_OPERATIONS: frozenset[str] = frozenset({
    "Eq", "Ne", "Lt", "Le", "Gt", "Ge", "ULt", "ULe",
    "LAnd", "LOr", "LNot", "LXor", "IsFinite", "IsNaN", "IsInf",
})
_PREDICATE_OPERATION_SPELLINGS = frozenset(
    operation.casefold() for operation in PREDICATE_OPERATIONS
)


#: Operator result-type rules shared by region typing
#: (``plan_region_to_ssa_instrs``) and the planner's graph-level scalar
#: inference: one table, two readers.
REGION_PREDICATE_OPS = frozenset({
    "eq", "equal", "ne", "not_equal", "lt", "less", "le",
    "less_equal", "gt", "greater", "ge", "greater_equal",
    "land", "logical_and", "lor", "logical_or", "lnot",
    "logical_not", "is", "is_not", "contains", "not_contains",
}) | _PREDICATE_OPERATION_SPELLINGS
REGION_INTEGER_RESULT_OPS = frozenset({
    "len", "length", "extent", "bitlength", "bit_length",
})
#: Python ``int`` is not the backend's C ``int``.  Repository SSA uses the
#: widest portable signed scalar ABI for authored Python integers; wrappers
#: retain authored fallback for values outside that domain.
REGION_SCALAR_CAST_DTYPES = {
    "float": "float64",
    "int": "int64",
    "bool": "bool",
}
#: The ``math`` module's functions whose Python result is a ``float`` for any
#: numeric operands (the extraction identity names the callee, whatever the
#: authored spelling).  A scalar call of one is a float64 value by its source;
#: the planner's scalar inference reads this table (``math.floor``/``ceil``
#: are ``int``, ``isnan`` a ``bool``: they are not here).
REGION_MATH_FLOAT_FUNCTIONS = frozenset(f"math.{name}" for name in (
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt",
    "copysign", "cos", "cosh", "degrees", "dist", "erf", "erfc", "exp",
    "exp2", "expm1", "fabs", "fmod", "gamma", "hypot", "lgamma", "log",
    "log10", "log1p", "log2", "pow", "radians", "remainder", "sin", "sinh",
    "sqrt", "tan", "tanh",
))
REGION_DTYPE_PRESERVING_OPS = frozenset({
    "add", "sub", "mul", "floordiv", "mod", "pow", "neg", "abs",
    "min", "max", "minimum", "maximum", "emax", "emin", "bitand", "bitor",
    "bitxor", "shl", "shr", "invert",
})


def is_predicate_operation(operation: Any) -> bool:
    """Whether an SSA spelling produces truth, independent of casing."""

    return str(operation).casefold() in _PREDICATE_OPERATION_SPELLINGS


def plan_value_id_watermark(plan: PlanClosure) -> int:
    """First value id above every id the plan (recursively) mentions."""

    watermark = 0
    for value_id, _shape, _dtype in plan.value_shapes:
        watermark = max(watermark, int(value_id) + 1)
    for item in plan.items:
        if isinstance(item, PlanLine):
            for value_id in (*item.inputs, *item.outputs):
                watermark = max(watermark, int(value_id) + 1)
        elif isinstance(item, PlanClosure):
            watermark = max(watermark, plan_value_id_watermark(item))
        elif isinstance(item, PlanCall):
            for value_id in (
                *item.argument_value_ids, *item.result_value_ids,
                *(caller for caller, _callee in item.argument_bindings),
                *(caller for _callee, caller in item.result_bindings),
            ):
                watermark = max(watermark, int(value_id) + 1)
    return watermark


def expand_plan_regions(
    plan: PlanClosure, *, first_free_value_id: int = 0,
    function_scope: str = "<plan>",
    lexical_read_scope: tuple | None = None,
    shape_scope: tuple | None = None,
    resident_limit: int | None = None,
) -> Mapping[tuple[str, int], tuple[Instr, ...]]:
    """Lower every top-level ``region_*`` closure of ``plan`` exactly once.

    A region's lowering may synthesize temporaries an authored graph never
    named (the binary ``Max`` chain of a variadic ``max(a, b, c)``).  Those
    temporaries live in the SAME value-id space as authored graph values.
    The sanctioned monotonic mint source allocates them atomically; neither
    a worker-local watermark nor a region's position can coin an identity.
    This prevents the historical collision between a Max-chain temporary
    and an authored Div result, including when regions lower concurrently.
    Every consumer of a region's instructions
    must read this one expansion so all stages agree on which ids the
    region defines.
    """

    watermark = max(int(first_free_value_id), plan_value_id_watermark(plan))
    expanded = ({} if resident_limit is None else
                RegionInstructionStore(resident_limit).view("expanded"))
    regions = tuple(item for item in plan.items
                    if isinstance(item, PlanClosure) and item.name.startswith("region_"))

    def lower(item):
        # The planner already owns this flat closure and its exact captures.
        # Synthesised values use the sanctioned, thread-safe mint source;
        # no worker assigns source ids or independently subdivides the plan.
        from .shell_telemetry import compile_work
        with compile_work("deployment regions", label=f"SSA region {item.name}"):
            return plan_region_to_ssa_instrs(
                item, first_free_value_id=watermark,
                function_scope=function_scope, lexical_read_scope=lexical_read_scope, shape_scope=shape_scope,
            )

    def publish(_ordinal, item, instructions):
        nonlocal watermark
        for instruction in instructions:
            for value in (*instruction.args,
                          *((instruction.res,) if instruction.res is not None else ())):
                watermark = max(watermark, int(value.id) + 1)
        expanded[(str(item.name), int(item.closure_id))] = instructions

    from .graph_work import bounded_compiler_work, compiler_work_settings
    policy = compiler_work_settings()
    if policy.capacity(len(regions)) > 1:
        from .identity_concordance import current_identity_book, concurrent_identity_publication
        with concurrent_identity_publication(current_identity_book()):
            bounded_compiler_work(regions, lower, publish, policy=policy,
                                  label="deployment region SSA lowering")
        return expanded
    for item in regions:
        instructions = plan_region_to_ssa_instrs(
            item,
            first_free_value_id=watermark,
            function_scope=function_scope,
            lexical_read_scope=lexical_read_scope, shape_scope=shape_scope,
        )
        publish(0, item, instructions)
    return expanded


class RegionInstructionStore:
    """Bound the canonical instruction snapshots, not the emitted SSA heap.

    Control lowering rereads region expansions several times. Those reads must
    not rerun the lowering operator (it mints identities and posts facts), nor
    hold every expansion and its planning copy in memory. Both mappings use
    this one cache and the existing registry-aware BookSpill segment codec.
    Consumers copy instructions before mutating them, exactly as in the eager
    expansion. A single region can still be larger than the cache's count
    bound; region size belongs to the existing graph partitioner.
    """

    def __init__(self, limit: int):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("SSA instruction residency requires a positive region count")
        from .identity_concordance import current_identity_book, Mode, Novel
        from .concordance_declarations import COMPILE_POLICY, COMPILE_ENTRY, POLICY_DECLARATION
        self.limit = limit
        self.book = current_identity_book()
        self.book.post(COMPILE_POLICY, ("ssa_resident_regions",), str(limit),
                       stage=COMPILE_ENTRY, provenance=Novel(POLICY_DECLARATION, ()), mode=Mode.CONCORD)
        self.resident = OrderedDict()
        self.segments = {}
        self.keys = {}
        self.store = None
        self.stats = dict(resident_peak=0, resident_instructions_peak=0,
                          snapshots=0, spills=0, reloads=0)
        self.closed = False

    def view(self, namespace: str):
        return _RegionInstructionView(self, str(namespace))

    def _check(self):
        if self.closed:
            raise RuntimeError("region instruction store is closed")

    def _admit(self):
        self._check()
        while len(self.resident) >= self.limit:
            key, instructions = next(iter(self.resident.items()))
            if key not in self.segments:
                if self.store is None:
                    from .identity_spill import BookSpill
                    self.store = BookSpill(self.book.registry)
                segment = self.store.write("ssa-region-instructions", repr(key), instructions,
                                           cells=len(instructions), rows=len(instructions))
                self.segments[key] = segment
                self.stats["spills"] += 1
            del self.resident[key]

    def _measure(self):
        self.stats["resident_peak"] = max(self.stats["resident_peak"], len(self.resident))
        self.stats["resident_instructions_peak"] = max(
            self.stats["resident_instructions_peak"], sum(len(value) for value in self.resident.values()))

    def get(self, key):
        self._check()
        if key not in self.keys:
            raise KeyError(key)
        if key not in self.resident:
            self._admit()
            self.resident[key] = self.store.read(self.segments[key])
            self.stats["reloads"] += 1
            self._measure()
        self.resident.move_to_end(key)
        return self.resident[key]

    def put(self, key, value):
        self._check()
        # The planning copy is updated for exact structural replacements. It
        # must not alias the region body subsequently retyped by legalization.
        snapshot = tuple(copy_region_instructions(tuple(value)))
        self.resident.pop(key, None)
        self.segments.pop(key, None)
        self._admit()
        self.keys[key] = None
        self.resident[key] = snapshot
        self.stats["snapshots"] = len(self.keys)
        self._measure()

    def close(self):
        self.resident.clear()
        self.segments.clear()
        self.keys.clear()
        if self.store is not None:
            self.store._finalizer()
        self.closed = True


class _RegionInstructionView(MutableMapping):
    def __init__(self, pool, namespace):
        self.pool, self.namespace = pool, namespace

    def __getitem__(self, key):
        return self.pool.get((self.namespace, key))

    def __setitem__(self, key, value):
        self.pool.put((self.namespace, key), value)

    def __delitem__(self, key):
        scoped = (self.namespace, key)
        del self.pool.keys[scoped]
        self.pool.resident.pop(scoped, None)
        self.pool.segments.pop(scoped, None)

    def __iter__(self):
        return (key for namespace, key in self.pool.keys if namespace == self.namespace)

    def __len__(self):
        return sum(namespace == self.namespace for namespace, _key in self.pool.keys)


def copy_region_instructions(
    instructions: tuple[Instr, ...],
) -> list[Instr]:
    """Fresh instruction and value objects carrying the same identities.

    Stages retype a region's occurrences in place; each stage works on its
    own copies so one stage's view never leaks into another's.
    """

    return [
        replace(
            instruction,
            args=[replace(value, accounting=dict(value.accounting or {})) for value in instruction.args],
            res=(
                None if instruction.res is None else replace(
                    instruction.res, accounting=dict(instruction.res.accounting or {}))
            ),
            arg_roles=list(instruction.arg_roles),
            attributes=dict(instruction.attributes),
        )
        for instruction in instructions
    ]


def plan_region_to_ssa_instrs(
    region: PlanClosure, *, first_free_value_id: int = 0,
    function_scope: str = "<plan>",
    lexical_read_scope: tuple | None = None,
    shape_scope: tuple | None = None,
) -> tuple[Instr, ...]:
    """Lower one planner-owned flat region to repository SSA instructions.

    Each SSA value carries the shape and dtype recorded for it on the region
    (``value_shapes``, from the process graph's per-node domain), so a value is
    the array it is and array ops lower as array ops rather than scalars.
    """

    shape_of = {
        int(value_id): tuple(int(dimension) for dimension in shape)
        for value_id, shape, _dtype in region.value_shapes
    }
    dtype_of = {
        int(value_id): dtype for value_id, _shape, dtype in region.value_shapes
    }
    source_dtype_of = dict(dtype_of)
    rank_of = {
        int(value_id): int(rank) for value_id, rank in region.value_ranks
    }
    view_of = {
        int(value_id): (int(storage), tuple(int(e) for e in shape), str(operation))
        for value_id, storage, shape, operation in region.value_views
    }
    # The graph domain is deliberately permissive and often records scalar
    # control values with its default numerical dtype.  Operator semantics are
    # authoritative where they are stricter: comparisons/logical operations
    # produce predicates, and address indices/extents are integers.  Retain
    # these contracts in repository SSA rather than asking a target emitter to
    # reverse-engineer them from syntax.
    predicate_ops = REGION_PREDICATE_OPS
    integer_result_ops = REGION_INTEGER_RESULT_OPS
    scalar_cast_dtypes = REGION_SCALAR_CAST_DTYPES

    # The operation owns its result domain. Commit that fact at the point
    # repository SSA values are born so later region copies and target
    # emitters consume one shared decision instead of re-inferring truth
    # types from whichever spelling (``IsFinite`` or ``isfinite``) survived.
    from .identity_concordance import current_identity_book
    predicate_type_page = current_identity_book().page(
        "operator_result_type_concordance"
    )

    def semantic_input_ids(item: PlanLine) -> tuple[int, ...]:
        if len(item.input_roles) != len(item.inputs):
            return tuple(map(int, item.inputs))
        return tuple(
            int(value_id)
            for value_id, role in zip(
                item.inputs, item.input_roles, strict=True,
            )
            if str(role).casefold() not in {
                "callee", "func", "function", "definition",
                "operator", "operator_reference",
            }
        )

    def planned_cross_shape(item: PlanLine) -> tuple[int, ...] | None:
        """The default trailing-axis three-vector source contract."""
        attributes = dict(item.attributes)
        operands = semantic_input_ids(item)
        if (
            str(item.opcode).casefold() != "cross"
            or attributes.get("tensor_geometry") != "trailing_vector_cross"
            or len(operands) != 2
            or item.input_roles != ("arg:0", "arg:1")
        ):
            return None
        shapes = [shape_of.get(operand, ()) for operand in operands]
        if any(
            not shape or shape[-1] != 3
            or rank_of.get(operand, len(shape)) != len(shape)
            or dtype_of.get(operand) != "float64"
            for operand, shape in zip(operands, shapes, strict=True)
        ):
            return None
        return static_trailing_cross_shape(
            *shapes, component_axis_from_left=attributes.get("component_axis_from_left", False),
        )

    def planned_contraction_shape(item: PlanLine) -> tuple[int, ...] | None:
        attributes = dict(item.attributes)
        operands = semantic_input_ids(item)
        if (
            str(item.opcode).casefold() != "einsum"
            or attributes.get("tensor_geometry") != "trailing_contraction"
            or len(operands) != 2
            or item.input_roles != ("arg:1", "arg:2")
        ):
            return None
        shapes = [shape_of.get(operand, ()) for operand in operands]
        if any(
            not shape or rank_of.get(operand, len(shape)) != len(shape)
            or dtype_of.get(operand) != "float64"
            for operand, shape in zip(operands, shapes, strict=True)
        ):
            return None
        return static_trailing_einsum_shape(attributes.get("equation"), *shapes)

    def source_result_class(value_id: int) -> str | None:
        """Read the source class through this value's exact identity edges."""

        if lexical_read_scope is None:
            return None
        from .concordance_declarations import CANONICAL_VALUE, SOURCE_VALUE_CLASS

        book = current_identity_book()
        fork_ref = book.latest_ref(
            CANONICAL_VALUE, (tuple(lexical_read_scope), int(value_id)),
        )
        if fork_ref is None:
            return None
        origins = tuple(
            source
            for source, _stage in book.edges_into(fork_ref)
            if source.page.name == CANONICAL_VALUE.name
            and isinstance(source.row, tuple)
            and len(source.row) == 2
            and int(source.row[1]) == int(value_id)
        )
        if len(origins) != 1:
            return None
        source_classes = []
        for target, _stage in book.edges_out_of(origins[0]):
            if not (
                target.page.name == SOURCE_VALUE_CLASS.name
                and isinstance(target.row, tuple)
                and len(target.row) == 2
                and int(target.row[1]) == int(value_id)
            ):
                continue
            fact = book.page(SOURCE_VALUE_CLASS).latest(target.row)
            if isinstance(fact, tuple) and fact:
                source_classes.append(str(fact[0]))
        concordant_classes = tuple(dict.fromkeys(source_classes))
        return concordant_classes[0] if len(concordant_classes) == 1 else None

    def authored_scalar_result_dtype(value_id: int) -> str | None:
        """Preserve the declared scalar ABI only for its exact source class."""

        dtype = source_dtype_of.get(int(value_id))
        if (
            shape_of.get(int(value_id), ()) == ()
            and rank_of.get(int(value_id), 0) == 0
            # uint64/int128: the width of a proven interval
            # (``source_int_range_concordance``) beyond int64.
            and dtype in {
                "int", "int32", "int64", "i32", "i64", "uint64", "int128",
            }
            and source_result_class(int(value_id)) == "builtins.int"
        ):
            return str(dtype)
        return None

    def integer_literal_dtype(value_id: int, literal: int) -> str:
        """Use an exact annotated carrier; otherwise keep Python's domain."""
        from .concordance_declarations import ANNOTATION_DECLARATION, VALUE_TYPE_ABI
        from ..transmogrifier.dtype_layout import (
            python_int_literal_dtype, source_annotation_dtype, resolve,
        )

        if lexical_read_scope is not None:
            book = current_identity_book()
            abi = book.page(VALUE_TYPE_ABI).latest(
                (tuple(lexical_read_scope), int(value_id)),
            )
            arms = tuple(getattr(abi, "physical_alternatives", ()))
            if len(arms) == 1:
                arm = arms[0]
                if (arm.storage == "scalar" and arm.rank == 0 and not arm.shape
                        and arm.dtype == source_dtype_of.get(int(value_id))):
                    for cell in arm.source_cells:
                        if cell.page != ANNOTATION_DECLARATION:
                            continue
                        declaration = book.page(ANNOTATION_DECLARATION).cell(cell.row, cell.column)
                        width = source_annotation_dtype(declaration.annotation)
                        layout = resolve(width) if width is not None else None
                        if width != arm.dtype or layout is None or layout.kind not in {"int", "uint"}:
                            continue
                        bits = layout.byte_size * 8
                        lower = -(1 << (bits - 1)) if layout.kind == "int" else 0
                        upper = (1 << (bits - (1 if layout.kind == "int" else 0))) - 1
                        if not lower <= literal <= upper:
                            raise ValueError(f"source integer literal {literal} does not fit declared {width}")
                        return str(width)
        return python_int_literal_dtype(literal)

    def scalar_cast_result_dtype(opcode: str, value_id: int | None) -> str:
        """The width of a scalar cast's result: its declaration, else the class.

        Program: GLSL ``float rand01(inout uint s)`` read as ``held:
        'float32' = float(s & mask)``.  Wrong record: the cast took the
        class's table width (``float`` -> float64), so the division over it
        ran in float64 and only the boundary rounded to float32, one ulp off
        the shader.  Rule: a cast whose result is the value of an annotated
        fixed-width local of the cast's kind -- its one VALUE_TYPE_ABI arm
        citing that ANNOTATION_DECLARATION -- converts to the declared
        width; the table width is the default only without one.
        """

        default = scalar_cast_dtypes[opcode]
        if value_id is None or lexical_read_scope is None:
            return default
        from .concordance_declarations import ANNOTATION_DECLARATION, VALUE_TYPE_ABI
        from ..transmogrifier.dtype_layout import resolve, source_annotation_dtype

        default_layout = resolve(default)
        book = current_identity_book()
        abi = book.page(VALUE_TYPE_ABI).latest(
            (tuple(lexical_read_scope), int(value_id)),
        )
        arms = tuple(getattr(abi, "physical_alternatives", ()))
        if default_layout is None or len(arms) != 1:
            return default
        arm = arms[0]
        if arm.storage != "scalar" or arm.rank != 0 or arm.shape:
            return default
        for cell in arm.source_cells:
            if cell.page != ANNOTATION_DECLARATION:
                continue
            declaration = book.page(ANNOTATION_DECLARATION).cell(cell.row, cell.column)
            width = source_annotation_dtype(declaration.annotation)
            layout = resolve(width) if width is not None else None
            if width == arm.dtype and layout is not None and (
                layout.kind == default_layout.kind
                or {layout.kind, default_layout.kind} <= {"int", "uint"}
            ):
                return str(width)
        return default

    # An authored Python scalar literal is a weak operand: it names a value,
    # not an element width, so beside a typed float operand it does not widen
    # the result (``float32 * 2.0`` is float32, as in the eager lane).
    weak_literal_ids = {
        int(item.outputs[0])
        for item in region.items
        if isinstance(item, PlanLine)
        and item.outputs
        and str(item.opcode).casefold() in {"const", "constant"}
        and isinstance(
            dict(item.attributes).get("value"), (bool, int, float)
        )
    }
    def promoted_float_dtype(value_ids: tuple[int, ...]) -> str | None:
        """The widest float width the non-literal operands declare, if any.

        The declared promotion rule is the precision layer's: the wider
        element type wins (``topological_reducer._widest_element``).  Python's
        ``float`` is binary64 here, not that table's ``float32`` alias.
        """

        from ..common.tensors.topological_reducer import _widest_element

        return _widest_element(*(
            {"float": "float64"}.get(spelling, spelling)
            for value_id in value_ids
            if int(value_id) not in weak_literal_ids
            for spelling in (str(dtype_of.get(int(value_id)) or ""),)
        ))

    def promoted_numeric_dtype(value_ids: tuple[int, ...]) -> str | None:
        candidates = {
            str(dtype_of.get(int(value_id)) or "")
            for value_id in value_ids
        }
        if candidates.intersection({
            "float", "float16", "float32", "float64", "double",
            "f16", "f32", "f64",
        }):
            return promoted_float_dtype(value_ids) or python_float_result_dtype(
                dtype_of.get(int(value_id)) for value_id in value_ids
            )
        from ..transmogrifier.dtype_layout import (
            common_integer_dtype, resolve as resolve_dtype,
        )

        layouts = tuple(resolve_dtype(dtype) for dtype in candidates)
        kinds = {
            layout.kind for layout in layouts if layout is not None
        }
        if "int" in kinds and "uint" in kinds:
            return common_integer_dtype(candidates)
        # Program: the Token Orchard digest ``(d * 1000003 + p + 7) % M``
        # with ``p`` an ``array("Q")`` row.  Wrong record: ``d * 1000003 +
        # p`` was int128 but, with no interval proving the sum (``p`` has
        # none), ``... + 7`` fell to the int64 law below and the result was
        # truncated to 64 bits with no finding (C and LLVM, silently).
        # Rule: an operand wider than 64 bits joins by exact value domain.
        if any(
            layout is not None and layout.kind in {"int", "uint"}
            and int(layout.byte_size) > 8
            for layout in layouts
        ):
            return common_integer_dtype(tuple(
                dtype for dtype, layout in zip(candidates, layouts)
                if layout is not None
            ))
        # Preserve the incumbent same-signed source result rules. The new
        # common-domain join is needed when a signed and unsigned source
        # operand meet; it does not replace the established int32/int64 law.
        if candidates.intersection({"int64", "i64"}):
            return "int64"
        if candidates.intersection({"int", "int32", "i32"}):
            return "int"
        if candidates == {"bool"}:
            return "bool"
        return None

    def modulus_result_dtype(item: PlanLine, promoted: str) -> str:
        """``a % b`` of integers lies in ``b``'s domain.

        Python's remainder has the divisor's sign and a smaller magnitude,
        so it is a value of the divisor's layout.  Program: the Token
        Orchard digest ``(... ) % 4611686018427387847`` whose dividend is
        int128 wide: the remainder is int64, as the digest's next step
        (and the program's int64 result ABI) holds it.  Only a promotion
        beyond 64 bits is narrowed back; the established laws stand.
        """

        from ..transmogrifier.dtype_layout import resolve as resolve_dtype

        layout = resolve_dtype(promoted)
        if layout is None or layout.kind not in {"int", "uint"} or int(
            layout.byte_size
        ) <= 8:
            return promoted
        roles = tuple(str(role).casefold() for role in item.input_roles)
        if len(roles) != len(item.inputs) or "rhs" not in roles:
            return promoted
        divisor = dtype_of.get(int(item.inputs[roles.index("rhs")]))
        divisor_layout = resolve_dtype(divisor)
        if (
            divisor_layout is None
            or divisor_layout.kind not in {"int", "uint"}
            or int(divisor_layout.byte_size) > 8
        ):
            return promoted
        return str(divisor)

    # Refine permissive graph-domain defaults using authored scalar operator
    # semantics before constructing any SSAValue.  Iterate because a chain
    # such as int(record[index]) -> min -> shift must carry the corrected
    # integer width through every intermediate, independent of node order.
    dtype_preserving_ops = REGION_DTYPE_PRESERVING_OPS
    projection_ops = {
        "indexed", "getitem", "get_item", "subscript", "load",
    }
    for _ in range(max(1, len(region.items))):
        changed = False
        for item in region.items:
            if not isinstance(item, PlanLine) or not item.outputs:
                continue
            output_id = int(item.outputs[0])
            opcode = str(item.opcode).casefold()
            inferred: str | None = None
            declared_columns = tuple(
                dict(item.attributes).get("sequence_column_dtypes") or ()
            )
            if declared_columns and str(declared_columns[0]) not in {
                "", "None", "unknown",
            }:
                # The line produces a sequence HANDLE whose row contract is
                # declared on it (a record field's table storage: the
                # reducer stamps ``sequence_column_dtypes`` from the class
                # field contract on the field's GetAttr and its seeded
                # pre-branch state).  The handle's storage dtype is its
                # column-0 dtype, as ``_sequence_descriptor`` and the
                # sequence-program entry type an arena.  Without this the
                # handle fell to the ``float64`` default below: orbital
                # ``step_with_dt_control_used``, region 80, ``getattr
                # unresolved_report`` (contract ``token: int64``) -> 518
                # typed float64, overriding the int64 arena the builder had
                # declared, while every callee formal for the same arena
                # stayed int64 -- "10 incompatible final physical call
                # inputs; storage types are immutable".
                inferred = str(declared_columns[0])
            elif opcode in {"const", "constant"}:
                literal = dict(item.attributes).get("value")
                if isinstance(literal, int) and not isinstance(literal, bool):
                    inferred = integer_literal_dtype(output_id, literal)
                else:
                    inferred = (
                        "bool" if isinstance(literal, bool)
                        else "float64" if isinstance(literal, float)
                        else None
                    )
            elif opcode in predicate_ops:
                inferred = "bool"
            elif opcode in integer_result_ops:
                inferred = "int64"
            elif opcode in scalar_cast_dtypes:
                inferred = scalar_cast_result_dtype(opcode, output_id)
            elif opcode == "bitcast":
                # A bit reinterpretation's result is its declared type.
                inferred = str(dict(item.attributes)["target_dtype"])
            elif opcode in {"truediv", "div"}:
                # True division is floating: the operands' widest declared
                # float width; over integral operands, Python's float.
                inferred = (
                    promoted_float_dtype(semantic_input_ids(item))
                    or python_float_result_dtype(
                        dtype_of.get(int(value_id))
                        for value_id in semantic_input_ids(item)
                    )
                )
            elif opcode == "cross":
                cross_shape = planned_cross_shape(item)
                if cross_shape is not None:
                    shape_of[output_id] = cross_shape
                    rank_of[output_id] = len(cross_shape)
                    inferred = "float64"
            elif opcode == "einsum":
                einsum_shape = planned_contraction_shape(item)
                if einsum_shape is not None:
                    shape_of[output_id] = einsum_shape
                    rank_of[output_id] = len(einsum_shape)
                    inferred = "float64"
            elif opcode in dtype_preserving_ops:
                inferred = (
                    authored_scalar_result_dtype(output_id)
                    or promoted_numeric_dtype(semantic_input_ids(item))
                )
                if opcode == "mod" and inferred is not None:
                    inferred = modulus_result_dtype(item, inferred)
            elif opcode in projection_ops and not dict(item.attributes).get(
                "aggregate_member_read"
            ):
                # A member read of a keyed lookup's tuple result keeps its
                # member's class (``aggregate_member_read``); the base's
                # class is the lookup's handle, not any member's.
                sources = semantic_input_ids(item)
                inferred = (
                    None if not sources else dtype_of.get(int(sources[0]))
                )
            if inferred is not None and dtype_of.get(output_id) != inferred:
                dtype_of[output_id] = inferred
                changed = True
        if not changed:
            break

    for item in region.items:
        if not isinstance(item, PlanLine):
            continue
        opcode = str(item.opcode).casefold()
        if item.outputs and opcode in {"const", "constant"}:
            literal = dict(item.attributes).get("value")
            if isinstance(literal, bool):
                dtype_of[int(item.outputs[0])] = "bool"
            elif isinstance(literal, int):
                dtype_of[int(item.outputs[0])] = integer_literal_dtype(
                    int(item.outputs[0]), literal,
                )
            elif isinstance(literal, float):
                dtype_of[int(item.outputs[0])] = "float64"
            elif literal is Ellipsis or isinstance(literal, slice):
                # A basic-index literal is metadata for the access it feeds:
                # a handle, never an element type (the planner records the
                # same ``opaque_ref`` for it).
                dtype_of[int(item.outputs[0])] = "opaque_ref"
        if item.outputs and opcode in predicate_ops:
            dtype_of[int(item.outputs[0])] = "bool"
        elif item.outputs and opcode in integer_result_ops:
            dtype_of[int(item.outputs[0])] = "int64"
        elif item.outputs and opcode in scalar_cast_dtypes:
            dtype_of[int(item.outputs[0])] = scalar_cast_result_dtype(
                opcode, int(item.outputs[0]),
            )
        elif item.outputs and opcode == "bitcast":
            dtype_of[int(item.outputs[0])] = str(
                dict(item.attributes)["target_dtype"]
            )
        if opcode == "getelementptr":
            # Only repository address arithmetic requires integer indices.
            # High-level Indexed/IndexedStore may be a dictionary lookup whose
            # key retains any authored type and is lowered through a table.
            index_inputs = item.inputs[1:]
            for value_id in index_inputs:
                dtype_of[int(value_id)] = "int64"

    def value(value_id: int) -> SSAValue:
        value_id = int(value_id)
        existing = values.get(value_id)
        if existing is not None:
            return existing
        if value_id not in dtype_of:
            occurrences = tuple(
                (
                    str(item.opcode),
                    tuple(map(int, item.outputs)),
                    semantic_input_ids(item),
                )
                for item in region.items
                if isinstance(item, PlanLine)
                and value_id in {
                    *map(int, item.outputs),
                    *semantic_input_ids(item),
                }
            )
            raise ValueError(
                f"region value {value_id} has no settled dtype in the "
                "region's value records: "
                f"function={function_scope!r} scope={lexical_read_scope!r} "
                f"region={region.name!r} captures={region.captures!r} "
                f"occurrences={occurrences!r} "
                f"recorded={tuple(sorted(dtype_of))!r}"
            )
        made = SSAValue(
            value_id,
            dtype=dtype_of[value_id],
            shape=shape_of.get(value_id, ()),
            accounting={
                "program_abi_rank": rank_of[value_id],
                "program_abi_storage": "span",
            } if rank_of.get(value_id, 0) > len(
                shape_of.get(value_id, ())
            ) else {},
        )
        view = view_of.get(value_id)
        if view is not None and tuple(made.shape) == view[1]:
            made.accounting = {
                **dict(made.accounting or {}),
                "ssa_storage_view": {
                    "storage_value_id": view[0],
                    "view_shape": view[1],
                    "operation": view[2],
                },
            }
        values[value_id] = made
        return made

    values: dict[int, SSAValue] = {}
    def fresh_like(result: SSAValue, *, shape=None) -> SSAValue:
        from .concordance_declarations import CANONICAL_VALUE

        source = (
            None if lexical_read_scope is None else
            current_identity_book().latest_ref(
                CANONICAL_VALUE, (tuple(lexical_read_scope), int(result.id)),
            )
        )
        from .concordance_declarations import (
            FRESH_LIKE, PLANNER_HIERARCHY, SSA_VALUE,
        )
        from .precompile_to_ssa import _function_root_cell, _mint_ssa_id

        book = current_identity_book()
        if source is None:
            # A value with no canonical cell (a planner synthesis) is fresh
            # LIKE the value it copies when that value has a row, else from
            # the function root, as the control builder's ``fresh_value``
            # mints with no more specific cell.  It was a bare counter id.
            source = (
                book.latest_ref(SSA_VALUE, (function_scope, int(result.id)))
                or _function_root_cell(book, function_scope)
            )
        component_shape = tuple(result.shape if shape is None else shape)
        # For einsum("j,ij->i", x, y) the product has the proved broadcast
        # shape (128, 3) even though the reduction returns (128,). The mint
        # recorded that product's shape but left its physical span absent.
        # Only the static tensor decompositions supply an explicit component
        # shape here. An omitted shape carries no new storage evidence.
        physical = None
        if shape is not None:
            physical = {
                "physical_dtype": result.dtype,
                "storage": "span" if component_shape else "scalar",
                "rank": len(component_shape),
            }
        value_id = _mint_ssa_id(
            book, function_scope, FRESH_LIKE, (source,),
            dtype=result.dtype, shape=component_shape,
            stage=PLANNER_HIERARCHY, physical=physical,
        )
        made = SSAValue(
            value_id,
            dtype=result.dtype,
            shape=component_shape,
            accounting=dict(result.accounting or {}) if shape is None else {},
        )
        values[value_id] = made
        return made

    def cast_integer_operand(
        item: PlanLine, source_position: int, operand: SSAValue,
        target_dtype: str,
    ) -> SSAValue:
        """Convert one scalar operand to its exact common integer domain."""

        from .concordance_declarations import (
            CANONICAL_VALUE, CONTROL_CAST, PLANNER_HIERARCHY, SSA_VALUE,
        )
        from .identity_concordance import ConcordanceRefusal, current_identity_book
        from .precompile_to_ssa import _mint_ssa_id

        book = current_identity_book()
        source = (
            None if lexical_read_scope is None else
            book.latest_ref(
                CANONICAL_VALUE,
                (tuple(lexical_read_scope), int(operand.id)),
            )
        )
        if source is None:
            source = book.latest_ref(
                SSA_VALUE, (function_scope, int(operand.id)),
            )
        if source is None:
            raise ConcordanceRefusal(
                "planner integer widening cannot name the exact operand "
                f"identity for SSA value {operand.id}"
            )
        cast_id = _mint_ssa_id(
            book, function_scope, CONTROL_CAST, (source,),
            dtype=str(target_dtype), shape=tuple(operand.shape),
            stage=PLANNER_HIERARCHY,
        )
        converted = SSAValue(
            cast_id, dtype=str(target_dtype), shape=tuple(operand.shape),
            accounting={},
        )
        values[cast_id] = converted
        instructions.append(Instr(
            "Cast", [operand], converted,
            arg_roles=["operand"],
            attributes={
                "source_operator": str(item.opcode),
                "target_dtype": str(target_dtype),
            },
        ))
        fork_operand_read(item, source_position, converted, "operand", operand)
        return converted

    def fork_operand_read(
        item: PlanLine, source_position: int, consumer: SSAValue,
        role: str, operand: SSAValue,
    ) -> None:
        """Carry one authored operand occurrence into its binary expansion.

        ``total = min(total, upper, lower)`` in a retained loop used to
        mint the first Min without the read of ``total`` at its new ``left``
        position.  The region feed then named a consumer with no lexical
        binding row.  A fold/clamp operand keeps the exact PlanLine read
        through an OperandFork, even when the emitted consumer is synthetic.
        """
        if lexical_read_scope is None or len(item.inputs) != len(item.input_roles):
            return
        from ..common.tensors.topological_reducer import _operand_positions
        from .concordance_declarations import (
            CONSUMER_OPERAND, IDENTITY_TRANSITION, LEXICAL_READ_BINDING,
            OPERAND_FORK, OPERAND_POSITION, OperandFork,
        )
        from .identity_concordance import Derived, Mode, Novel

        scope = tuple(lexical_read_scope)
        positions = tuple(
            (source_role, ordinal)
            for source_role, ordinal, _parent in _operand_positions(
                zip(item.inputs, item.input_roles)
            )
            if str(source_role).casefold() not in {
                "callee", "func", "function", "definition",
                "operator", "operator_reference",
            }
        )
        source_role, ordinal = positions[source_position]
        source_row = (scope, int(item.outputs[0]), source_role, ordinal)
        book = current_identity_book()
        read = book.latest_ref(LEXICAL_READ_BINDING, source_row)
        if read is None:
            return
        fact = book.page(LEXICAL_READ_BINDING).latest(source_row)
        if not isinstance(fact, str):
            return
        row = (scope, int(consumer.id), role, 0)
        fork = book.post(
            IDENTITY_TRANSITION, row,
            OperandFork("plan_binary_scalar_expansion", *source_row[1:]),
            stage=OPERAND_POSITION,
            provenance=Novel(OPERAND_FORK, (read,)), mode=Mode.REVISE,
        )
        binding = book.post(
            LEXICAL_READ_BINDING, row, fact, stage=OPERAND_POSITION,
            provenance=Derived((fork, read)), mode=Mode.REVISE,
        )
        operand_row = (scope, int(consumer.id), int(operand.id))
        previous = book.page(CONSUMER_OPERAND).latest(operand_row) or ()
        book.post(
            CONSUMER_OPERAND, operand_row,
            tuple(dict.fromkeys((*previous, (role, 0)))),
            stage=OPERAND_POSITION, provenance=Derived((binding, fork)),
            mode=Mode.REVISE,
        )

    instructions = []
    for item in region.items:
        if not isinstance(item, PlanLine):
            raise ValueError(
                f"{region.name!r} is not a flat operator region"
            )
        result = (
            value(int(item.outputs[0]))
            if len(item.outputs) == 1 else None
        )
        # A Python identity replacement is already the call's graph-native
        # meaning.  Its callable/definition input is provenance, not runtime
        # data.  Keep this distinction explicit through argument roles instead
        # of teaching each backend that ``float`` (or every future identity)
        # happens to carry a CPython function object in operand zero.
        paired_inputs = tuple(zip(item.inputs, item.input_roles))
        if len(item.input_roles) == len(item.inputs):
            semantic_inputs = semantic_input_ids(item)
            semantic_roles = tuple(
                str(role)
                for _value_id, role in paired_inputs
                if str(role).casefold() not in {
                    "callee", "func", "function", "definition",
                    "operator", "operator_reference",
                }
            )
        else:
            semantic_inputs = tuple(int(value_id) for value_id in item.inputs)
            semantic_roles = tuple(str(role) for role in item.input_roles)

        # A named intrinsic's source pair is structural. Its exact aggregate
        # layout is the cause of the two numerical results in this region.
        # Preserve the pair as one SSA aggregate Call and materialize the
        # source-owned projections through ordinary GEP/Load instructions.
        if len(item.outputs) > 1:
            from .concordance_declarations import (
                ADDRESS, CONTROL_CONST, PLANNER_HIERARCHY,
                REGION_CALL_RESULT, SOURCE_AGGREGATE_LAYOUT,
            )
            from .precompile_to_ssa import _mint_ssa_id

            proof = tuple(dict(item.attributes).get(
                "intrinsic_named_result_proof", (),
            ))
            layout_cells = tuple(
                cell for cell in proof
                if cell.page == SOURCE_AGGREGATE_LAYOUT
            )
            if len(layout_cells) != 1:
                raise ValueError(
                    f"{item.opcode!r} has no exact named aggregate layout"
                )
            layout = current_identity_book().page(
                SOURCE_AGGREGATE_LAYOUT
            ).cell(layout_cells[0].row, layout_cells[0].column)
            if tuple(int(member.value_id) for member in layout.members) != tuple(
                map(int, item.outputs)
            ):
                raise ValueError(
                    f"{item.opcode!r} named aggregate outputs disagree with layout"
                )
            aggregate_id = _mint_ssa_id(
                current_identity_book(), function_scope,
                REGION_CALL_RESULT, (layout_cells[0],),
                dtype="ssa.aggregate", shape=(), stage=PLANNER_HIERARCHY,
            )
            aggregate = SSAValue(aggregate_id, "ssa.aggregate", ())
            operands = [value(value_id) for value_id in semantic_inputs]
            attributes = dict(item.attributes)
            attributes["output_ids"] = tuple(map(int, item.outputs))
            attributes["result_convention"] = "ssa.aggregate"
            instructions.append(Instr(
                str(item.opcode), operands, aggregate,
                arg_roles=list(semantic_roles), attributes=attributes,
            ))
            for position, output_id in enumerate(item.outputs):
                index_id = _mint_ssa_id(
                    current_identity_book(), function_scope,
                    CONTROL_CONST, (layout_cells[0],),
                    dtype="int32", shape=(), stage=PLANNER_HIERARCHY,
                )
                index = SSAValue(index_id, "int32", ())
                address_id = _mint_ssa_id(
                    current_identity_book(), function_scope,
                    ADDRESS, (layout_cells[0],),
                    dtype="ptr", shape=(), stage=PLANNER_HIERARCHY,
                )
                address = SSAValue(address_id, "ptr", ())
                instructions.extend((
                    Instr("Const", [], index, attributes={"value": position}),
                    Instr("GetElementPtr", [aggregate, index], address,
                          attributes={"aggregate_index": position}),
                    Instr("Load", [address], value(int(output_id))),
                ))
            continue

        opcode = str(item.opcode)
        attributes = dict(item.attributes)
        if opcode.casefold() == "einsum" and planned_contraction_shape(item) is not None:
            from ..common.tensors.abstraction import AbstractTensor

            left, right = (value(value_id) for value_id in semantic_inputs)
            product = fresh_like(
                result, shape=AbstractTensor.broadcast_shapes(left.shape, right.shape),
            )
            instructions.append(Instr(
                "Mul", [left, right], product,
                arg_roles=["left", "right"],
                attributes={"source_operator": "einsum"},
            ))
            fork_operand_read(item, 0, product, "left", left)
            fork_operand_read(item, 1, product, "right", right)
            instructions.append(Instr(
                "sum", [product], result,
                attributes={"tensor_candidate": "sum", "dim": -1,
                            "source_operator": "einsum"},
            ))
            continue
        if opcode.casefold() == "cross" and planned_cross_shape(item) is not None:
            from ..common.tensors.linalg import CROSS_COMPONENT_PAIRS

            operands = [value(value_id) for value_id in semantic_inputs]
            components = []
            for position, operand in enumerate(operands):
                selected = []
                for component_index in range(3):
                    component = fresh_like(result, shape=operand.shape[:-1])
                    axes = tuple(
                        (tuple(range(extent)), False)
                        for extent in operand.shape[:-1]
                    ) + (((component_index,), True),)
                    instructions.append(Instr(
                        "Indexed", [operand], component, arg_roles=["base"],
                        attributes={
                            "basic_index_axes": axes,
                            "basic_index_source_shape": tuple(operand.shape),
                            "tensor_candidate": "basic_index",
                            "source_operator": "cross",
                        },
                    ))
                    fork_operand_read(item, position, component, "base", operand)
                    selected.append(component)
                components.append(selected)
            left, right = components
            products = []
            for i, j in CROSS_COMPONENT_PAIRS:
                positive = fresh_like(result, shape=result.shape[:-1])
                negative = fresh_like(result, shape=result.shape[:-1])
                component = fresh_like(result, shape=result.shape[:-1])
                instructions.extend((
                    Instr("Mul", [left[i], right[j]], positive),
                    Instr("Mul", [left[j], right[i]], negative),
                    Instr("Sub", [positive, negative], component),
                ))
                products.append(component)
            instructions.append(Instr(
                "stack", products, result,
                attributes={"tensor_candidate": "stack", "dim": -1,
                            "source_operator": "cross"},
            ))
            continue
        if opcode.casefold() in scalar_cast_dtypes:
            attributes.setdefault("source_operator", opcode)
            attributes.setdefault(
                "target_dtype", scalar_cast_result_dtype(
                    opcode.casefold(),
                    int(item.outputs[0]) if item.outputs else None,
                )
            )
            opcode = "Cast"
        elif (
            attributes.get("python_replacement_kind") == "operator"
            and (attributes.get("python_identity_program") or {}).get("steps", ({},))[0].get("operator") == "to_dtype"
            and attributes.get("target_dtype")
        ):
            # A named, typed value conversion uses the same SSA cast as
            # builtin scalar conversions, with its declared destination width.
            opcode = "Cast"
        elif opcode.casefold() == "bitcast":
            # Same-width reinterpretation: the repository ``BitCast``, which
            # each backend emits natively (LLVM ``bitcast``, C ``memcpy``,
            # GLSL ``floatBitsToUint``); never a value ``Cast``.
            opcode = "BitCast"
        elif opcode.casefold() == "tensor":
            # AbstractTensor.tensor(x) is the general ensure-type idiom.  Once
            # x reaches typed repository SSA, normalization is represented by
            # a same-value cast carrying the schema promise; target code does
            # not reconstruct or invoke a Python object.
            attributes.setdefault("source_operator", opcode)
            tensor_output = int(item.outputs[0]) if item.outputs else -1
            if tensor_output not in dtype_of:
                raise ValueError(
                    f"tensor() output value {tensor_output} has no settled "
                    "dtype in the region's value records"
                )
            attributes.setdefault("target_dtype", dtype_of[tensor_output])
            opcode = "Cast"
        elif opcode == "const":
            # A plan line the planner folded to a literal (``0.5 * step`` of
            # an unrolled loop, ``structural_specialization``) is the SSA
            # constant, spelled ``Const`` like every other constant the
            # lowering emits.  The lowercase graph op reached the LLVM
            # emitter as "operation has no repository LLVM emission".
            opcode = "Const"

        scalar_spelling = TENSOR_OPERATION_SCALAR_SPELLING
        is_scalar = (
            result is not None
            and max(
                len(tuple(result.shape)),
                int((result.accounting or {}).get("program_abi_rank", 0)),
            ) == 0
            and all(
                max(
                    len(tuple(shape_of.get(int(value_id), ()))),
                    int(rank_of.get(int(value_id), 0)),
                ) == 0
                for value_id in semantic_inputs
            )
        )
        semantic_opcode = str(
            attributes.get("tensor_operation")
            or attributes.get("tensor_candidate")
            or opcode
        )
        if is_scalar and semantic_opcode.casefold() in scalar_spelling:
            opcode = scalar_spelling[semantic_opcode.casefold()]

        # Python's variadic min/max and the tensor clamp convenience are
        # ordinary binary SSA folds.  Decomposing them here keeps evaluation
        # order and data dependencies visible, and gives every backend the
        # same primitive program instead of four bespoke builtin handlers.
        fold_opcode = {"max": "Max", "min": "Min"}.get(
            semantic_opcode.casefold()
        )
        if is_scalar and fold_opcode is not None and len(semantic_inputs) >= 2:
            scalar_attributes = {
                key: value
                for key, value in attributes.items()
                if key not in {
                    "callee", "lowered_from", "tensor",
                    "tensor_candidate", "tensor_operation",
                }
            }
            operands = [value(value_id) for value_id in semantic_inputs]
            accumulator = operands[0]
            for position, operand in enumerate(operands[1:], 1):
                fold_result = (
                    result if position == len(operands) - 1
                    else fresh_like(result)
                )
                instructions.append(Instr(
                    fold_opcode,
                    [accumulator, operand],
                    fold_result,
                    arg_roles=["left", "right"],
                    attributes={
                        **scalar_attributes,
                        "source_operator": semantic_opcode,
                    },
                ))
                if position == 1:
                    fork_operand_read(item, 0, fold_result, "left", accumulator)
                fork_operand_read(item, position, fold_result, "right", operand)
                accumulator = fold_result
            continue
        if is_scalar and opcode.casefold() == "clamp" and len(semantic_inputs) == 3:
            operand, lower, upper = (
                value(value_id) for value_id in semantic_inputs
            )
            bounded_below = fresh_like(result)
            instructions.append(Instr(
                "Max", [operand, lower], bounded_below,
                arg_roles=["operand", "lower"],
                attributes={**attributes, "source_operator": opcode},
            ))
            fork_operand_read(item, 0, bounded_below, "operand", operand)
            fork_operand_read(item, 1, bounded_below, "lower", lower)
            instructions.append(Instr(
                "Min", [bounded_below, upper], result,
                arg_roles=["operand", "upper"],
                attributes={**attributes, "source_operator": opcode},
            ))
            fork_operand_read(item, 2, result, "upper", upper)
            continue

        # A tensor ``clamp`` / ``clamp_min`` / ``clamp_max`` is the same two
        # binary folds the scalar clamp above is, in the same order the
        # repository's own C backend applies them (``clamp_`` is ``maximum``
        # with the lower bound, then ``minimum`` with the upper;
        # ``clamp_min_`` / ``clamp_max_`` are one of the two).  Spelled as
        # ``Max`` / ``Min`` they reach the tensor lowering as the catalogued
        # binary kernels (``binary_double`` / ``binary_scalar_double``) that
        # ``maximum`` / ``minimum`` already use; there is no clamp kernel.
        # A bound is named by its argument role (``kw:min`` / ``kw:max`` or
        # the positional ``arg:0`` / ``arg:1``); an absent bound has no input.
        clamp_bounds = None
        if semantic_opcode.casefold() in {"clamp", "clamp_min", "clamp_max"}:
            roles = tuple(role.casefold() for role in semantic_roles)
            tensor_position = next(
                (index for index, role in enumerate(roles)
                 if role in {"operand", "value", "self", "receiver", "base"}),
                0,
            )
            lower_position = upper_position = None
            kind = semantic_opcode.casefold()
            for index, role in enumerate(roles):
                if index == tensor_position:
                    continue
                if role == "kw:min" or (
                    kind == "clamp_min" and role in {"arg:0", "kw:min_val"}
                ) or (kind == "clamp" and role == "arg:0"):
                    lower_position = index
                elif role == "kw:max" or (
                    kind == "clamp_max" and role in {"arg:0", "kw:max_val"}
                ) or (kind == "clamp" and role == "arg:1"):
                    upper_position = index
            if (lower_position is not None or upper_position is not None)                     and len(semantic_inputs) == 1 + (
                        (lower_position is not None) + (upper_position is not None)
                    ):
                clamp_bounds = (tensor_position, lower_position, upper_position)
        if clamp_bounds is not None:
            tensor_position, lower_position, upper_position = clamp_bounds
            clamp_attributes = {
                key: attribute for key, attribute in attributes.items()
                if key not in {
                    "callee", "lowered_from", "tensor", "tensor_candidate",
                    "tensor_operation", "min", "max", "min_val", "max_val",
                }
            }
            operand = value(semantic_inputs[tensor_position])
            steps = [
                (fold, position, role_name)
                for fold, position, role_name in (
                    ("Max", lower_position, "lower"),
                    ("Min", upper_position, "upper"),
                )
                if position is not None
            ]
            accumulator = operand
            for step, (fold, position, role_name) in enumerate(steps):
                bound = value(semantic_inputs[position])
                fold_result = (
                    result if step == len(steps) - 1 else fresh_like(result)
                )
                instructions.append(Instr(
                    fold, [accumulator, bound], fold_result,
                    arg_roles=["operand", role_name],
                    attributes={
                        **clamp_attributes, "source_operator": semantic_opcode,
                    },
                ))
                if step == 0:
                    fork_operand_read(
                        item, tensor_position, fold_result, "operand", accumulator,
                    )
                fork_operand_read(item, position, fold_result, role_name, bound)
                accumulator = fold_result
            continue

        operands = [value(value_id) for value_id in semantic_inputs]
        if len(semantic_inputs) == 2 and (
            opcode.casefold() in {"lt", "le", "gt", "ge", "eq", "ne"}
            or opcode.casefold() in dtype_preserving_ops
        ):
            from ..transmogrifier.dtype_layout import (
                common_integer_dtype, resolve as resolve_dtype,
            )

            input_dtypes = tuple(
                str(dtype_of.get(int(value_id)) or "")
                for value_id in semantic_inputs
            )
            # The two-intern span path produces a scalar Add with an exact
            # ``()`` value-shape row but no separate rank row for that
            # intermediate.  Requiring a rank row suppressed the proven
            # int64/uint64 common-domain Casts and left Gt mixed-typed.  The
            # explicit shape row establishes rank zero; a present conflicting
            # rank still refuses the integer conversion.
            scalar_integer_inputs = all(
                resolve_dtype(dtype) is not None
                and resolve_dtype(dtype).kind in {"int", "uint", "bool"}
                and dtype.casefold() != "opaque_ref"
                and int(value_id) in shape_of
                and shape_of.get(int(value_id), ()) == ()
                and rank_of.get(int(value_id), 0) == 0
                for value_id, dtype in zip(semantic_inputs, input_dtypes, strict=True)
            )
            common_dtype = (
                common_integer_dtype(input_dtypes)
                if scalar_integer_inputs else None
            )
            if common_dtype is not None:
                for position, (value_id, dtype) in enumerate(
                    zip(semantic_inputs, input_dtypes, strict=True)
                ):
                    layout = resolve_dtype(dtype)
                    if layout is not None and layout.name != common_dtype:
                        operands[position] = cast_integer_operand(
                            item, position, operands[position], common_dtype,
                        )

        instructions.append(Instr(
            opcode,
            operands,
            result,
            arg_roles=list(semantic_roles),
            attributes=attributes,
        ))
    # The operation's domain is recorded after the existing promotion law
    # and its explicit operand casts have run. In the real Vocabulary bool
    # offset specialization, atom_index += 1 has a bool source shape but an
    # int64 Add domain. The shape and physical views consume this exact
    # operation record, rather than choosing whichever dtype fits a callee.
    from .concordance_declarations import (
        CANONICAL_VALUE, OPERATOR_RESULT_TYPE, PLANNER_HIERARCHY, SSA_VALUE,
    )
    from .identity_concordance import Derived, Mode
    from ..transmogrifier.dtype_layout import resolve as resolve_dtype

    book = current_identity_book()
    domain_ops = (predicate_ops | integer_result_ops | dtype_preserving_ops
                  | {"truediv", "div", "cast"})
    authored_outputs = {
        int(output): str(item.opcode).casefold()
        for item in region.items if isinstance(item, PlanLine)
        for output in item.outputs
    }
    for instruction in instructions:
        result = instruction.res
        if result is None or int(result.id) not in authored_outputs:
            continue
        operation = authored_outputs[int(result.id)]
        if operation not in (domain_ops | scalar_cast_dtypes.keys()):
            continue
        layout = resolve_dtype(result.dtype)
        if (int(result.id) not in dtype_of or layout is None
                or layout.kind not in {"bool", "int", "uint", "float"}):
            continue
        if operation in (dtype_preserving_ops | {"truediv", "div"}) and any(
            (operand_layout := resolve_dtype(
                dtype_of.get(int(operand.id)) or getattr(
                    book.page(SSA_VALUE).latest((str(function_scope), int(operand.id))),
                    "dtype", None,
                )
            )) is None or operand_layout.kind not in {"bool", "int", "uint", "float"}
            for operand in instruction.args
        ):
            continue
        row = (str(function_scope), int(region.closure_id), str(region.name), int(result.id))
        claim = (operation, str(result.dtype))
        sources = []
        if lexical_read_scope is not None:
            cell = book.latest_ref(CANONICAL_VALUE, (tuple(lexical_read_scope), int(result.id)))
            if cell is not None:
                sources.append(cell)
        for operand in instruction.args:
            # A conversion's minted SSA identity is stronger than its source
            # spelling: it is the actual operand consumed by this operation.
            cell = book.latest_ref(SSA_VALUE, (str(function_scope), int(operand.id)))
            if cell is None and lexical_read_scope is not None:
                cell = book.latest_ref(CANONICAL_VALUE, (tuple(lexical_read_scope), int(operand.id)))
            if cell is not None:
                sources.append(cell)
        if not sources:
            from .precompile_to_ssa import _function_root_cell
            sources.append(_function_root_cell(book, str(function_scope)))
        incumbent = predicate_type_page.latest(row)
        if incumbent is not None and incumbent != claim:
            raise ValueError(
                "operator result-type concordance disagreement: "
                f"row={row!r}, incumbent={incumbent!r}, candidate={claim!r}"
            )
        operation_ref = book.post(
            OPERATOR_RESULT_TYPE, row, claim, stage=PLANNER_HIERARCHY,
            provenance=Derived(tuple(dict.fromkeys(sources))), mode=Mode.CONCORD,
        )
        # The graph's geometry and the operation's representation are views
        # of the same value. Follow the recorded operand-to-result edges;
        # equal numeric ids in another lexical fork are not an identity join.
        from .concordance_declarations import CELL_SET
        from .identity_concordance import (
            SHAPE_EDGE_PAGE, SHAPE_STATE_PAGE, record_shape_transformation,
            shape_transformation_state,
        )
        pending = list(sources)
        seen = set()
        shape_edges = {}
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            if source.page == CANONICAL_VALUE:
                # The storage-effects kernel's edge += 1 is planned from
                # read-scope fork 1 while its shape edge was recorded by
                # sibling fork 0. Both copy the same exact original cell.
                # Traverse only recorded copy relations, never a matching
                # spelling/id in an independently owned scope.
                pending.extend(parent for parent, edge_stage in book.edges_into(source)
                               if parent.page == CANONICAL_VALUE
                               and parent.row[1] == source.row[1]
                               and edge_stage.name == "read_scope_fork")
                for edge, _stage in book.edges_out_of(source):
                    if (edge.page == CANONICAL_VALUE and edge.row[1] == source.row[1]
                            and _stage.name == "read_scope_fork"):
                        pending.append(edge)
                    if edge.page != SHAPE_EDGE_PAGE:
                        continue
                    target_scope, target_id, _scope, _value, _stage, edge_op, _role = edge.row
                    if (target_id == int(result.id) and str(edge_op).casefold() == operation
                            and (shape_scope is None or target_scope == tuple(shape_scope))):
                        shape_edges.setdefault((target_scope, target_id), []).append(edge)
            elif source.page in {SSA_VALUE, CELL_SET}:
                pending.extend(parent for parent, _stage in book.edges_into(source))
        if len(shape_edges) > 1:
            from .identity_concordance import ConcordanceRefusal
            raise ConcordanceRefusal(
                f"operation domain has ambiguous shape identities: {row!r}: {tuple(shape_edges)!r}"
            )
        for shape_row, edges in shape_edges.items():
            prior_ref = book.latest_ref(SHAPE_STATE_PAGE, shape_row)
            prior = book.page(SHAPE_STATE_PAGE).latest(shape_row)
            if not (isinstance(prior, tuple) and prior and prior[0] == "resolved"):
                continue
            geometry = shape_transformation_state(prior[1])
            if geometry is None or str(geometry[1]) == str(result.dtype):
                continue
            extents, _dtype, rank, metadata, row_shape = geometry
            target = (extents, str(result.dtype), rank, metadata, row_shape)
            record_shape_transformation(
                shape_row[0], shape_row[1], shape_row[0], shape_row[1],
                stage=PLANNER_HIERARCHY.name, operation=operation,
                source_state=geometry, target_state=target, role="operation_domain",
                source_cells=tuple(dict.fromkeys((operation_ref, prior_ref, *sources, *edges))),
            )
    return tuple(instructions)


@dataclass(frozen=True)
class HierarchyValueTable:
    """Collision-free IDs for values whose local IDs live in many shells.

    ``scope`` is the hierarchy scope ``assign_hierarchy_ids`` minted for
    this table: its ``hierarchy_value`` rows ``(scope, closure, local)`` on
    the book hold the same correlations, each DERIVED from the local
    value's identity cell (plan 80, A2.5).  A scope tuple, never a Ref, so
    the table stays picklable as before.
    """

    correlations: tuple[tuple[int, int, int], ...]
    scope: tuple | None = None

    @cached_property
    def _global_ids(self) -> dict[tuple[int, int], int]:
        """Index the immutable correlation table once.

        Hierarchical composition asks for the same endpoint mappings many
        times while nesting calls, control blocks, bindings and shader
        storage.  Scanning ``correlations`` for every request makes that
        otherwise-linear compiler stage quadratic in the number of scoped
        values.  The tuple remains the canonical, printable representation;
        this index is only its exact lookup form and does not derive IDs from
        names, observed values, or runtime state.
        """

        return {
            (int(scope), int(local)): int(global_id)
            for scope, local, global_id in self.correlations
        }

    def global_id(self, closure_id: int, local_value_id: int) -> int:
        return self._global_ids[(int(closure_id), int(local_value_id))]


@dataclass(frozen=True)
class HierarchyIdentityReduction:
    """Result of removing semantically transparent call closures."""

    root: PlanClosure
    collapsed_callsites: tuple[int, ...]
    rounds: int


def reduce_hierarchy_identities(
    root: PlanClosure,
    identity_closure_ids: set[int] | frozenset[int],
) -> HierarchyIdentityReduction:
    """Remove post-planning call boundaries proven to be SSA identities.

    Identity discovery happens only after hierarchy construction, when argument
    and result bindings are explicit.  Value unification therefore remains the
    authority: this pass removes the now-redundant closure/control boundary but
    never invents an alias from source names or observed runtime values.

    The rewrite is a fixed point so future identities that erase enclosing
    structural reasons can expose further collapses without changing callers.
    """

    identities = frozenset(int(value) for value in identity_closure_ids)
    collapsed: list[int] = []
    rounds = 0
    current = root
    while True:
        changed = False

        def rewrite(closure: PlanClosure) -> PlanClosure:
            nonlocal changed
            items = []
            for item in closure.items:
                if isinstance(item, PlanCall):
                    callee = rewrite(item.callee)
                    if int(callee.closure_id) in identities:
                        collapsed.append(int(item.callsite_id))
                        changed = True
                        continue
                    items.append(PlanCall(
                        item.callsite_id,
                        callee,
                        item.argument_value_ids,
                        item.result_value_ids,
                        item.argument_bindings,
                        item.result_bindings,
                        item.enclosing_loop_ids,
                    ))
                elif isinstance(item, PlanClosure):
                    items.append(rewrite(item))
                else:
                    items.append(item)
            return PlanClosure(
                closure.name,
                closure.captures,
                tuple(items),
                closure.closure_id,
                closure.value_shapes,
                closure.value_ranks,
                closure.value_views,
            )

        updated = rewrite(current)
        if not changed:
            break
        current = updated
        rounds += 1
    return HierarchyIdentityReduction(
        current,
        tuple(dict.fromkeys(collapsed)),
        rounds,
    )


def assign_hierarchy_ids(
    root: PlanClosure,
    previous: HierarchyValueTable | None = None,
    *,
    shell: Any = None,
) -> tuple[PlanClosure, HierarchyValueTable]:
    """Assign dense IDs from deterministic scoped-identity token ordering.

    ``(closure_id, local_id)`` is a scoped source address, not a second
    runtime identity.  The returned global ID is the one semantic identity
    used by every later compiler stage.  ``previous`` is accepted for API
    compatibility but never influences the result: unchanged plan structure
    always produces the same dense IDs without a cache or dispenser.

    ``shell`` is the deployment whose plan ``root`` is.  With it, the
    correlation is put on the book (plan 80, A2.5): a hierarchy scope is
    minted, one ``hierarchy_value`` row per ``(closure, local)`` key is
    posted DERIVED from the local value's identity cell in its function's
    graph (a region closure's values are its enclosing function's; a
    ``PlanCall``'s callee is ``shell.callsite_function_shells[callsite]``),
    and one ``hierarchy_global_value`` row per equivalence class DERIVED
    from its members' cells.  Global ids are dense ``enumerate`` positions
    consumed dense: DERIVED, not minted.
    """

    next_closure = 0

    def number(closure: PlanClosure) -> PlanClosure:
        nonlocal next_closure
        closure_id = next_closure
        next_closure += 1
        items = tuple(
            PlanCall(
                item.callsite_id,
                number(item.callee),
                item.argument_value_ids,
                item.result_value_ids,
                item.argument_bindings,
                item.result_bindings,
                item.enclosing_loop_ids,
            )
            if isinstance(item, PlanCall)
            else number(item)
            if isinstance(item, PlanClosure)
            else item
            for item in closure.items
        )
        return PlanClosure(
            closure.name,
            closure.captures,
            items,
            closure_id,
            closure.value_shapes,
            closure.value_ranks,
            closure.value_views,
        )

    planned = number(root)
    keys: set[tuple[int, int]] = set()
    unions: list[
        tuple[tuple[int, int], tuple[int, int]]
    ] = []

    def collect(closure: PlanClosure) -> None:
        closure_id = int(closure.closure_id)
        for local_id in closure.captures:
            keys.add((closure_id, int(local_id)))
        for item in closure.items:
            if isinstance(item, PlanLine):
                for local_id in (*item.inputs, *item.outputs):
                    keys.add((closure_id, int(local_id)))
            elif isinstance(item, PlanCall):
                child_id = int(item.callee.closure_id)
                for local_id in (
                    *item.argument_value_ids,
                    *item.result_value_ids,
                ):
                    keys.add((closure_id, int(local_id)))
                for caller, callee in item.argument_bindings:
                    left = (closure_id, int(caller))
                    right = (child_id, int(callee))
                    keys.update((left, right))
                    unions.append((left, right))
                for callee, caller in item.result_bindings:
                    left = (child_id, int(callee))
                    right = (closure_id, int(caller))
                    keys.update((left, right))
                    unions.append((left, right))
                collect(item.callee)
            elif isinstance(item, PlanClosure):
                collect(item)

    collect(planned)
    parents = {key: key for key in keys}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for left, right in unions:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    del previous
    equivalence_classes: dict[
        tuple[int, int], list[tuple[int, int]]
    ] = {}
    for key in keys:
        equivalence_classes.setdefault(find(key), []).append(key)
    class_tokens = {
        root_key: tuple(sorted(members))
        for root_key, members in equivalence_classes.items()
    }
    root_ids = {
        root_key: global_id
        for global_id, root_key in enumerate(
            sorted(class_tokens, key=lambda item: class_tokens[item])
        )
    }
    correlations = []
    for closure_id, local_id in sorted(keys):
        root_key = find((closure_id, local_id))
        global_id = root_ids[root_key]
        correlations.append((closure_id, local_id, global_id))
    scope = None
    if shell is not None:
        scope = _post_hierarchy_values(planned, shell, correlations, find)
    return planned, HierarchyValueTable(tuple(correlations), scope)


def _closure_graphs(planned: PlanClosure, shell: Any) -> dict[int, Any]:
    """closure id -> the process graph whose values that closure names."""

    graphs: dict[int, Any] = {}

    def visit(closure: PlanClosure, owner: Any) -> None:
        graph = getattr(owner, "process_graph", None)
        if graph is not None:
            graphs[int(closure.closure_id)] = graph
        children = getattr(owner, "callsite_function_shells", {}) or {}
        for item in closure.items:
            if isinstance(item, PlanCall):
                child = children.get(int(item.callsite_id))
                visit(item.callee, child if child is not None else owner)
            elif isinstance(item, PlanClosure):
                # A region closure's values are its function's.
                visit(item, owner)

    visit(planned, shell)
    return graphs


def _closure_call_nodes(
    planned: PlanClosure, shell: Any,
) -> dict[int, tuple[Any, int]]:
    """closure id -> (the caller's process graph, the call node) that
    instantiates it; the root closure has none."""

    calls: dict[int, tuple[Any, int]] = {}

    def visit(closure: PlanClosure, owner: Any) -> None:
        graph = getattr(owner, "process_graph", None)
        children = getattr(owner, "callsite_function_shells", {}) or {}
        for item in closure.items:
            if isinstance(item, PlanCall):
                if graph is not None:
                    calls[int(item.callee.closure_id)] = (
                        graph, int(item.callsite_id),
                    )
                child = children.get(int(item.callsite_id))
                visit(item.callee, child if child is not None else owner)
            elif isinstance(item, PlanClosure):
                visit(item, owner)

    visit(planned, shell)
    return calls


def _post_hierarchy_values(
    planned: PlanClosure, shell: Any, correlations: list, find: Any,
) -> tuple:
    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        HIERARCHY_GLOBAL_VALUE, HIERARCHY_VALUE, PLANNER_HIERARCHY,
        PLANNER_SCOPE,
    )
    from .identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    book = current_identity_book()
    scope = book.mint_scope("hierarchy", PLANNER_SCOPE)
    graphs = _closure_graphs(planned, shell)
    call_nodes = _closure_call_nodes(planned, shell)
    class_cells: dict[tuple[int, int], list] = {}
    local_cells: dict[tuple[int, int], Any] = {}
    # A call binding makes caller and callee locals one equivalence class.
    # Some planner projections deliberately have no graph node of their own;
    # retain the exact identity cells of the other members before publishing
    # any row so those projections derive from the binding class rather than
    # becoming synthetic roots.
    for closure_id, local_id, _global_id in correlations:
        key = (int(closure_id), int(local_id))
        graph = graphs.get(key[0])
        cell = None
        if graph is not None and key[1] in graph.G:
            try:
                cell = node_identity_cell(graph, key[1])
            except ValueError:
                cell = None
        local_cells[key] = cell
        if cell is not None:
            class_cells.setdefault(find(key), []).append(cell)
    members: dict[int, list] = {}
    for closure_id, local_id, global_id in correlations:
        row = (scope, int(closure_id), int(local_id))
        key = (int(closure_id), int(local_id))
        sources = tuple(dict.fromkeys(
            (() if local_cells.get(key) is None else (local_cells[key],))
            or class_cells.get(find(key), ())
        ))
        if not sources and key[0] in call_nodes:
            # A callee value with no node of its own (a native-interface
            # formal, a sequence address the callee declares) exists because
            # the call instantiates its closure: it derives from that call
            # node's identity cell in the caller's graph.
            call_graph, call_node = call_nodes[key[0]]
            if call_node in call_graph.G:
                try:
                    sources = (node_identity_cell(call_graph, call_node),)
                except ValueError:
                    sources = ()
        if not sources:
            raise ValueError(
                f"{HIERARCHY_VALUE.name}: no source cell for {row!r} -- a "
                "planner-minted value with no row of its own and no bound "
                "class member"
            )
        ref = book.post(
            HIERARCHY_VALUE, row, int(global_id), stage=PLANNER_HIERARCHY,
            provenance=Derived(sources), mode=Mode.CONCORD,
        )
        members.setdefault(int(global_id), []).append(ref)
    for global_id, refs in members.items():
        book.post(
            HIERARCHY_GLOBAL_VALUE, (scope, int(global_id)), tuple(refs),
            stage=PLANNER_HIERARCHY, provenance=Derived(tuple(refs)),
            mode=Mode.CONCORD,
        )
    return scope


def render_plan_ascii(root: PlanClosure) -> str:
    """Render a stable tree view without changing the planning object."""

    lines: list[str] = []

    def visit(item: PlanItem, prefix: str, last: bool) -> None:
        branch = "`- " if last else "|- "
        if isinstance(item, PlanCall):
            arguments = ",".join(map(str, item.argument_value_ids)) or "-"
            results = ",".join(map(str, item.result_value_ids)) or "-"
            argument_bindings = ",".join(
                f"{caller}->{callee}"
                for caller, callee in item.argument_bindings
            ) or "-"
            result_bindings = ",".join(
                f"{callee}->{caller}"
                for callee, caller in item.result_bindings
            ) or "-"
            lines.append(
                f"{prefix}{branch}call #{item.callsite_id} "
                f"args=[{arguments}] results=[{results}] "
                f"arg-bind=[{argument_bindings}] "
                f"result-bind=[{result_bindings}]"
            )
            child_prefix = prefix + ("   " if last else "|  ")
            visit(item.callee, child_prefix, True)
            return
        if isinstance(item, PlanClosure):
            captures = ",".join(map(str, item.captures)) or "-"
            lines.append(
                f"{prefix}{branch}closure {item.name} "
                f"id={item.closure_id} captures=[{captures}]"
            )
            child_prefix = prefix + ("   " if last else "|  ")
            for index, child in enumerate(item.items):
                visit(child, child_prefix, index == len(item.items) - 1)
            return
        inputs = ",".join(map(str, item.inputs)) or "-"
        outputs = ",".join(map(str, item.outputs)) or "-"
        roles = ",".join(item.input_roles) or "-"
        attributes = " ".join(
            f"{name}={value!r}" for name, value in item.attributes
        )
        suffix = f" {attributes}" if attributes else ""
        lines.append(
            f"{prefix}{branch}{item.opcode} in=[{inputs}] roles=[{roles}] "
            f"out=[{outputs}]"
            f"{suffix}"
        )

    visit(root, "", True)
    return "\n".join(lines)


__all__ = [
    "PlanCall",
    "PlanClosure",
    "PlanItem",
    "PlanLine",
    "HierarchyValueTable",
    "HierarchyIdentityReduction",
    "assign_hierarchy_ids",
    "reduce_hierarchy_identities",
    "render_plan_ascii",
    "plan_region_to_ssa_instrs",
]
