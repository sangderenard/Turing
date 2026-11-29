"""The called inventory: what the callers pass for each formal.

Albert's rule: where Python allows a parameter to be of several classes the
compiler does not guess and does not widen.  It GATHERS, from every call
record that reaches a formal, the exact Python class of the argument, posts
that set on the identity book (``CALLED_INVENTORY``, provenance = the call
record cells it read) and lowers from that record.

Sources of call records:
  * root-call contract rows (``root_calls=`` on ``lower_ast_source_to_ssa``):
    one row per known call of the entry, ``{formal: value-or-class}``;
    posted as ``ROOT_CALL_RECORD`` cells.
  * (open) internal call edges' actuals, today consumed by per-callsite
    specialization directly.

Reading: ``called_class(book, function_identity, formal)`` returns the class
the specialized copy under compilation is built for, or raises a NAMED
refusal.  One class in the inventory is that class; several classes require
a ``selected`` signature (one specialized copy per distinct signature, see
``distinct_signatures``); none is a refusal.  No default exists.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping


class TensorClass:
    """The class of a tensor argument: the neutral AbstractTensor class with
    its element dtype.  A class record, never a sampled tensor; the dtype is
    a neutral dtype-layout name (no backend tensor class is spelled)."""

    def __init__(self, dtype: str) -> None:
        from ..transmogrifier.dtype_layout import resolve

        if resolve(str(dtype)) is None:
            raise ValueError(f"no dtype layout declared for {dtype!r}")
        self.dtype = str(dtype)

    def __str__(self) -> str:
        return f"AbstractTensor[{self.dtype}]"


class ScalarClass:
    """The class of a fixed-width scalar argument, by its dtype-layout name
    (``int8``, ``float32``, ``bool``...).  Its spelling is the annotation
    ``source_annotation_dtype`` reads, so the formal is typed exactly."""

    def __init__(self, dtype: str) -> None:
        from ..transmogrifier.dtype_layout import resolve

        layout = resolve(str(dtype))
        if layout is None or layout.kind not in {"bool", "int", "uint", "float"}:
            raise ValueError(f"no scalar dtype layout declared for {dtype!r}")
        self.dtype = layout.name

    def __str__(self) -> str:
        return self.dtype


class MappingClass:
    """``Mapping[key, value]`` where the value class is a class record."""

    def __init__(self, key: type, value: Any) -> None:
        self.key, self.value = key, value

    def __str__(self) -> str:
        return f"Mapping[{class_spelling(self.key)}, {class_spelling(self.value)}]"


class RecordClass:
    """A record argument: its class name and the class record of each field
    whose class the caller states (``field -> TensorClass/MappingClass/...``)."""

    def __init__(self, record: type | str, **fields: Any) -> None:
        self.name = record if isinstance(record, str) else record.__name__
        self.fields = fields

    def __str__(self) -> str:
        return self.name


def class_spelling(value: Any) -> str:
    """The exact Python class of a call argument (a value or a class)."""

    if isinstance(value, (TensorClass, ScalarClass, MappingClass, RecordClass)):
        return str(value)
    cls = value if isinstance(value, type) else type(value)
    # A list call record names its element class: ``list[int]`` types the
    # formal's rows, where the bare ``list`` left every row dtype unsettled.
    # An empty or mixed-class list proves no element class and stays ``list``.
    if isinstance(value, list) and value:
        elements = {type(item).__name__ for item in value}
        if len(elements) == 1 and elements <= {"int", "float", "bool"}:
            return f"list[{elements.pop()}]"
    return cls.__name__


def post_root_calls(
    book: Any, function_identity: str, root_calls: Iterable[Mapping[str, Any]],
    *, selected: Mapping[str, str] | None = None,
) -> None:
    from .concordance_declarations import (
        CALLED_INVENTORY, CONTRACT_DEMAND, CalledInventoryFact,
        INGESTION, ROOT_CALL_RECORD,
    )
    from .identity_concordance import Derived, Mode, Novel

    cells: dict[str, list] = {}
    classes: dict[str, set] = {}
    for ordinal, call in enumerate(root_calls):
        flat = [
            (str(name), class_spelling(value)) for name, value in call.items()
        ]
        # A record argument's stated field classes are rows of the same
        # record, addressed ``formal.field``.
        flat += [
            (f"{name}.{field}", class_spelling(field_class))
            for name, value in call.items() if isinstance(value, RecordClass)
            for field, field_class in value.fields.items()
        ]
        record = tuple(sorted(flat))
        row = (function_identity, ordinal)
        ref = book.post(
            ROOT_CALL_RECORD, row, record, stage=INGESTION,
            provenance=Novel(CONTRACT_DEMAND, ()), mode=Mode.CONCORD,
        )
        for formal, cls in record:
            cells.setdefault(formal, []).append(ref)
            classes.setdefault(formal, set()).add(cls)
    for formal, found in classes.items():
        chosen = None if selected is None else selected.get(formal)
        if chosen is not None and chosen not in found:
            raise ValueError(
                f"selected class {chosen} for formal {formal} of "
                f"{function_identity} is not in its called inventory "
                f"{sorted(found)}"
            )
        if chosen is None and len(found) == 1:
            chosen = next(iter(found))
        book.post(
            CALLED_INVENTORY, (function_identity, formal),
            CalledInventoryFact(tuple(sorted(found)), chosen, True),
            stage=INGESTION, provenance=Derived(tuple(cells[formal])),
            mode=Mode.REVISE,
        )


def distinct_signatures(root_calls: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    """One entry per distinct class signature among the root-call rows."""

    seen: dict[tuple, dict[str, str]] = {}
    for call in root_calls:
        sig = tuple(sorted(
            [(str(k), class_spelling(v)) for k, v in call.items()]
            + [(f"{k}.{f}", class_spelling(c))
               for k, v in call.items() if isinstance(v, RecordClass)
               for f, c in v.fields.items()]
        ))
        seen.setdefault(sig, dict(sig))
    return list(seen.values())


def signature_suffix(signature: Mapping[str, str]) -> str:
    return "_".join(
        signature[name].replace("[", "_").replace("]", "")
        for name in sorted(signature)
    )


def called_class(book: Any, function_identity: str, formal: str):
    """The inventory cell for a formal: ``(class, ref)`` or ``None`` when no
    call record was supplied for this function (the formal then keeps
    whatever other evidence types it).  Several classes without a selected
    signature, or a selection outside the inventory, is a named refusal."""

    from .concordance_declarations import CALLED_INVENTORY

    row = (function_identity, formal)
    fact = book.page(CALLED_INVENTORY).latest(row)
    if fact is None or not fact.root:
        return None
    if not fact.classes:
        raise ValueError(
            f"no call record or contract reaches formal {formal} of "
            f"{function_identity}"
        )
    if fact.selected is None:
        raise ValueError(
            f"formal {formal} of {function_identity} is called with classes "
            f"{list(fact.classes)}; lower one specialized copy per class "
            "signature (lower_ast_source_by_signature)"
        )
    return fact.selected, book.latest_ref(CALLED_INVENTORY, row)


def called_field_tensor_dtype(book: Any, owner_class: str, field: str):
    """The element dtype the root-call records prove for tensor values held
    by ``owner_class.field`` (a tensor, or a mapping of tensors), as
    ``(dtype, ref)``; ``None`` when no record states that field's class.
    Records that disagree form a union the lowering cannot type: a named
    refusal, never a pick."""

    import re

    from .concordance_declarations import CALLED_INVENTORY

    page = book.page(CALLED_INVENTORY)
    dtypes: set[str] = set()
    refs: list = []
    for row in page.rows():
        _identity, formal = row
        base, dot, attribute = str(formal).partition(".")
        if not dot or attribute != field:
            continue
        holder = page.latest((row[0], base))
        if holder is None or owner_class not in holder.classes:
            continue
        fact = page.latest(row)
        for spelling in fact.classes:
            match = re.fullmatch(r"(?:Mapping\[[^,\]]+, )?AbstractTensor\[(\w+)\]\]?", spelling)
            if match is not None:
                dtypes.add(match.group(1))
        refs.append(book.latest_ref(CALLED_INVENTORY, row))
    if not dtypes:
        return None
    if len(dtypes) > 1:
        raise ValueError(
            f"{owner_class}.{field} is called with tensor element classes "
            f"{sorted(dtypes)}: an exact union the lowering has no single "
            "dtype for"
        )
    return next(iter(dtypes)), refs[0]


def annotate_from_inventory(tree: Any, function_identity: str, book: Any) -> None:
    """Give each unannotated formal of the entry the class its inventory
    names, as the annotation AST every later reader already consumes."""

    import ast

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_identity:
            a = node.args
            for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs):
                if arg.annotation is not None:
                    continue
                got = called_class(book, function_identity, arg.arg)
                if got is None:
                    continue
                arg.annotation = ast.copy_location(
                    ast.parse(got[0], mode="eval").body, arg)


def tensor_actual_class_spelling(class_identity: str, descriptor: Any) -> str:
    """The class one call edge's actual is spelled with in the inventory.

    A tensor actual is its class with its element dtype, as
    :class:`TensorClass` spells a root-call tensor (``AbstractTensor[uint32]``
    against ``AbstractTensor[int32]``): the element dtype is part of the
    physical signature a body is built for.  The dtype is the actual's own
    descriptor's, for a rank-0 actual (a scalar) too: an int32 and a uint32
    scalar are different physical inputs (``int[int32]``, ``int[uint32]``).
    """

    cls = str(class_identity)
    if cls.startswith("builtins."):
        cls = cls[len("builtins."):]
    if not isinstance(descriptor, Mapping):
        return cls
    dtype = str(descriptor.get("dtype") or "")
    rank = int(descriptor.get("rank", len(tuple(descriptor.get("shape") or ()))) or 0)
    if not dtype:
        return cls
    return f"{cls}[{dtype}]"


def claimed_generic_class(book: Any, callee_identity: str, formal: str):
    """The class the callee's one generic body was claimed for, or ``None``."""

    from .concordance_declarations import CALLED_GENERIC_CLAIM

    return book.page(CALLED_GENERIC_CLAIM).latest(
        (str(callee_identity), str(formal))
    )


def post_call_edge_actual(
    book: Any, callee_identity: str, formal: str, caller_scope: Any,
    call_id: int, class_spelling_: str, class_cell: Any,
    *, claim_generic: bool = False,
) -> None:
    """Record one internal call edge's actual and fold it into the callee
    formal's inventory.  The edge cell is Derived from the caller's
    SOURCE_VALUE_CLASS cell; the inventory cell is Derived from every edge
    cell (and root-call record) that reaches the formal, so its provenance
    cites each call edge.  The set grows to exactly the classes found.

    ``claim_generic`` (a call planned past the expansion limit): when no
    class holds the formal's generic body yet, this edge's class does
    (``CALLED_GENERIC_CLAIM``).  A later edge with another class is fanned
    to its own copy (``glsl_deployment_strategy._callsite_literal_shell_type``)."""

    from .concordance_declarations import (
        CALL_EDGE_ACTUAL, CALLED_GENERIC_CLAIM, CALLED_INVENTORY,
        CalledInventoryFact, PLANNER_TENSOR_SPECIALIZATION,
    )
    from .identity_concordance import Derived, Mode

    cls = str(class_spelling_)
    if cls.startswith("builtins."):
        cls = cls[len("builtins."):]
    edge_row = (caller_scope, int(call_id), str(formal))
    edge = book.latest_ref(CALL_EDGE_ACTUAL, edge_row)
    # Nested specialization revisits an edge; a visit that restates the same
    # actual from the same class cell has nothing to revise.
    if not (
        edge is not None
        and book.page(CALL_EDGE_ACTUAL).latest(edge_row) == cls
        and class_cell in [ref for ref, _stage in book.edges_into(edge)]
    ):
        book.post(
            CALL_EDGE_ACTUAL, edge_row, cls,
            stage=PLANNER_TENSOR_SPECIALIZATION,
            provenance=Derived((class_cell,)), mode=Mode.REVISE,
        )
        edge = book.latest_ref(CALL_EDGE_ACTUAL, edge_row)
    row = (str(callee_identity), str(formal))
    incumbent = book.page(CALLED_INVENTORY).latest(row)
    cell = book.latest_ref(CALLED_INVENTORY, row) if incumbent is not None else None
    cited = [ref for ref, _stage in book.edges_into(cell)] if cell is not None else []
    classes = set(incumbent.classes) if incumbent is not None else set()
    if not (incumbent is not None and cls in classes and edge in cited):
        classes.add(cls)
        cited.append(edge)
        book.post(
            CALLED_INVENTORY, row,
            CalledInventoryFact(
                tuple(sorted(classes)),
                None if incumbent is None else incumbent.selected,
                False if incumbent is None else incumbent.root,
            ),
            stage=PLANNER_TENSOR_SPECIALIZATION,
            provenance=Derived(tuple(dict.fromkeys(cited))), mode=Mode.REVISE,
        )
    if claim_generic and book.page(CALLED_GENERIC_CLAIM).latest(row) is None:
        # The claim is its own fact, DERIVED from the claiming edge's cell:
        # posted once, never revised (a later edge of another class is
        # fanned, not re-claimed).
        book.post(
            CALLED_GENERIC_CLAIM, row, cls,
            stage=PLANNER_TENSOR_SPECIALIZATION,
            provenance=Derived((edge,)), mode=Mode.CONCORD,
        )


def post_call_edge_range(
    book: Any, formal: str, caller_scope: Any, call_id: int,
    interval: tuple[int, int], range_cell: Any,
) -> tuple:
    """Record the interval one internal call edge's actual is proven in.

    Program: String Core's ``fnv1a_limb_step(high, low, byte)`` called from
    ``fingerprint_atom_step``'s loop with limbs ``% 2**32`` and ``byte = ...
    % 256``.  Wrong record: the callsite copy's formals inherited the
    authored function's interval, the join over EVERY caller (one passes an
    unbounded root input), so each limb operation stayed overflow-checked.
    Rule: the edge's actual interval is a call record, DERIVED from the
    actual's range cell; the copy minted for that interval reads it as its
    formal's interval.  Returns the edge row.
    """

    from .concordance_declarations import (
        CALL_EDGE_INT_RANGE, PLANNER_TENSOR_SPECIALIZATION,
    )
    from .identity_concordance import Derived, Mode

    row = (caller_scope, int(call_id), str(formal))
    fact = (int(interval[0]), int(interval[1]))
    incumbent = book.page(CALL_EDGE_INT_RANGE).latest(row)
    if incumbent is None or tuple(incumbent) != fact:
        book.post(
            CALL_EDGE_INT_RANGE, row, fact,
            stage=PLANNER_TENSOR_SPECIALIZATION,
            provenance=Derived((range_cell,)), mode=Mode.REVISE,
        )
    return row
