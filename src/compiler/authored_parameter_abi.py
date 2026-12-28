"""Authored parameter annotation ABI contracts (relocated from fortran_c_shell)."""

from __future__ import annotations

import ast
from typing import Any, Mapping


def _current_authored_parameter_annotations(
    graph_obj: Any,
) -> dict[str, str]:
    """Return the exact annotation spellings for this function graph."""

    catalogue = dict(
        graph_obj.graph.get("function_parameter_annotations") or {}
    )
    if catalogue and all(isinstance(value, str) for value in catalogue.values()):
        return {str(name): str(value) for name, value in catalogue.items()}
    # The function graph carries the exact source identity from its owning
    # definition cell. Never choose an annotation by a local name or a dotted
    # suffix: imported methods and unrelated modules may share both.
    identity = graph_obj.graph.get("authored_function_identity")
    annotations = catalogue.get(identity) if identity is not None else None
    if isinstance(annotations, Mapping):
        return {str(name): str(value) for name, value in annotations.items()}
    return {}


def _authored_parameter_value_annotations(graph_obj: Any) -> dict[str, str]:
    """Physical value annotations: an annotated positional tail is tuple[T, ...]."""
    annotations = _current_authored_parameter_annotations(graph_obj)
    tail = graph_obj.graph.get("variadic_positional_parameter")
    if tail in annotations:
        annotations[tail] = f"tuple[{annotations[tail]}, ...]"
    return annotations


def _authored_tensor_parameter_value_abi(
    graph_obj: Any,
) -> dict[str, dict[str, Any]]:
    """Return the native value ABI stated by tensor parameter annotations.

    ``torch.Tensor``, ``numpy`` tensor spellings, and ``AbstractTensor`` all
    state the same thing at source ingestion: this parameter is tensor span
    storage.  They do not state extents, so the physical ABI remains a flat
    span while tensor shape SSA carries its logical rank and dimensions.

    This is the parameter counterpart of
    :func:`_authored_annotation_field_receipt`.  Publishing it before
    deployment planning lets exact call-frame propagation carry tensor
    identity into compositional AbstractTensor sources such as ``solve``;
    otherwise those formals are indistinguishable from scalar values until
    after the operations that need their runtime shape have already planned.
    """

    from ..transmogrifier.graph.node_special_cases import (
        tensor_annotation_identity,
    )

    receipts: dict[str, dict[str, Any]] = {}
    for parameter, spelling in _current_authored_parameter_annotations(
        graph_obj
    ).items():
        try:
            annotation = ast.parse(str(spelling), mode="eval").body
        except SyntaxError:
            continue
        identity = tensor_annotation_identity(
            annotation,
            getattr(graph_obj, "python_bindings", {}) or {},
        )
        if identity is None:
            continue
        receipts[str(parameter)] = {
            "storage": "span",
            # Native storage is flat. Logical rank is a runtime tensor-shape
            # value and is never guessed from the frontend annotation. The
            # annotation also does not state a dtype; omitting it preserves
            # the exact dtype carried by the call edge instead of allowing an
            # ``unknown`` placeholder to become a physical integer ABI.
            "rank": 1,
            "mutable": False,
            "python_type": str(identity),
        }
    return receipts


def _authored_sequence_annotation_contract(
    annotation: str,
) -> tuple[str, int, bool, tuple[str, ...]] | None:
    """Interpret only explicit homogeneous collection parameter annotations."""

    try:
        expression = ast.parse(str(annotation), mode="eval").body
    except SyntaxError:
        return None
    while isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        try:
            expression = ast.parse(expression.value, mode="eval").body
        except SyntaxError:
            return None
    # A nullable collection keeps the existing union discriminator, while
    # its one material alternative has the same caller-owned row contract.
    # Do not flatten two different material alternatives into one arena.
    def union_members(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return (*union_members(node.left), *union_members(node.right))
        if isinstance(node, ast.Subscript):
            head = ast.unparse(node.value)
            if head in {"Optional", "typing.Optional"}:
                return (*union_members(node.slice), ast.Constant(None))
            if head in {"Union", "typing.Union"}:
                members = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
                return tuple(part for member in members for part in union_members(member))
        return (node,)
    members = union_members(expression)
    present = tuple(member for member in members
                    if not (isinstance(member, ast.Constant) and member.value is None))
    if len(members) != len(present):
        if len(present) != 1:
            return None
        expression = present[0]
    if not isinstance(expression, ast.Subscript):
        return None
    container = (
        expression.value.id
        if isinstance(expression.value, ast.Name)
        else expression.value.attr
        if isinstance(expression.value, ast.Attribute)
        else ""
    )
    element_nodes = (
        tuple(expression.slice.elts)
        if isinstance(expression.slice, ast.Tuple)
        else (expression.slice,)
    )
    scalar_dtypes = {
        "bool": "bool",
        "int": "int64",
        "float": "float64",
        # Repository SSA represents authored text by its deterministic token.
        "str": "int64",
        # An arbitrary object is carried by the incumbent reference ABI:
        # one fixed-width identity handle, not its unknown physical payload.
        # This proves a collection's SLOT layout without claiming the handle
        # can be dereferenced or its runtime object type inspected.
        "object": "opaque_ref",
        "Any": "opaque_ref",
    }

    def scalar_dtype(node: ast.AST) -> str | None:
        spelling = (
            node.id if isinstance(node, ast.Name)
            else node.attr if isinstance(node, ast.Attribute)
            else ""
        )
        return scalar_dtypes.get(str(spelling))

    # A collection of fixed tuples is a fixed-width row table.  The source
    # annotation is the declaration of every physical column; declining it
    # here leaves the already-correct row width paired with ``unknown``
    # layouts downstream.  Keep a bare ``tuple[T, U]`` out of this path: it
    # is one record value, not a sequence whose elements are records.
    if (
        container in {"Sequence", "Iterable", "Collection", "List", "list"}
        and len(element_nodes) == 1
        and isinstance(element_nodes[0], ast.Subscript)
    ):
        row = element_nodes[0]
        row_container = (
            row.value.id
            if isinstance(row.value, ast.Name)
            else row.value.attr
            if isinstance(row.value, ast.Attribute)
            else ""
        )
        row_columns = (
            tuple(row.slice.elts)
            if isinstance(row.slice, ast.Tuple)
            else (row.slice,)
        )
        if row_container in {"Tuple", "tuple"} and not any(
            isinstance(column, ast.Constant) and column.value is Ellipsis
            for column in row_columns
        ):
            dtypes = tuple(scalar_dtype(column) for column in row_columns)
            if len(dtypes) >= 2 and all(dtype is not None for dtype in dtypes):
                return (
                    "duplicates", len(dtypes), container in {"List", "list"},
                    tuple(str(dtype) for dtype in dtypes),
                )

    if container in {"Mapping", "MutableMapping", "Dict", "dict"}:
        if len(element_nodes) != 2:
            return None
        dtypes = tuple(scalar_dtype(node) for node in element_nodes)
        if any(dtype is None for dtype in dtypes):
            return None
        return (
            "unique", 2,
            container in {"MutableMapping", "Dict", "dict"},
            tuple(str(dtype) for dtype in dtypes),
        )
    if container not in {
        "Sequence", "Iterable", "Collection", "List", "list",
        "Tuple", "tuple", "Set", "set", "FrozenSet", "frozenset",
    }:
        return None
    # tuple[T, ...] is one homogeneous sequence. A fixed heterogeneous tuple
    # is a record and must not be flattened through this path.
    if len(element_nodes) == 2 and isinstance(
        element_nodes[1], ast.Constant
    ) and element_nodes[1].value is Ellipsis:
        element_nodes = element_nodes[:1]
    if len(element_nodes) != 1:
        return None
    dtype = scalar_dtype(element_nodes[0])
    if dtype is None:
        return None
    return (
        "unique" if container in {"Set", "set", "FrozenSet", "frozenset"}
        else "duplicates",
        1,
        container in {"List", "list", "Set", "set"},
        (dtype,),
    )


def _authored_parameter_sequence_contracts(graph_obj: Any):
    """Derive parameter row contracts from the existing boundary receipts.

    A top-level ProgramABI keyed value previously received only scalar dtype
    accounting: memo[key] emitted a flat GEP rather than keyed-table access.
    The normalized boundary already states this row layout; consume it at
    the same declaration site as authored collection annotations.
    """
    contracts = {}
    for parameter, annotation in _current_authored_parameter_annotations(graph_obj).items():
        contract = _authored_sequence_annotation_contract(annotation)
        if contract is not None:
            contracts[str(parameter)] = contract
    receipts = dict(graph_obj.graph.get("parameter_value_abi") or {})
    # The existing call-edge ABI fixed point also describes captured inputs.
    # Consume that exact input identity, not a same-spelled parameter in a
    # different function, and never derive a row layout from an opaque handle.
    linked = graph_obj.graph.get("linked_value_abi") or {}
    for node_id, data in graph_obj.nodes(data=True):
        attributes = data.get("attributes") or {}
        if str(data.get("type") or data.get("op") or "").casefold() != "input":
            continue
        name = attributes.get("binding_name")
        receipt = linked.get(int(data.get("value_id", node_id)))
        if name is None or receipt is None or receipt.get("storage") != "keyed":
            continue
        incumbent = receipts.get(str(name))
        if incumbent is not None and any(
            incumbent.get(key) != receipt.get(key)
            for key in ("storage", "dtype", "mutable", "key_encoding", "value_record")
        ):
            raise ValueError(f"parameter {name!r} declared and linked keyed contracts disagree")
        receipts[str(name)] = receipt
    for name, contract in _linked_list_parameter_contracts(graph_obj).items():
        contracts.setdefault(name, contract)
    for parameter, receipt in receipts.items():
        if receipt.get("storage") != "keyed":
            continue
        if receipt.get("value_record") is not None:
            raise ValueError("top-level keyed value_record requires its existing record-row binding; scalar row lowering cannot discard it")
        contract = ("unique", 2, bool(receipt.get("mutable", False)),
                    ("int64", str(receipt["dtype"])))
        incumbent = contracts.get(str(parameter))
        if incumbent is not None and (incumbent[0:2], incumbent[3]) != (contract[0:2], contract[3]):
            raise ValueError(f"parameter {parameter!r} annotation and ProgramABI disagree about sequence row layout")
        contracts[str(parameter)] = contract
    return contracts


def _linked_list_parameter_contracts(graph_obj: Any) -> dict[str, tuple]:
    """Row contracts of unannotated parameters the call bindings prove lists.

    Program: ``def put(xs, t): xs.append(t)`` called with a caller's ``[]``.
    Wrong record: an unannotated parameter had no row contract, so
    ``len(xs)`` had no sequence to read and vanished from the return.  Rule:
    the call-edge ABI (``linked_value_abi``) names the argument's class; a
    ``list`` whose storage the call bindings settle (its element type joined
    across the linked views, ``linked_sequence_element_dtypes``) is that
    list: one duplicates column, writable when it grows.  It is the caller's
    storage viewed as a list, as an annotated ``list[T]`` parameter is, not a
    retained authored arena.
    """

    linked = graph_obj.graph.get("linked_value_abi") or {}
    linked_elements = dict(graph_obj.graph.get("linked_sequence_element_dtypes") or {})
    linked_dynamic = set(map(int, graph_obj.graph.get("linked_dynamic_sequence_ids", ())))
    annotated = _current_authored_parameter_annotations(graph_obj)
    contracts = {}
    for node_id, data in graph_obj.nodes(data=True):
        attributes = data.get("attributes") or {}
        if str(data.get("type") or data.get("op") or "").casefold() != "input":
            continue
        name = attributes.get("binding_name")
        value_id = int(data.get("value_id", node_id))
        receipt = linked.get(value_id) or {}
        # Program: ``def _trim(out): if out[-1] == 0: out.pop()`` called
        # with ``[1, n, 0, 0]``.  Wrong record: the call edge gives a
        # non-empty list argument its element type as a ``span`` receipt
        # (``aggregate_kind`` list), and only a list with no storage
        # receipt got this row contract, so ``out[-1]`` read a raw span
        # while ``pop`` made ``out`` a heap sequence: two views of one
        # storage that disagree.  Rule: a list's span receipt is that list,
        # and takes the list row contract as an empty list's does.
        storage = receipt.get("storage")
        if (
            name is None or str(name) in annotated
            or not (
                storage is None
                or (storage == "span"
                    and receipt.get("aggregate_kind") == "list")
            )
            or receipt.get("python_type") != "builtins.list"
            or value_id not in linked_elements
        ):
            continue
        contracts[str(name)] = (
            "duplicates", 1, value_id in linked_dynamic,
            (str(linked_elements[value_id]),),
        )
    return contracts


def _authored_text_parameter_transforms(
    graph_obj: Any,
) -> tuple[tuple[int, int, str, str], ...]:
    """Give string formals a UTF-8 view when no scalar token ABI is declared."""

    identity = graph_obj.graph.get("identity_table") or {}
    declared_values = graph_obj.graph.get("parameter_value_abi") or {}
    transforms = []
    for parameter_name, annotation in (
        _current_authored_parameter_annotations(graph_obj).items()
    ):
        try:
            expression = ast.parse(str(annotation), mode="eval").body
        except SyntaxError:
            continue
        spelling = (
            expression.id
            if isinstance(expression, ast.Name)
            else expression.attr
            if isinstance(expression, ast.Attribute)
            else ""
        )
        history = tuple(map(int, identity.get(str(parameter_name), ())))
        if spelling != "str" or not history:
            continue
        declared = declared_values.get(str(parameter_name)) or {}
        if declared.get("storage") == "scalar" and declared.get("dtype") == "int64":
            continue
        source_id = int(history[0])
        transforms.append((
            source_id, source_id, str(parameter_name), "utf8",
        ))
    return tuple(transforms)
