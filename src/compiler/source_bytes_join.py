"""Prove the ordered resident extension of an empty bytes separator's result."""

import ast

from .concordance_declarations import (
    PROCESS_GRAPH_OPERANDS, REDUCTION, SOURCE_EXTRACTION_IDENTITY,
    SOURCE_SEQUENCE_MUTATION, SOURCE_VALUE_CLASS,
)
from .concorded_literals import literal, origin_cell
from .identity_concordance import Derived, Mode, current_identity_book
from .process_graph_facts import local_operands
from ..transmogrifier.graph.python_identity_programs import resolve_python_identity


def post_generator_byte_joins(graph):
    """Give the generator's own clause the join's destination and yielded span.

    In b"".join(x.to_bytes(...) for x in xs) the generator produces spans,
    not scalar octets. Retaining its ordinary append would store one row per
    span and lose the span's length. Each yield instead extends the result.
    """
    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )
    from .loop_ir import LoopStateEffectMode
    from .source_bytes_concat_class import _class_matches_operand
    from .source_evidence_resolver import ClassEvidence, require_class

    book = current_identity_book()
    scope = _source_numeric_scope(graph)
    for node_id, data in graph.G.nodes(data=True):
        expr = data.get("expr_obj")
        if (not isinstance(expr, ast.Call) or len(expr.args) != 1 or expr.keywords
                or not isinstance(expr.args[0], ast.GeneratorExp)
                or (data.get("attributes") or {}).get("extraction_action") != "intrinsic"):
            continue
        call = node_identity_cell(graph, node_id)
        source = origin_cell(book, call)
        extracted = book.latest_ref(SOURCE_EXTRACTION_IDENTITY, (source,))
        if extracted is None:
            continue
        identity = book.page(extracted.page).cell(extracted.row, extracted.column)
        program = resolve_python_identity(identity)
        if program is None or program.object_type != "bytes_join":
            continue
        inputs, edges = local_operands(graph, node_id)
        receiver = [value for value, role in inputs if role == "operand"]
        generators = [value for value, role in inputs if role == "arg:0"]
        if len(receiver) != 1 or len(generators) != 1:
            continue
        separator, proof = literal(graph, receiver[0])
        if type(separator) is not bytes or separator:
            continue
        generator, = generators
        if not isinstance(graph.G.nodes[generator].get("expr_obj"), ast.GeneratorExp):
            continue
        members, generator_edges = local_operands(graph, generator)
        clauses = [value for value, role in members if role == "generators"]
        yielded = [value for value, role in members if role == "elt"]
        if len(clauses) != 1 or len(yielded) != 1:
            continue
        clause, = clauses
        item, = yielded
        loop = graph.G.nodes[clause]
        expression = loop.get("expr_obj")
        if not isinstance(expression, ast.comprehension) or expression.is_async:
            continue
        item_cell = node_identity_cell(graph, item)
        evidence = require_class(scope, item, book=book)
        if (not isinstance(evidence, ClassEvidence)
                or evidence.class_identity not in {"builtins.bytes", "builtins.bytearray"}
                or evidence.class_cell is None
                or not _class_matches_operand(book, evidence.class_cell, item_cell)):
            continue
        result = int(data.get("value_id", node_id))
        row = (scope, result)
        mutation = book.post(
            SOURCE_SEQUENCE_MUTATION, row,
            (result, "extend", "duplicates", (item,), "sequence"),
            stage=REDUCTION, mode=Mode.CONCORD,
            provenance=Derived(tuple(dict.fromkeys((
                call, source, extracted, edges, node_identity_cell(graph, receiver[0]),
                *proof, node_identity_cell(graph, generator), generator_edges,
                node_identity_cell(graph, clause), item_cell, evidence.class_cell,
            )))),
        )
        _concord_source_value_class(*row, "builtins.bytes", source=identity,
                                    provenance=Derived((mutation, call)))
        data.setdefault("attributes", {}).update(
            producer_kind="sequence_materialization", aggregate_kind="bytes",
            sequence_column_count=1, sequence_key_columns=(),
            sequence_writable=True, sequence_column_dtypes=("int64",),
            generator_join_cell=mutation,
        )
        attrs = loop.setdefault("attributes", {})
        attrs["loop_state_effects"] = (*attrs.get("loop_state_effects", ()), {
            "state_name": identity, "state_input_id": result,
            "effect_node_id": result, "operator": "extend",
            "argument_value_ids": (item,), "argument_kind": "sequence",
            "sequence_policy": "duplicates",
            "effect_mode": LoopStateEffectMode.SEQUENCE_MUTATION.value,
            "source_contract_cell": mutation,
        })


def is_byte_join_effect(book, cell, result, argument_ids=None, *, origin=None):
    """Admission and owner transfer both require this exact declared call."""
    if (cell is None or cell.page != SOURCE_SEQUENCE_MUTATION
            or cell.row[1] != result or book.latest_ref(cell.page, cell.row) != cell):
        return False
    fact = book.page(cell.page).cell(cell.row, cell.column)
    if (not isinstance(fact, tuple) or len(fact) != 5 or len(fact[3]) != 1
            or fact != (result, "extend", "duplicates", fact[3], "sequence")
            or (argument_ids is not None and tuple(argument_ids) != fact[3])):
        return False
    parents = {ref for ref, _ in book.edges_into(cell)}
    extracted = [ref for ref in parents if ref.page == SOURCE_EXTRACTION_IDENTITY]
    if len(extracted) != 1:
        return False
    identity, = extracted
    source, = identity.row
    if (source not in parents or (origin is not None and source != origin)
            or book.latest_ref(identity.page, identity.row) != identity):
        return False
    program = resolve_python_identity(book.page(identity.page).cell(identity.row, identity.column))
    if program is None or program.object_type != "bytes_join":
        return False
    edges = [ref for ref in parents if ref.page == PROCESS_GRAPH_OPERANDS]
    if len(edges) != 2 or any(book.latest_ref(ref.page, ref.row) != ref for ref in edges):
        return False
    call = next((ref for ref in edges if ref.row[1] == result), None)
    if call is None:
        return False
    generator = next(ref for ref in edges if ref != call)
    arguments = book.page(call.page).cell(call.row, call.column)
    members = book.page(generator.page).cell(generator.row, generator.column)
    item, = fact[3]
    item_class = book.latest_ref(SOURCE_VALUE_CLASS, (cell.row[0], item))
    return (
        item_class in parents
        and any(value.row == generator.row and role == "arg:0" for value, role in arguments)
        and any(value.row[1] == item and value in parents and role == "elt" for value, role in members)
    )


def byte_join_cell(graph, value_id):
    """Read the exact join receipt, including on copies of the authored call."""
    from ..common.tensors.topological_reducer import _int_range_scopes

    nodes = getattr(graph, "G", graph)
    attrs = nodes.nodes.get(value_id, {}).get("attributes") or {}
    cell = attrs.get("generator_join_cell")
    if cell is None:
        return None
    book = current_identity_book()
    if (cell.page != SOURCE_SEQUENCE_MUTATION or cell.row[0] not in _int_range_scopes(graph)
            or cell.row[1] != value_id or book.latest_ref(cell.page, cell.row) != cell):
        raise ValueError(f"bytes join {value_id} has no current source effect")
    return cell
