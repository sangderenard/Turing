"""Infer candidate table layouts for source-returned list fields."""

import ast
from collections import Counter

from .concordance_declarations import (
    CANONICAL_VALUE, FieldState, FieldStateKind, PROCESS_GRAPH_OPERANDS,
    READ_SCOPE_FORK, RETURN_SITE_FIELD_STATE, RETURN_SITE_SLOT,
    SOURCE_POSITIONAL_FIELD_CONTENT_EFFECTS, SOURCE_SEQUENCE_MUTATION,
)
from .identity_concordance import Ref
from .process_graph_facts import local_operands, local_value
from .source_constructor_field_demand import source_constructor_declaration
from .source_evidence_resolver import ClassEvidence, require_class


def _constructor_operands(graph, constructor, book):
    from ..common.tensors.topological_reducer import node_identity_cell

    value = node_identity_cell(graph, constructor, book=book)
    current = value
    while current is not None:
        cell = book.latest_ref(PROCESS_GRAPH_OPERANDS, current.row)
        if cell is not None:
            fields = book.page(cell.page).cell(cell.row, cell.column)
            try:
                operands = tuple((local_value(graph, item), role) for item, role in fields)
            except ValueError:
                return None
            resident = getattr(graph, "G", graph).nodes[constructor].get("parents") or ()
            if Counter(operands) != Counter((int(node), str(role)) for node, role in resident):
                return None
            return operands, (value, current, cell)
        origins = tuple(source for source, stage in book.edges_into(current)
                        if source.page == CANONICAL_VALUE and stage == READ_SCOPE_FORK)
        current = origins[0] if len(origins) == 1 else None
    return None


def list_field_constructor_operand(graph, constructor, declaration, field_order, *, book):
    """Read the list birth from an exact constructor's field operand."""
    from ..common.tensors.topological_reducer import _source_numeric_scope

    answer = require_class(_source_numeric_scope(graph), constructor, book=book)
    if not isinstance(answer, ClassEvidence):
        return None
    source = source_constructor_declaration(book, answer.subject_cell)
    if source is None or source.row != declaration.row[:2]:
        return None
    name = declaration.row[-1]
    roles = {f"kw:{name}", f"arg:{field_order.index(name)}"}
    read = _constructor_operands(graph, constructor, book)
    if read is None:
        return None
    operands, cells = read
    values = tuple(node for node, role in operands if role in roles)
    if len(values) != 1:
        return None
    birth, = values
    if not isinstance(getattr(graph, "G", graph).nodes[birth].get("expr_obj"), ast.List):
        return None
    return birth, (source, *cells, answer.subject_cell, *answer.proof_cells)


def returned_list_births(entry, declaration, field_order, *, book):
    """Prove that each return still holds the list supplied at construction."""
    graph = entry.graph
    lexical_scope = graph.G.graph.get("lexical_read_scope")
    slots = book.page(RETURN_SITE_SLOT)
    returns = tuple(book.latest_ref(RETURN_SITE_SLOT, row)
                    for row in slots.scope_rows(lexical_scope) if row[-1] == 0)
    proof = list(returns)
    births = set()
    constructors = set()
    for slot in returns:
        value = slots.cell(slot.row, slot.column)
        if not isinstance(value, Ref):
            return None
        try:
            constructor = local_value(graph, value)
        except ValueError:
            return None
        source = list_field_constructor_operand(graph, constructor, declaration, field_order, book=book)
        if source is None:
            return None
        birth, cells = source
        state_cell = book.latest_ref(
            RETURN_SITE_FIELD_STATE, (*slot.row[:2], constructor, declaration.row[-1]),
        )
        if state_cell is not None:
            cursor = book.page(state_cell.page).cell(state_cell.row, state_cell.column)
            if not isinstance(cursor, Ref):
                return None
            state = book.page(cursor.page).cell(cursor.row, cursor.column)
            if not isinstance(state, FieldState) or state.kind != FieldStateKind.OBSERVED:
                return None
            proof.extend((state_cell, cursor))
        births.add(birth)
        constructors.add(constructor)
        proof.extend(cells)
    if not births:
        return None
    return births, constructors, tuple(dict.fromkeys(proof))


def returned_list_element_classes(entry, declaration, origins, *, book):
    """Infer column types from the proved births and their exact row writers."""
    from ..common.tensors.topological_reducer import _source_numeric_scope

    graph = entry.graph
    scope = _source_numeric_scope(graph)
    births, constructors, proof = origins
    proof = list(proof)
    views = set(births)
    for node, data in graph.G.nodes(data=True):
        if data.get("type") != "GetAttr":
            continue
        content = book.latest_ref(SOURCE_POSITIONAL_FIELD_CONTENT_EFFECTS, (scope, node))
        field = (data.get("attributes") or {}).get("field_declaration_cell")
        if content is not None:
            field = book.page(content.page).cell(content.row, content.column)
        if field is None or field.row != declaration.row:
            continue
        operands, cell = local_operands(graph, node)
        owners = tuple(value for value, role in operands if role == "value")
        if len(owners) == 1 and owners[0] in constructors:
            views.add(node)
            proof.extend((cell, field, *((content,) if content is not None else ())))

    rows = set()
    for birth in births:
        members, cell = local_operands(graph, birth)
        if any(role != "elts" for _, role in members):
            return None
        proof.append(cell)
        rows.update(node for node, _ in members)
    mutations = book.page(SOURCE_SEQUENCE_MUTATION)
    for mutation_row in mutations.scope_rows(scope):
        cell = book.latest_ref(SOURCE_SEQUENCE_MUTATION, mutation_row)
        receiver, operation, policy, values, kind = mutations.cell(cell.row, cell.column)
        if receiver not in views:
            continue
        if (operation, policy, kind) != ("append", "duplicates", "sequence") or len(values) != 1:
            return None
        proof.append(cell)
        rows.update(values)
    classes = set()
    for row in rows:
        evidence = require_class(scope, row, book=book)
        if not isinstance(evidence, ClassEvidence) or evidence.precision_limbs != 1:
            return None
        classes.add(evidence.class_identity)
        proof.extend((evidence.subject_cell, *evidence.proof_cells))
    if len(classes) != 1:
        return None
    identity, = classes
    return identity, tuple(dict.fromkeys(proof))
