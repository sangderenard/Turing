"""Publish a record field's source class on the arm where its receiver exists."""

import ast
from functools import cache

from .concordance_declarations import CLASS_DECLARATION, CLASS_FIELD_DECLARATION, SOURCE_VALUE_CLASS
from .concorded_literals import literal
from .control_activity import binding, conditional_memberships
from .identity_concordance import Derived
from .process_graph_facts import local_operands
from .source_evidence_resolver import ClassEvidence, require_class


def post_guarded_record_field_classes(function_table, book):
    """Join the present class of merged receivers through an exact None test."""
    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )
    from ..transmogrifier.graph.graph_express2 import field_read_annotation_class

    def qualified_name(row):
        module, name = row[:2]
        return str(name) if str(module).startswith("<") else f"{module}.{name}"

    classes = {qualified_name(row): row for row in book.page(CLASS_DECLARATION).rows()}
    for entry in function_table:
        graph = entry.graph
        if graph is None:
            continue
        scope = _source_numeric_scope(graph)
        target = graph.G

        @cache
        def receiver_domain(node, ancestors=frozenset()):
            if node in ancestors:
                return None
            exact = require_class(scope, node, book=book)
            if isinstance(exact, ClassEvidence):
                return {exact.class_identity}, (exact.subject_cell, *exact.proof_cells)
            data = target.nodes[node]
            operands, operand_cell = local_operands(graph, node)
            if str(data.get("type") or "").casefold() in {"phi", "ifexp"}:
                incoming = {role: value for value, role in operands}
                if len(operands) != 3 or set(incoming) != {"body", "orelse", "test"}:
                    return None
                path = ancestors | {node}
                left = receiver_domain(incoming["body"], path)
                right = receiver_domain(incoming["orelse"], path)
                if left is not None and right is not None:
                    return left[0] | right[0], (operand_cell, *left[1], *right[1])
                return None
            attributes = data.get("attributes") or {}
            declaration = attributes.get("field_declaration_cell")
            if (data.get("type") != "GetAttr" or declaration is None
                    or declaration.page != CLASS_FIELD_DECLARATION or len(operands) != 1
                    or operands[0][1] != "value"):
                return None
            owner = require_class(scope, operands[0][0], book=book)
            if not isinstance(owner, ClassEvidence) or owner.class_identity != qualified_name(declaration.row):
                return None
            payload, causes = field_read_annotation_class(book, declaration, optional_payload=True)
            if payload is None:
                return None
            return {payload, "builtins.NoneType"}, (operand_cell, owner.subject_cell, *causes)

        candidates = []
        for node, data in target.nodes(data=True):
            if data.get("type") != "GetAttr" or book.latest_ref(SOURCE_VALUE_CLASS, (scope, node)):
                continue
            expression = data.get("expr_obj")
            if not isinstance(expression, ast.Attribute):
                continue
            operands, operand_cell = local_operands(graph, node)
            if len(operands) == 1 and operands[0][1] == "value":
                receiver = operands[0][0]
                domain = receiver_domain(receiver)
                if domain is not None and "builtins.NoneType" in domain[0] and len(domain[0]) == 2:
                    candidates.append((node, expression.attr, receiver, domain, operand_cell))
        if not candidates:
            continue
        memberships = conditional_memberships(graph, book=book)
        for node, field, receiver, (domain, domain_cells), operand_cell in candidates:
            owner, = domain - {"builtins.NoneType"}
            row = classes.get(owner)
            declaration = None if row is None else book.latest_ref(CLASS_FIELD_DECLARATION, (*row, field))
            if declaration is None:
                continue
            identity, annotation_cells = field_read_annotation_class(book, declaration)
            if identity is None:
                continue
            for guard, arm in sorted(memberships.get(node, ())):
                if guard not in target or arm not in {"body", "orelse"}:
                    continue
                operands, guard_cell = local_operands(graph, guard)
                tests = [value for value, role in operands if role == "test"]
                if len(tests) != 1:
                    continue
                test, = tests
                predicate = target.nodes[test].get("expr_obj")
                present = ast.IsNot if arm == "body" else ast.Is
                if (not isinstance(predicate, ast.Compare) or len(predicate.ops) != 1
                        or not isinstance(predicate.ops[0], present)):
                    continue
                ends, compare_cell = local_operands(graph, test)
                if len(ends) != 2 or {role for _, role in ends} != {"lhs", "rhs"}:
                    continue
                others = [value for value, _ in ends if value != receiver]
                if len(others) != 1:
                    continue
                absent, none_cells = literal(graph, others[0])
                points, activity = binding(graph, node, book=book)
                if absent is not None or points is None:
                    continue
                _concord_source_value_class(
                    scope, node, identity, source="guarded optional record field",
                    provenance=Derived(tuple(dict.fromkeys((
                        node_identity_cell(graph, node), declaration, operand_cell,
                        guard_cell, compare_cell, activity, *points, *domain_cells,
                        *annotation_cells, *none_cells,
                    )))),
                )
                break
