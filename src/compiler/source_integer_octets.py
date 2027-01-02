"""Concord integer byte conversions before planning storage and scalar widths."""

import ast
import inspect

from .concordance_declarations import (
    IntegerOctetCall, PROCESS_GRAPH_OPERANDS, REDUCTION, SOURCE_EXTRACTION_IDENTITY,
    SOURCE_INTEGER_OCTETS, SOURCE_INT_RANGE, SOURCE_VALUE_CLASS,
)
from .concorded_literals import literal, origin_cell
from .identity_concordance import Derived, Mode, current_identity_book
from ..transmogrifier.graph.python_identity_programs import resolve_python_identity


def integer_octet_call(graph, node_id):
    """Read the current specialization, then its own authored call."""
    from ..common.tensors.topological_reducer import _int_range_scopes

    nodes = getattr(graph, "G", graph)
    data = nodes.nodes.get(node_id, {})
    if not (data.get("attributes") or {}).get("integer_octet_call"):
        return None
    book = current_identity_book()
    for scope in _int_range_scopes(graph):
        cell = book.latest_ref(SOURCE_INTEGER_OCTETS, (scope, int(data.get("value_id", node_id))))
        if cell is not None:
            return book.page(SOURCE_INTEGER_OCTETS).cell(cell.row, cell.column), cell
    return None


def _slice_limit(graph, value_id, causes):
    """A unit-stride [x:x+k] has at most k rows after Python clipping."""
    from ..common.tensors.topological_reducer import _source_numeric_scope, node_identity_cell
    from ..transmogrifier.ssa_registry import Handler
    from .concorded_literals import literal_from_identity, operator_handler
    from .concordance_declarations import SOURCE_OPERATOR_KIND
    from .process_graph_facts import local_operands, same_pure_value
    from .source_evidence_resolver import ClassEvidence, require_class

    data = graph.G.nodes[value_id]
    if (data.get("attributes") or {}).get("producer_kind") != "sequence_slice":
        return None
    edges, slice_cell = local_operands(graph, value_id)
    indices = [n for n, role in edges if role == "index"]
    if len(indices) != 1:
        return None
    key, = indices
    edges, selector_cell = local_operands(graph, key)
    operands = {role: n for n, role in edges}
    if len(operands) != len(edges) or set(operands) not in ({"upper"}, {"lower", "upper"}):
        return None
    causes.extend((slice_cell, node_identity_cell(graph, key), selector_cell))
    lower = 0
    if "lower" in operands:
        lower, proof = literal(graph, operands["lower"])
        causes.extend(proof)
    upper, proof = literal(graph, operands["upper"])
    causes.extend(proof)
    if type(lower) is int and type(upper) is int and 0 <= lower <= upper:
        return upper - lower
    if "lower" not in operands:
        return None

    book = current_identity_book()
    scope = _source_numeric_scope(graph)
    evidence = []

    def integer_term(node):
        identity = node_identity_cell(graph, node)
        evidence.append(identity)
        value, cells = literal_from_identity(book, identity)
        if type(value) is int:
            evidence.extend(cells)
            return ("literal", value), ()
        data = graph.G.nodes[node]
        cls = require_class(scope, int(data.get("value_id", node)), book=book)
        if not isinstance(cls, ClassEvidence) or cls.class_identity != "builtins.int":
            return None
        evidence.append(cls.subject_cell)
        if (data.get("attributes") or {}).get("binding_kind") == "parameter":
            # A canonical formal cell distinguishes different arguments
            # even when they have the same name or the same joined range.
            return ("parameter", identity), ()
        try:
            source = origin_cell(book, identity)
        except ValueError:
            # A synthetic merge with several origins proves no operator.
            return None
        kind = book.latest_ref(SOURCE_OPERATOR_KIND, (source,))
        if kind is None:
            return None
        op = operator_handler(book.page(kind.page).cell(kind.row, kind.column))
        if op not in {Handler.Add, Handler.Sub, Handler.Mul}:
            return None
        parents, edge = local_operands(graph, node)
        if len(parents) != 2 or {role for _, role in parents} != {"lhs", "rhs"}:
            return None
        evidence.extend((source, kind, edge))
        return op, tuple((role, parent) for parent, role in parents)

    stop = integer_term(operands["upper"])
    if stop is None or stop[0] != Handler.Add:
        return None
    terms = dict(stop[1])
    for base, offset in (("lhs", "rhs"), ("rhs", "lhs")):
        width, proof = literal(graph, terms[offset])
        if type(width) is not int or not 0 <= width <= 8:
            continue
        if same_pure_value(graph, operands["lower"], terms[base], describe=integer_term):
            # With mixed signs a negative lower bound is translated toward
            # the end, so this can only shorten the nonnegative interval.
            causes.extend((*evidence, *proof))
            return width
    return None


def post_integer_octet_calls(graph, *, declare=False):
    """Derive one conversion from the extracted callable and this call's operands."""
    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )

    book = current_identity_book()
    scope = _source_numeric_scope(graph)
    for node_id, data in graph.G.nodes(data=True):
        if not isinstance(data.get("expr_obj"), ast.Call):
            continue
        attrs = data.get("attributes") or {}
        if attrs.get("extraction_action") != "intrinsic":
            continue
        call = node_identity_cell(graph, node_id)
        source = origin_cell(book, call)
        extracted = book.latest_ref(SOURCE_EXTRACTION_IDENTITY, (source,))
        if extracted is None:
            continue
        identity = book.page(extracted.page).cell(extracted.row, extracted.column)
        program = resolve_python_identity(identity)
        if program is None or program.object_type not in {"int_from_bytes", "int_to_bytes"}:
            continue
        decode = program.object_type == "int_from_bytes"
        if not declare and not decode:
            continue
        implementation = int.from_bytes if decode else int.to_bytes
        edges = book.latest_ref(PROCESS_GRAPH_OPERANDS, call.row)
        if edges is None:
            continue
        row = (scope, int(data.get("value_id", node_id)))
        if declare and decode:
            # Width requires the fixed point, but its result class is known
            # from the admitted builtin before propagating caller classes.
            _concord_source_value_class(*row, "builtins.int", source="integer octet conversion",
                                        provenance=Derived((call, source, extracted, edges)))
            continue
        inputs = book.page(edges.page).cell(edges.row, edges.column)
        args, kwargs, receiver = {}, {}, None
        for cell, role in inputs:
            index = int(cell.row[1])
            if role == "operand":
                receiver = index
            elif role.startswith("arg:"):
                args[int(role[4:])] = index
            elif role.startswith("kw:"):
                kwargs[role[3:]] = index
        positional = [args[i] for i in sorted(args)]
        if not decode and receiver is not None:
            positional.insert(0, receiver)
        signature = inspect.signature(implementation)
        bound = signature.bind(*positional, **kwargs)
        operand = bound.arguments["bytes" if decode else "self"]
        causes = [call, source, extracted, edges, node_identity_cell(graph, operand)]

        def option(name):
            if name not in bound.arguments:
                return signature.parameters[name].default
            result, proof = literal(graph, bound.arguments[name])
            causes.extend(proof)
            return result

        order, signed = option("byteorder"), option("signed")
        slice_limit = _slice_limit(graph, operand, causes) if decode else None
        if decode:
            limit = min(8, slice_limit) if slice_limit is not None else 8
        else:
            limit = option("length")
        if (type(order) is not str or order not in {"little", "big"}
                or type(signed) is not bool or type(limit) is not int or limit < 0):
            raise ValueError(f"{identity} requires a nonnegative fixed width, "
                             "literal byte order and signedness")
        dtype = "uint64" if decode and not signed and limit == 8 else "int64"
        fact = IntegerOctetCall(program.object_type, operand, limit, order, signed, dtype,
                                slice_row_limit=slice_limit)
        cell = book.post(SOURCE_INTEGER_OCTETS, row, fact, stage=REDUCTION,
                         provenance=Derived(tuple(dict.fromkeys(causes))), mode=Mode.CONCORD)
        attrs = data.setdefault("attributes", {})
        attrs["integer_octet_call"] = True
        result_class = "builtins.int" if decode else "builtins.bytes"
        _concord_source_value_class(*row, result_class, source="integer octet conversion",
                                    provenance=Derived((cell, call)))
        if decode:
            bits = limit * 8
            size = 1 << bits
            interval = (-size // 2, size // 2 - 1) if signed and bits else (0, size - 1)
            book.post(SOURCE_INT_RANGE, row, interval, stage=REDUCTION,
                      provenance=Derived((cell, book.latest_ref(SOURCE_VALUE_CLASS, row))),
                      mode=Mode.CONCORD)
        else:
            attrs.update(producer_kind=fact.operation, aggregate_kind="bytes",
                         sequence_column_count=1, sequence_key_columns=(),
                         sequence_writable=True, sequence_column_dtypes=("int64",))
