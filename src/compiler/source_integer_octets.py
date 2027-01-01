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
    """A slice is bounded by its literal interval, even when the input is shorter."""
    from ..common.tensors.topological_reducer import node_identity_cell

    data = graph.G.nodes[value_id]
    if (data.get("attributes") or {}).get("producer_kind") != "sequence_slice":
        return 8
    indices = [int(n) for n, role in data.get("parents") or () if role == "index"]
    if len(indices) != 1:
        return 8
    key = indices[0]
    causes.append(node_identity_cell(graph, key))
    operands = dict((role, int(n)) for n, role in graph.G.nodes[key].get("parents") or ())
    if "upper" not in operands or "step" in operands:
        return 8
    lower, upper = 0, None
    if "lower" in operands:
        lower, proof = literal(graph, operands["lower"])
        causes.extend(proof)
    upper, proof = literal(graph, operands["upper"])
    causes.extend(proof)
    if type(lower) is int and type(upper) is int and 0 <= lower <= upper:
        return min(8, upper - lower)
    return 8


def post_integer_octet_calls(graph):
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
        implementation = int.from_bytes if decode else int.to_bytes
        edges = book.latest_ref(PROCESS_GRAPH_OPERANDS, call.row)
        if edges is None:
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
        limit = _slice_limit(graph, operand, causes) if decode else option("length")
        if (type(order) is not str or order not in {"little", "big"}
                or type(signed) is not bool or type(limit) is not int or limit < 0):
            raise ValueError(f"{identity} requires a nonnegative fixed width, "
                             "literal byte order and signedness")
        dtype = "uint64" if decode and not signed and limit == 8 else "int64"
        fact = IntegerOctetCall(program.object_type, operand, limit, order, signed, dtype)
        row = (scope, int(data.get("value_id", node_id)))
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
