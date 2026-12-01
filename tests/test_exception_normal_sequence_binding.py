"""An authored try's normal successor reads its actual protected value."""

import ast
import contextlib
import io
from types import SimpleNamespace

import pytest

from src.common.tensors.topological_reducer import (
    node_identity_cell,
    reduce_abstract_tensor_topology,
)
from src.compiler.concordance_declarations import (
    LEXICAL_READ_BINDING,
    SOURCE_ACTIVITY_BINDING,
    SOURCE_ACTIVITY_EDGE,
    SOURCE_EXCEPTION_NORMAL_BINDING,
    SOURCE_TERMINAL_RETURN,
)
from src.compiler.identity_concordance import (
    CorrelationTable,
    begin_identity_book,
    end_identity_book,
)
from src.compiler.source_exception_ingestion import ingest_exception_syntax
from src.transmogrifier.graph.graph_express2 import ProcessGraph


SOURCE = '''
def root(value):
    out: list[int] = []
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError("invalid") from error
    out.append(integer)
    return out
'''


def _reduce(source):
    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        with contextlib.redirect_stdout(io.StringIO()):
            graph.build_from_ast(
                ast.parse(source),
                resolve_unresolved_parents=True,
                source_control_normalizers=(
                    lambda tree: ingest_exception_syntax(
                        tree, module_name="exception_normal_probe",
                    ),
                ),
            )
            reduce_abstract_tensor_topology(graph)
        return graph.function_table.entry("root").graph.G, book
    finally:
        end_identity_book(token)


def _findings(book):
    return CorrelationTable._operator_safety_findings(
        SimpleNamespace(metadata={"identity_book": book}, functions={}),
    )


def test_protected_integer_append_reads_exact_normal_continuation():
    graph, book = _reduce(SOURCE)
    append_id, append = next(
        (value_id, data) for value_id, data in graph.nodes(data=True)
        if data.get("op") == "append"
    )
    producer_id, = (
        value_id for value_id, data in graph.nodes(data=True)
        if data.get("op") == "int"
    )
    assert (producer_id, "arg:0") in append["parents"]

    page = book.page(SOURCE_EXCEPTION_NORMAL_BINDING)
    row, = page.rows()
    receipt = book.latest_ref(SOURCE_EXCEPTION_NORMAL_BINDING, row)
    producer_cell = node_identity_cell(graph, producer_id, book=book)
    assert page.latest(row)[2] in {
        source for source, _stage in book.edges_into(producer_cell)
    }
    read = next(
        (book.latest_ref(LEXICAL_READ_BINDING, read_row)
         for read_row in book.page(LEXICAL_READ_BINDING).rows()
         if read_row[1:] == (append_id, "arg:0", 0)),
        None,
    )
    assert read is not None
    visited, pending = set(), [read]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        pending.extend(source for source, _stage in book.edges_into(current))
    assert receipt in visited
    assert page.latest(row)[1] in visited
    assert not [finding for finding in _findings(book)
                if finding.kind == "exception-normal-binding"]


def test_each_direct_protected_assignment_reaches_its_normal_successor():
    source = SOURCE.replace(
        "integer = int(value)",
        "numeric = float(value)\n        integer = int(numeric)",
    ).replace("out.append(integer)", "out.append(numeric)\n    out.append(integer)")
    graph, book = _reduce(source)
    receipts = tuple(book.page(SOURCE_EXCEPTION_NORMAL_BINDING).rows())
    assert {book.page(SOURCE_EXCEPTION_NORMAL_BINDING).latest(row)[0]
            for row in receipts} == {"numeric", "integer"}
    producers = {
        data.get("op"): value_id
        for value_id, data in graph.nodes(data=True)
        if data.get("op") in {"float", "int"}
    }
    append_inputs = {
        parent for _value_id, data in graph.nodes(data=True)
        if data.get("op") == "append"
        for parent, role in data.get("parents", ()) if role == "arg:0"
    }
    assert append_inputs == set(producers.values())
    assert not [finding for finding in _findings(book)
                if finding.kind == "exception-normal-binding"]


@pytest.mark.parametrize("source", [
    SOURCE.replace(
        'raise RuntimeError("invalid") from error',
        'out.append(0)',
    ),
    SOURCE.replace(
        'integer = int(value)',
        'if value > 0:\n            integer = int(value)',
    ),
    SOURCE.replace(
        '    out.append(integer)',
        '    finally:\n        integer = 9\n    out.append(integer)',
    ),
])
def test_unproved_continuation_does_not_publish_binding(source):
    _graph, book = _reduce(source)
    assert not book.page(SOURCE_EXCEPTION_NORMAL_BINDING).rows()


def _assert_forged_binding_rejected(book, receipt, changed):
    # Damage this one stored fact without certifying new evidence for it.
    page = book.page(receipt.page)
    original = page.cell(receipt.row, receipt.column)
    try:
        page._stamp(receipt.row, receipt.column, tuple(changed))
        assert any(f.kind == "exception-normal-binding" for f in _findings(book))
    finally:
        page._stamp(receipt.row, receipt.column, original)


def test_forged_handler_and_producer_proofs_are_rejected():
    _graph, book = _reduce(SOURCE)
    page = book.page(SOURCE_EXCEPTION_NORMAL_BINDING)
    row, = page.rows()
    receipt = book.latest_ref(SOURCE_EXCEPTION_NORMAL_BINDING, row)
    original = page.latest(row)
    changed = list(original)
    changed[4] = (original[3],)  # A Try is not a terminating Raise.
    _assert_forged_binding_rejected(book, receipt, changed)
    changed = list(original)
    changed[2] = original[5]  # The barrier is not the value producer.
    _assert_forged_binding_rejected(book, receipt, changed)


COLUMNS_SOURCE = '''
def root(state):
    try:
        columns = tuple(state['columns'])
    except ValueError:
        return state
    state['columns'] = columns
    return state
'''


def test_returning_and_fallthrough_handlers_cannot_donate_a_protected_tuple():
    source = COLUMNS_SOURCE.replace(
        "    try:", "    columns = state['columns']\n    try:",
    ).replace(
        "    state['columns'] = columns",
        "    except TypeError:\n        pass\n    state['columns'] = columns",
    )
    _, book = _reduce(source)
    assert not book.page(SOURCE_EXCEPTION_NORMAL_BINDING).rows()


def test_returning_handler_carries_the_protected_tuple_to_the_normal_store():
    graph, book = _reduce(COLUMNS_SOURCE)
    page = book.page(SOURCE_EXCEPTION_NORMAL_BINDING)
    row, = page.rows()
    record = page.latest(row)
    assert record[0] == "columns"
    assert len(record) == 15
    producer_activity = record[9]
    entry = book.page(producer_activity.page).latest(producer_activity.row)[0]
    span = entry.row[1]
    position = book.page(span.page).cell(span.row, span.column)
    call = next(node for node in ast.walk(ast.parse(COLUMNS_SOURCE))
                if isinstance(node, ast.Call) and node.func.id == "tuple")
    assert (position.lineno, position.col_offset) == (call.lineno, call.col_offset)
    barrier, returned, flow = record[12:]
    assert (barrier.page, returned.page, flow.page) == (
        SOURCE_ACTIVITY_BINDING, SOURCE_TERMINAL_RETURN, SOURCE_ACTIVITY_EDGE,
    )
    raise_exit = book.page(SOURCE_ACTIVITY_BINDING).latest(record[10].row)[1]
    return_entry = book.page(SOURCE_ACTIVITY_BINDING).latest(barrier.row)[0]
    assert flow.row == (barrier.row[0], raise_exit, return_entry, "flow")

    receipt = book.latest_ref(SOURCE_EXCEPTION_NORMAL_BINDING, row)
    reads = book.page(LEXICAL_READ_BINDING)
    assert any(
        reads.latest(key) == "columns"
        and {receipt, record[1]} <= {
            cell for cell, _ in book.edges_into(book.latest_ref(LEXICAL_READ_BINDING, key))
        }
        for key in reads.rows()
    )
    assert not any(f.kind == "exception-normal-binding" for f in _findings(book))


def test_fallthrough_handler_cannot_donate_the_protected_tuple():
    source = COLUMNS_SOURCE.replace("        return state", "        pass")
    _, book = _reduce(source)
    assert not book.page(SOURCE_EXCEPTION_NORMAL_BINDING).rows()


def test_mixed_handlers_require_every_distinct_authored_exit():
    source = COLUMNS_SOURCE.replace(
        "    except ValueError:",
        '    except TypeError:\n        raise ValueError("invalid")\n    except ValueError:',
    )
    _, book = _reduce(source)
    page = book.page(SOURCE_EXCEPTION_NORMAL_BINDING)
    row, = page.rows()
    receipt = book.latest_ref(SOURCE_EXCEPTION_NORMAL_BINDING, row)
    original = page.latest(row)
    raised, returned = original[4]
    assert [book.page(span.page).cell(span.row, span.column).kind
            for span in (raised, returned)] == ["Raise", "Return"]
    assert not any(f.kind == "exception-normal-binding" for f in _findings(book))
    for exits in ((returned,), (raised,), (raised, returned, returned)):
        damaged = list(original)
        damaged[4] = exits
        _assert_forged_binding_rejected(book, receipt, damaged)


def test_missing_or_mismatched_return_barrier_evidence_is_reported():
    _, book = _reduce(COLUMNS_SOURCE)
    page = book.page(SOURCE_EXCEPTION_NORMAL_BINDING)
    row, = page.rows()
    receipt = book.latest_ref(SOURCE_EXCEPTION_NORMAL_BINDING, row)
    original = page.latest(row)
    assert len(original) == 15
    # Both barriers and the terminal/flow cells belong to this very function.
    # Neither the first barrier nor a cell of a different kind proves the second.
    for index, replacement in ((12, original[10]), (13, original[6]), (14, original[13])):
        changed = list(original)
        changed[index] = replacement
        _assert_forged_binding_rejected(book, receipt, changed)
    _assert_forged_binding_rejected(book, receipt, original[:12])
