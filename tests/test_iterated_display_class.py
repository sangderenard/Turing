"""YoungMan stop 8. A loop key has the class of the display it reads."""

from pathlib import Path

from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.concordance_declarations import (
    SOURCE_AGGREGATE_LAYOUT, SOURCE_VALUE_CLASS,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_loop_key_class_comes_from_every_member_of_the_unchanged_display():
    source = '''
def select(key):
    return key == "beta"

def root():
    table = {}
    keys = ["alpha", "beta", "gamma"]
    for key in keys:
        value = select(key)
        if value:
            table[key] = value
    mixed = ["alpha", 1]
    for other in mixed:
        print(other)
    changed = ["alpha", "beta"]
    alias = changed
    alias.append(1)
    for item in changed:
        print(item)
    return len(table)
'''
    graphs = []
    lower_ast_source_to_ssa(
        source, "root", extraction_contract=CONTRACT,
        resolved_process_graph_sink=graphs.append,
        stop_after_compilation_unit_plan=True, progress=lambda _: None,
    )
    parent, = graphs
    book = parent.G.graph["compilation_unit_identity_book"]
    graph = parent.function_table.entry("root").graph
    scope = _source_numeric_scope(graph)
    targets = {}
    for _, data in graph.G.nodes(data=True):
        bindings = (data.get("attributes") or {}).get("loop_target_bindings")
        if bindings:
            iterable, = (i for i, role in data["parents"] if role == "iterable")
            for name, target in bindings.items():
                targets[name] = (iterable, require_class(scope, target, book=book))

    keys, key = targets["key"]
    assert isinstance(key, ClassEvidence)
    assert key.class_identity == "builtins.str"
    row = graph.G.nodes[keys]["attributes"]["source_aggregate_layout_row"]
    layout = book.page(SOURCE_AGGREGATE_LAYOUT).latest(row)
    assert len(layout.members) == 3
    assert book.latest_ref(SOURCE_AGGREGATE_LAYOUT, row) in key.proof_cells
    for member in layout.members:
        cell = book.latest_ref(SOURCE_VALUE_CLASS, (scope, member.value_id))
        assert cell in key.proof_cells
    assert not isinstance(targets["other"][1], ClassEvidence)
    assert not isinstance(targets["item"][1], ClassEvidence)
