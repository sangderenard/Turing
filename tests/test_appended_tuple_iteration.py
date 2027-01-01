"""Whole tuple rows keep their class across iteration, sorting and a call."""

import ast
from pathlib import Path

from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.concordance_declarations import (
    SOURCE_AGGREGATE_LAYOUT, SOURCE_SEQUENCE_MUTATION, SOURCE_VALUE_CLASS,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


def test_appended_tuple_classes_reach_the_enumerated_formal():
    source = '''
def consume(row):
    for index, item in enumerate(row):
        if index:
            return item
    return ()

def root(n: int):
    pairs = []
    for k in range(n):
        if k:
            pairs.append((int(k), int(k + 1)))
    ranked = []
    groups = []
    if len(pairs) >= 3:
        labels = [a + b for a, b in pairs]
        for label, pair in zip(labels, pairs):
            ranked.append((label, pair))
        ranked.sort(key=lambda x: x[0])
        ordered = [selected for _, selected in ranked]
        for j in range(len(ordered)):
            a = ordered[j]
            b = ordered[(j + 1) % len(ordered)]
            groups.append((a, b))
    for index, group in enumerate(groups):
        consume(group)
    mixed = []
    mixed.append((1, 2))
    alias = mixed
    alias.append(3)
    for m, ambiguous in enumerate(mixed):
        print(ambiguous)
    changed = []
    changed.append((1, 2))
    changed.extend([3])
    for p, invalid in enumerate(changed):
        print(invalid)
    return len(groups)
'''
    graphs = []
    lower_ast_source_to_ssa(
        source, "root",
        extraction_contract=Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml",
        resolved_process_graph_sink=graphs.append,
        stop_after_compilation_unit_plan=True, progress=lambda _: None,
    )
    parent, = graphs
    book = parent.G.graph["compilation_unit_identity_book"]
    targets = {}
    reads = []
    for function in ("root", "consume"):
        graph = parent.function_table.entry(function).graph
        scope = _source_numeric_scope(graph)
        for node, data in graph.G.nodes(data=True):
            attrs = data.get("attributes") or {}
            for name, target in (attrs.get("loop_target_bindings") or {}).items():
                targets[name] = require_class(scope, target, book=book)
            expr = data.get("expr_obj")
            if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name)
                    and expr.value.id == "ordered"):
                reads.append(require_class(scope, node, book=book))
    assert len(reads) == 2
    for name in ("pair", "selected", "group", "item"):
        evidence = targets[name]
        assert isinstance(evidence, ClassEvidence), name
        assert evidence.class_identity == "builtins.tuple"
    for evidence in reads:
        assert isinstance(evidence, ClassEvidence)
        assert evidence.class_identity == "builtins.tuple"
    pages = {cell.page for cell in targets["pair"].proof_cells}
    assert {SOURCE_AGGREGATE_LAYOUT, SOURCE_SEQUENCE_MUTATION, SOURCE_VALUE_CLASS} <= pages
    assert not isinstance(targets["ambiguous"], ClassEvidence)
    assert not isinstance(targets["invalid"], ClassEvidence)
