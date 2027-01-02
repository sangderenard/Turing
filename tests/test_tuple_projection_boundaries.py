"""Counterexamples to treating an iterable entry class as a closed inventory."""

import ast
from pathlib import Path

from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


def test_whole_row_projection_requires_closed_immutable_sources():
    source = '''
def optional(row=("missing",)):
    for oi, defaulted in enumerate(row):
        return defaulted
    return ()

def mutate(row):
    row[0] = "changed"
    for mi, after_store in enumerate(row):
        return after_store
    return ()

def root(xs: list[int], n: int):
    rows = []
    for k in range(n):
        rows.append(((k, k), (k, k)))
    for ri, row in enumerate(rows):
        optional(row)
    from_default = optional()
    mutate(xs)
    copied = [value for _, value in rows]
    copied[0] = 17
    first = copied[0]
    other = []
    other.append((1, 2))
    for left, right in other:
        print(left, right)
    return first, from_default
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
    indexed = []
    for function in ("root", "optional", "mutate"):
        graph = parent.function_table.entry(function).graph
        scope = _source_numeric_scope(graph)
        def identity(value):
            evidence = require_class(scope, value, book=book)
            return evidence.class_identity if isinstance(evidence, ClassEvidence) else None

        for node, data in graph.G.nodes(data=True):
            attrs = data.get("attributes") or {}
            for name, target in (attrs.get("loop_target_bindings") or {}).items():
                targets[name] = identity(target)
            expr = data.get("expr_obj")
            if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name)
                    and expr.value.id == "copied"):
                indexed.append(identity(node))
    assert targets["row"] == targets["value"] == "builtins.tuple"
    assert targets["defaulted"] != "builtins.tuple"
    assert targets["after_store"] != "builtins.int"
    assert indexed and "builtins.tuple" not in indexed
    assert targets["left"] == targets["right"] == "builtins.int"
