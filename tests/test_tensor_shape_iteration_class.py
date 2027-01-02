"""A tensor shape yields integers even when its extents are unknown."""

import ast
from pathlib import Path

from src.common.tensors import AbstractTensor
from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.concordance_declarations import (
    SOURCE_PYTHON_IDENTITY, SOURCE_VALUE_CLASS, STATIC_SYMBOL_DEFINITION,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


def test_iterated_shape_agrees_with_the_rank_zero_fallback():
    source = '''
from src.common.tensors import AbstractTensor

def root(payload, other):
    tensor = AbstractTensor.tensor(payload)
    shape = tuple(tensor.shape)
    if len(shape) == 0:
        shape = (1,)
    count = 1
    for extent in shape:
        count = count * extent
    mixed = tuple(tensor.shape)
    if len(mixed) == 0:
        mixed = ("zero",)
    for wrong in mixed:
        print(wrong)
    for unknown in tuple(other.shape):
        print(unknown)
    return count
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
    graph = parent.function_table.entry("root").graph
    scope = _source_numeric_scope(graph)
    targets = {}
    products = []
    for node, data in graph.G.nodes(data=True):
        attrs = data.get("attributes") or {}
        for name, target in (attrs.get("loop_target_bindings") or {}).items():
            targets[name] = require_class(scope, target, book=book)
        expr = data.get("expr_obj")
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            products.append(require_class(scope, node, book=book))

    extent = targets["extent"]
    assert isinstance(extent, ClassEvidence)
    assert extent.class_identity == "builtins.int"
    getter = AbstractTensor.shape.fget
    assert any(c.page == STATIC_SYMBOL_DEFINITION and c.row[:2] == (
        getter.__module__, getter.__qualname__,
    ) for c in extent.proof_cells)
    assert {SOURCE_PYTHON_IDENTITY, SOURCE_VALUE_CLASS} <= {c.page for c in extent.proof_cells}
    product, = products
    assert isinstance(product, ClassEvidence)
    assert product.class_identity == "builtins.int"
    assert not isinstance(targets["wrong"], ClassEvidence)
    assert not isinstance(targets["unknown"], ClassEvidence)
