"""A basic tensor slice keeps the result class declared by tensor indexing."""

import ast
from pathlib import Path

from src.common.tensors import AbstractTensor
from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.concordance_declarations import (
    PROCESS_GRAPH_OPERANDS, SOURCE_VALUE_CLASS, STATIC_SYMBOL_DEFINITION,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


def test_basic_slice_uses_tensor_operator_and_operand_evidence():
    source = '''
from src.common.tensors import AbstractTensor

def root(edge):
    t = AbstractTensor.tensor(edge, dtype="int64", device="cpu")
    reverse = t[::-1]
    part = t[1:]
    single = t[0]
    other = edge[::-1]
    return reverse, part, single, other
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
    tensor = f"{AbstractTensor.__module__}.{AbstractTensor.__qualname__}"
    operator = AbstractTensor.__getitem__
    slices = []
    for node, data in graph.G.nodes(data=True):
        expr = data.get("expr_obj")
        if not isinstance(expr, ast.Subscript) or data.get("type") != "Indexed":
            continue
        evidence = require_class(scope, node, book=book)
        if isinstance(expr.slice, ast.Slice) and expr.value.id == "t":
            assert isinstance(evidence, ClassEvidence)
            assert evidence.class_identity == tensor
            base = next(v for v, role in data["parents"] if role == "base")
            assert book.latest_ref(SOURCE_VALUE_CLASS, (scope, base)) in evidence.proof_cells
            assert any(c.page == PROCESS_GRAPH_OPERANDS for c in evidence.proof_cells)
            assert any(c.page == STATIC_SYMBOL_DEFINITION and c.row[:2] == (
                operator.__module__, operator.__qualname__,
            ) for c in evidence.proof_cells)
            slices.append(node)
        else:
            assert not isinstance(evidence, ClassEvidence) or evidence.class_identity != tensor
    assert len(slices) == 2
