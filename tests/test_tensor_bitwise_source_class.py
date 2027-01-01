"""Binary tensor operators need both operand proofs and the installed method."""
import ast
from pathlib import Path

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler.concordance_declarations import SOURCE_VALUE_CLASS, STATIC_SYMBOL_DEFINITION
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.source_evidence_resolver import ClassEvidence, require_class


@pytest.fixture(scope="module")
def bitwise_classes(tmp_path_factory):
    source = """
from src.common.tensors import AbstractTensor

def root(bitmask: int, n: int):
    vertex_count = AbstractTensor.get_tensor(n)
    mask = (AbstractTensor.get_tensor(bitmask) & (
        AbstractTensor.get_tensor(1) <<
        AbstractTensor.arange(vertex_count.to(dtype="int64"), device="cpu")
    )) > 0
    other = (vertex_count >> 1) | (vertex_count ^ 2)
    scalar = 1 << n
    reflected = 1 << vertex_count
    return mask, other, scalar, reflected
"""
    graphs = []
    contract = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("bitwise"))
        lower_ast_source_to_ssa(
            source, "root", extraction_contract=contract,
            resolved_process_graph_sink=graphs.append,
            stop_after_compilation_unit_plan=True,
            progress=lambda _: None, progress_bars=False,
        )
    parent, = graphs
    graph = parent.function_table.entry("root").graph
    return graph, _source_numeric_scope(graph), parent.G.graph["compilation_unit_identity_book"]


def test_tensor_mask_chain_preserves_declared_operator_proofs(bitwise_classes):
    graph, scope, book = bitwise_classes
    tensor = f"{AbstractTensor.__module__}.{AbstractTensor.__qualname__}"
    methods = {
        ast.LShift: AbstractTensor.__lshift__, ast.RShift: AbstractTensor.__rshift__,
        ast.BitAnd: AbstractTensor.__and__, ast.BitOr: AbstractTensor.__or__,
        ast.BitXor: AbstractTensor.__xor__, ast.Gt: AbstractTensor.__gt__,
    }
    proved = set()
    for node, data in graph.G.nodes(data=True):
        expr = data.get("expr_obj")
        if isinstance(expr, ast.Compare):
            operator = type(expr.ops[0])
        elif isinstance(expr, ast.BinOp) and not isinstance(expr.left, ast.Constant):
            operator = type(expr.op)
        else:
            continue
        method = methods[operator]
        operands = {role: book.latest_ref(SOURCE_VALUE_CLASS, (scope, operand))
                    for operand, role in data["parents"]}
        assert set(operands) == {"lhs", "rhs"}
        assert all(operands.values())
        evidence = require_class(scope, node, book=book)
        assert isinstance(evidence, ClassEvidence), operator
        assert evidence.class_identity == tensor
        assert set(operands.values()) <= set(evidence.proof_cells)
        assert any(cell.page == STATIC_SYMBOL_DEFINITION and cell.row[:2] == (
            method.__module__, method.__qualname__,
        ) for cell in evidence.proof_cells)
        proved.add(operator)
    assert proved == set(methods)


def test_scalar_and_unsupported_reflected_shift_are_not_tensors(bitwise_classes):
    graph, scope, book = bitwise_classes
    tensor = f"{AbstractTensor.__module__}.{AbstractTensor.__qualname__}"
    found = set()
    for node, data in graph.G.nodes(data=True):
        expr = data.get("expr_obj")
        if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.LShift):
            continue
        if not isinstance(expr.left, ast.Constant):
            continue
        right = next(value for value, role in data["parents"] if role == "rhs")
        operand = require_class(scope, right, book=book)
        assert isinstance(operand, ClassEvidence)
        evidence = require_class(scope, node, book=book)
        if operand.class_identity == "builtins.int":
            assert isinstance(evidence, ClassEvidence)
            assert evidence.class_identity == "builtins.int"
        else:
            assert not isinstance(evidence, ClassEvidence)
        found.add(operand.class_identity)
    assert found == {"builtins.int", tensor}
