"""A destructured enumeration keeps the tensor's exact column identities."""

import ast
from pathlib import Path

import pytest

from src.common.tensors import AbstractTensor
from src.compiler import glsl_deployment_strategy as planner
from src.compiler.concordance_declarations import SOURCE_PYTHON_IDENTITY
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    SHAPE_EDGE_PAGE, SHAPE_STATE_PAGE, concordant_shape_transformation_sources,
    concordant_shape_transformation_state, current_identity_book,
    shape_scope_of,
)
from src.compiler.process_graph_facts import operands
from src.compiler.resident_sequence_materialization import tensor_row_iteration_targets


def test_enumerated_tensor_columns_keep_width_and_source(monkeypatch):
    class Observed(Exception):
        pass

    original = planner._publish_exact_zip_loop_target_descriptors

    def observe(graph):
        result = original(graph)
        loops = [(node, data) for node, data in graph.G.nodes(data=True)
                 if isinstance(data.get("expr_obj"), ast.For)]
        if not loops:
            return result
        book = current_identity_book()
        scope = shape_scope_of(graph)
        (loop, data), = loops
        bindings = data["attributes"]["loop_target_bindings"]
        count, first, second = (bindings[key] for key in ("idx", "u", "v"))
        selected = tensor_row_iteration_targets(graph, loop)
        assert selected
        source, columns = selected
        assert [target for target, _ in columns] == [first, second]
        assert count not in {first, second}
        iterator, = (parent for parent, role in data["parents"] if role == "iterable")
        source_shape = book.latest_ref(SHAPE_STATE_PAGE, (scope, source))
        for position, (target, proof) in enumerate(columns):
            assert operands(graph, loop)[1] in proof
            assert operands(graph, iterator)[1] in proof
            assert any(cell.page == SOURCE_PYTHON_IDENTITY for cell in proof)
            assert concordant_shape_transformation_state(scope, target) == (
                (), "int64", 0, "static", None,
            )
            edge, = concordant_shape_transformation_sources(
                scope, target, operation="tensor_row_member", role=f"column:{position}",
            )
            cell = book.latest_ref(SHAPE_EDGE_PAGE, edge)
            assert {source_shape, *proof} <= {parent for parent, _ in book.edges_into(cell)}
            # The append survey reads the cast's state directly. Asking the
            # planner for its descriptor here would hide a stale withdrawal.
            cast, = (
                node for node, item in graph.G.nodes(data=True)
                if isinstance(item.get("expr_obj"), ast.Call)
                and any(parent.row[-1] == target and role == "arg:0"
                        for parent, role in operands(graph, node)[0])
            )
            assert concordant_shape_transformation_state(scope, cast) == (
                (), "int64", 0, "static", None,
            )
        raise Observed

    monkeypatch.setattr(planner, "_publish_exact_zip_loop_target_descriptors", observe)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": "pairs", "storage": "span",
             "dtype": "int64", "rank": 2, "shape": [6, 2],
             "python_type": "src.common.tensors.abstraction.AbstractTensor"},
        ],
    })
    with pytest.raises(Observed):
        lower_ast_source_to_ssa(
            """
def root(pairs: AbstractTensor):
    total = 0
    for idx, (u, v) in enumerate(pairs):
        u = int(u)
        v = int(v)
        total = total + u + v
    return total
""", "root", name="enumerated_columns", extraction_contract=contract,
            python_bindings={"AbstractTensor": AbstractTensor},
            progress=lambda _: None, progress_bars=False,
        )
