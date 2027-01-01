"""A scalar call result withdrawn by a loop rewrite must be proved again."""

import ast
from pathlib import Path

import pytest

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.common.tensors.linalg import norm
from src.compiler import glsl_deployment_strategy as planner
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    concordant_shape_transformation_state, shape_scope_of,
)

SOURCE = """
def root(vertex_offsets: AbstractTensor, n: int):
    active_edges = []
    for idx in range(3):
        v1 = int(idx)
        v2 = int(idx + 1)
        if idx < n:
            active_edges.append((v1, v2))
    edge_midpoints = [(vertex_offsets[v1] + vertex_offsets[v2]) / 2 for v1, v2 in active_edges]
    plane_origin = AbstractTensor.mean(AbstractTensor.stack(edge_midpoints), dim=0)
    e1_vector = edge_midpoints[1] - plane_origin
    e2_vector = edge_midpoints[0] - plane_origin
    plane_x = e1_vector / AbstractTensor.norm(e1_vector)
    plane_y = AbstractTensor.cross(plane_x, e2_vector)
    return AbstractTensor.norm(plane_y)
"""


def test_norm_after_projection(monkeypatch):
    class Observed(Exception):
        pass

    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": "vertex_offsets", "storage": "span",
             "rank": 2, "dtype": "float64", "shape": [4, 3], "python_type": "AbstractTensor"}
        ],
    })
    original = planner._callsite_literal_shell_type

    def observe(owner, node_id, reference, *args, **kwargs):
        graph = owner.process_graph
        result = original(owner, node_id, reference, *args, **kwargs)
        data = graph.G.nodes[node_id]
        expr = data.get("expr_obj")
        if (graph.G.graph.get("function_name") != "root"
                or not isinstance(expr, ast.Call) or not expr.args
                or not isinstance(expr.args[0], ast.Name) or expr.args[0].id != "plane_y"):
            return result
        actual, = (p for p, role in data["parents"] if role == "arg:0")
        scope = shape_scope_of(graph)
        assert concordant_shape_transformation_state(scope, actual) == (
            (3,), "float64", 1, "static", None,
        )
        left, = (p for p, role in graph.G.nodes[actual]["parents"] if role == "arg:0")
        denominator, = (p for p, role in graph.G.nodes[left]["parents"] if role == "rhs")
        assert concordant_shape_transformation_state(scope, denominator) == (
            (), "float64", 0, "static", None,
        )
        scalar = {"rank": 0, "shape": (), "dtype": "float64"}
        assert planner._settled_scalar_call_result(graph, denominator, scalar)
        assert not planner._settled_scalar_call_result(graph, denominator, {
            **scalar, "dtype": "int64",
        })
        assert not planner._settled_scalar_call_result(graph, actual, scalar)
        raise Observed

    monkeypatch.setattr(planner, "_callsite_literal_shell_type", observe)
    with pytest.raises(Observed):
        lower_ast_source_to_ssa(
            SOURCE, "root", name="reprojected_norm", extraction_contract=contract,
            python_bindings={"AbstractTensor": AbstractTensor},
            tensor_code_references={"norm": norm},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
