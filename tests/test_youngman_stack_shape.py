"""Static Stack requires complete shapes for its numerical members."""

from pathlib import Path

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler import glsl_deployment_strategy as planner
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


MIDPOINTS = """
def root(vertex_offsets: AbstractTensor, n: int):
    active_edges = []
    for idx in range(3):
        v1 = int(idx)
        v2 = int(idx + 1)
        if idx < n:
            active_edges.append((v1, v2))
    edge_midpoints = [(vertex_offsets[v1] + vertex_offsets[v2]) / 2 for v1, v2 in active_edges]
    return AbstractTensor.mean(AbstractTensor.stack(edge_midpoints), dim=0)
"""


class ObservedStaticStack(Exception):
    """Stop after observing the static fold for the authored list."""


@pytest.mark.parametrize("expected_shape", [None, (2,), (2, 3)])
def test_stack_static_fold_requires_stated_member_shape(monkeypatch, expected_shape):
    original = planner._fold_callsite_structural_values
    observed = set()

    def inspect(graph, *args, **kwargs):
        result = original(graph, *args, **kwargs)
        for data in graph.G.nodes.values():
            attributes = data.get("attributes") or {}
            operation = attributes.get("tensor_candidate") or data.get("op")
            if str(operation).casefold() != "stack":
                continue
            sources = [value for value, role in data.get("parents", ()) if role == "arg:0"]
            if len(sources) != 1:
                continue
            (source,) = sources
            kind = graph.G.nodes[source]["type"]
            if expected_shape is not None:
                assert kind == "List"
                assert tuple(data["tensor"]["shape"]) == expected_shape
                raise ObservedStaticStack()
            assert kind in {"ListComp", "LoopResult"}
            source_descriptor = planner._tensor_descriptor(graph, source)
            assert source_descriptor["rank"] == 2
            assert not planner.descriptor_states_a_shape(source_descriptor)
            assert data.get("tensor") is None
            observed.add(kind)
        return result

    monkeypatch.setattr(planner, "_fold_callsite_structural_values", inspect)
    source = MIDPOINTS
    if expected_shape == (2,):
        source = """
def root(vertex_offsets: AbstractTensor, n: int):
    return AbstractTensor.stack([1.0, 2.0])
"""
    if expected_shape == (2, 3):
        source = """
def root(vertex_offsets: AbstractTensor, n: int):
    return AbstractTensor.stack([vertex_offsets[0], vertex_offsets[1]])
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [{
            "function": "root", "parameter": "vertex_offsets",
            "storage": "span", "dtype": "float64", "rank": 2, "shape": [4, 3],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }],
    })
    def lower():
        return lower_ast_source_to_ssa(
            source, "root", name="youngman_stack_shape",
            extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
            progress=lambda _: None, progress_bars=False,
        )

    if expected_shape is not None:
        with pytest.raises(ObservedStaticStack):
            lower()
        return
    # The static fold still declines the resident list.  The descriptor law
    # states the collection's own geometry instead (dynamic rank 2 over rows
    # (3,)), so the lowering reaches SSA and the mean is a static (3,).
    module, outputs, exports = lower()
    assert observed == {"ListComp", "LoopResult"}
    (name,) = exports
    assert tuple(outputs[name][0].shape) == (3,)
    (stack,) = (
        instruction
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "stack"
    )
    (rows,) = stack.args
    assert tuple(dict(rows.accounting)["sequence_row_shape"]) == (3,)
    assert dict(stack.res.accounting)["program_abi_rank"] == 2
