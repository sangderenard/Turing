"""A declared range counter may select rows of a resident tensor in a called function."""
from pathlib import Path

import numpy as np

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def test_native_called_range_counter_selects_each_matrix_row(tmp_path):
    source = """def interval(points, unit):
    first = points[0]
    low = high = first[0]*unit[0] + first[1]*unit[1] + first[2]*unit[2]
    for point_index in range(1, len(points)):
        point = points[point_index]
        projection = point[0]*unit[0] + point[1]*unit[1] + point[2]*unit[2]
        low = T.where(projection < low, projection, low)
        high = T.where(projection > high, projection, high)
    return high - low

def root(axes, points):
    total = 0.0
    for a, b, c in axes:
        unit = (a, b, c)
        total = total + interval(points, unit)
    return total
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "dtype": "float32", "rank": 2, "shape": [count, 3],
             "python_type": "src.common.tensors.abstraction.AbstractTensor"}
            for name, count in (("axes", 4), ("points", 8))
        ],
    })
    module, _, exports = lower_ast_source_to_ssa(
        source, "root", name="native_range_matrix_row",
        extraction_contract=contract,
        python_bindings={"T": AbstractTensor}, runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(shortfall) for shortfall in artifact.shortfalls]
    native = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[exports[0]]
    ids = dict(root.metadata["parameter_names"])
    output, = (
        value.id
        for block in root.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Ret"
        for value in instruction.args
    )
    axes = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], np.float32)
    for points in (
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3],
                    [4, 5, 6], [-1, 2, 0], [2, -3, 1], [1, 2, 3]], np.float32),
        np.asarray([[90, 90, 90], [0, 3, 0], [4, 0, 0], [0, 0, -2],
                    [1, 2, 3], [5, -1, 0], [0, 4, 1], [200, -150, 75]], np.float32),
    ):
        execution = prepare_artifact_execution(
            native, {ids["axes"]: axes, ids["points"]: points}
        ).run()
        projections = axes @ points.T
        expected = float(np.sum(np.max(projections, axis=1) -
                                np.min(projections, axis=1)))
        np.testing.assert_allclose(
            np.asarray(execution.buffers[output]).item(), expected,
            rtol=1e-6, atol=1e-5,
        )


def test_native_nested_interval_uses_span_length_as_loop_bound(tmp_path):
    source = """def root(axes, points):
    total = axes[0,0] * 0.0
    for a, b, c in axes:
        unit = (a, b, c)
        def interval(points):
            low = high = points[0,0]*unit[0] + points[0,1]*unit[1] + points[0,2]*unit[2]
            for index in range(1, len(points)):
                projection = points[index,0]*unit[0] + points[index,1]*unit[1] + points[index,2]*unit[2]
                low = T.where(projection < low, projection, low)
                high = T.where(projection > high, projection, high)
            return high - low
        total = total + interval(points)
    return total
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "dtype": "float32", "rank": 2, "shape": [count, 3],
             "python_type": "src.common.tensors.abstraction.AbstractTensor"}
            for name, count in (("axes", 4), ("points", 8))
        ],
    })
    module, _, exports = lower_ast_source_to_ssa(
        source, "root", name="native_nested_interval_span_len",
        extraction_contract=contract, python_bindings={"T": AbstractTensor},
        runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    callee = next(
        function for name, function in module.functions.items()
        if "__interval__specialized_" in name and "__planned_region_" not in name
    )
    assert any(
        instruction.attributes.get("tensor_operation") == "extent"
        for instruction in callee.blocks["entry"].instrs
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(shortfall) for shortfall in artifact.shortfalls]
    native = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[exports[0]]
    ids = dict(root.metadata["parameter_names"])
    output, = (
        value.id
        for block in root.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Ret"
        for value in instruction.args
    )
    axes = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], np.float32)
    for points in (
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3],
                    [4, 5, 6], [-1, 2, 0], [2, -3, 1], [1, 2, 3]], np.float32),
        np.asarray([[90, 90, 90], [0, 3, 0], [4, 0, 0], [0, 0, -2],
                    [1, 2, 3], [5, -1, 0], [0, 4, 1], [200, -150, 75]], np.float32),
    ):
        execution = prepare_artifact_execution(
            native, {ids["axes"]: axes, ids["points"]: points}
        ).run()
        projections = axes @ points.T
        expected = float(np.sum(np.max(projections, axis=1) -
                                np.min(projections, axis=1)))
        np.testing.assert_allclose(
            np.asarray(execution.buffers[output]).item(), expected,
            rtol=1e-6, atol=1e-5,
        )


def test_native_called_span_topology_lengths_use_resident_inputs(tmp_path):
    source = """def check(vertices, faces, edges, triangle):
    if len(vertices) < 4 or len(triangle) != 3 or len(faces) == 0 or len(edges) == 0:
        raise ValueError('topology')
    return (len(vertices) * 10000 + len(faces) * 100 + len(edges) * 10
            + len(triangle) + vertices[0, 0] + faces[0, 0]
            + edges[0, 0] + triangle[0, 0])

def root(vertices, faces, edges, triangle):
    return check(vertices, faces, edges, triangle)
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "dtype": dtype, "rank": 2, "shape": shape,
             "python_type": "src.common.tensors.abstraction.AbstractTensor"}
            for name, dtype, shape in (
                ("vertices", "float32", [8, 3]),
                ("faces", "int32", [12, 3]),
                ("edges", "int32", [18, 2]),
                ("triangle", "float32", [3, 3]),
            )
        ],
    })
    module, _, exports = lower_ast_source_to_ssa(
        source, "root", name="native_called_span_topology_lengths",
        extraction_contract=contract, python_bindings={"T": AbstractTensor},
        runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(shortfall) for shortfall in artifact.shortfalls]
    root = module.functions[exports[0]]
    assert not root.metadata.get("scalar_source_transforms")
    assert len(root.args) == 4
    ids = dict(root.metadata["parameter_names"])
    output, = (
        value.id
        for block in root.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "Ret"
        for value in instruction.args
    )
    native = compile_artifact(artifact, directory=tmp_path)
    result = prepare_artifact_execution(native, {
        ids["vertices"]: np.ones((8, 3), np.float32),
        ids["faces"]: np.zeros((12, 3), np.int32),
        ids["edges"]: np.zeros((18, 2), np.int32),
        ids["triangle"]: np.ones((3, 3), np.float32),
    }).run()
    assert np.asarray(result.buffers[output]).item() == 81385.0
