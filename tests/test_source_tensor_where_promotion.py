"""A rank-zero tensor keeps its declared element width through weak literals and where."""

from pathlib import Path

import numpy as np

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def test_source_tensor_scalar_where_preserves_float32(tmp_path):
    source = """def root(points):
    a = points[0,0]
    return T.where(a > 0.0, a, a * 0.0 + 1.0)
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [{
            "function": "root", "parameter": "points", "storage": "span",
            "dtype": "float32", "rank": 2, "shape": [8, 3],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }],
    })
    module, _, exports = lower_ast_source_to_ssa(
        source, "root", name="native_tensor_where_weak_float",
        extraction_contract=contract, python_bindings={"T": AbstractTensor},
        runtime_closure_only=True, progress=lambda _: None, progress_bars=False,
    )
    root = module.functions[exports[0]]
    ids = dict(root.metadata["parameter_names"])
    output, = (
        value for block in root.blocks.values()
        for instruction in block.instrs if str(instruction.op) == "Ret"
        for value in instruction.args
    )
    assert output.dtype == "float32"
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(shortfall) for shortfall in artifact.shortfalls]
    native = compile_artifact(artifact, directory=tmp_path)
    for first, expected in ((np.float32(2.5), 2.5), (np.float32(-3.0), 1.0)):
        points = np.zeros((8, 3), np.float32)
        points[0, 0] = first
        execution = prepare_artifact_execution(
            native, {ids["points"]: points}
        ).run()
        actual = np.asarray(execution.buffers[output.id])
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual.item(), expected, rtol=0, atol=1e-6)
