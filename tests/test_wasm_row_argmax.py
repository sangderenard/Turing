"""Exercise the classifier's row reduction through the public Python compiler."""
from pathlib import Path
import shutil

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_wasm_backend import emit_ssa_module_to_wasm_core, prepare_wasm_core_execution
from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference


@pytest.mark.skipif(shutil.which("node") is None, reason="Node executes the emitted WASM")
def test_row_argmax_preserves_first_tie_nan_and_float64_order():
    scores = np.array([[1, 4, 4], [-7, -8, -4], [2, np.nan, np.nan],
                       [1, 1 + 2**-40, 0], [np.nan, 1, 3]], dtype=np.float64)
    contract = ExtractionContract(Path(__file__).resolve().parents[1] /
                                  "extraction_contracts/program_extraction.yaml")
    contract = contract.with_program_abi({"records": {}, "bindings": [], "values": [
        dict(function="choose", parameter="scores", storage="span", dtype="float64", rank=2,
             shape=list(scores.shape), python_type="src.common.tensors.abstraction.AbstractTensor")
    ]})
    mod, outputs, exports = lower_ast_source_to_ssa(
        "def choose(scores):\n    return scores.argmax(dim=1)", "choose",
        extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress_bars=False, progress=lambda _: None)
    entry = exports[0]
    artifact = emit_ssa_module_to_wasm_core(mod, entry)
    assert artifact.complete, artifact.shortfalls
    source = mod.functions[entry].args[0]
    execution = prepare_wasm_core_execution(artifact, {source.id: scores})
    try:
        actual = execution.run().buffers[outputs[entry][0].id]
        np.testing.assert_array_equal(actual.reshape(-1), scores.argmax(axis=1))
        assert actual.dtype == np.int64
    finally:
        execution.close()
