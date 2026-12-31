"""An integer list display materialized as a float tensor keeps the
display's exact row count.

Program: ``AbstractTensor.tensor([[1, 1, 1], [-1, -1, 1], ...],
dtype=self.precision)`` (YoungMan ``define_offsets``).  The display's
resident arena had rows only from a consumer's static shape; the int64
column read by the float64 cast was a dynamic input, so its FIXED arena
had no proven capacity (LLVM: "dynamic-growth-unavailable") and the cast
asked the caller for an element count no caller supplies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from tests.test_sequence_contract_concordance import (
    c_backend_repository_ssa_reference,
)

FLAT = """
def entry():
    values = AbstractTensor.tensor([[1, 1, 1], [-1, -1, 1]], dtype="float64", device="cpu")
    values /= 2.0
    return values
"""

METHOD = """
class Shape:
    def __init__(self, geometry="tetrahedron"):
        self.geometry = geometry
        self.device = "cpu"
        self.precision = "float64"
    def configure(self, density):
        if self.geometry == "square":
            values = AbstractTensor.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=self.precision, device=self.device)
        elif self.geometry == "tetrahedron":
            values = AbstractTensor.tensor([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=self.precision, device=self.device)
        else:
            raise ValueError(self.geometry)
        values /= density
        return values
def entry():
    return Shape("tetrahedron").configure(2.0)
"""


@pytest.mark.parametrize(("source", "expected"), (
    (FLAT, [[0.5, 0.5, 0.5], [-0.5, -0.5, 0.5]]),
    (METHOD, [[0.5, 0.5, 0.5], [-0.5, -0.5, 0.5],
              [-0.5, 0.5, -0.5], [0.5, -0.5, -0.5]]),
), ids=("flat", "method"))
def test_int_display_cast_to_float_runs_on_llvm(tmp_path, source, expected):
    module, outputs, exports = lower_ast_source_to_ssa(
        "from src.common.tensors.abstraction import AbstractTensor\n" + source,
        "entry",
        extraction_contract=ExtractionContract(
            Path("extraction_contracts/program_extraction.yaml")
        ),
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        python_bindings={"AbstractTensor": AbstractTensor},
        progress=lambda _message: None,
        progress_bars=False,
    )
    export, = exports
    artifact = emit_ssa_function_to_llvm(module, export)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    execution = prepare_artifact_execution(native, {}).run()
    values, = (
        np.asarray(execution.buffers[value.id]) for value in outputs[export]
    )
    assert values.dtype == np.float64
    assert values.tolist() == expected
