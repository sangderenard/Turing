"""A definition pursued from an imported module gets the same source identity
washes as the entry text.

Program: YoungMan ``CompositeGeometry.configure_geometry`` imported from
``young_man_algorithm``.  Its ``AbstractTensor.tensor([(0, 1), (0, 2), ...],
dtype="int64")`` stayed a nested display because the discovered class arrived
without its module's imports, so no ``AbstractTensor`` spelling was proven; the
display became a two-column resident arena and tensor materialization refused
it ("tensor materialization requires one resident sequence value column").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.tensors import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from tests.test_sequence_contract_concordance import (
    c_backend_repository_ssa_reference,
)


class PursuedEdgeShape:
    def __init__(self, geometry="triangle"):
        self.geometry = geometry
        self.device = "cpu"

    def configure(self):
        if self.geometry == "fan":
            edge_pairs = AbstractTensor.tensor([(0, 1), (1, 2), (2, 0)], dtype="int64", device=self.device)
        elif self.geometry == "triangle":
            edge_pairs = AbstractTensor.tensor([(0, 1), (0, 2), (1, 2)], dtype="int64", device=self.device)
        else:
            raise ValueError(self.geometry)
        return edge_pairs[:, 0], edge_pairs


def test_pursued_definition_washes_rectangular_tensor_literal(tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        "from tests.test_pursued_definition_identity_wash import PursuedEdgeShape\n"
        "def entry():\n"
        "    return PursuedEdgeShape('triangle').configure()\n",
        "entry",
        extraction_contract=ExtractionContract(
            Path("extraction_contracts/program_extraction.yaml")
        ),
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _message: None,
        progress_bars=False,
    )
    export, = exports
    artifact = emit_ssa_function_to_llvm(module, export)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    execution = prepare_artifact_execution(native, {}).run()
    column, pairs = (
        np.asarray(execution.buffers[value.id]) for value in outputs[export]
    )
    assert column.tolist() == [0, 0, 1]
    assert pairs.reshape(3, 2).tolist() == [[0, 1], [0, 2], [1, 2]]
