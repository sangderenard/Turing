"""A merge that selects a specialized formal is that formal.

Shrunk from backward_registry.index_adjoint's newaxis prelude,
``if isinstance(index, tuple) and any(item is None for item in index):
index = ...`` followed by ``result[index] = G``, with ``index`` specialized
to ``(slice(None), slice(2, 3, 1))``.  Once ``any`` folded, the merge of
``index`` took the formal's literal value and became a second constant.
The records the formal's specialization gives name only the formal's own
value, so the copy had none, and the region refused it ("region value ...
(const in function 'adjoint') has no settled dtype").

The reference is written out with NumPy: the program is the store of ``G``
into column 2 of a zero matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

SOURCE = '''
from src.common.tensors import AbstractTensor

def adjoint(G, source, index):
    if isinstance(index, tuple) and any(item is None for item in index):
        index = tuple(item for item in index if item is not None)
    result = AbstractTensor.zeros_like(source)
    result[index] = G
    return result

def root():
    source = AbstractTensor.tensor([
        [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0],
    ])
    G = AbstractTensor.tensor([[1.0], [2.0], [3.0], [4.0]])
    return adjoint(G, source, (slice(None), slice(2, 3, 1)))
'''


def _expected():
    result = np.zeros((4, 3))
    result[:, 2:3] = np.array([[1.0], [2.0], [3.0], [4.0]])
    return result


def _lowered():
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, exports = lower_ast_source_to_ssa(
        SOURCE, "root", name="merge_selecting_specialized_formal",
        extraction_contract=str(CONTRACT), progress=lambda _message: None,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
    )
    root = module.functions[exports[0]]
    outputs = [
        int(value.id)
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret" and not instruction.attributes.get("fault_exit")
        for value in instruction.args
    ]
    return module, exports[0], outputs


def _run_c(tmp_path, lowered):
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, export, outputs = lowered
    artifact = emit_ssa_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "c")
    execution = artifact.prepare_execution({}).run()
    return np.asarray(execution.buffers[outputs[0]], dtype=np.float64)


def _run_llvm(tmp_path, lowered):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    module, export, outputs = lowered
    emitted = emit_ssa_function_to_llvm(module, export)
    assert not emitted.shortfalls, emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tmp_path / "llvm")
    execution = prepare_artifact_execution(artifact, {}).run()
    return np.asarray(execution.buffers[outputs[0]], dtype=np.float64)


@pytest.mark.parametrize("run", [_run_c, _run_llvm], ids=["c", "llvm"])
def test_store_through_a_merge_of_a_specialized_index_formal(tmp_path, run):
    result = run(tmp_path, _lowered())
    np.testing.assert_array_equal(result.reshape(4, 3), _expected())
