"""A union-typed parameter whose omitted default folds away in a specialized
callee retires its per-arm payload formals together with its tag.

Program: ``AbstractTensor.norm(offsets, dim=1)`` (YoungMan
``configure_geometry``) with ``norm(x, ord: Union[int, str] = 2, dim=None,
keepdim=False)``.  The specialization folds ``ord``'s value tests; its tag
formal was retired but the ``builtins.int``/``builtins.str`` payload formals
stayed, and no call operand binds them ("native union call requires exact
per-alternative physical frame binding ... arm 'builtins.int'").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.linalg import norm
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from tests.test_sequence_contract_concordance import (
    c_backend_repository_ssa_reference,
)


def test_omitted_union_default_lowers_and_runs_on_llvm(tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        "from src.common.tensors.abstraction import AbstractTensor\n"
        "def entry():\n"
        "    offsets = AbstractTensor.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],"
        " [0.0, 3.0, 4.0]], dtype='float64', device='cpu')\n"
        "    return AbstractTensor.norm(offsets, dim=1)\n",
        "entry",
        extraction_contract=ExtractionContract(
            Path("extraction_contracts/program_extraction.yaml")
        ),
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_code_references={"norm": norm},
        progress=lambda _message: None,
        progress_bars=False,
    )
    export, = exports
    for function in module.functions.values():
        tagged_subjects = {
            (argument.accounting or {}).get("native_type_tag_for_value_id")
            for argument in function.args
        }
        for argument in function.args:
            subject = (argument.accounting or {}).get(
                "native_value_union_source_id"
            )
            if (argument.accounting or {}).get("native_value_union_alternative"):
                assert subject in tagged_subjects, (
                    function.name, argument.id, subject,
                )
    artifact = emit_ssa_function_to_llvm(module, export)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    execution = prepare_artifact_execution(native, {}).run()
    lengths, = (
        np.asarray(execution.buffers[value.id]) for value in outputs[export]
    )
    assert lengths.tolist() == [0.0, 1.0, 5.0]
