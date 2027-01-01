"""A selected guard only excludes the exits that its control proof rejects."""

import numpy as np

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.common.tensors.linalg import norm
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


DYNAMIC_GUARD = """
def choose(x: int, order: int) -> int:
    if x > 0:
        return x * x
    if order == 2:
        return x + 9
    return x - 1

def root(x: int) -> int:
    return choose(x, 2)
"""


FULL_NORM = """
from src.common.tensors import AbstractTensor

def root(x):
    return AbstractTensor.norm(x)
"""


def _check(tmp_path, source, cases, **options):
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="live_terminal_returns",
        progress=lambda _: None, progress_bars=False, **options,
    )
    report = concordance_report(module)
    assert "0 finding(s)" in report, report
    entry, = exports
    parameter = dict(module.functions[entry].metadata["parameter_names"])["x"]
    output, = outputs[entry]
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.complete, emitted.shortfalls
    native = compile_artifact(emitted, directory=tmp_path / "llvm")
    for x, expected in cases:
        execution = prepare_artifact_execution(
            native, {parameter: np.asarray(x)}
        ).run()
        assert execution.buffers[output.id].item() == expected


def test_later_selected_guard_preserves_earlier_dynamic_return(tmp_path):
    _check(tmp_path, DYNAMIC_GUARD, (([4], 16), ([-4], 5)),
           extraction_contract="extraction_contracts/program_extraction.yaml")


def test_full_norm_preserves_the_nested_return(tmp_path):
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": "x", "storage": "span",
             "rank": 1, "dtype": "float64", "shape": [3],
             "python_type": "AbstractTensor"},
        ],
    })
    _check(tmp_path, FULL_NORM, (([3.0, 4.0, 0.0], 5.0),),
           extraction_contract=contract, tensor_code_references={"norm": norm},
           tensor_ssa_reference=c_backend_repository_ssa_reference())
