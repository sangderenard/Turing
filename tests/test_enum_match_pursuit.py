"""Static enum dispatch must not activate unreachable resource scopes."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction_methods.random import PRNG_SYS
from src.compiler.exception_graph import MissingResourceControlTopology
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def _resource(x):
    with tempfile.NamedTemporaryFile(delete=True) as handle:
        return handle.tell() + x


def _dispatch(x: int, source: PRNG_SYS):
    match source:
        case PRNG_SYS.OS_URANDOM:
            return x + 7
        case PRNG_SYS.DISK_TIMING:
            return _resource(x)
        case _:
            return x - 3


def _lower(body):
    return lower_ast_source_to_ssa(
        "def root(x: int):\n    " + body + "\n", "root", name="enum_choice",
        python_bindings={"dispatch": _dispatch, "Kind": PRNG_SYS},
        extraction_contract=ExtractionContract(
            Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
        ), progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )


def test_declared_enum_choice_excludes_unreachable_resource(tmp_path):
    module, outputs, exports = _lower("return dispatch(x, Kind.OS_URANDOM)")
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    entry, = exports
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "enum")
    param = dict(module.functions[entry].metadata["parameter_names"])["x"]
    result, = outputs[entry]
    execution = prepare_artifact_execution(native, {param: np.array([11], dtype=np.int64)})
    assert execution.run().buffers[result.id].item() == 18


def test_second_caller_keeps_selected_resource_live():
    with pytest.raises(MissingResourceControlTopology):
        _lower("return dispatch(x, Kind.OS_URANDOM) + dispatch(x, Kind.DISK_TIMING)")
