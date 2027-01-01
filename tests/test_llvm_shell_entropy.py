"""OS bytes are native shell results, including across authored calls."""
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


SHEET = Path("extraction_contracts/program_extraction.yaml")
LOCAL = """
import os

def root(n: int) -> int:
    data = os.urandom(n)
    return len(data)
"""
LINKED = """
from os import urandom as draw

def acquire(n: int) -> bytes:
    return draw(n)

def root(n: int):
    data = acquire(n)
    word = int.from_bytes(data[0:4], "little")
    return len(data), word, data[0], data[1], data[2], data[3]
"""


def _lower(source, contract):
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="shell_entropy", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    return module, entry, outputs[entry]


def _build(source, tmp_path):
    contract = ExtractionContract(SHEET)
    module, entry, outputs = _lower(source, contract)
    identity = contract.decide(os.urandom).subject.identity
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots and not artifact.needs_prng_runtime
    thunk, = artifact.external_reference_thunks
    assert thunk["identity"] == artifact.entropy_plan["identity"] == identity
    assert thunk["result_dtype"] == "bytes_sequence"
    assert thunk["native_abi"] == "turing-system-v1"
    assert thunk["runtime_owner"] == "shell"
    assert f'call void @{thunk["symbol"]}(' in artifact.llvm_ir
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    parameter = dict(module.functions[entry].metadata["parameter_names"])["n"]

    def run(count):
        execution = prepare_artifact_execution(native, {
            parameter: np.array([count], dtype=np.int64),
        }).run()
        return tuple(execution.buffers[out.id].item() for out in outputs)

    return run


def test_runtime_sized_shell_bytes(tmp_path):
    run = _build(LOCAL, tmp_path)
    for count in (0, 48, 513):
        assert run(count) == (count,)
    with pytest.raises(RuntimeError, match="validation failed"):
        run(-1)
    assert run(8) == (8,)


def test_linked_shell_bytes_to_integer(tmp_path):
    run = _build(LINKED, tmp_path)
    for count in (4, 48, 513):
        length, word, a, b, c, d = run(count)
        assert length == count
        assert all(0 <= value <= 255 for value in (a, b, c, d))
        assert word == a + 256 * b + 65536 * c + 16777216 * d


def test_entropy_requires_llvm_shell_profile(tmp_path):
    policy = yaml.safe_load(SHEET.read_text(encoding="utf-8"))
    rule, = (rule for rule in policy["rules"] if rule["id"] == "native-os-urandom-bytes-result")
    rule["parameters"]["shell_profiles"] = ["fortran"]
    path = tmp_path / "without_llvm.yaml"
    path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    module, entry, _ = _lower(LOCAL, ExtractionContract(path))
    with pytest.raises(ValueError, match="not authorized for the native LLVM shell"):
        emit_ssa_function_to_llvm(module, entry)
