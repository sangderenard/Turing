"""An indexed read supplies a callee that writes back into the same slice."""

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


@pytest.mark.parametrize(("returns", "targets"), [
    ("a + b", "copied[0]"),
    ("a + b, b", "copied[0], copied[1]"),
], ids=["scalar", "tuple"])
def test_typed_slice_recurrence_through_call(tmp_path, returns, targets):
    module, outputs, exports = lower_ast_source_to_ssa(
        f"""def combine(a, b):
    return {returns}

def root(n: int):
    words = [11, n]
    copied = words[:]
    for i in range(2):
        {targets} = combine(copied[0], copied[1])
    return copied[0], words[0]
""", "root", name="copied_rows",
        extraction_contract=ExtractionContract("extraction_contracts/program_extraction.yaml"),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "copied")
    parameter = dict(module.functions[entry].metadata["parameter_names"])["n"]
    result, original = outputs[entry]
    for n in (3, -7, 2**54):
        run = prepare_artifact_execution(native, {parameter: np.array([n], dtype=np.int64)})
        run.run()
        assert run.buffers[result.id].item() == 11 + 2*n
        assert run.buffers[original.id].item() == 11
