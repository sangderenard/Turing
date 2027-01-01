"""A static method must receive the types of the indexed actuals at its own call."""
import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def test_staticmethod_typed_slice_recurrence(tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        """class Mixer:
    def __init__(self, n: int):
        self.n = n

    @staticmethod
    def combine(a, b):
        return a + b, b

    def mix(self):
        words = [11, self.n]
        copied = words[:]
        for i in range(2):
            copied[0], copied[1] = self.combine(copied[0], copied[1])
        return copied[0]

def root(n: int):
    return Mixer(n).mix()
""", "root", name="static_method_rows",
        extraction_contract=ExtractionContract("extraction_contracts/program_extraction.yaml"),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "static")
    parameter = dict(module.functions[entry].metadata["parameter_names"])["n"]
    output, = outputs[entry]
    for n in (3, -7, 2**54):
        run = prepare_artifact_execution(native, {parameter: np.array([n], dtype=np.int64)})
        run.run()
        assert run.buffers[output.id].item() == 11 + 2*n
