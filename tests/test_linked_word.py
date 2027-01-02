"""A linked record byte column reaches a specialized slice decoder."""
import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def test_linked_word(tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        """class Block:
    def __init__(self, key: bytes):
        self.key = key

    def read(self):
        def word(data, i):
            return int.from_bytes(data[4*i:4*i+4], "little")
        return word(self.key, 0) + word(self.key, 1)

def root(data: bytes):
    return Block(data).read()
""", "root", name="linked_word",
        extraction_contract=ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
            "records": {}, "bindings": [], "values": [
                {"function":"root", "parameter":"data", "storage":"span", "dtype":"int64", "rank":1,
                 "python_type":"builtins.bytes"},
            ],
        }),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "static")
    parameter = dict(module.functions[entry].metadata["parameter_names"])["data"]
    output, = outputs[entry]
    for data, expected in (([1, 0, 0, 0, 7, 0, 0, 0], 8), ([255, 0, 0, 0, 1], 256)):
        run = prepare_artifact_execution(native, {parameter: np.array(data, dtype=np.int64)})
        run.run()
        assert run.buffers[output.id].item() == expected
