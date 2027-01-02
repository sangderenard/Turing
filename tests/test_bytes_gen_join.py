"""Narrow source-entry checks for resident bytes consumed in generator order."""

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def _build(source, tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="bytes_gen_join",
        extraction_contract=ExtractionContract("extraction_contracts/program_extraction.yaml"),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "llvm")
    param = dict(module.functions[entry].metadata["parameter_names"])["data"]

    def run(value):
        execution = prepare_artifact_execution(native, {
            param: np.array([value], dtype=np.int64),
        }).run()
        return tuple(execution.buffers[out.id].item() for out in outputs[entry])

    return run


def test_generator_bytes_join(tmp_path):
    run = _build("""def root(data: int):
    packed = b"".join(int(data + i - 1).to_bytes(4, "little") for i in range(1, 3))
    return len(packed), packed[0], packed[1], packed[3], packed[4], packed[5], packed[7]
""", tmp_path)
    assert run(255) == (8, 255, 0, 0, 0, 1, 0)
    assert run(0x80000203) == (8, 3, 2, 128, 4, 2, 128)


def test_extend_returned_bytes(tmp_path):
    run = _build("""def pack(value: int) -> bytes:
    return value.to_bytes(4, "little")

def root(data: int):
    out = bytearray()
    out.extend(pack(data))
    return len(out), out[0], out[1], out[2], out[3]
""", tmp_path)
    assert run(0xFF800103) == (4, 3, 1, 128, 255)
