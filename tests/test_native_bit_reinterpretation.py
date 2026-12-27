import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def test_native_binary64_bitcast_keeps_every_bit(tmp_path):
    source = """
from src.common.tensors.abstraction_methods.bit_reinterpretation import (
    float64_bits_to_int64, int64_bits_to_float64,
)

def root(word: int, value: float):
    return int64_bits_to_float64(word), float64_bits_to_int64(value)
"""
    module, outputs, exports = lower_ast_source_to_ssa(
        source,
        "root",
        extraction_contract=ExtractionContract(
            "extraction_contracts/program_extraction.yaml",
        ),
        progress_bars=False,
    )
    entry = exports[0]
    names = dict(module.functions[entry].metadata["parameter_names"])
    as_float, as_word = outputs[entry]
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.shortfalls == ()
    native = compile_artifact(emitted, directory=tmp_path)

    patterns = np.array(
        [0, 1, 0x3FF0000000000000, 0x8000000000000000, 0x7FF0000000000000,
         0x7FF8350000000001, 0xFFFFFFFFFFFFFFFF],
        dtype=np.uint64,
    )
    for pattern in patterns:
        bits = np.array([pattern], dtype=np.uint64)
        buffers = prepare_artifact_execution(native, {
            names["word"]: bits.view(np.int64),
            names["value"]: bits.view(np.float64),
        }).run().buffers
        assert buffers[as_float.id].dtype == np.float64
        assert buffers[as_word.id].dtype == np.int64
        np.testing.assert_array_equal(buffers[as_float.id].view(np.uint64), bits)
        np.testing.assert_array_equal(buffers[as_word.id].view(np.uint64), bits)
