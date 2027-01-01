"""A repeated integer subexpression bounds a slice before its list is copied."""

import numpy as np

from src.compiler.concordance_declarations import SOURCE_INTEGER_OCTETS, SOURCE_INT_RANGE
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


SOURCE = """
def root(data: bytes, i: int, offset: int):
    def w32(data, i):
        return int.from_bytes(data[4*i:4*i+4], "little")
    state = [offset, w32(data, i)]
    copied = state[:]
    return copied[0] + copied[1]
"""


def test_word_interval_in_copied_list(tmp_path):
    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": "data", "storage": "span",
             "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"},
        ],
    })
    module, outputs, exports = lower_ast_source_to_ssa(
        SOURCE, "root", name="word_interval", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    book = module.metadata["identity_book"]
    conversions = book.page(SOURCE_INTEGER_OCTETS)
    words = [row for row in conversions.rows()
             if conversions.latest(row).operation == "int_from_bytes"]
    assert words
    for row in words:
        conversion = conversions.latest(row)
        assert (conversion.octet_limit, conversion.integer_dtype) == (4, "int64")
        assert book.page(SOURCE_INT_RANGE).latest(row) == (0, 0xffffffff)
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "word")
    params = dict(module.functions[entry].metadata["parameter_names"])
    output, = outputs[entry]
    data = np.array([1, 0, 0, 0, 255, 255, 255, 255, 2, 1], dtype=np.int64)
    for index, expected in ((0, -6), (1, 0xffffffff - 7), (2, 251), (7, -7)):
        run = prepare_artifact_execution(native, {
            params["data"]: data,
            params["i"]: np.array([index], dtype=np.int64),
            params["offset"]: np.array([-7], dtype=np.int64),
        }).run()
        assert run.buffers[output.id].dtype == np.dtype("int64")
        assert run.buffers[output.id].item() == expected
