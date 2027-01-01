"""An octet literal keeps its own type and origin through native planning."""

import numpy as np

from src.compiler.concordance_declarations import SOURCE_LITERAL_VALUE, SOURCE_VALUE_CLASS
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def test_literal_bytes_prefix(tmp_path):
    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_program_abi({
        "values": [{"function": "read", "parameter": "data", "storage": "span",
                    "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}],
        "records": {}, "bindings": [],
    })
    module, _, exports = lower_ast_source_to_ssa(
        r"""def read(data: bytes) -> bytes:
    return b'k\x00\xff' + data
""", "read", name="literal_octets", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    book = module.metadata["identity_book"]
    literals = book.page(SOURCE_LITERAL_VALUE)
    rows = [r for r in literals.rows() if literals.latest(r) == b"k\x00\xff"]
    assert rows
    for row in rows:
        fact = book.latest_ref(SOURCE_VALUE_CLASS, row)
        assert book.page(SOURCE_VALUE_CLASS).latest(row)[:2] == ("builtins.bytes", 1)
        # A canonical class is a relabel of its ingestion class. The
        # latter is derived from that same occurrence's original literal.
        literal = book.latest_ref(SOURCE_LITERAL_VALUE, row)
        sources = {cause for cause, _ in book.edges_into(fact)}
        if literal not in sources:
            original, = (ref for ref in sources if ref.page == SOURCE_VALUE_CLASS)
            origin = book.latest_ref(SOURCE_LITERAL_VALUE, original.row)
            assert origin in {cause for cause, _ in book.edges_into(original)}
            assert origin in {cause for cause, _ in book.edges_into(literal)}
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "octets")
    params = dict(module.functions[entry].metadata["parameter_names"])
    ports, = public_owned_sequence_returns(module, entry)
    run = prepare_artifact_execution(native, {
        params["data"]: np.array([31, 65], dtype=np.int64),
    })
    run.run()
    assert run.buffers[ports.data_id].tolist() == [107, 0, 255, 31, 65]
    assert run.buffers[ports.length_id].item() == 5
