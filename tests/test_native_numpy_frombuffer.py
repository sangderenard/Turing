import json
from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


def _compile_bytes_row(source, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    contract = ExtractionContract(
        repo / "extraction_contracts/program_extraction.yaml",
    ).with_program_abi({
        "records": {},
        "bindings": [],
        "values": [
            {"function": "root", "parameter": "request", "storage": "span",
             "rank": 1, "dtype": "int64", "python_type": "builtins.bytes"},
            {"function": "root", "parameter": "lanes", "storage": "scalar",
             "rank": 0, "dtype": "int64", "python_type": "builtins.int"},
        ],
    })
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    decoded = [
        module.tensor_tables[function.name].by_id(instruction.res.id)
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
        and instruction.attributes.get("callee") == "decode_octets_float64"
    ]
    tensor, = decoded
    assert tensor.dtype == "float64"
    assert tensor.metadata_state == "dynamic"
    assert tensor.heap_owner_value_id is not None
    assert tensor.element_count_value_id is not None
    entry = exports[0]
    names = dict(module.functions[entry].metadata["parameter_names"])
    result, = outputs[entry]
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.shortfalls == ()
    native = compile_artifact(emitted, directory=tmp_path)

    namespace = {}
    exec(source, namespace)

    def execute(payload, lanes):
        octets = np.asarray(list(payload), dtype=np.int64)
        feeds = {names["request"]: octets, names["lanes"]: np.asarray(lanes, dtype=np.int64)}
        buffers = prepare_artifact_execution(native, feeds).run().buffers
        np.testing.assert_array_equal(octets, list(payload))
        assert buffers[result.id].dtype == np.float64
        return buffers[result.id].item()
    return execute, namespace["root"]


@pytest.mark.parametrize("offset", [0, 1], ids=["saved-row", "keyword-dtype"])
def test_bytes_frombuffer_runtime_reshape_matches_numpy(tmp_path, offset):
    repo = Path(__file__).resolve().parents[1]
    cases = json.loads(
        (repo / "tools/python_rows/repro_cases.json").read_text(encoding="utf-8"),
    )
    source = cases["frombuffer_f64"]["source"]
    if offset:
        source = """import numpy as arrays

def root(request, lanes):
    rows = arrays.frombuffer(request, dtype="<f8", offset=1).reshape(5, lanes)
    return float(rows[2].max())
"""
    prefix = b"@" * offset
    execute, reference = _compile_bytes_row(source, tmp_path)

    for lanes in (1, 3, 7):
        values = np.linspace(-11.0, 3.0, 5 * lanes, dtype="<f8")
        # A positive explicit count ignores extra bytes, including a partial
        # trailing element. The reshape must see the decoded count, not len.
        payload = prefix + values.tobytes() + (b"" if offset else b"!")
        assert execute(payload, lanes) == reference(payload, lanes)

    values = np.zeros((5, 3), dtype="<f8")
    values[2] = [np.inf, np.nan, 0.0]
    payload = prefix + values.tobytes()
    assert np.isnan(execute(payload, 3)) and np.isnan(reference(payload, 3))
    values[2] = [0.0, 0.0, -0.0]
    payload = prefix + values.tobytes()
    assert np.signbit(execute(payload, 3)) == np.signbit(reference(payload, 3))

    invalid = ((prefix + bytes(8), 2), (prefix, 0))
    if offset:
        invalid += ((prefix + values.tobytes() + b"!", 3), (b"", 1))
    for payload, lanes in invalid:
        with pytest.raises(ValueError):
            reference(payload, lanes)
        with pytest.raises(ValueError):
            execute(payload, lanes)


def test_bytes_frombuffer_literal_reshape_checks_the_live_count(tmp_path):
    source = """import numpy as np

def root(request, lanes):
    rows = np.frombuffer(request, np.float64, lanes).reshape(2, 3)
    return float(rows[1, 0])
"""
    execute, reference = _compile_bytes_row(source, tmp_path)
    payload = np.linspace(-2.0, 3.0, 12, dtype="<f8").tobytes()
    assert execute(payload, 6) == reference(payload, 6)

    for lanes in (4, 8):
        with pytest.raises(ValueError, match="cannot reshape"):
            reference(payload, lanes)
        with pytest.raises(ValueError, match="invalid reshape shape"):
            execute(payload, lanes)
