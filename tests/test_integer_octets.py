"""Python's integer octet conversions lower through the shared source entry."""

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns


def _build(source, tmp_path, *, span=False):
    contract = ExtractionContract("extraction_contracts/program_extraction.yaml")
    if span:
        contract = contract.with_program_abi({
            "values": [{"function": "root", "parameter": "data", "storage": "span",
                        "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}],
            "records": {}, "bindings": [],
        })
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="integer_octets", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    entry, = exports
    audit = concordance_report(module)
    assert audit.splitlines()[0].endswith(", 0 finding(s)"), audit
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    native = compile_artifact(artifact, directory=tmp_path / "octets")
    param = dict(module.functions[entry].metadata["parameter_names"])["data"]
    return native, param, module, entry, outputs[entry]


def test_from_bytes_slice(tmp_path):
    native, param, _, _, (out,) = _build(
        'def root(data: bytes):\n    return int.from_bytes(data[0:4], "little")\n',
        tmp_path, span=True,
    )
    for source, expected in (([3, 0, 0, 0], 3), ([4, 3, 2, 255, 8], 0xff020304),
                             ([4, 3], 772), ([], 0)):
        run = prepare_artifact_execution(native, {param: np.array(source, dtype=np.int64)})
        run.run()
        assert run.buffers[out.id].item() == expected


def test_to_bytes(tmp_path):
    native, param, module, entry, _ = _build(
        'def root(data: int):\n    return data.to_bytes(4, "little")\n',
        tmp_path,
    )
    ports, = public_owned_sequence_returns(module, entry)
    for source, expected in ((3, [3, 0, 0, 0]), (0xff020304, [4, 3, 2, 255])):
        run = prepare_artifact_execution(native, {param: np.array([source], dtype=np.int64)})
        run.run()
        assert run.buffers[ports.length_id].item() == 4
        assert run.buffers[ports.data_id].tolist() == expected


def test_integer_byte_orders_and_sign(tmp_path):
    native, param, _, _, (little, big, signed) = _build(
        """def root(data: bytes):
    u = int.from_bytes(data, "little")
    v = int.from_bytes(data, "big")
    s = int.from_bytes(data, "big", signed=True)
    return u, v, s
""", tmp_path, span=True,
    )
    for source, expected in (
        ([255] * 8, (2**64 - 1, 2**64 - 1, -1)),
        ([128] + [0] * 7, (128, 2**63, -(2**63))),
        ([255, 1], (511, 65281, -255)),
        ([], (0, 0, 0)),
    ):
        run = prepare_artifact_execution(native, {param: np.array(source, dtype=np.int64)})
        run.run()
        assert tuple(run.buffers[v.id].item() for v in (little, big, signed)) == expected
