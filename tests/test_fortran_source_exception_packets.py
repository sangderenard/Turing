"""The retained octet compression guard crosses Fortran's native packet ABI."""

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.compression.octet_lz import _compression_effort
from src.compiler.concordance_declarations import (
    FORTRAN_EXCEPTION_OPERATION, SOURCE_EXCEPTION_OPERATION,
)
from src.compiler.fortran_c_shell import compile_fortran_module_c_shell
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.native_faults import NativeValueError
from src.compiler.identity_concordance import concordance_report
from src.compiler.project_compilation_product import (
    _load_pickle_artifact, compile_project_call,
)
from src.compiler.ssa_fortran_backend import (
    FortranCoreNative, emit_module, fortran_compiler,
)


def test_retained_compression_effort_fortran_packet(tmp_path):
    if fortran_compiler() is None:
        pytest.skip("native Fortran compiler unavailable")
    source = Path(__file__).resolve().parents[1] / "src/common/tensors/compression/octet_lz.py"
    receipt = compile_project_call(
        source, "_compression_effort", tmp_path / "project",
        progress=lambda _: None, progress_bars=False,
    )
    assert receipt["repository_ssa_complete"]
    module, outputs, exports = _load_pickle_artifact(tmp_path / "project/repository-ssa.pkl")
    root, = exports
    emitted = emit_module(
        module, name="compression_effort_exception_packet",
        outputs=outputs, extra_roots=exports, progress=lambda _: None,
    )
    assert emitted.complete, emitted.shortfalls
    assert emitted.exception_packet_runtime

    book = module.metadata["identity_book"]
    rows = tuple(book.page(FORTRAN_EXCEPTION_OPERATION).rows())
    assert len(rows) == 3
    assert {book.page(FORTRAN_EXCEPTION_OPERATION).latest(row)[0] for row in rows} == {
        "ExceptionNone", "ExceptionMake", "ExceptionRaise",
    }
    for row in rows:
        source_cell = row[0]
        assert source_cell.page == SOURCE_EXCEPTION_OPERATION
        assert source_cell in {
            cause for cause, _stage in book.edges_into(
                book.latest_ref(FORTRAN_EXCEPTION_OPERATION, row))
        }
    assert "0 finding(s)" in concordance_report(module)

    built = compile_fortran_module_c_shell(
        emitted, {}, tmp_path / "native", entrypoint=root,
        name="compression_effort_exception_packet", library=True,
    )
    core = FortranCoreNative(
        built.executable_path, emitted.api.entry_point(root), emitted.api,
    )
    for level in (1, 5, 9, 0, 10, 3):
        if level in (0, 10):
            with pytest.raises(NativeValueError) as raised:
                core.prepare_execution({0: np.array([level], dtype=np.int64)}).run()
            assert raised.value.native_exception_type == "builtins.ValueError"
            assert str(raised.value) == "octet compression level must be an integer in [1, 9]"
        else:
            result = core.prepare_execution({0: np.array([level], dtype=np.int64)}).run()
            assert (int(result.buffers[10][0]), int(result.buffers[17][0])) == _compression_effort(level)

    # A source operation without its exact identity cannot enter this lane.
    module, outputs, exports = _load_pickle_artifact(tmp_path / "project/repository-ssa.pkl")
    root, = exports
    make, = (
        instruction for block in module.functions[root].blocks.values()
        for instruction in block.instrs if instruction.op == "ExceptionMake"
    )
    del make.attributes["exception_operation_cell"]
    damaged = emit_module(
        module, outputs=outputs, extra_roots=exports, progress=lambda _: None,
    )
    assert not damaged.complete
    assert any(
        "exact source contract" in item.reason
        for item in damaged.shortfalls if item.op == "ExceptionMake"
    )


@pytest.mark.parametrize("raise_line, refusal", (
    ('raise ValueError(f"bad {n}")', "owned native message ABI"),
    ('raise ValueError("bad", n)', "owned native payload ABI"),
    ('raise ValueError("bad") from n', "owned native cause-chain ABI"),
))
def test_unowned_exception_payloads_refuse_fortran(raise_line, refusal):
    source = (
        "def root(n: int) -> int:\n"
        "    if n < 0:\n"
        f"        {raise_line}\n"
        "    return n + 1\n"
    )
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    )
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    artifact = emit_module(
        module, outputs=outputs, extra_roots=exports, progress=lambda _: None,
    )
    assert not artifact.complete
    assert any(
        item.op == "ExceptionMake" and refusal in item.reason
        for item in artifact.shortfalls
    )
