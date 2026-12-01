"""An integer index of a local ``bytes``/``bytearray`` is an ``int``.

Issue c50fc68676124cabbfd8f927d0db4015: ``out = bytearray(); ...;
out[0]`` was refused with ``missing_source_value_class`` at the host-scalar
gate.  The local base had its class (``builtins.bytearray``, resolved
builtin aggregate result) but its element read had none; only a bytes
*parameter* element read settled, through its ABI span dtype.  The read now
takes ``builtins.int`` from the base's exact class cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.concordance_declarations import SOURCE_VALUE_CLASS
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

SOURCES = {
    # The issue's reproduction: a grown local bytearray.
    "appended": (
        "def mk(data: bytes) -> int:\n"
        "    out = bytearray()\n"
        "    for x in data:\n"
        "        out.append(x)\n"
        "    return out[0] + 1\n"
    ),
    # A local immutable bytes: the other arm of the rule, with no ABI dtype.
    "immutable": (
        "def mk(data: bytes) -> int:\n"
        "    out = bytes(data)\n"
        "    return out[1 % len(out)] + 1\n"
    ),
    # Control: a bytes parameter element read already lowered.
    "parameter": (
        "def mk(data: bytes) -> int:\n"
        "    return data[0] + 1\n"
    ),
}
ROOT = "\ndef root(data: bytes) -> int:\n    return mk(data)\n"


def _lowered(source, name):
    contract = ExtractionContract(CONTRACT).with_program_abi({
        "values": [{"function": "root", "parameter": "data",
                    "storage": "span", "dtype": "int64", "rank": 1,
                    "python_type": "builtins.bytes"}],
        "records": {}, "bindings": [],
    })
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name=name, extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _message: None, progress_bars=False,
    )
    root = module.functions[exports[0]]
    outputs = [
        value
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret" and not instruction.attributes.get("fault_exit")
        for value in instruction.args
    ]
    return module, exports[0], dict(root.metadata["parameter_names"]), outputs


def _run(module, export, parameters, outputs, lane, tmp_path, data):
    feeds = {parameters["data"]: np.frombuffer(data, dtype=np.uint8)}
    if lane == "c":
        from src.compiler.ssa_c_backend import emit_ssa_to_c

        artifact = emit_ssa_to_c(module, export)
        assert artifact.complete, artifact.shortfalls
        artifact.compile(tmp_path / "native")
        execution = artifact.prepare_execution(feeds).run()
    else:
        from src.compiler.ssa_llvm_backend import (
            compile_artifact, emit_ssa_function_to_llvm,
            prepare_artifact_execution,
        )

        emitted = emit_ssa_function_to_llvm(module, export)
        assert not emitted.shortfalls, emitted.shortfalls
        artifact = compile_artifact(emitted, directory=tmp_path / "llvm")
        execution = prepare_artifact_execution(artifact, feeds).run()
    return int(execution.buffers[int(outputs[0].id)].reshape(-1)[0])


@pytest.mark.parametrize("result", ("out[0] + 1", "len(out) + 1"))
def test_bytearray_copy_of_parameter_lowers_and_runs(tmp_path, result):
    # Issue ee6c16875f6445dcb0ba329fe1581bf7: ``bytearray(data)`` was refused
    # at the final concordance ("mutable constructor copy lacks its exact
    # source operand or class lineage") because the base row's source class
    # came from the annotation and the live specialization's from the call
    # argument.  Both are ``builtins.bytes``, so the live copy discharges it.
    source = (
        "def mk(data: bytes) -> int:\n"
        "    out = bytearray(data)\n"
        f"    return {result}\n"
    ) + ROOT
    module, export, parameters, outputs = _lowered(source, "bytes_element_copied")
    assert len(outputs) == 1
    namespace = {}
    exec(source, namespace)
    # The C lane of ``len(out)`` used to stop at the root formal's storage
    # proof (private-root-storage-unproven, issue
    # 773b094fbc1547d7a41b941c14775d16); both lanes run it now.
    for lane in ("c", "llvm"):
        for index, data in enumerate((b"\x00", b"\x07\x01", b"\xff\x02\x03")):
            assert _run(
                module, export, parameters, outputs, lane,
                tmp_path / f"{lane}{index}", data,
            ) == namespace["root"](data), (lane, data)


@pytest.mark.parametrize("variant", tuple(SOURCES))
def test_bytes_element_read_is_int_and_runs(tmp_path, variant):
    source = SOURCES[variant] + ROOT
    module, export, parameters, outputs = _lowered(source, f"bytes_element_{variant}")
    assert len(outputs) == 1
    if variant != "parameter":
        book = module.metadata["identity_book"]
        page = book.page(SOURCE_VALUE_CLASS)
        facts = [
            page.cell(cell.row, cell.column)
            for cell in (book.latest_ref(SOURCE_VALUE_CLASS, row) for row in page.rows())
            if cell is not None
        ]
        assert any(
            isinstance(fact, tuple) and fact[:3]
            == ("builtins.int", 1, "authored bytes element read")
            for fact in facts
        )
    namespace = {}
    exec(source, namespace)
    for lane in ("c", "llvm"):
        for index, data in enumerate((b"\x00", b"\x07\x01", b"\xff\x02\x03")):
            assert _run(
                module, export, parameters, outputs, lane,
                tmp_path / f"{lane}{index}", data,
            ) == namespace["root"](data), (lane, data)


def test_tuple_subscript_of_bytearray_stays_refused():
    # ``out[0, 0]`` raises TypeError in CPython; it is not an element read
    # and must not take ``builtins.int`` from the bytes rule (codex 1232).
    source = (
        "def mk(data: bytes) -> int:\n"
        "    out = bytearray()\n"
        "    for x in data:\n"
        "        out.append(x)\n"
        "    return out[0, 0] + 1\n"
    ) + ROOT
    with pytest.raises(ValueError, match="missing_source_value_class"):
        _lowered(source, "bytes_element_tuple")


@pytest.mark.parametrize("index", ("1.5", "f"))
def test_float_index_of_bytearray_stays_refused(index):
    # ``out[1.5]`` raises TypeError in CPython.  The int fact needs the
    # index's own settled int/bool class, so a float literal or a float
    # local gets none and stays refused as on main (codex 1237).
    source = (
        "def mk(data: bytes) -> int:\n"
        "    out = bytearray()\n"
        "    for x in data:\n"
        "        out.append(x)\n"
        "    f = 0.5\n"
        f"    return out[{index}] + 1\n"
    ) + ROOT
    with pytest.raises(ValueError, match="missing_source_value_class"):
        _lowered(source, "bytes_element_float")


@pytest.mark.parametrize("index", ("len(out) - 1", "len(data) - 1"))
def test_computed_index_class_settles_before_the_read(tmp_path, index):
    # A computed index (``len(out) - 1``) has no class when the Subscript is
    # reduced; the operator fixed point settles it to int, then the read
    # takes ``builtins.int`` on a later round (codex 1239).
    # Issue 773b094fbc1547d7a41b941c14775d16: the C lane then refused the
    # root formal that holds ``out``'s hoisted column pointer
    # (private-root-storage-unproven).  Its pointer-cell proof lives in the
    # callee that declares ``out``; a literal index had only hidden that by
    # sizing the arena from the constant address.
    source = (
        "def mk(data: bytes) -> int:\n"
        "    out = bytearray()\n"
        "    for x in data:\n"
        "        out.append(x)\n"
        f"    i = {index}\n"
        "    return out[i] + 1\n"
    ) + ROOT
    module, export, parameters, outputs = _lowered(source, "bytes_element_computed")
    assert len(outputs) == 1
    book = module.metadata["identity_book"]
    page = book.page(SOURCE_VALUE_CLASS)
    facts = [
        page.cell(cell.row, cell.column)
        for cell in (book.latest_ref(SOURCE_VALUE_CLASS, row) for row in page.rows())
        if cell is not None
    ]
    assert any(
        isinstance(fact, tuple) and fact[:3]
        == ("builtins.int", 1, "authored bytes element read")
        for fact in facts
    )
    namespace = {}
    exec(source, namespace)
    for lane in ("c", "llvm"):
        for position, data in enumerate((b"\x00", b"\x07\x01", b"\xff\x02\x03")):
            assert _run(
                module, export, parameters, outputs, lane,
                tmp_path / f"{lane}{position}", data,
            ) == namespace["root"](data), (lane, data)
