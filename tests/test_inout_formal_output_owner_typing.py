"""An in/out formal returned by a callee is typed in the callee (issue 0312db00).

Case 5262da27e12e4a38b4b00afd6707c07d. When a callee returns one of its own
formals, ``emit_ssa_to_c`` reads the result back through the actual's address
(the in/out-formal branch of the call site, next to the output-destination
branch covered by tests/test_callee_output_owner_typing.py). The output's id
belongs to the callee: here callee id 0 is an int64 formal while caller id 0
is an unrelated float64 formal. Typed through the caller, the int64 result
was read as ``double``.
"""
from __future__ import annotations

import numpy as np

from src.compiler.ssa_c_backend import emit_ssa_to_c
from src.transmogrifier.ssa import BasicBlock, Function, Instr, IRModule, SSAValue


def _module() -> IRModule:
    held = SSAValue(0, "int64")
    helper = Function("helper", [held], {"entry": BasicBlock("entry", [
        Instr("Ret", [held], None),
    ])})
    # Caller id 0 collides with the callee's returned formal at another dtype.
    unrelated, count = SSAValue(0, "float64"), SSAValue(1, "int64")
    returned, total = SSAValue(2, "int64"), SSAValue(3, "int64")
    root = Function("root", [unrelated, count], {"entry": BasicBlock("entry", [
        Instr("Call", [count], returned, attributes={"callee": "helper"}),
        Instr("Add", [returned, count], total),
        Instr("Ret", [total], None),
    ])})
    return IRModule({"root": root, "helper": helper})


def test_inout_formal_result_is_read_with_the_callee_type():
    artifact = emit_ssa_to_c(_module(), "root")
    assert artifact.complete, artifact.shortfalls
    source = str(artifact.source)
    assert "impl_helper(v1);" in source
    assert "(*((double *)(v1)))" not in source
    assert "(uint64_t)((*((int64_t *)(v1)))) + (uint64_t)((*((int64_t *)(v1))))" in source


def test_inout_formal_result_keeps_its_value(tmp_path):
    artifact = emit_ssa_to_c(_module(), "root")
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    buffers = artifact.prepare_execution({
        0: np.array([2.5], dtype="float64"), 1: np.array([1811730], dtype="int64"),
    }).run().buffers
    assert buffers[3].item() == 2 * 1811730
