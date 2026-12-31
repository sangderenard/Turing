"""``any``/``all`` over an unrolled generator read its element producers.

Shrunk from backward_registry.index_adjoint's newaxis test,
``any(item is None for item in index)`` with ``index`` a tuple of slices.
Loop evaporation published the generator's element producers on the
generator node and each ``item is None`` folded, but ``any`` read the
generator node itself, which held no value.  Over ints the generator lowered
as a runtime reduction; over slices there is none, so lowering refused
("whole-object SSA lowering is incomplete ... any").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

SOURCE = '''
def root(n):
    index = (slice(0, 4, 1), slice(None))
    none = any(item is None for item in index)
    every = all(item is not None for item in index)
    return n * 100 + (10 if none else 20) + (1 if every else 2)
'''


def _python(n):
    namespace: dict = {}
    exec(compile(SOURCE, "<program>", "exec"), namespace)
    return namespace["root"](n)


def _lowered():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, exports = lower_ast_source_to_ssa(
        SOURCE, "root", name="any_over_unrolled_generator",
        extraction_contract=str(CONTRACT), progress=lambda _message: None,
        root_calls=[{"n": 3}],
    )
    root = module.functions[exports[0]]
    outputs = [
        int(value.id)
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret" and not instruction.attributes.get("fault_exit")
        for value in instruction.args
    ]
    return module, exports[0], dict(root.metadata["parameter_names"]), outputs


def _run_c(tmp_path, lowered, n):
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, export, parameters, outputs = lowered
    artifact = emit_ssa_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / f"c_{n}")
    execution = artifact.prepare_execution(
        {parameters["n"]: np.array([n], dtype=np.int64)}
    ).run()
    return int(execution.buffers[outputs[0]].reshape(-1)[0])


def _run_llvm(tmp_path, lowered, n):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    module, export, parameters, outputs = lowered
    emitted = emit_ssa_function_to_llvm(module, export)
    assert not emitted.shortfalls, emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tmp_path / f"llvm_{n}")
    execution = prepare_artifact_execution(
        artifact, {parameters["n"]: np.array([n], dtype=np.int64)}
    ).run()
    return int(execution.buffers[outputs[0]].reshape(-1)[0])


@pytest.mark.parametrize("run", [_run_c, _run_llvm], ids=["c", "llvm"])
def test_any_and_all_over_an_unrolled_slice_generator_match_python(tmp_path, run):
    lowered = _lowered()
    for n in (0, 3):
        assert run(tmp_path, lowered, n) == _python(n), n
