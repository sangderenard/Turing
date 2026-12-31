"""A loop over ``reversed`` of an appended list types its target.

Shrunk from backward_registry.index_adjoint's newaxis prelude:
``inserted_axes = []; inserted_axes.append(output_axis)`` then
``for axis in reversed(inserted_axes)``.  The loop target read its
iterable's element class off the ``reversed`` call, which held none, so
``axis`` had no dtype and lowering refused ("region value ... has no
settled dtype"); ``for axis in inserted_axes`` was typed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

SOURCE = '''
def root(seed, n):
    axes = []
    for i in range(n):
        axes.append(seed + 3 * i)
    total = 0
    for axis in reversed(axes):
        total = total * 10 + axis
    return total
'''

CASES = ((0, 0), (1, 1), (2, 3))


def _python(seed, n):
    namespace: dict = {}
    exec(compile(SOURCE, "<program>", "exec"), namespace)
    return namespace["root"](seed, n)


def _lowered():
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    module, _outputs, exports = lower_ast_source_to_ssa(
        SOURCE, "root", name="reversed_appended_list_target",
        extraction_contract=str(CONTRACT), progress=lambda _message: None,
        root_calls=[{"seed": seed, "n": n} for seed, n in CASES],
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


def _feeds(parameters, seed, n):
    return {
        parameters["seed"]: np.array([seed], dtype=np.int64),
        parameters["n"]: np.array([n], dtype=np.int64),
    }


def _run_c(tmp_path, lowered, seed, n):
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, export, parameters, outputs = lowered
    artifact = emit_ssa_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / f"c_{seed}_{n}")
    execution = artifact.prepare_execution(_feeds(parameters, seed, n)).run()
    return int(execution.buffers[outputs[0]].reshape(-1)[0])


def _run_llvm(tmp_path, lowered, seed, n):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    module, export, parameters, outputs = lowered
    emitted = emit_ssa_function_to_llvm(module, export)
    assert not emitted.shortfalls, emitted.shortfalls
    artifact = compile_artifact(emitted, directory=tmp_path / f"llvm_{seed}_{n}")
    execution = prepare_artifact_execution(
        artifact, _feeds(parameters, seed, n)
    ).run()
    return int(execution.buffers[outputs[0]].reshape(-1)[0])


@pytest.mark.parametrize("run", [_run_c, _run_llvm], ids=["c", "llvm"])
def test_reversed_appended_list_target_matches_python(tmp_path, run):
    lowered = _lowered()
    for seed, n in CASES:
        assert run(tmp_path, lowered, seed, n) == _python(seed, n), (seed, n)
