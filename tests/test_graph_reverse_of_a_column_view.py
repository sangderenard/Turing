"""Graph reverse of ``x * x`` over the column view ``x = p[:, 0]``.

The smallest reverse that reaches ``backward_registry.index_adjoint`` through
``bw_slice`` (YoungMan's ``p[:, k]`` call form).  It stopped in turn at:

* R9: ``bw_slice``'s generated ``slices`` constant had no class row, so the
  ``index`` formal reached ``result[index] = G`` with no type record;
* R10: the structural fold took the forward tensor ``slice`` ops (retained as
  saved outputs) for Python ``slice(None)`` constructors, and the constants
  reached LLVM with no address use;
* R11: the graph ``slice`` op carried no ``basic_index`` contract, so it
  reached LLVM as an operation with no emission.
"""
from __future__ import annotations

import numpy as np

from src.common.tensors.accelerator_backends.ssa_backend import (
    SSATensorOperations,
    SSATensorProgram,
)
from src.compiler.llvm_training_runtime import compile_native_graph_reverse
from src.compiler.ssa_llvm_backend import prepare_artifact_execution


def test_reverse_of_a_column_view_runs_natively(tmp_path):
    program = SSATensorProgram("one_column_vjp")
    p = SSATensorOperations.input(program, (4, 3))
    x = p[:, 0]
    reverse = compile_native_graph_reverse(
        x * x,
        bindings={"points": p},
        wrt_value_ids=(int(p.data.value.id),),
        name="one_column_vjp",
        directory=tmp_path,
    )

    assert reverse.artifact.shortfalls == ()
    points = np.arange(12.0).reshape(4, 3) - 5.0
    seed = np.asarray([1.0, -2.0, 0.5, 3.0])
    seed_id = next(iter(reverse.seed_value_ids.values()))
    execution = prepare_artifact_execution(reverse.artifact, {
        int(p.data.value.id): points,
        seed_id: seed,
    }).run()

    expected = np.zeros((4, 3))
    expected[:, 0] = 2.0 * points[:, 0] * seed
    gradient = np.asarray(
        execution.buffers[reverse.gradient_value_ids[int(p.data.value.id)]]
    ).reshape(4, 3)
    np.testing.assert_allclose(gradient, expected)
