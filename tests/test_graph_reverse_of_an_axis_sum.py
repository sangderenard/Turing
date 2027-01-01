"""Trainer-card VJP with a reduced axis restored before broadcasting."""

import numpy as np

from src.common.tensors.accelerator_backends.ssa_backend import (
    SSATensorOperations,
    SSATensorProgram,
)
from src.compiler.llvm_training_runtime import compile_native_graph_reverse
from src.compiler.ssa_llvm_backend import prepare_artifact_execution


def test_axis_sum_reverse_restores_the_reduced_dimension(tmp_path):
    program = SSATensorProgram("axis_sum_vjp")
    p = SSATensorOperations.input(program, (4, 3))
    reverse = compile_native_graph_reverse(
        (p * p).sum(dim=1),
        bindings={"points": p},
        wrt_value_ids=(int(p.data.value.id),),
        name="axis_sum_vjp",
        directory=tmp_path,
    )
    assert reverse.artifact.shortfalls == ()
    points = np.arange(12.0).reshape(4, 3) - 5.0
    seed = np.array([1.0, -2.0, 0.5, 3.0])
    (seed_id,) = reverse.seed_value_ids.values()
    execution = prepare_artifact_execution(
        reverse.artifact, {int(p.data.value.id): points, seed_id: seed},
    ).run()
    gradient = np.asarray(
        execution.buffers[reverse.gradient_value_ids[int(p.data.value.id)]]
    ).reshape(points.shape)
    np.testing.assert_array_equal(gradient, 2 * points * seed[:, None])
