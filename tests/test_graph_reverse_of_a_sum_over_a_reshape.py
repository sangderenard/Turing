"""Graph reverse of ``(x @ W).reshape((n, k, w)).sum(dim=2)``.

The reverse of the sum is ``backward_registry.expand_reduction``, whose
``G.reshape(target)`` takes ``target`` from a list built over a static shape.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.common.tensors.accelerator_backends.ssa_backend import (
    SSATensorOperations,
    SSATensorProgram,
)
from src.compiler.llvm_training_runtime import compile_native_graph_reverse
from src.compiler.ssa_llvm_backend import prepare_artifact_execution


@pytest.mark.parametrize("name, reduce, kept", (
    ("heads_vjp", lambda y: y.sum(dim=2), (2, 3, 1)),
    ("heads_twice_vjp", lambda y: y.sum(dim=2).sum(dim=0), (1, 3, 1)),
))
def test_reverse_of_a_sum_straight_after_a_reshape_runs_natively(
    name, reduce, kept, tmp_path,
):
    n, k, w, f = 2, 3, 4, 5
    program = SSATensorProgram(name)
    x = SSATensorOperations.input(program, (n, f))
    weights = SSATensorOperations.input(program, (f, k * w))
    reverse = compile_native_graph_reverse(
        reduce((x @ weights).reshape((n, k, w))),
        bindings={"x": x, "weights": weights},
        wrt_value_ids=(int(weights.data.value.id),),
        name=name,
        directory=tmp_path,
    )

    assert reverse.artifact.shortfalls == ()
    rng = np.random.default_rng(3)
    given, held = rng.normal(size=(n, f)), rng.normal(size=(f, k * w))
    seed = rng.normal(size=tuple(extent for extent in kept if extent != 1))
    seed_id = next(iter(reverse.seed_value_ids.values()))
    execution = prepare_artifact_execution(reverse.artifact, {
        int(x.data.value.id): given,
        int(weights.data.value.id): held,
        seed_id: seed,
    }).run()

    expected = given.T @ np.broadcast_to(
        seed.reshape(kept), (n, k, w),
    ).reshape(n, k * w)
    gradient = np.asarray(
        execution.buffers[reverse.gradient_value_ids[int(weights.data.value.id)]]
    ).reshape(f, k * w)
    np.testing.assert_allclose(gradient, expected, rtol=1e-12)
