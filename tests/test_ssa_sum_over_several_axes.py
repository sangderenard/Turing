"""A sum over several axes is one reduction after another.

The backward rules undo broadcasting with a tuple of axes, which the SSA
tensor took for a single number.
"""
from __future__ import annotations

import pytest

import src.transmogrifier.ssa  # noqa: F401
from src.common.tensors.accelerator_backends.ssa_backend import (
    SSATensorOperations, SSATensorProgram,
)


@pytest.mark.parametrize("axes, keepdim, shape", [
    ((0, 2), False, (3,)),
    ((0, 2), True, (1, 3, 1)),
    ((-1, 0), False, (3,)),
    ((1,), False, (2, 4)),
])
def test_sum_over_a_tuple_of_axes(axes, keepdim, shape):
    program = SSATensorProgram("several_axes")
    tensor = SSATensorOperations.input(program, (2, 3, 4))
    with program.activate():
        summed = tensor.sum(dim=axes, keepdim=keepdim)
    assert tuple(summed.shape) == shape
