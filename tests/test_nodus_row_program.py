import numpy as np
import pytest

from src.common.tensors.fused_ir import FusedProgram, Meta, OpStep
from src.compiler.nodus_row_program import RowProgramUnsupported, run_with_numpy, write


def matrix_program(left, right, *, names=("left", "right"), outputs=None):
    values = {0: left, 1: right, 2: left @ right}
    program = FusedProgram(
        version=1,
        feeds={0, 1},
        steps=[OpStep(step_id=0, op_name="matmul", input_ids=[0, 1], attrs={}, result_id=2)],
        outputs={"product": 2} if outputs is None else outputs,
        meta={key: Meta(shape=value.shape, dtype=str(value.dtype)) for key, value in values.items()},
        extras={"feed_names": {names[0]: 0, names[1]: 1}},
    )
    return program, values


@pytest.mark.parametrize("complex_inputs", [False, True])
def test_live_matrix_products_export_each_lane(complex_inputs):
    left = np.arange(12.0).reshape(3, 2, 2)
    right = np.arange(6.0).reshape(3, 2, 1)
    if complex_inputs:
        left = left + 2j
        right = right - 3j

    program, values = matrix_program(
        left, right, names=("admittance", "potential"),
        outputs={"current": 2, "alias": 2, "source": 1},
    )
    rows = write(program, values, {"admittance": 0, "potential": 0})
    assert len(rows.feeds) == 6
    assert len(rows.output_ports["current"].words) == 2
    assert rows.output_ports["alias"].words == rows.output_ports["current"].words
    assert all(f"output {name}\n" in rows.text() for name in rows.output_ports["current"].words)

    changed = {"admittance": left + 3, "potential": right - 2}
    replay = rows.unpack_outputs(run_with_numpy(rows, rows.pack_feeds(changed)))
    np.testing.assert_array_equal(replay["current"], changed["admittance"] @ changed["potential"])
    np.testing.assert_array_equal(replay["alias"], replay["current"])
    np.testing.assert_array_equal(replay["source"], changed["potential"])


def test_live_product_cannot_contract_the_series_axis():
    left = np.arange(6.0).reshape(2, 3)
    right = np.arange(6.0).reshape(3, 2)
    program, values = matrix_program(left, right)
    with pytest.raises(RowProgramUnsupported, match="series on a batch axis"):
        write(program, values, {"left": 1, "right": 0})


def test_live_matrix_product_broadcasts_leading_batch_axes():
    left = np.arange(24.0).reshape(2, 3, 2, 2)
    right = np.arange(6.0).reshape(3, 2, 1)
    program, values = matrix_program(left, right)
    rows = write(program, values, {"left": 1, "right": 0})
    feeds = rows.pack_feeds({"left": left, "right": right})
    result = rows.unpack_outputs(run_with_numpy(rows, feeds))["product"]
    np.testing.assert_array_equal(result, left @ right)
