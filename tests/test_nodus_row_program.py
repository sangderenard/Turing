import numpy as np
import pytest

from src.common.tensors.numpy_backend import NumPyTensorOperations
from src.compiler.nodus_row_program import RowProgramUnsupported, record, run_with_numpy, write


def tensor(values):
    return NumPyTensorOperations.get_tensor(values, cls=NumPyTensorOperations)


@pytest.mark.parametrize("complex_inputs", [False, True])
def test_live_matrix_products_export_each_lane(complex_inputs):
    left = np.arange(12.0).reshape(3, 2, 2)
    right = np.arange(6.0).reshape(3, 2, 1)
    if complex_inputs:
        left = left + 2j
        right = right - 3j

    def run(feeds):
        product = feeds["admittance"] @ feeds["potential"]
        return {"current": product, "alias": product, "source": feeds["potential"]}

    recorded, values = record(run, {"admittance": tensor(left), "potential": tensor(right)})
    rows = write(recorded, values, {"admittance": 0, "potential": 0})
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
    left = tensor(np.arange(6.0).reshape(2, 3))
    right = tensor(np.arange(6.0).reshape(3, 2))
    recorded, values = record(lambda x: {"product": x["left"] @ x["right"]},
                              {"left": left, "right": right})
    with pytest.raises(RowProgramUnsupported, match="series on a batch axis"):
        write(recorded, values, {"left": 1, "right": 0})


def test_live_matrix_product_broadcasts_leading_batch_axes():
    left = np.arange(24.0).reshape(2, 3, 2, 2)
    right = np.arange(6.0).reshape(3, 2, 1)
    recorded, values = record(lambda x: {"product": x["left"] @ x["right"]},
                              {"left": tensor(left), "right": tensor(right)})
    rows = write(recorded, values, {"left": 1, "right": 0})
    feeds = rows.pack_feeds({"left": left, "right": right})
    result = rows.unpack_outputs(run_with_numpy(rows, feeds))["product"]
    np.testing.assert_array_equal(result, left @ right)
