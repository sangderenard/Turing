"""Packed Fortran heap result copies own their memory after native cleanup."""
import ctypes

import numpy as np
import pytest

from src.compiler import fortran_owned_result


def test_packed_result_releases_after_copy_and_after_failed_copy():
    contract = {"ports": [18, 12, 15, 9, "int64"]}
    parameters = [
        {"name": f"t{value}", "ctypes": kind, "passing": "reference"}
        for value, kind in ((9, "c_void_p"), (12, "c_int64"), (18, "c_void_p"), (15, "c_int64"))
    ]
    indices = fortran_owned_result.validate_slot_indices(parameters, contract, 18)
    arena = (ctypes.c_int64 * 2)(0, 255)
    owner = ctypes.c_void_p(ctypes.addressof(arena))
    length, data, capacity = ctypes.c_int64(2), ctypes.c_void_p(owner.value), ctypes.c_int64(2)
    packed = (ctypes.c_void_p * 4)(*(ctypes.addressof(cell) for cell in (owner, length, data, capacity)))
    calls = []

    def release(_packed):
        calls.append(True)
        owner.value = data.value = None
        length.value = capacity.value = 0

    copied = fortran_owned_result.copy_packed_result(contract, indices, packed, release)
    arena[1] = 42
    assert np.array_equal(copied, [0, 255])
    length.value = 1
    with pytest.raises(ValueError):
        fortran_owned_result.copy_packed_result(contract, indices, packed, release)
    assert len(calls) == 2 and length.value == 0 and data.value is None
    parameters[2]["ctypes"] = "c_int64"
    with pytest.raises(ValueError, match="slot type"):
        fortran_owned_result.validate_slot_indices(parameters, contract, 18)
