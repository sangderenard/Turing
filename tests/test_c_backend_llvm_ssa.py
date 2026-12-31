from __future__ import annotations

import ctypes
import re

import numpy as np
import pytest
from llvmlite import binding as llvm

from src.common.tensors.accelerator_backends.c_backend import C, ffi
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    LLVM_SSA_MODULE,
    PRECOMPILE_INTERNAL_OPERATORS,
    TRANSLATIONS,
    covered_operations,
    extract_c_function,
    extract_llvm_declaration,
    extract_llvm_function,
    lower_abstract_tensor_tape_to_llvm_ssa,
    translations_for_operation,
    validate_translation_table,
)
from src.common.tensors.abstraction import tensor_identity
from src.common.tensors.autograd import autograd
from src.common.tensors.numpy_backend import NumPyTensorOperations
from src.common.tensors.operator_catalog import (
    CANONICAL_ABSTRACT_TENSOR_OPERATORS,
)


_REAL_TRANSLATED_SYMBOLS = {
    "fill_double",
    "binary_value",
    "binary_double",
    "binary_scalar_double",
    "binary_int64_value",
    "binary_int64",
    "binary_scalar_int64",
    "unary_double",
    "matmul_double",
    "batched_matmul_indexed_double",
    "where_double",
    "broadcast_double",
    "broadcast_binary_double",
    "broadcast_int64",
    "broadcast_bool",
    "reduce_dim_double",
    "sum_dim_int64",
    "mean_dim",
    "transpose_double",
    "cumsum_dim_double",
    "cumsum_dim_int64",
    "stack_double",
    "cat_double",
    "pad_double_nd",
    "slice_copy_double",
    "index_select_double",
    "index_select_int64_indices_int64",
    "index_select_double_indices_int64",
    "sum_int64",
    "gather_values_double",
    "scatter_reduce_double",
    "scatter_sum_double",
    "scatter_mean_double",
    "scatter_max_double",
    "scatter_min_double",
    "index_assign_double",
    "index_set_double",
    "unfold2d_double",
    "fold2d_double",
    "sign_double",
    "count_true_double",
    "mask_select_double",
    "increment_mask_double",
    # One kernel per value-precision cast, not one shared narrowing kernel:
    # ``double`` is a copying identity under the double working type and
    # ``bool`` is a zero test, neither of which is the float32 rounding
    # ``float`` performs.  All four are real definitions in both languages --
    # this list is the independent third party that says so, so it is written
    # out rather than derived from TRANSLATIONS.
    "cast_double_to_int_values",
    "cast_double_to_int64_values",
    "cast_bool_to_int64_values",
    "cast_double_to_float_values",
    "cast_double_to_bool_values",
    "cast_double_to_double_values",
    "cast_int64_to_double_values",
    "sum_double",
    "create_arange",
    "create_arange_int64",
    "decode_octets_float64",
    "topk_int64_dim",
}


@pytest.fixture(scope="module")
def llvm_engine():
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    module = llvm.parse_assembly(LLVM_SSA_MODULE)
    module.verify()
    target = llvm.Target.from_default_triple()
    engine = llvm.create_mcjit_compiler(module, target.create_target_machine())
    engine.finalize_object()
    return engine


def _llvm_function(engine, name, *argument_types, result_type=None):
    address = engine.get_function_address(name)
    assert address
    return ctypes.CFUNCTYPE(result_type, *argument_types)(address)


def _c_array(values):
    return ffi.new("double[]", [float(value) for value in values])


def test_translation_table_uses_only_real_c_function_definitions():
    validate_translation_table()

    defined = set(
        re.findall(
            r"(?m)^define(?:\s+internal)?\s+(?:void|double|float|i32|i64)\s+@([A-Za-z0-9_]+)",
            LLVM_SSA_MODULE,
        )
    )
    assert defined == _REAL_TRANSLATED_SYMBOLS | {
        "binary_float", "binary_scalar_float", "binary_value_float", "index_select_float",
        "matmul_float", "pad_float_nd", "unary_float",
    }
    assert {entry.c_symbol for entry in TRANSLATIONS} == _REAL_TRANSLATED_SYMBOLS
    assert {entry.llvm_symbol for entry in TRANSLATIONS} == _REAL_TRANSLATED_SYMBOLS

    for symbol in _REAL_TRANSLATED_SYMBOLS:
        assert re.search(rf"\b{symbol}\s*\(", extract_c_function(symbol))
        assert re.search(rf"@{symbol}\s*\(", extract_llvm_function(symbol))


def test_external_llvm_declarations_are_extracted_from_canonical_module():
    assert extract_llvm_declaration("acos") == "declare double @acos(double)"
    assert extract_llvm_declaration("llvm.memset.p0.i64").startswith(
        "declare void @llvm.memset.p0.i64("
    )


def test_translation_operations_are_real_abstract_tensor_names():
    assert (
        covered_operations() - PRECOMPILE_INTERNAL_OPERATORS
        <= CANONICAL_ABSTRACT_TENSOR_OPERATORS
    )
    assert [entry.c_symbol for entry in translations_for_operation("matmul")] == [
        "matmul_double",
        "batched_matmul_indexed_double",
    ]
    assert [entry.c_symbol for entry in translations_for_operation("scatter")] == [
        "scatter_sum_double",
        "scatter_mean_double",
        "scatter_max_double",
        "scatter_min_double",
    ]
    assert [entry.c_symbol for entry in translations_for_operation("IndexedStore")] == [
        "index_assign_double",
    ]


def test_handwritten_fill_ssa_matches_real_c_kernel(llvm_engine):
    values = [-3.5] * 7
    c_output = _c_array([0.0] * len(values))
    C.fill_double(c_output, -3.5, len(values))

    llvm_output = (ctypes.c_double * len(values))()
    function = _llvm_function(
        llvm_engine,
        "fill_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int32,
    )
    function(llvm_output, -3.5, len(values))

    assert list(llvm_output) == [c_output[index] for index in range(len(values))]


@pytest.mark.parametrize(
    ("c_opcode", "llvm_opcode"),
    [
        ("CT_OP_ADD", 0),
        ("CT_OP_SUB", 1),
        ("CT_OP_MUL", 2),
        ("CT_OP_DIV", 3),
        ("CT_OP_LT", 20),
        ("CT_OP_NE", 25),
        ("CT_OP_MAXIMUM", 26),
        ("CT_OP_MINIMUM", 27),
    ],
)
def test_handwritten_binary_ssa_matches_real_c_kernel(
    llvm_engine,
    c_opcode,
    llvm_opcode,
):
    left = [1.5, -2.0, 0.0, 8.0]
    right = [2.0, 4.0, -1.0, 2.0]
    c_left = _c_array(left)
    c_right = _c_array(right)
    c_output = _c_array([0.0] * len(left))
    C.binary_double(
        c_left,
        c_right,
        c_output,
        len(left),
        getattr(C, c_opcode),
    )

    llvm_left = (ctypes.c_double * len(left))(*left)
    llvm_right = (ctypes.c_double * len(right))(*right)
    llvm_output = (ctypes.c_double * len(left))()
    function = _llvm_function(
        llvm_engine,
        "binary_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
    )
    function(llvm_left, llvm_right, llvm_output, len(left), llvm_opcode)

    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(left))]),
    )


@pytest.mark.parametrize(
    ("c_opcode", "llvm_opcode"),
    [
        ("CT_OP_BITAND", 42),
        ("CT_OP_BITOR", 43),
        ("CT_OP_BITXOR", 44),
        ("CT_OP_SHL", 45),
        ("CT_OP_SHR", 46),
        ("CT_OP_LOGICAL_AND", 47),
        ("CT_OP_LOGICAL_OR", 48),
    ],
)
def test_handwritten_integer_and_logical_binary_ssa_matches_c(
    llvm_engine, c_opcode, llvm_opcode,
):
    left = [7.0, 12.0, 8.0, 0.0]
    right = [3.0, 5.0, 1.0, 2.0]
    c_left = _c_array(left)
    c_right = _c_array(right)
    c_output = _c_array([0.0] * len(left))
    C.binary_double(
        c_left, c_right, c_output, len(left), getattr(C, c_opcode)
    )
    llvm_output = (ctypes.c_double * len(left))()
    function = _llvm_function(
        llvm_engine, "binary_double",
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int32,
    )
    function(
        (ctypes.c_double * len(left))(*left),
        (ctypes.c_double * len(right))(*right),
        llvm_output, len(left), llvm_opcode,
    )
    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(left))]),
    )


@pytest.mark.parametrize(
    ("c_opcode", "llvm_opcode"),
    [
        ("CT_OP_NEG", 10),
        ("CT_OP_ABS", 11),
        ("CT_OP_ISFINITE", 16),
        ("CT_OP_ISNAN", 17),
        ("CT_OP_ISINF", 18),
        ("CT_OP_LOGICAL_NOT", 19),
    ],
)
def test_handwritten_unary_ssa_matches_real_c_kernel(
    llvm_engine,
    c_opcode,
    llvm_opcode,
):
    values = [float("-inf"), -2.0, -0.0, 1.5, float("inf"), float("nan")]
    c_input = _c_array(values)
    c_output = _c_array([0.0] * len(values))
    C.unary_double(c_input, c_output, len(values), getattr(C, c_opcode))

    llvm_input = (ctypes.c_double * len(values))(*values)
    llvm_output = (ctypes.c_double * len(values))()
    function = _llvm_function(
        llvm_engine,
        "unary_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
    )
    function(llvm_input, llvm_output, len(values), llvm_opcode)

    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(values))]),
    )


@pytest.mark.parametrize(
    ("c_opcode", "llvm_opcode"),
    [("CT_OP_SIGN", 40), ("CT_OP_INVERT", 41)],
)
def test_handwritten_sign_and_invert_ssa_match_c(
    llvm_engine, c_opcode, llvm_opcode,
):
    values = [-8.0, -1.0, 0.0, 1.0, 7.0]
    c_input = _c_array(values)
    c_output = _c_array([0.0] * len(values))
    C.unary_double(c_input, c_output, len(values), getattr(C, c_opcode))
    llvm_output = (ctypes.c_double * len(values))()
    function = _llvm_function(
        llvm_engine, "unary_double",
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.c_int32,
    )
    function(
        (ctypes.c_double * len(values))(*values), llvm_output,
        len(values), llvm_opcode,
    )
    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(values))]),
    )


def test_handwritten_matmul_ssa_matches_real_c_kernel(llvm_engine):
    left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    right = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    c_left = _c_array(left)
    c_right = _c_array(right)
    c_output = _c_array([0.0] * 4)
    C.matmul_double(c_left, c_right, c_output, 2, 3, 2)

    llvm_left = (ctypes.c_double * len(left))(*left)
    llvm_right = (ctypes.c_double * len(right))(*right)
    llvm_output = (ctypes.c_double * 4)()
    function = _llvm_function(
        llvm_engine,
        "matmul_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    )
    function(llvm_left, llvm_right, llvm_output, 2, 3, 2)

    np.testing.assert_allclose(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(4)]),
    )


def test_matmul_inner_product_compensates_cancellation(llvm_engine):
    left = [1.0e16, 1.0, 1.0, -1.0e16]
    right = [1.0, 1.0, 1.0, 1.0]
    c_output = _c_array([0.0])
    C.matmul_double(_c_array(left), _c_array(right), c_output, 1, 4, 1)

    llvm_output = (ctypes.c_double * 1)()
    function = _llvm_function(
        llvm_engine,
        "matmul_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    )
    function(
        (ctypes.c_double * len(left))(*left),
        (ctypes.c_double * len(right))(*right),
        llvm_output, 1, 4, 1,
    )

    assert c_output[0] == 2.0
    assert llvm_output[0] == 2.0


def test_handwritten_where_ssa_matches_real_c_kernel(llvm_engine):
    condition = [0.0, 1.0, -2.0, float("nan")]
    left = [1.0, 2.0, 3.0, 4.0]
    right = [5.0, 6.0, 7.0, 8.0]
    c_output = _c_array([0.0] * 4)
    C.where_double(
        _c_array(condition),
        _c_array(left),
        _c_array(right),
        c_output,
        4,
    )

    llvm_output = (ctypes.c_double * 4)()
    function = _llvm_function(
        llvm_engine,
        "where_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )
    function(
        (ctypes.c_double * 4)(*condition),
        (ctypes.c_double * 4)(*left),
        (ctypes.c_double * 4)(*right),
        llvm_output,
        4,
    )
    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(4)]),
    )


def test_handwritten_broadcast_ssa_matches_real_c_kernel(llvm_engine):
    values = [1.0, 2.0, 3.0]
    input_shape = [1, 3]
    output_shape = [2, 3]
    c_output = _c_array([0.0] * 6)
    C.broadcast_double(
        _c_array(values),
        c_output,
        ffi.new("int[]", input_shape),
        len(input_shape),
        ffi.new("int[]", output_shape),
        len(output_shape),
    )

    llvm_output = (ctypes.c_double * 6)()
    _llvm_function(
        llvm_engine,
        "broadcast_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    )(
        (ctypes.c_double * len(values))(*values),
        llvm_output,
        (ctypes.c_int32 * len(input_shape))(*input_shape),
        len(input_shape),
        (ctypes.c_int32 * len(output_shape))(*output_shape),
        len(output_shape),
    )
    assert list(llvm_output) == [c_output[index] for index in range(6)]


def test_handwritten_unfold_fold_ssa_match_reference_and_are_adjoint(llvm_engine):
    dimensions = (1, 1, 3, 4, 2, 2, 1, 1, 1, 1, 1, 1)
    n, channels, height, width, kh, kw, sh, sw, ph, pw, dh, dw = dimensions
    output_h = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    output_w = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    input_values = np.linspace(-0.7, 1.1, n * channels * height * width)
    column_values = np.linspace(
        0.9, -0.4,
        n * channels * kh * kw * output_h * output_w,
    )

    image = input_values.reshape(n, channels, height, width)
    padded = np.pad(image, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    expected_unfolded = np.empty(
        (n, channels, kh, kw, output_h, output_w), dtype=np.float64,
    )
    for kernel_row in range(kh):
        for kernel_column in range(kw):
            expected_unfolded[:, :, kernel_row, kernel_column] = padded[
                :,
                :,
                kernel_row * dh:kernel_row * dh + sh * output_h:sh,
                kernel_column * dw:kernel_column * dw + sw * output_w:sw,
            ]
    llvm_unfolded = (ctypes.c_double * column_values.size)()
    integer_arguments = (ctypes.c_int32,) * len(dimensions)
    _llvm_function(
        llvm_engine,
        "unfold2d_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        *integer_arguments,
    )(
        (ctypes.c_double * input_values.size)(*input_values),
        llvm_unfolded,
        *dimensions,
    )
    np.testing.assert_allclose(
        np.asarray(llvm_unfolded),
        expected_unfolded.reshape(-1),
    )

    expected_folded_padded = np.zeros_like(padded)
    columns = column_values.reshape(
        n, channels, kh, kw, output_h, output_w,
    )
    for kernel_row in range(kh):
        for kernel_column in range(kw):
            expected_folded_padded[
                :,
                :,
                kernel_row * dh:kernel_row * dh + sh * output_h:sh,
                kernel_column * dw:kernel_column * dw + sw * output_w:sw,
            ] += columns[:, :, kernel_row, kernel_column]
    expected_folded = expected_folded_padded[
        :, :, ph:ph + height, pw:pw + width,
    ].reshape(-1)
    llvm_folded = (ctypes.c_double * input_values.size)()
    _llvm_function(
        llvm_engine,
        "fold2d_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        *integer_arguments,
    )(
        (ctypes.c_double * column_values.size)(*column_values),
        llvm_folded,
        *dimensions,
    )
    np.testing.assert_allclose(
        np.asarray(llvm_folded),
        expected_folded,
    )
    np.testing.assert_allclose(
        np.dot(np.asarray(llvm_unfolded), column_values),
        np.dot(input_values, np.asarray(llvm_folded)),
        rtol=1e-13,
        atol=1e-13,
    )


def test_handwritten_slice_ssa_matches_real_c_kernel(llvm_engine):
    values = list(range(2 * 5 * 3))
    shape = [2, 5, 3]
    output_count = 2 * 2 * 3
    c_output = _c_array([0.0] * output_count)
    C.slice_copy_double(
        _c_array(values),
        c_output,
        ffi.new("int[]", shape),
        3,
        1,
        1,
        2,
        2,
    )

    llvm_output = (ctypes.c_double * output_count)()
    _llvm_function(
        llvm_engine,
        "slice_copy_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    )(
        (ctypes.c_double * len(values))(*values),
        llvm_output,
        (ctypes.c_int32 * 3)(*shape),
        3,
        1,
        1,
        2,
        2,
    )
    assert list(llvm_output) == [
        c_output[index] for index in range(output_count)
    ]


def test_handwritten_index_select_ssa_matches_real_c_kernel(llvm_engine):
    values = list(range(2 * 4 * 2))
    shape = [2, 4, 2]
    indices = [3, 1]
    output_count = 2 * len(indices) * 2
    c_output = _c_array([0.0] * output_count)
    C.index_select_double(
        _c_array(values),
        c_output,
        ffi.new("int[]", shape),
        3,
        1,
        ffi.new("int[]", indices),
        len(indices),
    )

    llvm_output = (ctypes.c_double * output_count)()
    _llvm_function(
        llvm_engine,
        "index_select_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    )(
        (ctypes.c_double * len(values))(*values),
        llvm_output,
        (ctypes.c_int32 * 3)(*shape),
        3,
        1,
        (ctypes.c_int32 * len(indices))(*indices),
        len(indices),
    )
    assert list(llvm_output) == [
        c_output[index] for index in range(output_count)
    ]


@pytest.mark.parametrize("dtype", ["int64", "double"])
def test_int64_selector_index_select_preserves_native_lanes(llvm_engine, dtype):
    shape = [2, 3]
    selectors = [-1, 0]
    if dtype == "int64":
        values = [2**53 + 1, -17, 2**62 + 5, 42, 77, -2]
        c_type = "long long"
        lane_type = ctypes.c_int64
        symbol = "index_select_int64_indices_int64"
    else:
        values = [1.25, -17.5, 3.0, 42.125, 77.25, -2.5]
        c_type = "double"
        lane_type = ctypes.c_double
        symbol = "index_select_double_indices_int64"
    expected = values[3:] + values[:3]
    c_output = ffi.new(f"{c_type}[]", len(expected))
    getattr(C, symbol)(
        ffi.new(f"{c_type}[]", values),
        c_output,
        ffi.new("int[]", shape),
        2,
        0,
        ffi.new("long long[]", selectors),
        len(selectors),
    )
    llvm_output = (lane_type * len(expected))()
    _llvm_function(
        llvm_engine, symbol,
        ctypes.POINTER(lane_type), ctypes.POINTER(lane_type),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int32,
    )(
        (lane_type * len(values))(*values), llvm_output,
        (ctypes.c_int32 * len(shape))(*shape), 2, 0,
        (ctypes.c_int64 * len(selectors))(*selectors), len(selectors),
    )
    assert list(c_output) == expected
    assert list(llvm_output) == expected


@pytest.mark.parametrize("values", [
    [2**53 + 1, 7],
    [2**63 - 1, 1],
    [-2**63, -1],
    [],
])
def test_sum_int64_matches_numpy_fixed_width_accumulation(llvm_engine, values):
    expected = int(np.sum(np.asarray(values, dtype=np.int64)))
    c_input = ffi.new("long long[]", values)
    c_result = C.sum_int64(c_input, len(values))
    llvm_result = _llvm_function(
        llvm_engine, "sum_int64", ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32, result_type=ctypes.c_int64,
    )((ctypes.c_int64 * len(values))(*values), len(values))
    assert c_result == expected
    assert llvm_result == expected


@pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
def test_handwritten_scatter_ssa_matches_real_c_kernel(llvm_engine, reduce):
    input_values = [10.0, 0.0, 0.0]
    shape = [3]
    indices = [0, 0, 1, 1]
    values = [2.0, 6.0, 5.0, 4.0]
    expected = {
        "sum": [18.0, 9.0, 0.0],
        "mean": [6.0, 3.0, 0.0],
        "max": [10.0, 5.0, 0.0],
        "min": [2.0, 0.0, 0.0],
    }[reduce]
    symbol = f"scatter_{reduce}_double"

    c_output = _c_array([0.0] * len(input_values))
    getattr(C, symbol)(
        _c_array(input_values),
        c_output,
        ffi.new("int[]", shape),
        len(shape),
        0,
        ffi.new("long long[]", indices),
        len(indices),
        _c_array(values),
    )

    llvm_output = (ctypes.c_double * len(input_values))()
    _llvm_function(
        llvm_engine,
        symbol,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    )(
        (ctypes.c_double * len(input_values))(*input_values),
        llvm_output,
        (ctypes.c_int32 * len(shape))(*shape),
        len(shape),
        0,
        (ctypes.c_int64 * len(indices))(*indices),
        len(indices),
        (ctypes.c_double * len(values))(*values),
    )

    np.testing.assert_array_equal(np.asarray(llvm_output), expected)
    np.testing.assert_array_equal(
        np.asarray([c_output[index] for index in range(len(input_values))]),
        expected,
    )


@pytest.mark.parametrize("value_count", [1, 4])
def test_handwritten_index_assign_ssa_matches_real_c_kernel(
    llvm_engine,
    value_count,
):
    target = list(range(3 * 4))
    shape = [3, 4]
    offsets = [0, 2, 4]
    indices = [0, 2, 1, 3]
    values = [99.0] if value_count == 1 else [10.0, 20.0, 30.0, 40.0]
    c_target = _c_array(target)
    C.index_assign_double(
        c_target,
        ffi.new("int[]", shape),
        2,
        ffi.new("int[]", offsets),
        ffi.new("int[]", indices),
        _c_array(values),
        value_count,
    )

    llvm_target = (ctypes.c_double * len(target))(*target)
    _llvm_function(
        llvm_engine,
        "index_assign_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )(
        llvm_target,
        (ctypes.c_int32 * 2)(*shape),
        2,
        (ctypes.c_int32 * 3)(*offsets),
        (ctypes.c_int32 * 4)(*indices),
        (ctypes.c_double * len(values))(*values),
        value_count,
    )
    assert list(llvm_target) == [
        c_target[index] for index in range(len(target))
    ]


def test_handwritten_sign_ssa_matches_real_c_kernel(llvm_engine):
    values = [float("nan"), -3.0, -0.0, 0.0, 4.0]
    c_output = _c_array([0.0] * len(values))
    C.sign_double(_c_array(values), c_output, len(values))

    llvm_output = (ctypes.c_double * len(values))()
    _llvm_function(
        llvm_engine,
        "sign_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )((ctypes.c_double * len(values))(*values), llvm_output, len(values))
    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(values))]),
    )


def test_handwritten_mask_ssa_matches_real_c_kernels(llvm_engine):
    values = [10.0, 20.0, 30.0, 40.0]
    mask = [0.0, 1.0, 0.0, -1.0]

    c_count = C.count_true_double(_c_array(mask), 4)
    llvm_count = _llvm_function(
        llvm_engine,
        "count_true_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        result_type=ctypes.c_int32,
    )((ctypes.c_double * 4)(*mask), 4)
    assert llvm_count == c_count == 2

    c_selected = _c_array([0.0] * c_count)
    C.mask_select_double(_c_array(values), _c_array(mask), c_selected, 4)
    llvm_selected = (ctypes.c_double * llvm_count)()
    _llvm_function(
        llvm_engine,
        "mask_select_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )(
        (ctypes.c_double * 4)(*values),
        (ctypes.c_double * 4)(*mask),
        llvm_selected,
        4,
    )
    assert list(llvm_selected) == [
        c_selected[index] for index in range(c_count)
    ]

    c_incremented = _c_array(values)
    C.increment_mask_double(c_incremented, _c_array(mask), 4)
    llvm_incremented = (ctypes.c_double * 4)(*values)
    _llvm_function(
        llvm_engine,
        "increment_mask_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )(llvm_incremented, (ctypes.c_double * 4)(*mask), 4)
    assert list(llvm_incremented) == [
        c_incremented[index] for index in range(4)
    ]


@pytest.mark.parametrize(
    ("symbol", "values"),
    [
        ("cast_double_to_int_values", [-2.9, -0.0, 1.1, 9.9]),
        (
            "cast_double_to_float_values",
            [1.0 / 3.0, -123456.75, 1.0e-20, 1.0e20],
        ),
    ],
)
def test_handwritten_cast_ssa_matches_real_c_kernel(
    llvm_engine,
    symbol,
    values,
):
    c_output = _c_array([0.0] * len(values))
    getattr(C, symbol)(_c_array(values), c_output, len(values))
    llvm_output = (ctypes.c_double * len(values))()
    _llvm_function(
        llvm_engine,
        symbol,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    )((ctypes.c_double * len(values))(*values), llvm_output, len(values))
    np.testing.assert_equal(
        np.asarray(llvm_output),
        np.asarray([c_output[index] for index in range(len(values))]),
    )


def test_counted_float64_to_int64_cast_matches_numpy_and_llvm(llvm_engine):
    values = np.asarray([
        1.9, -1.9, 0.0, -0.0, float("nan"), float("inf"),
        float("-inf"), float(2**63), np.nextafter(float(2**63), 0.0),
        float(-(2**63)), float(-(2**63)) * 2.0,
    ], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        expected = values.astype(np.int64)
    c_input = ffi.new("double[]", values.tolist())
    c_output = ffi.new("long long[]", len(values))
    C.cast_double_to_int64_values(c_input, c_output, len(values))
    llvm_output = (ctypes.c_int64 * len(values))()
    _llvm_function(
        llvm_engine, "cast_double_to_int64_values",
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
    )((ctypes.c_double * len(values))(*values), llvm_output, len(values))
    np.testing.assert_array_equal(
        np.asarray([c_output[index] for index in range(len(values))], dtype=np.int64),
        expected,
    )
    np.testing.assert_array_equal(np.asarray(llvm_output, dtype=np.int64), expected)


@pytest.mark.parametrize("values", [[], [0], [1], [1, 0, 1], [0, 0x02, 0xff, 1]])
def test_counted_bool_to_int64_cast_matches_numpy_and_llvm(llvm_engine, values):
    count = len(values)
    capacity = count + 1
    expected = np.asarray(values, dtype=np.uint8).view(np.bool_).astype(np.int64)
    c_input = ffi.new("unsigned char[]", [*values, 1])
    c_output = ffi.new("long long[]", [-1] * capacity)
    C.cast_bool_to_int64_values(c_input, c_output, count)
    llvm_input = (ctypes.c_uint8 * capacity)(*values, 1)
    llvm_output = (ctypes.c_int64 * capacity)(*([-1] * capacity))
    _llvm_function(
        llvm_engine, "cast_bool_to_int64_values",
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
    )(llvm_input, llvm_output, count)
    np.testing.assert_array_equal(list(c_output)[:count], expected)
    np.testing.assert_array_equal(list(llvm_output)[:count], expected)
    assert c_output[count] == llvm_output[count] == -1
    assert list(c_input) == list(llvm_input) == [*values, 1]


def test_handwritten_sum_and_arange_ssa_match_real_c_kernels(llvm_engine):
    values = [1.0, -2.5, 4.25, 8.0]
    c_sum = C.sum_double(_c_array(values), len(values))
    llvm_sum = _llvm_function(
        llvm_engine,
        "sum_double",
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        result_type=ctypes.c_double,
    )((ctypes.c_double * len(values))(*values), len(values))
    assert llvm_sum == c_sum

    c_output = _c_array([0.0] * 6)
    C.create_arange(-2.0, 0.75, 6, c_output)
    llvm_output = (ctypes.c_double * 6)()
    _llvm_function(
        llvm_engine,
        "create_arange",
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    )(-2.0, 0.75, 6, llvm_output)
    assert list(llvm_output) == [c_output[index] for index in range(6)]


def test_abstract_tensor_tape_lowers_directly_to_real_c_kernel_llvm():
    source_values = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    with autograd.forward_capture() as tape:
        source = NumPyTensorOperations.tensor(source_values)
        result = (source + 2.0) * 3.0

    lowered = lower_abstract_tensor_tape_to_llvm_ssa(tape, result)

    assert lowered.complete
    # The tape's own identity token, not a memory address: the lowering
    # looks its nodes up in the tape and must report back in the same
    # currency it looked them up with.
    assert lowered.feed_ids == (tensor_identity(source),)
    assert "@abstract_tensor_tape" in lowered.llvm_ir
    assert "call void @binary_scalar_double" in lowered.llvm_ir
    assert "@tape.constant.0" in lowered.llvm_ir

    module = llvm.parse_assembly(lowered.llvm_ir)
    module.verify()
    target = llvm.Target.from_default_triple()
    engine = llvm.create_mcjit_compiler(module, target.create_target_machine())
    engine.finalize_object()
    function = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        *(
            ctypes.POINTER(ctypes.c_double)
            for _ in lowered.workspace_sizes
        ),
    )(engine.get_function_address("abstract_tensor_tape"))
    source_buffer = (ctypes.c_double * len(source_values))(*source_values)
    output_buffer = (ctypes.c_double * len(source_values))()
    workspaces = [
        (ctypes.c_double * size)()
        for size in lowered.workspace_sizes
    ]

    function(source_buffer, output_buffer, *workspaces)

    np.testing.assert_allclose(np.asarray(output_buffer), result.tolist())
    assert "alloca double" not in lowered.llvm_ir


def test_direct_tape_lowering_binds_cumsum_to_real_translated_kernel():
    source_values = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    with autograd.forward_capture() as tape:
        source = NumPyTensorOperations.tensor(source_values)
        result = source.cumsum(dim=0)

    lowered = lower_abstract_tensor_tape_to_llvm_ssa(tape, result)

    assert lowered.complete
    assert "call void @cumsum_dim_double" in lowered.llvm_ir
    llvm.parse_assembly(lowered.llvm_ir).verify()


def test_signed_int64_scan_c_kernel_preserves_fixed_width_values():
    for values in (
        np.array([], dtype=np.int64),
        np.array([2**53 + 1], dtype=np.int64),
        np.array([2**53 + 1, -1, 3], dtype=np.int64),
        np.array([np.iinfo(np.int64).max, 1], dtype=np.int64),
    ):
        source = ffi.new("long long[]", values.tolist())
        result = ffi.new("long long[]", len(values))
        shape = ffi.new("int[]", [len(values)])
        C.cumsum_dim_int64(source, result, shape, 1, 0)
        np.testing.assert_array_equal(
            np.frombuffer(ffi.buffer(result, 8 * len(values)), dtype=np.int64),
            np.cumsum(values),
        )


@pytest.mark.parametrize("values,axis", (
    (np.empty((0, 3), dtype=np.int64), 0),
    (np.array([[2**53 + 1, -3, 7]], dtype=np.int64), 0),
    (np.array([[2**53, 1, -(2**53)],
               [np.iinfo(np.int64).max, 1, 0]], dtype=np.int64), 1),
))
def test_signed_int64_axis_sum_uses_every_limb(llvm_engine, values, axis):
    shape = values.shape
    expected = np.sum(values, axis=axis, dtype=np.int64)
    source = ffi.new("long long[]", values.ravel().tolist())
    c_result = ffi.new("long long[]", expected.size)
    c_shape = ffi.new("int[]", list(shape))
    C.sum_dim_int64(source, c_result, c_shape, 2, axis)
    c_values = np.frombuffer(
        ffi.buffer(c_result, 8 * expected.size), dtype=np.int64,
    ).reshape(expected.shape)
    llvm_result = (ctypes.c_int64 * expected.size)()
    _llvm_function(
        llvm_engine, "sum_dim_int64", ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32, result_type=None,
    )(
        (ctypes.c_int64 * values.size)(*values.ravel().tolist()),
        llvm_result, (ctypes.c_int32 * 2)(*shape), 2, axis,
    )
    np.testing.assert_array_equal(c_values, expected)
    np.testing.assert_array_equal(
        np.ctypeslib.as_array(llvm_result).reshape(expected.shape), expected,
    )


def test_direct_tape_lowering_composes_real_construction_and_reduction_kernels():
    source_values = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    with autograd.forward_capture() as tape:
        source = NumPyTensorOperations.tensor(source_values)
        total = source.sum()
        sequence = NumPyTensorOperations.arange(1, 7, 2)
        filled = NumPyTensorOperations.full((3,), 4.5)

    lowered = lower_abstract_tensor_tape_to_llvm_ssa(
        tape,
        {"total": total, "sequence": sequence, "filled": filled},
    )

    assert lowered.complete
    assert "call double @sum_double" in lowered.llvm_ir
    assert "call void @create_arange" in lowered.llvm_ir
    assert "call void @fill_double" in lowered.llvm_ir

    module = llvm.parse_assembly(lowered.llvm_ir)
    module.verify()
    engine = llvm.create_mcjit_compiler(
        module,
        llvm.Target.from_default_triple().create_target_machine(),
    )
    engine.finalize_object()
    function = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    )(engine.get_function_address("abstract_tensor_tape"))
    source_buffer = (ctypes.c_double * 3)(*source_values)
    total_buffer = (ctypes.c_double * 1)()
    sequence_buffer = (ctypes.c_double * 3)()
    filled_buffer = (ctypes.c_double * 3)()

    function(
        source_buffer,
        total_buffer,
        sequence_buffer,
        filled_buffer,
    )

    assert total_buffer[0] == total.tolist()
    assert list(sequence_buffer) == sequence.tolist()
    assert list(filled_buffer) == filled.tolist()


@pytest.mark.parametrize(
    ("solver", "selected_symbol"),
    [
        ("lut", "turing_lut_sin_f64"),
        ("continuous", "turing_continuous_sin_f64"),
    ],
)
def test_direct_tape_lowering_selects_epsilon_controlled_trig_solver(
    solver,
    selected_symbol,
):
    source_values = np.linspace(-2.0, 2.0, 17)
    with autograd.forward_capture() as tape:
        source = NumPyTensorOperations.tensor(source_values)
        result = source.sin()

    lowered = lower_abstract_tensor_tape_to_llvm_ssa(
        tape,
        result,
        trig_solver=solver,
        trig_epsilon=1.0e-6,
    )

    assert lowered.complete
    assert lowered.trig_solver == solver
    assert lowered.trig_epsilon == 1.0e-6
    assert f"call double @{selected_symbol}" in lowered.llvm_ir
    module = llvm.parse_assembly(lowered.llvm_ir)
    module.verify()
    engine = llvm.create_mcjit_compiler(
        module,
        llvm.Target.from_default_triple().create_target_machine(),
    )
    engine.finalize_object()
    function = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    )(engine.get_function_address("abstract_tensor_tape"))
    source_buffer = (ctypes.c_double * len(source_values))(*source_values)
    output_buffer = (ctypes.c_double * len(source_values))()

    function(source_buffer, output_buffer)

    np.testing.assert_allclose(
        np.asarray(output_buffer),
        np.sin(source_values),
        atol=1.1e-6,
        rtol=0.0,
    )
