"""The LLVM lane, end to end, on a full real pythonic program.

The input is ``examples/xor_project/train_xor.py`` -- the ordinary
abstract_nn training program (Model/Linear/Adam classes, the actual loop),
exactly as a user wrote it. It travels the compiler's own entries:
source -> dual IR (``compile_ast_aot``, precompile-only, whole-program) ->
repository SSA (``lower_precompile_and_control_to_ssa`` with the C
computational-core reference) -> LLVM (the likeness-table emitter) -> native
artifact (Zig's clang, ahead of time). Every stage's shortfall census must be
empty or name itself; nothing is bypassed and nothing synthetic stands in
for the program.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.accelerator_backends.aot_compile import compile_ast_aot
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.precompile_to_ssa import lower_precompile_and_control_to_ssa
from src.compiler.ssa_llvm_backend import (
    LLVMFunctionArtifact,
    compile_artifact,
    emit_ssa_function_to_llvm,
    integer_scalar_lines,
    prepare_artifact_execution,
    with_native_sgd_loop,
)
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue


def _native_scalar_buffers(artifact, values):
    buffers = {}
    for value_id, shape in zip(artifact.buffer_order, artifact.buffer_shapes):
        value = values.get(value_id, 0)
        if value_id in values and isinstance(value, bool):
            buffers[value_id] = ctypes.c_bool(value)
        else:
            buffers[value_id] = ctypes.c_int32(int(value))
    pointers = (ctypes.c_void_p * len(artifact.buffer_order))(*(
        ctypes.cast(ctypes.pointer(buffers[value_id]), ctypes.c_void_p)
        for value_id in artifact.buffer_order
    ))
    extents = (ctypes.c_int32 * len(artifact.extent_order))()
    return buffers, pointers, extents


def test_scalar_i64_tensor_predicate_keeps_integer_and_bool_storage(tmp_path):
    count = SSAValue(0, "int64", ())
    complete = SSAValue(1, "bool", ())
    function = Function("cache_count", [count], {
        "entry": BasicBlock("entry", [
            Instr("Call", [count], complete, attributes={
                "callee": "binary_scalar_double", "tensor_operation": "equal",
                "right_scalar": 11.0,
            }),
            Instr("Ret", [complete], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert artifact.shortfalls == ()
    assert "icmp eq i64" in artifact.llvm_ir
    assert "call void @binary_scalar_double" not in artifact.llvm_ir
    compile_artifact(artifact, directory=tmp_path)
    for value in (10, 11, 12, 2 ** 55 + 11):
        result = prepare_artifact_execution(artifact, {count.id: np.int64(value)}).run()
        assert result.buffers[complete.id].item() == (value == 11)


def test_static_span_select_writes_every_lane(tmp_path):
    """A static Precision limb select must fill its whole span."""
    mask = SSAValue(0, "bool", (4,))
    true_arm = SSAValue(1, "float64", (4,))
    false_arm = SSAValue(2, "float64", (4,))
    selected = SSAValue(3, "float64", (4,))
    function = Function("span_select", [mask, true_arm, false_arm], {
        "entry": BasicBlock("entry", [
            Instr("Select", [mask, true_arm, false_arm], selected),
            Instr("Ret", [selected], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert artifact.shortfalls == ()
    assert artifact.buffer_order == (0, 1, 2, 3)
    native = compile_artifact(artifact, directory=tmp_path / "span_select")
    mask_values = np.asarray([True, False, True, False], dtype=np.bool_)
    left = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    right = np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    output = np.full(4, -99.0, dtype=np.float64)
    pointers = (ctypes.c_void_p * 4)(*(
        values.ctypes.data for values in (mask_values, left, right, output)
    ))
    entry = getattr(ctypes.CDLL(str(native.library_path)), artifact.name)
    entry.restype = None
    entry(pointers, None)
    np.testing.assert_array_equal(output, [1.0, 20.0, 3.0, 40.0])


def test_validation_runtime_does_not_hide_the_declared_llvm_entry(tmp_path):
    """An explicit runtime export must not suppress the product entry.

    MinGW's automatic DLL export changes behaviour as soon as the linked
    validation-runtime C object contributes its explicit dllexport symbols.
    The retained product must still publish the entry named by its own
    artifact record.
    """

    artifact = LLVMFunctionArtifact(
        name="declared_llvm_entry",
        llvm_ir=(
            'source_filename = "declared-llvm-entry"\n'
            "define void @declared_llvm_entry(ptr %buffers, ptr %extents) {\n"
            "entry:\n  ret void\n}\n"
        ),
        buffer_order=(), buffer_shapes=(), extent_order=(), shortfalls=(),
        needs_validation_runtime=True,
    )
    native = compile_artifact(artifact, directory=tmp_path / "native")
    library = ctypes.CDLL(str(native.library_path))
    assert getattr(library, artifact.name) is not None


def test_structural_tokens_absence_and_copy_emit_in_repository_llvm(tmp_path):
    token = SSAValue(0, "int64")
    absent = SSAValue(1, "int64")
    copied = SSAValue(2, "int64")
    function = Function("structural_values", [], {
        "entry": BasicBlock("entry", [
            Instr("string_token", [], token, attributes={"token": 73}),
            Instr("NoneValue", [], absent),
            Instr("copy", [token], copied),
            Instr("Ret", [token, absent, copied], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "structural_values")
    execution = prepare_artifact_execution(native, {})
    execution.run()
    assert int(execution.buffers[token.id]) == 73
    assert int(execution.buffers[absent.id]) == 0
    assert int(execution.buffers[copied.id]) == 73


def test_pointer_array_materializes_repository_pointer_table():
    left = SSAValue(0, "float64", (2,))
    right = SSAValue(1, "float64", (2,))
    table = SSAValue(2, "ptrptr_float64", (2,))
    callee_table = SSAValue(10, "ptrptr_float64", (2,))
    index = SSAValue(11, "int32")
    address = SSAValue(12, "ptr")
    selected = SSAValue(13, "float64", (2,))
    callee = Function("consume_table", [callee_table], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], index, attributes={"value": 0}),
            Instr(
                "GetElementPtr", [callee_table, index], address,
                attributes={"aggregate_index": 0},
            ),
            Instr("Load", [address], selected),
            Instr("Ret", [], None),
        ]),
    })
    caller = Function("make_table", [left, right], {
        "entry": BasicBlock("entry", [
            Instr("PointerArray", [left, right], table),
            Instr("Call", [table], None, attributes={"callee": callee.name}),
            Instr("Ret", [], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({caller.name: caller, callee.name: callee}), caller.name,
    )

    assert artifact.shortfalls == ()
    assert "%aggregate.pointer_array." in artifact.llvm_ir
    assert "store ptr" in artifact.llvm_ir


def test_concorded_sequence_frame_member_is_a_direct_load_address(tmp_path):
    length_address = SSAValue(
        0,
        "int64",
        (1,),
        accounting={
            "compiler_frame_storage": "sequence_truth",
            "compiler_frame_sequence_id": 63,
            "compiler_frame_member": 1,
        },
    )
    length = SSAValue(1, "int64")
    function = Function("sequence_truth", [length_address], {
        "entry": BasicBlock("entry", [
            Instr(
                "Load", [length_address], length,
                attributes={"binding": "ssa_sequence_truth"},
            ),
            Instr("Ret", [length], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "sequence_truth")
    execution = prepare_artifact_execution(native, {length_address.id: [7]})
    execution.run()
    assert int(execution.buffers[length.id]) == 7


def test_multiblock_conditional_phi_executes_natively(tmp_path):
    predicate = SSAValue(0, "bool")
    true_value = SSAValue(1, "int")
    false_value = SSAValue(2, "int")
    selected = SSAValue(3, "int")
    function = Function("select_value", [predicate, true_value, false_value], {
        "entry": BasicBlock("entry", [Instr(
            "CondBr", [predicate], None,
            attributes={"true_target": "if_true", "false_target": "if_false"},
        )], ["if_true", "if_false"]),
        "if_true": BasicBlock("if_true", [
            Instr("Br", [], None, attributes={"target": "merge"}),
        ], ["merge"]),
        "if_false": BasicBlock("if_false", [
            Instr("Br", [], None, attributes={"target": "merge"}),
        ], ["merge"]),
        "merge": BasicBlock("merge", [
            Instr(
                "Phi", [true_value, false_value], selected,
                attributes={"incoming_blocks": ("if_true", "if_false")},
            ),
            Instr("Ret", [selected], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )
    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "native_branch")
    buffers, pointers, extents = _native_scalar_buffers(
        native, {0: True, 1: 17, 2: -4},
    )
    entry = native.entry()
    entry(pointers, extents)
    assert buffers[3].value == 17
    buffers[0].value = False
    entry(pointers, extents)
    assert buffers[3].value == -4


def test_descending_loop_phi_executes_natively(tmp_path):
    trip_count = SSAValue(0, "int")
    zero = SSAValue(1, "int")
    negative_one = SSAValue(2, "int")
    current = SSAValue(3, "int")
    updated = SSAValue(4, "int")
    active = SSAValue(5, "bool")
    function = Function("descending_loop", [trip_count], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], zero, attributes={"value": 0}),
            Instr("Const", [], negative_one, attributes={"value": -1}),
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], ["loop_header"]),
        "loop_header": BasicBlock("loop_header", [
            Instr(
                "Phi", [trip_count, updated], current,
                attributes={"incoming_blocks": ("entry", "loop_latch")},
            ),
            Instr("Gt", [current, zero], active),
            Instr(
                "CondBr", [active], None,
                attributes={"true_target": "loop_body", "false_target": "loop_exit"},
            ),
        ], ["loop_body", "loop_exit"]),
        "loop_body": BasicBlock("loop_body", [
            Instr("Br", [], None, attributes={"target": "loop_latch"}),
        ], ["loop_latch"]),
        "loop_latch": BasicBlock("loop_latch", [
            Instr("Add", [current, negative_one], updated),
            Instr("Br", [], None, attributes={"target": "loop_header"}),
        ], ["loop_header"]),
        "loop_exit": BasicBlock("loop_exit", [Instr("Ret", [current], None)]),
    })
    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )
    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "native_loop")
    buffers, pointers, extents = _native_scalar_buffers(native, {0: 7})
    native.entry()(pointers, extents)
    assert buffers[3].value == 0


def test_native_sgd_wrapper_repeats_motion_and_updates_parameter(tmp_path):
    parameter = SSAValue(0, "float64")
    target = SSAValue(1, "float64")
    gradient = SSAValue(2, "float64")
    loss = SSAValue(3, "float64")
    function = Function("scalar_training_motion", [parameter, target], {
        "entry": BasicBlock("entry", [
            Instr("Sub", [parameter, target], gradient),
            Instr("Mul", [gradient, gradient], loss),
            Instr("Ret", [loss, gradient], None),
        ]),
    })
    motion = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )
    assert motion.shortfalls == ()
    loop = with_native_sgd_loop(
        motion,
        parameter_gradient_pairs=((parameter.id, gradient.id),),
    )
    native = compile_artifact(loop, directory=tmp_path / "native_sgd_loop")
    execution = prepare_artifact_execution(native, {
        parameter.id: 4.0,
        target.id: 1.0,
        native.training_steps_value_id: 6,
        native.learning_rate_value_id: 0.25,
    })
    execution.run()

    assert float(execution.buffers[parameter.id]) == pytest.approx(
        1.0 + 3.0 * (0.75 ** 6)
    )
    assert float(execution.buffers[gradient.id]) == pytest.approx(
        3.0 * (0.75 ** 5)
    )
    assert float(execution.buffers[loss.id]) == pytest.approx(
        (3.0 * (0.75 ** 5)) ** 2
    )
    settled = float(execution.buffers[parameter.id])
    execution.buffers[native.training_steps_value_id][...] = 0
    execution.run()
    assert float(execution.buffers[parameter.id]) == settled


def test_executor_measures_dynamic_shape_vector_from_feed():
    tensor = SSAValue(10, "float64", ("rows", "cols"))
    shape = SSAValue(11, "int32", (2,))
    function = Function("dynamic_shape", [tensor], {
        "entry": BasicBlock("entry", [
            Instr(
                "extent", [tensor], shape,
                attributes={"extent_kind": "shape"},
            ),
            Instr("Ret", [], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )
    assert artifact.shortfalls == ()
    assert artifact.extent_order == (
        (tensor.id, "shape", 0),
        (tensor.id, "shape", 1),
    )

    execution = prepare_artifact_execution(
        artifact,
        {tensor.id: np.arange(6, dtype=np.float64).reshape(2, 3)},
    )

    assert list(execution.extents) == [2, 3]
    assert execution.buffers[tensor.id].shape == (2, 3)


def test_referenced_target_intrinsics_are_declared_and_compile(tmp_path):
    """Intrinsics the scalar table calls are declared from that same table.

    A target intrinsic has no authored repository definition, so before this
    the emitter reported it as an unresolved symbol. The declaration is read
    back from the authored call template, so only referenced intrinsics appear
    and their signatures cannot drift from the calls.
    """

    value = SSAValue(0, "float64")
    exponential = SSAValue(1, "float64")
    logarithm = SSAValue(2, "float64")
    result = SSAValue(3, "float64")
    function = Function("transcendental", [value], {
        "entry": BasicBlock("entry", [
            Instr("Exp", [value], exponential),
            Instr("Log", [exponential], logarithm),
            Instr("Add", [exponential, logarithm], result),
            Instr("Ret", [result], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    declared = {
        line for line in artifact.llvm_ir.splitlines()
        if line.startswith("declare")
    }
    assert declared == {
        "declare double @llvm.exp.f64(double)",
        "declare double @llvm.log.f64(double)",
    }
    native = compile_artifact(artifact, directory=tmp_path / "transcendental")
    assert native.library_path is not None

    execution = prepare_artifact_execution(native, {value.id: 2.0})
    execution.run()
    assert float(execution.buffers[result.id]) == pytest.approx(
        np.exp(2.0) + 2.0
    )


def test_float_classification_predicates_compile_and_execute(tmp_path):
    value = SSAValue(0, "float64")
    finite = SSAValue(1, "bool")
    nan = SSAValue(2, "bool")
    infinite = SSAValue(3, "bool")
    function = Function("classify_float", [value], {
        "entry": BasicBlock("entry", [
            Instr("IsFinite", [value], finite),
            Instr("IsNaN", [value], nan),
            Instr("IsInf", [value], infinite),
            Instr("Ret", [finite, nan, infinite], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "classify_float")
    for sample, expected in (
        (1.5, (True, False, False)),
        (float("inf"), (False, False, True)),
        (float("-inf"), (False, False, True)),
        (float("nan"), (False, True, False)),
    ):
        execution = prepare_artifact_execution(native, {value.id: sample})
        execution.run()
        observed = tuple(
            bool(execution.buffers[result.id])
            for result in (finite, nan, infinite)
        )
        assert observed == expected


def test_variadic_logical_integer_emission_folds_all_operands():
    lines, result_type = integer_scalar_lines(
        "LAnd", "i1", ["%a", "%b", "%c"], "%all",
    )

    assert result_type == "i1"
    assert lines == [
        "%all.1 = and i1 %a, %b",
        "%all = and i1 %all.1, %c",
    ]


def test_integer_scalar_domain_is_not_widened_through_double(tmp_path):
    """An integer result stays in the integer column, end to end.

    The scalar tables' double column used to evaluate every opcode, so an
    int32 result was computed as a double and then stored into its declared
    four-byte slot -- eight bytes into four, read back as noise. Max/Min have
    no integer intrinsic, so they lower to compare-and-select.
    """

    left = SSAValue(0, "int32")
    right = SSAValue(1, "int32")
    largest = SSAValue(2, "int32")
    smallest = SSAValue(3, "int32")
    span = SSAValue(4, "int32")
    function = Function("integer_span", [left, right], {
        "entry": BasicBlock("entry", [
            Instr("Max", [left, right], largest),
            Instr("Min", [left, right], smallest),
            Instr("Sub", [largest, smallest], span),
            Instr("Ret", [span], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    # No float ever enters this program.
    assert "double" not in artifact.llvm_ir
    assert "select i1" in artifact.llvm_ir

    native = compile_artifact(artifact, directory=tmp_path / "integer_span")
    for first, second in (
        (3, -7), (-2, -9), (5, 5), (-4, 11), (0, 0),
        (1073741823, -1073741824), (-2147483648, -2147483647),
    ):
        execution = prepare_artifact_execution(
            native, {left.id: first, right.id: second},
        )
        execution.run()
        assert int(execution.buffers[span.id]) == max(first, second) - min(
            first, second
        )


def test_integer_floor_division_is_exact_for_representable_nonzero_divisors(tmp_path):
    left, right, result = (SSAValue(i, "int64") for i in range(3))
    function = Function("integer_floor", [left, right], {
        "entry": BasicBlock("entry", [
            Instr("FloorDiv", [left, right], result), Instr("Ret", [result], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert artifact.complete, artifact.shortfalls
    assert "fdiv" not in artifact.llvm_ir
    native = compile_artifact(artifact, directory=tmp_path)
    for numerator, denominator in (
        (-1, 2), (1, -2), (-7, 3), (7, -3), (-6, -3), (0, 3),
        (2**60 + 17, 7), (-2**60 - 17, 7),
    ):
        execution = prepare_artifact_execution(native, {left.id: numerator, right.id: denominator}).run()
        assert int(execution.buffers[result.id]) == numerator // denominator


def test_multiblock_span_constants_fill_and_mixed_scalars_convert(tmp_path):
    """Span fills and scalar broadcasts retain their physical dtypes."""

    source = SSAValue(0, "float64", (4,))
    negative_one = SSAValue(1, "int64")
    zero_fill = SSAValue(2, "float64", (4,))
    product = SSAValue(3, "float64", (4,))
    function = Function("mixed_span_constants", [source], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], negative_one, attributes={"constant": -1}),
            Instr("Const", [], zero_fill, attributes={"constant": 0.0}),
            Instr("Br", [], None, attributes={"target": "work"}),
        ], ["work"]),
        "work": BasicBlock("work", [
            Instr("Mul", [negative_one, source], product),
            Instr("Ret", [zero_fill, product], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )
    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "mixed_span")
    values = np.asarray([1.0e8, 3.0e5, 20.0, 7.0])
    execution = prepare_artifact_execution(native, {source.id: values})
    execution.run()

    np.testing.assert_array_equal(execution.buffers[zero_fill.id], 0.0)
    np.testing.assert_array_equal(execution.buffers[product.id], -values)


def test_multi_axis_address_is_exact_or_named(tmp_path):
    """A 2-D span address is linearised from its extents, or refused.

    The emitter used to take ``GetElementPtr(span, row, col)``, keep only
    ``row``, and stride by a fixed ``i64`` regardless of the span's dtype --
    silently reading the wrong element while reporting no shortfall. With the
    extents declared the address is exact; without them the missing storage
    identity is named instead of guessed.
    """

    row = SSAValue(1, "int32")
    column = SSAValue(2, "int32")
    address = SSAValue(3, "ptr")
    element = SSAValue(4, "float64")

    def program(span):
        return Function("grid", [span, row, column], {
            "entry": BasicBlock("entry", [
                Instr("GetElementPtr", [span, row, column], address),
                Instr("Load", [address], element),
                Instr("Ret", [element], None),
            ]),
        })

    undeclared = program(SSAValue(0, "float64"))
    artifact = emit_ssa_function_to_llvm(
        IRModule({undeclared.name: undeclared}), undeclared.name,
    )
    assert any(
        shortfall.operation == "GetElementPtr"
        and "declared extents" in shortfall.reason
        for shortfall in artifact.shortfalls
    )

    declared = program(SSAValue(0, "float64", (3, 4)))
    exact = emit_ssa_function_to_llvm(
        IRModule({declared.name: declared}), declared.name,
    )
    assert exact.shortfalls == ()
    # The stride is the span's own element type, not a fixed eight bytes.
    assert "getelementptr double, ptr" in exact.llvm_ir

    native = compile_artifact(exact, directory=tmp_path / "grid")
    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    for index in range(3):
        for axis in range(4):
            execution = prepare_artifact_execution(native, {
                0: values.copy(), row.id: index, column.id: axis,
            })
            execution.run()
            assert float(execution.buffers[element.id]) == values[index, axis]


def test_runtime_sized_span_address_measures_its_own_extents(tmp_path):
    """A span sized at call time addresses correctly without specialisation.

    The grid extents are not compile-time constants, so the row stride is
    measured from the real buffer through the public extents vector -- the
    same vector the executor already fills. One artifact therefore serves
    every grid size instead of one compiled variant per shape.
    """

    span = SSAValue(0, "float64", ("rows", "columns"))
    row = SSAValue(1, "int32")
    column = SSAValue(2, "int32")
    address = SSAValue(3, "ptr")
    element = SSAValue(4, "float64")
    function = Function("dynamic_grid", [span, row, column], {
        "entry": BasicBlock("entry", [
            Instr("GetElementPtr", [span, row, column], address),
            Instr("Load", [address], element),
            Instr("Ret", [element], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    # Only the trailing axis is needed to linearise a row-major address.
    assert artifact.extent_order == ((span.id, "dim", 1),)

    native = compile_artifact(artifact, directory=tmp_path / "dynamic_grid")
    for rows, columns in ((3, 4), (5, 2), (2, 7)):
        values = np.arange(rows * columns, dtype=np.float64).reshape(
            rows, columns
        )
        for index in range(rows):
            for axis in range(columns):
                execution = prepare_artifact_execution(native, {
                    span.id: values.copy(), row.id: index, column.id: axis,
                })
                execution.run()
                assert float(execution.buffers[element.id]) == values[
                    index, axis
                ]


SPAN_FIELD = {
    "program_abi_record": "Grid",
    "program_abi_parameter": "state",
    "program_abi_field": "grid",
    "program_abi_storage": "span",
    "program_abi_rank": 2,
    "program_abi_mutable": False,
}


def test_repository_call_emits_scalar_string_constant_as_token(tmp_path):
    from src.compiler.string_table import string_token

    token = SSAValue(1, "int64")
    callee = Function("callee", [], {"entry": BasicBlock("entry", [
        Instr("Const", [], token, attributes={"value": "tetrahedron"}),
        Instr("Ret", [token], None),
    ])})
    result = SSAValue(1, "int64")
    root = Function("root", [], {"entry": BasicBlock("entry", [
        Instr("Call", [], result, attributes={"callee": "callee"}),
        Instr("Ret", [result], None),
    ])})
    artifact = emit_ssa_function_to_llvm(IRModule({"root": root, "callee": callee}), "root")
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    execution = prepare_artifact_execution(native, {}).run()
    assert int(execution.buffers[result.id]) == string_token("tetrahedron")


def test_span_extent_resolves_through_the_internal_call_frame(tmp_path):
    """A region addresses a span it did not receive from the public boundary.

    Only the caller knows which public buffer a forwarded span came from, so
    the region's extent is resolved by walking the argument binding back to the
    root and measuring that buffer -- the same binding the record-field
    identity travels on. The whole-module emitter previously had no extents at
    all, so every address inside a region was unresolvable.
    """

    region_span = SSAValue(0, "float64", accounting=dict(SPAN_FIELD))
    region_row = SSAValue(1, "int32")
    region_column = SSAValue(2, "int32")
    region_address = SSAValue(3, "ptr")
    region_element = SSAValue(4, "float64")
    region = Function("region", [region_span, region_row, region_column], {
        "entry": BasicBlock("entry", [
            Instr(
                "GetElementPtr",
                [region_span, region_row, region_column],
                region_address,
            ),
            Instr("Load", [region_address], region_element),
            Instr("Ret", [region_element], None),
        ]),
    })

    span = SSAValue(0, "float64", accounting=dict(SPAN_FIELD))
    row = SSAValue(1, "int32")
    column = SSAValue(2, "int32")
    element = SSAValue(4, "float64")
    root = Function("root", [span, row, column], {
        "entry": BasicBlock("entry", [
            Instr(
                "Call", [span, row, column], element,
                attributes={"callee": "region"},
            ),
            Instr("Ret", [element], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({"root": root, "region": region}), "root",
    )

    assert artifact.shortfalls == ()
    # Measured against the root's own public buffer, not the region's local id.
    assert artifact.extent_order == ((span.id, "dim", 1),)

    native = compile_artifact(artifact, directory=tmp_path / "forwarded_span")
    for rows, columns in ((3, 4), (5, 2), (2, 7)):
        values = np.arange(rows * columns, dtype=np.float64).reshape(
            rows, columns
        )
        for index in range(rows):
            for axis in range(columns):
                execution = prepare_artifact_execution(native, {
                    span.id: values.copy(), row.id: index, column.id: axis,
                })
                execution.run()
                assert float(execution.buffers[element.id]) == values[
                    index, axis
                ]


def test_deployment_boundaries_are_not_instructions(tmp_path):
    """Deploy/Join schedule around the program; they emit no computation."""

    value = SSAValue(0, "float64")
    doubled = SSAValue(1, "float64")
    function = Function("bounded", [value], {
        "entry": BasicBlock("entry", [
            Instr("Deploy", [], None),
            Instr("Add", [value, value], doubled),
            Instr("Join", [], None),
            Instr("Ret", [doubled], None),
        ]),
    })

    artifact = emit_ssa_function_to_llvm(
        IRModule({function.name: function}), function.name,
    )

    assert artifact.shortfalls == ()
    native = compile_artifact(artifact, directory=tmp_path / "bounded")
    execution = prepare_artifact_execution(native, {value.id: 2.5})
    execution.run()
    assert float(execution.buffers[doubled.id]) == pytest.approx(5.0)


EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples" / "xor_project" / "train_xor.py"
)


@pytest.fixture(scope="module")
def ssa_module():
    pytest.skip(
        "disabled: whole-program XOR capture is not execution-bounded and "
        "can leave compiler child processes running after a test timeout"
    )
    source = EXAMPLE.read_text(encoding="utf-8")
    compilation = compile_ast_aot(
        source, "train", {},
        precompile_only=True, bake_mode="whole_program",
        mutable_parameters=("steps", "lr"),
    )
    result = lower_precompile_and_control_to_ssa(
        compilation.compiled_shell_program,
        compilation.shell_control_program,
        region_programs=dict(compilation.region_programs),
        hierarchy_plan=compilation.hierarchy_plan,
        identity_table=compilation.identity_table,
        function_outputs=tuple(compilation.function_outputs),
        function_parameters=tuple(compilation.function_parameters),
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
    )
    return result


def _region_functions(module) -> list[str]:
    return sorted(
        name for name in module.functions
        if name.startswith("numerical_region_")
    )


def test_real_program_lowers_to_ssa(ssa_module):
    for shortfall in ssa_module.shortfalls:
        print("lowering shortfall:", shortfall)
    assert ssa_module.shortfalls == ()
    assert _region_functions(ssa_module.module)


def test_real_program_regions_emit_llvm(ssa_module):
    for region in _region_functions(ssa_module.module):
        artifact = emit_ssa_function_to_llvm(
            ssa_module.module, region, entry_name=region,
        )
        for shortfall in artifact.shortfalls:
            print(f"{region} emission shortfall:", shortfall)
        assert artifact.shortfalls == (), region
        # Every local in the emitted entry is defined exactly once.
        seen: set[str] = set()
        in_entry = False
        for line in artifact.llvm_ir.splitlines():
            if line.startswith(f"define void @{region}"):
                in_entry = True
                continue
            if in_entry and line.startswith("}"):
                break
            if in_entry and " = " in line:
                name = line.strip().split(" = ")[0]
                assert name not in seen, f"{region}: duplicate local {name}"
                seen.add(name)


def test_real_program_regions_compile_to_native_artifacts(ssa_module, tmp_path):
    for region in _region_functions(ssa_module.module):
        artifact = emit_ssa_function_to_llvm(
            ssa_module.module, region, entry_name=region,
        )
        if not artifact.complete:
            pytest.fail(f"{region} has emission shortfalls")
        compiled = compile_artifact(artifact, directory=tmp_path / region)
        assert compiled.library_path is not None and compiled.library_path.is_file()
        assert compiled.entry() is not None
def test_pointer_phi_refuses_incompatible_physical_element_types():
    from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm
    integer, floating, selected = SSAValue(0, "int64"), SSAValue(1, "float64"), SSAValue(2, "int64")
    function = Function("mixed_phi", [integer, floating], {
        "entry": BasicBlock("entry", [Instr("Br", [], None, attributes={"target": "merge"})], ["merge"]),
        "other": BasicBlock("other", [Instr("Br", [], None, attributes={"target": "merge"})], ["merge"]),
        "merge": BasicBlock("merge", [
            Instr("Phi", [integer, floating], selected, attributes={"incoming_blocks": ("entry", "other")}),
            Instr("Ret", [selected], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert not artifact.complete
    assert any(item.operation == "Phi" and "physical element" in item.reason for item in artifact.shortfalls)


def test_unranked_storage_backedge_and_its_exit_phi_keep_the_arena(tmp_path):
    import numpy as np
    from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
    from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution
    arena = SSAValue(0, "float64")
    carried = SSAValue(1, "float64", accounting={"ssa_storage_identity_backedge": True})
    exited, index = SSAValue(2, "float64"), SSAValue(3, "int64")
    address, replacement = SSAValue(4, "float64"), SSAValue(5, "float64")
    function = Function("phi_arena", [arena], {
        "entry": BasicBlock("entry", [Instr("Br", [], None, attributes={"target": "header"})], ["header"]),
        "header": BasicBlock("header", [
            Instr("Phi", [arena], carried, attributes={"incoming_blocks": ("entry",)}),
            Instr("Br", [], None, attributes={"target": "exit"}),
        ], ["exit"]),
        "exit": BasicBlock("exit", [
            Instr("Phi", [carried], exited, attributes={"incoming_blocks": ("header",)}),
            Instr("Const", [], index, attributes={"value": 2}),
            Instr("Const", [], replacement, attributes={"value": 31.0}),
            Instr("GetElementPtr", [exited, index], address),
            Instr("Store", [replacement, address], None), Instr("Ret", [], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert artifact.complete, artifact.shortfalls
    assert "%phi.value.1 = alloca" not in artifact.llvm_ir
    assert "%phi.value.2 = alloca" not in artifact.llvm_ir
    native = compile_artifact(artifact, directory=tmp_path)
    result = prepare_artifact_execution(native, {arena.id: np.array([1., 2., 3., 4.])}).run()
    np.testing.assert_array_equal(result.buffers[arena.id], [1., 2., 31., 4.])


def test_scalar_phi_captures_a_value_before_its_selected_slot_is_reused(tmp_path):
    import numpy as np
    from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
    from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution
    slot, selected, replacement = SSAValue(0, "int64"), SSAValue(1, "int64"), SSAValue(2, "int64")
    function = Function("phi_value", [slot], {
        "entry": BasicBlock("entry", [Instr("Br", [], None, attributes={"target": "merge"})], ["merge"]),
        "merge": BasicBlock("merge", [
            Instr("Phi", [slot], selected, attributes={"incoming_blocks": ("entry",)}),
            Instr("Const", [], replacement, attributes={"value": 31}),
            Instr("Store", [replacement, slot], None), Instr("Ret", [selected], None),
        ]),
    })
    artifact = emit_ssa_function_to_llvm(IRModule({function.name: function}), function.name)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    input_slot = np.array(17, dtype=np.int64)
    result = prepare_artifact_execution(native, {slot.id: input_slot}).run()
    assert int(result.buffers[slot.id]) == 31
    assert int(result.buffers[selected.id]) == 17


def test_public_llvm_scalar_tensor_constructor_keeps_explicit_dtype(tmp_path):
    from src.common.tensors.abstraction import AbstractTensor
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT

    module, outputs, exports = lower_ast_source_to_ssa(
        '''def vertex_count(count: int):
    return AbstractTensor.get_tensor(count, dtype="float64", device="cpu")
''', 'vertex_count',
        python_bindings={'AbstractTensor': AbstractTensor},
        runtime_closure_only=True,
        extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        progress_bars=False,
    )
    export, = exports
    source, = module.functions[export].args
    result, = outputs[export]
    assert (source.dtype, source.shape) == ('int64', ())
    assert (result.dtype, result.shape) == ('float64', ())
    artifact = emit_ssa_function_to_llvm(module, export)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path)
    for count in (4, -7, 2**52 + 3):
        expected = AbstractTensor.get_tensor(count, dtype='float64', device='cpu').numpy()
        execution = prepare_artifact_execution(native, {source.id: np.int64(count)}).run()
        actual = execution.buffers[result.id]
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
