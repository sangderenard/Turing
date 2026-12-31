"""A long straight-line traced program reaches the backend compiler in parts.

A traced tensor program (``SSATensorProgram``) is one function of one block.
It is never planned, so the planner's region bound never divided it, and the
LLVM lane handed the backend the whole program as one function.  On the pose
fountain law (85,506 kernel calls) the backend's loop passes then cost time
quadratic in the function: 12.3 s for 2,000 calls, 122.7 s for 8,000, hours
for the law.

The single-function lane now applies ``WorkContract.graph_region_node_limit``
itself: the block is cut into bounded parts, each emitted as its own LLVM
module over one shared buffer table, compiled as its own translation unit at
the product's full optimization, and linked behind an entry that calls the
parts in order.
"""
from dataclasses import replace
import math

import numpy as np
import pytest

from src.common.tensors.accelerator_backends.ssa_backend import (
    SSATensorOperations, SSATensorProgram,
)
from src.compiler import ssa_llvm_backend
from src.compiler.llvm_training_runtime import compile_native_graph_forward
from src.compiler.ssa_bounded_parts import bounded_parts, is_constant
from src.compiler.ssa_llvm_backend import prepare_artifact_execution
from src.compiler.work_contract import active_contract, scoped_work_contract

LANES = 64
ROUNDS = 24
#: Kernel calls the traced law holds: eight a round and the two results.
WORK = 8 * ROUNDS + 2
SOURCE = "tests/test_llvm_bounded_parts.py::law"


def law(x, y, s):
    """Eight tensor operations a round; ``s`` is a scalar input."""

    acc = x
    for k in range(ROUNDS):
        acc = acc * y + x * float(k + 1)
        acc = (acc - s).tanh()
        acc = acc + (x * 0.5).sin()
    return acc + y, acc * s


def reference(x, y, s):
    acc = x
    for k in range(ROUNDS):
        acc = acc * y + x * float(k + 1)
        acc = np.tanh(acc - s)
        acc = acc + np.sin(x * 0.5)
    return acc + y, acc * s


def build(tmp_path, name, bound):
    """Trace ``law`` and compile it with the region bound set to ``bound``."""

    shapes = {"x": (LANES,), "y": (LANES,), "s": ()}
    with scoped_work_contract(
        replace(active_contract(), graph_region_node_limit=bound)
    ):
        program = SSATensorProgram(name)
        bindings = {
            key: SSATensorOperations.input(program, shape)
            for key, shape in shapes.items()
        }
        with program.activate():
            produced = law(*(bindings[key] for key in shapes))
        forward = compile_native_graph_forward(
            produced, bindings=bindings, source=SOURCE, name=name,
            directory=tmp_path / name,
        )
    return forward, program


def run(forward, x, y, s):
    ids = forward.input_value_ids
    execution = prepare_artifact_execution(forward.artifact, {
        ids["x"]: np.array(x, dtype=np.float64),
        ids["y"]: np.array(y, dtype=np.float64),
        ids["s"]: np.asarray(float(s)),
    })
    execution.run()
    return [
        np.array(execution.buffers[value_id], dtype=np.float64).reshape(-1)
        for value_id in forward.output_value_ids
    ]


def inputs():
    rng = np.random.default_rng(11)
    for _sample in range(3):
        yield (
            rng.uniform(-1.0, 1.0, LANES), rng.uniform(-0.5, 0.5, LANES),
            float(rng.uniform(-0.25, 0.25)),
        )


def test_divider_keeps_every_instruction_in_order_and_names_its_boundaries():
    program = SSATensorProgram("divider")
    bindings = [
        SSATensorOperations.input(program, shape)
        for shape in ((LANES,), (LANES,), ())
    ]
    with program.activate():
        produced = law(*bindings)
    from src.compiler.llvm_training_runtime import _forward_graph_module

    _forward_graph_module(produced)                   # states the function's Ret
    function = program.function
    block = function.blocks["entry"]
    assert str(block.instrs[-1].op) == "Ret"
    body = list(block.instrs)[:-1]
    work = [instruction for instruction in body if not is_constant(instruction)]
    assert len(work) == WORK
    assert bounded_parts(function, WORK) == ()               # fits: not divided
    assert bounded_parts(function, None) == ()
    parts = bounded_parts(function, 16)
    assert len(parts) == math.ceil(WORK / 16)
    # Each part's own instructions follow the constants it restates; joined
    # in order they are the function's block, nothing dropped or repeated.
    rejoined = [
        instruction for part in parts
        for instruction in part.function.blocks["entry"].instrs[
            len(part.restated):-1
        ]
    ]
    assert [id(instruction) for instruction in rejoined] == [
        id(instruction) for instruction in body
    ]
    defined_before: set[int] = {int(value.id) for value in function.args}
    constants_before: set[int] = set()
    for part in parts:
        instructions = part.function.blocks["entry"].instrs
        restated = instructions[:len(part.restated)]
        own = instructions[len(part.restated):-1]
        assert part.count == len(own)
        assert part.work == sum(not is_constant(item) for item in own) <= 16
        assert str(instructions[-1].op) == "Ret"
        # A restated constant is a scalar constant an earlier part stated.
        assert all(is_constant(item) for item in restated)
        assert {int(item.res.id) for item in restated} <= constants_before
        formals = {int(value.id) for value in part.function.args}
        defined_here = {
            int(instruction.res.id) for instruction in instructions[:-1]
            if instruction.res is not None
        }
        read_here = {
            int(value.id)
            for instruction in instructions[:-1] for value in instruction.args
        }
        # Every value a part reads is defined in it or is one of its formals,
        # every formal was defined before the part, and no constant is one:
        # a kernel's opcode and count stay literals in every part.
        assert read_here - defined_here <= formals
        assert formals <= defined_before
        assert not formals & constants_before
        assert {int(value.id) for value in instructions[-1].args} <= defined_here
        defined_before |= defined_here
        constants_before |= {
            int(item.res.id) for item in own if is_constant(item)
        }
    # The program's own results leave through the part that defines them.
    outputs = {int(getattr(item, "data", item).value.id) for item in produced}
    returned = {
        int(value.id) for part in parts
        for value in part.function.blocks["entry"].instrs[-1].args
    }
    assert outputs <= returned


def test_divided_product_is_parts_behind_an_entry_and_equals_the_undivided(tmp_path):
    whole, program = build(tmp_path, "bounded_whole", 4096)
    assert whole.artifact.linked_llvm == ()
    divided, _program = build(tmp_path, "bounded_divided", 16)
    artifact = divided.artifact
    count = math.ceil(WORK / 16)
    assert [symbol for symbol, _text in artifact.linked_llvm] == [
        f"bounded_divided__part_{index}" for index in range(count)
    ]
    # The entry holds nothing but the calls, in order.
    entry_calls = [
        line.strip() for line in artifact.llvm_ir.splitlines()
        if line.strip().startswith("call ")
    ]
    assert entry_calls == [
        f"call void @bounded_divided__part_{index}(ptr %buffers, ptr %extents)"
        for index in range(count)
    ]
    for symbol, text in artifact.linked_llvm:
        assert f"define void @{symbol}(ptr %buffers, ptr %extents)" in text
        body = text[text.index(f"define void @{symbol}("):]
        kernel_calls = [
            line for line in body.splitlines()
            if line.strip().startswith("call void @")
            and "llvm.memcpy" not in line
        ]
        assert 1 <= len(kernel_calls) <= 16
    assert artifact.module_texts()[0] == (artifact.name, artifact.llvm_ir)
    assert len(artifact.module_texts()) == count + 1
    for x, y, s in inputs():
        expected = run(whole, x, y, s)
        actual = run(divided, x, y, s)
        for native, parts in zip(expected, actual):
            assert native.tobytes() == parts.tobytes()
        for native, plain in zip(expected, reference(x, y, s)):
            np.testing.assert_allclose(native, plain, rtol=1e-12, atol=1e-12)


def test_many_parts_link_through_a_response_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ssa_llvm_backend, "_LINKED_PART_COMMAND_CHARACTERS", 0)
    whole, _program = build(tmp_path, "bounded_rsp_whole", 4096)
    divided, _program = build(tmp_path, "bounded_rsp_divided", 4)
    assert len(divided.artifact.linked_llvm) == math.ceil(WORK / 4)
    assert (tmp_path / "bounded_rsp_divided" / "bounded_rsp_divided.parts.rsp").is_file()
    for x, y, s in inputs():
        for native, parts in zip(run(whole, x, y, s), run(divided, x, y, s)):
            assert native.tobytes() == parts.tobytes()


@pytest.mark.parametrize("bound", [1, 7])
def test_any_cut_position_gives_the_same_results(tmp_path, bound):
    whole, _program = build(tmp_path, f"bounded_cut_whole_{bound}", 4096)
    divided, _program = build(tmp_path, f"bounded_cut_{bound}", bound)
    x, y, s = next(inputs())
    for native, parts in zip(run(whole, x, y, s), run(divided, x, y, s)):
        assert native.tobytes() == parts.tobytes()


def _compile_and_run(tmp_path, name, law_of, shapes, values, *, bound=None):
    contract = active_contract()
    if bound is not None:
        contract = replace(contract, graph_region_node_limit=bound)
    with scoped_work_contract(contract):
        program = SSATensorProgram(name)
        bindings = {
            key: SSATensorOperations.input(program, shape)
            for key, shape in shapes.items()
        }
        with program.activate():
            produced = law_of(*(bindings[key] for key in shapes))
        forward = compile_native_graph_forward(
            produced, bindings=bindings, source=SOURCE, name=name,
            directory=tmp_path / name,
        )
    ids = forward.input_value_ids
    execution = prepare_artifact_execution(forward.artifact, {
        ids[key]: np.array(value, dtype=np.float64) for key, value in values.items()
    })
    execution.run()
    return forward, [np.asarray(execution.buffers[value_id])
                     for value_id in forward.output_value_ids]


def test_a_literal_read_in_a_later_part_keeps_its_data(tmp_path):
    """A (32, 1) literal built from one scalar Const per row, divided into
    parts: rows whose Const was emitted in an earlier part were read in a
    later one as buffer slots nothing wrote (32 rows: 21 nonzero)."""

    rows = 32

    def column_law(x):
        column = type(x).tensor([[float(row + 1)] for row in range(rows)])
        return (column * x,)

    forward, (result,) = _compile_and_run(
        tmp_path, "literal_across_parts", column_law, {"x": (2,)},
        {"x": [2.0, 3.0]}, bound=8,
    )
    assert len(forward.artifact.linked_llvm) > 1
    expected = np.arange(1, rows + 1, dtype=np.float64)[:, None] * np.array([2.0, 3.0])
    np.testing.assert_array_equal(result.reshape(rows, 2), expected)


def test_a_view_of_a_literal_reads_the_literal(tmp_path):
    """``k.unsqueeze(0) + row.unsqueeze(0)``: the view aliased the Const's id,
    which then got a runtime slot nothing wrote, and the sum was ``row``."""

    constant = [5.0, 1.0, 2.0, 3.0]

    def view_law(row):
        k = type(row).tensor(constant)
        return (k.unsqueeze(0) + row.unsqueeze(0),)

    _forward, (result,) = _compile_and_run(
        tmp_path, "literal_view", view_law, {"row": (4,)},
        {"row": [100.0, 200.0, 300.0, 400.0]},
    )
    np.testing.assert_array_equal(
        result.reshape(1, 4), (np.array(constant) + [100.0, 200.0, 300.0, 400.0])[None, :],
    )


def shaped(b, w, j):
    """Products whose kernels read shape vectors and a table: constants of rank one."""

    total, asked = b * 0.0, b * 0.0
    for k in range(3):
        x = b * float(k + 1)
        total = total + x.transpose(0, 1) @ (w * x)
        asked = asked + x.transpose(0, 1) @ (w * j)
    return total @ asked


@pytest.mark.parametrize("bound", [1, 2, 3, 5])
def test_a_shape_vector_never_crosses_a_cut_as_a_buffer(tmp_path, bound):
    """A transpose's shape stated just before the cut was read, after it, from a buffer nobody wrote."""

    side = 5
    rng = np.random.default_rng(3)
    values = {
        "b": rng.normal(size=(side, side)), "w": rng.random((side, 1)),
        "j": rng.normal(size=(side, side)),
    }
    total, asked = 0.0, 0.0
    for k in range(3):
        x = values["b"] * (k + 1)
        total = total + x.T @ (values["w"] * x)
        asked = asked + x.T @ (values["w"] * values["j"])
    name = f"bounded_shapes_{bound}"
    with scoped_work_contract(
        replace(active_contract(), graph_region_node_limit=bound)
    ):
        program = SSATensorProgram(name)
        bindings = {
            key: SSATensorOperations.input(program, value.shape)
            for key, value in values.items()
        }
        with program.activate():
            produced = shaped(**bindings)
        forward = compile_native_graph_forward(
            produced, bindings=bindings, source=SOURCE, name=name,
            directory=tmp_path,
        )
    block = program.function.blocks["entry"]
    assert any(
        is_constant(item) and tuple(item.res.shape or ()) for item in block.instrs
    )
    parts = bounded_parts(program.function, bound)
    assert len(parts) > 1
    constants = {
        int(item.res.id) for item in block.instrs if is_constant(item)
    }
    for part in parts:
        assert not constants & {*part.live_in, *part.live_out}
    execution = prepare_artifact_execution(forward.artifact, {
        forward.input_value_ids[key]: np.ascontiguousarray(value)
        for key, value in values.items()
    })
    execution.run()
    np.testing.assert_allclose(
        execution.buffers[forward.output_value_ids[0]], total @ asked, rtol=1e-12,
    )
