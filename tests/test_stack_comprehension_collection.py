"""Stack over a comprehension's list states that collection's geometry."""

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.precompile_to_ssa import SSALoweringIncompleteError


HEAD = "\ndef root(vertex_offsets: AbstractTensor, n: int):\n"
ROWS = HEAD + (
    "    rows = [vertex_offsets[i] * 2.0 for i in range(n)]\n"
    "    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)\n"
)
ROWS_AXIS_ZERO = ROWS.replace("stack(rows)", "stack(rows, dim=0)")
ROWS_AXIS_ONE = HEAD + (
    "    rows = [vertex_offsets[i] * 2.0 for i in range(n)]\n"
    "    return AbstractTensor.sum(AbstractTensor.stack(rows, dim=1), dim=1)\n"
)
SCALARS = HEAD + (
    "    values = [vertex_offsets[i, 0] * 2.0 for i in range(n)]\n"
    "    return AbstractTensor.sum(AbstractTensor.stack(values))\n"
)
# Rows built without a runtime row index, over a list whose capacity the
# authored appends prove: the native lanes get as far as the stack itself.
PAIR_ROWS = HEAD + (
    "    active_edges = []\n"
    "    for idx in range(3):\n"
    "        v1 = int(idx)\n"
    "        v2 = int(idx + 1)\n"
    "        if idx < n:\n"
    "            active_edges.append((v1, v2))\n"
    "    rows = [vertex_offsets[0] * (v1 + 1.0) + vertex_offsets[1] * v2 for v1, v2 in active_edges]\n"
    "    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)\n"
)
# Scalar rows: a stated ``dim=0`` stays beside the arena as a second 0-d
# operand (issue 2a9058c4).
PAIR_SCALARS = PAIR_ROWS.replace(
    "rows = [vertex_offsets[0] * (v1 + 1.0) + vertex_offsets[1] * v2",
    "rows = [vertex_offsets[0, 0] * (v1 + 1.0) + vertex_offsets[1, 0] * v2",
).replace("AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)", "AbstractTensor.sum(AbstractTensor.stack(rows))")
PAIR_SCALARS_AXIS_ZERO = PAIR_SCALARS.replace("stack(rows)", "stack(rows, dim=0)")
DISPLAY = HEAD + (
    "    rows = [vertex_offsets[0] * 2.0, vertex_offsets[1] * (1.0 + n)]\n"
    "    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)\n"
)
# Integer-valued rows: every product, sum and half is exact.
VERTICES = np.arange(12.0, dtype=np.float64).reshape(4, 3) - 5.0


def lower(source, *, native=False):
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [{
            "function": "root", "parameter": "vertex_offsets",
            "storage": "span", "dtype": "float64", "rank": 2, "shape": [4, 3],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }],
    })
    options = {}
    if native:
        from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
            c_backend_repository_ssa_reference,
        )

        options["tensor_ssa_reference"] = c_backend_repository_ssa_reference()
    return lower_ast_source_to_ssa(
        source, "root", name="stack_comprehension", extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        progress=lambda _: None, progress_bars=False, **options,
    )


def stack_instruction(module):
    (stack,) = (
        instruction
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if str(instruction.op) == "stack"
    )
    return stack


@pytest.mark.parametrize("source,row_shape,result_shape", (
    (ROWS, (3,), (3,)),
    (ROWS_AXIS_ZERO, (3,), (3,)),
    (SCALARS, (), ()),
    (PAIR_ROWS, (3,), (3,)),
), ids=("rows", "rows-dim0", "scalars", "pair-rows"))
def test_stack_of_a_comprehension_list_is_the_collection_geometry(source, row_shape, result_shape):
    module, outputs, exports = lower(source)
    (name,) = exports
    stack = stack_instruction(module)
    (rows,) = (
        argument for argument in stack.args
        if dict(argument.accounting or {}).get("sequence_id") is not None
    )
    accounting = dict(rows.accounting)
    # The operand is the comprehension's own resident arena, and the result
    # is one rank above its rows with the leading extent left to its length.
    assert int(accounting["sequence_id"]) == int(rows.id)
    assert tuple(accounting.get("sequence_row_shape", ())) == row_shape
    assert dict(stack.res.accounting)["program_abi_rank"] == 1 + len(row_shape)
    assert tuple(outputs[name][0].shape) == result_shape


def test_stack_with_another_stated_axis_is_not_this_rule():
    with pytest.raises(ValueError, match=r"no settled dtype.*occurrences=.*stack"):
        lower(ROWS_AXIS_ONE)


@pytest.mark.parametrize("source", (
    PAIR_ROWS, PAIR_SCALARS, PAIR_SCALARS_AXIS_ZERO,
), ids=("pair-rows", "pair-scalars", "pair-scalars-dim0"))
def test_native_lowering_refuses_the_resident_stack_by_name(source):
    # The arena is the whole member list.  Read as one member it gave one
    # row, and the mean returned row 0 for every length.  With scalar rows
    # and a stated ``dim=0`` the arena and the axis were stacked as two
    # members (``stack_double`` count 2).
    assert source.count("vertex_offsets[") == 2 and "stack(rows" in source
    with pytest.raises(
        SSALoweringIncompleteError,
        match=r"stack over a resident sequence has no physical law",
    ):
        lower(source, native=True)


def test_display_stack_still_lowers_and_matches(tmp_path):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    module, outputs, exports = lower(DISPLAY, native=True)
    (name,) = exports
    emitted = emit_ssa_function_to_llvm(module, name)
    assert emitted.complete, [str(item) for item in emitted.shortfalls]
    artifact = compile_artifact(emitted, directory=tmp_path)
    ids = dict(module.functions[name].metadata["parameter_names"])
    output = outputs[name][0].id
    for n in range(4):
        expected = (VERTICES[0] * 2.0 + VERTICES[1] * (1.0 + n)) / 2.0
        actual = np.asarray(prepare_artifact_execution(artifact, {
            ids["vertex_offsets"]: VERTICES, ids["n"]: np.asarray([n], dtype=np.int64),
        }).run().buffers[output])
        assert actual.tobytes() == expected.tobytes(), (n, actual, expected)
