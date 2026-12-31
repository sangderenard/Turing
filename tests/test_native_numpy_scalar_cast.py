"""Imported NumPy scalar conversions keep their destination width in native SSA."""

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


@pytest.mark.parametrize(("constructor", "expression", "expected_dtype"), [
    ("from numpy import int32", "int32(int32(home != 0) * 2)", np.int32),
    ("import numpy as np", "np.uint8(home != 0)", np.uint8),
    ("import numpy as np", "np.float64(home) * 0.25", np.float64),
])
def test_imported_numpy_cast_runs_in_llvm(tmp_path, constructor, expression, expected_dtype):
    source = f"""{constructor}

def cast_panel_bit(home):
    return {expression}
"""
    contract_path = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(contract_path).with_program_abi({
        "values": [{"function": "cast_panel_bit", "parameter": "home", "storage": "scalar",
                    "dtype": "uint8", "rank": 0, "shape": [], "python_type": "builtins.int"}],
        "records": {}, "bindings": [],
    })
    module, _, (entry,) = lower_ast_source_to_ssa(
        source, "cast_panel_bit", extraction_contract=contract, runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    compiled = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[entry]
    input_id = dict(root.metadata["parameter_names"])["home"]
    output_id, = (value.id for block in root.blocks.values() for instruction in block.instrs
                  if instruction.op == "Ret" for value in instruction.args)
    reference = {}
    exec(source, reference)
    for value in range(256):
        run = prepare_artifact_execution(compiled, {input_id: np.uint8(value)}).run()
        output = run.buffers[output_id]
        assert output.dtype == expected_dtype
        assert output.item() == reference["cast_panel_bit"](value)


def test_assembler_scalar_selection_preserves_vector_selection(tmp_path):
    source = """import numpy as np
from numpy import int32

def assembler_firmware_row(home, drill, pick, solder, print_, last, pos, origin, homed, op):
    home_edge = home != 0 and last % 2 == 0
    drill_edge = drill != 0 and (last // 2) % 2 == 0
    pick_edge = pick != 0 and (last // 4) % 2 == 0
    solder_edge = solder != 0 and (last // 8) % 2 == 0
    print_edge = print_ != 0 and (last // 16) % 2 == 0
    last_three = np.where(pick_edge, 3, np.where(solder_edge, 4, 5))
    first = int32(np.where(home_edge, 1, np.where(drill_edge, 2, last_three)))
    started = homed != 0 and op == 0 and (home_edge or drill_edge or pick_edge or solder_edge or print_edge)
    operation = int32(np.where(started, first, op))
    start_position = np.where(started, pos, origin)
    return operation, start_position
"""
    bit_pins = ("home", "drill", "pick", "solder", "print_", "homed")
    scalar_pins = {**dict.fromkeys(bit_pins, "uint8"), "last": "int32", "op": "int32"}
    shapes = {**dict.fromkeys(scalar_pins, ()), "pos": (3,), "origin": (3,)}
    contract_path = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(contract_path).with_program_abi({
        "values": [
            {"function": "assembler_firmware_row", "parameter": pin, "rank": len(shape),
             "shape": list(shape), "dtype": scalar_pins.get(pin, "float64"),
             "storage": "span" if shape else "scalar",
             "python_type": "numpy.ndarray" if shape else "builtins.int"}
            for pin, shape in shapes.items()
        ],
        "records": {}, "bindings": [],
    })
    module, _, (entry,) = lower_ast_source_to_ssa(
        source, "assembler_firmware_row", extraction_contract=contract, runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    compiled = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[entry]
    input_ids = dict(root.metadata["parameter_names"])
    outputs, = (instruction.args for block in root.blocks.values() for instruction in block.instrs
                if instruction.op == "Ret")
    reference = {}
    exec(source, reference)
    fields = {**dict.fromkeys(bit_pins, np.uint8(0)), "homed": np.uint8(1),
              "last": np.int32(0), "op": np.int32(0),
              "pos": np.array([1., 2., 3.]), "origin": np.array([4., 5., 6.])}
    for pick in (np.uint8(0), np.uint8(1)):
        fields["pick"] = pick
        run = prepare_artifact_execution(compiled, {input_ids[pin]: value for pin, value in fields.items()}).run()
        expected = reference["assembler_firmware_row"](**fields)
        for output, want in zip(outputs, expected, strict=True):
            actual = run.buffers[output.id]
            assert actual.dtype == want.dtype
            np.testing.assert_array_equal(actual, want)
