"""A Nodus Python row's callable, lowered as written and run natively.

A Python row (``nodus/src/python_row_tool.cpp``) calls a plain function with
one scalar per port: a ``float64`` port as a ``float``, an integer port
(``uint8``, ``int32``, ``int64``) as an ``int``.  Each program here is the
shape of ``nodus/module_library/source/tools/energy_strategy.py`` (``_step``
called by ``strategy``) reduced to the statement that stopped the compiler,
with the ports declared by a contract as the row's ``.pyabi`` declares them.
Each must lower, emit complete LLVM, and answer exactly as Python does, in
value and in class.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


ROOT = Path(__file__).resolve().parents[1]

# ``mode`` enters as a float64 port and every branch rebinds it to a module
# int constant, inside a helper the entry calls (``energy_strategy._step``).
# Stopped three times: the constant moved out of its branch without a record
# (``ssa_block_geometry`` REVISE without a changed source); the inner merge
# of two int arms took the entered float class and was refused as a join of
# int and float; the arms' own constant identities were rebound to the merge
# and a later compare read them from a block the merge does not dominate.
MODE_FROM_CONSTANTS = '''
GRID, PARALLEL, ISLAND = 0, 1, 2
def _step(a, mode):
    cheaper = a < 2.*(1.-.05 if mode == GRID else 1.+.05)
    if not cheaper:
        mode = GRID
    elif a <= .9:
        mode = ISLAND
    else:
        mode = PARALLEL
    out = a if mode == ISLAND else a*.8 if mode == PARALLEL else 0.
    return (int(mode), out)
def root(a, mode):
    return _step(a, mode)
'''

# ``resupply_answered and not answered_seen``: an int port and a bool meet in
# the operator's merge, read only by the ``if``.  The ``not`` had no class
# when the merge was built, so the merge took the int arm's class and left
# the bool unconverted (LLVM refused the Phi); with ``uint8`` ports the int
# arm also entered an int64 merge as the i8 it is stored as.
EDGE_FLAG = '''
def root(flag, seen, x):
    if flag and not seen:
        x += 1.
    seen = int(bool(flag))
    return (x, seen)
'''

START_STOP_AFTER_VALIDATION = '''
def root(flag, seen, x, period):
    if not period >= 0.0:
        raise ValueError("invalid period")
    flag = bool(flag)
    seen = bool(seen)
    if flag and not seen:
        x += 1.5
    elif seen and not flag:
        x -= 2.0
    if period > 0.0 and (flag or x > 0.0):
        x *= 2.0
    return (x,)
'''

# Module constants spelled through a builtin: ``freight_lift_control`` numbers
# its commands with ``range(5)``, engine_toy ``fab_kpath`` writes its tape
# magic as ``float(0x4B505450)``.  Neither was literal structure to the module
# binding pass, so the names were public Inputs of the function reading them,
# with no class ("region value 0 (input 'UP' in function 'root') has no
# settled dtype").
MODULE_CONSTANTS_THROUGH_BUILTINS = '''
IDLE, UP, DOWN = range(3)
MAGIC, VERSION = float(0x4B505450), 1.0
def root(command, x):
    if command == UP:
        x += MAGIC
    return (x * VERSION, int(command) + DOWN)
'''

GRIDS = {
    "command": (0., 1., 2.),
    "a": (-1., .5, .9, .95, 1.5, 1.9, 1.94, 1.96, 2.05, 2.11, 3.),
    "mode": (0., 1., 2.),
    "flag": (0, 1, 7, 200),
    "seen": (0, 1),
    "x": (0., 2.5),
    "period": (0., 0.1),
}


def _native(source, kinds, directory):
    values = [
        {
            "function": "root", "parameter": name, "storage": "scalar",
            "dtype": kind, "rank": 0,
            "python_type": (
                "builtins.float" if kind == "float64" else "builtins.int"
            ),
        }
        for name, kind in kinds.items()
    ]
    contract = ExtractionContract(
        ROOT / "extraction_contracts" / "program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": values})
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="row_ports", source_module="row_ports",
        extraction_contract=contract, progress=lambda _: None,
        progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.shortfalls == ()
    built = compile_artifact(artifact, directory=directory)
    root = module.functions[exports[0]]
    parameters = dict(root.metadata["parameter_names"])
    result_ids = [int(value.id) for value in outputs[exports[0]]]

    def call(**arguments):
        execution = prepare_artifact_execution(built, {
            parameters[name]: np.array([value])
            for name, value in arguments.items() if name in parameters
        }).run()
        return tuple(
            np.asarray(execution.buffers[result]).reshape(-1)[0].item()
            for result in result_ids
        )

    return call


def _assert_parity(source, kinds, directory):
    native = _native(source, kinds, directory)
    scope = {"__name__": "row_ports"}
    exec(compile(source, "<row_ports>", "exec"), scope)
    cases = 0
    for combination in itertools.product(*(GRIDS[name] for name in kinds)):
        arguments = dict(zip(kinds, combination))
        expected = scope["root"](**arguments)
        answered = native(**arguments)
        assert tuple(map(float, answered)) == tuple(map(float, expected)), arguments
        # An int result is an int natively, a float a float: no class is
        # promoted on the way out.
        assert [type(value) for value in answered] == [
            type(value) for value in expected
        ], arguments
        cases += 1
    return cases


def test_port_rebound_to_module_constants_in_a_helper(tmp_path):
    assert _assert_parity(
        MODE_FROM_CONSTANTS, {"a": "float64", "mode": "float64"}, tmp_path,
    ) == 33


def test_module_constants_spelled_through_builtins(tmp_path):
    assert _assert_parity(
        MODULE_CONSTANTS_THROUGH_BUILTINS,
        {"command": "float64", "x": "float64"}, tmp_path,
    ) == 6


@pytest.mark.parametrize("width", ["int64", "uint8"])
def test_int_port_and_not_int_port_as_a_predicate(width, tmp_path):
    assert _assert_parity(
        EDGE_FLAG, {"flag": width, "seen": width, "x": "float64"}, tmp_path,
    ) == 16


def test_nested_start_stop_keeps_predicate_producer_outside_the_arm(tmp_path):
    assert _assert_parity(
        START_STOP_AFTER_VALIDATION,
        {"flag": "uint8", "seen": "uint8", "x": "float64", "period": "float64"},
        tmp_path,
    ) == 32


# The row's entry is ``step``; so is a function of a module it calls.  Pursuit
# rebinds the spelling in the FunctionTable, and the runtime closure was seeded
# by that spelling: the other module's ``step`` got the only shell and the
# lowering stopped with "runtime-only deployment has no exact source-pursuit
# activation root" (``freight_lift_control.step`` with engine_toy's
# ``HydraulicPowerUnit.step``).
ENTRY_NAMED_LIKE_A_PURSUED_FUNCTION = '''
import rowlib_same_name

def step(x):
    return rowlib_same_name.step(x, 2.5) + 1.
'''


def test_entry_sharing_its_name_with_a_pursued_function(tmp_path, monkeypatch):
    library = tmp_path / "rowlib_same_name.py"
    library.write_text(
        "def step(x, gain):\n    return x * gain\n", encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    contract = ExtractionContract(
        ROOT / "extraction_contracts" / "program_extraction.yaml"
    ).with_sources([("rowlib_same_name", library)]).with_program_abi({
        "records": {}, "bindings": [], "values": [{
            "function": "step", "parameter": "x", "storage": "scalar",
            "dtype": "float64", "rank": 0, "python_type": "builtins.float",
        }],
    })
    module, outputs, exports = lower_ast_source_to_ssa(
        ENTRY_NAMED_LIKE_A_PURSUED_FUNCTION, "step", name="row_entry",
        source_module="row_entry", extraction_contract=contract,
        progress=lambda _: None, progress_bars=False,
    )
    assert exports == ("row_entry__step",)
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.shortfalls == ()
    built = compile_artifact(artifact, directory=tmp_path / "native")
    parameter = dict(module.functions[exports[0]].metadata["parameter_names"])["x"]
    result, = (int(value.id) for value in outputs[exports[0]])
    for x in (0., 1., -3.5):
        execution = prepare_artifact_execution(
            built, {parameter: np.array([x])},
        ).run()
        assert float(np.asarray(execution.buffers[result]).reshape(-1)[0]) == x * 2.5 + 1.


# A ``bytes`` port (ABI v2: one U8 tensor in, one out) returned as it
# arrived: ``def printer_wifi_frame(request): return request`` (engine_toy
# ``fab_chips``).  The formal's type row said ``builtins.bytes |
# AbstractTensor`` and the final audit refused two unaccounted formals.
def test_bytes_port_returned_as_it_arrived(tmp_path):
    contract = ExtractionContract(
        ROOT / "extraction_contracts" / "program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [{
        "function": "root", "parameter": "request", "storage": "span",
        "dtype": "int64", "rank": 1, "python_type": "builtins.bytes",
    }]})
    module, outputs, exports = lower_ast_source_to_ssa(
        "def root(request):\n    return request\n", "root",
        name="row_bytes", source_module="row_bytes",
        extraction_contract=contract, progress=lambda _: None,
        progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.shortfalls == ()
    built = compile_artifact(artifact, directory=tmp_path)
    root = module.functions[exports[0]]
    parameter = dict(root.metadata["parameter_names"])["request"]
    result, = (int(value.id) for value in outputs[exports[0]])
    assert len(root.args) == 1
    for payload in (b"", b"\x00", bytes(range(7)) + b"\xff\x00\x80"):
        execution = prepare_artifact_execution(built, {
            parameter: np.frombuffer(payload, np.uint8).astype(np.int64),
        }).run()
        assert bytes(
            np.asarray(execution.buffers[result]).astype(np.uint8)
        ) == payload
