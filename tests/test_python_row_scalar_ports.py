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

GRIDS = {
    "a": (-1., .5, .9, .95, 1.5, 1.9, 1.94, 1.96, 2.05, 2.11, 3.),
    "mode": (0., 1., 2.),
    "flag": (0, 1, 7, 200),
    "seen": (0, 1),
    "x": (0., 2.5),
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


@pytest.mark.parametrize("width", ["int64", "uint8"])
def test_int_port_and_not_int_port_as_a_predicate(width, tmp_path):
    assert _assert_parity(
        EDGE_FLAG, {"flag": width, "seen": width, "x": "float64"}, tmp_path,
    ) == 16
