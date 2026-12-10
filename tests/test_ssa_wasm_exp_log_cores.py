"""Exp and Log under ``trig_solver="continuous"`` are signal cores, not tables.

The baked tables clamp their argument (exp to [-30, 6], log to [1/4, 64]):
engine_toy's CRT phosphor decays by exp(-frame/tau), an argument in the
thousands, and the table's exp(-30) left a negative luminance. The cores
cover the whole double range. deploy (inexact identities) builds them at one
limb, faithful; prove builds the correctly rounded two-limb cores.
"""

import base64
import json
import math
import random
import shutil
import subprocess

import mpmath
import pytest

from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
from tests.compiler_provenance_inputs import publish_authored_ssa


def _emit(op, contract):
    x, y = SSAValue(0, "float64"), SSAValue(1, "float64")
    function = Function(op.lower(), [x], {"entry": BasicBlock("entry", [
        Instr(op, [x], y), Instr("Ret", [y], None),
    ])}, metadata={"argument_names": ("x",), "output_names": ("y",)})
    module = IRModule({function.name: function})
    book, token = begin_identity_book()
    try:
        publish_authored_ssa(module.functions)
        module.metadata["identity_book"] = book
        artifact = emit_ssa_function_to_wasm(
            module, function.name, trig_solver="continuous", work_contract=contract,
        )
    finally:
        end_identity_book(token)
    assert artifact.complete, artifact.shortfalls
    return artifact


_NODE = r"""
const spec = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const calls = [];
const instance = new WebAssembly.Instance(
  new WebAssembly.Module(Buffer.from(spec.binary, 'base64')),
  {turing: {turing_validation_error(code) { calls.push(code); }}});
const memory = new Float64Array(instance.exports.memory.buffer), io = 128;
const rows = spec.xs.map(x => {
  memory[(io + spec.input) / 8] = Number(x);
  calls.length = 0;
  instance.exports[spec.entry](io);
  return [String(memory[(io + spec.output) / 8]), calls.length];
});
console.log(JSON.stringify(rows));
"""


def _run(artifact, xs):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node executes real Wasm")
    completed = subprocess.run([node, "-e", _NODE], input=json.dumps({
        "binary": base64.b64encode(artifact.binary).decode(), "entry": artifact.name,
        "input": artifact.input_offsets[0], "output": artifact.output_offsets[0],
        # Strings, read by Number(): JSON has no spelling for infinity.
        "xs": [repr(x).replace("inf", "Infinity") for x in xs],
    }),
        capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    return [(float(value), faults) for value, faults in json.loads(completed.stdout)]


def _worst_ulps(op, xs, results):
    mpmath.mp.prec = 200
    reference = mpmath.exp if op == "Exp" else mpmath.log
    worst = 0.0
    for x, (value, _faults) in zip(xs, results):
        exact = reference(mpmath.mpf(x))
        rounded = float(exact)
        if rounded == 0.0 or math.isinf(rounded):
            assert value == rounded, (x, value, rounded)
            continue
        worst = max(worst, float(abs(mpmath.mpf(value) - exact) / math.ulp(rounded)))
    return worst


def _arguments(op):
    rng = random.Random(1209)
    if op == "Exp":
        return ([rng.uniform(-745.0, 709.7) for _ in range(600)]
                + [rng.uniform(-30.0, 30.0) for _ in range(300)]
                + [-5480.0, -746.5, -745.0, -708.5, -1e-300, 0.0, 1e-300, 709.78])
    return ([2.0 ** rng.uniform(-1074.0, 1023.0) for _ in range(600)]
            + [rng.uniform(0.5, 2.0) for _ in range(300)]
            + [5e-324, 1e-310, 0.25, 1.0 - 2.0 ** -53, 1.0, 1.0 + 2.0 ** -52, 64.0, 1.7e308])


@pytest.mark.parametrize("op, bound", [("Exp", 1.1), ("Log", 1.6)])
def test_deploy_builds_faithful_one_limb_cores_over_the_whole_range(op, bound):
    xs = _arguments(op)
    deployed = _emit(op, "deploy")
    proved = _emit(op, "prove")
    # One limb is the smaller program: no data segment, no tables.
    assert len(deployed.binary) < len(proved.binary) < 200_000
    results = _run(deployed, xs)
    assert not any(faults for _value, faults in results)
    assert _worst_ulps(op, xs, results) <= bound


@pytest.mark.parametrize("op", ["Exp", "Log"])
def test_prove_keeps_the_correctly_rounded_two_limb_cores(op):
    xs = _arguments(op)[::3]
    assert _worst_ulps(op, xs, _run(_emit(op, "prove"), xs)) <= 0.5


def test_exp_underflows_to_zero_where_the_table_returned_exp_of_minus_thirty():
    (value, faults), = _run(_emit("Exp", "deploy"), [-5480.0])
    assert value == 0.0 and not faults


def test_python_faults_stay_named():
    """math.exp overflow and math.log of a non-positive value still report."""
    exp_rows = _run(_emit("Exp", "deploy"), [709.0, 710.0])
    assert [faults for _value, faults in exp_rows] == [0, 1]
    log_rows = _run(_emit("Log", "deploy"), [1.0, 0.0, -1.0, math.inf])
    assert [faults for _value, faults in log_rows] == [0, 1, 1, 0]
    assert log_rows[0][0] == 0.0 and log_rows[3][0] == math.inf
