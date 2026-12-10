"""trig_solver="continuous": sine and cosine are the circular signal core.

The direct Wasm lane spelled them as an odd series through r^13 after
reduction onto [-pi/2, pi/2], truncated at about 7e-10: cos(0) was
1.0000000013. Through the core they are within one ulp of the true value
over the double range, under every contract.
"""

import base64
import json
import math
import shutil
import subprocess

import mpmath
import pytest

from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
from tests.compiler_provenance_inputs import publish_authored_ssa

XS = [0.0, -0.0, 1e-300, 1e-8, 0.5, 1.0, math.pi / 2, math.pi, 2.0, -3.0, 10.0,
      100.0, 12345.678, -98765.4321, 1e15, 2.0 ** 60, 1e300]


def _module(op):
    x, y = SSAValue(0, "float64"), SSAValue(1, "float64")
    function = Function("circ", [x], {"entry": BasicBlock("entry", [
        Instr(op, [x], y), Instr("Ret", [y], None),
    ])}, metadata={"argument_names": ("x",), "output_names": ("y",)})
    return IRModule({function.name: function})


_NODE = r"""
const spec = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const instance = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(spec.binary, 'base64')),
  {turing: {turing_validation_error() {}}});
const memory = new Float64Array(instance.exports.memory.buffer), io = 128;
console.log(JSON.stringify(spec.xs.map(x => { memory[(io + spec.input) / 8] = x;
  instance.exports[spec.entry](io); return memory[(io + spec.output) / 8]; })));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("contract", ["deploy", "prove"])
@pytest.mark.parametrize("op", ["Sin", "Cos"])
def test_continuous_circular_within_one_ulp(op, contract):
    module = _module(op)
    book, token = begin_identity_book()
    try:
        publish_authored_ssa(module.functions)
        module.metadata["identity_book"] = book
        artifact = emit_ssa_function_to_wasm(module, "circ", trig_solver="continuous", work_contract=contract)
    finally:
        end_identity_book(token)
    assert artifact.complete, artifact.shortfalls
    spec = {"binary": base64.b64encode(artifact.binary).decode(), "entry": artifact.name,
            "input": artifact.input_offsets[0], "output": artifact.output_offsets[0], "xs": XS}
    got = json.loads(subprocess.run(["node", "-e", _NODE], input=json.dumps(spec), text=True,
                                    capture_output=True, check=True).stdout)
    mpmath.mp.prec = 300
    function = mpmath.sin if op == "Sin" else mpmath.cos
    for x, value in zip(XS, got):
        want = float(function(mpmath.mpf(x)))
        if want == 0.0:
            assert value == 0.0, (x, value)
            continue
        ulp = abs(value - want) / math.ulp(abs(want))
        assert ulp <= 1, (op, x, value, want, ulp)
    if op == "Cos":
        assert got[0] == 1.0
