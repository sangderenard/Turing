"""Half-integer powers under inexact identities: Sqrt times multiplications.

An inlined law can carry many ``x**(k + 1/2)`` (engine_toy's crt_scope_law:
a series in s/sqrt(2(1+c)) to the ninth power). Without the identity each is
a whole signal-core pow; with it, one square root and ``k`` products.
deploy (inexact) reduces them; prove keeps ``Pow``.
"""

import base64
import json
import math
import shutil
import subprocess

import mpmath
import pytest

from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.ir_identities import reduce_constant_exponent_pow
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
from tests.compiler_provenance_inputs import publish_authored_ssa

EXPONENTS = (1.5, 2.5, -1.5, -4.5, 9.5, -9.5)


def _module(exponent):
    x, c, y = SSAValue(0, "float64"), SSAValue(1, "float64"), SSAValue(2, "float64")
    function = Function("power", [x], {"entry": BasicBlock("entry", [
        Instr("Const", [], c, attributes={"constant": exponent}),
        Instr("Pow", [x, c], y), Instr("Ret", [y], None),
    ])}, metadata={"argument_names": ("x",), "output_names": ("y",)})
    return IRModule({function.name: function})


def _ops(module):
    return [i.op for b in module.functions["power"].blocks.values() for i in b.instrs]


@pytest.mark.parametrize("exponent", EXPONENTS)
def test_reduced_only_when_inexact(exponent):
    for inexact in (False, True):
        module = _module(exponent)
        book, token = begin_identity_book()
        try:
            publish_authored_ssa(module.functions)
            counts = reduce_constant_exponent_pow(module.functions, inexact=inexact)
        finally:
            end_identity_book(token)
        ops = _ops(module)
        if inexact:
            assert counts["pow_half_integer"] == 1 and "Pow" not in ops
            assert ops.count("Sqrt") == 1
            assert ops.count("Mul") == int(abs(exponent) - 0.5)
            assert ops.count("Abs") == 1
            assert ("Div" in ops) == (exponent < 0)
        else:
            assert counts["pow_half_integer"] == 0 and "Pow" in ops


_EVALUATE = {"Sqrt": math.sqrt, "Abs": abs, "Mul": lambda a, b: a * b, "Div": lambda a, b: a / b}


@pytest.mark.parametrize("exponent", EXPONENTS)
def test_rewritten_ops_keep_pow_sign_at_negative_zero(exponent):
    # Review 31410430: Sqrt(-0) = -0 and each Mul by -0 flips the zero's
    # sign, so without the Abs an even k gave -0.0 for +0.0 and -inf for +inf.
    module = _module(exponent)
    book, token = begin_identity_book()
    try:
        publish_authored_ssa(module.functions)
        reduce_constant_exponent_pow(module.functions, inexact=True)
    finally:
        end_identity_book(token)
    values = {0: -0.0}
    for instruction in (i for b in module.functions["power"].blocks.values() for i in b.instrs):
        if instruction.op == "Const":
            values[instruction.res.id] = float(instruction.attributes["constant"])
        elif instruction.op in _EVALUATE:
            args = [values[a.id] for a in instruction.args]
            try:
                values[instruction.res.id] = _EVALUATE[instruction.op](*args)
            except ZeroDivisionError:
                values[instruction.res.id] = math.copysign(math.inf, args[0]) * math.copysign(1.0, args[1])
        elif instruction.op == "Ret":
            got = values[instruction.args[0].id]
    want = math.inf if exponent < 0 else 0.0
    assert got == want and math.copysign(1.0, got) == 1.0, (exponent, got)


_NODE = r"""
const spec = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const instance = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(spec.binary, 'base64')),
  {turing: {turing_validation_error() {}}});
const memory = new Float64Array(instance.exports.memory.buffer), io = 128;
console.log(JSON.stringify(spec.xs.map(x => { memory[(io + spec.input) / 8] = x;
  instance.exports[spec.entry](io); return memory[(io + spec.output) / 8]; })));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("exponent", EXPONENTS)
def test_deploy_wasm_value(exponent):
    module = _module(exponent)
    book, token = begin_identity_book()
    try:
        publish_authored_ssa(module.functions)
        module.metadata["identity_book"] = book
        # compile_symbolic_program runs this pass before any backend.
        reduce_constant_exponent_pow(module.functions, inexact=True)
        artifact = emit_ssa_function_to_wasm(module, "power", trig_solver="continuous", work_contract="deploy")
    finally:
        end_identity_book(token)
    assert artifact.complete, artifact.shortfalls
    xs = [0.013, 0.37, 1.0, 1.9, 7.25, 113.0]
    spec = {"binary": base64.b64encode(artifact.binary).decode(), "entry": artifact.name,
            "input": artifact.input_offsets[0], "output": artifact.output_offsets[0], "xs": xs}
    got = json.loads(subprocess.run(["node", "-e", _NODE], input=json.dumps(spec), text=True,
                                    capture_output=True, check=True).stdout)
    mpmath.mp.prec = 200
    for x, value in zip(xs, got):
        want = float(mpmath.power(mpmath.mpf(x), mpmath.mpf(exponent)))
        ulp = abs(value - want) / (abs(want) * 2.0 ** -52)
        assert ulp <= abs(exponent) + 2, (x, value, want, ulp)
