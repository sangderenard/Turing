"""A law's Boolean literal and its Boolean selections are truth values, not float64.

Program: engine_toy.probe_insert.GROUND_LEAD's ``settled`` is a Piecewise
whose last arm is the literal ``False``.  The stamp of the law's dtype made
that literal and the Select choosing it float64, so a precision section
promoted ``False`` with ``Precision.of`` and its ``AbstractTensor.where``
returned a tensor of Precision objects (``plan_precision`` refused it).
"""

from pathlib import Path
import sys

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.tensors import AbstractTensor  # noqa: E402
from src.compiler.external_functions import externals_for_law  # noqa: E402
from src.compiler.precision_policy import PrecisionPolicy  # noqa: E402
from src.compiler.symbolic_equation_compiler import compile_sympy_equations  # noqa: E402

x = sp.Symbol("x", real=True)
ROUNDED_SQRT = sp.Float(float(sp.sqrt(2)), 60)
SETTLED = sp.Piecewise((x > 1, x < 3), (False, True))
EXPRESSION = sp.Piecewise((x * (sp.sqrt(2) - ROUNDED_SQRT), SETTLED), (0, True))
SAMPLES = np.array([0.5, 1.5, 2.5, 4.0])


def _law():
    return compile_sympy_equations(
        (sp.Eq(sp.Symbol("gap"), EXPRESSION, evaluate=False),), name="settled_gap")


def test_boolean_literal_and_its_selection_are_declared_bool():
    function = _law().function
    instructions = [i for block in function.blocks.values() for i in block.instrs if i.res is not None]
    false_literals = [i for i in instructions if str(i.op).casefold() in {"const", "constant"}
                      and ((i.attributes or {}).get("value", (i.attributes or {}).get("constant")) is False)]
    assert false_literals, "the law keeps its literal False"
    assert all(str(i.res.dtype) == "bool" for i in false_literals)
    false_ids = {int(i.res.id) for i in false_literals}
    selections = [i for i in instructions if str(i.op).casefold() == "select"
                  and any(int(a.id) in false_ids for a in i.args[1:])]
    assert selections and all(str(i.res.dtype) == "bool" for i in selections)


def test_wide_section_selects_a_boolean_literal_as_a_mask():
    policy = PrecisionPolicy(samples={"x": SAMPLES}, ulps=1.0)
    _compilation, source, externals = externals_for_law(
        _law(), "settled_gap", 1, precision_policy=policy)
    namespace = {"AbstractTensor": AbstractTensor, **externals}
    exec(source, namespace)
    result = namespace["settled_gap"](AbstractTensor.tensor(SAMPLES))
    expected = [float(sp.N(EXPRESSION.subs(x, sp.Float(value, 60)), 60)) for value in SAMPLES]
    assert result.tolist() == expected
    assert expected[1] != 0.0
