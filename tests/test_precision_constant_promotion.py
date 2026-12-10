"""A wide section must compute an irrational coefficient at its declared width."""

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


def test_sqrt_coefficient_is_computed_wide_before_near_cancellation():
    x = sp.Symbol("x", real=True)
    rounded_sqrt = sp.Float(float(sp.sqrt(2)), 60)
    expression = x * (sp.sqrt(2) - rounded_sqrt)
    compilation = compile_sympy_equations(
        (sp.Eq(sp.Symbol("gap"), expression, evaluate=False),), name="sqrt_gap")
    policy = PrecisionPolicy(samples={"x": np.array([1.0, 2.0])}, ulps=1.0)
    _compilation, source, externals = externals_for_law(
        compilation, "sqrt_gap", 1, precision_policy=policy)
    namespace = {"AbstractTensor": AbstractTensor, **externals}
    exec(source, namespace)
    result = namespace["sqrt_gap"](AbstractTensor.tensor(np.array([1.0, 2.0])))
    expected = [float(sp.N(expression.subs(x, sp.Float(value, 60)), 60))
                for value in (1.0, 2.0)]
    assert result.tolist() == expected
    assert expected[0] != 0.0
