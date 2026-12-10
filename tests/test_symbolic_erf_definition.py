"""erf reaches the process graph as a composite (Kummer series, exp, Piecewise),
not as an operator of its own: ``symbolic_process_graph._erf_definition``."""

import math
import random

import pytest
import sympy

from src.compiler.symbolic_process_graph import (
    ERF_KUMMER_RADIUS, ERF_SATURATION, _erf_definition, _erf_kummer_coefficients,
    _exact_respelling,
)

mpmath = pytest.importorskip("mpmath")


def test_erf_respells_to_a_composite_without_erf():
    x = sympy.Symbol("x", real=True)
    respelled = _exact_respelling(sympy.erf(x))
    assert respelled is not None and not respelled.has(sympy.erf)
    assert respelled.has(sympy.exp) and respelled.has(sympy.Piecewise)


def test_kummer_coefficients_are_exact():
    coefficients = _erf_kummer_coefficients()
    assert coefficients[:4] == (1, sympy.Rational(2, 3), sympy.Rational(4, 15), sympy.Rational(8, 105))
    assert all(isinstance(c, sympy.Rational) for c in coefficients)


def test_erf_composite_matches_mpmath_in_binary64():
    mpmath.mp.dps = 40
    x = sympy.Symbol("x", real=True)
    evaluate = sympy.lambdify(x, _erf_definition(sympy.erf(x)), "math")
    rng = random.Random(7)
    samples = [0.0, 1e-300, 1e-8, 0.5, 1.0, 2.0, 2.4999999999999996, 2.5, 4.5,
               float(ERF_SATURATION) - 1e-12,
               float(ERF_SATURATION), 30.0, -1e-8, -2.5, -6.0, math.inf, -math.inf]
    samples += [rng.uniform(-7.0, 7.0) for _ in range(4000)]
    for value in samples:
        reference = float(mpmath.erf(value))
        answer = evaluate(value)
        # Measured 2026-12-09 over 40000 samples in [-7, 7]: <= 2 ulp below
        # |x| = 1, <= 5 ulp toward the series' radius 5/2 (the rounded x**2
        # feeds exp(-x**2) and the series), <= 1 ulp from 5/2 on (the
        # continued fraction's erfc is under 4.1e-4 of the result). The
        # single 99-term series this replaced reached 10 ulp near 5.6.
        bound = 3 if abs(value) < 1.0 else 6 if abs(value) < float(ERF_KUMMER_RADIUS) else 2
        assert abs(answer - reference) <= bound * math.ulp(abs(reference)) + 1e-320, value
