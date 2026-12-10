"""A variadic SymPy And/Or keeps every operand in the law's printed source.

Program: ``Piecewise((0, And(a < b, Eq(m, 0), Eq(s, 0), w >= c)), (2, True))``
ingests as one four-operand ``LAnd``; the materializer printed ``t3 & t5``
and the native piece lost two conjuncts (2026-12-09, crt_tv_board).
"""
import re

import sympy as sp

from src.compiler.external_functions import externals_for_law
from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.symbolic_equation_compiler import compile_sympy_equations


def _source(condition):
    equation = sp.Eq(sp.Symbol("y_next"), sp.Piecewise((0, condition), (2, True)), evaluate=False)
    book, token = begin_identity_book()
    try:
        compilation = compile_sympy_equations((equation,), name="variadic_logical")
        _compilation, source, _bindings = externals_for_law(compilation, "variadic_logical", 1, book=book)
    finally:
        end_identity_book(token)
    return source


def _operands_of(source, joiner):
    line = next(line for line in source.splitlines() if f" {joiner} " in line)
    return len(re.findall(r"\bt\d+\b", line.split("=", 1)[1]))


def test_four_operand_and_prints_every_conjunct():
    a, b, m, s, w, c = sp.symbols("a b m s w c", real=True)
    source = _source(sp.And(a < b, sp.Eq(m, 0), sp.Eq(s, 0), w >= c))
    assert _operands_of(source, "&") == 4, source


def test_three_operand_or_prints_every_disjunct():
    a, b, m, w, c = sp.symbols("a b m w c", real=True)
    source = _source(sp.Or(a < b, sp.Eq(m, 0), w >= c))
    assert _operands_of(source, "|") == 3, source
