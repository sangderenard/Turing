"""Chained comparisons: how each middle operand is spelled.

A middle operand of ``a < m < b`` is evaluated once by Python.  The
normalizer spells the chain as ``a < m and m < b`` when a second
evaluation of ``m`` is the first one's value with no effect: a pure read,
or a builtin conversion or measure of one.  Any other middle (a user call,
a method call, a shadowed builtin) is bound once where Python evaluates
it, ``a < (t := m) and t < b``.  Inside a comprehension or a class body,
where a walrus binds in another scope, it is refused by name.  Native
value checks live in corpus c155, c211, c212, c972 and c973.
"""

from __future__ import annotations

import ast

import pytest

from src.compiler.ast_control_normalization import (
    _normalize_chained_comparisons,
)


def _normalized(source: str) -> tuple[str, tuple]:
    tree = ast.parse(source)
    receipts = _normalize_chained_comparisons(tree)
    text = ast.unparse(tree)
    # The spelling is valid Python, so it can be compiled as authored.
    compile(ast.fix_missing_locations(tree), "<normalized>", "exec")
    return text, receipts


def test_guarded_conversion_middle_stays_inside_the_guard():
    text, receipts = _normalized(
        "def f(d):\n"
        "    return d.isdigit() and 0 <= int(d) <= 9\n"
    )
    # Both occurrences sit after the guard: nothing is hoisted.
    assert "d.isdigit() and (0 <= int(d) and int(d) <= 9)" in text
    assert receipts[0]["reevaluated_conversions"] == ["int(d)"]
    assert receipts[0]["bound_middles"] == []


@pytest.mark.parametrize("middle", [
    "float(v)", "len(xs)", "abs(int(e))", "ord(c[0])", "int(p.q)",
    "max(lows)", "min(p.highs)",
])
def test_builtin_conversion_middles_are_spelled(middle):
    text, _ = _normalized(f"r = 0 < {middle} < 9\n")
    assert text == f"r = 0 < {middle} and {middle} < 9"


@pytest.mark.parametrize("middle", [
    "g(1)", "v.dim()", "int(g(1))", "int(v, 2)", "int(*v)",
    "max(a, b)", "max(v, key=g)",
])
def test_other_call_middles_are_bound_once(middle):
    text, receipts = _normalized(f"r = 0 < {middle} < 9\n")
    assert text == f"r = 0 < (_chain_middle_1 := {middle}) and _chain_middle_1 < 9"
    assert receipts[0]["bound_middles"] == [
        {"name": "_chain_middle_1", "middle": middle},
    ]


@pytest.mark.parametrize("source, middle", [
    ("def f(min):\n    return 0 < min(v) < 9\n", "min(v)"),
    ("def int(v):\n    return v\nr = 0 < int(1) < 9\n", "int(1)"),
    ("from m import f as len\nr = 0 < len(v) < 9\n", "len(v)"),
    ("def f(abs):\n    return 0 < abs(1) < 9\n", "abs(1)"),
])
def test_shadowed_builtin_middles_are_bound_once(source, middle):
    text, receipts = _normalized(source)
    assert f"(_chain_middle_1 := {middle}) and _chain_middle_1 < 9" in text


def test_bound_middle_keeps_the_short_circuit_and_the_raise_point():
    source = (
        "def f(book, d, row, a):\n"
        "    try:\n"
        "        valid = cell(book, d) == cell(book, row) == a\n"
        "    except ValueError:\n"
        "        valid = False\n"
        "    return valid\n"
    )
    text, receipts = _normalized(source)
    # The middle runs once, after the left operand, inside the try; the
    # right operand is reached only through the ``and``.
    assert ("valid = cell(book, d) == (_chain_middle_1 := cell(book, row)) "
            "and _chain_middle_1 == a") in text
    namespace = {}
    exec(compile(ast.parse(text), "<t>", "exec"), namespace)
    calls = []

    def cell(book, value):
        calls.append(value)
        if value == "bad":
            raise ValueError(value)
        return value

    def right():
        calls.append("right")
        return 1

    namespace["cell"] = cell
    assert namespace["f"](None, 1, 1, 1) is True and calls == [1, 1]
    calls.clear()
    assert namespace["f"](None, 1, 2, 2) is False and calls == [1, 2]
    calls.clear()
    assert namespace["f"](None, 1, "bad", 1) is False and calls == [1, "bad"]


def test_false_first_comparison_never_runs_the_rest_of_the_chain():
    text, _ = _normalized("r = g(1) < h(2) < k(3) < m(4)\n")
    assert text == ("r = g(1) < (_chain_middle_1 := h(2)) and "
                    "_chain_middle_1 < (_chain_middle_2 := k(3)) and "
                    "(_chain_middle_2 < m(4))")
    calls = []

    def probe(name, value):
        def call(_):
            calls.append(name)
            return value
        return call

    namespace = {"g": probe("g", 5), "h": probe("h", 1),
                 "k": probe("k", 9), "m": probe("m", 9)}
    exec(compile(ast.parse(text), "<t>", "exec"), namespace)
    assert namespace["r"] is False and calls == ["g", "h"]


def test_fresh_name_skips_names_the_module_spells():
    text, _ = _normalized(
        "_chain_middle_1 = 0\nr = 0 < g(_chain_middle_1) < 9\n"
    )
    assert "(_chain_middle_2 := g(_chain_middle_1)) and _chain_middle_2 < 9" in text


@pytest.mark.parametrize("source", [
    "r = [0 < g(x) < 9 for x in xs]\n",
    "r = {x: 0 < g(x) < 9 for x in xs}\n",
    "r = any(0 < g(x) < 9 for x in xs)\n",
    "class C:\n    r = 0 < g(1) < 9\n",
])
def test_comprehension_and_class_body_call_middles_are_refused(source):
    with pytest.raises(ValueError, match="comprehension or class body"):
        _normalized(source)


def test_pure_middle_in_a_comprehension_is_still_spelled():
    text, _ = _normalized("r = [0 < x < 9 for x in xs]\n")
    assert text == "r = [0 < x and x < 9 for x in xs]"


def test_call_as_outer_operand_is_evaluated_once():
    text, receipts = _normalized("r = g(1) < x < h(2)\n")
    assert text == "r = g(1) < x and x < h(2)"
    assert receipts[0]["reevaluated_conversions"] == []
