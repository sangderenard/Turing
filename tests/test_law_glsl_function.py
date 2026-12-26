"""A law as a GLSL function (ssa_glsl_compute_backend.emit_ssa_scalar_to_glsl_function), and the text its graph's nodes are labelled with."""
import re

import sympy as sp

from src.compiler.ssa_glsl_compute_backend import emit_ssa_scalar_to_glsl_function
from src.compiler.symbolic_equation_compiler import compile_sympy_equations
from src.compiler.symbolic_process_graph import _SharedText

A, B, T = sp.symbols("a b t", real=True)
LAW = (sp.Eq(sp.Symbol("glow", real=True), sp.Piecewise((A*(1 - sp.exp(-B/A)), A > 0), (0, True)), evaluate=False),
       sp.Eq(sp.Symbol("spread", real=True), sp.erf(sp.sqrt(A)*T)/(1 + T**2), evaluate=False))


def _run(source, name, arguments):
    """The emitted function as Python reads it: every line is one declaration of one expression."""
    import math

    scope = {"exp": math.exp, "sqrt": math.sqrt, "abs": abs, "pow": pow, "bool": bool, "float": float,
             "true": True, "false": False, **arguments}
    for line in source.splitlines()[1:]:
        if match := re.fullmatch(r"    (?:float |bool )?(\w+) = (.*);", line):
            body = re.sub(r"^(\S+) \? (.*) : (.*)$", r"(\2) if \1 else (\3)", match[2])
            scope[match[1]] = eval(body, {}, scope)
    return scope


def test_the_function_is_the_law():
    compiled = compile_sympy_equations(LAW, name="glow_law")
    arguments = tuple(compiled.function.metadata["argument_names"])
    source = emit_ssa_scalar_to_glsl_function(compiled.function, arguments, ("glow", "spread"))
    assert source.startswith("void glow_law(float a, float b, float t, out float glow, out float spread) {")
    for a, b, t in ((2., .3, .7), (.5, 4., -1.4), (9., 0., 3.)):
        got = _run(source, "glow_law", dict(a=a, b=b, t=t))
        for equation in LAW:
            want = float(equation.rhs.subs({A: a, B: b, T: t}).evalf())
            assert abs(got[str(equation.lhs)] - want) < 2e-6*max(1., abs(want))


def test_the_shared_text_is_sympys_own():
    text = _SharedText()
    graph = compile_sympy_equations(LAW, name="glow_law").process_graph
    expressions = [d["expr_obj"] for _, d in graph.G.nodes(data=True) if isinstance(d.get("expr_obj"), sp.Basic)]
    assert len(expressions) > 200
    assert [text.doprint(e) for e in expressions] == [str(e) for e in expressions]
