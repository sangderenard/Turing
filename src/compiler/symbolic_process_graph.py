"""Canonical SymPy projection for semantic ProcessGraphs.

AST and SymPy are source languages.  Neither source object's field layout is
the ProcessGraph schema: both are normalized to explicit value nodes and
canonical operations before another source language is rendered.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from src.compiled_regions import compiled_region
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import sympy
from sympy.matrices.expressions.matexpr import MatrixElement
from ..common.tensors.symbolic_linalg import LinearSolve, LinearSolveComponent
from sympy.core.function import AppliedUndef
from sympy.printing.str import StrPrinter

from ..common.tensors.topological_reducer import _set_operands
from .concordance_declarations import INGEST_EDGE, REMOVE_NODE, REPLACE_INPUTS


def matrix_component_name(base: str, index: Sequence[int]) -> str:
    """The declared scalar name of component ``index`` of matrix ``base``.

    One spelling for both directions: an element of a MatrixSymbol read on a
    right-hand side becomes the input column of this name, and a component
    of a matrix-valued equation becomes the output of this name.  The
    compiler refuses a set in which this name collides with another input or
    output, so the spelling never decides identity by itself.
    """

    return "_".join((str(base), *(str(int(position)) for position in index)))


@dataclass(frozen=True)
class SympyProcessGraphRule:
    """One public SymPy-node to canonical ProcessGraph translation rule.

    ``roles`` is empty for variadic positional operations. Special importers
    for control, indexing, inputs, and literals use the named roles to retain
    structure which cannot be inferred from a flat argument list later.
    """

    operation: str
    roles: tuple[str, ...] = ()
    node_type: str | None = None


# This is deliberately a data table rather than a chain of type-name tests.
# Backends and tests can inspect it, and adding a new exact SymPy primitive is
# a one-line change. Special shapes still use the same rule after normalizing
# their arguments (Piecewise is nested Select; Indexed has base/index roles).
SYMPY_PROCESS_GRAPH_TRANSLATIONS: Mapping[object, SympyProcessGraphRule] = (
    MappingProxyType({
        sympy.Symbol: SympyProcessGraphRule("input", node_type="Input"),
        sympy.IndexedBase: SympyProcessGraphRule(
            "input", node_type="Input"
        ),
        # An element of a MatrixSymbol is one declared input column; the
        # node carries the matrix, its shape and the element index.
        MatrixElement: SympyProcessGraphRule("input", node_type="Input"),
        sympy.Integer: SympyProcessGraphRule("const", node_type="Constant"),
        sympy.Float: SympyProcessGraphRule("const", node_type="Constant"),
        sympy.Rational: SympyProcessGraphRule("const", node_type="Constant"),
        sympy.Add: SympyProcessGraphRule("Add"),
        sympy.Mul: SympyProcessGraphRule("Mul"),
        sympy.Pow: SympyProcessGraphRule("Pow"),
        sympy.Mod: SympyProcessGraphRule("Mod"),
        sympy.Abs: SympyProcessGraphRule("Abs"),
        sympy.sin: SympyProcessGraphRule("Sin"),
        sympy.cos: SympyProcessGraphRule("Cos"),
        sympy.tan: SympyProcessGraphRule("Tan"),
        sympy.tanh: SympyProcessGraphRule("Tanh"),
        sympy.exp: SympyProcessGraphRule("Exp"),
        sympy.log: SympyProcessGraphRule("Log"),
        sympy.floor: SympyProcessGraphRule("Floor"),
        sympy.ceiling: SympyProcessGraphRule("Ceil"),
        sympy.Min: SympyProcessGraphRule("minimum"),
        sympy.Max: SympyProcessGraphRule("maximum"),
        sympy.Equality: SympyProcessGraphRule("Eq", ("left", "right")),
        sympy.Unequality: SympyProcessGraphRule("Ne", ("left", "right")),
        sympy.StrictLessThan: SympyProcessGraphRule("Lt", ("left", "right")),
        sympy.LessThan: SympyProcessGraphRule("Le", ("left", "right")),
        sympy.StrictGreaterThan: SympyProcessGraphRule("Gt", ("left", "right")),
        sympy.GreaterThan: SympyProcessGraphRule("Ge", ("left", "right")),
        sympy.And: SympyProcessGraphRule("LAnd"),
        sympy.Or: SympyProcessGraphRule("LOr"),
        sympy.Not: SympyProcessGraphRule("LNot", ("operand",)),
        sympy.Xor: SympyProcessGraphRule("LXor"),
        sympy.ITE: SympyProcessGraphRule(
            "Select", ("condition", "if_true", "if_false")
        ),
        sympy.Indexed: SympyProcessGraphRule("Indexed", ("base", "index")),
        sympy.Piecewise: SympyProcessGraphRule(
            "Select", ("condition", "if_true", "if_false")
        ),
        sympy.Tuple: SympyProcessGraphRule("Tuple"),
        sympy.Function: SympyProcessGraphRule("Call"),
        "getitem": SympyProcessGraphRule("Indexed", ("base", "index")),
        "Bytes": SympyProcessGraphRule("const", node_type="Constant"),
        "String": SympyProcessGraphRule("const", node_type="Constant"),
    })
)


@dataclass(frozen=True)
class SymbolicReductionReport:
    source_nodes: int
    rebuilt_nodes: int
    original: tuple[sympy.Basic, ...]
    reduced: tuple[sympy.Basic, ...]


@dataclass(frozen=True)
class SymbolicProcessModel:
    """A solver-oriented relational view of one ProcessGraph.

    ``expressions`` maps every graph value ID to a SymPy value.  Inputs retain
    their source names; intermediate values use stable ``value_<id>`` names.
    Equations describe data flow without expanding away sharing, while
    ``constraints`` carry facts such as a branch selector being in ``{0, 1}``.
    Unsupported operations remain explicit uninterpreted SymPy functions and
    are listed in ``uninterpreted`` rather than silently receiving invented
    semantics.
    """

    expressions: Mapping[int, sympy.Basic]
    equations: tuple[sympy.Basic, ...]
    constraints: tuple[sympy.Basic, ...]
    inputs: Mapping[str, sympy.Basic]
    outputs: tuple[sympy.Basic, ...]
    uninterpreted: tuple[tuple[int, str], ...]
    node_specs: Mapping[int, "SymbolicProcessNode"]
    ordering_edges: tuple[tuple[int, int], ...]

    @property
    def relations(self) -> tuple[sympy.Basic, ...]:
        """All equations and domain constraints accepted by SymPy solvers."""

        return self.equations + self.constraints


@dataclass(frozen=True)
class SymbolicTransitionUnroll:
    """A bounded recurrence expressed as ordinary SymPy equations."""

    states: tuple[Mapping[str, sympy.Symbol], ...]
    equations: tuple[sympy.Basic, ...]


@dataclass(frozen=True)
class SymbolicProcessNode:
    """Process metadata carried beside a node's mathematical equation."""

    operation: str
    node_type: str
    label: str
    attributes: Mapping[str, Any]
    constant: Any
    tensor: Mapping[str, Any]
    bit_quanta: Mapping[str, Any]
    parents: tuple[tuple[int, str], ...]

_CANONICAL_FUNCTIONS = {
    "Sin": sympy.sin,
    "sin": sympy.sin,
    "Cos": sympy.cos,
    "cos": sympy.cos,
    "Tan": sympy.tan,
    "tan": sympy.tan,
    "Tanh": sympy.tanh,
    "tanh": sympy.tanh,
    "Exp": sympy.exp,
    "exp": sympy.exp,
    "Log": sympy.log,
    "log": sympy.log,
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "Sqrt": sympy.sqrt,
    "sqrt": sympy.sqrt,
    "Floor": sympy.floor,
    "floor": sympy.floor,
    "Ceiling": sympy.ceiling,
    "ceiling": sympy.ceiling,
    "Min": sympy.Min,
    "min": sympy.Min,
    "minimum": sympy.Min,
    "Max": sympy.Max,
    "max": sympy.Max,
    "maximum": sympy.Max,
}

#: Operation of a Derivative SymPy could not take: operand ``arg:0`` is the
#: differentiated value, operand ``wrt`` the variable.  It is resolved by
#: :func:`resolve_graph_reverse_sockets`, never lowered.
GRAPH_REVERSE_SOCKET = "graph_reverse"


def resolve_graph_reverse_sockets(graph: Any) -> tuple[int, ...]:
    """Replace every ``graph_reverse`` socket with its spliced graph reverse.

    Call this once the graph is complete and every node carries its tensor
    descriptor.  Sockets resolve in dependency order, so a higher order
    differentiates the reverse spliced for the order below it.  Each splice
    happens at the socket's own identity cell.  Returns the gradient value
    ids that replaced the sockets.
    """

    import networkx as nx

    from ..common.tensors.topological_reducer import (
        _redirect_value, node_identity_cell,
    )
    from .process_graph_autograd import splice_graph_reverse
    from .process_graph_function_linking import _replace_graph_metadata_value

    resolved: list[int] = []
    while True:
        sockets = tuple(
            int(node_id) for node_id in nx.topological_sort(graph.G)
            if graph.G.nodes[node_id].get("op") == GRAPH_REVERSE_SOCKET
        )
        if not sockets:
            return tuple(resolved)
        # The reverse is taken from these descriptors, so they go on the book
        # first: the SymPy compilers' stamped scalar model types are their
        # declaration; values spliced in earlier derive from their reverse.
        from .process_graph_autograd import post_graph_tensor_descriptors

        post_graph_tensor_descriptors(graph, declared_by="symbolic equation model")
        socket = sockets[0]
        operands = dict(
            (str(role), int(parent))
            for parent, role in graph.G.nodes[socket].get("parents") or ()
        )
        if set(operands) != {"arg:0", "wrt"}:
            raise ValueError(
                f"graph_reverse socket {socket} has operands {sorted(operands)!r}"
            )
        result = splice_graph_reverse(
            graph,
            output=operands["arg:0"],
            wrt=(operands["wrt"],),
            context_cells=(node_identity_cell(graph, socket),),
        )
        gradient = int(result.gradient_value_ids[operands["wrt"]])
        _replace_graph_metadata_value(graph, socket, gradient)
        _redirect_value(graph, socket, gradient)
        graph.node_map.pop(socket, None)
        resolved.append(gradient)


_LOGICAL_FUNCTIONS = {
    "LAnd": sympy.And,
    "LOr": sympy.Or,
    "LNot": sympy.Not,
    "LXor": sympy.Xor,
}

_BINARY = {
    "Add": lambda a, b: a + b,
    "add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b,
    "div": lambda a, b: a / b,
    "truediv": lambda a, b: a / b,
    "FloorDiv": lambda a, b: sympy.floor(a / b),
    "floordiv": lambda a, b: sympy.floor(a / b),
    "Mod": sympy.Mod,
    "mod": sympy.Mod,
    "Pow": lambda a, b: a**b,
    "pow": lambda a, b: a**b,
    "Equality": sympy.Eq,
    "equal": sympy.Eq,
    "Unequality": sympy.Ne,
    "not_equal": sympy.Ne,
    "StrictLessThan": sympy.Lt,
    "less": sympy.Lt,
    "LessThanOrEqual": sympy.Le,
    "less_equal": sympy.Le,
    "StrictGreaterThan": sympy.Gt,
    "greater": sympy.Gt,
    "GreaterThanOrEqual": sympy.Ge,
    "greater_equal": sympy.Ge,
    "eq": sympy.Eq,
    "ne": sympy.Ne,
    "lt": sympy.Lt,
    "le": sympy.Le,
    "gt": sympy.Gt,
    "ge": sympy.Ge,
}

_IDENTITY_OPERATIONS = {"return", "Return", "store", "Store", "output", "Output"}

_BOOLEAN_POLYNOMIAL_OPERATIONS = {
    "and": lambda a, b: a * b,
    "logical_and": lambda a, b: a * b,
    "bitand": lambda a, b: a * b,
    "nand": lambda a, b: 1 - a * b,
    "or": lambda a, b: a + b - a * b,
    "logical_or": lambda a, b: a + b - a * b,
    "bitor": lambda a, b: a + b - a * b,
    "xor": lambda a, b: a + b - 2 * a * b,
    "logical_xor": lambda a, b: a + b - 2 * a * b,
    "bitxor": lambda a, b: a + b - 2 * a * b,
    "LAnd": lambda a, b: a * b,
    "LOr": lambda a, b: a + b - a * b,
    "LXor": lambda a, b: a + b - 2 * a * b,
}

_BOOLEAN_NOT_OPERATIONS = {
    "not", "logical_not", "invert", "Invert", "LNot",
}


def _sympy_literal(value: Any) -> sympy.Basic:
    """Represent a Python literal as a genuine SymPy expression node."""

    if isinstance(value, bytes):
        return sympy.Function("Bytes")(*map(sympy.Integer, value))
    if isinstance(value, str):
        return sympy.Function("String")(*map(sympy.Integer, map(ord, value)))
    if isinstance(value, (tuple, list)):
        return sympy.Tuple(*(_sympy_literal(item) for item in value))
    if value is None:
        return sympy.Function("NoneValue")()
    if value is Ellipsis:
        return sympy.Function("EllipsisValue")()
    result = sympy.sympify(value)
    if isinstance(result, sympy.Basic):
        return result
    return sympy.Symbol(repr(value))


def boolean_domain_constraint(value: sympy.Basic) -> sympy.Basic:
    """Return the polynomial constraint which makes ``value`` Boolean.

    Over characteristic zero, ``x * (x - 1) = 0`` has exactly the roots zero
    and one.  This lets algebraic solvers reason about control predicates and
    bit operations without crossing into Python truth-value evaluation.
    """

    value = sympy.sympify(value)
    return sympy.Eq(value * (value - 1), 0)


def boolean_polynomial(operation: str, *operands: sympy.Basic) -> sympy.Basic:
    """Encode a Boolean primitive as a multilinear polynomial.

    The caller must include :func:`boolean_domain_constraint` for every free
    operand when the symbols do not already carry an equivalent assumption.
    """

    operation = str(operation)
    values = tuple(sympy.sympify(value) for value in operands)
    if operation in _BOOLEAN_NOT_OPERATIONS and len(values) == 1:
        return 1 - values[0]
    function = _BOOLEAN_POLYNOMIAL_OPERATIONS.get(operation)
    if function is None or len(values) < 2:
        raise ValueError(
            f"unsupported Boolean polynomial operation {operation!r} "
            f"with {len(values)} operands"
        )
    result = values[0]
    for value in values[1:]:
        result = function(result, value)
    return sympy.expand(result)


def polynomial_select(
    condition: sympy.Basic,
    if_true: sympy.Basic,
    if_false: sympy.Basic,
) -> sympy.Basic:
    """Return the exact 0/1 polynomial encoding of a control-flow merge."""

    condition, if_true, if_false = map(
        sympy.sympify, (condition, if_true, if_false)
    )
    return sympy.expand(if_false + condition * (if_true - if_false))


def _sympy_condition(value: sympy.Basic) -> sympy.Basic:
    value = sympy.sympify(value)
    if (
        value in (sympy.true, sympy.false)
        or isinstance(value, sympy.logic.boolalg.Boolean)
        or getattr(value, "is_Boolean", False)
    ):
        return value
    return sympy.Ne(value, 0)


def _selected_output_ids(
    graph: Any,
    output_ids: Iterable[int] | None,
) -> tuple[int, ...]:
    if output_ids is not None:
        return tuple(int(node_id) for node_id in output_ids)
    deployment_outputs = tuple(
        int(value)
        for value in graph.G.graph.get("deployment_outputs", ())
        if value in graph.G
    )
    identity_table = graph.G.graph.get("identity_table") or {}
    output_names = graph.G.graph.get("function_outputs") or ()
    selected = tuple(
        int(identity_table[name][-1])
        for name in output_names
        if name in identity_table and identity_table[name]
    )
    return deployment_outputs or selected or tuple(map(int, graph.roots))


def unsigned_bit_expression(bits: Sequence[sympy.Basic]) -> sympy.Basic:
    """Recombine little-endian Boolean bits into an unsigned integer."""

    return sympy.Add(*(
        (1 << index) * sympy.sympify(bit)
        for index, bit in enumerate(bits)
    ))


def unroll_symbolic_transition(
    transitions: Mapping[str, sympy.Basic],
    steps: int,
    *,
    initial: Mapping[str, sympy.Basic] | None = None,
    symbol_prefix: str = "state",
) -> SymbolicTransitionUnroll:
    """Turn a simultaneous state recurrence into a bounded equation system.

    ``transitions`` are written using symbols named after the state keys.  All
    right-hand sides are substituted from time ``t`` before any assignment is
    made, matching simultaneous/SSA state updates.  A branch can be expressed
    with :func:`polynomial_select` or ``sympy.Piecewise``.
    """

    if steps < 0:
        raise ValueError("steps must be non-negative")
    names = tuple(str(name) for name in transitions)
    if not names:
        raise ValueError("at least one state transition is required")
    if set(names) != set(map(str, transitions.keys())):
        raise ValueError("state names must have distinct string forms")
    base_symbols = {name: sympy.Symbol(name) for name in names}
    states = tuple(
        {
            name: sympy.Symbol(f"{symbol_prefix}_{name}_{step}")
            for name in names
        }
        for step in range(steps + 1)
    )
    equations: list[sympy.Basic] = []
    if initial is not None:
        unknown = set(map(str, initial)) - set(names)
        if unknown:
            raise ValueError(f"initial values name unknown states: {sorted(unknown)!r}")
        for name, value in initial.items():
            equations.append(sympy.Eq(states[0][str(name)], sympy.sympify(value)))
    normalized = {str(name): sympy.sympify(value) for name, value in transitions.items()}
    for step in range(steps):
        substitutions = {
            base_symbols[name]: states[step][name]
            for name in names
        }
        for name in names:
            equations.append(sympy.Eq(
                states[step + 1][name],
                normalized[name].subs(substitutions, simultaneous=True),
            ))
    return SymbolicTransitionUnroll(states, tuple(equations))


def aggressively_simplify_expression(
    expression: sympy.Basic,
    *,
    rounds: int = 2,
) -> sympy.Basic:
    """Try several SymPy normal forms and retain the least costly result.

    SymPy transformations are heuristic and no single normal form dominates
    for every expression.  This bounded search feeds each round's candidates
    through algebraic, rational, power, and trigonometric simplifiers, then
    chooses by operation count with deterministic ``srepr`` length/tie-breaks.
    A transformation which rejects the expression is simply not a candidate.
    """

    if rounds < 1:
        raise ValueError("rounds must be positive")
    original = sympy.sympify(expression)
    transformations = (
        sympy.simplify,
        sympy.cancel,
        sympy.factor,
        sympy.ratsimp,
        sympy.trigsimp,
        lambda value: sympy.powsimp(value, deep=True, force=True),
        lambda value: sympy.factor(sympy.expand(value)),
    )
    candidates = {sympy.srepr(original): original}
    frontier = (original,)
    for _round in range(rounds):
        next_frontier = []
        for candidate in frontier:
            for transform in transformations:
                try:
                    transformed = sympy.sympify(transform(candidate))
                except Exception:
                    # SymPy's transformation APIs do not share one rejection
                    # exception. For example, ratsimp(Tuple(...)) currently
                    # raises AttributeError. A failed heuristic is not a failed
                    # simplification search; retain the other candidates.
                    continue
                representation = sympy.srepr(transformed)
                if representation in candidates:
                    continue
                candidates[representation] = transformed
                next_frontier.append(transformed)
        if not next_frontier:
            break
        frontier = tuple(next_frontier)

    def cost(value: sympy.Basic) -> tuple[int, int, str]:
        representation = sympy.srepr(value)
        return int(sympy.count_ops(value)), len(representation), representation

    return min(candidates.values(), key=cost)


def _sympy_process_graph_rule(
    value: sympy.Basic,
) -> SympyProcessGraphRule | None:
    """Look up an exact, named-function, or inherited translation rule."""

    direct = SYMPY_PROCESS_GRAPH_TRANSLATIONS.get(type(value))
    if direct is not None:
        return direct
    function = getattr(value, "func", None)
    direct = SYMPY_PROCESS_GRAPH_TRANSLATIONS.get(function)
    if direct is not None:
        return direct
    function_name = getattr(function, "__name__", None)
    direct = SYMPY_PROCESS_GRAPH_TRANSLATIONS.get(function_name)
    if direct is not None:
        return direct
    for base in type(value).__mro__[1:]:
        inherited = SYMPY_PROCESS_GRAPH_TRANSLATIONS.get(base)
        if inherited is not None:
            return inherited
    return None


class _SharedText(StrPrinter):
    """``str(value)`` of every node of one graph, each distinct subexpression spelled once.

    An expression's nodes are its subexpressions, and sympy's printer spells each of them whole:
    a law whose terms are shared (the CRT texel law, whose erf is a 39-term Horner sum of one
    square) is printed as the tree it is not, for over 100 s; the graph has a few hundred nodes.
    """

    def __init__(self):
        super().__init__()
        self._spelled: dict[sympy.Basic, str] = {}

    def _print(self, expr, **kwargs):
        if kwargs or not isinstance(expr, sympy.Basic):
            return super()._print(expr, **kwargs)
        # Numbers of one value and different class (1, 1.0) are equal keys: their texts are not shared.
        key = (type(expr), expr)
        if (text := self._spelled.get(key)) is None:
            text = self._spelled[key] = super()._print(expr)
        return text


def _exact_respelling(value):
    """An exact identity into constructs this ingestion already lowers, or None.

    Every entry is an identity, never an approximation: no smoothing width,
    no tolerance.  A construct that needs a declared meaning (a domain
    integral, an operator on a field) is refused by name instead of guessed.
    Sum and Product are not respelled here: they are declared reductions,
    lowered through ``bitops.declare`` (see ``lower_sum_declaration``).
    """
    if isinstance(value, sympy.Subs):
        return value.doit()
    if isinstance(value, sympy.sign):
        (arg,) = value.args
        return sympy.Piecewise((1, arg > 0), (-1, arg < 0), (0, True))
    if isinstance(value, sympy.Heaviside):
        arg = value.args[0]
        at_zero = value.args[1] if len(value.args) > 1 else sympy.Rational(1, 2)
        return sympy.Piecewise((1, arg > 0), (0, arg < 0), (at_zero, True))
    if isinstance(value, sympy.coth):
        return sympy.cosh(value.args[0]) / sympy.sinh(value.args[0])
    if isinstance(value, sympy.cot):
        return sympy.cos(value.args[0]) / sympy.sin(value.args[0])
    if isinstance(value, sympy.sec):
        return 1 / sympy.cos(value.args[0])
    if isinstance(value, sympy.csc):
        return 1 / sympy.sin(value.args[0])
    if isinstance(value, sympy.LambertW):
        return _lambertw_definition(value)
    if isinstance(value, sympy.erf):
        return _erf_definition(value)
    return None


#: Where erf is +-1 in binary64: 1 - erf(x) < 2**-54 from 379/64 on
#: (erfc(379/64) = 5.53e-17; erfc = 2**-54 at 5.92159).
ERF_SATURATION = sympy.Rational(379, 64)
#: Below this |x| erf is Kummer's series; from it on, 1 - erfc by the even
#: continued fraction. Chosen for the fewest operations: the series needs
#: 39 terms to 5/2 (99 to the saturation radius) and the fraction 15 levels
#: from 5/2 (measured 2026-12-09, crt texel law; see _erf_definition).
ERF_KUMMER_RADIUS = sympy.Rational(5, 2)
#: Levels of the even fraction: the first count whose erfc is within 2**-58
#: absolute of mpmath at 5/2, 11/4 and 7/2 (it converges faster as x grows).
ERF_FRACTION_LEVELS = 15


def _erf_kummer_coefficients(radius=ERF_KUMMER_RADIUS) -> tuple:
    """``2**n / (2n+1)!!``: the series of ``1F1(1; 3/2; u)`` in ``u = x**2``.

    Exact rationals. The order is the first at which the tail, bounded
    geometrically once the term ratio ``2u/(2n+3)`` is below 1, is under
    ``2**-60`` of the partial sum at ``u = radius**2`` (39 terms at 5/2).
    """
    from fractions import Fraction

    radius = Fraction(radius.p, radius.q)
    u = radius * radius
    coefficients, coefficient, partial, term, n = [], Fraction(1), Fraction(0), Fraction(1), 0
    while True:
        coefficients.append(coefficient)
        partial += term
        n += 1
        coefficient = coefficient * 2 / (2 * n + 1)
        term = term * 2 * u / (2 * n + 1)
        ratio = 2 * u / (2 * n + 3)
        if ratio < 1 and term / (1 - ratio) < partial / 2 ** 60:
            break
    return tuple(sympy.Rational(c.numerator, c.denominator) for c in coefficients)


def _erf_definition(value):
    """``erf(x)`` as a subgraph of exp, Abs, Piecewise and arithmetic.

    Kummer's transformation, ``erf(x) = (2/sqrt(pi)) x e^(-x**2)
    1F1(1; 3/2; x**2)``: the hypergeometric series has positive terms only,
    so its Horner sum in ``u = x**2`` cannot cancel, where erf's own Taylor
    series alternates with terms reaching 1e14 at x = 6. The factor ``|x|``
    keeps small arguments relatively accurate. The series is used below
    ``ERF_KUMMER_RADIUS``; from there erf is ``1 - erfc`` with erfc as the
    even (J-) continued fraction ``erfc(x) = (2/sqrt(pi)) x e^(-x**2) /
    (2x**2 + 1 - 1*2/(2x**2 + 5 - 3*4/(2x**2 + 9 - ...)))``, whose levels
    are all positive there (no cancellation) and where erfc <= 4.1e-4, so
    its absolute error is what erf needs. The split replaced a 99-term
    series over the whole range (2026-12-09): about 120 operations instead
    of about 205, 117 -> 72 ns a row in the Wasm batch lane, and the worst
    error against mpmath over [-7, 7] fell from 1.3e-15 to 4.4e-16. Each
    branch's argument is selected BEFORE its arithmetic, as
    ``_lambertw_definition`` selects its seeds: the series sees 0 outside
    its radius, the fraction sees the radius inside it, and |x| is clamped
    to ``ERF_SATURATION``, where erf is +-1 in binary64 (``1 - erfc``
    rounds to 1 there), so no lane evaluates a branch out of range. One
    ``exp(-x**2)`` of the clamped |x| serves both branches: in each one's
    own range its argument is that |x|. erf is odd: the sign is applied
    last. Like Lambert W this is not an exact identity but the function
    evaluated to the working precision, and no process of its own: a law's
    erf lowers wherever exp and Piecewise do. A NaN argument answers 1
    (every comparison is false), not NaN.
    """
    if len(value.args) != 1:
        raise ValueError(f"erf takes one argument, got {value.args!r}")
    (argument,) = value.args
    magnitude = sympy.Abs(argument)
    clamped = sympy.Piecewise((magnitude, sympy.StrictLessThan(magnitude, ERF_SATURATION)),
                              (ERF_SATURATION, True))
    gauss = sympy.exp(-clamped * clamped)
    inside = sympy.StrictLessThan(magnitude, ERF_KUMMER_RADIUS)
    reduced = sympy.Piecewise((magnitude, inside), (0, True))
    square = reduced * reduced
    series = sympy.Integer(0)
    for coefficient in reversed(_erf_kummer_coefficients()):
        series = coefficient + square * series
    # 2/sqrt(pi) as a 40-digit rational, as the coefficients are rationals:
    # left symbolic, the batch lane spelled sqrt(pi) as a tensor kernel
    # call with a scalar result that has no arena ("lacks a booked static
    # arena", 2026-12-09).
    scale = sympy.Rational(str(sympy.N(2 / sympy.sqrt(sympy.pi), 40)))
    near = scale * reduced * gauss * series
    outer = sympy.Piecewise((ERF_KUMMER_RADIUS, inside), (clamped, True))
    twice_square = 2 * outer * outer
    fraction = twice_square + 4 * ERF_FRACTION_LEVELS + 1
    for level in range(ERF_FRACTION_LEVELS, 0, -1):
        fraction = twice_square + (4 * level - 3) - sympy.Integer((2 * level - 1) * (2 * level)) / fraction
    far = 1 - scale * outer * gauss / fraction
    positive = sympy.Piecewise((near, inside), (far, True))
    return sympy.Piecewise((-positive, sympy.StrictLessThan(argument, 0)), (positive, True))


def _lambertw_definition(value):
    """``LambertW(x)`` as its defining equation ``w e^w = x``, solved in SymPy.

    A subgraph of constructs every table already has (``exp``, ``log``,
    ``Pow``, ``Piecewise``), so a law's Lambert W lowers wherever its
    primitives do and is never a process of its own. The definition is
    ``SignalMath.lambertw``'s, written over SymPy: principal real branch;
    seeds from the equation's expansions -- the branch series in
    ``p = sqrt(2 (e x + 1))`` below ``-1/4``, ``L - log L`` above ``e``,
    ``log(1 + x)`` between, each argument selected BEFORE its arithmetic so
    no lane makes a NaN for the selection to carry -- then
    ``LAMBERTW_HALLEY_STEPS`` Halley steps on ``f(w) = w e^w - x`` divided
    through by ``e^w`` (``r = w - x e^-w``), which converge in binary64 (worst
    4 ulp above ``-0.36``; the branch point carries the cancellation in
    ``e x + 1``). Not an exact identity like the entries above: the equation
    solved to the working precision. ``AbstractTensor.lambertw`` is the same
    equation on the signal-math surface and is what a law compiled FROM
    AbstractTensor reaches; SymPy reaches this. Another branch (``LambertW(x,
    k)``) has no definition here and is refused.
    """
    from ..common.tensors.signal_math import LAMBERTW_HALLEY_STEPS

    if len(value.args) != 1:
        raise ValueError(
            f"{value}: only the principal branch of LambertW has a definition")
    (x,) = value.args
    e = sympy.Float(sympy.E, 17)
    quarter = sympy.Rational(-1, 4)
    branch, large = x < quarter, x > e
    p = sympy.sqrt(2 * (e * sympy.Piecewise((x, branch), (quarter, True)) + 1))
    near = ((p * sympy.Rational(11, 72) - sympy.Rational(1, 3)) * p + 1) * p - 1
    logged = sympy.log(sympy.Piecewise((x, large), (e, True)))
    far = logged - sympy.log(logged)
    middle = sympy.log(1 + sympy.Piecewise((0, branch), (x, True)))
    w = sympy.Piecewise((near, branch), (far, large), (middle, True))
    # The steps are plain arithmetic. The AbstractTensor form guards two
    # exact points with selections; here they are not needed and cost
    # SymPy minutes per step to construct over the shared iterate. A settled
    # lane (r = 0) already steps by 0 / denominator = 0, and the slope
    # w + 1 vanishes only on an iterate of exactly -1, which the branch seed
    # reaches only at x = -1/e exactly.
    for _ in range(LAMBERTW_HALLEY_STEPS):
        residual = w - x * sympy.exp(-w)
        slope = w + 1
        w = w - residual / (slope - (w + 2) * residual / (2 * slope))
    return w


#: Gauss-Legendre points used when an Integral survives symbolic
#: integration (see ingest_sympy_expression).  Five matches the reduced tire
#: contact law's verified quadrature: exact through degree 9.
INTEGRAL_QUADRATURE_POINTS = 5


def _gauss_legendre_rule(points: int = INTEGRAL_QUADRATURE_POINTS):
    """(node, weight) pairs on [-1, 1], as exact SymPy Floats (17 digits)."""
    from sympy.integrals.quadrature import gauss_legendre

    nodes, weights = gauss_legendre(points, 17)
    return tuple(zip(nodes, weights))


def _split_reduction(value):
    """Exact identities that split a one-axis Sum/Product, or ``value`` itself.

    Only identities, never approximations:

    * linearity           Sum(f + g) = Sum(f) + Sum(g)
    * index-free factor   Sum(c * f) = c * Sum(f)        Prod(c * f) = c**n * Prod(f)
    * index-free body     Sum(c) = n * c                 Prod(c) = c**n
    * factors of a product  Prod(f * g) = Prod(f) * Prod(g)

    where ``n = hi - lo + 1``.  Each piece is then offered to SymPy again
    (a piece may close where the whole did not); what is left is a pure
    numeric reduction.
    """

    if len(value.limits) != 1 or len(value.limits[0]) != 3:
        return value
    limit = value.limits[0]
    var, lower, upper = limit
    body = value.function
    count = upper - lower + 1
    if isinstance(value, sympy.Sum):
        if isinstance(body, sympy.Add):
            return sympy.Add(*(sympy.Sum(term, limit) for term in body.args))
        independent, dependent = body.as_independent(var, as_Add=False)
        if dependent == 1:
            return count * body
        if independent != 1:
            return independent * sympy.Sum(dependent, limit)
        return value
    independent, dependent = body.as_independent(var, as_Add=False)
    if dependent == 1:
        return body ** count
    if independent != 1:
        return independent ** count * sympy.Product(dependent, limit)
    if isinstance(body, sympy.Mul):
        return sympy.Mul(*(sympy.Product(factor, limit) for factor in body.args))
    return value


#: The ``symbolic_transform`` kind a declared reduction posts on the trailing
#: ``unsqueeze(-1)`` that leaves room for the batch the law runs over.  A
#: callsite whose every input is a declared scalar has no batch: its
#: specialized copy folds this node to its operand (``glsl_deployment_strategy``
#: structural fold), so a Sum of scalars is a scalar.
REDUCTION_BATCH_AXIS = "reduction_batch_axis"


def _place_axis(ingest, node_id: int, position: int, rank: int,
                authored: Any = None) -> int:
    """A 1-D axis tensor reshaped to ``rank + 1`` dims, its extent at ``position``.

    The trailing dimension is left for the batch the law runs over, so every
    ordinary law value (shape ``(batch,)``) broadcasts against every axis.
    That last ``unsqueeze(-1)`` is declared the batch axis
    (``REDUCTION_BATCH_AXIS``) on the book.
    """

    # The axes are their own constants (``literal``: not memoized), never the
    # law's ``-1`` / ``0`` numbers: one value read both as an axis and as a
    # number could be neither (``symbolic_equation_compiler.
    # _structural_constants`` keeps a constant an integer only when every
    # consumer reads it as one).  Observed: the whole orbital set shares
    # ``-1`` with ``-mu * ...`` and its quadrature read ``unsqueeze(-1.0)``.
    minus_one = ingest.literal(-1)
    zero = ingest.literal(0)
    for _ in range(position):
        node_id = ingest.op("unsqueeze", (node_id, zero))
    for _ in range(rank - position):
        node_id = ingest.op("unsqueeze", (node_id, minus_one))
    # The last axis appended is the batch's (every unsqueeze(-1) appends one
    # unit axis; the final one is dimension ``rank``).
    # The cell rides on the node as the index axis's does
    # (``declared_lowering_cell``), so a copy of the graph reads its row.
    if authored is not None:
        ingest.node_attributes(node_id)["declared_batch_axis_cell"] = (
            ingest.transform(node_id, REDUCTION_BATCH_AXIS,
                             f"batch axis {rank} of {rank + 1}", authored)
        )
    return node_id


def resident_identity_nodes(graph: Any) -> dict[Any, int]:
    """Each resident node by its identity cell: the one map an operand cell
    (``process_graph_operands``) is resolved through, built once."""

    from ..common.tensors.topological_reducer import node_identity_cell

    return {node_identity_cell(graph, int(node)): int(node) for node in graph.G}


def post_law_value_axes(graph: Any, node_id: int, resident: Mapping[Any, int]):
    """Post whether a declared reduction axis is among ``node_id``'s causes.

    A value with a ``reduction_index_axis`` transform row is an axis; any
    other value is axis-free exactly when every operand is.  The row is DERIVED
    from the value's identity cell, its ``process_graph_operands`` row and
    each operand's own ``law_value_axes`` row, so the whole answer is a path
    through the book.  An operand with no row (a graph this rule never
    declared) leaves the value undeclared: ``None``, no claim either way.
    """

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        INGESTION, LAW_VALUE_AXES, SYMBOLIC_TRANSFORM, LawValueAxesFact,
    )
    from .identity_concordance import Derived, Mode, current_identity_book
    from .process_graph_facts import operands

    book = current_identity_book()
    scope = tuple(graph.G.graph["ingestion_value_scope"])
    data = graph.G.nodes[int(node_id)]
    sources = [node_identity_cell(graph, int(node_id))]
    # An axis is what a declared reduction says it is: its
    # ``reduction_index_axis`` transform row (the Sum's arange, the
    # Integral's rule nodes and weights).  ``max(n - 1)`` and the count's
    # ``to_dtype`` are tensor operations but values of the law.
    axis_cell = book.latest_ref(SYMBOLIC_TRANSFORM, (scope, int(node_id)))
    axis_free = not (
        axis_cell is not None
        and getattr(book.page(SYMBOLIC_TRANSFORM).cell(
            axis_cell.row, axis_cell.column,
        ), "transform", None) == REDUCTION_INDEX_AXIS
    )
    if not axis_free:
        sources.append(axis_cell)
    if str(data.get("type") or data.get("op") or "").casefold() in {
        "const", "constant",
    }:
        # A literal is one value of the law only when its own concorded
        # payload is rank zero; the quadrature rule's node tuple is not.
        import numpy

        from .concorded_literals import MISSING, literal

        payload, literal_cells = literal(graph, int(node_id))
        if payload is MISSING:
            return None
        sources.extend(literal_cells)
        axis_free = axis_free and numpy.ndim(payload) == 0
    if data.get("parents"):
        edges, edge_cell = operands(graph, int(node_id))
        sources.append(edge_cell)
        for operand_cell, _role in edges:
            parent = resident.get(operand_cell)
            row = (None if parent is None
                   else book.latest_ref(LAW_VALUE_AXES, (scope, int(parent))))
            if row is None:
                return None
            sources.append(row)
            axis_free = axis_free and book.page(LAW_VALUE_AXES).cell(
                row.row, row.column,
            ).axis_free
    return book.post(
        LAW_VALUE_AXES, (scope, int(node_id)), LawValueAxesFact(axis_free),
        stage=INGESTION, provenance=Derived(tuple(dict.fromkeys(sources))),
        mode=Mode.CONCORD,
    )


def declared_tensor_operation(graph: Any, node_id: int) -> str | None:
    """The operator ``node_id`` was declared at ingestion
    (``declared_tensor_operation`` row), else ``None``."""

    from .concordance_declarations import DECLARED_TENSOR_OPERATION
    from .identity_concordance import current_identity_book

    scope = graph.G.graph.get("ingestion_value_scope")
    if scope is None:
        return None
    return current_identity_book().page(DECLARED_TENSOR_OPERATION).latest(
        (tuple(scope), int(node_id)),
    )


def law_value_axis_free(graph: Any, node_id: int) -> bool:
    """Read ``node_id``'s ``law_value_axes`` row: True only when posted
    axis-free."""

    from .concordance_declarations import LAW_VALUE_AXES
    from .identity_concordance import current_identity_book

    scope = graph.G.graph.get("ingestion_value_scope")
    if scope is None:
        return False
    fact = current_identity_book().page(LAW_VALUE_AXES).latest(
        (tuple(scope), int(node_id)),
    )
    return bool(getattr(fact, "axis_free", False))


#: The source class a law scalar's stamped element kind states: the class a
#: source ``x: float`` (or ``int``, ``bool``) value carries.
_LAW_SCALAR_CLASSES = {
    "bool": "builtins.bool",
    "int": "builtins.int",
    "uint": "builtins.int",
    "float": "builtins.float",
}


def post_law_scalar_class(graph: Any, node_id: int):
    """Post the ``source_value_class`` of one value of the law.

    Program: tests/test_graph_function_splicing.py finite sum,
    ``Le(k_axis, n - 1)``.  Wrong record: the elementwise law took the rank-0
    side ``n - 1`` (every SymPy node carries a ``tensor`` stamp) for an
    unsettled placeholder and dropped it.  Owner decision (2026-11-27): a law
    scalar is declared settled the way a source scalar is, by its class row,
    and the law reads that row for SymPy and source values alike.  Rule: a
    value whose ``law_value_axes`` row says no declared reduction axis is
    among its causes, that is no declared tensor operation, and whose stamp
    states rank 0 is one value of the law; its class is the one its stamped
    element kind states (``builtins.float``; an integer structural constant
    ``builtins.int``; a predicate ``builtins.bool``).  DERIVED from the
    value's identity cell, its ``law_value_axes`` row and, for a constant,
    its ``constant_role`` row (which decides its dtype).  ``None`` when the
    value is not a law scalar.
    """

    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )
    from ..transmogrifier.dtype_layout import resolve as resolve_dtype
    from .concordance_declarations import CONSTANT_ROLE, LAW_VALUE_AXES
    from .identity_concordance import Derived, current_identity_book

    book = current_identity_book()
    scope = graph.G.graph.get("ingestion_value_scope")
    if scope is None:
        return None
    axes = book.latest_ref(LAW_VALUE_AXES, (tuple(scope), int(node_id)))
    if axes is None or not book.page(LAW_VALUE_AXES).cell(
        axes.row, axes.column,
    ).axis_free:
        return None
    if declared_tensor_operation(graph, int(node_id)) is not None:
        return None
    stamp = graph.G.nodes[int(node_id)].get("tensor") or {}
    if "shape" not in stamp or tuple(stamp["shape"] or ()) != ():
        return None
    layout = resolve_dtype(stamp.get("dtype"))
    class_identity = None if layout is None else _LAW_SCALAR_CLASSES.get(
        str(layout.kind),
    )
    if class_identity is None:
        return None
    sources = [node_identity_cell(graph, int(node_id)), axes]
    role = book.latest_ref(CONSTANT_ROLE, (tuple(scope), int(node_id)))
    if role is not None:
        sources.append(role)
    return _concord_source_value_class(
        _source_numeric_scope(graph.G), int(node_id), class_identity,
        source="law scalar",
        provenance=Derived(tuple(dict.fromkeys(
            cell for cell in sources if cell is not None
        ))),
    )


#: The ``symbolic_transform`` kind a declared Sum posts on its index axis:
#: ``arange(count)`` with end None, step 1 and no dtype, by declaration.
REDUCTION_INDEX_AXIS = "reduction_index_axis"


def _reduce_axes(ingest, term: int, rank: int, reduction: str) -> int:
    zero = ingest.literal(0)    # the axis, its own constant (``_place_axis``)
    for _ in range(rank):
        term = ingest.op("prod" if reduction == "product" else "sum", (term, zero))
    return term


def lower_sum_declaration(declaration, graph, ingest) -> int:
    """A declared Sum/Product as one vectorized reduction over its Domain.

    Each index axis is ``lo + arange(n)``; the Domain states its own size at
    run time (``n = max(hi - lo) + 1`` over whatever the bounds are), so no
    extent is declared ahead.  The body is evaluated once over every axis
    together, entries past each axis's own bound are masked to the
    reduction's neutral element, and one reduction per axis collapses them.
    Bounds may reference outer indices (a triangular sum): they are ingested
    with those indices bound to their axes.
    """

    reduction = declaration.fields["reduction"]
    neutral = sympy.Integer(1 if reduction == "product" else 0)
    ordered = tuple(zip(declaration.domain.axes, declaration.domain.limits))[::-1]
    rank = len(ordered)
    bindings: dict = {}
    masks = []
    for position, (var, limit) in enumerate(ordered):
        if limit is None:
            raise TypeError(
                f"{declaration.sympy!r}: index {var} has no bounds; a reduction "
                "needs a Domain that states its range")
        span = limit.upper - limit.lower
        if span.is_number:
            count = ingest.add_node(sympy.Integer(int(span) + 1))
            span_id = ingest.add_node(span)
        else:
            span_id = ingest.bound(span, bindings)
            extent = ingest.op("max", (span_id,))
            step = sympy.Dummy("extent")
            # An index range is integral by the Sum's own declaration: its
            # count is that integer, ``to_dtype(count, "int64")`` as the
            # AbstractTensor source spells it, so the arange is the
            # runtime-count arange every backend receives as a dynamic
            # descriptor (``tensor_ssa_lowering``).
            count = ingest.op("to_dtype", (
                ingest.bound(step + 1, {step: extent}), ingest.literal("int64"),
            ), roles=("receiver", "arg:0"))
        offset = sympy.Dummy("k")
        arange = ingest.op("arange", (count,))
        # The transform edge: this arange is the Sum's index axis, declared
        # here as ``arange(count)`` -- end None, step 1, no dtype -- so the
        # lowering reads its parameters from this row, not from an authored
        # call's omitted arguments (there is no authored call).
        graph.G.nodes[arange].setdefault("attributes", {})[
            "declared_lowering_cell"
        ] = ingest.transform(
            arange, REDUCTION_INDEX_AXIS, "arange(count)", declaration.sympy,
        )
        axis = _place_axis(ingest, arange, position, rank, declaration.sympy)
        spanned = sympy.Dummy("span")
        masks.append(ingest.bound(sympy.Le(offset, spanned), {offset: axis, spanned: span_id}))
        bindings[var] = ingest.bound(offset + limit.lower, {**bindings, offset: axis})
    term = ingest.bound(declaration.fields["body"], bindings)
    neutral_id = ingest.add_node(neutral)
    for mask in masks:
        term = ingest.op("where", (mask, term, neutral_id))
    return _reduce_axes(ingest, term, rank, reduction)


def lower_integral_declaration(declaration, graph, ingest) -> int:
    """An Integral is a Sum: weights times the integrand at the rule's nodes.

    Each finite axis gets the quadrature rule's nodes mapped onto its bounds
    (``mid + half * node``) and its weights times ``half``; the weighted
    integrand is then reduced exactly as a declared Sum is.  The node count is
    the rule's, so no mask is needed.
    """

    if "parametric" in declaration.fields:
        return ingest.add_node(declaration.fields["parametric"])
    ordered = tuple(zip(declaration.domain.axes, declaration.domain.limits))[::-1]
    rank = len(ordered)
    rule = _gauss_legendre_rule()
    bindings: dict = {}
    weighted = sympy.Integer(1)
    weight_bindings: dict = {}
    for position, (var, limit) in enumerate(ordered):
        if limit is None:
            raise TypeError(
                "Integral survived symbolic integration over a bare domain "
                f"{var}; a quadrature needs finite bounds or a declared Domain: "
                f"{declaration.sympy!r}")
        if limit.linfinity or limit.rinfinity:
            raise TypeError(
                "Integral survived symbolic integration with an infinite bound; "
                f"declare a mapped Domain before quadrature: {declaration.sympy!r}")
        half = (limit.upper - limit.lower) / 2
        mid = (limit.upper + limit.lower) / 2
        rule_nodes = ingest.op("get_tensor", (
            ingest.literal(tuple(float(node) for node, _weight in rule)),))
        rule_weights = ingest.op("get_tensor", (
            ingest.literal(tuple(float(weight) for _node, weight in rule)),))
        # The quadrature's axis, declared as the Sum's index axis is.
        for axis_value, detail in ((rule_nodes, "quadrature nodes"),
                                   (rule_weights, "quadrature weights")):
            ingest.transform(axis_value, REDUCTION_INDEX_AXIS, detail,
                             declaration.sympy)
        nodes = _place_axis(ingest, rule_nodes, position, rank, declaration.sympy)
        weights = _place_axis(ingest, rule_weights, position, rank, declaration.sympy)
        node_symbol, weight_symbol = sympy.Dummy("node"), sympy.Dummy("weight")
        bindings[var] = ingest.bound(mid + half * node_symbol, {**bindings, node_symbol: nodes})
        weight_bindings[weight_symbol] = weights
        weighted = weighted * weight_symbol * half
    term = ingest.bound(weighted * declaration.fields["integrand"],
                        {**bindings, **weight_bindings})
    result = _reduce_axes(ingest, term, rank, "sum")
    # The transform edge: the authored Integral lowered as its declared
    # quadrature (``symbolic_transform``).
    ingest.transform(result, "integral_quadrature",
                     f"gauss_legendre_{len(rule)}x{rank}", declaration.sympy)
    return result


def lower_tensor_declaration(declaration, graph, ingest) -> int:
    """A declared AbstractTensor linear-algebra construct (``symbolic_linalg``).

    ``solve``: the system's entries are each ingested as ordinary law values
    (shape ``(batch,)``) and placed by their one-hot basis constants: each
    row as ``r_i = sum_j a_ij e_j`` of shape ``(batch, n)``, the matrix as
    ``A = sum_i e_i (x) r_i`` of shape ``(batch, n, n)``, and
    ``b = sum b_i e_i`` of shape ``(batch, n)`` -- constants, ``unsqueeze``,
    multiply and add,
    which the native law lane lowers (``AbstractTensor.stack`` over a tuple
    of law values left its result's dtype unsettled there) -- and handed to
    AbstractTensor's solver: one node per distinct system, since the
    declaration is memoized by its structure. ``solve_component``: entry ``i`` of that solution, selected by
    a one-hot contraction over its last axis (branch-free, as
    ``linalg.py`` selects its rows).
    """

    operation = declaration.fields.get("operation")
    if operation == "solve":
        matrix, rhs = declaration.fields["matrix"], declaration.fields["rhs"]
        n = int(rhs.rows)
        def placed(entries, basis_of, rank):
            terms, bindings = [], {}
            for position, entry in enumerate(entries):
                if entry == 0 and (terms or position < len(entries) - 1):
                    continue      # a zero entry places nothing (a sparse nodal matrix is mostly zeros);
                                  # an all-zero operand keeps its last entry, so it is still a tensor
                value = ingest.add_node(entry)
                for _ in range(rank):
                    value = ingest.op("unsqueeze", (value, ingest.literal(-1)))
                v, e = sympy.Dummy(f"entry{position}"), sympy.Dummy(f"basis{position}")
                bindings.update({v: value, e: basis_of(position)})
                terms.append(v * e)
            return ingest.bound(sympy.Add(*terms), bindings)

        # Every basis is built from FLAT one-hot vectors, the literal form
        # ``get_tensor`` already takes (the quadrature rule's node tuple).
        # Program: ``linear_solve`` 2x2.  Wrong record: the matrix basis
        # ``E_ij`` was one nested literal ``((1.0, 0.0), (0.0, 0.0))``; the
        # region freeze records a nested tuple as a tuple of row handles
        # (``int64``, no extent) while the descriptor read it as a (2, 2)
        # float64 payload, and the entry region refused "region value 16 has
        # no settled dtype".  ``E_ij = e_i.unsqueeze(-1) * e_j.unsqueeze(-2)``
        # is the same matrix from n flat vectors.
        hot = {}

        def one_hot(position):
            if position not in hot:
                hot[position] = ingest.op("get_tensor", (ingest.literal(
                    tuple(1.0 if each == position else 0.0 for each in range(n))),))
            return hot[position]

        # Program: the rack's 22-node power strip.  Wrong record: the matrix
        # was placed entry by entry, ``A = sum a_ij E_ij`` with
        # ``E_ij = e_i.unsqueeze(-1) * e_j.unsqueeze(-2)``: every nonzero
        # entry made two full (batch, n, n) values (its E_ij and its term) and
        # the chain one more per add -- 491 frame slots of 22x22 doubles, a
        # 1.87 MB frame, and the law row overflowed a 1 MB thread stack.
        # Rule: a row is an (batch, n) vector placed by the flat one-hots, and
        # the matrix places each nonempty row by its row one-hot,
        # ``e_i.unsqueeze(-1) * r_i.unsqueeze(-2)``.  The same matrix: every
        # position still receives its one entry plus exact zeros.
        rows = [tuple(matrix[i * n:(i + 1) * n]) for i in range(n)]
        occupied = [i for i in range(n) if any(entry != 0 for entry in rows[i])] or [n - 1]
        row_terms, row_bindings = [], {}
        for i in occupied:
            row_value = ingest.op("unsqueeze", (placed(rows[i], one_hot, 1), ingest.literal(-2)))
            row_place = ingest.op("unsqueeze", (one_hot(i), ingest.literal(-1)))
            r, h = sympy.Dummy(f"row{i}"), sympy.Dummy(f"place{i}")
            row_bindings.update({r: row_value, h: row_place})
            row_terms.append(h * r)
        matrix_value = ingest.bound(sympy.Add(*row_terms), row_bindings)
        rhs_value = placed(tuple(rhs), one_hot, 1)
        result = ingest.op("solve", (matrix_value, rhs_value))
        ingest.transform(result, "linear_solve", f"abstract_tensor_solve_{n}x{n}",
                         declaration.sympy)
        return result
    if operation == "solve_component":
        solve = declaration.fields["solve"]
        n, index = solve.size, declaration.fields["index"]
        solution = ingest.add_node(solve)
        hot = ingest.op("get_tensor", (ingest.literal(
            tuple(1.0 if each == index else 0.0 for each in range(n))),))
        x, h = sympy.Dummy("solution"), sympy.Dummy("hot")
        term = ingest.bound(x * h, {x: solution, h: hot})
        return ingest.op("sum", (term, ingest.literal(-1)))
    raise TypeError(
        f"{type(declaration.sympy).__name__}: the Tensor construct "
        f"{operation!r} has no lowering ({declaration!r})")


def _plug_reductions() -> None:
    from . import bitops

    bitops.plug(bitops.Sum, lower_sum_declaration)
    bitops.plug(bitops.Integral, lower_integral_declaration)
    bitops.plug(bitops.Tensor, lower_tensor_declaration)


_plug_reductions()


class _SympyIngestionProvenance:
    """The identity-book rows one SymPy ingestion posts (plan 60's ingestion
    roots, for the SymPy source language).

    The graph's ``ingestion_value_scope`` is minted here exactly as
    ``graph_express2.build_from_ast`` mints it for an AST build (a graph that
    already carries one keeps it: ingestion ids are unique across the graph).
    Each authored expression is one ``symbolic_ingested_expression`` row:
    DERIVED from the caller's equation cell when the caller has one (the
    ``symbolic_equation_output`` cell ``compile_sympy_equations`` posts), else
    a NOVEL(INGEST_SOURCE) root -- the expression IS the authored source, as
    a ``symbolic_equation`` row is.  Each distinct authored subexpression is a
    ``symbolic_subexpression`` row keyed by the argument path of its first
    occurrence, DERIVED from its parent's cell.

    ``node_cells`` answers, for one value being ingested, the exact cells its
    ``ingestion_value`` row derives from: the value's own occurrence cells
    when it is authored, else those of the innermost authored subexpression
    whose ingestion made it (``context``).  Membership is SymPy structural
    equality (the memo's own key), never a spelling.

    ``envelope`` is the construction ``Tuple`` ``ingest_sympy_expressions``
    wraps an expression set in: it is no authored construct, and the one
    node it makes derives from every expression's own
    ``symbolic_ingested_expression`` cell (``expression_cells``).
    """

    def __init__(
        self,
        graph: Any,
        expressions: Sequence[sympy.Basic],
        output_names: Sequence[str],
        sources: Sequence[Any] | None,
        *,
        envelope: sympy.Basic | None = None,
    ) -> None:
        from .concordance_declarations import (
            INGEST_SOURCE, INGESTION, SYMBOLIC_INGESTED_EXPRESSION,
            SYMBOLIC_SUBEXPRESSION, SymbolicExpressionFact,
            SymbolicSubexpressionFact,
        )
        from .identity_concordance import (
            Derived, Mode, Novel, current_identity_book,
        )

        if sources is not None and len(sources) != len(expressions):
            raise ValueError(
                "SymPy expression sources must match the expression count"
            )
        book = current_identity_book()
        self.book = book
        scope = graph.G.graph.get("ingestion_value_scope")
        if scope is None:
            scope = book.mint_scope("ingestion:sympy", INGESTION)
            graph.G.graph["ingestion_value_scope"] = scope
        self.scope = scope
        self.context: list[sympy.Basic] = []
        self.occurrences: dict[sympy.Basic, list[Any]] = {}
        self.envelope = envelope
        self.expression_cells: list[Any] = []
        base = book.page(SYMBOLIC_INGESTED_EXPRESSION).scope_row_count(scope)
        for offset, (expression, output) in enumerate(
            zip(expressions, output_names)
        ):
            index = base + offset
            expression_cell = book.post(
                SYMBOLIC_INGESTED_EXPRESSION, (scope, index),
                SymbolicExpressionFact(str(output)),
                stage=INGESTION,
                provenance=(
                    Derived((sources[offset],)) if sources is not None
                    else Novel(INGEST_SOURCE, ())
                ),
                mode=Mode.CONCORD,
            )
            self.expression_cells.append(expression_cell)
            seen: set[sympy.Basic] = set()
            pending = [(sympy.sympify(expression), (), expression_cell)]
            while pending:
                value, path, parent_cell = pending.pop()
                if value in seen:
                    continue
                seen.add(value)
                cell = book.post(
                    SYMBOLIC_SUBEXPRESSION, (scope, index, path),
                    SymbolicSubexpressionFact(type(value).__name__),
                    stage=INGESTION, provenance=Derived((parent_cell,)),
                    mode=Mode.CONCORD,
                )
                self.occurrences.setdefault(value, []).append(cell)
                arguments = tuple(getattr(value, "args", ()) or ())
                for position in range(len(arguments) - 1, -1, -1):
                    argument = arguments[position]
                    if isinstance(argument, sympy.Basic):
                        pending.append((argument, (*path, position), cell))

    def is_authored(self, value: sympy.Basic) -> bool:
        return value in self.occurrences

    def node_cells(self, value: sympy.Basic) -> tuple[Any, ...]:
        cells = self.occurrences.get(value)
        if cells is None and self.envelope is not None and value == self.envelope:
            cells = self.expression_cells
        if cells is None and self.context:
            cells = self.occurrences[self.context[-1]]
        return tuple(cells or ())

    def post_node(
        self,
        node_id: int,
        node_type: Any,
        operation: Any,
        label: Any,
        value: sympy.Basic,
        extra_cells: Sequence[Any] = (),
    ) -> Any:
        """Post node ``node_id``'s ``ingestion_value`` row (stage INGESTION,
        CONCORD), DERIVED from ``node_cells(value)`` plus ``extra_cells``;
        a node with neither is ``Unsourced(SYNTHESIZED_NO_SOURCE)``."""

        from .concordance_declarations import (
            INGESTION, INGESTION_VALUE, NodeFact,
        )
        from .identity_concordance import Derived, Mode

        cells = tuple(dict.fromkeys((*self.node_cells(value), *extra_cells)))
        return self.book.post(
            INGESTION_VALUE, (self.scope, int(node_id)),
            NodeFact(str(node_type), str(operation), str(label)),
            stage=INGESTION,
            provenance=Derived(cells), mode=Mode.CONCORD,
        )


def ingest_sympy_expression(
    graph: Any,
    expression: sympy.Basic,
    *,
    strict: bool = False,
    _provenance: _SympyIngestionProvenance | None = None,
) -> int:
    """Translate a SymPy tree back into canonical ProcessGraph operations.

    Translation is driven by :data:`SYMPY_PROCESS_GRAPH_TRANSLATIONS`.
    Undefined applied functions are explicit ``Call`` nodes whose ``callee``
    attribute retains the SymPy function name. Unknown non-function node
    classes are recorded in ``graph.G.graph['sympy_translation_fallbacks']``;
    ``strict=True`` rejects them instead of emitting an uninterpreted node.
    Common subexpressions retain sharing through a node memo.
    """

    expression = sympy.sympify(expression)
    # The book rows of this ingestion: the graph's ingestion scope, the
    # authored expression and subexpression cells every node derives from.
    # ``ingest_sympy_expressions`` hands its own (several authored
    # expressions under one construction envelope); a single expression is
    # its own authored source.
    provenance = (
        _provenance if _provenance is not None
        else _SympyIngestionProvenance(graph, (expression,), ("result",), None)
    )
    graph.domain_shape = (1,)
    graph.roots = []
    memo: dict[sympy.Basic, int] = {}
    text_of = _SharedText()
    fallbacks: list[str] = []
    from .process_graph_value_ids import next_process_value_id

    def make_node(
        value: sympy.Basic,
        rule: SympyProcessGraphRule,
        parent_ids: Sequence[int],
        roles: Sequence[str],
        attributes: Mapping[str, Any] | None = None,
        source_cells: Sequence[Any] = (),
    ) -> int:
        # The expression-set Tuple envelope is removed after ingestion.
        # Allocate through the monotonic graph watermark so a later graph
        # transformation cannot reuse that retired value identity.
        node_id = next_process_value_id(graph)
        attributes = dict(attributes or {})
        attributes.setdefault("source_type", type(value).__name__)
        attributes.setdefault("source_language", "sympy")
        node_type = rule.node_type or rule.operation
        operation = rule.operation
        parents = list(zip(parent_ids, roles))
        graph.G.add_node(
            node_id,
            type=node_type,
            op=operation,
            label=text_of.doprint(value),
            expr_obj=value,
            attributes=attributes,
            constant=attributes.get("value"),
            tensor={},
            bit_quanta=(
                {"quanta": 1}
                if operation in _LOGICAL_FUNCTIONS
                else {}
            ),
            parents=[],
            children=[],
        )
        graph.node_map[node_id] = value
        # The node's ``ingestion_value`` row, at birth (as ``ensure_node``
        # posts an AST node's): DERIVED from the authored subexpression it
        # ingests, else from the one whose ingestion made it.
        provenance.post_node(
            node_id, node_type, operation, graph.G.nodes[node_id]["label"],
            value, source_cells,
        )
        # Every operand edge is a row first (as ``build_from_ast`` writes
        # one): ``_set_operands`` is the one writer of ``parents``,
        # ``children`` and the networkx edge, and posts each position's
        # Append on ``identity_transition`` DERIVED(operand cell, consumer
        # cell) under this ingestion's scope.
        if parents:
            _set_operands(graph, node_id, parents, cause=INGEST_EDGE)
        if "value" in attributes and str(node_type).casefold() in {
            "const", "constant",
        }:
            # A SymPy literal enters the same literal page an authored one
            # does (``topological_reducer``): readers -- the cast's dtype
            # fold, ``law_value_axes`` -- read the row, never the payload.
            from ..common.tensors.topological_reducer import (
                _source_numeric_scope, node_identity_cell,
            )
            from .concordance_declarations import INGESTION, SOURCE_LITERAL_VALUE
            from .identity_concordance import Derived, Mode

            provenance.book.post(
                SOURCE_LITERAL_VALUE,
                (_source_numeric_scope(graph), int(node_id)),
                attributes["value"], stage=INGESTION,
                provenance=Derived((node_identity_cell(graph, node_id),)),
                mode=Mode.CONCORD,
            )
        return node_id

    _unbound = object()

    def bound(value: sympy.Basic, bindings: Mapping[sympy.Basic, int]) -> int:
        """Ingest ``value`` with some symbols standing for existing nodes.

        Memo entries made while a symbol is bound -- the bound symbol and
        every subexpression containing it -- are dropped afterwards, so the
        same index symbol in another reduction starts clean.
        """
        saved = {symbol: memo.pop(symbol, _unbound) for symbol in bindings}
        before = set(memo)
        memo.update(bindings)
        try:
            return add_node(value)
        finally:
            for key in set(memo) - before:
                if key in bindings or (
                    isinstance(key, sympy.Basic) and key.has(*bindings)
                ):
                    del memo[key]
            for symbol, previous in saved.items():
                if previous is _unbound:
                    memo.pop(symbol, None)
                else:
                    memo[symbol] = previous

    def tensor_operation(
        name: str, parent_ids: Sequence[int],
        roles: Sequence[str] | None = None,
    ) -> int:
        from .concordance_declarations import (
            DECLARED_TENSOR_OPERATION, INGESTION, INGESTION_VALUE,
        )
        from .identity_concordance import Derived, Mode

        node_id = make_node(
            sympy.Dummy(name), SympyProcessGraphRule(name), tuple(parent_ids),
            tuple(roles) if roles is not None
            else tuple(f"arg:{index}" for index in range(len(parent_ids))),
            {"tensor_operation": name},
        )
        # The declaration that this value's result is stated by ``name``'s
        # operator law (the stamp reads this row, not the attribute).
        provenance.book.post(
            DECLARED_TENSOR_OPERATION, (provenance.scope, int(node_id)),
            str(name), stage=INGESTION,
            provenance=Derived((provenance.book.latest_ref(
                INGESTION_VALUE, (provenance.scope, int(node_id)),
            ),)),
            mode=Mode.CONCORD,
        )
        return node_id

    def literal(value: Any) -> int:
        return make_node(
            sympy.Dummy("literal"),
            SympyProcessGraphRule("const", node_type="Constant"),
            (), (), {"value": value},
        )

    class _Ingest:
        pass

    ingest = _Ingest()
    ingest.add_node = lambda value: add_node(value)
    ingest.bound = bound
    ingest.op = tensor_operation
    ingest.literal = literal

    def post_transform(result_id: int, transform: str, detail: str,
                       authored: sympy.Basic, extra_cells: Sequence[Any] = ()) -> None:
        """Post the ``symbolic_transform`` row of a declared lowering:
        DERIVED from the authored construct's cells (``authored``, or the
        innermost authored subexpression being ingested), the
        declaration's cells and the result node's cell."""
        from .concordance_declarations import (
            INGESTION, INGESTION_VALUE, SYMBOLIC_TRANSFORM, SymbolicTransformFact,
        )
        from .identity_concordance import Derived, Mode

        book = provenance.book
        result_cell = book.latest_ref(INGESTION_VALUE, (provenance.scope, int(result_id)))
        cells = tuple(dict.fromkeys((
            *provenance.node_cells(authored), *extra_cells,
            *((result_cell,) if result_cell is not None else ()))))
        return book.post(
            SYMBOLIC_TRANSFORM, (provenance.scope, int(result_id)),
            SymbolicTransformFact(str(transform), str(detail)),
            stage=INGESTION, provenance=Derived(cells), mode=Mode.CONCORD,
        )

    ingest.transform = post_transform
    ingest.node_attributes = (
        lambda node_id: graph.G.nodes[int(node_id)].setdefault("attributes", {})
    )

    def lower_declared(value: sympy.Basic) -> int:
        from . import bitops

        declaration = bitops.declare(value)
        if declaration is None or not declaration.complete or declaration.lowering is None:
            raise TypeError(
                f"{type(value).__name__} has no complete declaration to lower "
                f"({declaration!r}): {value!r}")
        return declaration.lowering(declaration, graph, ingest)

    def add_node(value: sympy.Basic) -> int:
        # An authored subexpression is the source context of every node its
        # ingestion makes that is not itself authored (a pairwise fold link,
        # a respelling, a closed form, a declared lowering's literals).
        value = sympy.sympify(value)
        if value in memo:
            return memo[value]
        authored = provenance.is_authored(value)
        if authored:
            provenance.context.append(value)
        try:
            return ingest_value(value)
        finally:
            if authored:
                provenance.context.pop()

    def ingest_value(value: sympy.Basic) -> int:
        if value in memo:
            return memo[value]

        no_literal = object()

        if isinstance(value, (sympy.Symbol, sympy.IndexedBase)):
            rule = SYMPY_PROCESS_GRAPH_TRANSLATIONS[type(value)]
            node_id = make_node(
                value,
                rule,
                (),
                (),
                {
                    "binding_name": str(value),
                    "binding_kind": "symbol",
                },
            )
            memo[value] = node_id
            return node_id

        if isinstance(value, MatrixElement):
            # ``M[i, j]`` of a MatrixSymbol ``M`` of declared shape: an input
            # column, declared like a Symbol input, carrying where it sits in
            # the matrix.  Any other matrix parent, a symbolic index or a
            # symbolic shape has no column and is refused here.
            parent, *positions = value.args
            if not isinstance(parent, sympy.MatrixSymbol):
                raise TypeError(
                    "MatrixElement of a non-MatrixSymbol has no declared "
                    f"input column: {value!r}")
            if not all(getattr(item, "is_Integer", False)
                       for item in (*positions, *parent.shape)):
                raise TypeError(
                    "MatrixElement needs integer indices into a MatrixSymbol "
                    f"of integer shape: {value!r}")
            index = tuple(int(position) for position in positions)
            shape = tuple(int(extent) for extent in parent.shape)
            rule = SYMPY_PROCESS_GRAPH_TRANSLATIONS[MatrixElement]
            node_id = make_node(
                value,
                rule,
                (),
                (),
                {
                    "binding_name": matrix_component_name(parent.name, index),
                    "binding_kind": "symbol",
                    "matrix_symbol": str(parent.name),
                    "matrix_shape": shape,
                    "matrix_index": index,
                },
            )
            memo[value] = node_id
            return node_id

        function_name = getattr(getattr(value, "func", None), "__name__", "")
        # Classify numeric atoms by their SymPy domain before singleton-like
        # literals.  Python considers bool a subclass of int and symbolic
        # runtimes can normalize singleton identity tests; the mathematical
        # type is the durable distinction.  In particular ``One`` must remain
        # integer 1 while BooleanTrue remains a Boolean atom.
        if value == sympy.pi:
            # Pi remains a semantic operation until backend lowering.  This
            # lets a caller choose a native literal, a bounded construction,
            # or rejection without changing the authored SymPy expression.
            rule = SympyProcessGraphRule("Pi", node_type="Constant")
            node_id = make_node(
                value, rule, (), (), {"constant_identity": "pi"}
            )
            graph.G.nodes[node_id]["tensor"] = {
                "dtype": "float64", "shape": (),
            }
            memo[value] = node_id
            return node_id

        if value.is_Number:
            if value.is_Integer:
                literal: Any = int(value)
            elif isinstance(value, sympy.Float):
                literal = float(value)
            else:
                literal = value
        elif isinstance(value, sympy.NumberSymbol):
            # Exact named constants such as pi and E are symbolic atoms, not
            # calls or uninterpreted operators. Retain the exact SymPy value
            # as a canonical ProcessGraph constant.
            literal = value
        elif value is sympy.true or value is sympy.false:
            literal = bool(value)
        elif function_name == "Bytes":
            literal = bytes(int(item) for item in value.args)
        elif function_name == "String":
            literal = "".join(chr(int(item)) for item in value.args)
        elif function_name == "NoneValue" and not value.args:
            literal = None
        elif function_name == "EllipsisValue" and not value.args:
            literal = Ellipsis
        else:
            literal = no_literal
        if literal is not no_literal:
            rule = SympyProcessGraphRule("const", node_type="Constant")
            node_id = make_node(
                value, rule, (), (), {"value": literal}
            )
            memo[value] = node_id
            return node_id

        if isinstance(value, sympy.Derivative):
            # SymPy first.  sympy.diff is the exact closed-form derivative
            # whenever the interior is explicit SymPy, and its result ingests
            # through the ordinary add_node path like any other expression.
            derivative = sympy.diff(value.expr, *value.variables)
            # A derivative of an external (an applied undefined Function) is
            # the derivative external the host declared for it
            # (``compile_sympy_equations(external_derivatives=...)``); one
            # with none declared is refused by name -- graph reversal would
            # only meet an opaque call there.
            from .external_functions import (
                UndeclaredExternalDerivative, derivatives_of_externals,
                resolve_external_derivatives,
            )

            resolved: list[str] = []
            derivative = resolve_external_derivatives(
                derivative, graph.G.graph.get("external_derivatives") or {},
                resolved=resolved)
            undeclared = derivatives_of_externals(derivative)
            if undeclared:
                raise UndeclaredExternalDerivative(
                    f"Derivative of external(s) {list(undeclared)} has no declared "
                    f"derivative: {value!r}")
            if not derivative.has(sympy.Derivative):
                result_id = add_node(derivative)
                memo[value] = result_id
                if resolved:
                    # The derivative of each external became a call to its
                    # declared derivative external: the transform edge from
                    # the authored Derivative and the host's declaration
                    # (``external_derivative`` rows) to the result.
                    declared = graph.G.graph.get("external_derivative_cells") or {}
                    names = tuple(sorted(set(resolved)))
                    post_transform(
                        result_id, "resolve_external_derivative",
                        ",".join(names), value,
                        tuple(declared[name] for name in names if name in declared))
                return result_id
            # SymPy could not reduce the interior: it holds content SymPy
            # cannot see into (a function SymPy has no derivative for, a sum
            # whose bound depends on the variable), so diff hands back an
            # unevaluated Derivative.  Only then turn to the process graph:
            # ingest the interior as ordinary nodes and record one
            # ``graph_reverse`` socket per order of differentiation.  The
            # reverse itself cannot be taken here: the graph is not complete
            # and carries no tensor descriptors yet, and the reverse reads
            # them.  ``resolve_graph_reverse_sockets`` takes it once the
            # caller has annotated the graph (``compile_sympy_equations``,
            # ``MathProgram``), splicing the canonical graph reverse in.
            #
            # Program: ``Derivative(x*floor(x), x)``.  Wrong record: the
            # reverse ran during ingestion and refused "forward value 0
            # reaches the adjoint graph with no recorded tensor dtype"; had
            # it got further, the rule functions were redeclared with no
            # ``function_address`` source and a higher order differentiated
            # a placeholder Symbol, which is zero.  Rule: the socket waits for
            # the annotated graph, and each order is a socket over the last.
            current = add_node(value.expr)
            variables = tuple(value.variables)
            for order, variable in enumerate(variables, start=1):
                wrt_id = add_node(variable)
                current = make_node(
                    sympy.Derivative(value.expr, *variables[:order]),
                    SympyProcessGraphRule(
                        GRAPH_REVERSE_SOCKET, node_type="Derivative",
                    ),
                    (current, wrt_id), ("arg:0", "wrt"),
                    {"graph_reverse_order": int(order)},
                )
            memo[value] = current
            return current

        if isinstance(value, (LinearSolve, LinearSolveComponent)):
            # Declared AbstractTensor linear algebra (symbolic_linalg): never
            # a call, never expanded; lowered by ``lower_tensor_declaration``.
            result_id = lower_declared(value)
            memo[value] = result_id
            return result_id

        respelled = _exact_respelling(value)
        if respelled is not None:
            result_id = add_node(respelled)
            memo[value] = result_id
            return result_id

        if isinstance(value, (sympy.Sum, sympy.Product)):
            # SymPy first (a closed form, or a finite expansion); then the
            # exact identities, whose pieces are each offered to SymPy again;
            # what survives both is a numeric reduction over its Domain.
            try:
                reduced = value.doit()
            except (NotImplementedError, TypeError, ValueError, ArithmeticError,
                    sympy.PolynomialError):
                reduced = value
            if reduced != value:
                result_id = add_node(reduced)
            else:
                split = _split_reduction(value)
                result_id = add_node(split) if split != value else lower_declared(value)
            memo[value] = result_id
            return result_id

        if isinstance(value, sympy.Integral):
            # An unbounded limit whose symbol does not appear in the
            # integrand is a DOMAIN MEASURE (the catalogue's
            # Integral(f, A) = integral of f over surface/volume A), not an
            # antiderivative -- SymPy would silently return f*A, which is
            # only right for an integrand uniform over the domain.  Refuse it
            # before SymPy can guess.
            for limit in value.limits:
                if len(limit) == 1 and limit[0] not in value.function.free_symbols:
                    raise TypeError(
                        f"Integral over a bare domain {limit[0]} (a measure, not an "
                        "antiderivative variable) needs a declared Domain: "
                        f"{value!r}")
            # SymPy first: a closed-form antiderivative ingests like any
            # other expression.  SymPy may also RAISE instead of returning
            # the Integral unevaluated (piecewise/inequality reduction on
            # |.| integrands does); that is the same answer -- it could not
            # integrate it -- so it falls through to quadrature.
            try:
                integrated = value.doit()
            except (NotImplementedError, TypeError, ValueError, ArithmeticError,
                    sympy.PolynomialError):
                integrated = value
            if not integrated.has(sympy.Integral):
                result_id = add_node(integrated)
                memo[value] = result_id
                return result_id
            # SymPy could not integrate it.  An integral IS a sum over a
            # continuous domain (bitops.Integral subclasses bitops.Sum): the
            # declared Integral lowers as the Sum of the quadrature weights
            # times the integrand at the rule's nodes
            # (``lower_integral_declaration``).  A bare-domain or infinite
            # bound is refused there by name.
            result_id = lower_declared(value)
            memo[value] = result_id
            return result_id

        rule = _sympy_process_graph_rule(value)
        if rule is None:
            fallback_name = type(value).__name__
            if strict:
                raise TypeError(
                    "no SymPy to ProcessGraph translation rule for "
                    f"{fallback_name}: {value!r}"
                )
            fallbacks.append(fallback_name)
            rule = SympyProcessGraphRule(fallback_name)

        # SymPy's canonical representation of ``sqrt(x)`` is
        # ``Pow(x, Rational(1, 2))``.  That is not an optimization of a
        # general real power: it is the source operation's exact identity.
        # Preserve it before the generic Pow translation so precision
        # planning and every backend receive Sqrt rather than having to infer
        # the authored operation later from a floating exponent.
        if (
            isinstance(value, sympy.Pow)
            and value.exp == sympy.Rational(1, 2)
        ):
            rule = SympyProcessGraphRule("Sqrt", ("operand",))

        if isinstance(value, sympy.Piecewise):
            # Lower N arms into nested three-input Select nodes. The final
            # implicit value is NaN, matching SymPy Piecewise semantics when
            # no condition is true and no unconditional arm was supplied.
            selected_id: int | None = None
            for pair in reversed(value.args):
                arm, condition = pair.args
                arm_id = add_node(arm)
                if condition is sympy.true:
                    selected_id = arm_id
                    continue
                if selected_id is None:
                    selected_id = add_node(sympy.nan)
                condition_id = add_node(condition)
                selected_id = make_node(
                    value,
                    rule,
                    (condition_id, arm_id, selected_id),
                    rule.roles,
                    {"piecewise_arms": len(value.args)},
                )
            if selected_id is None:
                selected_id = add_node(sympy.nan)
            memo[value] = selected_id
            return selected_id

        arguments = (
            (value.base,)
            if rule.operation == "Sqrt" and isinstance(value, sympy.Pow)
            else tuple(value.args)
        )
        # SymPy represents associative arithmetic as variadic nodes, while
        # repository SSA and every scalar backend give Add/Mul/Min/Max an
        # exact binary arity.  Preserve the authored expression as a stable
        # left-associated ProcessGraph chain instead of asking each backend to
        # invent its own n-ary convention.  Each link's expression is the
        # flat partial result of its prefix (``f(a0, ..., ak)``), not the
        # previous link nested inside it: a nested record is as deep as the
        # chain is long, and SymPy's own recursion (``str``, ``is_number``)
        # overflows Python's stack on a long one (Program: a 22-node nodal
        # ``linear_solve`` whose matrix is placed as one 484-term Add).
        if rule.operation in {"Add", "Mul", "minimum", "maximum"} and len(arguments) > 2:
            left = add_node(arguments[0])
            for index, argument in enumerate(arguments[1:], start=1):
                right = add_node(argument)
                accumulated = value if index == len(arguments) - 1 else value.func(
                    *arguments[:index + 1], evaluate=False,
                )
                left = make_node(
                    accumulated,
                    rule,
                    (left, right),
                    ("arg:0", "arg:1"),
                )
            memo[value] = left
            return left
        parent_ids = tuple(add_node(argument) for argument in arguments)
        if isinstance(value, sympy.Indexed) or function_name == "getitem":
            roles = ("base", *("index" for _ in arguments[1:]))
        elif rule.roles:
            if len(rule.roles) != len(arguments):
                raise ValueError(
                    f"translation rule for {type(value).__name__} expects "
                    f"{len(rule.roles)} operands, got {len(arguments)}"
                )
            roles = rule.roles
        else:
            roles = tuple(f"arg:{index}" for index in range(len(arguments)))
        attributes: dict[str, Any] = {}
        if rule.operation == "Call":
            attributes["callee"] = function_name or type(value).__name__
            if isinstance(value, AppliedUndef):
                # Declared by what SymPy says the node is: a call to an
                # external the host supplies (``external_functions``).
                attributes["external_function"] = str(value.func.__name__)
                # This is the durable identity of the unresolved function
                # declaration.  Python object identity does not survive the
                # symbolic compilation cache; the declaration's canonical
                # structural representation does.  Graph-function sockets
                # consume this exact key rather than guessing from a name.
                attributes["external_function_identity"] = sympy.srepr(value.func)
                # The call's authored form: the key of its ``external_
                # callsite`` rows (``post_external_functions``), which the
                # lowered call's ``external_call_lowering`` row derives from.
                attributes["external_callsite"] = sympy.srepr(value)
        node_id = make_node(
            value,
            rule,
            parent_ids,
            roles,
            attributes,
        )
        memo[value] = node_id
        return node_id

    root = add_node(expression)
    graph.roots.append(root)
    graph.G.graph["function_outputs"] = ("result",)
    graph.G.graph["symbolic_source"] = "sympy"
    graph.G.graph["sympy_translation_table"] = (
        "SYMPY_PROCESS_GRAPH_TRANSLATIONS"
    )
    graph.G.graph["sympy_translation_fallbacks"] = tuple(fallbacks)
    return root


@compiled_region(
    "sympy-ingestion", "compiler.frontend.sympy_ingestion", kind="frontend-partition",
    consumes="one complete named SymPy expression set",
    produces="one canonical ProcessGraph",
    disposition="candidate-after-process-graph-lowering",
)
def ingest_sympy_expressions(
    graph: Any,
    expressions: Sequence[sympy.Basic],
    *,
    output_names: Sequence[str] | None = None,
    strict: bool = False,
    expression_sources: Sequence[Any] | None = None,
) -> tuple[int, ...]:
    """Ingest a named expression set as one shared canonical ProcessGraph.

    A temporary SymPy ``Tuple`` gives :func:`ingest_sympy_expression` one tree
    in which its existing memo can retain common subexpressions across every
    result.  The tuple is only a construction envelope: it is removed again,
    and its operands become the graph's actual deployment roots.  Thus no
    invented tuple operation reaches repository SSA or a backend.

    ``expression_sources`` (optional, one book ``Ref`` per expression): the
    cell each expression is the output of -- the law's equation, as
    ``compile_sympy_equations`` posts it.  Each expression's ingestion row
    is DERIVED from it; without it the expression is its own NOVEL root.
    The envelope is no authored construct: its one node derives from every
    expression's row.
    """

    authored = tuple(sympy.sympify(expression) for expression in expressions)
    if not authored:
        raise ValueError("SymPy expression set must contain at least one output")
    names = (
        tuple(str(name) for name in output_names)
        if output_names is not None
        else tuple(f"result_{index}" for index in range(len(authored)))
    )
    if len(names) != len(authored):
        raise ValueError("SymPy output names must match the expression count")
    if len(names) != len(set(names)):
        raise ValueError("SymPy output names must be unique")

    envelope = sympy.Tuple(*authored)
    tuple_root = ingest_sympy_expression(
        graph, envelope, strict=strict,
        _provenance=_SympyIngestionProvenance(
            graph, authored, names,
            None if expression_sources is None else tuple(expression_sources),
            envelope=envelope,
        ),
    )
    tuple_data = graph.G.nodes[tuple_root]
    if tuple_data.get("op") != "Tuple":
        raise RuntimeError("SymPy expression-set envelope did not lower to Tuple")
    roots = tuple(int(parent) for parent, _role in tuple_data.get("parents", ()))
    if len(roots) != len(authored):
        raise RuntimeError("SymPy expression-set envelope lost an output")

    # The envelope's operand positions retire through the one writer (which
    # drops the roots' ``children`` entries and the edges) before the node
    # goes.
    _set_operands(graph, tuple_root, [], cause=REMOVE_NODE)
    graph.G.remove_node(tuple_root)
    graph.node_map.pop(tuple_root, None)
    graph.roots = list(roots)
    graph.G.graph.update(
        function_outputs=names,
        deployment_outputs=roots,
        deployment_inputs=tuple(
            int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if data.get("op") in {"input", "Input", "Symbol"}
        ),
    )
    return roots


def process_graph_to_sympy_expressions(
    graph: Any,
    output_ids: Iterable[int] | None = None,
) -> tuple[sympy.Basic, ...]:
    """Render canonical ProcessGraph outputs as SymPy expressions."""

    output_ids = _selected_output_ids(graph, output_ids)

    cache: dict[int, sympy.Basic] = {}
    identity_names = {
        int(value_id): str(name)
        for name, value_ids in (
            graph.G.graph.get("identity_table") or {}
        ).items()
        for value_id in value_ids
    }
    indexed_bases = {
        int(parent_id)
        for _node_id, data in graph.G.nodes(data=True)
        if str(data.get("op") or data.get("type")) in {"Indexed", "indexed"}
        for parent_id, role in data.get("parents") or ()
        if str(role) == "base"
    }

    def emit(node_id: int) -> sympy.Basic:
        if node_id in cache:
            return cache[node_id]
        data = graph.G.nodes[node_id]
        operation = str(data.get("op") or data.get("type"))
        attributes = data.get("attributes") or {}
        parents_by_role: dict[str, list[tuple[int, sympy.Basic]]] = defaultdict(list)
        for parent_id, role in data.get("parents") or ():
            parents_by_role[str(role)].append(
                (int(parent_id), emit(int(parent_id)))
            )

        if operation in {"input", "Input", "Symbol"}:
            name = str(
                attributes.get("binding_name")
                or identity_names.get(node_id)
                or data.get("label")
                or f"value_{node_id}"
            )
            result = (
                sympy.IndexedBase(name)
                if node_id in indexed_bases
                else sympy.Symbol(name)
            )
        elif operation in {
            "const", "constant", "Constant", "Integer", "Float", "Rational"
        }:
            value = attributes.get("value", data.get("constant"))
            result = _sympy_literal(value)
        else:
            ordered = [
                value
                for values in parents_by_role.values()
                for _node, value in values
            ]
            if operation in {"Indexed", "indexed"}:
                base = parents_by_role.get("base", ())
                indices = parents_by_role.get("index", ())
                if len(base) != 1 or not indices:
                    raise ValueError(
                        f"Indexed node {node_id} lacks base/index roles"
                    )
                try:
                    result = sympy.Indexed(
                        base[0][1],
                        *(value for _node, value in indices),
                    )
                except TypeError:
                    # SymPy Indexed only accepts an addressable base such as
                    # Symbol/IndexedBase. ProcessGraph can index any computed
                    # tensor value, so retain that dependency as an explicit
                    # mathematical getitem until tensor-index semantics are
                    # scalarized by a later pass.
                    result = sympy.Function("getitem")(
                        base[0][1],
                        *(value for _node, value in indices),
                    )
            elif operation in {"select", "Select", "Phi", "phi", "mu"}:
                condition = (
                    parents_by_role.get("condition")
                    or parents_by_role.get("test")
                    or parents_by_role.get("selector")
                )
                if_true = (
                    parents_by_role.get("if_true")
                    or parents_by_role.get("body")
                )
                if_false = (
                    parents_by_role.get("if_false")
                    or parents_by_role.get("orelse")
                )
                if operation == "mu" and len(ordered) == 3 and not condition:
                    if_false = [(0, ordered[0])]
                    if_true = [(0, ordered[1])]
                    condition = [(0, ordered[2])]
                if not condition or not if_true or not if_false:
                    raise ValueError(
                        f"control merge node {node_id} lacks selector/arm roles"
                    )
                result = sympy.Piecewise(
                    (if_true[0][1], _sympy_condition(condition[0][1])),
                    (if_false[0][1], True),
                )
            elif operation in _IDENTITY_OPERATIONS and len(ordered) == 1:
                result = ordered[0]
            elif operation in _BINARY and len(ordered) >= 2:
                result = ordered[0]
                for value in ordered[1:]:
                    result = _BINARY[operation](result, value)
            elif operation in _CANONICAL_FUNCTIONS:
                result = _CANONICAL_FUNCTIONS[operation](*ordered)
            elif operation in _LOGICAL_FUNCTIONS:
                result = _LOGICAL_FUNCTIONS[operation](*ordered)
            elif operation == "Tuple":
                result = sympy.Tuple(*ordered)
            elif operation == "Call" and attributes.get("callee"):
                result = sympy.Function(str(attributes["callee"]))(*ordered)
            elif operation in {"Neg", "neg"} and len(ordered) == 1:
                result = -ordered[0]
            elif (
                operation in _BOOLEAN_NOT_OPERATIONS
                and len(ordered) == 1
                and int((data.get("bit_quanta") or {}).get("quanta", 0)) == 1
            ):
                result = boolean_polynomial(operation, ordered[0])
            elif (
                operation in _BOOLEAN_POLYNOMIAL_OPERATIONS
                and len(ordered) >= 2
                and int((data.get("bit_quanta") or {}).get("quanta", 0)) == 1
            ):
                result = boolean_polynomial(operation, *ordered)
            else:
                result = sympy.Function(operation)(*ordered)
        cache[node_id] = result
        return result

    return tuple(emit(int(node_id)) for node_id in output_ids)


def process_graph_to_sympy_relations(
    graph: Any,
    output_ids: Iterable[int] | None = None,
    *,
    live_only: bool = True,
) -> SymbolicProcessModel:
    """Encode a ProcessGraph as equations suitable for inverse solving.

    Unlike the expression projection, this form keeps an equation per graph
    node.  Branch merges use a polynomial mux and one-bit Turing primitives
    use their exact multilinear Boolean polynomials.  Wider BitOps graphs must
    first expose individual bit lanes; otherwise the operation is retained as
    an uninterpreted vector function and reported as such.
    """

    import networkx as nx

    selected_outputs = _selected_output_ids(graph, output_ids)
    if live_only:
        live_nodes = set(selected_outputs)
        pending = list(selected_outputs)
        while pending:
            child = pending.pop()
            semantic_parents = {
                *graph.G.predecessors(child),
                *(
                    int(parent)
                    for parent, _role in graph.G.nodes[child].get("parents") or ()
                    if parent in graph.G
                ),
            }
            for parent in semantic_parents - live_nodes:
                live_nodes.add(parent)
                pending.append(parent)
    else:
        live_nodes = set(map(int, graph.G.nodes))
    identity_names = {
        int(value_id): str(name)
        for name, value_ids in (
            graph.G.graph.get("identity_table") or {}
        ).items()
        for value_id in value_ids
    }
    indexed_bases = {
        int(parent_id)
        for node_id in live_nodes
        for parent_id, role in (
            graph.G.nodes[node_id].get("parents") or ()
        )
        if str(
            graph.G.nodes[node_id].get("op")
            or graph.G.nodes[node_id].get("type")
        ) in {"Indexed", "indexed"}
        and str(role) == "base"
    }
    expressions: dict[int, sympy.Basic] = {}
    inputs: dict[str, sympy.Basic] = {}
    equations: list[sympy.Basic] = []
    constraints: list[sympy.Basic] = []
    constrained: set[sympy.Basic] = set()
    uninterpreted: list[tuple[int, str]] = []
    node_specs: dict[int, SymbolicProcessNode] = {}

    def constrain_boolean(value: sympy.Basic) -> None:
        if value not in constrained:
            constraints.append(boolean_domain_constraint(value))
            constrained.add(value)

    for node_id in nx.topological_sort(graph.G):
        node_id = int(node_id)
        if node_id not in live_nodes:
            continue
        data = graph.G.nodes[node_id]
        operation = str(data.get("op") or data.get("type"))
        attributes = data.get("attributes") or {}
        accounting = data.get("bit_quanta") or {}
        if hasattr(accounting, "__dict__"):
            accounting = dict(accounting.__dict__)
        node_specs[node_id] = SymbolicProcessNode(
            operation=operation,
            node_type=str(data.get("type") or operation),
            label=str(data.get("label") or operation),
            attributes=copy.deepcopy(dict(attributes)),
            constant=copy.deepcopy(data.get("constant")),
            tensor=copy.deepcopy(dict(data.get("tensor") or {})),
            bit_quanta=copy.deepcopy(dict(accounting)),
            parents=tuple(
                (int(parent), str(role))
                for parent, role in data.get("parents") or ()
                if int(parent) in live_nodes
            ),
        )
        parents_by_role: dict[str, list[sympy.Basic]] = defaultdict(list)
        ordered: list[sympy.Basic] = []
        for parent_id, role in data.get("parents") or ():
            parent = expressions[int(parent_id)]
            parents_by_role[str(role)].append(parent)
            ordered.append(parent)

        if operation in {"input", "Input", "Symbol"}:
            provenance_metadata = getattr(
                data.get("expr_obj"), "metadata", {}
            ) or {}
            name = str(
                attributes.get("binding_name")
                or provenance_metadata.get("name")
                or identity_names.get(node_id)
                or data.get("label")
                or f"value_{node_id}"
            )
            value = inputs.setdefault(
                name,
                (
                    sympy.IndexedBase(name)
                    if node_id in indexed_bases
                    else sympy.Symbol(name)
                ),
            )
            expressions[node_id] = value
            continue

        value = sympy.Symbol(f"value_{node_id}")
        expressions[node_id] = value
        rhs: sympy.Basic
        if operation in {
            "const", "constant", "Constant", "Integer", "Float", "Rational"
        }:
            rhs = _sympy_literal(attributes.get("value", data.get("constant")))
        elif operation in {"Indexed", "indexed"}:
            base = parents_by_role.get("base") or ordered[:1]
            indices = parents_by_role.get("index") or ordered[1:]
            if len(base) != 1 or not indices:
                raise ValueError(
                    f"Indexed node {node_id} lacks base/index operands"
                )
            try:
                rhs = sympy.Indexed(base[0], *indices)
            except TypeError:
                rhs = sympy.Function("getitem")(base[0], *indices)
        elif operation in _IDENTITY_OPERATIONS and len(ordered) == 1:
            rhs = ordered[0]
        elif operation in {"select", "Select", "Phi", "phi", "mu"}:
            condition = (
                parents_by_role.get("condition")
                or parents_by_role.get("test")
                or parents_by_role.get("selector")
            )
            if_true = parents_by_role.get("if_true") or parents_by_role.get("body")
            if_false = parents_by_role.get("if_false") or parents_by_role.get("orelse")
            if operation == "mu" and len(ordered) == 3 and not condition:
                if_false = [ordered[0]]
                if_true = [ordered[1]]
                condition = [ordered[2]]
            if not condition or not if_true or not if_false:
                raise ValueError(
                    f"control merge node {node_id} lacks selector/arm roles"
                )
            constrain_boolean(condition[0])
            rhs = polynomial_select(condition[0], if_true[0], if_false[0])
        elif operation in _BOOLEAN_NOT_OPERATIONS and len(ordered) == 1:
            quanta = int((data.get("bit_quanta") or {}).get("quanta", 1))
            if quanta == 1:
                constrain_boolean(ordered[0])
                constrain_boolean(value)
                rhs = boolean_polynomial(operation, ordered[0])
            else:
                rhs = sympy.Function(operation)(*ordered)
                uninterpreted.append((node_id, operation))
        elif operation in _BOOLEAN_POLYNOMIAL_OPERATIONS and len(ordered) >= 2:
            quanta = int((data.get("bit_quanta") or {}).get("quanta", 1))
            if quanta == 1:
                for operand in ordered:
                    constrain_boolean(operand)
                constrain_boolean(value)
                rhs = boolean_polynomial(operation, *ordered)
            else:
                rhs = sympy.Function(operation)(*ordered)
                uninterpreted.append((node_id, operation))
        elif operation in _BINARY and len(ordered) >= 2:
            rhs = ordered[0]
            for operand in ordered[1:]:
                rhs = _BINARY[operation](rhs, operand)
            if operation in {
                "Equality", "equal", "eq", "Unequality", "not_equal", "ne",
                "StrictLessThan", "less", "lt", "LessThanOrEqual", "less_equal", "le",
                "StrictGreaterThan", "greater", "gt", "GreaterThanOrEqual", "greater_equal", "ge",
            }:
                rhs = sympy.Piecewise((1, rhs), (0, True))
                constrain_boolean(value)
        elif operation in {"Neg", "neg"} and len(ordered) == 1:
            rhs = -ordered[0]
        elif operation in _CANONICAL_FUNCTIONS:
            rhs = _CANONICAL_FUNCTIONS[operation](*ordered)
        elif operation in _LOGICAL_FUNCTIONS:
            polynomial_operation = {
                "LAnd": "and",
                "LOr": "or",
                "LNot": "not",
                "LXor": "xor",
            }[operation]
            for operand in ordered:
                constrain_boolean(operand)
            constrain_boolean(value)
            rhs = boolean_polynomial(polynomial_operation, *ordered)
        elif operation == "Tuple":
            rhs = sympy.Tuple(*ordered)
        elif operation == "Call" and attributes.get("callee"):
            rhs = sympy.Function(str(attributes["callee"]))(*ordered)
            uninterpreted.append((node_id, str(attributes["callee"])))
        else:
            rhs = sympy.Function(operation)(*ordered)
            uninterpreted.append((node_id, operation))
        equations.append(sympy.Eq(value, rhs))

    return SymbolicProcessModel(
        expressions=expressions,
        equations=tuple(equations),
        constraints=tuple(constraints),
        inputs=inputs,
        outputs=tuple(expressions[node_id] for node_id in selected_outputs),
        uninterpreted=tuple(uninterpreted),
        node_specs=node_specs,
        ordering_edges=tuple(
            (int(source), int(target))
            for source, target in graph.G.edges
            if int(source) in live_nodes and int(target) in live_nodes
        ),
    )


def aggressively_simplify_process_relations(
    model: SymbolicProcessModel,
    *,
    rounds: int = 1,
) -> tuple[sympy.Equality, ...]:
    """Simplify every program equation without collapsing program nodes.

    A compact output expression is useful for solving but cannot carry
    isolated effects. Per-node equations let SymPy transform every right-hand
    side while retaining one named result for every ProcessGraph operation.
    """

    reduced: list[sympy.Equality] = []
    for equation in model.equations:
        if not isinstance(equation, sympy.Equality):
            raise TypeError(f"expected a SymPy Equality, got {equation!r}")
        reduced.append(sympy.Eq(
            equation.lhs,
            aggressively_simplify_expression(equation.rhs, rounds=rounds),
            evaluate=False,
        ))
    return tuple(reduced)


def ingest_sympy_process_model(
    graph: Any,
    model: SymbolicProcessModel,
    *,
    equations: Sequence[sympy.Equality] | None = None,
) -> Mapping[int, int]:
    """Rebuild a complete ProcessGraph from its SymPy equation model.

    Every equation is ingested independently so identical effect expressions
    do not collapse through SymPy structural equality. Equation result symbols
    bind later equations to the rebuilt producer. Original non-data ordering
    edges and operation metadata accompany the algebra and are restored after
    translation. The returned mapping is ``original node id -> rebuilt id``.
    """

    import networkx as nx

    from ..transmogrifier.graph.graph_express2 import ProcessGraph

    if graph.G.number_of_nodes():
        raise ValueError("SymPy process-model ingestion requires an empty graph")
    selected_equations = tuple(model.equations if equations is None else equations)
    lhs_to_original = {
        expression: int(node_id)
        for node_id, expression in model.expressions.items()
    }
    graph.domain_shape = (1,)
    graph.roots = []
    graph.node_map = {}
    symbol_bindings: dict[sympy.Basic, int] = {}
    original_to_rebuilt: dict[int, int] = {}
    fallbacks: list[str] = []
    next_id = 0

    def append_node(
        *,
        expression: sympy.Basic,
        data: Mapping[str, Any],
        parents: Sequence[tuple[int, str]],
    ) -> int:
        nonlocal next_id
        node_id = next_id
        next_id += 1
        payload = copy.deepcopy(dict(data))
        payload["parents"] = []
        payload["children"] = []
        graph.G.add_node(node_id, **payload)
        graph.node_map[node_id] = expression
        if parents:
            _set_operands(graph, node_id, list(parents), cause=INGEST_EDGE)
        return node_id

    # Inputs have no equations, so materialize their carried specifications
    # before translating equation right-hand sides.
    for original_id, spec in model.node_specs.items():
        if spec.operation not in {"input", "Input", "Symbol"}:
            continue
        expression = model.expressions[original_id]
        node_id = append_node(
            expression=expression,
            data={
                "type": spec.node_type,
                "op": spec.operation,
                "label": spec.label,
                "expr_obj": expression,
                "attributes": copy.deepcopy(dict(spec.attributes)),
                "constant": copy.deepcopy(spec.constant),
                "tensor": copy.deepcopy(dict(spec.tensor)),
                "bit_quanta": copy.deepcopy(dict(spec.bit_quanta)),
            },
            parents=(),
        )
        symbol_bindings[expression] = node_id
        original_to_rebuilt[original_id] = node_id

    def merge_expression(expression: sympy.Basic) -> tuple[int, bool]:
        temporary = ProcessGraph(materialize_memory=False)
        ingest_sympy_expression(temporary, expression)
        fallbacks.extend(temporary.G.graph["sympy_translation_fallbacks"])
        local: dict[int, int] = {}
        created: set[int] = set()
        for temporary_id in nx.topological_sort(temporary.G):
            temporary_id = int(temporary_id)
            data = temporary.G.nodes[temporary_id]
            temporary_expression = temporary.node_map[temporary_id]
            if (
                data.get("op") in {"input", "Input", "Symbol"}
                and temporary_expression in symbol_bindings
            ):
                local[temporary_id] = symbol_bindings[temporary_expression]
                continue
            parents = tuple(
                (local[int(parent_id)], str(role))
                for parent_id, role in data.get("parents") or ()
            )
            node_id = append_node(
                expression=temporary_expression,
                data={
                    key: value
                    for key, value in data.items()
                    if key not in {"parents", "children"}
                },
                parents=parents,
            )
            local[temporary_id] = node_id
            created.add(node_id)
        root_id = local[int(temporary.roots[0])]
        return root_id, root_id in created

    for equation in selected_equations:
        if not isinstance(equation, sympy.Equality):
            raise TypeError(f"expected a SymPy Equality, got {equation!r}")
        original_id = lhs_to_original.get(equation.lhs)
        if original_id is None or original_id not in model.node_specs:
            raise KeyError(f"equation has no ProcessGraph node: {equation!r}")
        spec = model.node_specs[original_id]
        root_id, root_created = merge_expression(equation.rhs)
        if not root_created:
            bound_parents = tuple(
                (root_id, role)
                for _parent, role in spec.parents[:1]
            ) or ((root_id, "value"),)
            root_id = append_node(
                expression=equation.rhs,
                data={
                    "type": spec.node_type,
                    "op": spec.operation,
                    "label": spec.label,
                    "expr_obj": equation.rhs,
                    "attributes": copy.deepcopy(dict(spec.attributes)),
                    "constant": copy.deepcopy(spec.constant),
                    "tensor": copy.deepcopy(dict(spec.tensor)),
                    "bit_quanta": copy.deepcopy(dict(spec.bit_quanta)),
                },
                parents=bound_parents,
            )
        root_data = graph.G.nodes[root_id]
        function_name = getattr(
            getattr(equation.rhs, "func", None), "__name__", ""
        )
        if (
            function_name == spec.operation
            or root_data.get("op") == spec.operation
            or root_data.get("op") == "const"
        ):
            root_data.update(
                type=spec.node_type,
                op=spec.operation,
                label=spec.label,
                attributes=copy.deepcopy(dict(spec.attributes)),
                constant=copy.deepcopy(spec.constant),
            )
            if len(root_data.get("parents") or ()) == len(spec.parents):
                # roles respelled to the spec's: positions move, through
                # the one writer
                _set_operands(graph, root_id, [
                    (parent_id, role)
                    for (parent_id, _old_role), (_old_parent, role) in zip(
                        root_data["parents"], spec.parents
                    )
                ], cause=REPLACE_INPUTS)
        root_data["tensor"] = copy.deepcopy(dict(spec.tensor))
        root_data["bit_quanta"] = copy.deepcopy(dict(spec.bit_quanta))
        root_data.setdefault("attributes", {})[
            "symbolic_original_node_id"
        ] = original_id
        original_to_rebuilt[original_id] = root_id
        symbol_bindings[equation.lhs] = root_id

    for original_source, original_target in model.ordering_edges:
        source = original_to_rebuilt.get(original_source)
        target = original_to_rebuilt.get(original_target)
        if source is None or target is None or graph.G.has_edge(source, target):
            continue
        graph.G.add_edge(source, target, ordering_only=True)

    graph.roots = [symbol_bindings[output] for output in model.outputs]
    graph.G.graph.update(
        symbolic_source="sympy_process_model",
        sympy_translation_table="SYMPY_PROCESS_GRAPH_TRANSLATIONS",
        sympy_translation_fallbacks=tuple(fallbacks),
        symbolic_constraints=model.constraints,
        deployment_inputs=tuple(
            original_to_rebuilt[original_id]
            for original_id, spec in model.node_specs.items()
            if spec.operation in {"input", "Input", "Symbol"}
        ),
        deployment_outputs=tuple(graph.roots),
        function_outputs=tuple(
            f"result_{index}" for index in range(len(graph.roots))
        ),
    )
    return original_to_rebuilt


def symbolically_reduce_process_graph(
    graph: Any,
    *,
    aggressive: bool = False,
    aggressive_rounds: int = 2,
):
    """Round-trip one planner-filtered graph through SymPy simplification."""

    from ..transmogrifier.graph.graph_express2 import ProcessGraph

    original = process_graph_to_sympy_expressions(graph)
    reduced = tuple(
        (
            aggressively_simplify_expression(
                expression,
                rounds=aggressive_rounds,
            )
            if aggressive
            else sympy.simplify(expression)
        )
        for expression in original
    )
    if len(reduced) != 1:
        raise NotImplementedError(
            "symbolic ProcessGraph reconstruction currently requires one "
            f"deployment output, got {len(reduced)}"
        )
    rebuilt = ProcessGraph(materialize_memory=False)
    ingest_sympy_expression(rebuilt, reduced[0])

    source_by_name = {}
    source_name_by_id = {}
    identity_table = graph.G.graph.get("identity_table") or {}
    for name, value_ids in identity_table.items():
        for value_id in value_ids:
            if value_id in graph.G:
                source_by_name[str(name)] = graph.G.nodes[value_id]
                source_name_by_id[int(value_id)] = str(name)
    for _node_id, data in rebuilt.G.nodes(data=True):
        if data.get("type") != "Input":
            continue
        attributes = data.setdefault("attributes", {})
        name = str(attributes.get("binding_name"))
        if name.startswith("value_") and name[6:].isdigit():
            source_name = source_name_by_id.get(int(name[6:]))
            if source_name is not None:
                attributes["binding_name"] = source_name
                data["label"] = source_name
                name = source_name
        source = source_by_name.get(name)
        if source is not None:
            data["tensor"] = dict(source.get("tensor") or {})

    output_id = rebuilt.roots[0]
    store_id = max(int(node_id) for node_id in rebuilt.G) + 1
    rebuilt.G.add_node(
        store_id,
        type="Store",
        op="store",
        label="symbolic_result",
        expr_obj=None,
        attributes={"symbolically_reduced": True},
        constant=None,
        tensor=dict(rebuilt.G.nodes[output_id].get("tensor") or {}),
        parents=[],
        children=[],
    )
    _set_operands(rebuilt, store_id, [(output_id, "value")], cause=INGEST_EDGE)
    rebuilt.roots = [store_id]
    rebuilt.G.graph.update(
        source_kind="sympy_reduction",
        deployment_inputs=tuple(
            node_id
            for node_id, data in rebuilt.G.nodes(data=True)
            if data.get("type") == "Input"
        ),
        deployment_outputs=(output_id,),
        symbolic_original=tuple(map(str, original)),
        symbolic_reduced=tuple(map(str, reduced)),
    )
    return rebuilt, SymbolicReductionReport(
        source_nodes=graph.G.number_of_nodes(),
        rebuilt_nodes=rebuilt.G.number_of_nodes(),
        original=original,
        reduced=reduced,
    )


def process_graph_to_sympy_package(graph: Any):
    """Compatibility package matching the historical ``to_sympy`` API."""

    from ..transmogrifier.graph.graph_express2 import ExpressionTensor

    expressions = process_graph_to_sympy_expressions(graph)
    registry = list(expressions)
    try:
        import torch
    except Exception:
        torch = None
    if torch is None:
        import numpy as np

        data = np.arange(len(expressions), dtype=int).reshape(1, 1, -1)
    else:
        data = torch.arange(
            len(expressions), dtype=torch.long
        ).reshape(1, 1, -1)
    return registry, ExpressionTensor(
        data,
        contexts=[0],
        sequence_length=1,
        domain_shape=(len(expressions),),
        function_index=None,
    )


__all__ = [
    "SYMPY_PROCESS_GRAPH_TRANSLATIONS",
    "SympyProcessGraphRule",
    "SymbolicProcessNode",
    "SymbolicProcessModel",
    "ingest_sympy_expression",
    "ingest_sympy_expressions",
    "matrix_component_name",
    "process_graph_to_sympy_expressions",
    "process_graph_to_sympy_relations",
    "GRAPH_REVERSE_SOCKET",
    "resolve_graph_reverse_sockets",
    "ingest_sympy_process_model",
    "process_graph_to_sympy_package",
    "symbolically_reduce_process_graph",
    "SymbolicReductionReport",
    "SymbolicTransitionUnroll",
    "aggressively_simplify_expression",
    "aggressively_simplify_process_relations",
    "boolean_domain_constraint",
    "boolean_polynomial",
    "polynomial_select",
    "unsigned_bit_expression",
    "unroll_symbolic_transition",
]
