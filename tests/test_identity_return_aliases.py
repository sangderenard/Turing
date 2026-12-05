"""Returned-formal aliases bind through the callee's ABI layout (issue 88d697e8).

``_identity_return_aliases`` folds a call result (or a tuple member of it)
to the caller actual a callee returns unchanged.  The receiver of a bound
method travels as the call's ``operand`` edge and the explicit arguments as
``arg:N`` / ``kw:NAME``, so a formal is never found by its index in
``function_parameters``.  A returned receiver is never folded: the call may
have mutated it, and the ``operand`` names the record before the call.
"""

from __future__ import annotations

import networkx as nx

from src.compiler.resident_sequence_materialization import _identity_return_aliases

CALL, RECEIVER, BIG, N, INDEX0, MEMBER0 = 11, 3, 7, 1, 30, 31


def _method(returned: str) -> nx.DiGraph:
    """``def keep(self, given, n): return <returned>, n * 3``."""
    child = nx.DiGraph()
    child.graph.update(
        function_parameters=("self", "given", "n"),
        positional_parameters=("self", "given", "n"),
        method_binding="instance",
        return_slot_values={0: (100, 200)},
        return_container_kinds={0: "tuple"},
    )
    child.add_node(100, type="Parameter", attributes={
        "binding_kind": "parameter", "binding_name": returned,
    })
    child.add_node(200, type="Mul", attributes={})
    return child


def _caller(edges) -> nx.DiGraph:
    """``a, b = box.keep(...)``: the call and its member ``call[0]``."""
    caller = nx.DiGraph()
    caller.add_node(CALL, type="Call", attributes={"callee_ref": "keep"},
                    parents=((10, "callee"), (RECEIVER, "operand"), *edges))
    caller.add_node(INDEX0, type="Constant", attributes={"value": 0})
    caller.add_node(MEMBER0, type="Subscript", attributes={},
                    parents=((CALL, "base"), (INDEX0, "index")))
    return caller


def _aliases(returned, edges):
    return _identity_return_aliases(
        _caller(edges), object(), {CALL: _method(returned)},
    )


def test_positional_formal_after_self_binds_its_own_actual():
    # box.keep(big, n): given is arg:0, not arg:{index of given} = arg:1.
    assert _aliases("given", ((BIG, "arg:0"), (N, "arg:1"))) == {MEMBER0: BIG}


def test_keyword_formal_binds_its_keyword_actual():
    # box.keep(n=n, given=big)
    assert _aliases("given", ((N, "kw:n"), (BIG, "kw:given"))) == {MEMBER0: BIG}


def test_returned_receiver_is_never_folded_to_the_operand():
    # return self, n * 3 -- with or without explicit arguments.
    assert _aliases("self", ((BIG, "arg:0"), (N, "arg:1"))) == {}
    assert _aliases("self", ()) == {}
