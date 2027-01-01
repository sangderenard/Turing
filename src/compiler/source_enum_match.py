"""Callsite evidence for direct Enum value patterns during source pursuit.

Only a newly discovered function with a closed set of direct calls can
specialize. A second, unresolved or disagreeing actual reopens the body
before the worklist closes. No Python equality or match guard is executed.
"""

import ast
from enum import Enum

from .ast_control_normalization import _rebound_names
from .concordance_declarations import PURSUIT, SOURCE_ENUM_MATCH_ARM
from .identity_concordance import Derived, Mode, current_identity_book


def _member(expr, bindings, rebound):
    """Only an unshadowed class member with ordinary Enum equality."""
    if not (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id not in rebound):
        return None
    cls = bindings.get(expr.value.id)
    if not (isinstance(cls, type) and issubclass(cls, Enum)
            and cls.__eq__ is object.__eq__):
        return None
    return cls.__members__.get(expr.attr)


def _arm(match, member, bindings, rebound):
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell

    cells = []
    for position, case in enumerate(match.cases):
        if case.guard is not None:
            return None
        pattern = case.pattern
        if isinstance(pattern, ast.MatchAs) and pattern.name is pattern.pattern is None:
            return position, cells
        alternatives = pattern.patterns if isinstance(pattern, ast.MatchOr) else [pattern]
        for alternative in alternatives:
            if not isinstance(alternative, ast.MatchValue):
                return None
            expected = _member(alternative.value, bindings, rebound)
            if type(expected) is not type(member):
                return None
            cells.append(_static_symbol_definition_cell(expected))
            if expected is member:
                return position, cells
    return None


def match_demands(definition, callee_bindings, call, owner, bindings):
    """Return exact match -> callsite proof, empty for every unproved arm."""
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell
    from ..transmogrifier.graph.graph_express2 import post_source_span

    if (not isinstance(definition, ast.FunctionDef) or definition.decorator_list
            or owner is None or not isinstance(call.func, ast.Name)
            or any(isinstance(item, ast.Starred) for item in call.args)
            or any(item.arg is None for item in call.keywords)):
        return {}
    matches = [stmt for stmt in definition.body if isinstance(stmt, ast.Match)
               and isinstance(stmt.subject, ast.Name)]
    if not matches:
        return {}
    positional = [*definition.args.posonlyargs, *definition.args.args]
    args = {formal.arg: value for formal, value in zip(positional, call.args)}
    for kw in call.keywords:
        if kw.arg in args:
            return {}
        args[kw.arg] = kw.value
    params = {p.arg: p for p in (*positional, *definition.args.kwonlyargs)}
    rebound = _rebound_names(ast.Module(body=definition.body, type_ignores=[]))
    owner_rebound = _rebound_names(owner)
    book = current_identity_book()
    proofs = {}
    for match in matches:
        name = match.subject.id
        if name not in params or name not in args or name in rebound:
            continue
        actual = args[name]
        member = _member(actual, bindings, owner_rebound)
        if member is None:
            continue
        selected = _arm(match, member, callee_bindings, rebound | params.keys())
        if selected is None:
            continue
        position, compared = selected
        original = post_source_span(definition, match, stage=PURSUIT)
        demand = post_source_span(owner, call, stage=PURSUIT)
        argument = post_source_span(owner, actual, stage=PURSUIT)
        formal = post_source_span(definition, params[name], stage=PURSUIT)
        symbol = _static_symbol_definition_cell(member)
        cells = (original, demand, argument, formal, symbol, *compared)
        if None in cells:
            continue
        cell = book.post(
            SOURCE_ENUM_MATCH_ARM, (original, demand), (position, symbol),
            stage=PURSUIT, mode=Mode.CONCORD,
            provenance=Derived(tuple(dict.fromkeys(cells))),
        )
        proofs[match] = cell
    return proofs


def selected_position(proofs):
    book = current_identity_book()
    page = book.page(SOURCE_ENUM_MATCH_ARM)
    positions = {page.cell(ref.row, ref.column)[0] for ref in proofs}
    if len(positions) != 1:
        raise ValueError("conflicting enum choices in a single pursued body")
    return positions.pop()


def finish_matches(definition, decisions):
    """After the last caller, project the selected authored statements."""
    from ..transmogrifier.graph.graph_express2 import post_source_span

    for match, cells in decisions.items():
        selected = match.cases[selected_position(cells)]
        before = tuple(post_source_span(definition, stmt, stage=PURSUIT)
                       for stmt in selected.body)
        index = definition.body.index(match)
        definition.body[index:index+1] = selected.body
        for stmt, origin in zip(selected.body, before):
            post_source_span(definition, stmt, stage=PURSUIT,
                             source_cells=(*cells, origin))
