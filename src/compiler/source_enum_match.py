"""Callsite evidence for direct Enum patterns and closed keyword membership during source pursuit.

Only a newly discovered function with a closed set of direct calls can
specialize. A second, unresolved or disagreeing actual reopens the body
before the worklist closes. No Python equality or match guard is executed.
"""

import ast
import inspect
from enum import Enum

from .ast_control_normalization import _rebound_names
from .concordance_declarations import PURSUIT, SOURCE_ENUM_MATCH_ARM, SOURCE_KEYWORD_MEMBERSHIP_ARM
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


def _preserved_key(definition, guard, name, key, bindings):
    """Cite the operations that preserve this one key in a fresh **kwargs."""
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell
    from ..transmogrifier.graph.graph_express2 import post_source_span

    evidence = []
    rebound = _rebound_names(definition)
    for statement in definition.body:
        if statement is guard:
            return evidence
        nodes = tuple(ast.walk(statement))
        uses = [node for node in nodes if isinstance(node, ast.Name) and node.id == name]
        # A frame or locals escape could expose the private keyword dictionary.
        if any(isinstance(node, ast.Name) and any(
                bindings.get(node.id) is fn for fn in (locals, vars, exec, eval)
        ) for node in nodes):
            return None
        if not uses and name not in _rebound_names(statement):
            continue
        value = getattr(statement, "value", None)
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == name
                and isinstance(value, ast.Call) and not value.keywords
                and len(value.args) == 1 and isinstance(value.args[0], ast.Name)
                and value.args[0].id == name and isinstance(value.func, ast.Name)
                and value.func.id not in rebound and bindings.get(value.func.id) is dict):
            operation = dict
        else:
            if (len(uses) != 1 or name in _rebound_names(statement)
                    or not isinstance(statement, (ast.Assign, ast.Expr))):
                return None
            # This name has no alias. Its only use must be a dict method
            # on a distinct literal key. Keep the call and its arguments.
            method = next((node for node in nodes if isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Attribute)
                           and node.func.value is uses[0]), None)
            if (method is None or method.keywords or not 1 <= len(method.args) <= 2
                    or not isinstance(method.args[0], ast.Constant)
                    or type(method.args[0].value) is not str or method.args[0].value == key):
                return None
            operation = inspect.getattr_static(dict, method.func.attr, None)
            if operation is not dict.pop and operation is not dict.setdefault:
                return None
        evidence.extend((post_source_span(definition, statement, stage=PURSUIT),
                         _static_symbol_definition_cell(operation)))
    return None


def arm_demands(definition, callee_bindings, call, owner, bindings, target):
    """Only explicit calls can prove the complete set of keyword names."""
    from ..transmogrifier.graph.graph_express2 import (
        ingest_callable_signature_by_reference, post_source_span,
    )

    proofs = match_demands(definition, callee_bindings, call, owner, bindings)
    if (not isinstance(definition, ast.FunctionDef) or definition.args.kwarg is None
            or definition.decorator_list or owner is None or not inspect.isfunction(target)
            or not (isinstance(call.func, ast.Name) or getattr(call, "_tensor_code_reference", None))
            or any(isinstance(item, ast.Starred) for item in call.args)
            or any(kw.arg is None for kw in call.keywords)):
        return proofs
    formal = definition.args.kwarg
    names = {item.arg: item.value for item in call.keywords}
    if len(names) != len(call.keywords):
        return proofs
    for guard in definition.body:
        if not isinstance(guard, ast.If):
            continue
        test = guard.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], (ast.In, ast.NotIn))
                and isinstance(test.left, ast.Constant) and type(test.left.value) is str
                and isinstance(test.comparators[0], ast.Name)
                and test.comparators[0].id == formal.arg):
            continue
        key = test.left.value
        path = _preserved_key(definition, guard, formal.arg, key, callee_bindings)
        if path is None:
            continue
        signature = ingest_callable_signature_by_reference(target)
        if signature is None:
            continue
        try:
            actuals = inspect.signature(target).bind(*call.args, **names)
        except (TypeError, ValueError):
            continue
        keys = tuple(actuals.arguments.get(formal.arg, ()))
        present = key in keys
        take_body = present if isinstance(test.ops[0], ast.In) else not present
        original = post_source_span(definition, guard, stage=PURSUIT)
        demand = post_source_span(owner, call, stage=PURSUIT)
        cells = (original, demand, signature, post_source_span(definition, formal, stage=PURSUIT),
                 *(post_source_span(owner, kw, stage=PURSUIT) for kw in call.keywords), *path)
        if None in cells:
            continue
        proofs[guard] = current_identity_book().post(
            SOURCE_KEYWORD_MEMBERSHIP_ARM, (original, demand), (0 if take_body else 1, keys),
            stage=PURSUIT, mode=Mode.CONCORD, provenance=Derived(tuple(dict.fromkeys(cells))),
        )
    return proofs


def selection_key(ref):
    fact = current_identity_book().page(ref.page).cell(ref.row, ref.column)
    # Enum aliases may select the same arm. A keyword proof requires all
    # callers to agree on the complete pack of names, including their order.
    return fact if ref.page == SOURCE_KEYWORD_MEMBERSHIP_ARM else fact[:1]


def selected_statements(statement, proofs):
    selections = {selection_key(ref) for ref in proofs}
    if len(selections) != 1:
        raise ValueError("conflicting arm selections in a single pursued body")
    position = selections.pop()[0]
    if isinstance(statement, ast.If):
        return (statement.body, statement.orelse)[position]
    return statement.cases[position].body


def finish_matches(definition, decisions):
    """After the last caller, project the selected authored statements."""
    from ..transmogrifier.graph.graph_express2 import post_source_span

    for match, cells in decisions.items():
        selected = selected_statements(match, cells)
        before = tuple(post_source_span(definition, stmt, stage=PURSUIT)
                       for stmt in selected)
        index = definition.body.index(match)
        definition.body[index:index+1] = selected
        for stmt, origin in zip(selected, before):
            post_source_span(definition, stmt, stage=PURSUIT,
                             source_cells=(*cells, origin))
        if isinstance(match, ast.If):
            # A false guard without an else selects zero statements. The
            # definition revision is still derived from the caller proofs.
            post_source_span(definition, definition, stage=PURSUIT, source_cells=cells)
