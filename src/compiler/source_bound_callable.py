"""Concord a captured source method with the receiver stored in its record."""

import ast
import collections.abc
import dataclasses
import inspect
import typing

from .concordance_declarations import (
    PURSUIT, SOURCE_BOUND_FIELD_METHOD, SOURCE_FIELD_IDENTITY, SOURCE_PURSUIT_ACTIVATION,
)
from .identity_concordance import ConcordanceRefusal, Derived, Mode, current_identity_book


def captured_methods(cls, calls, bindings):
    """A method used as a value is also a demand on the class surface."""
    for call in calls:
        scope = bindings.get(id(call), {})
        for arg in (*call.args, *(kw.value for kw in call.keywords)):
            if (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                    and scope.get(arg.value.id) is cls
                    and inspect.isfunction(inspect.getattr_static(cls, arg.attr, None))):
                yield arg.attr


def _receiver(call, owner, scope, decisions):
    """Prove a local bound directly once to construction of its exact class."""
    if (len(call.args) != 1 or call.keywords
            or not isinstance(call.args[0], ast.Attribute)
            or not isinstance(call.args[0].value, ast.Name)
            or not isinstance(owner, ast.FunctionDef)):
        return None
    actual = call.args[0]
    name = actual.value.id
    receiver = scope.get(name)
    if (type(receiver) is not type or receiver.__getattribute__ is not object.__getattribute__
            or receiver.__new__ is not object.__new__):
        return None
    method = inspect.getattr_static(receiver, actual.attr, None)
    if (not inspect.isfunction(method) or method is not vars(receiver).get(actual.attr)
            or method.__name__ != actual.attr):
        return None
    # The worklist is still open. Read the same arm receipts as lexical
    # call pursuit, leaving the authored match intact for later callers.
    from .source_enum_match import selected_position

    nodes = tuple(
        node for statement in owner.body
        for root in (statement.cases[selected_position(decisions[statement])].body
                     if statement in decisions else (statement,))
        for node in ast.walk(root)
    )
    stores = [n for n in nodes if isinstance(n, ast.Name)
              and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del))]
    if len(stores) != 1 or any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
            and n is not actual.value for n in nodes):
        return None
    for node in nodes:
        if (isinstance(node, ast.Assign) and node.targets == stores
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and scope.get(node.value.func.id) is receiver):
            return receiver, method, node
    return None


def project_bound_fields(module, calls, owners, bindings, definitions, *, enum_choices=None):
    """Store the bound receiver for a closed, never-reassigned Callable slot.

    Every construction must provide the same method identity. The data
    is still per instance. Nothing here authorizes a foreign callback.
    """
    from ..common.tensors.topological_reducer import _static_symbol_definition_cell
    from ..transmogrifier.graph.closure_values import _own_scope_nodes
    from ..transmogrifier.graph.python_special_cases import method_receiver_formal
    from .ast_control_normalization import _rebound_names
    from ..transmogrifier.graph.graph_express2 import (
        _resolve_ast_parent_reference, post_source_span,
    )

    book = current_identity_book()
    groups = {}
    demands = []
    active_calls = dict.fromkeys(calls)
    for call in active_calls:
        scope = bindings.get(id(call), {})
        if not isinstance(call.func, (ast.Name, ast.Attribute)):
            continue
        cls = _resolve_ast_parent_reference(call.func, scope)
        if (type(cls) is not type or not dataclasses.is_dataclass(cls)
                or cls.__bases__ != (object,) or len(dataclasses.fields(cls)) != 1):
            continue
        groups.setdefault(cls, []).append(call)
    for cls, constructions in groups.items():
        key = (cls.__module__, cls.__qualname__)
        record = definitions.get(key)
        if not isinstance(record, ast.ClassDef):
            continue
        field, = dataclasses.fields(cls)
        if (not field.init or field.kw_only or not cls.__dataclass_params__.init
                or cls.__getattribute__ is not object.__getattribute__
                or cls.__new__ is not object.__new__
                or any(isinstance(n, ast.FunctionDef) and n.name == "__init__" for n in record.body)
                or field.default is not dataclasses.MISSING
                or field.default_factory is not dataclasses.MISSING
                or hasattr(cls, "__post_init__")):
            continue
        declaration = next((n for n in record.body if isinstance(n, ast.AnnAssign)
                            and isinstance(n.target, ast.Name) and n.target.id == field.name), None)
        if declaration is None or not isinstance(declaration.annotation, ast.Subscript):
            continue
        namespace = inspect.getmodule(cls)
        if namespace is None:
            continue
        annotation = _resolve_ast_parent_reference(declaration.annotation.value, vars(namespace))
        if annotation is not typing.Callable and annotation is not collections.abc.Callable:
            continue
        captures = [
            _receiver(call, owner, bindings[id(call)], (enum_choices or {}).get(owner, {}))
            for call in constructions for owner in (owners.get(id(call)),)
        ]
        if any(item is None for item in captures):
            continue
        receiver, method, _ = captures[0]
        if any(r is not receiver or m is not method for r, m, _ in captures):
            continue
        target = definitions.get((method.__module__, method.__qualname__))
        if not isinstance(target, ast.FunctionDef):
            continue
        reads = []
        # A method pursued before its class can have its own held definition
        # until the final ownership pass. Use its exact registered identity.
        for fn in dict.fromkeys(fn for fn in vars(cls).values() if inspect.isfunction(fn)):
            if fn.__module__ != cls.__module__:
                continue
            member = definitions.get((fn.__module__, fn.__qualname__))
            formal = method_receiver_formal(member)
            if not formal or formal in _rebound_names(ast.Module(body=member.body, type_ignores=[])):
                continue
            for node in _own_scope_nodes(member):
                if (node in active_calls and isinstance(node.func, ast.Attribute)
                        and node.func.attr == field.name and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == formal):
                    reads.append((member, node))
        if not reads:
            continue
        uses = {node.func for _, node in reads}
        if any(isinstance(n, ast.Attribute) and (
                   (n.attr == field.name and n not in uses)
                   or (n.attr == method.__name__ and isinstance(n.ctx, (ast.Store, ast.Del))))
               for n in ast.walk(module)):
            continue
        if enum_choices is not None:
            demands.append((target, constructions[0]))
            continue
        activation = book.latest_ref(SOURCE_PURSUIT_ACTIVATION, (method.__module__, method.__qualname__))
        if activation is None:
            continue
        row = (".".join(key), field.name)
        causes = [post_source_span(record, declaration, stage=PURSUIT),
                  _static_symbol_definition_cell(receiver), _static_symbol_definition_cell(method),
                  activation]
        for call, (_, _, assignment) in zip(constructions, captures):
            owner = owners[id(call)]
            causes.extend(post_source_span(owner, n, stage=PURSUIT)
                          for n in (assignment, call, call.args[0]))
        causes.extend(post_source_span(owner, node, stage=PURSUIT) for owner, node in reads)
        if None in causes:
            continue
        existing = book.page(SOURCE_FIELD_IDENTITY).latest(row)
        if existing is not None and existing is not receiver:
            continue
        proof = book.post(SOURCE_BOUND_FIELD_METHOD, row, (causes[1], causes[2]),
                          stage=PURSUIT, provenance=Derived(tuple(dict.fromkeys(causes))),
                          mode=Mode.CONCORD)
        book.post(SOURCE_FIELD_IDENTITY, row, receiver, stage=PURSUIT,
                  provenance=Derived((proof,)), mode=Mode.CONCORD)
        for call in constructions:
            call.args[0] = call.args[0].value
            post_source_span(owners[id(call)], call, stage=PURSUIT, source_cells=(proof,))
        for owner, node in reads:
            node.func = ast.copy_location(
                ast.Attribute(value=node.func, attr=method.__name__, ctx=ast.Load()), node.func)
            post_source_span(owner, node, stage=PURSUIT, source_cells=(proof,))
    return demands


def bound_receiver_fields(definition, class_definitions):
    """Resolve storage from the capture proof without changing a declaration."""
    origin = getattr(definition, "_python_source_identity", None)
    if not origin:
        return
    book = current_identity_book()
    for item in definition.body:
        if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
            continue
        row = (".".join(origin), item.target.id)
        proof = book.page(SOURCE_BOUND_FIELD_METHOD).latest(row)
        if proof is None:
            continue
        receiver = book.page(SOURCE_FIELD_IDENTITY).latest(row)
        key = proof[0].row[:2]
        if not isinstance(receiver, type) or (receiver.__module__, receiver.__qualname__) != key:
            raise ConcordanceRefusal(f"bound field receiver disagrees with its capture: {row!r}")
        for name, candidate in class_definitions.items():
            if getattr(candidate, "_python_source_identity", None) == key:
                yield item.target.id, name
