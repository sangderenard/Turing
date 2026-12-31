"""Name an unproved constructor receiver/effect bridge at its exact Call."""

import ast
from functools import cache

from .concordance_declarations import (
    CANONICAL_RELABEL, CLASS_DECLARATION, CLASS_FIELD_DECLARATION, CLASS_METHOD_DECLARATION,
    FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS, REDUCTION, SOURCE_ACTIVITY_CALL,
    SOURCE_CALL_OBJECT_ALIAS, SOURCE_CONSTRUCTOR_FIELD_EFFECT_DEMAND,
    SOURCE_FUNCTION_EXIT_FIELD_STATE, SOURCE_NUMERIC_SPECIALIZATION_PAGE,
    SOURCE_VALUE_CLASS,
)
from .control_activity import binding
from .identity_concordance import Derived, Mode, current_identity_book
from ..transmogrifier.function_table import function_address_identity


def source_constructor_declaration(book, class_cell):
    """Read the class declaration that proved a source construction."""
    if class_cell is None or class_cell.page != SOURCE_VALUE_CLASS:
        return None
    fact = book.page(SOURCE_VALUE_CLASS).cell(class_cell.row, class_cell.column)
    if (
        not isinstance(fact, tuple)
        or len(fact) != 3
        or fact[2] != 'source class construction'
    ):
        return None
    declarations = set()
    pending = [class_cell]
    seen = set()
    while pending:
        cell = pending.pop()
        if cell in seen:
            continue
        seen.add(cell)
        incoming = tuple(book.edges_into(cell))
        inherited_scopes = {
            source.row[0] for source, _stage in incoming
            if source.page == SOURCE_NUMERIC_SPECIALIZATION_PAGE
            and book.page(source.page).cell(source.row, source.column)[0] == cell.row[0]
        }
        for source, stage in incoming:
            if source.page == CLASS_DECLARATION:
                declarations.add(source)
            elif source.page == SOURCE_VALUE_CLASS and (
                stage == CANONICAL_RELABEL or (
                    source.row[0] in inherited_scopes
                    and book.page(source.page).cell(source.row, source.column) == fact
                )
            ):
                pending.append(source)
    return next(iter(declarations)) if len(declarations) == 1 else None


def deferred_scalar_attribute_layouts(definition, class_row, dataclass_decorators,
                                      existing_fields, receiver_writes, *, book):
    """Prove backing storage for ordinary dataclass attributes written later."""
    from ..transmogrifier.graph.graph_express2 import authored_attribute_store, post_source_span
    from ..transmogrifier.graph.python_special_cases import method_receiver_formal

    if (class_row is None or definition.bases or definition.keywords
            or getattr(definition, "_turing_declaration_fragment", False)
            or len(definition.decorator_list) != 1):
        return {}
    decorator, = definition.decorator_list
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if not isinstance(target, ast.Name) or target.id not in dataclass_decorators:
        return {}
    if isinstance(decorator, ast.Call) and (decorator.args or any(
        option.arg not in {"init", "repr", "eq", "order", "unsafe_hash", "match_args", "kw_only"}
        or not isinstance(option.value, ast.Constant) or type(option.value.value) is not bool
        for option in decorator.keywords
    )):
        return {}
    methods = [member for member in definition.body if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))]
    overrides = {
        "__new__", "__getattr__", "__getattribute__", "__setattr__", "__delattr__",
        "__slots__", "__dict__",
    }
    if {method.name for method in methods} & overrides:
        return {}
    declarations = book.page(CLASS_FIELD_DECLARATION)
    eligible_writes = {
        (decl, span): (layout, evidence)
        for (decl, span), (layout, evidence) in receiver_writes.items()
        if decl.row[:2] == class_row and decl.row[2] not in existing_fields
        and layout.get("storage") == "scalar" and layout.get("python_type") in {
            "builtins.bool", "builtins.int", "builtins.float",
        }
    }
    if not eligible_writes:
        return {}
    candidates = {decl.row[2] for decl, _ in eligible_writes}
    for member in definition.body:
        if isinstance(member, ast.Assign):
            targets = member.targets
        elif isinstance(member, ast.AnnAssign):
            targets = (member.target,)
        elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            candidates.discard(member.name)
            continue
        elif isinstance(member, (ast.Pass, ast.Expr)):
            if isinstance(member, ast.Expr) and not isinstance(member.value, ast.Constant):
                return {}
            continue
        else:
            return {}
        for item in targets:
            if not isinstance(item, ast.Name) or item.id in overrides:
                return {}
            candidates.discard(item.id)

    writes = {name: [] for name in candidates}
    unknown = set()
    for method in methods:
        receiver = method_receiver_formal(method)
        if receiver is None:
            continue
        for member in ast.walk(method):
            if not (isinstance(member, ast.Attribute) and isinstance(member.value, ast.Name) and member.value.id == receiver
                    and member.attr in candidates):
                continue
            if not isinstance(member.ctx, ast.Store):
                unknown.add(member.attr)
                continue
            field = book.latest_ref(CLASS_FIELD_DECLARATION, (*class_row, member.attr))
            span = authored_attribute_store(book, member, method) or post_source_span(method, member)
            proof = eligible_writes.get((field, span))
            if field is None or declarations.cell(field.row, field.column).storage != "instance" or proof is None:
                unknown.add(member.attr)
                continue
            writes[member.attr].append(proof)

    class_proof = (post_source_span(definition, decorator), book.latest_ref(CLASS_DECLARATION, class_row))
    if any(cell is None for cell in class_proof):
        return {}
    result = {}
    for name, evidence in writes.items():
        if name in unknown or not evidence or any(layout != evidence[0][0] for layout, _ in evidence):
            continue
        # Construction reserves the native slots while the attribute is
        # absent. A source assignment publishes its scalar and sets presence.
        result[name] = ({**evidence[0][0], "optional": True, "default": None,
                         "mutable": True, "instance_attribute_presence": True},
                        tuple(dict.fromkeys((*class_proof, *(cell for _, cells in evidence for cell in cells)))))
    return result


def candidate_constructor_field_demands(function_table, *, book):
    """Yield exact missing constructor bridges, without a field transfer."""
    from ..common.tensors.topological_reducer import node_identity_cell

    entries = tuple(entry for entry in function_table
                    if getattr(entry, 'graph', None) is not None)
    by_scope = {
        tuple(entry.graph.G.graph.get('authored_function_identity') or ()): entry
        for entry in entries
    }
    for caller_entry in entries:
        caller = caller_entry.graph
        scope = tuple(caller.G.graph.get('authored_function_identity') or ())
        if len(scope) != 2:
            continue
        for call_id, data in caller.G.nodes(data=True):
            call_id = int(call_id)
            if not isinstance(data.get('expr_obj'), ast.Call):
                continue
            class_cell = book.latest_ref(SOURCE_VALUE_CLASS, (scope, call_id))
            if class_cell is None:
                continue
            class_decl = source_constructor_declaration(book, class_cell)
            if class_decl is None:
                continue
            class_name = book.page(CLASS_DECLARATION).cell(
                class_decl.row, class_decl.column).class_name
            method = book.latest_ref(CLASS_METHOD_DECLARATION,
                                     (*class_decl.row, '__init__'))
            if method is None:
                continue
            method_fact = book.page(CLASS_METHOD_DECLARATION).cell(
                method.row, method.column)
            init_scope = (method.row[0], method_fact.graph_identity)
            init_entry = by_scope.get(init_scope)
            if (init_entry is None or not method_fact.parameters
                    or method_fact.parameters[0] != 'self'):
                continue
            address = book.latest_ref(
                FUNCTION_ADDRESS, (function_address_identity(init_entry),))
            if (address is None or book.page(FUNCTION_ADDRESS).cell(
                    address.row, address.column,
            ) != int(init_entry.reference.address)):
                continue
            call_cell = node_identity_cell(caller, call_id, book=book)
            operand = book.latest_ref(PROCESS_GRAPH_OPERANDS, (
                caller.G.graph.get('operand_position_scope'), call_id,
            ))
            if operand is None:
                continue
            operand_fact = book.page(PROCESS_GRAPH_OPERANDS).cell(
                operand.row, operand.column)
            if len(operand_fact) != 1 or operand_fact[0][1] != 'callee':
                continue
            callee_cell = operand_fact[0][0]
            if (call_cell is None or callee_cell.row[0] != call_cell.row[0]
                    or not isinstance(data.get('expr_obj').func, ast.Name)
                    or data['expr_obj'].func.id != class_name):
                continue
            try:
                points, call_binding = binding(
                    caller, call_id, book=book, scope=scope)
            except (KeyError, ValueError):
                continue
            if points is None or call_binding is None:
                continue
            activity_call = book.latest_ref(
                SOURCE_ACTIVITY_CALL, (scope, points[0].row[1]))
            if (activity_call is None or book.page(SOURCE_ACTIVITY_CALL).cell(
                    activity_call.row, activity_call.column) != (0, ())):
                continue
            # The bridge is the alias at ``__init__``'s exact ``self`` Input
            # (candidate_constructor_receiver_aliases), not formal 0.  A class
            # Call now has SOURCE_FUNCTION_REACHABILITY to its ``__init__``
            # (the reducer's call loop, constructor_initializer) whether or
            # not that alias is proven, so reachability no longer answers it.
            self_id, _self_cell, _self_binding = _initializer_self_binding(
                init_entry, book=book)
            for exit_row in book.page(SOURCE_FUNCTION_EXIT_FIELD_STATE).rows():
                if exit_row[0] != init_scope or exit_row[1] != 0:
                    continue
                field_exit = book.latest_ref(SOURCE_FUNCTION_EXIT_FIELD_STATE,
                                             exit_row)
                if self_id is not None and book.latest_ref(
                        SOURCE_CALL_OBJECT_ALIAS,
                        (scope, call_id, init_scope, int(self_id))) is not None:
                    continue
                row = (scope, call_id, init_scope, exit_row[2])
                causes = (call_cell, class_cell, class_decl, method, address,
                          field_exit, operand, callee_cell, call_binding,
                          points[0], points[1], activity_call)
                yield row, ('constructor_receiver_effect_unproved', *causes), causes


def _initializer_self_binding(init_entry, *, book):
    """``__init__``'s authored ``self`` Input and its exact NAME_BINDING cell."""
    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import NAME_BINDING

    graph = init_entry.graph
    formals = tuple(
        int(node_id) for node_id, data in graph.G.nodes(data=True)
        if data.get('type') == 'Input'
        and (data.get('attributes') or {}).get('binding_name') == 'self'
    )
    if len(formals) != 1:
        return None, None, None
    formal_cell = node_identity_cell(graph, formals[0], book=book)
    if formal_cell is None:
        return None, None, None
    names = book.page(NAME_BINDING)
    bindings = tuple(
        book.latest_ref(NAME_BINDING, row)
        for row in names.scope_rows(formal_cell.row[0])
        if row[1] == 'self'
        and (fact := names.latest(row)) is not None
        and fact.authored and int(fact.value_id) == formals[0]
    )
    if len(bindings) != 1:
        return None, None, None
    return formals[0], formal_cell, bindings[0]


def constructor_initializer(caller, scope, call_id, by_scope, *, book):
    """The ``__init__`` a source class Call runs, and the cells that prove it.

    A Call whose SOURCE_VALUE_CLASS is a ``source class construction`` of
    class C, whose only callee operand is C's Name, where C declares
    ``__init__`` with a ``self`` receiver and no ``__new__``, runs that
    ``__init__`` (FunctionTable entry by its authored identity, at its
    published FUNCTION_ADDRESS).  Returns ``(entry, init_scope, (call_cell,
    class_cell, class_declaration, method_declaration, address, operand,
    callee_cell))`` or None.
    """
    from ..common.tensors.topological_reducer import node_identity_cell

    data = caller.G.nodes[int(call_id)]
    expression = data.get('expr_obj')
    if not isinstance(expression, ast.Call) or len(scope) != 2:
        return None
    class_cell = book.latest_ref(SOURCE_VALUE_CLASS, (scope, int(call_id)))
    if class_cell is None:
        return None
    class_decl = source_constructor_declaration(book, class_cell)
    if class_decl is None:
        return None
    class_name = book.page(CLASS_DECLARATION).cell(
        class_decl.row, class_decl.column).class_name
    method = book.latest_ref(CLASS_METHOD_DECLARATION,
                             (*class_decl.row, '__init__'))
    if method is None or book.latest_ref(
        CLASS_METHOD_DECLARATION, (*class_decl.row, '__new__'),
    ) is not None:
        return None
    method_fact = book.page(CLASS_METHOD_DECLARATION).cell(
        method.row, method.column)
    init_scope = (method.row[0], method_fact.graph_identity)
    init_entry = by_scope.get(init_scope)
    if (init_entry is None or not method_fact.parameters
            or method_fact.parameters[0] != 'self'):
        return None
    address = book.latest_ref(
        FUNCTION_ADDRESS, (function_address_identity(init_entry),))
    if (address is None or book.page(FUNCTION_ADDRESS).cell(
            address.row, address.column,
    ) != int(init_entry.reference.address)):
        return None
    call_cell = node_identity_cell(caller, int(call_id), book=book)
    operand = book.latest_ref(PROCESS_GRAPH_OPERANDS, (
        caller.G.graph.get('operand_position_scope'), int(call_id),
    ))
    if call_cell is None or operand is None:
        return None
    callees = tuple(
        cell for cell, role in book.page(PROCESS_GRAPH_OPERANDS).cell(
            operand.row, operand.column)
        if role == 'callee'
    )
    if (len(callees) != 1 or callees[0].row[0] != call_cell.row[0]
            or not isinstance(expression.func, ast.Name)
            or expression.func.id != class_name
            or call_cell.row[-1] != int(call_id)):
        return None
    return init_entry, init_scope, (
        call_cell, class_cell, class_decl, method, address, operand, callees[0])


def candidate_constructor_receiver_aliases(function_table, *, book):
    """Yield the proved constructed-object alias of each source class Call.

    Program: ``wrapper = CompositeGeometry("tetrahedron", "float64", "cpu")``
    then ``wrapper.configure_geometry(...)`` -> ``self.define_offsets(...)``,
    which reads ``dtype=self.precision``.  ``precision`` is written once, in
    ``__init__`` on its ``self``; the reducer's call aliases bind an operand
    to a formal, and the class Call has no operand for ``self``, so no record
    joined ``__init__``'s ``self`` to the constructed value and the
    single-write transfer stopped at ``__init__`` (define_offsets region
    value 80 had no settled dtype).  Rule: a Call whose value class is a
    ``source class construction`` of class C, whose only callee operand is
    C's Name, where C declares ``__init__`` (and no ``__new__``) with a
    ``self`` receiver whose memory contract is the caller's record alias,
    posts SOURCE_CALL_OBJECT_ALIAS (caller, Call, __init__, self) with the
    Call's own value as the actual: the object ``__init__`` receives as
    ``self`` IS the value the Call produces.  This is the bridge
    SOURCE_CONSTRUCTOR_FIELD_EFFECT_DEMAND names.
    """
    from .concordance_declarations import SOURCE_PARAMETER_MEMORY_CONTRACT
    from ..transmogrifier.function_table import (
        ParameterAccess, ParameterContract, ParameterScope, ParameterStorage,
        ParameterTransfer,
    )

    entries = tuple(entry for entry in function_table
                    if getattr(entry, 'graph', None) is not None)
    by_scope = {
        tuple(entry.graph.G.graph.get('authored_function_identity') or ()): entry
        for entry in entries
    }
    for caller_entry in entries:
        caller = caller_entry.graph
        scope = tuple(caller.G.graph.get('authored_function_identity') or ())
        if len(scope) != 2:
            continue
        for call_id, data in caller.G.nodes(data=True):
            call_id = int(call_id)
            constructed = constructor_initializer(
                caller, scope, call_id, by_scope, book=book)
            if constructed is None:
                continue
            init_entry, init_scope, cells = constructed
            call_cell, class_cell, class_decl, method, address, operand, callee = cells
            self_id, self_cell, self_binding = _initializer_self_binding(
                init_entry, book=book)
            if self_binding is None:
                continue
            memory = book.latest_ref(SOURCE_PARAMETER_MEMORY_CONTRACT,
                                     (init_scope, 'self'))
            memory_fact = (None if memory is None else
                           book.page(SOURCE_PARAMETER_MEMORY_CONTRACT).cell(
                               memory.row, memory.column))
            contract = (memory_fact[0] if isinstance(memory_fact, tuple)
                        and len(memory_fact) == 1 else None)
            memory_sources = (set() if memory is None else
                              {source for source, _stage in book.edges_into(memory)})
            if not (isinstance(contract, ParameterContract)
                    and contract.name == 'self'
                    and contract.transfer is ParameterTransfer.ALIAS
                    and contract.access is ParameterAccess.INOUT
                    and contract.storage is ParameterStorage.RECORD
                    and contract.scope is ParameterScope.CALLER
                    and {method, class_decl, self_binding} <= memory_sources):
                continue
            row = (scope, call_id, init_scope, int(self_id))
            fact = (call_cell, self_binding, memory, class_cell, class_decl)
            causes = (call_cell, self_cell, self_binding, memory, class_cell,
                      class_decl, method, address, operand, callee)
            yield row, fact, causes


def post_constructor_receiver_aliases(function_table, *, book=None):
    """Publish each proved constructed-object alias."""
    from .concordance_declarations import SOURCE_CALL_OBJECT_ALIAS

    book = current_identity_book() if book is None else book
    for row, fact, causes in tuple(candidate_constructor_receiver_aliases(
            function_table, book=book)):
        book.post(SOURCE_CALL_OBJECT_ALIAS, row, fact,
                  stage=REDUCTION, provenance=Derived(causes),
                  mode=Mode.CONCORD)


def post_constructor_field_demands(function_table, *, book=None):
    """Publish only the missing bridge; no constructor effect is assumed."""
    book = current_identity_book() if book is None else book
    for row, fact, causes in candidate_constructor_field_demands(
            function_table, book=book):
        book.post(SOURCE_CONSTRUCTOR_FIELD_EFFECT_DEMAND, row, fact,
                  stage=REDUCTION, provenance=Derived(causes),
                  mode=Mode.CONCORD)


def authored_constructor_helper_layouts(initializer, methods, class_row, field_layout, *, book):
    """Summarize definite field layout effects of exact same-receiver calls.

    This is used during source schema ingestion, when the caller may take an
    existing record and the initializer has no runtime FunctionTable entry.
    A helper's writes use the same declaration/layout rule as the initializer
    and retain the exact method and call spans through each enclosing call.
    """
    from ..transmogrifier.graph.graph_express2 import authored_attribute_store, post_source_span
    from ..transmogrifier.graph.python_special_cases import method_receiver_formal

    if (initializer is None or not class_row
            or methods.keys() & {"__getattr__", "__getattribute__", "__setattr__"}):
        return {}
    methods = {
        name: method for name, method in methods.items()
        if isinstance(method, ast.FunctionDef) and not method.decorator_list
        and method_receiver_formal(method) is not None
        and book.latest_ref(CLASS_FIELD_DECLARATION, (*class_row, name)) is None
    }

    def receiver_attribute(value, receiver):
        return (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id == receiver)

    @cache
    def field_effects(method, visited):
        if method in visited:
            return {}
        receiver = method_receiver_formal(method)
        if any(isinstance(node, ast.Name) and node.id == receiver
               and isinstance(node.ctx, (ast.Store, ast.Del)) for node in ast.walk(method)):
            return {}

        def called(value):
            if (not isinstance(value, ast.Call)
                    or not receiver_attribute(value.func, receiver)):
                return {}
            callee = methods.get(value.func.attr)
            if callee is None or callee in visited or callee is method:
                return {}
            declaration = book.latest_ref(CLASS_METHOD_DECLARATION, (*class_row, callee.name))
            call = post_source_span(method, value)
            if declaration is None or call is None:
                return {}
            return {
                field: (layout, tuple(dict.fromkeys((*cells, declaration, call)))) if layout is not None else (None, ())
                for field, (layout, cells) in field_effects(callee, visited | {method}).items()
            }

        def block(statements, incoming):
            fields = dict(incoming)
            for statement in statements:
                if isinstance(statement, ast.If):
                    left, right = block(statement.body, fields), block(statement.orelse, fields)
                    condition = post_source_span(method, statement)
                    fields = {
                        name: (a[0], tuple(dict.fromkeys((*a[1], *b[1], condition))))
                        if a is not None and b is not None and a[0] is not None and a[0] == b[0]
                        else (None, ())
                        for name in sorted(left.keys() | right.keys())
                        for a, b in ((left.get(name), right.get(name)),)
                    }
                elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                    fields.update(called(statement.value))
                    targets = (statement.targets if isinstance(statement, ast.Assign)
                               else (statement.target,) if isinstance(statement, ast.AnnAssign) else ())
                    for target in targets:
                        if not receiver_attribute(target, receiver) or statement.value is None:
                            continue
                        source = authored_attribute_store(book, target, method) or post_source_span(method, target)
                        declaration = book.latest_ref(
                            CLASS_FIELD_DECLARATION, (*class_row, target.attr),
                        )
                        layout, cells = field_layout(statement.value, method, declaration, source)
                        fields[target.attr] = ((layout, (*cells, source))
                                               if layout is not None and source is not None else (None, ()))
                else:
                    # An effect in an unsupported block cannot be used to
                    # prove a field's shape. Keep unrelated fields available.
                    for value in ast.walk(statement):
                        if receiver_attribute(value, receiver) and isinstance(value.ctx, (ast.Store, ast.Del)):
                            fields[value.attr] = (None, ())
                        elif isinstance(value, ast.Call):
                            for field in called(value):
                                fields[field] = (None, ())
            return fields

        # A return before the end may skip a write. Leave that method to
        # the reducer's ordinary exit/control evidence instead.
        body = method.body[:-1] if method.body and isinstance(method.body[-1], ast.Return) else method.body
        if any(isinstance(value, ast.Return) for statement in body for value in ast.walk(statement)):
            return {}
        return block(body, {})

    fields = field_effects(initializer, frozenset())
    return {
        name: (layout, tuple(cell for cell in cells if cell is not None))
        for name, (layout, cells) in fields.items()
        if layout is not None and any(cell is not None and cell.page == CLASS_METHOD_DECLARATION for cell in cells)
    }
