import sympy
import networkx as nx
import numpy as np
import ast
import builtins
import copy
import dis
import hashlib
from fnmatch import fnmatchcase
import importlib
import inspect
import math
import os
import pickle
import textwrap
import types
import array
from typing import Any
from sympy import Sum, IndexedBase, Idx, symbols, Function
from ...compiler.bitops import BitTensorMemoryGraph
from colorama import Fore, Style, init
from ..solver_types import Operation, NodeSet, Node, READWRITE, DomainNode, Edge
from ..operator_defs import default_funcs, operator_signatures, role_schemas
from ..ilpscheduler import ILPScheduler
from ..function_table import ExternalFunctionTable, FunctionTable
from .node_special_cases import (
    annotate_types,
    inline_context_managers,
    expand_ellipsis_subscripts,
    fold_constant_getattr,
    hoist_walrus_assignments,
    interpret_special_case,
    dissolve_spans,
    tensor_operation_name,
)
from .python_special_cases import (
    extraction_receipt,
    interpret_python_special_case,
    is_python_static_literal,
    lower_python_shell_file_contexts,
    lower_python_threading,
    method_receiver_formal,
    python_dispatch_entry_expressions,
)
from .python_identity_programs import resolve_python_identity
from .closure_values import lower_returned_closures, lower_static_callable_rows
from ...common.tensors.operator_catalog import (
    include_ast_parent_outside_abstract_tensor,
)
import colorsys
import random
import sys
import time
import tokenize
from src.compiled_regions import compiled_region
import threading
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class ProcessGraphSnapshot:
    """Immutable-by-convention topology copy taken at one graph revision."""

    revision: int
    graph: Any


class ProcessGraphAccessor:
    """Lock-aware read access for live compiler/visualization observers."""

    def __init__(self, owner: "ProcessGraph"):
        self._owner = owner

    def snapshot(self) -> ProcessGraphSnapshot:
        owner = self._owner
        with owner._graph_condition:
            copied = owner.G.copy(as_view=False)
            for node_id, level in owner.levels.items():
                if node_id in copied:
                    copied.nodes[node_id].setdefault("level", level)
            return ProcessGraphSnapshot(owner._graph_revision, copied)

    def wait_for_change(
        self,
        after_revision: int,
        timeout: float | None = None,
    ) -> ProcessGraphSnapshot:
        owner = self._owner
        with owner._graph_condition:
            owner._graph_condition.wait_for(
                lambda: owner._graph_revision > after_revision,
                timeout=timeout,
            )
        return self.snapshot()

    def subscribe(self, callback, *, replay: bool = True):
        """Receive an exact snapshot after each serialized graph mutation."""

        owner = self._owner
        with owner._graph_condition:
            owner._graph_subscribers.append(callback)
        if replay:
            callback(self.snapshot())

        def unsubscribe():
            with owner._graph_condition:
                if callback in owner._graph_subscribers:
                    owner._graph_subscribers.remove(callback)

        return unsubscribe


class _RandomFloatQueue(deque):
    """
    Drop-in stand-in for any queue class used elsewhere in ProcessGraph.
    • .get()   → random float   (so a consumer can keep pulling values)
    • .put(_)  → absorbed       (writer calls succeed but are ignored)
    • __call__ → random float   (if the code treats the consumer as a func)
    """
    __slots__ = ()                      # no per-instance dict → cheap
    def get(self):
        return random.random()
    def put(self, _):
        # silently accept anything; we’re a sink
        pass
    __call__ = get                      # allow direct call pattern

# initialise one global instance once; re-use it everywhere
_DUMMY_QUEUE = _RandomFloatQueue()
SIMD_DEFAULT_CONCURRENCY = 4  # default concurrency for SIMD operations
from collections.abc import Callable


def _source_definition_identity(definition):
    """``(module, qualname)`` of one definition (plan 60, sections 1.1/1.2).

    A definition discovered by pursuit carries its live identity in
    ``_python_source_identity``.  Otherwise the identity the owner visitor
    stamped (``_turing_source_module`` / ``_turing_source_qualname``) is
    the answer: the program's own filename and the lexical scope tuple.
    """

    identity = getattr(definition, "_python_source_identity", None)
    if isinstance(identity, tuple) and len(identity) == 2:
        return str(identity[0]), str(identity[1])
    module_name = getattr(definition, "_turing_source_module", None)
    qualname = getattr(definition, "_turing_source_qualname", None)
    if module_name is None or qualname is None:
        return None
    return str(module_name), str(qualname)


def _source_module_identity(tree: ast.AST, filename=None) -> str:
    """Return the exact module scope for one submitted source tree.

    An explicit authored filename wins.  An already-scoped tree keeps its
    producer's identity.  A bare in-memory tree is addressed by its syntax;
    ``<string>`` is only a parser sentinel and is never a shared identity.
    Kept here so pre-ingestion declaration consumers and ``build_from_ast``
    stamp the same scope instead of either reconstructing it later.
    """

    source_module_identity = (
        str(filename)
        if filename is not None and str(filename) != "<string>"
        else getattr(tree, "_turing_source_module", None)
    )
    if source_module_identity == "<string>":
        source_module_identity = None
    if source_module_identity is None:
        source_module_identity = (
            "<string:"
            + hashlib.sha256(
                ast.dump(
                    tree, annotate_fields=True, include_attributes=False,
                ).encode("utf-8")
            ).hexdigest()
            + ">"
        )
    return str(source_module_identity)


def _property_accessor_name(definition):
    """The descriptor attribute a property setter or deleter is reached by.

    Program: ``EngineCycleSim.stalled``, ``@property def stalled(self) ->
    bool`` and ``@stalled.setter def stalled(self, value: bool) -> None``.
    Wrong record: Python gives both functions the qualified name
    ``EngineCycleSim.stalled``; the compiler took that as their one
    identity, and the getter's and setter's annotation and formal-order rows
    disagreed under it.  Rule: the getter is the property's identity; the
    setter is ``<property>.fset`` and the deleter ``<property>.fdel``, the
    names Python itself reaches them by.  Returns ``"fset"``, ``"fdel"`` or
    ``None``.
    """

    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    for decorator in definition.decorator_list:
        if (
            isinstance(decorator, ast.Attribute)
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == definition.name
            and decorator.attr in ("setter", "deleter")
        ):
            return "fset" if decorator.attr == "setter" else "fdel"
    return None


def _class_member_source_target(owner, definition):
    descriptor = inspect.getattr_static(owner, definition.name, None)
    if type(descriptor) is property:
        if _property_accessor_name(definition) is not None:
            return None
        getter = descriptor.fget
        if (
            inspect.isfunction(getter)
            and getter.__qualname__ == f"{owner.__qualname__}.{definition.name}"
        ):
            return getter
        return None
    target = getattr(owner, definition.name, None)
    return target.__func__ if inspect.ismethod(target) else target


def _annotate_visual_source_owners(tree: ast.AST, *, module_name=None):
    """Attach lexical provenance used by observers, diagnostics and the book.

    The AST remains the compiler authority.  These annotations let optional
    evolution observers attribute a later graph expansion to the source class
    or function that owned the node without reconstructing lexical scope from
    lossy graph edges.

    Every node is also stamped with its ``source_span`` row
    ``(module, qualname, path)`` (plan 60, section 1): the module the owning
    definition lives in, that definition's qualified name and the AST field
    path from the definition to the node, ``()`` for the definition itself.
    Positions are never part of the row.  Returns the owner index
    ``{(module, qualname): definition}`` for the definitions visited (the
    module itself under ``(module, "")``); it is an in-process index only.
    """

    if module_name is None:
        module_name = getattr(tree, "_turing_source_module", None)
    if module_name is None:
        module_name = "<string>"
    owners = {}
    # Generated source (``build_from_ast(source_cells=...)``): each node is
    # stamped with the declaration cell of the top-level definition it lies
    # in -- re-stamped here so nodes a rewrite made since are covered too.
    cells_by_name = getattr(tree, "_turing_source_cells_by_name", None)

    class OwnerVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []
            self.classes: list[str] = []
            self.module_name = str(module_name)
            self.qualname = ""
            self.path: list = []
            self.static_closure = None

        def _stamp(self, node):
            node._turing_source_scope = tuple(self.scope)
            node._turing_source_class = (
                self.classes[-1] if self.classes else None
            )
            node._turing_source_span_row = (
                self.module_name, self.qualname, tuple(self.path),
            )
            # Always written: CPython shares operator / context singletons
            # (``ast.Is()``, ``ast.Load()``) across every parsed tree, so a
            # stamp left by another tree's build would otherwise be read here
            # (edges lane C: an ``Is`` in ``_energy_time_limit`` derived from
            # ``bw_clamp``).
            conversion = (getattr(node, "_turing_ingestion_conversion_cell", None)
                          or (getattr(node, '_turing_resource_conversion', None)
                              if isinstance(node, (ast.expr, ast.stmt)) else None))
            conversion = conversion or getattr(node, "_turing_property_read_cell", None)
            conversion = conversion or getattr(node, "_turing_callable_row_cell", None)
            if conversion is not None:
                node._turing_source_cells = (conversion,)
            elif self.static_closure is not None:
                node._turing_source_cells = (self.static_closure,)
            elif isinstance(node, (ast.expr, ast.stmt)) and getattr(node, "_turing_source_definition", None) is not None:
                # A language reader can retain a finer authored declaration
                # than its generated function root. This is source provenance,
                # not an exception/resource conversion or activity replacement.
                declaration = node._turing_source_definition
                if not isinstance(declaration, SourceDefinition):
                    raise TypeError("Per-node source declaration must be book-independent")
                node._turing_source_cells = (declaration,)
            elif cells_by_name:
                cell = cells_by_name.get(self.qualname.split(".")[0])
                node._turing_source_cells = (
                    (cell,) if cell is not None
                    else tuple(dict.fromkeys(cells_by_name.values()))
                )
            else:
                node._turing_source_cells = ()

        def visit(self, node):
            if isinstance(node, ast.AST):
                self._stamp(node)
            return super().visit(node)

        def generic_visit(self, node):
            for field_name, value in ast.iter_fields(node):
                if isinstance(value, list):
                    for index, item in enumerate(value):
                        if isinstance(item, ast.AST):
                            self.path.append((field_name, index))
                            self.visit(item)
                            self.path.pop()
                elif isinstance(value, ast.AST):
                    self.path.append((field_name, -1))
                    self.visit(value)
                    self.path.pop()

        def _enter_definition(self, node):
            identity = _source_definition_identity(node)
            if identity is None:
                identity = (
                    self.module_name,
                    f"{self.qualname}.{node.name}" if self.qualname
                    else str(node.name),
                )
                accessor = _property_accessor_name(node)
                if accessor is not None:
                    identity = (identity[0], f"{identity[1]}.{accessor}")
            node._turing_source_module, node._turing_source_qualname = identity
            node._turing_source_span_row = (*identity, ())
            closure = getattr(node, "_turing_static_closure_cell", None) or self.static_closure
            if closure is not None:
                node._turing_source_cells = (closure,)
            elif cells_by_name:
                cell = cells_by_name.get(str(identity[1]).split(".")[0])
                if cell is not None:
                    node._turing_source_cells = (cell,)
            else:
                node._turing_source_cells = ()
            owners[identity] = node
            saved = (self.module_name, self.qualname, self.path, self.static_closure)
            self.module_name, self.qualname = identity
            self.path = []
            self.static_closure = closure
            return saved

        def _leave_definition(self, saved):
            self.module_name, self.qualname, self.path, self.static_closure = saved

        def visit_Module(self, node):
            owners[(self.module_name, "")] = node
            node._turing_source_module = self.module_name
            node._turing_source_qualname = ""
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef):
            node._turing_source_scope = tuple((*self.scope, node.name))
            node._turing_source_class = node.name
            saved = self._enter_definition(node)
            self.scope.append(node.name)
            self.classes.append(node.name)
            self.generic_visit(node)
            self.classes.pop()
            self.scope.pop()
            self._leave_definition(saved)

        def _visit_function(self, node):
            node._turing_source_scope = tuple((*self.scope, node.name))
            node._turing_source_class = (
                self.classes[-1] if self.classes else None
            )
            saved = self._enter_definition(node)
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
            self._leave_definition(saved)

        visit_FunctionDef = _visit_function
        visit_AsyncFunctionDef = _visit_function

    OwnerVisitor().visit(tree)
    return owners


@dataclass(frozen=True)
class _ASTReferenceAlternatives:
    """Compile-time-only alternatives for conservative source lookup."""

    values: tuple


def _same_ast_reference(left, right):
    if left is right:
        return True
    left_callable = left.__func__ if inspect.ismethod(left) else left
    right_callable = right.__func__ if inspect.ismethod(right) else right
    if left_callable is right_callable:
        return True
    if isinstance(left, _ASTReferenceAlternatives) and isinstance(
        right,
        _ASTReferenceAlternatives,
    ):
        return len(left.values) == len(right.values) and all(
            _same_ast_reference(left_value, right_value)
            for left_value, right_value in zip(left.values, right.values)
        )
    if isinstance(left, (str, bytes, int, float, bool, type(None))):
        return type(left) is type(right) and left == right
    return False


def _merge_ast_reference(left, right):
    values = []
    for value in (
        *(left.values if isinstance(left, _ASTReferenceAlternatives) else (left,)),
        *(right.values if isinstance(right, _ASTReferenceAlternatives) else (right,)),
    ):
        if not any(_same_ast_reference(value, existing) for existing in values):
            values.append(value)
    return values[0] if len(values) == 1 else _ASTReferenceAlternatives(tuple(values))


def _merge_ast_bindings(bindings, additions):
    merged = dict(bindings)
    changed = False
    for name, value in additions.items():
        if value is None:
            continue
        if name not in merged:
            merged[name] = value
            changed = True
            continue
        combined = _merge_ast_reference(merged[name], value)
        if not _same_ast_reference(combined, merged[name]):
            merged[name] = combined
            changed = True
    return merged, changed


def _ast_aggregate_kind(value):
    """Return a proven aggregate storage kind from source-binding identity.

    Local literal recovery deliberately records the constructor class itself
    (``items = []`` -> ``items: list``), because no ingestion-time container
    object is created.  Call binding then forwards that exact identity onto a
    callee formal.  Treat the class and a rare already-materialized structural
    value equivalently, and accept alternatives only when every call site
    proves the same kind.
    """

    aggregate_types = {list, set, dict, tuple, array.array, bytes, bytearray}
    
    if isinstance(value, _ASTReferenceAlternatives):
        kinds = {_ast_aggregate_kind(option) for option in value.values}
        kinds.discard(None)
        return kinds.pop() if len(kinds) == 1 and all(
            _ast_aggregate_kind(option) is not None for option in value.values
        ) else None
    if value in aggregate_types if isinstance(value, type) else False:
        return value.__name__
    value_type = type(value)
    return value_type.__name__ if value_type in aggregate_types else None


def _class_body_field_values(definition, attribute):
    """Every expression a class body gives to instance field ``attribute``.

    Yields ``(expression, is_annotation, method, statement)``: the lexical
    method the statement sits in (``None`` for a class-level annotation) and
    the statement itself, the source construct whose span the resolved
    field derives from.  Three spellings state a field:
    ``self.x = value`` / ``self.x: T = value`` anywhere in a method,
    ``setattr(self, "x", value)`` with a literal name, and a class-level
    ``x: T`` annotation, whose ``T`` is yielded as an annotation.  ``self``
    and ``cls`` are both receivers.  A ``setattr`` with a computed name is
    not a statement about any particular field and is not yielded.
    """

    receivers = {"self", "cls"}
    for member in definition.body:
        if isinstance(member, ast.AnnAssign):
            target = member.target
            if isinstance(target, ast.Name) and target.id == attribute:
                yield member.annotation, True, None, member
            continue
        if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Keep the lexical method beside every expression.  Resolving a field
        # assignment needs that method's annotated parameters, and a single
        # walk here avoids the quadratic "find this statement's method" scan.
        for statement in ast.walk(member):
            if isinstance(statement, ast.Assign):
                if statement.value is not None and any(
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in receivers
                    and target.attr == attribute
                    for target in statement.targets
                ):
                    yield statement.value, False, member, statement
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in receivers
                    and target.attr == attribute
                    and statement.value is not None
                ):
                    yield statement.value, False, member, statement
            elif (
                isinstance(statement, ast.Call)
                and isinstance(statement.func, ast.Name)
                and statement.func.id == "setattr"
                and len(statement.args) == 3
                and isinstance(statement.args[0], ast.Name)
                and statement.args[0].id in receivers
                and isinstance(statement.args[1], ast.Constant)
                and statement.args[1].value == attribute
            ):
                yield statement.args[2], False, member, statement


# Cycle cuts taken by the field resolvers.  A field resolved to nothing with
# no cut taken is settled (SOURCE_FIELD_UNRESOLVED); one with a cut is not.
_FIELD_CYCLE_CUTS = [0]


def _resolve_class_body_field(
    definition, attribute, field_bindings, seen, *, owner_identity=None,
):
    """Resolve one field of a class body to the class it holds, or ``None``.

    Conservative exactly as before: every stated value must resolve, and the
    alternatives are merged; one unresolvable statement makes the whole
    field unresolved rather than guessed from the others.
    """

    # Program: ``EngineCycleSim.step`` (engine_toy, 5000 lines).  Wrong
    # record: every ``self.<field>`` read re-resolved the field from the
    # class body -- a walk of every method, each assigning method's local
    # constructor bindings, and through them every field those read -- and
    # only then compared the result with the SOURCE_FIELD_IDENTITY row an
    # earlier read had posted.  The recursion re-derived the same rows
    # without end: source closure ran 40 minutes at 111 definitions without
    # discovering another.  Rule: the concordance row is the field's
    # identity; a field already on the book is read from it, and the body
    # is resolved only for a field with no row.
    from ...compiler.concordance_declarations import (
        PURSUIT, SOURCE_FIELD_IDENTITY, SOURCE_FIELD_UNRESOLVED,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    source_identity = getattr(definition, "_python_source_identity", None)
    owner_key = owner_identity or (
        ".".join(map(str, source_identity))
        if source_identity else str(definition.name)
    )
    row = (str(owner_key), str(attribute))
    book = current_identity_book()
    page = book.page(SOURCE_FIELD_IDENTITY)
    incumbent = page.latest(row)
    if incumbent is not None:
        return incumbent
    # A field the body cannot resolve is as settled as one it can, unless a
    # cycle was cut while resolving it: then a request outside that cycle
    # may resolve it, and it is not recorded.
    if book.page(SOURCE_FIELD_UNRESOLVED).latest(row):
        return None
    cuts_before = _FIELD_CYCLE_CUTS[0]

    values = []
    unresolved = False
    declaring_statements = []
    declarations = tuple(_class_body_field_values(definition, attribute))
    # A literal scalar assignment disproves constructor identity for the
    # field regardless of its other writers. There is no need to pursue
    # those writers' local dependencies before recording that source fact.
    scalar = next(
        (entry for entry in declarations
         if not entry[1] and isinstance(entry[0], ast.Constant)
         and type(entry[0].value) in {bool, int, float, complex, str, bytes}),
        None,
    )
    if scalar is not None:
        _, _, scope, statement = scalar
        declaring_statements.append((definition if scope is None else scope, statement))
        declarations = ()
        unresolved = True
    for expression, is_annotation, scope, statement in declarations:
        declaring_statements.append(
            (definition if scope is None else scope, statement)
        )
        # An assignment in ``__init__`` is resolved in that method's lexical
        # environment.  In particular, ``self.registry = registry`` carries
        # the exact class identity stated by ``registry: Registry``.  Reading
        # the assignment with module imports alone discarded that identity
        # before source pursuit could link ``self.registry.solve``.
        expression_bindings = (
            field_bindings
            if scope is None
            else _ast_local_constructor_bindings(
                scope, field_bindings, seen=seen, demand=expression,
            )
        )
        resolved = (
            _resolve_ast_parent_reference(expression, expression_bindings, seen)
            if is_annotation
            else _resolve_ast_value_reference(expression, expression_bindings, seen)
        )
        if is_annotation and not inspect.isclass(resolved):
            resolved = None
        if resolved is None:
            unresolved = True
        else:
            values.append(resolved)
    if unresolved or not values:
        if _FIELD_CYCLE_CUTS[0] == cuts_before:
            cells = tuple(
                span for span in (
                    post_source_span(owner, statement, stage=PURSUIT)
                    for owner, statement in declaring_statements
                )
                if span is not None
            )
            if cells:
                book.post(
                    SOURCE_FIELD_UNRESOLVED, row, True, stage=PURSUIT,
                    provenance=Derived(cells), mode=Mode.CONCORD,
                )
        return None
    result = values[0]
    for value in values[1:]:
        result = _merge_ast_reference(result, value)
    # Field provenance is consumed more than once: source pursuit first uses
    # it to find a callee, then graph reduction uses the resulting class on
    # the field read.  One side used to repeat this inference from a weaker
    # lexical environment and silently lose constructor-parameter types.
    # Publish the exact reference once and require every later lookup to read
    # the same row from the shared concordance.
    incumbent = page.latest(row)
    if incumbent is None:
        # DERIVED from the span of every class-body statement whose value
        # was resolved (plan 60, section 3.6).
        cells = tuple(
            span for span in (
                post_source_span(owner, statement, stage=PURSUIT)
                for owner, statement in declaring_statements
            )
            if span is not None
        )
        book.post(
            SOURCE_FIELD_IDENTITY, row, result, stage=PURSUIT,
            provenance=Derived(cells), mode=Mode.CONCORD,
        )
        return result
    if not _same_ast_reference(incumbent, result):
        raise ValueError(
            "source field identity concordance disagreement for "
            f"{owner_key}.{attribute}: recorded={incumbent!r}, "
            f"resolved={result!r}"
        )
    return incumbent


def _stamp_reference_class_identity(owner, definition):
    """Stamp a class definition read by reference, and each method it
    defines, with the live identity its span rows are keyed by (plan 60,
    section 1.1): the class's own module and qualified name, the method's
    ``Class.method`` under it.  A nested definition owns its own nodes
    (``_source_span_path`` stops at it), so an ``__init__`` assignment's
    span is keyed by the method, which must therefore carry an identity.
    A definition that already has one (submitted or pursued source) keeps
    it."""

    module_name = str(getattr(owner, "__module__", ""))
    qualname = str(getattr(owner, "__qualname__", getattr(owner, "__name__", "")))
    if _source_definition_identity(definition) is None:
        definition._turing_source_module = module_name
        definition._turing_source_qualname = qualname
    for member in definition.body:
        if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _source_definition_identity(member) is None:
            member._turing_source_module = module_name
            accessor = _property_accessor_name(member)
            member._turing_source_qualname = (
                f"{qualname}.{member.name}"
                + (f".{accessor}" if accessor is not None else "")
            )


def _class_field_reference(owner, attribute, seen):
    """Infer a field's constructor provenance without constructing an object."""

    key = (owner, attribute)
    if key in seen:
        _FIELD_CYCLE_CUTS[0] += 1
        return None
    from ...compiler.concordance_declarations import (
        SOURCE_FIELD_IDENTITY, SOURCE_FIELD_UNRESOLVED,
    )
    from ...compiler.identity_concordance import current_identity_book

    owner_identity = (
        f"{getattr(owner, '__module__', '')}."
        f"{getattr(owner, '__qualname__', getattr(owner, '__name__', ''))}"
    ).strip(".")
    # Reuse settled source evidence before copying the owner's entire AST.
    row = (owner_identity, str(attribute))
    book = current_identity_book()
    incumbent = book.page(SOURCE_FIELD_IDENTITY).latest(row)
    if incumbent is not None:
        return incumbent
    if book.page(SOURCE_FIELD_UNRESOLVED).latest(row):
        return None
    definition = _source_ast_definition(owner, share_body=True)
    if not isinstance(definition, ast.ClassDef):
        return None
    # This lookup reads statements and stamps only the class and its methods.
    # Keep those headers private while sharing the cached source statements.
    definition.body = [
        copy.copy(member) if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) else member
        for member in definition.body
    ]
    # The decompiled body's span rows live in the class's own module under
    # its live qualified name (plan 60, section 1.1); the definition is not
    # part of the submitted program, so it carries no
    # ``_python_source_identity`` and only the span identity is stamped.
    _stamp_reference_class_identity(owner, definition)
    field_bindings = _import_ast_bindings(
        definition,
        _ast_definition_bindings(owner),
        package=str(getattr(inspect.getmodule(owner), "__package__", "") or ""),
    )
    field_bindings.setdefault("self", owner)
    field_bindings.setdefault("cls", owner)
    return _resolve_class_body_field(
        definition, attribute, field_bindings, {*seen, key},
        owner_identity=owner_identity,
    )


def ingest_class_declaration_by_reference(owner):
    """Post the class, field and method declarations of a class that exists
    only as an imported Python object, through the same ingestion a
    submitted ``ClassDef`` gets (``_class_schema_from_ast``), and return its
    schema; ``None`` when ``owner`` is no class or its source cannot be read.

    Its span rows live in the class's own module under its live qualified
    name (plan 60, section 1.1), as a class field's constructor reference
    does in ``_class_field_reference``.
    """

    if not inspect.isclass(owner):
        return None
    definition = _source_ast_definition(owner)
    if not isinstance(definition, ast.ClassDef):
        return None
    _stamp_reference_class_identity(owner, definition)
    schema = _class_schema_from_ast(definition)
    _post_referenced_named_tuple_layout(owner, definition, schema)
    return schema


def field_read_annotation_class(book, declaration, *, optional_payload=False):
    """Resolve one exact class named by the field in its declaring module."""
    from ...compiler.concordance_declarations import (
        CLASS_DECLARATION, CLASS_FIELD_DECLARATION, INGESTION,
        SOURCE_FIELD_ANNOTATION_CLASS,
    )
    from ...compiler.identity_concordance import Derived, Mode

    annotation = book.page(CLASS_FIELD_DECLARATION).cell(
        declaration.row, declaration.column,
    ).annotation
    if not annotation:
        return None, ()
    try:
        expression = ast.parse(annotation, mode="eval").body
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            expression = ast.parse(expression.value, mode="eval").body
    except SyntaxError:
        return None, ()
    if optional_payload:
        from ...compiler.fortran_c_shell import _unwrap_optional_annotation

        payload = _unwrap_optional_annotation(expression)
        if payload is expression:
            return None, ()
        expression = payload
    if not isinstance(expression, (ast.Name, ast.Attribute)):
        return None, ()

    spelling = ast.unparse(expression)
    row = (*declaration.row, spelling)
    annotation_cell = book.latest_ref(SOURCE_FIELD_ANNOTATION_CLASS, row)
    if annotation_cell is not None:
        owner = book.page(SOURCE_FIELD_ANNOTATION_CLASS).cell(row, annotation_cell.column)
        identity = owner[-1] if owner[0].startswith("<") else ".".join(owner)
        return identity, (declaration, annotation_cell)

    module_name = declaration.row[0]
    class_row = (module_name, spelling)
    class_cell = book.latest_ref(CLASS_DECLARATION, class_row)
    if class_cell is None:
        module = sys.modules.get(module_name)
        parts = iter(spelling.split("."))
        head = next(parts)
        target = vars(builtins).get(head) if module is None else vars(module).get(head, vars(builtins).get(head))
        for name in parts:
            target = vars(target).get(name) if isinstance(target, (type, types.ModuleType)) else None
        if any(target is scalar for scalar in (bool, int, float, str)):
            return f"builtins.{target.__name__}", (declaration,)
        if inspect.isclass(target):
            class_row = (target.__module__, target.__qualname__)
            if book.latest_ref(CLASS_DECLARATION, class_row) is None:
                ingest_class_declaration_by_reference(target)
            class_cell = book.latest_ref(CLASS_DECLARATION, class_row)
    if class_cell is None:
        return None, ()
    annotation_cell = book.post(
        SOURCE_FIELD_ANNOTATION_CLASS, row, class_row, stage=INGESTION,
        provenance=Derived((declaration, class_cell)), mode=Mode.CONCORD,
    )
    identity = class_row[-1] if class_row[0].startswith("<") else ".".join(class_row)
    return identity, (declaration, annotation_cell)


def _post_referenced_named_tuple_layout(owner, definition, schema):
    """Record the exact authored field order of a referenced NamedTuple."""

    from typing import NamedTuple
    from ...compiler.concordance_declarations import (
        CLASS_DECLARATION, CLASS_FIELD_DECLARATION, INGESTION,
        SOURCE_NAMED_TUPLE_LAYOUT,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    bindings = _ast_definition_bindings(owner, definition)
    bases = tuple(
        base for base in definition.bases
        if _resolve_ast_parent_reference(base, bindings) is NamedTuple
    )
    if len(bases) != 1 or not issubclass(owner, tuple):
        return
    declarations = tuple(
        item for item in definition.body
        if isinstance(item, ast.AnnAssign)
        and isinstance(item.target, ast.Name)
    )
    names = tuple(item.target.id for item in declarations)
    if not names or tuple(getattr(owner, "_fields", ())) != names:
        return
    book = current_identity_book()
    class_cell = book.latest_ref(
        CLASS_DECLARATION,
        tuple(schema["class_node_id"][:2]),
    )
    base_cell = post_source_span(definition, bases[0])
    if class_cell is None or base_cell is None:
        return
    members = []
    for item in declarations:
        field_cell = book.latest_ref(CLASS_FIELD_DECLARATION, (
            *schema["class_node_id"][:2], item.target.id,
        ))
        statement_cell = post_source_span(definition, item)
        if field_cell is None or statement_cell is None:
            return
        members.append((item.target.id, field_cell, statement_cell))
    book.post(
        SOURCE_NAMED_TUPLE_LAYOUT, (class_cell,),
        (base_cell, tuple(members)), stage=INGESTION,
        provenance=Derived((
            class_cell, base_cell,
            *(cell for _, cell, _ in members),
            *(cell for _, _, cell in members),
        )), mode=Mode.CONCORD,
    )


def _source_class_field_reference(definition, attribute, bindings, seen):
    """The same inference for a class that exists only as submitted source.

    A class defined in the text being compiled has no Python object, so
    ``getattr`` cannot navigate it.  Its methods bind ``self``/``cls`` to the
    ``ast.ClassDef`` itself (see the root-definition seeding in
    ``_expand_unresolved_ast_parents``), and this is the ``.`` step on that
    identity: ``self.field`` resolves to the class the body assigns to
    ``field`` -- an imported class, resolved through the class's own import
    bindings -- so that ``self.field.step`` reaches a real method and its
    source is pursued.  Without this step the receiver of every
    ``self.<field>.<method>()`` in a source-defined class was ``None``, the
    call was reported ``dynamic_or_primitive``, and the field's class never
    entered the class table.  A method name returns its exact source
    definition so pursuit can visit that body's dependencies.  It is not
    installed as the call's callee: runtime method dispatch still belongs to
    the reducer's class table.
    """

    key = (definition, attribute)
    if key in seen:
        _FIELD_CYCLE_CUTS[0] += 1
        return None
    method = next((
        member
        for member in definition.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
        and member.name == attribute
    ), None)
    if method is not None:
        from ...compiler.concordance_declarations import (
            PURSUIT, SOURCE_METHOD_IDENTITY,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        source_identity = getattr(definition, "_python_source_identity", None)
        owner_key = (
            tuple(map(str, source_identity))
            if isinstance(source_identity, tuple)
            else (str(definition.name),)
        )
        # Row ``(source identity parts, attribute)``: the declared shape
        # keeps the identity parts as one SCOPE element.
        row = (owner_key, str(attribute))
        book = current_identity_book()
        page = book.page(SOURCE_METHOD_IDENTITY)
        incumbent = page.latest(row)
        if incumbent is None:
            # DERIVED from the method's own span (plan 60, section 3.6).
            span = post_source_span(definition, method, stage=PURSUIT)
            if span is None:
                raise ValueError(
                    f"{SOURCE_METHOD_IDENTITY.name}: no source cell for "
                    f"{row!r} -- the method carries no source span"
                )
            book.post(
                SOURCE_METHOD_IDENTITY, row, method, stage=PURSUIT,
                provenance=Derived((span,)), mode=Mode.CONCORD,
            )
            return method
        if not _same_ast_reference(incumbent, method):
            raise ValueError(
                "source method identity concordance disagreement for "
                f"{row!r}: recorded={incumbent!r}, resolved={method!r}"
            )
        return incumbent
    field_bindings = dict(
        getattr(definition, "_python_bindings", None) or bindings or {}
    )
    field_bindings["self"] = definition
    field_bindings["cls"] = definition
    return _resolve_class_body_field(
        definition, attribute, field_bindings, {*seen, key}
    )


def _resolve_ast_value_reference(expression, bindings, seen=frozenset()):
    """Resolve source identity only; never evaluate application behavior."""

    if isinstance(expression, ast.Constant) and expression.value is None:
        # ``None`` is a known union alternative. Represent its structural type
        # so it is distinct from failure to resolve source provenance.
        return type(None)
    if isinstance(expression, ast.Call):
        target = _resolve_ast_parent_reference(expression.func, bindings, seen)
        if (
            target is getattr
            and len(expression.args) >= 2
            and isinstance(expression.args[1], ast.Constant)
            and isinstance(expression.args[1].value, str)
        ):
            owner = _resolve_ast_value_reference(
                expression.args[0], bindings, seen
            )
            selected = (
                None
                if owner is None
                else _resolve_ast_parent_reference(
                    ast.Attribute(
                        value=ast.Name(id="__owner"),
                        attr=expression.args[1].value,
                    ),
                    {"__owner": owner},
                    seen,
                )
            )
            fallback = (
                _resolve_ast_value_reference(
                    expression.args[2], bindings, seen
                )
                if len(expression.args) >= 3
                else None
            )
            if selected is None:
                return fallback
            if fallback is None:
                return selected
            return _merge_ast_reference(selected, fallback)
        if target is None and isinstance(expression.func, ast.Name):
            target = {
                "bytearray": bytearray,
                "bytes": bytes,
                "dict": dict,
                "list": list,
                "set": set,
                "tuple": tuple,
            }.get(expression.func.id)
        if inspect.isclass(target):
            return target
        annotation_target = target.__func__ if inspect.ismethod(target) else target
        if inspect.isfunction(annotation_target):
            try:
                annotation = inspect.get_annotations(
                    annotation_target,
                    eval_str=True,
                ).get("return")
            except (NameError, TypeError, ValueError):
                annotation = None
            if isinstance(annotation, str):
                # An explicitly quoted forward reference under postponed
                # annotations still reads as text after inspect unwraps it.
                # Resolve that name in the declaring function's module.
                try:
                    declared = ast.parse(annotation, mode="eval").body
                except SyntaxError:
                    declared = None
                annotation = _resolve_ast_parent_reference(declared, annotation_target.__globals__, seen)
            if inspect.isclass(annotation):
                return annotation
            if annotation is None and isinstance(expression.func, ast.Attribute):
                return _source_method_return_field_reference(expression.func, annotation_target, bindings, seen)
        return None
    if isinstance(expression, ast.BoolOp):
        # A source identity may be selected by Python's ordinary short-circuit
        # control (for example ``getattr(x, 'field', None) or owner.field``).
        # Preserve every statically resolvable alternative; this does not
        # evaluate the expression or turn the selected object into an input.
        resolved = tuple(
            value
            for item in expression.values
            if (value := _resolve_ast_value_reference(
                item, bindings, seen
            )) is not None
        )
        if not resolved:
            return None
        result = resolved[0]
        for value in resolved[1:]:
            result = _merge_ast_reference(result, value)
        return result
    if isinstance(expression, ast.IfExp):
        left = _resolve_ast_value_reference(expression.body, bindings, seen)
        right = _resolve_ast_value_reference(expression.orelse, bindings, seen)
        if left is None or right is None:
            return None
        return _merge_ast_reference(left, right)
    return _resolve_ast_parent_reference(expression, bindings, seen)


def _source_method_return_field_reference(access, method, bindings, seen):
    """Pursue the source class of an unannotated receiver-field return."""
    from ...compiler.concordance_declarations import (
        PURSUIT, SOURCE_FIELD_IDENTITY, SOURCE_METHOD_RETURN_FIELD_IDENTITY,
    )
    from ...compiler.identity_concordance import Derived, Mode, current_identity_book
    from .closure_values import _own_scope_nodes

    owner = _resolve_ast_parent_reference(access.value, bindings, seen)
    if (not inspect.isclass(owner) or inspect.getattr_static(owner, access.attr, None) is not method
            or method.__qualname__ != f"{owner.__qualname__}.{access.attr}"
            or inspect.getattr_static(owner, "__getattribute__") is not object.__getattribute__
            or inspect.getattr_static(owner, "__getattr__", None) is not None):
        return None
    if method in seen:
        _FIELD_CYCLE_CUTS[0] += 1
        return None
    book = current_identity_book()
    row = (str(method.__module__), str(method.__qualname__))
    field = book.page(SOURCE_METHOD_RETURN_FIELD_IDENTITY).latest(row)
    if field is not None:
        return book.page(field.page).cell(field.row, field.column)

    source = _source_ast_definition(method)
    if (not isinstance(source, ast.FunctionDef) or source.decorator_list
            or not isinstance(source.body[-1], ast.Return)):
        return None
    parameters = (*source.args.posonlyargs, *source.args.args)
    if not parameters:
        return None
    receiver = parameters[0].arg
    nodes = tuple(_own_scope_nodes(source))
    returns = tuple(node.value for node in nodes if isinstance(node, ast.Return))
    if any(isinstance(node, (ast.Yield, ast.YieldFrom))
           or isinstance(node, ast.Name) and node.id == receiver and not isinstance(node.ctx, ast.Load)
           for node in nodes):
        return None
    if any(not isinstance(value, ast.Attribute) or not isinstance(value.value, ast.Name)
           or value.value.id != receiver for value in returns):
        return None
    names = {value.attr for value in returns}
    if len(names) != 1:
        return None
    name, = names
    descriptor = inspect.getattr_static(owner, name, None)
    if hasattr(type(descriptor), "__get__") and not isinstance(descriptor, types.MemberDescriptorType):
        return None
    candidate = _class_field_reference(owner, name, seen | {method})
    if not inspect.isclass(candidate):
        return None
    field = book.latest_ref(SOURCE_FIELD_IDENTITY, (f"{owner.__module__}.{owner.__qualname__}", name))
    source._python_source_identity = row
    _annotate_visual_source_owners(source)
    spans = tuple(post_source_span(source, value, stage=PURSUIT) for value in returns)
    if field is None or any(span is None for span in spans):
        return None
    book.post(
        SOURCE_METHOD_RETURN_FIELD_IDENTITY, row, field, stage=PURSUIT,
        provenance=Derived((*spans, field)), mode=Mode.CONCORD,
    )
    return candidate


def _resolve_ast_parent_reference(expression, bindings, seen=frozenset()):
    """Resolve only enough Python context to obtain a callee's source AST."""

    if isinstance(expression, ast.Name):
        return bindings.get(expression.id)
    if not isinstance(expression, ast.Attribute):
        return None
    owner = _resolve_ast_parent_reference(expression.value, bindings, seen)
    if owner is None:
        return None
    if isinstance(owner, ast.ClassDef):
        return _source_class_field_reference(
            owner, expression.attr, bindings, seen
        )
    if isinstance(owner, _ASTReferenceAlternatives):
        resolved = tuple(
            value
            for value in (
            _resolve_ast_parent_reference(
                ast.Attribute(value=ast.Name(id="owner"), attr=expression.attr),
                {"owner": candidate},
                seen,
            )
            for candidate in owner.values
            )
            if value is not None
        )
        # Attribute lookup narrows away alternatives that lack the member and
        # carries the remaining source identities forward. Do not require an
        # intermediate field's class-level and instance-level representations
        # to be identical: a following attribute can still converge them to
        # one exact callable (``GradTape.graph.add_node`` is the common case).
        if not resolved:
            return None
        result = resolved[0]
        for value in resolved[1:]:
            result = _merge_ast_reference(result, value)
        return result
    try:
        return getattr(owner, expression.attr)
    except AttributeError:
        if inspect.isclass(owner):
            return _class_field_reference(owner, expression.attr, seen)
        return None


_SOURCE_AST_TEMPLATE_CACHE = {}


def _lift_static_lambda(value, source_file):
    """Read the exact authored lambda selected by a static closure binding."""
    try:
        with tokenize.open(source_file) as source:
            tree = ast.parse(source.read(), filename=source_file)
    except (OSError, SyntaxError, UnicodeError):
        return None
    candidates = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Lambda) and node.lineno == value.__code__.co_firstlineno
    ]
    if len(candidates) != 1:
        position = next((
            item.positions for item in dis.get_instructions(value)
            if item.opname not in {"RESUME", "COPY_FREE_VARS", "MAKE_CELL", "RETURN_GENERATOR", "POP_TOP"}
            and item.positions is not None and item.positions.col_offset is not None
        ), None)
        if position is None:
            return None
        candidates = [
            node for node in candidates
            if (node.body.lineno, node.body.col_offset) <= (position.lineno, position.col_offset)
            and (position.end_lineno, position.end_col_offset) <= (node.body.end_lineno, node.body.end_col_offset)
        ]
        if len(candidates) != 1:
            return None
    expression, = candidates
    return ast.copy_location(ast.FunctionDef(
        name=f"__turing_lambda_{expression.lineno}_{expression.col_offset}", args=expression.args,
        body=[ast.copy_location(ast.Return(value=expression.body), expression.body)],
        decorator_list=[], returns=None, type_params=[],
    ), expression)


def _source_ast_definition(value, *, share_body=False, lift_lambda=False):
    """Return a fresh AST definition, optionally sharing its read-only body."""

    if inspect.ismethod(value):
        value = value.__func__
    if not (inspect.isfunction(value) or inspect.isclass(value)):
        return None
    code = getattr(value, "__code__", None)
    try:
        source_file = str(inspect.getsourcefile(value) or "")
    except (OSError, TypeError):
        return None
    cache_key = (
        str(getattr(value, "__module__", "")),
        str(getattr(value, "__qualname__", getattr(value, "__name__", ""))),
        source_file,
        int(getattr(code, "co_firstlineno", -1)),
        id(code) if code is not None else id(value),
    )
    cached = _SOURCE_AST_TEMPLATE_CACHE.get(cache_key)
    copy_definition = copy.copy if share_body else copy.deepcopy
    if cached is not None:
        return copy_definition(cached)
    if lift_lambda and getattr(value, "__name__", None) == "<lambda>":
        definition = _lift_static_lambda(value, source_file)
        if definition is not None:
            _SOURCE_AST_TEMPLATE_CACHE[cache_key] = definition
            return copy_definition(definition)
        return None
    try:
        lines, first_line = inspect.getsourcelines(value)
    except (OSError, TypeError):
        return None
    source = "".join(lines)
    first_content = next((line for line in lines if line.strip()), "")
    nested = first_content.startswith((" ", "\t", "\f"))
    try:
        parsed = ast.parse(
            "if True:\n" + source if nested else source,
            filename=source_file or "<resolved-parent>",
        )
    except SyntaxError:
        # ``re.PatternError`` is defined in ``re/_constants.py`` but names
        # ``re`` as its module, so ``inspect`` returns lines of the wrong file
        # (AbstractTensor discovery raised here).  Lines that do not parse
        # are not the definition: its source is unavailable, as above.
        return None
    definition = next(
        (
            statement
            for statement in (parsed.body[0].body if nested else parsed.body)
            if isinstance(
                statement,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
        ),
        None,
    )
    if definition is not None:
        # Keep the original indentation of nested methods. Dedenting the
        # snippet also edits multiline string values, including docstrings.
        ast.increment_lineno(definition, first_line - (2 if nested else 1))
        if isinstance(definition, ast.ClassDef):
            definition._turing_source_loaded_names = frozenset(
                member.id for member in ast.walk(definition)
                if isinstance(member, ast.Name) and isinstance(member.ctx, ast.Load)
            )
        _SOURCE_AST_TEMPLATE_CACHE[cache_key] = definition
        return copy_definition(definition)
    return None


def _attach_external_methods(retained_class, definition):
    """Materialise methods bound onto a class outside its own body.

    ``AbstractTensor.reshape = _reshape_methods.reshape`` in the defining
    module makes ``reshape`` a real method whose ``def`` lives in another
    file, so ingesting the class's own source text alone never sees it and
    the whole aliased family is missing from every downstream method table.
    Pull each such function's own definition in under the attribute name it
    was bound to, so it becomes an ordinary method of the retained class.
    Only a plain name or dotted reference is treated as a bound method; a
    literal or call result is an ordinary class attribute, not an alias.
    """

    if not isinstance(definition, ast.ClassDef):
        return definition
    module = inspect.getmodule(retained_class)
    if module is None:
        return definition
    try:
        module_tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return definition
    present = {
        member.name
        for member in definition.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for statement in module_tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not isinstance(statement.value, (ast.Name, ast.Attribute)):
            continue
        for target in statement.targets:
            if (
                not isinstance(target, ast.Attribute)
                or not isinstance(target.value, ast.Name)
                or target.value.id != retained_class.__name__
                or target.attr in present
            ):
                continue
            method = _source_ast_definition(
                getattr(retained_class, target.attr, None)
            )
            if not isinstance(
                method, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            # The bound attribute name is the method's name here; the source
            # function may have been defined under a different one.
            method.name = target.attr
            definition.body.append(method)
            present.add(target.attr)
    return definition


def _filter_discovered_definition(definition, module, source_target):
    """Discard unreferenced class surface before recursive discovery."""

    if not isinstance(definition, ast.ClassDef):
        return definition
    requested_attributes = {
        node.func.attr
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    }
    methods = {
        member.name: member
        for member in definition.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    # Keep the two mandatory constructor spellings explicit in the authored
    # membership data.  A set-union expression here was faithfully ingested as
    # ``bitor``; later numerical lowering then had no right to project this
    # structural set operation into scalar arithmetic.
    retained_methods = set(requested_attributes)
    retained_methods.add("__new__")
    retained_methods.add("__init__")
    # The generated initializer invokes the authored post-initializer.
    # Retain its field-write evidence when projecting the class's source
    # surface. Call reachability still controls executable deployment.
    dataclass_params = vars(source_target).get("__dataclass_params__")
    if getattr(dataclass_params, "init", False) and "__init__" not in methods:
        retained_methods.add("__post_init__")
    pending = list(retained_methods)
    while pending:
        method_name = pending.pop()
        method = methods.get(method_name)
        if method is None:
            continue
        receiver = method_receiver_formal(method)
        dependencies = {
            node.func.attr
            for node in ast.walk(method)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == receiver
            )
        }
        for dependency in dependencies - retained_methods:
            retained_methods.add(dependency)
            pending.append(dependency)
    retained_body = [
        member
        for member in definition.body
        if isinstance(member, (ast.Assign, ast.AnnAssign))
        or (
            isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
            and member.name
            in retained_methods
        )
    ]
    if not retained_body:
        retained_body = [ast.copy_location(ast.Pass(), definition)]
    filtered = ast.ClassDef(
        name=definition.name,
        bases=[],
        keywords=[],
        body=retained_body,
        decorator_list=[],
        type_params=list(getattr(definition, "type_params", ())),
    )
    _carry_declared_decorators(filtered, definition)
    # The compiler may retain a constructor's field declarations without
    # retaining the method as an executable dependency. Preserve the authored
    # optional-field initialization statements as declaration data.
    filtered._turing_initializer_declarations = tuple(
        (statement, post_source_span(method, statement)) for name, method in methods.items()
        if name in {"__init__", "__post_init__"} and name not in retained_methods
        for statement in method.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Attribute)
        and isinstance(statement.target.value, ast.Name)
        and statement.target.value.id == method_receiver_formal(method)
        and isinstance(statement.value, ast.Constant) and statement.value.value is None
    )
    return ast.copy_location(filtered, definition)


def _carry_declared_decorators(shell, definition):
    """Keep a class declaration's decorators on its shell as a receipt.

    Program: ``@dataclass(frozen=True) class SSAObjectContext`` (bootstrap
    ``validate_context_function``, corpus c936).  Wrong record: the shell
    dropped ``decorator_list``, so the class table read the frozen record
    as mutable and a field read after a call refused.  Rule: a shell is a
    declaration view; it keeps the declaration's decorators as data (never
    in ``decorator_list``, which ingestion would walk as code).
    """

    shell._turing_declared_decorators = tuple(
        copy.deepcopy(decorator)
        for decorator in getattr(
            definition, "_turing_declared_decorators",
            definition.decorator_list,
        )
    )
    return shell


def _source_owner_declaration_shell(value):
    """Return only the source-declared fields of ``value``'s owner class.

    Source pursuit intentionally admits one selected method rather than every
    method on its class.  The class's annotated fields are nevertheless the
    selected method's API: dropping them leaves ``self.field`` with a physical
    carrier but no declared semantic union.  Retain a declaration-only AST
    shell so ordinary class-field concordance sees those annotations without
    executing or retaining a live class object in the compiled program.
    """

    if inspect.ismethod(value):
        value = value.__func__
    if not inspect.isfunction(value):
        return None
    module = inspect.getmodule(value)
    owner = module
    owner_parts = str(getattr(value, "__qualname__", "")).split(".")[:-1]
    if not owner_parts or "<locals>" in owner_parts:
        return None
    for component in owner_parts:
        owner = getattr(owner, component, None)
        if owner is None:
            return None
    if not inspect.isclass(owner):
        return None
    # This shell copies only the declarations it retains. The cached method
    # bodies are read-only here and need no copy for a field-only projection.
    definition = _source_ast_definition(owner, share_body=True)
    if not isinstance(definition, ast.ClassDef):
        return None
    declarations = [
        copy.deepcopy(member)
        for member in definition.body
        if isinstance(member, (ast.Assign, ast.AnnAssign))
    ]
    if not declarations:
        return None
    shell = ast.ClassDef(
        name=definition.name,
        bases=copy.deepcopy(definition.bases),
        keywords=copy.deepcopy(definition.keywords),
        body=declarations,
        decorator_list=[],
        type_params=copy.deepcopy(list(getattr(definition, "type_params", ()))),
    )
    shell = ast.copy_location(shell, definition)
    _carry_declared_decorators(shell, definition)
    # This node is a source-declaration view of ``owner``, not a second
    # authored class.  Source pursuit can later retain an executable method
    # (or the class itself) from the same declaration.  The map-IR publisher
    # uses this receipt to join the two exact views and still refuses two
    # unmarked full definitions of one identity.
    shell._turing_declaration_fragment = True
    shell._python_source_identity = (
        str(getattr(owner, "__module__", "")),
        str(getattr(owner, "__qualname__", owner.__name__)),
    )
    return shell


def _source_owner_annotation_declaration_shells(value, *, source_definition=None, record_identities=()):
    """Declaration-only source classes named by an admitted callable API."""

    def declaration_shell(referenced, definition):
        declarations = [
            copy.deepcopy(member)
            for member in definition.body
            if isinstance(member, (ast.Assign, ast.AnnAssign))
        ]
        if not declarations:
            return None
        shell = ast.ClassDef(
            name=definition.name,
            bases=copy.deepcopy(definition.bases),
            keywords=copy.deepcopy(definition.keywords),
            body=declarations,
            decorator_list=[],
            type_params=list(getattr(definition, "type_params", ())),
        )
        shell = ast.copy_location(shell, definition)
        _carry_declared_decorators(shell, definition)
        shell._turing_declaration_fragment = True
        shell._python_source_identity = (
            str(getattr(referenced, "__module__", "")),
            str(getattr(
                referenced, "__qualname__", referenced.__name__,
            )),
        )
        return shell

    if inspect.isclass(value):
        # Source pursuit may admit a whole class at once.  In that case this
        # hook is not revisited for each method, but method return records are
        # still part of the admitted class API.  Retain only source-local
        # return declarations; parameters and imported classes keep the
        # ordinary ProgramABI gate used by the callable path below.
        definition = (
            source_definition
            if isinstance(source_definition, ast.ClassDef)
            else _source_ast_definition(value)
        )
        module = inspect.getmodule(value)
        if not isinstance(definition, ast.ClassDef) or module is None:
            return ()
        bindings = _ast_definition_bindings(value, definition)
        shells = []
        seen = set()
        for method in definition.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            annotation = method.returns
            if isinstance(annotation, ast.Constant) and isinstance(
                annotation.value, str
            ):
                try:
                    annotation = ast.parse(annotation.value, mode="eval").body
                except SyntaxError:
                    continue
            if annotation is None:
                continue
            for expression in ast.walk(annotation):
                if not isinstance(expression, (ast.Name, ast.Attribute)):
                    continue
                referenced = _resolve_ast_parent_reference(expression, bindings)
                identity = (
                    None if not inspect.isclass(referenced) else
                    f"{referenced.__module__}.{referenced.__qualname__}"
                )
                if (
                    identity is None
                    or referenced is value
                    or str(getattr(referenced, "__module__", ""))
                    != str(getattr(value, "__module__", ""))
                    or identity in seen
                ):
                    continue
                referenced_definition = _source_ast_definition(referenced)
                if not isinstance(referenced_definition, ast.ClassDef):
                    continue
                _stamp_reference_class_identity(referenced, referenced_definition)
                ingest_class_declaration_by_reference(referenced)
                shell = declaration_shell(referenced, referenced_definition)
                if shell is not None:
                    shells.append(shell)
                    seen.add(identity)
        return tuple(shells)

    if inspect.ismethod(value):
        value = value.__func__
    if not inspect.isfunction(value):
        return ()
    module = inspect.getmodule(value)
    owner = module
    owner_parts = str(getattr(value, "__qualname__", "")).split(".")[:-1]
    if module is None:
        return ()
    for component in owner_parts:
        owner = None if component == "<locals>" else getattr(owner, component, None)
        if owner is None:
            break
    owner_definition = _source_ast_definition(owner)
    annotation_items = [
        (member.annotation, None, None)
        for member in (() if not isinstance(owner_definition, ast.ClassDef) else owner_definition.body)
        if isinstance(member, ast.AnnAssign)
    ]
    # Imported _propose_dt_pen names Targets only in its quoted annotation.
    # The admitted callable and exact ProgramABI identity authorize that
    # declaration; a bare class name never does. Reuse the owner's existing
    # quoted-annotation/reference resolution, without adding executable methods.
    allowed_records = frozenset(map(str, record_identities))
    callable_definition = source_definition
    if isinstance(callable_definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parameters = (
            *callable_definition.args.posonlyargs, *callable_definition.args.args,
            *callable_definition.args.kwonlyargs,
            *((callable_definition.args.vararg,) if callable_definition.args.vararg else ()),
            *((callable_definition.args.kwarg,) if callable_definition.args.kwarg else ()),
        )
        annotation_items.extend((parameter.annotation, parameter, parameter.arg)
                                for parameter in parameters if parameter.annotation is not None)
        if callable_definition.returns is not None:
            annotation_items.append((callable_definition.returns, callable_definition.returns, "return"))
    references = {}
    field_api_references = set()
    for annotation, occurrence, parameter in annotation_items:
        if isinstance(annotation, ast.Constant) and isinstance(
            annotation.value, str
        ):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                continue
        names = tuple(dict.fromkeys(node.id for node in ast.walk(annotation) if isinstance(node, ast.Name)))
        bindings = _ast_definition_bindings(value, callable_definition)
        bindings.update({name: getattr(module, name) for name in names if hasattr(module, name)})
        for expression in ast.walk(annotation):
            if not isinstance(expression, (ast.Name, ast.Attribute)):
                continue
            referenced = _resolve_ast_parent_reference(expression, bindings)
            # weights.to_dtype declares -> AbstractTensor, its own class.
            # Keep that whole return annotation. In AbstractTensor._TopKResult
            # the owner is merely a qualification prefix, not another return
            # class; admitting both prevents the ordered result layout join.
            if (not inspect.isclass(referenced)
                    or (referenced is owner and not (
                        parameter == "return" and expression is annotation
                    ))):
                continue
            identity = f"{referenced.__module__}.{referenced.__qualname__}"
            # A retained callable's source-local return class is itself part
            # of that callable's output ABI.  ``encode_codewords`` constructs
            # and returns ``HuffmanCodewords`` without an extraction-contract
            # boundary record; refusing the exact return annotation here left
            # its class fields semantically known but absent from the source
            # record-schema concordance.  Imported parameter classes still
            # require the explicit ProgramABI identity below: this exception
            # is only the callable's own module and its authored return slot.
            source_local_return = (
                parameter == "return"
                and str(getattr(referenced, "__module__", ""))
                == str(getattr(value, "__module__", ""))
            )
            if (
                occurrence is not None
                and identity not in allowed_records
                and not source_local_return
            ):
                continue
            evidence = references.setdefault(referenced, [])
            if occurrence is not None:
                evidence.append((occurrence, parameter))
            else:
                field_api_references.add(referenced)

    shells = []
    for referenced, annotation_evidence in references.items():
        definition = _source_ast_definition(referenced)
        if not isinstance(definition, ast.ClassDef):
            continue
        _stamp_reference_class_identity(referenced, definition)
        # Publish the class surface through the ordinary declaration path.
        # This records method signatures (including their return annotations)
        # without adding any method body to the executable source closure.
        admitted_schema = ingest_class_declaration_by_reference(referenced)
        # A referenced field class contributes an API declaration even when
        # none of its method bodies is admitted for compilation.  Preserve
        # each authored return annotation in the concordance before reducing
        # the class to its field-only shell.  Calls through the annotated
        # receiver can then obtain a native result contract without retaining
        # the method implementation or consulting a live Python object.
        from ...compiler.concordance_declarations import (
            CLASS_DECLARATION, ClassFact, INGESTION,
            METHOD_RETURN_ANNOTATION,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        book = current_identity_book()
        class_identity = (
            f"{getattr(referenced, '__module__', '')}."
            f"{getattr(referenced, '__qualname__', referenced.__name__)}"
        ).strip(".")
        class_row = (
            tuple(admitted_schema["class_node_id"][:2])
            if admitted_schema is not None else
            _source_definition_identity(definition)
        )
        class_cell = book.latest_ref(CLASS_DECLARATION, class_row)
        if class_cell is None:
            class_span = post_source_span(definition, definition)
            if class_span is not None:
                class_cell = book.post(
                    CLASS_DECLARATION, class_row,
                    ClassFact(str(definition.name), ()),
                    stage=INGESTION,
                    provenance=Derived((class_span,)),
                    mode=Mode.CONCORD,
                )
        if annotation_evidence and admitted_schema is not None:
            from ...common.tensors.topological_reducer import _static_symbol_definition_cell
            from ...compiler.concordance_declarations import CLASS_FIELD_DECLARATION, PARAMETER_ANNOTATION, FUNCTION_RETURN_ANNOTATION
            callable_cell = _static_symbol_definition_cell(value)
            callable_span = post_source_span(callable_definition, callable_definition)
            declaration_row = tuple(admitted_schema["class_node_id"][:2])
            declaration_cell = book.latest_ref(CLASS_DECLARATION, declaration_row)
            if callable_cell is None or callable_span is None or declaration_cell is None:
                raise ValueError("admitted annotation class lacks its exact callable/declaration cells")
            for occurrence, parameter in annotation_evidence:
                annotation_span = post_source_span(callable_definition, occurrence)
                if annotation_span is None:
                    raise ValueError("admitted annotation class lacks its annotation source cell")
                book.post(CLASS_DECLARATION, declaration_row,
                          book.page(CLASS_DECLARATION).latest(declaration_row), stage=INGESTION,
                          provenance=Derived((callable_cell, annotation_span)), mode=Mode.CONCORD)
                annotation_page = FUNCTION_RETURN_ANNOTATION if parameter == "return" else PARAMETER_ANNOTATION
                annotation_row = (callable_span.row[:2] if parameter == "return" else (*callable_span.row[:2], parameter))
                annotation = callable_definition.returns if parameter == "return" else occurrence.annotation
                book.post(annotation_page, annotation_row, ast.unparse(annotation), stage=INGESTION,
                          provenance=Derived((callable_cell, annotation_span, declaration_cell)), mode=Mode.CONCORD)
            for field in admitted_schema.get("attributes", ()):
                field_row = (*declaration_row, field["name"])
                field_cell = book.latest_ref(CLASS_FIELD_DECLARATION, field_row)
                if field_cell is not None:
                    book.post(CLASS_FIELD_DECLARATION, field_row,
                              book.page(CLASS_FIELD_DECLARATION).latest(field_row), stage=INGESTION,
                              provenance=Derived((declaration_cell,)), mode=Mode.CONCORD)
        for method in definition.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if method.returns is None:
                continue
            method_span = post_source_span(definition, method)
            if method_span is None:
                continue
            book.post(
                METHOD_RETURN_ANNOTATION,
                (
                    str(getattr(referenced, "__module__", "")),
                    str(class_identity), str(method.name),
                ),
                ast.unparse(method.returns),
                stage=INGESTION,
                provenance=Derived(tuple(
                    cell for cell in (class_cell, method_span)
                    if cell is not None
                )),
                mode=Mode.CONCORD,
            )
        # Program: ``CanonicalHuffmanTable.encode_codewords`` returns the
        # annotated ``HuffmanCodewords`` dataclass, then ``compact_codewords``
        # reads its tensor fields.  Wrong record: callable-only annotation
        # admission posted the semantic return annotation and field reference
        # classes but suppressed the declaration shell.  The existing source
        # record-schema publisher consequently had no exact ClassDef from
        # which to publish ``source_record_view_schema``; the constructor,
        # returned value and downstream formal could not share one record.
        # Rule: an exact admitted callable annotation carries the same
        # declaration-only shell as a field-API reference.  The fragment's
        # ``_python_source_identity`` joins the incumbent class declaration;
        # it admits no method body and creates no second record mechanism.
        if referenced not in field_api_references and not annotation_evidence:
            continue
        shell = declaration_shell(referenced, definition)
        if shell is None:
            continue
        shells.append(shell)
    return tuple(shells)


def instance_attribute_slot(attributes, attribute_name):
    """The deterministic instance-storage slot for one class field, or ``None``.

    ``attributes`` is a ``class_schema["attributes"]``-shaped sequence (see
    ``_class_schema_from_ast``): each item has ``name``/``storage``, in
    source declaration order.  Every ``storage == "instance"`` attribute
    gets the next integer, in that order -- the single authoritative
    computation both ``build_class_navigation_table``
    (``shell_reference_tables.py``) and ingestion-time attribute-operator
    construction (``topological_reducer.py``'s ``bind_target``/
    ``resolve_expression``) must share, so a field's real position in its
    class's layout is computed exactly once, not reimplemented twice with
    room to drift.  Returns ``None`` for a class-level or method member --
    those are not instance storage and have no slot.
    """

    slot = 0
    for attribute in attributes:
        if str(attribute["storage"]) != "instance":
            continue
        if str(attribute["name"]) == attribute_name:
            return slot
        slot += 1
    return None


_SOURCE_DEFINITION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _source_span_path(owner_definition, node):
    """The AST field path from ``owner_definition`` to ``node`` (plan 60,
    section 1.3): ``((field, index), ...)`` over ``ast.iter_fields``, index
    ``-1`` for a non-list field, ``()`` for the definition itself; ``None``
    when ``node`` is not under the owner.  Nested definitions own their own
    nodes and are not descended into.  A transient walk: ``id()`` never
    reaches a row."""

    if node is owner_definition:
        return ()
    pending = [(owner_definition, ())]
    while pending:
        current, path = pending.pop()
        for field_name, value in ast.iter_fields(current):
            if isinstance(value, list):
                children = tuple(
                    (item, (*path, (field_name, index)))
                    for index, item in enumerate(value)
                    if isinstance(item, ast.AST)
                )
            elif isinstance(value, ast.AST):
                children = ((value, (*path, (field_name, -1))),)
            else:
                continue
            for child, child_path in children:
                if child is node:
                    return child_path
                if not isinstance(child, _SOURCE_DEFINITION_TYPES):
                    pending.append((child, child_path))
    return None


def source_span_row(owner_definition, node):
    """The ``source_span`` row ``(module, qualname, path)`` of ``node``.

    With an owner definition the path is read from the tree as it is now
    (pursuit rewrites bodies; a stamp made earlier may be stale).  Without
    one, or when the node is not under the owner, the row the owner visitor
    stamped (``_turing_source_span_row``) is the answer.  ``None`` when the
    node has neither: a synthesized node that is no source construct.
    """

    stamped = getattr(node, "_turing_source_span_row", None)
    if owner_definition is None:
        return stamped
    identity = _source_definition_identity(owner_definition)
    if identity is None:
        return stamped
    path = _source_span_path(owner_definition, node)
    if path is None:
        return stamped
    return (*identity, path)


def _span_position(node, name):
    """One source position as ``node_description`` records it: -1 when the
    node carries none (``arguments``, an expression context)."""

    value = getattr(node, name, None)
    return -1 if value is None else int(value)


def _span_fact(node):
    from ...compiler.concordance_declarations import SpanFact
    import hashlib

    return SpanFact(
        type(node).__name__,
        _span_position(node, "lineno"),
        _span_position(node, "col_offset"),
        _span_position(node, "end_lineno"),
        _span_position(node, "end_col_offset"),
        hashlib.sha256(
            ast.dump(node, include_attributes=False).encode("utf-8")
        ).hexdigest(),
    )


@dataclass(frozen=True)
class SourceDefinition:
    """The book-independent identity of a declaration that generated source
    derives from: a declared root page, its row and its fact.

    Stamped on AST objects instead of a book cell (edges lane C): AST
    objects outlive books (CPython's operator / context singletons are
    shared by every tree in the process), so a ``Ref`` stored on one points
    into whichever book built it, and a later book derived from a cell it
    does not have.  ``resolve_source_definition`` turns this into the
    CURRENT book's cell."""

    page: Any
    row: tuple
    fact: Any


def resolve_source_definition(item):
    """The current book's cell for ``item``: a ``Ref`` is returned as is (a
    caller's explicit cell in this book); a ``SourceDefinition`` resolves
    to its row's latest cell, posting the NOVEL(INGEST_SOURCE) root here
    when this book does not have it yet (the same row and fact every book
    posts for that declaration)."""

    if not isinstance(item, SourceDefinition):
        return item
    from ...compiler.concordance_declarations import INGESTION, INGEST_SOURCE
    from ...compiler.identity_concordance import (
        Mode, Novel, current_identity_book,
    )

    book = current_identity_book()
    cell = book.latest_ref(item.page, item.row)
    if cell is not None:
        return cell
    return book.post(
        item.page, item.row, item.fact, stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
    )


def stamp_generated_source_cells(tree, source_cells):
    """Stamp generated source with the declarations it was generated from.

    ``source_cells``: top-level definition name -> its ``SourceDefinition``.
    Every node of that definition carries its declaration, the module all of
    them, and ``post_source_span`` derives the spans from them.  ``None`` or
    empty: authored source, whose spans are roots.

    Program: ``_build_backward_rule_process_graph`` ran
    ``ingest_exception_syntax`` before ``build_from_ast`` stamped these, and
    that pass posts every definition's own span.  Wrong record: the
    ``unbroadcast`` definition span ``('<string:...>', 'unbroadcast', ())``
    was minted NOVEL(INGEST_SOURCE) while its body spans derived from the
    ``backward_rule_definition`` root, so the definition's declaration was
    unreachable from its identity.  Rule: a caller that posts spans before
    ``build_from_ast`` stamps the tree first, with this one function.
    """

    if source_cells:
        for statement in getattr(tree, "body", ()):
            cell = source_cells.get(getattr(statement, "name", None))
            if cell is None:
                continue
            for descendant in ast.walk(statement):
                descendant._turing_source_cells = (cell,)
        tree._turing_source_cells = tuple(dict.fromkeys(
            source_cells.values()
        ))
        tree._turing_source_cells_by_name = dict(source_cells)
    else:
        tree._turing_source_cells = ()
        tree._turing_source_cells_by_name = None


def post_source_span(owner_definition, node, *, stage=None, source_cells=None):
    """Post ``node``'s ``source_span`` root and return its cell (plan 60, 1.5).

    The root is ``Novel(INGEST_SOURCE, ())``: a source construct mints no
    id, its identity IS its row.  The first post of a row owns it; a later
    post with the same fact is the no-op that re-records the origin.  A
    later post with a DIFFERENT fact (the tree was rewritten between two
    stages -- pursuit's fold lowering, the walrus hoist, the ellipsis
    expansion -- so the construct at this path now has other content or
    positions) is a revision of the root with the posting stage, never a
    second row: the row is the construct, the fact is what it says now.
    Returns ``None`` when ``node`` has no row (see ``source_span_row``).

    Source the compiler generated from declarations already on the book
    (the BACKWARD_RULES text) is no root: ``source_cells`` -- given here or
    stamped on the node by ``build_from_ast(source_cells=...)`` -- are the
    declaration cells it was generated from, and the span is DERIVED from
    them (a revision also from the span cell it rewrites).  ``None``, the
    default, is an authored file: the span is the root, as above.
    """

    from ...compiler.concordance_declarations import (
        INGESTION, INGEST_SOURCE, SOURCE_SPAN,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, Novel, current_identity_book,
    )

    row = source_span_row(owner_definition, node)
    if row is None:
        return None
    if source_cells is None:
        # A node a rewrite made inside a generated definition (an annotation
        # normalizer's new BinOp) carries no stamp; its row is keyed by that
        # owner definition, so the owner's declaration cell is its source.
        source_cells = getattr(node, "_turing_source_cells", None) or getattr(
            owner_definition, "_turing_source_cells", None,
        )
    book = current_identity_book()
    if source_cells:
        source_cells = tuple(
            resolve_source_definition(item) for item in source_cells
        )
    fact = _span_fact(node)
    latest = book.latest_ref(SOURCE_SPAN, row)
    if latest is not None:
        page = book.page(SOURCE_SPAN)
        if page.latest(row) == fact:
            return latest
        mode = Mode.REVISE
    else:
        mode = Mode.CONCORD
    if source_cells:
        provenance = Derived((
            *source_cells, *(() if latest is None else (latest,)),
        ))
    else:
        provenance = Novel(INGEST_SOURCE, ())
    return book.post(
        SOURCE_SPAN, row, fact,
        stage=INGESTION if stage is None else stage,
        provenance=provenance, mode=mode,
    )


def remember_authored_attribute_stores(tree, *, module_name=None):
    """Retain original attribute targets before normalizers move statements."""
    from ...compiler.concordance_declarations import INGESTION, SOURCE_AUTHORED_ATTRIBUTE_STORE
    from ...compiler.identity_concordance import Derived, Mode, current_identity_book

    _annotate_visual_source_owners(tree, module_name=module_name)
    book = current_identity_book()
    for definition in ast.walk(tree):
        if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        owner = _source_definition_identity(definition)
        stores = tuple(node for node in ast.walk(definition)
                       if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                       and getattr(node, "_turing_source_span_row", ())[:2] == owner)
        if not stores:
            continue
        owner_digest = _span_fact(definition).dump_sha256
        for node in stores:
            span = post_source_span(None, node)
            if span is None:
                continue
            row = (*owner, owner_digest, span.row[2])
            node._turing_authored_attribute_store = book.post(
                SOURCE_AUTHORED_ATTRIBUTE_STORE, row, _span_fact(node).dump_sha256,
                stage=INGESTION, provenance=Derived((span,)), mode=Mode.CONCORD,
            )


def authored_attribute_store(book, node, owner=None):
    """Read the same authored target from a normalized or separately parsed view."""
    from ...compiler.concordance_declarations import SOURCE_AUTHORED_ATTRIBUTE_STORE

    if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Store):
        return None
    span = source_span_row(owner, node)
    if span is None:
        return None
    store = getattr(node, "_turing_authored_attribute_store", None)
    if store is None and owner is not None:
        store = book.latest_ref(SOURCE_AUTHORED_ATTRIBUTE_STORE, (*span[:2], _span_fact(owner).dump_sha256, span[2]))
    if (store is not None and store.row[:2] == span[:2]
            and book.latest_ref(SOURCE_AUTHORED_ATTRIBUTE_STORE, store.row) == store
            and book.page(store.page).cell(store.row, store.column) == _span_fact(node).dump_sha256):
        return store
    return None


def post_source_future_imports(tree):
    """Publish Python's module-wide directives from their authored preamble."""
    from ...compiler.concordance_declarations import INGESTION, SOURCE_MODULE_FUTURE_FEATURE
    from ...compiler.identity_concordance import Derived, Mode, current_identity_book

    module = _source_definition_identity(tree)
    if not isinstance(tree, ast.Module) or module is None:
        return
    book = current_identity_book()
    for index, statement in enumerate(tree.body):
        if (index == 0 and isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Constant) and type(statement.value.value) is str):
            continue
        if not isinstance(statement, ast.ImportFrom) or statement.module != "__future__" or statement.level:
            break
        span = post_source_span(tree, statement)
        if span is None:
            continue
        for feature in statement.names:
            row = (module[0], feature.name)
            if book.latest_ref(SOURCE_MODULE_FUTURE_FEATURE, row) is None:
                book.post(SOURCE_MODULE_FUTURE_FEATURE, row, span, stage=INGESTION,
                          provenance=Derived((span,)), mode=Mode.CONCORD)


def post_source_parameter_defaults(function):
    """Publish literal defaults from the exact authored signature, not its body."""

    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return
    from ...compiler.concordance_declarations import (
        INGESTION, SOURCE_PARAMETER_DEFAULT, SpecializationFact,
        SpecializationSource,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )
    from .python_special_cases import is_python_static_literal

    arguments = function.args
    positional = (*arguments.posonlyargs, *arguments.args)
    for parameter, expression in (
        *zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults),
        *zip(arguments.kwonlyargs, arguments.kw_defaults),
    ):
        # kw_defaults uses Python None for a required parameter; an authored
        # default None is ast.Constant(None) and is retained below.
        if expression is None:
            continue
        try:
            value = ast.literal_eval(expression)
        except (ValueError, TypeError):
            continue
        if not is_python_static_literal(value):
            continue
        definition_cell = post_source_span(function, function)
        parameter_cell = post_source_span(function, parameter)
        default_cell = post_source_span(function, expression)
        if any(cell is None for cell in (definition_cell, parameter_cell, default_cell)):
            raise ValueError("authored parameter default has no exact source occurrence")
        scope = tuple(definition_cell.row if isinstance(function, ast.Lambda)
                      else definition_cell.row[:2])
        # creation.zeros declares dtype=None even if its Try body cannot yet
        # be lowered. Defaults belong to source declaration ingestion, so
        # consumers can prove omission without compiling that function body.
        book = current_identity_book()
        row = (scope, str(parameter.arg))
        fact = SpecializationFact(value, SpecializationSource.DEFAULT)
        sources = (definition_cell, parameter_cell, default_cell)
        previous = book.latest_ref(SOURCE_PARAMETER_DEFAULT, row)
        mode = Mode.CONCORD
        if previous is not None and book.page(SOURCE_PARAMETER_DEFAULT).latest(row) == fact:
            # A body rewrite revises the FunctionDef span, not its default.
            # CONCORD would append that fourth span to the old receipt. Keep
            # a new exact triple and the old receipt as history instead.
            from ...compiler.concordance_declarations import SOURCE_SPAN
            old_spans = tuple(c for c, _ in book.edges_into(previous)
                              if c.page == SOURCE_SPAN)
            if set(old_spans) == set(sources):
                continue
            old_rows = {(c.page, c.row) for c in old_spans}
            if old_rows != {(c.page, c.row) for c in sources} or any(
                c.column < old.column for c in sources for old in old_spans
                if (c.page, c.row) == (old.page, old.row)
            ):
                raise ValueError("authored parameter default changed source occurrence")
            sources = (*sources, previous)
            mode = Mode.REVISE
        # A different default fact still uses CONCORD and refuses disagreement.
        book.post(
            SOURCE_PARAMETER_DEFAULT, row, fact,
            stage=INGESTION, provenance=Derived(sources), mode=mode,
        )


def ingest_callable_signature_by_reference(target):
    """Ingest an intrinsic's authored signature without pursuing its body.

    The public function can be wrapped.  Its static symbol names the public
    callable, while the source AST belongs to the final ``__wrapped__``
    function.  Record every direct wrapper link by its declared identity and
    code digest so one equal module/qualname never substitutes for another.
    """

    bound_class_method = inspect.ismethod(target) and isinstance(target.__self__, type)
    function = target.__func__ if bound_class_method else target
    if not inspect.isfunction(function):
        return None
    from ...common.tensors.topological_reducer import (
        _static_symbol_definition_cell,
    )
    from ...compiler.concordance_declarations import (
        INGESTION, SOURCE_CALLABLE_SIGNATURE, SOURCE_PARAMETER_DEFAULT,
        STATIC_SYMBOL_DEFINITION, SpecializationFact,
        SpecializationSource,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    chain = []
    seen = set()
    current = function
    while True:
        if not inspect.isfunction(current) or id(current) in seen:
            return None
        seen.add(id(current))
        code = getattr(current, "__code__", None)
        if not isinstance(code, types.CodeType):
            return None
        digest = hashlib.sha256(
            code.co_code + repr(tuple(code.co_names)).encode("utf-8")
        ).hexdigest()
        chain.append((
            str(getattr(current, "__module__", "")),
            str(getattr(current, "__qualname__", "")), digest,
        ))
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is None:
            break
        current = wrapped

    symbol = _static_symbol_definition_cell(target)
    if symbol is None or symbol.page != STATIC_SYMBOL_DEFINITION:
        return None
    book = current_identity_book()
    symbol_fact = book.page(STATIC_SYMBOL_DEFINITION).cell(
        symbol.row, symbol.column,
    )
    if symbol_fact.digest != chain[0][2]:
        return None
    definition = _source_ast_definition(current)
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    definition._turing_source_module = chain[-1][0]
    definition._turing_source_qualname = chain[-1][1]
    _annotate_visual_source_owners(definition, module_name=chain[-1][0])
    definition_cell = post_source_span(definition, definition)
    if definition_cell is None or definition_cell.row[:2] != chain[-1][:2]:
        return None
    post_source_parameter_defaults(definition)

    arguments = [
        *((argument, "POSITIONAL_ONLY")
          for argument in definition.args.posonlyargs),
        *((argument, "POSITIONAL_OR_KEYWORD")
          for argument in definition.args.args),
    ]
    if definition.args.vararg is not None:
        arguments.append((definition.args.vararg, "VAR_POSITIONAL"))
    arguments.extend(
        (argument, "KEYWORD_ONLY")
        for argument in definition.args.kwonlyargs
    )
    if definition.args.kwarg is not None:
        arguments.append((definition.args.kwarg, "VAR_KEYWORD"))
    if bound_class_method and arguments and arguments[0][1] in {
        "POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD",
    }:
        # The static symbol records the class receiver. Its bound signature
        # starts with the first caller-supplied argument.
        arguments = arguments[1:]
    try:
        public_parameters = tuple(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return None
    if len(public_parameters) != len(arguments):
        return None
    default_scope = tuple(definition_cell.row[:2])
    formal_schema = []
    causes = [symbol, definition_cell]
    for index, ((argument, kind), public) in enumerate(
        zip(arguments, public_parameters, strict=True)
    ):
        if (public.name != argument.arg or public.kind.name != kind):
            return None
        argument_cell = post_source_span(definition, argument)
        if argument_cell is None:
            return None
        causes.append(argument_cell)
        default = book.latest_ref(
            SOURCE_PARAMETER_DEFAULT, (default_scope, str(argument.arg)),
        )
        if public.default is not inspect.Parameter.empty and default is None:
            return None
        if default is not None:
            if public.default is inspect.Parameter.empty:
                return None
            if book.page(SOURCE_PARAMETER_DEFAULT).cell(
                default.row, default.column,
            ) != SpecializationFact(
                public.default, SpecializationSource.DEFAULT,
            ):
                return None
            causes.append(default)
        formal_schema.append((
            str(argument.arg), kind,
            index if kind in {"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"}
            else None,
            default,
        ))
    signature_cell = book.post(
        SOURCE_CALLABLE_SIGNATURE, (symbol,),
        (definition_cell, tuple(chain), tuple(formal_schema)),
        stage=INGESTION, provenance=Derived(tuple(dict.fromkeys(causes))),
        mode=Mode.CONCORD,
    )
    # Intrinsic admission retains the public wrapper chain but does not pursue
    # the callable body. Its authored return class still belongs to that
    # callable's declared API, through the same source declaration path used
    # for pursued callables.
    _source_owner_annotation_declaration_shells(
        current, source_definition=definition,
    )
    return signature_cell


def _source_enum_declaration(definition):
    """Return the authored Enum base and literal members, if complete.

    This is the one source-syntax reader used by both declaration ingestion
    and ProgramABI.  Enum annotations are resident integer values; they are
    not nested record handles merely because their declaration is a ClassDef.
    """

    enum_base = next((
        base_identity
        for base in definition.bases
        if (base_identity := _ast_qualified_name(base)) is not None
        and base_identity.rsplit(".", 1)[-1] in {"Enum", "IntEnum"}
    ), None)
    if enum_base is None:
        return None
    members = tuple(
        (str(member.targets[0].id), member.value.value, member)
        for member in definition.body
        if isinstance(member, ast.Assign)
        and len(member.targets) == 1
        and isinstance(member.targets[0], ast.Name)
        and isinstance(member.value, ast.Constant)
        and isinstance(member.value.value, (str, int))
        and not isinstance(member.value.value, bool)
    )
    return (str(enum_base), members) if members else None


def class_schema_identity(definition):
    """The globally qualified Map IR identity of a source ClassDef."""

    # Map IR's object identity is globally qualified. The declaration rows
    # below use the source span's (module, lexical qualname) separately;
    # joining that module into their class component created Run54's second
    # PackedBitstream field declaration instead of the authored one.
    source_identity = getattr(definition, "_python_source_identity", None)
    return (
        ".".join(part for part in source_identity if part)
        if source_identity is not None
        else getattr(definition, "_turing_source_qualname", definition.name)
    )


def _closed_class_attribute_names(definition):
    """Read the complete namespace of a plain class with literal slots."""
    if definition.bases or definition.keywords or definition.decorator_list:
        return None
    namespace = {}
    for member in definition.body:
        if isinstance(member, ast.Assign) and all(isinstance(t, ast.Name) for t in member.targets):
            bindings = ((target.id, member.value) for target in member.targets)
        elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
            bindings = ((member.target.id, member.value),)
        elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings = ((member.name, None),)
        elif isinstance(member, ast.Expr) and isinstance(member.value, ast.Constant):
            continue
        else:
            return None
        namespace.update(bindings)
    if namespace.keys() & {"__getattr__", "__getattribute__"}:
        return None
    slot_value = namespace.get("__slots__")
    if isinstance(slot_value, ast.Constant) and type(slot_value.value) is str:
        slots = (slot_value.value,)
    elif isinstance(slot_value, (ast.List, ast.Tuple)) and all(
        isinstance(item, ast.Constant) and type(item.value) is str for item in slot_value.elts
    ):
        slots = tuple(item.value for item in slot_value.elts)
    else:
        return None
    if "__dict__" in slots or any(name.startswith("__") and not name.endswith("__") for name in slots):
        return None
    return tuple(sorted(set(namespace) | set(slots)))


def _class_schema_from_ast(definition, *, carried_declarations=False):
    """Record only class syntax already being ingested by ``ProcessGraph``.

    This is descriptive AST metadata: attributes and direct method definitions
    with source-derived program identifiers.  It deliberately does not infer
    execution, data flow, process edges, or a runtime object model.

    The class, each field and each method are also posted on the book
    (``class_declaration`` / ``class_field_declaration`` /
    ``class_method_declaration``, plan 60, section 3.3), DERIVED from the
    ``source_span`` of the ``ClassDef``, of EVERY statement that declared
    the field (the dict keeps the first declaration; the row names all of
    them as cells) and of the method's ``FunctionDef``.  The returned dict
    is the read view; its ``class_node_id`` / ``ast_node_id`` entries are
    the span row keys, not addresses.
    """

    from ...compiler.concordance_declarations import (
        ANNOTATION_DECLARATION, AnnotationFact,
        CLASS_DECLARATION, CLASS_FIELD_DECLARATION, CLASS_METHOD_DECLARATION,
        SOURCE_CLOSED_ATTRIBUTE_NAMES, SOURCE_ENUM_GLYPH_TABLE, SOURCE_FIELD_FACTORY_RESULT, SOURCE_SPAN,
        ClassFact, FieldFact, INGESTION,
        MethodFact, SourceEnumGlyphTable, SourceEnumMember,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    attributes = []
    seen_attributes = set()
    declaring_statements: dict[str, list] = {}
    other_writes = set()

    def add_attribute(name, annotation, storage, statement, owner):
        declaring_statements.setdefault(name, []).append((owner, statement))
        if name in seen_attributes:
            return
        seen_attributes.add(name)
        attributes.append({
            "name": name,
            "identity": f"{definition.name}.{name}",
            "storage": storage,
            "annotation": None if annotation is None else ast.unparse(annotation),
            "permissions": (),
        })

    methods_by_name = {}
    for member in definition.body:
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods_by_name[member.name] = member
    methods = list(methods_by_name.values())
    # Program: ``@dataclass class Acc: total: int`` then ``add(acc, b);
    # return acc.total``, ``add`` storing into ``acc.total``.  Wrong record:
    # the annotated name was posted with class storage, so it had no
    # ``instance_attribute_slot`` and the read after the call was refused
    # (record_stored_by_call), while a class whose ``__init__`` alone names
    # the attribute reloaded through its slot.  Rule: a name the class's own
    # ``__init__`` assigns on its receiver IS instance storage, whether or
    # not the class body also annotates it.  A dataclass has that
    # ``__init__`` once ``_normalize_dataclass_constructor`` wrote it out.
    initializer = methods_by_name.get("__init__")
    initializer_receiver = (
        None if initializer is None else method_receiver_formal(initializer)
    )
    initialized_names = {
        target.attr
        for statement in (
            () if initializer is None else ast.walk(initializer)
        )
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
        for target in (
            statement.targets if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == initializer_receiver
    }

    for member in definition.body:
        if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
            add_attribute(
                member.target.id, member.annotation,
                "instance" if (member.target.id in initialized_names
                               or getattr(member, "_turing_tuple_field_declaration", None) is not None)
                else "class",
                member, definition,
            )
        elif isinstance(member, ast.Assign):
            for target in member.targets:
                if isinstance(target, ast.Name):
                    add_attribute(target.id, None, "class", member, definition)
    for method in methods:
        receiver = method_receiver_formal(method)
        for statement in ast.walk(method):
            if (
                isinstance(statement, ast.Attribute)
                and isinstance(statement.ctx, (ast.Store, ast.Del))
                and isinstance(statement.value, ast.Name)
                and statement.value.id == receiver
            ):
                other_writes.add(statement)
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == receiver
                    ):
                        add_attribute(
                            target.attr, None, "instance", statement, method,
                        )
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == receiver
                ):
                    add_attribute(
                        target.attr,
                        statement.annotation,
                        "instance",
                        statement,
                        method,
                    )
    for writes in declaring_statements.values():
        for _, statement in writes:
            if isinstance(statement, ast.Assign):
                other_writes.difference_update(statement.targets)
            elif isinstance(statement, ast.AnnAssign):
                other_writes.discard(statement.target)
    class_identity = class_schema_identity(definition)
    schema = {
        "class_name": definition.name,
        "class_identity": class_identity,
        "declaration_fragment": bool(getattr(
            definition, "_turing_declaration_fragment", False,
        )),
        # Direct source bases are retained as authored identities.  The
        # exact declaration-to-declaration topology is published after all
        # classes in this source have posted their CLASS_DECLARATION cells;
        # no later type test has to rediscover inheritance from a spelling.
        "bases": tuple(
            identity for base in definition.bases
            if (identity := _ast_qualified_name(base)) is not None
        ),
        "class_node_id": source_span_row(definition, definition),
        "permissions": (),
        "attributes": tuple(attributes),
        "methods": tuple({
            "name": method.name,
            "graph_identity": (
                    ".".join(
                        str(part)
                        for part in (getattr(method, "_python_source_identity", None) or ())
                        if part
                    )
                    or f"{definition.name}.{method.name}"
                ),
            "ast_node_id": source_span_row(definition, method),
            "parameters": tuple(
                argument.arg for argument in (
                    *method.args.posonlyargs,
                    *method.args.args,
                    *method.args.kwonlyargs,
                )
            ),
            "permissions": (),
        } for method in methods),
    }
    class_span = post_source_span(definition, definition)
    if class_span is None:
        return schema
    book = current_identity_book()
    module_name = class_span.row[0]
    declaration_row = tuple(class_span.row[:2])
    class_fact = ClassFact(str(definition.name), ())
    # Where each earlier view of this class was written (its ``class``
    # statement's position); a cut-down view keeps the authored position.
    incumbent_class = book.latest_ref(CLASS_DECLARATION, declaration_row)

    def authored_place(span):
        fact = book.page(SOURCE_SPAN).cell(span.row, span.column)
        return int(fact.lineno), int(fact.col_offset)

    same_authored_class = incumbent_class is not None and {
        authored_place(source)
        for source, _stage in book.edges_into(incumbent_class)
        if source.page == SOURCE_SPAN
    } == {authored_place(class_span)}
    class_cell = book.post(
        CLASS_DECLARATION, declaration_row,
        class_fact,
        stage=INGESTION, provenance=Derived((class_span,)),
        mode=Mode.CONCORD,
    )
    if not carried_declarations and not schema["declaration_fragment"]:
        closed_names = _closed_class_attribute_names(definition)
        if closed_names is not None:
            book.post(
                SOURCE_CLOSED_ATTRIBUTE_NAMES, declaration_row, closed_names,
                stage=INGESTION, provenance=Derived((class_cell, class_span)),
                mode=Mode.CONCORD,
            )
    declaration_cells = []
    for attribute in attributes:
        name = attribute["name"]
        cells = tuple(
            span for span in (
                post_source_span(owner, statement)
                for owner, statement in declaring_statements.get(name, ())
            )
            if span is not None
        )
        if not cells:
            continue
        cells = tuple(dict.fromkeys((
            *cells,
            *(cell for _owner, statement in declaring_statements[name]
              if (cell := getattr(statement, "_turing_tuple_field_declaration", None)) is not None),
        )))
        field_row = (*declaration_row, str(name))
        field_fact = FieldFact(
            str(attribute["storage"]),
            str(attribute["annotation"] or ""),
            tuple(attribute["permissions"]),
        )
        incumbent_cell = book.latest_ref(
            CLASS_FIELD_DECLARATION, field_row,
        )
        incumbent_fact = (
            None if incumbent_cell is None else
            book.page(CLASS_FIELD_DECLARATION).cell(
                incumbent_cell.row, incumbent_cell.column,
            )
        )
        # A projected dependency ClassDef can retain an ``__init__``
        # assignment after its annotation AST has been narrowed or lowered.
        # The earlier complete-source declaration is authoritative.  An
        # explicit carried-declaration survey consumes that exact cell rather
        # than reinterpreting the projected annotation as new source.
        if carried_declarations and isinstance(incumbent_fact, FieldFact):
            field_fact = incumbent_fact
            # CONCORD adds this projected statement's source span to the
            # existing declaration. Citing the target cell itself would
            # create a self-edge rather than prove the carried field.
        mode = Mode.CONCORD
        # Program: ``SSAReferenceEvaluator.run`` compiled as its own unit.
        # Wrong record: the unit's partition keeps the class with ``run``
        # alone, so ``history`` was declared from run's unannotated
        # ``self.history = {...}``; the complete declared source then posted
        # ``__init__``'s ``self.history: dict[int, list[Any]] = {}`` and the
        # row refused the same field as a disagreement.  Rule: when every
        # statement the incumbent was derived from is one of this view's
        # declaring statements, this view is the same declaration seen with
        # more of its statements, and only an annotation the incumbent's
        # statements did not carry may be added (a REVISE from the larger
        # cell set).  The smaller view posted after the larger one reads the
        # incumbent: its own statements are a subset of those the annotation
        # came from.
        # Program: ``EngineCycleSim``, a dataclass whose ``__post_init__``
        # writes ``self._node_conditions: dict = {}`` while ``_step`` writes
        # ``self._node_conditions, self._effects = assess(self)``.  Wrong
        # record: a method's unit is the class cut to that method, so the
        # units of ``_step`` and ``__post_init__`` share no statement of the
        # field, and the second was refused as a disagreement.  Rule: an
        # assignment without an annotation states no type, so between two
        # views of ONE authored class -- its ``class`` statement at one
        # place in its module -- the annotation is the field's, whichever
        # view came first.  Two different annotations still disagree, and so
        # does a class of this name written at another place.
        if (
            not carried_declarations
            and isinstance(incumbent_fact, FieldFact)
            and incumbent_fact != field_fact
            and incumbent_fact.storage == field_fact.storage
            and incumbent_fact.permissions == field_fact.permissions
            and not (incumbent_fact.annotation and field_fact.annotation)
        ):
            incumbent_sources = {
                source.key for source, _stage in book.edges_into(incumbent_cell)
            }
            view_sources = {cell.key for cell in cells}
            if (
                not incumbent_fact.annotation
                and incumbent_sources
                and (same_authored_class or incumbent_sources < view_sources)
            ):
                mode = Mode.REVISE
                # The row names every statement seen to declare the field.
                cells = tuple(dict.fromkeys((
                    *(source for source, _stage
                      in book.edges_into(incumbent_cell)),
                    *cells,
                )))
            elif (
                not field_fact.annotation
                and (same_authored_class or view_sources < incumbent_sources)
            ):
                field_fact = incumbent_fact
        field_declaration = book.post(
            CLASS_FIELD_DECLARATION,
            field_row,
            field_fact,
            stage=INGESTION, provenance=Derived(cells), mode=mode,
        )
        declaration_cells.append(field_declaration)
        for _owner, statement in declaring_statements[name]:
            if (getattr(statement, "_turing_tuple_field_declaration", None) is not None
                    and isinstance(statement.target, ast.Name)):
                book.post(
                    ANNOTATION_DECLARATION, field_row,
                    AnnotationFact(field_fact.annotation, ast.unparse(statement.value)),
                    stage=INGESTION, provenance=Derived((field_declaration,)), mode=Mode.CONCORD,
                )
    for method, entry in zip(methods, schema["methods"]):
        method_span = post_source_span(definition, method)
        if method_span is None:
            continue
        method_row = (*declaration_row, str(method.name))
        method_identity = _source_definition_identity(method)
        if method_identity is None:
            raise ValueError(
                "authored class method lacks its source definition identity"
            )
        # The Run55 CanonicalHuffmanTable.from_code_lengths projection has
        # the same authored method span as the complete ClassDef.  Its Map IR
        # label includes the module, while this declaration row already has
        # a module column.  Keep the method's lexical source identity here.
        method_fact = MethodFact(
            method_identity[1], tuple(entry["parameters"]),
            (
                ast.unparse(method.returns)
                if method.returns is not None else ""
            ),
        )
        method_cells = (method_span,)
        incumbent_cell = book.latest_ref(
            CLASS_METHOD_DECLARATION, method_row,
        )
        incumbent_fact = (
            None if incumbent_cell is None else
            book.page(CLASS_METHOD_DECLARATION).cell(
                incumbent_cell.row, incumbent_cell.column,
            )
        )
        if carried_declarations and isinstance(incumbent_fact, MethodFact):
            method_fact = incumbent_fact
            # The incumbent fact is read, while the projected method span
            # is its additional source; no declaration cites itself.
        declaration_cells.append(book.post(
            CLASS_METHOD_DECLARATION,
            method_row, method_fact,
            stage=INGESTION, provenance=Derived(method_cells),
            mode=Mode.CONCORD,
        ))
    if not carried_declarations and not schema["declaration_fragment"]:
        for attribute in attributes:
            name = attribute["name"]
            if (attribute["annotation"] or attribute["storage"] != "instance"
                    or any(target.attr == name for target in other_writes)):
                continue
            field_row = (*declaration_row, name)
            field_cell = book.latest_ref(CLASS_FIELD_DECLARATION, field_row)
            if field_cell is None:
                continue
            result_types = set()
            sources = [field_cell]
            for owner, statement in declaring_statements[name]:
                call = getattr(statement, "value", None)
                if not (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == method_receiver_formal(owner)):
                    break
                method = methods_by_name.get(call.func.attr)
                if (method is None or not isinstance(method, ast.FunctionDef)
                        or method.decorator_list or method.returns is None):
                    break
                method_cell = book.latest_ref(
                    CLASS_METHOD_DECLARATION, (*declaration_row, method.name),
                )
                if method_cell is None:
                    break
                result = book.page(method_cell.page).cell(method_cell.row, method_cell.column)
                result_types.add(result.return_annotation)
                sources.append(method_cell)
            else:
                if len(result_types) == 1:
                    declaration_cells.append(book.post(
                        SOURCE_FIELD_FACTORY_RESULT, field_row, next(iter(result_types)),
                        stage=INGESTION, provenance=Derived(tuple(dict.fromkeys(sources))),
                        mode=Mode.CONCORD,
                    ))
    enum_declaration = _source_enum_declaration(definition)
    if enum_declaration is not None:
        enum_base, authored_members = enum_declaration
        from ...compiler.string_table import string_token

        enum_members = []
        enum_sources = [class_span]
        for member_identity, authored_value, member in authored_members:
            member_cell = post_source_span(definition, member)
            if member_cell is None:
                continue
            runtime_value = (
                string_token(authored_value)
                if isinstance(authored_value, str)
                else int(authored_value)
            )
            enum_members.append(SourceEnumMember(
                member_identity=member_identity,
                runtime_value=int(runtime_value),
                name_token=int(string_token(member_identity)),
                source_cell=member_cell,
            ))
            enum_sources.append(member_cell)
        if enum_members:
            declaration_cells.append(book.post(
                SOURCE_ENUM_GLYPH_TABLE,
                (module_name, str(class_identity)),
                SourceEnumGlyphTable(
                    enum_identity=str(class_identity),
                    base_identity=str(enum_base),
                    members=tuple(enum_members),
                    value_identities=tuple(sorted({
                        "builtins.str"
                        if isinstance(authored_value, str)
                        else "builtins.int"
                        for _member_identity, authored_value, _member
                        in authored_members
                    })),
                ),
                stage=INGESTION,
                provenance=Derived(tuple(dict.fromkeys(enum_sources))),
                mode=Mode.CONCORD,
            ))
    if declaration_cells:
        # The class cell is the declaration closure, not merely the ClassDef
        # header.  Re-posting the concordant fact records the field/method
        # cells as additional predecessors without creating a competing
        # identity or revision.  A projected class therefore cannot retain
        # its name while cutting away the declarations that define it.
        book.post(
            CLASS_DECLARATION, declaration_row,
            class_fact, stage=INGESTION,
            provenance=Derived((class_span, *declaration_cells)),
            mode=Mode.CONCORD,
        )
    return schema


def _ast_qualified_name(expression):
    """Return a dotted source name without importing or executing it."""

    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        owner = _ast_qualified_name(expression.value)
        return f"{owner}.{expression.attr}" if owner else expression.attr
    return None


def _state_machine_schema_from_ast(definition):
    """Describe an explicitly marked AbstractTensor state-machine class."""

    bases = tuple(
        name
        for base in definition.bases
        if (name := _ast_qualified_name(base)) is not None
    )
    marker = next(
        (
            name for name in bases
            if name.rsplit(".", 1)[-1] == "AbstractTensorStateMachine"
        ),
        None,
    )
    if marker is None:
        return None
    methods = tuple(
        member.name
        for member in definition.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    schema = {
        "class_name": definition.name,
        "identity": definition.name,
        "marker": marker,
        "bases": bases,
        "transition_identity": (
            f"{definition.name}.transition"
            if "transition" in methods
            else None
        ),
        "ast_node_id": source_span_row(definition, definition),
    }
    # The marked class is a declaration DERIVED from its ClassDef span
    # (plan 60, section 3.3); the dict above is its read view.
    class_span = post_source_span(definition, definition)
    if class_span is not None:
        from ...compiler.concordance_declarations import (
            INGESTION, STATE_MACHINE_DECLARATION, StateMachineFact,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        current_identity_book().post(
            STATE_MACHINE_DECLARATION,
            (class_span.row[0], str(definition.name)),
            StateMachineFact(
                str(marker), tuple(bases), schema["transition_identity"],
            ),
            stage=INGESTION, provenance=Derived((class_span,)),
            mode=Mode.CONCORD,
        )
    return schema


def _map_ir_from_ast(tree):
    """Build the map member that accompanies numeric and control IR.

    Empty permission tuples are explicit: AST ingestion has found identities
    but no permission declarations. Policy is not guessed from Python naming
    conventions or method bodies.
    """

    from ...compiler.concordance_declarations import (
        ANNOTATION_DECLARATION, CLASS_DECLARATION, CLASS_SUBTYPE,
        AnnotationFact, INGESTION, canonical_python_type_identity,
        ensure_builtin_class_topology,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    book = current_identity_book()

    def annotation_entry(statement, owner, identity_prefix=None):
        """One annotation dict entry, posted DERIVED from the ``AnnAssign``
        span on ``annotation_declaration`` (plan 60, section 3.3); the
        ``ast_node_id`` is the span row key."""

        entry = {
            "name": statement.target.id,
            **({} if identity_prefix is None else {"identity": (
                f"{identity_prefix}.{statement.target.id}"
                if identity_prefix else statement.target.id
            )}),
            "annotation": ast.unparse(statement.annotation),
            "value": (
                None if statement.value is None
                else ast.unparse(statement.value)
            ),
            "ast_node_id": source_span_row(owner, statement),
        }
        span = post_source_span(owner, statement)
        if span is not None:
            annotation_sources = [span]
            try:
                annotation_expression = ast.parse(
                    entry["annotation"], mode="eval",
                ).body
            except SyntaxError:
                annotation_expression = None
            if annotation_expression is not None:
                for name in dict.fromkeys(
                    node.id for node in ast.walk(annotation_expression)
                    if isinstance(node, ast.Name)
                ):
                    declared_class = book.latest_ref(
                        CLASS_DECLARATION, (span.row[0], str(name)),
                    )
                    if declared_class is not None:
                        annotation_sources.append(declared_class)
            annotation_cell = book.post(
                ANNOTATION_DECLARATION,
                (span.row[0], str(span.row[1]), str(statement.target.id)),
                AnnotationFact(entry["annotation"], entry["value"] or ""),
                stage=INGESTION,
                provenance=Derived(tuple(dict.fromkeys(annotation_sources))),
                mode=Mode.CONCORD,
            )
            if isinstance(owner, ast.ClassDef):
                owner_row = source_span_row(owner, owner)
                class_row = (
                    None if owner_row is None
                    else (owner_row[0], str(owner_row[1]))
                )
                class_fact = (
                    None if class_row is None
                    else book.page(CLASS_DECLARATION).latest(class_row)
                )
                if class_fact is not None:
                    # Class-field annotations are part of the class
                    # declaration closure.  This edge also carries nested
                    # declared types reached through the annotation cell.
                    book.post(
                        CLASS_DECLARATION, class_row, class_fact,
                        stage=INGESTION,
                        provenance=Derived((annotation_cell,)),
                        mode=Mode.CONCORD,
                    )
        return entry

    object_fragments = tuple(
        _class_schema_from_ast(definition)
        for definition in ast.walk(tree)
        if isinstance(definition, ast.ClassDef)
    )
    from ...compiler.source_owned_record_elements import publish_field_sequence_elements
    publish_field_sequence_elements(tree)
    # Recursive pursuit may first retain a declaration-only shell for a
    # method owner's fields and later retain executable methods from that same
    # source ClassDef.  Both views carry the exact class identity and span row;
    # they are one declaration, not two classes.  Join only an explicitly
    # marked declaration fragment.  Two full definitions with one identity
    # remain a hard duplicate-material error.
    objects_by_identity = {}
    object_order = []
    for fragment in object_fragments:
        identity = str(fragment["class_identity"])
        incumbent = objects_by_identity.get(identity)
        if incumbent is None:
            objects_by_identity[identity] = dict(fragment)
            object_order.append(identity)
            continue
        if not (
            bool(incumbent.get("declaration_fragment"))
            or bool(fragment.get("declaration_fragment"))
        ):
            raise ValueError(
                "map IR contains two full class definitions for identity "
                f"{identity!r}"
            )
        for field in (
            "class_name", "class_identity", "bases", "class_node_id",
            "permissions",
        ):
            if incumbent.get(field) != fragment.get(field):
                raise ValueError(
                    "class declaration fragments disagree for identity "
                    f"{identity!r} on {field!r}: "
                    f"{incumbent.get(field)!r} != {fragment.get(field)!r}"
                )

        def join_members(field, key):
            joined = list(incumbent.get(field, ()))
            positions = {key(item): index for index, item in enumerate(joined)}
            for item in fragment.get(field, ()):
                member_key = key(item)
                index = positions.get(member_key)
                if index is None:
                    positions[member_key] = len(joined)
                    joined.append(item)
                elif joined[index] != item:
                    raise ValueError(
                        "class declaration fragments disagree for identity "
                        f"{identity!r} on {field} member {member_key!r}"
                    )
            incumbent[field] = tuple(joined)

        join_members(
            "attributes",
            lambda item: (str(item["name"]), str(item["storage"])),
        )
        join_members("methods", lambda item: str(item["name"]))
        incumbent["declaration_fragment"] = bool(
            incumbent.get("declaration_fragment")
            and fragment.get("declaration_fragment")
        )
    objects = tuple(
        {
            key: value
            for key, value in objects_by_identity[identity].items()
            if key != "declaration_fragment"
        }
        for identity in object_order
    )
    # Publish inheritance only between exact class declaration cells.  A
    # source spelling which does not identify one unique declaration in this
    # module remains unresolved; accepting it by suffix or class name would
    # make isinstance depend on a second, weaker identity system.
    class_page = book.page(CLASS_DECLARATION)
    ensure_builtin_class_topology(book)
    for item in objects:
        span_row = item.get("class_node_id")
        if span_row is None:
            continue
        module_name = span_row[0]
        derived_cell = book.latest_ref(
            CLASS_DECLARATION, tuple(span_row[:2]),
        )
        if derived_cell is None:
            continue
        declared_bases = tuple(item.get("bases") or ())
        for declared_base_identity in declared_bases or ("object",):
            declared_base_identity = str(declared_base_identity)
            base_cell = book.latest_ref(
                CLASS_DECLARATION, (module_name, declared_base_identity),
            )
            derived_identity = ".".join(map(str, derived_cell.row))
            if base_cell is None:
                base_identity = canonical_python_type_identity(
                    declared_base_identity
                )
                if not base_identity.startswith("builtins."):
                    continue
                sources = (derived_cell,)
            else:
                base_identity = ".".join(map(str, base_cell.row))
                sources = (derived_cell, base_cell)
            row = (derived_identity, base_identity)
            if book.page(CLASS_SUBTYPE).latest(row) is not None:
                continue
            book.post(
                CLASS_SUBTYPE, row, row, stage=INGESTION,
                provenance=Derived(sources),
                mode=Mode.CONCORD,
            )
    state_machines = tuple(
        state_machine
        for definition in ast.walk(tree)
        if isinstance(definition, ast.ClassDef)
        if (state_machine := _state_machine_schema_from_ast(definition))
        is not None
    )
    module_annotations = tuple(
        annotation_entry(statement, tree, "")
        for statement in getattr(tree, "body", ())
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
    )
    class_annotations = tuple(
        {
            "class_name": definition.name,
            "members": tuple(
                annotation_entry(statement, definition, definition.name)
                for statement in definition.body
                if isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
            ),
        }
        for definition in getattr(tree, "body", ())
        if isinstance(definition, ast.ClassDef)
    )
    function_annotations = tuple(
        {
            "identity": (
                f"{definition.name}.{function.name}"
                if isinstance(definition, ast.ClassDef)
                else function.name
            ),
            "locals": tuple(
                annotation_entry(statement, function)
                for statement in ast.walk(function)
                if isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
            ),
        }
        for definition in getattr(tree, "body", ())
        for function in (
            (definition,)
            if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
            else tuple(
                member for member in definition.body
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            if isinstance(definition, ast.ClassDef)
            else ()
        )
    )
    # Ingestion ids of the schema statements and of every node under them.
    # These two tuples are the pre-build view; ``build_from_ast`` replaces
    # them with the ``schema_node`` page's rows once ``ensure_node`` has
    # posted them (plan 60, section 3.3 (d)).
    schema_roots = tuple(
        id(statement)
        for statement in getattr(tree, "body", ())
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
    ) + tuple(
        id(statement)
        for definition in getattr(tree, "body", ())
        if isinstance(definition, ast.ClassDef)
        for statement in definition.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
    )
    schema_statements = tuple(
        statement
        for statement in getattr(tree, "body", ())
        if isinstance(statement, ast.AnnAssign)
    ) + tuple(
        statement
        for definition in getattr(tree, "body", ())
        if isinstance(definition, ast.ClassDef)
        for statement in definition.body
        if isinstance(statement, ast.AnnAssign)
    )
    schema_node_ids = tuple(dict.fromkeys(
        id(node)
        for statement in schema_statements
        for node in ast.walk(statement)
    ))
    return {
        "schema": {
            "module": {"annotations": module_annotations},
            "classes": class_annotations,
            "functions": function_annotations,
        },
        "schema_roots": schema_roots,
        "schema_node_ids": schema_node_ids,
        "objects": objects,
        "state_machines": state_machines,
        "graphs": tuple(
            {
                "identity": method["graph_identity"],
                "ast_node_id": method["ast_node_id"],
                "permissions": method["permissions"],
            }
            for object_schema in objects
            for method in object_schema["methods"]
        ),
        "permissions": (),
    }


def _ast_definition_bindings(value, definition=None):
    """Obtain names needed only while recursively discovering source AST."""

    if inspect.ismethod(value):
        value = value.__func__
    module = inspect.getmodule(value)
    bindings = {}
    if inspect.isfunction(value):
        # getclosurevars returns only names actually referenced by this
        # function.  Copying vars(module) here makes unrelated module members
        # look eligible for discovery and destroys lexical ownership.
        closure = inspect.getclosurevars(value)
        bindings.update(closure.builtins)
        bindings.update(closure.globals)
        bindings.update(closure.nonlocals)
        # ``inspect.getclosurevars`` reads the outer code object's names.  A
        # comprehension, generator expression, or lambda has its own nested
        # code object, so a global used only there is absent.  Repository
        # ``_longest_matches`` exposed this with
        # ``[_prefix_hashes(octets, modulus) for modulus in _MODULI]``:
        # ``_MODULI`` reached the outer binding map, while the helper call did
        # not, and source pursuit left an admitted repository function as an
        # external Input.  Nested code constants are the exact lexical
        # evidence for those names.  Select only names present in the
        # function's globals or builtins, preserving the same narrow boundary
        # as getclosurevars rather than copying the module namespace.
        nested_names = set()

        def collect_nested_names(code):
            for constant in code.co_consts:
                if not isinstance(constant, types.CodeType):
                    continue
                nested_names.update(map(str, constant.co_names))
                collect_nested_names(constant)

        collect_nested_names(value.__code__)
        function_globals = getattr(value, "__globals__", {})
        bindings.update({
            name: function_globals[name]
            for name in nested_names
            if name in function_globals
        })
        bindings.update({
            name: vars(builtins)[name]
            for name in nested_names
            if name not in bindings and name in vars(builtins)
        })
        # Signature defaults are evaluated outside the function code object,
        # so a global used only by ``parameter=NAME`` is intentionally absent
        # from getclosurevars().  The pursued definition still contains that
        # authored Name and the reducer must receive its exact defining-module
        # value; otherwise every omitted callsite carries a copied AST object
        # instead of the Python default.  Select only names loaded by default
        # expressions, preserving the same narrow lexical boundary as the
        # bytecode closure above.
        if definition is None:
            definition = _source_ast_definition(value)
        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            default_expressions = (
                *definition.args.defaults,
                *tuple(
                    item for item in definition.args.kw_defaults
                    if item is not None
                ),
            )
            default_names = {
                member.id
                for expression in default_expressions
                for member in ast.walk(expression)
                if isinstance(member, ast.Name)
                and isinstance(member.ctx, ast.Load)
            }
            bindings.update({
                name: function_globals[name]
                for name in default_names
                if name in function_globals
            })
        # Annotation-only names do not appear in function bytecode and are
        # therefore absent from getclosurevars(). They still declare receiver
        # schemas needed to resolve ``parameter.method`` source. Admit only
        # resolved class identities, not the function module wholesale.
        try:
            annotations = inspect.get_annotations(value, eval_str=True)
        except (NameError, TypeError, ValueError):
            annotations = {}
        for annotation in annotations.values():
            if inspect.isclass(annotation):
                bindings.setdefault(str(annotation.__name__), annotation)
        owner = module
        for component in str(value.__qualname__).split(".")[:-1]:
            if component == "<locals>":
                owner = None
                break
            owner = getattr(owner, component, None)
            if owner is None:
                break
        if inspect.isclass(owner):
            if isinstance(
                definition,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                parameters = [
                    *definition.args.posonlyargs,
                    *definition.args.args,
                ]
                if parameters:
                    bindings[parameters[0].arg] = owner
    elif inspect.isclass(value) and module is not None:
        # Ignore a filtered view: all authored methods contribute lexical
        # names. Read the immutable template's name set without copying its
        # statements again for every field lookup. Re-read module values so
        # the cache cannot fix a binding that subsequently changes.
        definition = _source_ast_definition(value, share_body=True)
        referenced_names = () if definition is None else definition._turing_source_loaded_names
        module_bindings = vars(module)
        bindings.update(
            {
                name: module_bindings[name]
                for name in referenced_names
                if name in module_bindings
            }
        )
    return bindings


def _ast_call_argument_bindings(
    call,
    target,
    call_bindings,
    occurrence_policy=None,
):
    """Map resolvable actual source identities onto a callee's formal names."""

    definition = _source_ast_definition(target)
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    parameters = [*definition.args.posonlyargs, *definition.args.args]
    actuals = []
    if isinstance(call.func, ast.Attribute):
        receiver = _resolve_ast_value_reference(call.func.value, call_bindings)
        actuals.append(receiver)
    actuals.extend(
        _resolve_ast_value_reference(argument, call_bindings)
        for argument in call.args
    )
    def source_identity(actual):
        if actual is None or isinstance(actual, _ASTReferenceAlternatives):
            return actual
        if inspect.isclass(actual) or inspect.ismodule(actual):
            return actual
        if occurrence_policy is not None and hasattr(
            occurrence_policy,
            "decide",
        ):
            decision = occurrence_policy.decide(actual)
            if decision.parameters.get("occurrence_pursuit") in {
                "referenced_attributes",
                "source_definition",
            }:
                # This is compile-time lookup context, not a runtime argument.
                # Keeping the watched receiver lets ordinary attribute pursuit
                # follow mutable fields such as Autograd.tape without freezing
                # every Python instance into the generated ABI.
                return actual
        owner = type(actual)
        return owner if _source_ast_definition(owner) is not None else actual

    resolved = {
        parameter.arg: source_identity(actual)
        for parameter, actual in zip(parameters, actuals)
        if actual is not None
    }
    parameter_names = {parameter.arg for parameter in parameters}
    resolved.update(
        {
            keyword.arg: source_identity(value)
            for keyword in call.keywords
            if keyword.arg in parameter_names
            and (
                value := _resolve_ast_value_reference(
                    keyword.value,
                    call_bindings,
                )
            )
            is not None
        }
    )
    return resolved


def _ast_local_constructor_bindings(
    definition, bindings, seen=frozenset(), *, demand=None,
):
    """Recover local storage kinds from annotations, constructors and literals.

    A parameter annotation naming a class is a source-level receiver schema.
    Binding the parameter name to that class for *discovery only* lets an
    ordinary ``receiver.method(...)`` resolve to authored method source.  It
    does not instantiate the class or substitute a Python object into the
    ProcessGraph; runtime storage remains governed by the record/field ABI.

    ``demand`` is the one expression the caller will resolve in these
    bindings.  Only the locals it reads, and the locals their assignments
    read, are recovered: the same statements, in the same order, decide
    each of those names as in the full recovery.
    """

    def lexical_nodes():
        pending = list(reversed(getattr(definition, "body", ())))
        while pending:
            node = pending.pop()
            yield node
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
            ):
                continue
            pending.extend(reversed(tuple(ast.iter_child_nodes(node))))

    # Program: ``EngineCycleSim.step``.  Wrong record: resolving one
    # ``self.<field> = value`` in ``_build_drivetrain`` recovered every local
    # of that method, each local's value resolving further ``self`` fields
    # and their methods' locals in turn: 3,929 method recoveries of 36
    # methods in 90 s, and the source closure never finished.  Rule: a field
    # assignment's value reads only its own names; the locals it needs are
    # those names closed over the assignments that bind them.
    needed = None
    if demand is not None:
        def names(node):
            return {
                child.id for child in ast.walk(node) if isinstance(child, ast.Name)
            }

        def statement_targets(statement):
            targets = (
                statement.targets if isinstance(statement, ast.Assign)
                else (statement.target,)
            )
            return {target.id for target in targets if isinstance(target, ast.Name)}

        assignments = [
            statement for statement in lexical_nodes()
            if isinstance(statement, (ast.Assign, ast.AnnAssign))
        ]
        needed = names(demand)
        grown = True
        while grown:
            grown = False
            for statement in assignments:
                if statement.value is None or not (statement_targets(statement) & needed):
                    continue
                more = names(statement.value) - needed
                if more:
                    needed |= more
                    grown = True

    resolved = dict(bindings)
    # A local recovered for a field's value is the method's own identity
    # fact: read from the book when an earlier field already recovered it,
    # posted when recovered here.
    local_scope = local_page = local_book = None
    if needed is not None:
        method_identity = _source_definition_identity(definition)
        if method_identity is not None:
            from ...compiler.concordance_declarations import (
                PURSUIT, SOURCE_LOCAL_IDENTITY,
            )
            from ...compiler.identity_concordance import (
                Derived, Mode, current_identity_book,
            )

            local_scope = (*method_identity, str(getattr(definition, "lineno", "")))
            local_book = current_identity_book()
            local_page = local_book.page(SOURCE_LOCAL_IDENTITY)
            for name in needed:
                if name not in resolved:
                    incumbent = local_page.latest((local_scope, name))
                    if incumbent is not None:
                        resolved[name] = incumbent
    arguments = getattr(definition, "args", None)
    if arguments is not None:
        parameters = (
            *tuple(getattr(arguments, "posonlyargs", ())),
            *tuple(getattr(arguments, "args", ())),
            *tuple(getattr(arguments, "kwonlyargs", ())),
            *((arguments.vararg,) if arguments.vararg is not None else ()),
            *((arguments.kwarg,) if arguments.kwarg is not None else ()),
        )
        for parameter in parameters:
            annotation = getattr(parameter, "annotation", None)
            if annotation is None or parameter.arg in resolved or (
                needed is not None and parameter.arg not in needed
            ):
                continue
            reference = _resolve_ast_parent_reference(
                annotation, resolved, seen,
            )
            if inspect.isclass(reference):
                resolved[str(parameter.arg)] = reference
    changed = True
    while changed:
        changed = False
        for statement in lexical_nodes():
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            if needed is not None and not (statement_targets(statement) & needed):
                continue
            value = statement.value
            reference = None
            if isinstance(value, ast.List):
                reference = list
            elif isinstance(value, ast.Set):
                reference = set
            elif isinstance(value, ast.Dict):
                reference = dict
            elif isinstance(value, ast.Tuple):
                reference = tuple
            elif value is not None:
                reference = _resolve_ast_value_reference(
                    value, resolved, seen,
                )
            if reference is None:
                continue
            bound = []
            if isinstance(statement, ast.Assign):
                for target_node in statement.targets:
                    if (
                        isinstance(target_node, ast.Name)
                        and target_node.id not in resolved
                    ):
                        resolved[target_node.id] = reference
                        bound.append(target_node.id)
                        changed = True
            elif (
                isinstance(statement.target, ast.Name)
                and statement.target.id not in resolved
            ):
                resolved[statement.target.id] = reference
                bound.append(statement.target.id)
                changed = True
            if local_page is not None and bound:
                span = post_source_span(definition, statement, stage=PURSUIT)
                if span is not None:
                    for name in bound:
                        local_book.post(
                            SOURCE_LOCAL_IDENTITY, (local_scope, name), reference,
                            stage=PURSUIT, provenance=Derived((span,)),
                            mode=Mode.CONCORD,
                        )
    return resolved


def _reducer_facing_bindings(bindings):
    """The static environment the reducer may read: Python values only.

    ``self`` bound to an ``ast.ClassDef`` is how this resolver navigates a
    source-defined class.  The reducer reads ``_python_bindings`` as static
    Python bindings for name resolution and canonicalises every surviving
    one, and an AST node is neither a static value nor serialisable data.
    """

    if not any(isinstance(value, ast.AST) for value in bindings.values()):
        return bindings
    return {
        name: value
        for name, value in bindings.items()
        if not isinstance(value, ast.AST)
    }


_UNRESOLVED_LITERAL = object()


def _resolved_ast_literal(node, bindings):
    """Evaluate only literal structure and previously proven literal names.

    ``ast.literal_eval`` intentionally rejects names.  Module constants often
    organize an immutable table from earlier scalar constants, though, and
    treating that table as a runtime external severs its source semantics at
    every compiled function boundary.  This evaluator remains deliberately
    non-executing: the only calls admitted are the builtin collection
    constructors applied to already-resolved literal structure; there are no
    attributes, subscripts, arbitrary calls, or comprehensions.
    """

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        value = bindings.get(node.id, _UNRESOLVED_LITERAL)
        if (
            value is not _UNRESOLVED_LITERAL
            and is_python_static_literal(value)
        ):
            return value
        return _UNRESOLVED_LITERAL
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = tuple(_resolved_ast_literal(item, bindings) for item in node.elts)
        if any(value is _UNRESOLVED_LITERAL for value in values):
            return _UNRESOLVED_LITERAL
        if isinstance(node, ast.Tuple):
            return values
        if isinstance(node, ast.List):
            return list(values)
        try:
            return set(values)
        except TypeError:
            return _UNRESOLVED_LITERAL
    if isinstance(node, ast.Dict):
        keys = tuple(_resolved_ast_literal(item, bindings) for item in node.keys)
        values = tuple(
            _resolved_ast_literal(item, bindings) for item in node.values
        )
        if any(item is _UNRESOLVED_LITERAL for item in (*keys, *values)):
            return _UNRESOLVED_LITERAL
        try:
            return dict(zip(keys, values))
        except TypeError:
            return _UNRESOLVED_LITERAL
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"tuple", "list", "set", "frozenset", "dict"}
        and not node.keywords
        and len(node.args) <= 1
    ):
        argument = (
            () if not node.args
            else _resolved_ast_literal(node.args[0], bindings)
        )
        if argument is _UNRESOLVED_LITERAL:
            return _UNRESOLVED_LITERAL
        constructor = {
            "tuple": tuple,
            "list": list,
            "set": set,
            "frozenset": frozenset,
            "dict": dict,
        }[node.func.id]
        try:
            return constructor(argument)
        except (TypeError, ValueError):
            return _UNRESOLVED_LITERAL
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"float", "int", "bool"}
        and not node.keywords
        and len(node.args) == 1
        and bindings.get(
            node.func.id, getattr(builtins, node.func.id),
        ) is getattr(builtins, node.func.id)
    ):
        # ``MAGIC, VERSION = float(0x4B505450), 1.0`` (engine_toy
        # ``fab_kpath``, read by ``unpack`` under the fabricator's Nodus
        # Python rows).  Unresolved, ``MAGIC`` was a public Input of
        # ``unpack`` with no class ("region value 0 (input 'MAGIC' in
        # function 'unpack') has no settled dtype") while ``VERSION`` was the
        # constant 1.0.  Rule: a builtin scalar constructor applied to one
        # already-resolved int/float/bool literal is that literal converted;
        # a string or any other operand is left to the ordinary source path.
        argument = _resolved_ast_literal(node.args[0], bindings)
        if argument is _UNRESOLVED_LITERAL or type(argument) not in {
            int, float, bool,
        }:
            return _UNRESOLVED_LITERAL
        try:
            return getattr(builtins, node.func.id)(argument)
        except (ArithmeticError, TypeError, ValueError):
            return _UNRESOLVED_LITERAL
    if isinstance(node, ast.BinOp):
        # ``SERIAL_BITS = (1 << 57) - 1`` (``id_space``) is a literal
        # constant too.  Unresolved, the name became a public Input of every
        # function reading it, with no class, so ``serial_of(...)`` had no
        # result class and ``describe``'s f-string had no formatter.  Only
        # arithmetic over already-resolved int/float/bool literals is
        # evaluated; a shift or power that could not stay small is left
        # unresolved rather than computed.
        left = _resolved_ast_literal(node.left, bindings)
        right = _resolved_ast_literal(node.right, bindings)
        if (
            left is _UNRESOLVED_LITERAL or right is _UNRESOLVED_LITERAL
            or not all(
                type(item) in {int, float, bool} for item in (left, right)
            )
        ):
            return _UNRESOLVED_LITERAL
        operators = {
            ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
            ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
            ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b,
            ast.BitXor: lambda a, b: a ^ b,
            ast.LShift: lambda a, b: a << b, ast.RShift: lambda a, b: a >> b,
            ast.Pow: lambda a, b: a ** b,
        }
        operator = operators.get(type(node.op))
        if operator is None or (
            isinstance(node.op, (ast.LShift, ast.Pow))
            and (not isinstance(right, int) or abs(right) > 256)
        ):
            return _UNRESOLVED_LITERAL
        try:
            return operator(left, right)
        except (ArithmeticError, TypeError, ValueError):
            return _UNRESOLVED_LITERAL
    if isinstance(node, ast.UnaryOp):
        operand = _resolved_ast_literal(node.operand, bindings)
        if operand is _UNRESOLVED_LITERAL:
            return _UNRESOLVED_LITERAL
        try:
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Invert):
                return ~operand
        except TypeError:
            pass
    return _UNRESOLVED_LITERAL


def _import_ast_bindings(tree, bindings, package=None):
    """Make imports and literal module constants visible to source discovery."""

    resolved = dict(bindings)
    # ``ast.walk`` sees every import, guarded ones included: a backend module
    # imported under ``try`` can fail with any error when its library is
    # absent (``torch_backend``: ``torch.Tensor`` on ``torch = None``).  A
    # module that does not import here binds nothing here.
    for statement in ast.walk(tree):
        if isinstance(statement, ast.Import):
            for imported in statement.names:
                try:
                    value = importlib.import_module(imported.name)
                    if imported.asname is None and "." in imported.name:
                        # ``import a.b`` binds the top package ``a``
                        # (issue fe9ac0db); ``import a.b as c`` binds ``b``.
                        value = importlib.import_module(
                            imported.name.split(".")[0]
                        )
                except Exception:
                    continue
                resolved[imported.asname or imported.name.split(".")[0]] = value
        elif isinstance(statement, ast.ImportFrom):
            module_name = (
                "." * int(statement.level)
                + str(statement.module or "")
            )
            try:
                module = importlib.import_module(module_name, package=package)
            except Exception:
                continue
            for imported in statement.names:
                try:
                    resolved[imported.asname or imported.name] = getattr(
                        module,
                        imported.name,
                    )
                except AttributeError:
                    continue
    # A literal module assignment is already a fully reduced compiler fact.
    # Retain it beside imported bindings so function subgraphs can resolve
    # globals such as chunk sizes without executing module code or fabricating
    # a runtime input.
    # Only module assignments are lexical globals.  This helper also receives
    # discovered FunctionDef and ClassDef nodes; treating their local or class
    # assignments as globals lets a class field default (for example
    # ``symbols = None``) shadow a method parameter with the same spelling.
    module_body = tree.body if isinstance(tree, ast.Module) else ()
    # ``freight_lift_control`` (a Nodus Python row) numbers its commands with
    # ``IDLE, UP, DOWN, STOP, RAIL_LOCK = range(5)``.  Assignment
    # normalization spells that ``t = range(5)`` and ``UP = t[1]``; neither
    # was literal structure here, so ``UP`` stayed a public Input of ``step``
    # with no class and no dtype ("region value 3 (input 'UP' in function
    # 'step') has no settled dtype"), while ``= 0, 1, 2, 3, 4`` bound the
    # same five ints.  Rule: the builtin ``range`` over literal ints is
    # immutable literal structure, and its element at a literal position is a
    # literal.  The range itself is held only for those positions and is not
    # published as a binding; nothing is executed but ``range`` itself.
    range_is_builtin = (
        resolved.get("range", builtins.range) is builtins.range
        and not any(
            isinstance(statement, (
                ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
            )) and statement.name == "range"
            for statement in module_body
        )
    )
    literal_ranges: dict[str, range] = {}
    for statement in module_body:
        if isinstance(statement, ast.Assign):
            value_node = statement.value
        elif isinstance(statement, ast.AnnAssign):
            value_node = statement.value
        else:
            continue
        if value_node is None:
            continue
        assigned_names = tuple(
            target.id
            for target in (
                statement.targets if isinstance(statement, ast.Assign)
                else (statement.target,)
            )
            if isinstance(target, ast.Name)
        )
        value = _resolved_ast_literal(value_node, resolved)
        if (
            value is _UNRESOLVED_LITERAL
            and isinstance(value_node, ast.Subscript)
            and isinstance(value_node.value, ast.Name)
            and value_node.value.id in literal_ranges
        ):
            position = _resolved_ast_literal(value_node.slice, resolved)
            if type(position) is int:
                try:
                    value = literal_ranges[value_node.value.id][position]
                except IndexError:
                    value = _UNRESOLVED_LITERAL
        for name in assigned_names:
            literal_ranges.pop(name, None)
        if (
            value is _UNRESOLVED_LITERAL
            and range_is_builtin
            and isinstance(value_node, ast.Call)
            and isinstance(value_node.func, ast.Name)
            and value_node.func.id == "range"
            and not value_node.keywords
            and 1 <= len(value_node.args) <= 3
        ):
            bounds = tuple(
                _resolved_ast_literal(argument, resolved)
                for argument in value_node.args
            )
            if all(type(bound) is int for bound in bounds):
                try:
                    literal_range = range(*bounds)
                except ValueError:
                    literal_range = None
                if literal_range is not None:
                    for name in assigned_names:
                        literal_ranges[name] = literal_range
        if value is _UNRESOLVED_LITERAL:
            continue
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    resolved[target.id] = value
        elif isinstance(statement.target, ast.Name):
            resolved[statement.target.id] = value
    return resolved


def _heat_escape(level: int) -> str:
    """An ANSI truecolor escape that gets warmer and brighter every level
    the upward search climbs -- cool blue at the first pass, through
    yellow, to hot white the deeper it has to go looking for a definition
    this ``while True:`` loop was never given a constant bound to stop at."""

    t = max(0.0, min(level / 8.0, 1.0))
    if t < 0.5:
        u = t / 0.5
        r, g, b = int(70 + u * 185), int(120 + u * 135), int(220 - u * 170)
    else:
        u = (t - 0.5) / 0.5
        r, g, b = 255, int(255 - u * 55) if u < 1 else 255, int(50 + u * 205)
    return f"\x1b[1m\x1b[38;2;{r};{g};{b}m"


_HEAT_RESET = "\x1b[0m"


def _depth_escape(depth: int) -> str:
    """The downward counterpart to ``_heat_escape``: green through cyan to
    violet, deepening (not brightening) the further this descends into a
    just-discovered definition's own nested functions/classes. Cool/violet
    for descent, warm/bright for the upward search -- the two are never
    mistakable for each other even color-blind, because they also use
    different marker glyphs (``v`` vs ``!``)."""

    t = max(0.0, min(depth / 6.0, 1.0))
    if t < 0.5:
        u = t / 0.5
        r, g, b = int(60 + u * 20), int(190 - u * 10), int(110 + u * 110)
    else:
        u = (t - 0.5) / 0.5
        r, g, b = int(80 + u * 120), int(180 - u * 130), int(220 + u * 15)
    return f"\x1b[1m\x1b[38;2;{r};{g};{b}m"


def _safe_repr(value, *, max_length=180):
    if value is None:
        return "None"
    try:
        text = repr(value)
    except Exception as exc:
        return f"<repr-error {exc!r}>"
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text


def _walk_definitions_with_depth(node, depth=1):
    """Yield ``(member, depth)`` for every nested FunctionDef/AsyncFunctionDef
    /ClassDef inside ``node``, depth-first, unlike ``ast.walk`` which gives
    no depth at all. Depth 1 is a direct child definition of ``node``."""

    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield child, depth
            yield from _walk_definitions_with_depth(child, depth + 1)
        else:
            yield from _walk_definitions_with_depth(child, depth)


class _ConsumedGeneratorBreakLowerer(ast.NodeTransformer):
    """Relay breaks owned by one consumed generator across producer loops."""

    def __init__(self, flag_name):
        self.flag_name = str(flag_name)
        self.replaced = 0

    def visit_Break(self, node):
        self.replaced += 1
        mark = ast.copy_location(
            ast.Assign(
                targets=[ast.Name(id=self.flag_name, ctx=ast.Store())],
                value=ast.Constant(value=True),
            ),
            node,
        )
        return [mark, node]

    # A break below any nested loop belongs to that loop, not to the
    # generator consumer being dissolved.  Nested definitions likewise own
    # their control independently and are not part of this lexical rewrite.
    def visit_For(self, node):
        return node

    def visit_AsyncFor(self, node):
        return node

    def visit_While(self, node):
        return node

    def visit_FunctionDef(self, node):
        return node

    def visit_AsyncFunctionDef(self, node):
        return node

    def visit_ClassDef(self, node):
        return node

    def visit_Lambda(self, node):
        return node


def _generator_target_names(target):
    if isinstance(target, ast.Name):
        return (str(target.id),)
    if isinstance(target, (ast.Tuple, ast.List)):
        return tuple(
            name
            for element in target.elts
            for name in _generator_target_names(element)
        )
    if isinstance(target, ast.Starred):
        return _generator_target_names(target.value)
    return ()


class _GeneratorTargetRenamer(ast.NodeTransformer):
    """Give one generator clause's bound names compiler-owned identities."""

    def __init__(self, bindings):
        self.bindings = tuple(bindings)

    def visit_Name(self, node):
        replacement = next((
            renamed
            for authored, renamed in reversed(self.bindings)
            if authored == node.id
        ), None)
        if replacement is None:
            return node
        return ast.copy_location(
            ast.Name(id=replacement, ctx=node.ctx), node,
        )


class _GeneratorExpressionRenamer(ast.NodeTransformer):
    """Resolve generator-local loads without leaking their authored names."""

    def __init__(self, bindings):
        self.bindings = tuple(bindings)

    def _without(self, names):
        names = tuple(map(str, names))
        return _GeneratorExpressionRenamer(tuple(
            binding
            for binding in self.bindings
            if binding[0] not in names
        ))

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load):
            return node
        replacement = next((
            renamed
            for authored, renamed in reversed(self.bindings)
            if authored == node.id
        ), None)
        if replacement is None:
            return node
        return ast.copy_location(
            ast.Name(id=replacement, ctx=node.ctx), node,
        )

    def visit_Lambda(self, node):
        node.args.defaults = [
            self.visit(value) for value in node.args.defaults
        ]
        node.args.kw_defaults = [
            self.visit(value) if value is not None else None
            for value in node.args.kw_defaults
        ]
        bound = tuple(
            argument.arg
            for argument in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
        ) + tuple(
            argument.arg
            for argument in (node.args.vararg, node.args.kwarg)
            if argument is not None
        )
        node.body = self._without(bound).visit(node.body)
        return node

    def _visit_comprehension_expression(self, node):
        active = self
        for generator in node.generators:
            generator.iter = active.visit(generator.iter)
            shadowed = _generator_target_names(generator.target)
            active = active._without(shadowed)
            generator.ifs = [
                active.visit(predicate) for predicate in generator.ifs
            ]
        if isinstance(node, ast.DictComp):
            node.key = active.visit(node.key)
            node.value = active.visit(node.value)
        else:
            node.elt = active.visit(node.elt)
        return node

    def visit_ListComp(self, node):
        return self._visit_comprehension_expression(node)

    def visit_SetComp(self, node):
        return self._visit_comprehension_expression(node)

    def visit_DictComp(self, node):
        return self._visit_comprehension_expression(node)

    def visit_GeneratorExp(self, node):
        return self._visit_comprehension_expression(node)


class _ConsumedGeneratorLoopLowerer(ast.NodeTransformer):
    """Turn a directly consumed synchronous generator into ordinary control.

    ``for result in (expr for item in source if predicate): body`` has no
    need for a runtime generator object: its producer and consumer are one
    lexical control graph.  Every generator clause becomes one nested loop,
    every clause filter guards the clauses beneath it, and the yielded
    expression becomes the consumer-target assignment at the innermost
    point.  This retains lazy left-to-right evaluation without publishing a
    second physical collection.

    A consumer-owned ``continue`` already advances the innermost producer,
    which is exactly the next yielded value.  A consumer-owned ``break`` must
    terminate every producer clause, so multi-clause generators receive one
    compiler-owned relay flag.  Propagating that flag through the enclosing
    producer loops also makes the outer loop's native ``else`` retain the
    authored consumer-loop semantics.
    """

    def __init__(self, reserved_names=()):
        super().__init__()
        self._reserved_names = set(map(str, reserved_names))
        self._next_break_flag = 0
        self._next_local_name = 0

    def _break_flag(self):
        while True:
            candidate = (
                "__turing_consumed_generator_break_"
                f"{self._next_break_flag}"
            )
            self._next_break_flag += 1
            if candidate not in self._reserved_names:
                self._reserved_names.add(candidate)
                return candidate

    def _local_name(self, authored):
        while True:
            candidate = (
                "__turing_generator_local_"
                f"{self._next_local_name}_{authored}"
            )
            self._next_local_name += 1
            if candidate not in self._reserved_names:
                self._reserved_names.add(candidate)
                return candidate

    def visit_For(self, node):
        node = self.generic_visit(node)
        iterator = node.iter
        if not (
            isinstance(iterator, ast.GeneratorExp)
            and iterator.generators
            and not any(
                generator.is_async for generator in iterator.generators
            )
        ):
            return node

        bindings = ()
        clauses = []
        for generator in iterator.generators:
            renamed_iter = _GeneratorExpressionRenamer(bindings).visit(
                copy.deepcopy(generator.iter)
            )
            target_names = _generator_target_names(generator.target)
            authored_names = tuple(
                name
                for index, name in enumerate(target_names)
                if name not in target_names[:index]
            )
            clause_bindings = tuple(
                (name, self._local_name(name)) for name in authored_names
            )
            renamed_target = _GeneratorTargetRenamer(
                clause_bindings
            ).visit(copy.deepcopy(generator.target))
            bindings = (*bindings, *clause_bindings)
            renamed_filters = tuple(
                _GeneratorExpressionRenamer(bindings).visit(
                    copy.deepcopy(predicate)
                )
                for predicate in generator.ifs
            )
            clauses.append((
                renamed_target,
                renamed_iter,
                renamed_filters,
            ))
        renamed_element = _GeneratorExpressionRenamer(bindings).visit(
            copy.deepcopy(iterator.elt)
        )

        assignment = ast.copy_location(
            ast.Assign(targets=[node.target], value=renamed_element),
            iterator.elt,
        )
        leaf_body = [assignment, *node.body]

        break_flag = None
        if len(clauses) > 1:
            candidate = self._break_flag()
            break_lowerer = _ConsumedGeneratorBreakLowerer(candidate)
            lowered_leaf_body = []
            for statement in leaf_body:
                lowered = break_lowerer.visit(statement)
                if isinstance(lowered, list):
                    lowered_leaf_body.extend(lowered)
                else:
                    lowered_leaf_body.append(lowered)
            leaf_body = lowered_leaf_body
            if break_lowerer.replaced:
                break_flag = candidate

        def producer_clause(index):
            target, iterable, predicates = clauses[index]
            if index + 1 == len(clauses):
                body = leaf_body
            else:
                child = producer_clause(index + 1)
                body = [child]
                if break_flag is not None:
                    body.append(ast.copy_location(
                        ast.If(
                            test=ast.Name(
                                id=break_flag, ctx=ast.Load(),
                            ),
                            body=[ast.Break()],
                            orelse=[],
                        ),
                        node,
                    ))
            for predicate in reversed(predicates):
                body = [ast.copy_location(
                    ast.If(test=predicate, body=body, orelse=[]),
                    predicate,
                )]
            return ast.copy_location(
                ast.For(
                    target=target,
                    iter=iterable,
                    body=body,
                    orelse=(node.orelse if index == 0 else []),
                    type_comment=(
                        node.type_comment if index == 0 else None
                    ),
                ),
                node,
            )

        lowered = producer_clause(0)
        if break_flag is None:
            return lowered
        initialize = ast.copy_location(
            ast.Assign(
                targets=[ast.Name(id=break_flag, ctx=ast.Store())],
                value=ast.Constant(value=False),
            ),
            node,
        )
        return [initialize, lowered]


def _lower_consumed_generator_loops(tree):
    reserved_names = tuple(
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    )
    lowered = _ConsumedGeneratorLoopLowerer(reserved_names).visit(tree)
    ast.fix_missing_locations(lowered)
    return lowered


class _ReduceFoldLowerer:
    """Turn ``functools.reduce(f, iterable, initial)`` into a carried loop.

    ``reduce`` is a left fold: ``acc = initial; for item in iterable: acc =
    f(acc, item)``.  That is exactly an authored ``for`` with one carried
    binding, which the reducer and loop composer already lower; the C
    builtin itself has no source and would otherwise end as a native-
    extension boundary.  The fold is hoisted before the statement that
    contains the call and the call is replaced by the accumulator name.

    Only a call whose callee resolves *by identity* to ``functools.reduce``
    in the definition's Python bindings is rewritten.  A two-parameter
    lambda is inlined by renaming its parameters to the accumulator and item
    names (the generator renamer already respects inner shadowing); any other
    callable is called per iteration.  The two-argument form is rewritten
    only when the iterable is a literal tuple/list with at least one element
    (``acc = elts[0]`` over ``elts[1:]``); its general form has no bound
    accumulator before the loop and is left for the reducer to report.
    """

    def __init__(self, reserved_names=()):
        self._reserved_names = set(map(str, reserved_names))
        self._next_local = 0

    def _local_name(self, role):
        while True:
            candidate = f"__turing_reduce_{role}_{self._next_local}"
            self._next_local += 1
            if candidate not in self._reserved_names:
                self._reserved_names.add(candidate)
                return candidate

    @staticmethod
    def _is_reduce(call, bindings):
        import functools

        if not isinstance(call, ast.Call) or call.keywords:
            return False
        if len(call.args) not in {2, 3}:
            return False
        if any(isinstance(argument, ast.Starred) for argument in call.args):
            return False
        try:
            target = _resolve_ast_parent_reference(call.func, bindings)
        except Exception:
            return False
        return target is functools.reduce

    def _fold(self, call, hoisted):
        """Append the fold statements for ``call`` and return its value."""

        function, iterable, *initial = call.args
        accumulator = self._local_name("acc")
        item = self._local_name("item")
        if initial:
            seed = initial[0]
            domain = iterable
        elif isinstance(iterable, (ast.Tuple, ast.List)) and iterable.elts:
            seed = iterable.elts[0]
            domain = ast.copy_location(
                type(iterable)(elts=list(iterable.elts[1:]), ctx=ast.Load()),
                iterable,
            )
        else:
            return None
        if (
            isinstance(function, ast.Lambda)
            and len(function.args.posonlyargs) + len(function.args.args) == 2
            and not function.args.kwonlyargs
            and function.args.vararg is None
            and function.args.kwarg is None
        ):
            parameters = [
                argument.arg
                for argument in (
                    *function.args.posonlyargs, *function.args.args,
                )
            ]
            step_value = _GeneratorExpressionRenamer((
                (parameters[0], accumulator), (parameters[1], item),
            )).visit(copy.deepcopy(function.body))
        else:
            callee = function
            if not isinstance(function, (ast.Name, ast.Attribute)):
                # Evaluate the callable expression once, as Python does.
                callee_name = self._local_name("fn")
                hoisted.append(ast.copy_location(ast.Assign(
                    targets=[ast.Name(id=callee_name, ctx=ast.Store())],
                    value=function,
                ), call))
                callee = ast.Name(id=callee_name, ctx=ast.Load())
            step_value = ast.Call(
                func=copy.deepcopy(callee),
                args=[
                    ast.Name(id=accumulator, ctx=ast.Load()),
                    ast.Name(id=item, ctx=ast.Load()),
                ],
                keywords=[],
            )
        hoisted.append(ast.copy_location(ast.Assign(
            targets=[ast.Name(id=accumulator, ctx=ast.Store())],
            value=seed,
        ), call))
        hoisted.append(ast.copy_location(ast.For(
            target=ast.Name(id=item, ctx=ast.Store()),
            iter=domain,
            body=[ast.copy_location(ast.Assign(
                targets=[ast.Name(id=accumulator, ctx=ast.Store())],
                value=step_value,
            ), call)],
            orelse=[],
        ), call))
        return ast.copy_location(
            ast.Name(id=accumulator, ctx=ast.Load()), call,
        )

    def _rewrite_expression(self, expression, bindings, hoisted):
        lowerer = self

        class Replacer(ast.NodeTransformer):
            # A nested scope evaluates on its own schedule; a fold inside it
            # cannot be hoisted to this statement.
            def _keep(self, node):
                return node

            visit_FunctionDef = visit_AsyncFunctionDef = _keep
            visit_ClassDef = visit_Lambda = _keep
            visit_ListComp = visit_SetComp = _keep
            visit_DictComp = visit_GeneratorExp = _keep

            def visit_Call(self, node):
                node = self.generic_visit(node)
                if not lowerer._is_reduce(node, bindings):
                    return node
                replacement = lowerer._fold(node, hoisted)
                return node if replacement is None else replacement

        return Replacer().visit(expression)

    def _has_other_calls(self, expression, bindings):
        """True when hoisting a fold could reorder another side effect.

        Python evaluates an expression's children left to right, which is
        this tree's pre-order.  Hoisting a fold before the statement keeps
        that order for everything evaluated after the fold and for the
        fold's own ancestors (they consume its value, so they run after it).
        The only hazard is an effectful node -- a call, an eagerly evaluated
        comprehension, an await/yield, a walrus -- that precedes the fold in
        pre-order without containing it.  A fold's own arguments run inside
        the loop and are not reordered.
        """

        hazards = (
            ast.Call, ast.ListComp, ast.SetComp, ast.DictComp, ast.Await,
            ast.Yield, ast.YieldFrom, ast.NamedExpr,
        )
        order = []
        ancestors = {}

        def walk(node, path):
            order.append(node)
            ancestors[id(node)] = path
            if isinstance(node, (
                ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                ast.GeneratorExp,
            )):
                return
            for child in ast.iter_child_nodes(node):
                walk(child, path + (id(node),))

        walk(expression, ())
        folds = [
            node for node in order
            if isinstance(node, ast.Call) and self._is_reduce(node, bindings)
        ]
        for fold in folds:
            fold_ancestors = set(ancestors[id(fold)])
            for node in order:
                if node is fold:
                    break
                if id(node) in fold_ancestors:
                    continue
                if isinstance(node, hazards) and not (
                    isinstance(node, ast.Call)
                    and self._is_reduce(node, bindings)
                ):
                    # Inside an earlier fold's arguments is inside that
                    # fold's loop, hoisted together with it.
                    if any(
                        id(ancestor) in {id(other) for other in folds}
                        for ancestor in (
                            order[index]
                            for index in range(len(order))
                            if id(order[index]) in ancestors[id(node)]
                        )
                    ):
                        continue
                    return True
        return False

    def rewrite_body(self, statements, bindings):
        rewritten = []
        for statement in statements:
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(statement, field, None)
                if isinstance(inner, list) and inner and isinstance(
                    inner[0], ast.stmt,
                ):
                    setattr(
                        statement, field,
                        self.rewrite_body(inner, bindings),
                    )
            for handler in getattr(statement, "handlers", ()) or ():
                handler.body = self.rewrite_body(handler.body, bindings)
            for case in getattr(statement, "cases", ()) or ():
                case.body = self.rewrite_body(case.body, bindings)
            if isinstance(statement, (
                ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return,
                ast.Expr,
            )) and statement.value is not None and any(
                self._is_reduce(node, bindings)
                for node in ast.walk(statement.value)
            ) and not self._has_other_calls(statement.value, bindings):
                hoisted = []
                statement.value = self._rewrite_expression(
                    statement.value, bindings, hoisted,
                )
                rewritten.extend(hoisted)
            rewritten.append(statement)
        return rewritten

    def lower_definition(self, definition, bindings):
        if not isinstance(definition, (
            ast.FunctionDef, ast.AsyncFunctionDef,
        )) or not bindings:
            return
        self._reserved_names.update(
            node.id
            for node in ast.walk(definition)
            if isinstance(node, ast.Name)
        )
        definition.body = self.rewrite_body(definition.body, dict(bindings))
        ast.fix_missing_locations(definition)


def _mark_source_pursuit_active(definition, *, demand):
    """Commit that ``definition`` is part of the program being compiled.

    Row ``(module, qualname)``: the definition's own span row key without
    the path (plan 60, section 3.7); never an address.  The fact is DERIVED
    from ``demand`` -- the cell that made the definition live: the call
    site's span, the class span that admitted a constructor, a
    ``contract_demand`` row, or the module's span when every definition is
    active -- and from the definition's own span.
    """

    from ...compiler.concordance_declarations import (
        PURSUIT, SOURCE_PURSUIT_ACTIVATION,
    )
    from ...compiler.identity_concordance import (
        Derived, Mode, Ref, current_identity_book,
    )

    identity = _source_definition_identity(definition)
    if identity is None:
        source_identity = getattr(definition, "_python_source_identity", None)
        identity = (
            tuple(map(str, source_identity))
            if isinstance(source_identity, tuple) and len(source_identity) == 2
            else ("", str(getattr(definition, "name", "<definition>")))
        )
    row = (str(identity[0]), str(identity[1]))
    book = current_identity_book()
    page = book.page(SOURCE_PURSUIT_ACTIVATION)
    incumbent = page.latest(row)
    if incumbent is not None and incumbent is not True:
        raise ValueError(
            "source pursuit activation concordance disagreement for "
            f"{row!r}: recorded={incumbent!r}, proposed=True"
        )
    span = post_source_span(definition, definition, stage=PURSUIT)
    cells = tuple(
        cell for cell in (demand, span) if isinstance(cell, Ref)
    )
    book.post(
        SOURCE_PURSUIT_ACTIVATION, row, True, stage=PURSUIT,
        provenance=Derived(cells), mode=Mode.CONCORD,
    )
    definition._source_pursuit_active = True


def _is_overload_stub(definition) -> bool:
    return any(
        (isinstance(decorator, ast.Name) and decorator.id == "overload")
        or (
            isinstance(decorator, ast.Attribute)
            and decorator.attr == "overload"
        )
        for decorator in getattr(definition, "decorator_list", ())
    )


class _HeldDefinitions:
    """Identity -> definition, answered by the concordance.

    A definition is HELD when the book has a ``source_definition_concordance``
    row for its ``(module, qualname)``: the row is posted once, DERIVED from
    the definition's own ``source_span`` cell, whether the submitted text
    defines it or pursuit ingested it.  Membership and lookup ask the book
    first; the node handle kept here only lets pursuit reach the AST object
    the book's row stands for, and is never consulted without the row.  Two
    different nodes under one held identity are refused: that is the
    duplicate-material fault, and the refusal names it where it happens.
    """

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], Any] = {}

    @staticmethod
    def _row(identity) -> tuple[str, str]:
        return (str(identity[0]), str(identity[1]))

    def _held(self, identity):
        from ...compiler.concordance_declarations import SOURCE_DEFINITION
        from ...compiler.identity_concordance import current_identity_book

        row = self._row(identity)
        node = self._nodes.get(row)
        if node is None:
            return None
        if current_identity_book().latest_ref(SOURCE_DEFINITION, row) is None:
            return None
        return node

    def __contains__(self, identity) -> bool:
        return self._held(identity) is not None

    def get(self, identity, default=None):
        node = self._held(identity)
        return default if node is None else node

    def __getitem__(self, identity):
        node = self._held(identity)
        if node is None:
            raise KeyError(identity)
        return node

    def __setitem__(self, identity, definition) -> None:
        from ...compiler.concordance_declarations import (
            PURSUIT, SOURCE_DEFINITION,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        row = self._row(identity)
        incumbent = self._nodes.get(row)
        if (
            incumbent is not None and incumbent is not definition
            and getattr(incumbent, "_python_source_identity", None) is None
        ):
            # The incumbent is the submitted text's own definition (pursuit
            # stamps only what it discovers): a second node for it is a live
            # object's source laid over the authored text.  A discovered
            # incumbent may be replaced by the class that contains it.
            raise ValueError(
                f"definition {row!r} is already held by another node; "
                "a second copy of one authored identity is duplicate material"
            )
        span = post_source_span(definition, definition, stage=PURSUIT)
        if span is None:
            raise ValueError(
                f"definition {row!r} has no source span row, so its "
                "provenance cannot be held"
            )
        book = current_identity_book()
        if book.latest_ref(SOURCE_DEFINITION, row) is None:
            book.post(
                SOURCE_DEFINITION, row, type(definition).__name__,
                stage=PURSUIT, provenance=Derived((span,)),
                mode=Mode.CONCORD,
            )
        self._nodes[row] = definition

    def hold_authored(self, identity, definition) -> bool:
        """Hold a definition the submitted text defines.

        Python rebinds a name: of several definitions of one qualified name
        (a redefinition, a property getter and its setter) the LAST is the
        live one, so it replaces the earlier one under the same row.  A
        ``typing.overload`` stub is a signature, not a body, and is not held.
        """

        if _is_overload_stub(definition):
            return False
        row = self._row(identity)
        if self._nodes.get(row) is not None:
            self._nodes[row] = definition
            return True
        self[identity] = definition
        return True


def _lower_declared_property_reads(definition, bindings, policy=None):
    """Expose a statically bound Python property read as its getter call."""
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    from ...compiler.concordance_declarations import (
        CLASS_FIELD_DECLARATION, CLASS_METHOD_DECLARATION, PURSUIT,
        SOURCE_METHOD_RETURN_FIELD_IDENTITY, SOURCE_PROPERTY_FIELD_PROJECTION, SOURCE_PROPERTY_READ,
    )
    from ...compiler.identity_concordance import Derived, Mode, current_identity_book

    formals = {
        parameter.arg: (bindings[parameter.arg], parameter.annotation)
        for parameter in (*definition.args.posonlyargs, *definition.args.args, *definition.args.kwonlyargs)
        if parameter.annotation is not None and inspect.isclass(bindings.get(parameter.arg))
    }
    bindings_count = Counter(
        item.id for statement in definition.body for item in ast.walk(statement)
        if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del))
    )
    book = current_identity_book()
    receivers = {}
    for name, (owner, annotation) in formals.items():
        if name not in bindings_count:
            span = post_source_span(definition, annotation, stage=PURSUIT)
            if span is not None:
                receivers[name] = (owner, (span,))

    def declared_local(statement):
        if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and isinstance(statement.value.func.value, ast.Name)
                and inspect.isclass(bindings.get(statement.value.func.value.id))):
            return
        target, = statement.targets
        if bindings_count[target.id] != 1:
            return
        called = _resolve_ast_parent_reference(statement.value.func, bindings)
        if not inspect.isfunction(called):
            return
        owner = _source_method_return_field_reference(statement.value.func, called, bindings, frozenset())
        if owner is None:
            return
        returned = book.latest_ref(SOURCE_METHOD_RETURN_FIELD_IDENTITY, (called.__module__, called.__qualname__))
        assignment = post_source_span(definition, statement, stage=PURSUIT)
        if returned is not None and assignment is not None:
            receivers[target.id] = (owner, (assignment, returned))

    def projected_field(owner, getter, receipt):
        if (policy is None or not hasattr(policy, "decide")
                or policy.decide(getter).action.value != "ingest_python"
                or inspect.getattr_static(owner, "__getattribute__") is not object.__getattribute__
                or inspect.getattr_static(owner, "__getattr__", None) is not None):
            return None
        source = _source_ast_definition(getter)
        if not isinstance(source, ast.FunctionDef):
            return None
        arguments = source.args
        parameters = (*arguments.posonlyargs, *arguments.args)
        body = source.body[1:] if ast.get_docstring(source) is not None else source.body
        if (len(parameters) != 1 or arguments.kwonlyargs or arguments.vararg or arguments.kwarg
                or len(body) != 1 or not isinstance(body[0], ast.Return)):
            return None
        result = body[0].value
        if (not isinstance(result, ast.Attribute) or not isinstance(result.value, ast.Name)
                or result.value.id != parameters[0].arg):
            return None
        field = book.latest_ref(CLASS_FIELD_DECLARATION, (
            str(owner.__module__), str(owner.__qualname__), result.attr,
        ))
        member = inspect.getattr_static(owner, result.attr, None)
        if field is None or (hasattr(type(member), "__get__")
                             and not isinstance(member, types.MemberDescriptorType)):
            return None
        source._python_source_identity = (str(getter.__module__), str(getter.__qualname__))
        _annotate_visual_source_owners(source)
        returned = post_source_span(source, result, stage=PURSUIT)
        if returned is None:
            return None
        proof = book.post(
            SOURCE_PROPERTY_FIELD_PROJECTION, (receipt,), field, stage=PURSUIT,
            provenance=Derived((receipt, returned, field)), mode=Mode.CONCORD,
        )
        return result.attr, proof

    class Reads(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            return node

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def visit_Call(self, node):
            return node if hasattr(node, "_turing_property_read_cell") else self.generic_visit(node)

        def visit_Attribute(self, node):
            node = self.generic_visit(node)
            if not isinstance(node.ctx, ast.Load) or not isinstance(node.value, ast.Name):
                return node
            receiver = receivers.get(node.value.id)
            if receiver is None:
                return node
            owner, receiver_sources = receiver
            descriptor = inspect.getattr_static(owner, node.attr, None)
            if type(descriptor) is not property or not inspect.isfunction(descriptor.fget):
                return node
            if descriptor.fget.__qualname__ != f"{owner.__qualname__}.{node.attr}":
                return node
            method_row = (str(owner.__module__), str(owner.__qualname__), node.attr)
            method = book.latest_ref(CLASS_METHOD_DECLARATION, method_row)
            if method is None:
                ingest_class_declaration_by_reference(owner)
                method = book.latest_ref(CLASS_METHOD_DECLARATION, method_row)
            occurrence = post_source_span(definition, node, stage=PURSUIT)
            if method is None or occurrence is None:
                return node
            receipt = book.post(
                SOURCE_PROPERTY_READ, (occurrence,), method, stage=PURSUIT,
                provenance=Derived((occurrence, *receiver_sources, method)), mode=Mode.CONCORD,
            )
            projection = projected_field(owner, descriptor.fget, receipt)
            if projection is not None:
                name, proof = projection
                read = ast.copy_location(ast.Attribute(value=node.value, attr=name, ctx=ast.Load()), node)
                read._turing_property_read_cell = proof
                return read
            call = ast.copy_location(ast.Call(func=node, args=[], keywords=[]), node)
            call._turing_property_read_cell = receipt
            return call

    lowerer = Reads()
    rewritten = []
    for statement in definition.body:
        rewritten.append(lowerer.visit(statement))
        declared_local(statement)
    definition.body = rewritten


def _expand_unresolved_ast_parents(
    tree,
    bindings,
    *,
    package=None,
    include=None,
    pursuit_roots=None,
    activation_roots=None,
    dependency_seed_definitions=(),
    latent_dependency_seed_definitions=(),
    tensor_code_references=None,
    source_ast_normalizers=(),
    profile_verbose=False,
    progress=None,
):
    """Discover missing source definitions and return AST parent links.

    The returned definitions are ordinary AST objects.  They are subsequently
    ingested by ``ProcessGraph.build_graph``; no callable is installed in a
    function table or deferred to runtime.

    ``progress``, if given, is called once per node discovered by the
    upward search with one already-colored, already-``!``-decorated line.
    The color and exclamation count both scale with ``pass_index`` -- this
    loop is a genuine ``while True:``, not bounded by any constant depth,
    and each additional pass means the search climbed one level further
    looking for a source definition that was not where the previous pass
    expected it.

    Also returns ``root_bindings`` -- ``bindings`` plus every name this
    call actually resolved via real imports (``_import_ast_bindings``,
    ``importlib.import_module`` against ``package``).  The caller must
    store it back onto ``self.python_bindings`` for later stages (name
    resolution during reduction, ``static_bindings`` in
    ``topological_reducer.py``) to see it -- this function's own use of
    it (discovering additional source definitions) is real but internal,
    and previously never escaped this call at all.
    """

    if isinstance(tree, ast.Module):
        module = tree
    else:
        module = ast.Module(body=[tree], type_ignores=[])
        ast.fix_missing_locations(module)

    def emit(message):
        if profile_verbose:
            print(message, flush=True)
        if progress is not None:
            progress(message)

    # Every node's ``source_span`` row is stamped before pursuit posts
    # anything: the seed definitions' activation rows derive from their own
    # spans (plan 60, section 3.7).  Definitions discovered below are
    # stamped as they are appended.
    _annotate_visual_source_owners(module)
    root_bindings = _import_ast_bindings(module, bindings, package=package)
    # A module-level ``def max``/``class sum`` shadows the builtin of that
    # name, as in Python.  Without its definition here the builtin fallback
    # below bound the name, and the call was classified ``builtins.max``
    # while reduction resolved it to the program's own function.
    for statement in module.body:
        if (
            isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef))
            and hasattr(builtins, statement.name)
        ):
            root_bindings.setdefault(statement.name, statement)
    # Built-ins are ordinary lexical fallback bindings in Python.  Put them
    # through the same source/host-code implementation resolver as imports and
    # globals so a source-less builtin can be decompiled rather than becoming
    # an unexplained callee token later in reduction.
    for builtin_name, builtin_value in vars(builtins).items():
        root_bindings.setdefault(str(builtin_name), builtin_value)
    tensor_code_references = {
        str(name): reference
        for name, reference in dict(tensor_code_references or {}).items()
    }

    def call_target(call, call_bindings):
        """Resolve lexical storage/method identity before tensor references.

        The mapping contains source-code references, not runtime handlers.  Its
        callable is used only long enough to retrieve the referenced AST and
        its definition bindings; the ProcessGraph/FunctionTable owns the body
        after ingestion.
        """

        row_read = getattr(call, "_turing_callable_row_cell", None)
        if row_read is not None:
            from ...compiler.concordance_declarations import SOURCE_CALLABLE_ROW_DISPATCH
            from ...compiler.identity_concordance import current_identity_book

            _, key, ordinal, declaration = current_identity_book().page(
                SOURCE_CALLABLE_ROW_DISPATCH,
            ).cell(row_read.row, row_read.column)
            target = call_bindings.get(call.func.id)
            if not inspect.isfunction(target) or admit_static_callable(target) != declaration:
                raise ValueError(f"static mapping call changed target at key {key!r}, member {ordinal}")
            return target
        property_read = getattr(call, "_turing_property_read_cell", None)
        if property_read is not None:
            from ...compiler.concordance_declarations import SOURCE_PROPERTY_READ
            from ...compiler.identity_concordance import current_identity_book

            method = current_identity_book().page(SOURCE_PROPERTY_READ).cell(
                property_read.row, property_read.column,
            )
            owner = _resolve_ast_parent_reference(call.func.value, call_bindings)
            descriptor = inspect.getattr_static(owner, call.func.attr, None)
            if (
                type(descriptor) is not property
                or not inspect.isfunction(descriptor.fget)
                or (descriptor.fget.__module__, descriptor.fget.__qualname__)
                != (method.row[0], f"{method.row[1]}.{method.row[2]}")
            ):
                raise ValueError(f"property read changed getter after source admission: {method.row!r}")
            return descriptor.fget
        tensor_name = tensor_operation_name(call)
        if (
            tensor_name is not None
            and getattr(call, "_abstract_tensor_frontend_reference", None)
            == tensor_name
        ):
            # ``torch``/``numpy`` qualifiers have already been erased at the
            # AST seam.  Resolving the rewritten free name against Python
            # builtins (notably max/min/abs) would put the concrete frontend
            # back into the program.  A supplied source reference is the
            # implementation; otherwise the canonical op remains a primitive.
            referenced = tensor_code_references.get(str(tensor_name))
            if referenced is not None:
                call._tensor_code_reference = str(tensor_name)
            return referenced

        lexical_target = _resolve_ast_parent_reference(call.func, call_bindings)
        if (
            lexical_target is None
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Call)
        ):
            # Program: ``A(path).load()`` with ``A`` defined in the submitted
            # text.  Wrong record: the receiver is a construction, not a
            # name, so the method resolved to None, was reported
            # "unresolved ... dynamic_or_primitive" and its body (an
            # ``open``/``pickle.load`` scope) was never pursued or given a
            # receipt.  Rule: a construction of a submitted-text class has
            # that class's source identity -- the same identity ``self``
            # carries inside its methods -- so the ``.`` step goes through
            # ``_source_class_field_reference`` exactly as ``self.load()``
            # does.  Dispatch still belongs to the reducer's class table.
            constructed = lexical_definition(
                call.func.value, call_owners.get(id(call)), constructions=True,
            )
            if isinstance(constructed, ast.ClassDef):
                lexical_target = _source_class_field_reference(
                    constructed, call.func.attr, call_bindings, frozenset(),
                )
        if (
            include is not None
            and hasattr(include, "decide")
            and isinstance(call.func, ast.Attribute)
        ):
            occurrence = _resolve_ast_parent_reference(
                call.func.value,
                call_bindings,
            )
            if (
                occurrence is not None
                and not callable(occurrence)
                and not inspect.ismodule(occurrence)
                and not isinstance(occurrence, ast.AST)
            ):
                occurrence_decision = include.decide(occurrence)
                occurrence_mode = occurrence_decision.parameters.get(
                    "occurrence_pursuit"
                )
                if occurrence_mode in {
                    "referenced_attributes",
                    "source_definition",
                }:
                    receipts = list(getattr(
                        call,
                        "_extraction_occurrences",
                        (),
                    ))
                    receipt = occurrence_decision.receipt()
                    if receipt not in receipts:
                        receipts.append(receipt)
                    call._extraction_occurrences = tuple(receipts)
                    if occurrence_mode == "source_definition":
                        admit_occurrence_class(occurrence)
        if (
            lexical_target is not None
            and tensor_name is not None
            and not include_ast_parent_outside_abstract_tensor(lexical_target)
        ):
            # A method resolved on AbstractTensor has reached the canonical
            # operator boundary.  Keep primitive operators as graph
            # operations instead of opening their Python dispatch bodies.
            # Only the catalog's explicit compositional references are source
            # programs (for example linalg.solve).
            # AbstractTensor.zeros reaches this boundary before the later
            # extraction loop.  Keep its exact public wrapper and authored
            # default signature here while the lexical callable is known.
            if include is not None and hasattr(include, "decide"):
                decision = include.decide(lexical_target)
                if decision.action.value == "intrinsic":
                    signature = ingest_callable_signature_by_reference(
                        lexical_target,
                    )
                    if signature is not None:
                        call._intrinsic_signature_cell = signature
                        receipt = decision.receipt()
                        call._extraction_contract = receipt
                        call._intrinsic_admission = (
                            str(tensor_name), receipt, signature,
                        )
            referenced = tensor_code_references.get(str(tensor_name))
            if referenced is not None:
                call._tensor_code_reference = str(tensor_name)
            return referenced
        if lexical_target is not None:
            return lexical_target
        if tensor_name is not None:
            referenced = tensor_code_references.get(str(tensor_name))
            if referenced is not None:
                call._tensor_code_reference = str(tensor_name)
                return referenced
        return None
    # Resolution context belongs to the definition containing a call.  Never
    # merge module globals from one discovered function into another
    # function's namespace: globals are lookup material, not dependency edges.
    node_bindings = {id(member): root_bindings for member in ast.walk(module)}
    definitions = [
        node
        for node in ast.walk(module)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        )
    ]
    # A method of a class defined in the submitted text resolves ``self``
    # and ``cls`` against that ``ast.ClassDef`` -- the source-class identity
    # that ``_source_class_field_reference`` navigates.  A discovered Python
    # class binds them to the class object (below, when it is admitted);
    # this is the same rule for a class that has no object.  Source
    # identity only: nothing is instantiated.
    source_class_of_method = {
        id(member): definition
        for definition in definitions
        if isinstance(definition, ast.ClassDef)
        for member in definition.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    definitions_by_name = {}
    unavailable_identities = set()
    retained_owner_declarations = {
        tuple(map(str, identity))
        for definition in definitions
        for identity in (_source_definition_identity(definition),)
        if isinstance(definition, ast.ClassDef) and identity is not None
    }
    target_definitions = _HeldDefinitions()
    target_bindings = {}

    from ...compiler.concordance_declarations import SOURCE_STATIC_CLOSURE_ENVIRONMENT
    from ...common.tensors.topological_reducer import _static_symbol_definition_cell

    static_closures = {}

    def admits_static_callable(target):
        if include is None:
            return True
        return include.decide(target).ingest_parent if hasattr(include, "decide") else include(target)

    def value_identity(value, active):
        if type(value) in {type(None), bool, int, float, str, bytes}:
            return type(value).__name__, repr(value)
        if type(value) is tuple:
            members = tuple(value_identity(item, active) for item in value)
            if all(item is not None for item in members):
                return "tuple", members
        if inspect.isfunction(value):
            declaration = admit_static_callable(value, active)
            if declaration is not None:
                return "function", declaration
        return None

    def original_callable_identity(target):
        return (
            str(getattr(target, "__module__", "")),
            str(getattr(target, "__qualname__", getattr(target, "__name__", ""))),
        )

    def admit_static_callable(target, active=frozenset()):
        from ...compiler.concordance_declarations import PURSUIT
        from ...compiler.identity_concordance import Derived, Mode, current_identity_book

        if target in active or not admits_static_callable(target):
            return None
        if target in static_closures:
            return static_closures[target][1]
        declaration = _static_symbol_definition_cell(target)
        if not target.__closure__ and target.__name__ != "<lambda>":
            return declaration
        if target.__defaults__ or target.__kwdefaults__ or any(
            instruction.opname in {"STORE_DEREF", "DELETE_DEREF"}
            and instruction.argval in target.__code__.co_freevars
            for instruction in dis.get_instructions(target)
        ):
            return None
        bindings = tuple(
            (name, value_identity(value, active | {target}))
            for name, value in inspect.getclosurevars(target).nonlocals.items()
        )
        if any(value is None for _, value in bindings):
            return None
        body = _source_ast_definition(target, share_body=True, lift_lambda=True)
        if body is None:
            return None
        module_name, qualname = original_callable_identity(target)
        digest = hashlib.sha256(repr((qualname, body.lineno, body.col_offset, bindings)).encode()).hexdigest()
        identity = (module_name, f"{qualname.replace('<lambda>', body.name)}__capture_{digest[:20]}")
        receipt = current_identity_book().post(
            SOURCE_STATIC_CLOSURE_ENVIRONMENT, identity, (declaration, bindings), stage=PURSUIT,
            provenance=Derived((declaration, *(value[1] for _, value in bindings if value[0] == "function"))),
            mode=Mode.CONCORD,
        )
        static_closures[target] = (identity, receipt)
        return receipt

    def pursued_callable_identity(target):
        specialized = static_closures.get(target) if inspect.isfunction(target) else None
        return specialized[0] if specialized is not None else original_callable_identity(target)

    for definition in definitions:
        seed = dict(
            getattr(definition, "_python_bindings", None)
            or root_bindings
        )
        # A declared record parameter is source identity, not a runtime
        # object.  The compiler publishes those exact bindings before
        # pursuit so an unannotated wrapper such as ``world.step()`` can
        # activate the retained method body whose ABI it names.  Keep them
        # separate from ``_python_bindings``: replacing the latter with only
        # parameter facts would discard the definition's lexical globals.
        owner_class = source_class_of_method.get(id(definition))
        if owner_class is not None:
            # Keep a retained external class's defining-module bindings. The
            # owner adds self/cls context; it must not replace the lexical
            # globals already obtained from that class's source module.
            seed = dict(seed)
            seed.setdefault("self", owner_class)
            seed.setdefault("cls", owner_class)
        definition_bindings = _ast_local_constructor_bindings(
            definition,
            seed,
        )
        _lower_declared_property_reads(definition, definition_bindings, include)
        lower_static_callable_rows(definition, definition_bindings, admit_static_callable)
        definition._python_bindings = _reducer_facing_bindings(
            definition_bindings
        )
        for member in ast.walk(definition):
            node_bindings[id(member)] = definition_bindings
        definitions_by_name.setdefault(definition.name, []).append(definition)
        # The submitted text's own definitions are HELD from the start: a
        # call that resolves to one of them finds the book's row, not a
        # second copy fetched from the live object.
        authored_identity = _source_definition_identity(definition)
        if authored_identity is not None and target_definitions.hold_authored(
            authored_identity, definition,
        ):
            target_bindings[tuple(map(str, authored_identity))] = (
                definition_bindings
            )

    started = time.perf_counter()
    def lexical_calls(definition):
        """Calls executed by one definition, excluding nested definitions.

        A nested function/class body is source available to its enclosing
        definition, but it is not executed merely because the enclosing
        definition runs.  Its calls join the worklist only when a reachable
        call admits that nested definition itself.
        """

        calls = []

        class Visitor(ast.NodeVisitor):
            def visit_Call(self, node):
                calls.append(node)
                self.generic_visit(node)

            def visit_FunctionDef(self, node):
                if node is definition:
                    for statement in node.body:
                        self.visit(statement)

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node):
                if node is definition:
                    for statement in node.body:
                        if not isinstance(statement, (
                            ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                        )):
                            self.visit(statement)

            def visit_Lambda(self, node):
                return

        Visitor().visit(definition)
        return tuple(calls)

    def lexical_return_calls(
        definition, *, projected_receiver_writes=False, return_storage_effects=False,
    ):
        """Calls on this definition's local returned-value def-use slice.

        A returned name is not itself the expression that produced the
        result.  Walk it back through local assignments before selecting
        calls, so ``value = helper(); return value`` carries the same source
        dependency as ``return helper()``. A layout demand can also ask
        for sources used by calls that may affect the returned storage.
        The candidates supply source evidence. Graph reduction still needs
        exact call and storage identities to prove an effect.
        """

        value_roots = []
        assignments = []
        receiver = method_receiver_formal(definition) if projected_receiver_writes else None

        class Visitor(ast.NodeVisitor):
            def visit_Return(self, node):
                if not projected_receiver_writes and node.value is not None:
                    value_roots.append(node.value)

            def receiver_write(self, targets, value):
                if (receiver is not None
                        and any(isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == receiver for target in targets)
                        and any(isinstance(member, ast.Subscript) for member in ast.walk(value))):
                    value_roots.append(value)

            def visit_Assign(self, node):
                assignments.append((tuple(node.targets), node.value))
                self.receiver_write(node.targets, node.value)
                self.generic_visit(node)

            def visit_AnnAssign(self, node):
                if node.value is not None:
                    assignments.append(((node.target,), node.value))
                    self.receiver_write((node.target,), node.value)
                self.generic_visit(node)

            def visit_AugAssign(self, node):
                assignments.append(((node.target,), node.value))
                self.generic_visit(node)

            def visit_NamedExpr(self, node):
                assignments.append(((node.target,), node.value))
                self.generic_visit(node)

            def visit_For(self, node):
                assignments.append(((node.target,), node.iter))
                self.generic_visit(node)

            visit_AsyncFor = visit_For

            def visit_FunctionDef(self, node):
                if node is definition:
                    for statement in node.body:
                        self.visit(statement)

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node):
                return

            def visit_Lambda(self, node):
                return

        Visitor().visit(definition)

        required_names = set()
        selected_node_ids = set()

        def select_value(value):
            for member in ast.walk(value):
                selected_node_ids.add(id(member))
                if isinstance(member, ast.Name) and isinstance(
                    member.ctx, ast.Load
                ):
                    required_names.add(member.id)

        for value in value_roots:
            select_value(value)

        calls = lexical_calls(definition)
        if return_storage_effects:
            def storage_names(expression):
                if isinstance(expression, ast.Name):
                    return {expression.id}
                if isinstance(expression, (ast.Attribute, ast.Subscript, ast.Starred)):
                    return storage_names(expression.value)
                if isinstance(expression, (ast.List, ast.Tuple, ast.Set)):
                    components = expression.elts
                elif isinstance(expression, ast.Dict):
                    components = expression.values
                elif isinstance(expression, ast.Call):
                    # A result can carry an argument's storage. The
                    # projected layout must prove that on the reduced graph.
                    components = [*expression.args, *(item.value for item in expression.keywords)]
                    if isinstance(expression.func, ast.Attribute):
                        components.append(expression.func.value)
                else:
                    return set()
                return set().union(*(storage_names(part) for part in components))

            related = set().union(*(storage_names(root) for root in value_roots))
            # Unpacking a factory can place storage and its writer in
            # sibling bindings. Keep the issued group for source discovery
            # until the callee's return and capture rows distinguish them.
            linked = [
                set().union(*(storage_names(target) for target in targets), storage_names(value))
                for targets, value in assignments
            ]
            previous = -1
            while previous != len(related):
                previous = len(related)
                for group in linked:
                    if group & related:
                        related.update(group)
            closures = {
                member.name
                for member, depth in _walk_definitions_with_depth(definition)
                if depth == 1 and isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
                        and item.id in related for item in ast.walk(member))
            }
            for call in calls:
                if storage_names(call) & related or (
                    isinstance(call.func, ast.Name) and call.func.id in related | closures
                ):
                    select_value(call)
            for targets, value in assignments:
                if any(isinstance(target, (ast.Attribute, ast.Subscript))
                       and storage_names(target) & related for target in targets):
                    select_value(value)

        selected_assignments = set()
        changed = True
        while changed:
            changed = False
            for index, (targets, value) in enumerate(assignments):
                if index in selected_assignments:
                    continue
                stored_names = {
                    member.id
                    for target in targets
                    for member in ast.walk(target)
                    if isinstance(member, ast.Name)
                    and isinstance(member.ctx, ast.Store)
                }
                if not stored_names.intersection(required_names):
                    continue
                selected_assignments.add(index)
                before = len(required_names)
                select_value(value)
                changed = changed or len(required_names) != before

        return tuple(
            call for call in calls
            if id(call) in selected_node_ids
        )

    def root_definition(identity):
        # ``<locals>`` is Python's durable lexical-name separator, not an AST
        # definition. Accept the same qualified spelling used by FunctionTable
        # identities so nested authored functions can be pursued as bounded
        # compilation units without renaming or lifting their source.
        parts = tuple(
            part for part in str(identity).split(".")
            if part and part != "<locals>"
        )
        if not parts:
            return None
        candidates = [
            definition for definition in module.body
            if isinstance(definition, (
                ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
            ))
            and definition.name == parts[0]
        ]
        for part in parts[1:]:
            candidates = [
                member
                for candidate in candidates
                for member in getattr(candidate, "body", ())
                if isinstance(member, (
                    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                ))
                and member.name == part
            ]
        return candidates[0] if len(candidates) == 1 else None

    mark_source_pursuit_active = _mark_source_pursuit_active

    roots = tuple(dict.fromkeys(map(str, pursuit_roots or ())))
    requested_activation_roots = tuple(dict.fromkeys(map(
        str, activation_roots or roots,
    )))
    if roots:
        root_definitions = tuple(root_definition(root) for root in roots)
        missing_roots = tuple(
            root for root, definition in zip(roots, root_definitions)
            if definition is None
        )
        if missing_roots:
            raise ValueError(
                "source-pursuit roots are absent or ambiguous: "
                f"{missing_roots!r}"
            )
        pending_calls = deque(
            call
            for definition in root_definitions
            for call in lexical_calls(definition)
        )
        # A retained class body is already present in the graph and its
        active_dependency_calls = tuple(
            call
            for definition in dependency_seed_definitions
            for call in lexical_return_calls(definition)
            if isinstance(call.func, ast.Name)
            and inspect.isfunction(_resolve_ast_parent_reference(
                call.func,
                node_bindings.get(id(call), root_bindings),
            ))
        )
        pending_calls.extend(active_dependency_calls)
        # ``self.method`` edges belong to class dispatch.  The returned-value
        # slice of another ABI record method is nevertheless its public result
        # definition.  Register those source declarations and their exact
        # call edges now, but leave liveness to the ordinary call-reachability
        # fixed point.  Discovery is not execution and must not make every
        # declared record method live merely because its schema is available.
        latent_calls = tuple(
            call
            for definition in latent_dependency_seed_definitions
            for call in lexical_return_calls(definition)
            if isinstance(call.func, ast.Name)
            and all(call is not active for active in active_dependency_calls)
            and inspect.isfunction(_resolve_ast_parent_reference(
                call.func,
                node_bindings.get(id(call), root_bindings),
            ))
        )
        pending_calls.extend(latent_calls)
        latent_call_ids = {id(call) for call in latent_calls}
        active_seed_definitions = root_definitions
    else:
        pending_calls = deque(
            node for node in ast.walk(module) if isinstance(node, ast.Call)
        )
        latent_call_ids = set()
        active_seed_definitions = tuple(definitions)
    layout_call_ids = set()
    layout_slices = set()
    # The demand that makes a seed live: its ``contract_demand`` PURSUIT_ROOT
    # row (posted by ``build_from_ast``), or, when every definition is
    # active, the module's own span (plan 60, section 3.7).
    from ...compiler.concordance_declarations import (
        CONTRACT_DEMAND_PAGE, DemandKind, PURSUIT,
    )
    from ...compiler.identity_concordance import current_identity_book

    pursuit_book = current_identity_book()

    activation_definition_demands = {
        id(definition): root
        for root in requested_activation_roots
        for definition in (root_definition(root),)
        if definition is not None
    }

    def seed_demand(index, definition):
        activation_root = activation_definition_demands.get(id(definition))
        if activation_root is not None:
            demand = pursuit_book.latest_ref(
                CONTRACT_DEMAND_PAGE,
                (DemandKind.PURSUIT_ROOT, activation_root),
            )
            if demand is not None:
                return demand
        if roots:
            # ``pursuit_roots`` can include compiler-retained definitions
            # whose calls are synthesized only after source pursuit.  When
            # the caller supplied the separate activation-root contract,
            # retaining one of those definitions must not derive its
            # activation cell from a PURSUIT_ROOT demand and thereby publish
            # it as a public executable root.
            if activation_roots is None:
                demand = pursuit_book.latest_ref(
                    CONTRACT_DEMAND_PAGE,
                    (DemandKind.PURSUIT_ROOT, roots[index]),
                )
                if demand is not None:
                    return demand
            return post_source_span(definition, definition, stage=PURSUIT)
        return post_source_span(module, module, stage=PURSUIT)

    for index, definition in enumerate(active_seed_definitions):
        mark_source_pursuit_active(
            definition, demand=seed_demand(index, definition),
        )
    all_calls = list(pending_calls)
    call_owners = {}
    for definition in definitions:
        for call in (
            member for member in ast.walk(definition)
            if isinstance(member, ast.Call)
        ):
            call_owners[id(call)] = definition

    def call_demand(call):
        """The span cell of the call that admitted a definition: the demand
        an activation row derives from.  A worklist-only lookup occurrence
        (never inserted into the program) has no span; the owner it was
        made for is the construct that demanded it."""

        owner = call_owners.get(id(call))
        if owner is None:
            owner = module
        span = post_source_span(owner, call, stage=PURSUIT)
        if span is None:
            span = post_source_span(owner, owner, stage=PURSUIT)
        return span
    binding_revisions = {}
    processed_revisions = {}
    activated_definitions = set()
    lexical_parents = {}

    def index_lexical_scopes(root, parent):
        if isinstance(root, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lexical_parents[id(root)] = parent
            parent = root
        for child in ast.iter_child_nodes(root):
            index_lexical_scopes(child, parent)

    index_lexical_scopes(module, module)

    def lexical_definition(call, owner, *, constructions=False):
        """The unique in-scope definition a bare-name call names, or None.

        ``constructions`` also admits a class the submitted text defines: a
        call of its name constructs it (``activate_construction_methods``).
        """
        if not isinstance(call.func, ast.Name):
            return None
        name = call.func.id
        scope = owner or module
        kinds = (
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            if constructions else (ast.FunctionDef, ast.AsyncFunctionDef)
        )
        while scope is not None:
            # Class namespaces are not closures of their methods.
            if not isinstance(scope, ast.ClassDef):
                candidates = [statement for statement in getattr(scope, "body", ())
                              if isinstance(statement, kinds)
                              and statement.name == name]
                pending = list(getattr(scope, "body", ()))
                shadowed = False
                arguments = getattr(scope, "args", None)
                if arguments is not None:
                    shadowed = any(argument.arg == name for argument in (
                        *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                        *((arguments.vararg,) if arguments.vararg else ()),
                        *((arguments.kwarg,) if arguments.kwarg else ()),
                    ))
                while pending:
                    member = pending.pop()
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        if member not in candidates and getattr(member, "name", None) == name:
                            shadowed = True
                        continue
                    if isinstance(member, ast.Name) and isinstance(member.ctx, (ast.Store, ast.Del)) and member.id == name:
                        shadowed = True
                    if isinstance(member, (ast.Import, ast.ImportFrom)) and any(
                        (alias.asname or alias.name.split(".")[0]) == name for alias in member.names
                    ):
                        shadowed = True
                    pending.extend(ast.iter_child_nodes(member))
                if shadowed:
                    return None
                if candidates:
                    return candidates[0] if len(candidates) == 1 else None
            scope = lexical_parents.get(id(scope)) if scope is not module else None
        return None
    work_items = 0
    contract_source_limits = (
        dict(getattr(include, "limits", {}).get("python_source") or {})
        if include is not None else {}
    )
    max_work_items = int(contract_source_limits.get("max_work_items", 0))
    max_dependency_depth = int(
        contract_source_limits.get("max_dependency_depth", 0)
    )
    call_depths = {id(call): 0 for call in pending_calls}
    definition_depths = {id(definition): 0 for definition in definitions}

    def definition_calls(definition):
        return lexical_calls(definition)

    reduce_fold_lowerer = _ReduceFoldLowerer()

    def install_definition_bindings(definition, definition_bindings):
        # Fold ``functools.reduce`` into a carried loop here, before this
        # definition's calls are collected for pursuit, so the C builtin is
        # never enqueued and never becomes a native-extension boundary.
        reduce_fold_lowerer.lower_definition(definition, definition_bindings)
        _lower_declared_property_reads(definition, definition_bindings, include)
        lower_static_callable_rows(definition, definition_bindings, admit_static_callable)
        definition._python_bindings = _reducer_facing_bindings(
            definition_bindings
        )
        aggregate_kinds = dict(
            getattr(definition, "_python_aggregate_binding_kinds", {}) or {}
        )
        aggregate_kinds.update({
            str(name): kind
            for name, value in definition_bindings.items()
            if (kind := _ast_aggregate_kind(value)) is not None
        })
        definition._python_aggregate_binding_kinds = aggregate_kinds
        for member in ast.walk(definition):
            node_bindings[id(member)] = definition_bindings

    static_table_lookups = []

    def static_loop_target_callables(call, owner, call_bindings):
        """Callables a loop-bound call name ranges over, when statically known.

        ``call.func`` must be a Name bound as the target of the ``for`` or
        comprehension that contains the call, and that loop's iterable must
        resolve in ``call_bindings`` to a tuple/list whose every element is a
        plain callable.  Anything less proves nothing and returns ``()``.
        """

        if not isinstance(call.func, ast.Name):
            return ()
        name = call.func.id
        scope = owner or module
        for loop in ast.walk(scope):
            if isinstance(loop, (
                ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp,
            )):
                generators = loop.generators
            elif isinstance(loop, (ast.For, ast.AsyncFor)):
                generators = (loop,)
            else:
                continue
            for generator in generators:
                target = generator.target
                if not (isinstance(target, ast.Name) and target.id == name):
                    continue
                if not any(member is call for member in ast.walk(loop)):
                    continue
                table = _resolve_ast_parent_reference(
                    generator.iter, call_bindings,
                )
                if (
                    isinstance(table, (tuple, list))
                    and table
                    and all(
                        inspect.isfunction(item) or inspect.isbuiltin(item)
                        for item in table
                    )
                ):
                    return tuple(table)
        return ()

    def requeue_definition(definition, *, demand):
        definition_id = id(definition)
        mark_source_pursuit_active(definition, demand=demand)
        activated_definitions.add(definition_id)
        binding_revisions[definition_id] = (
            binding_revisions.get(definition_id, 0) + 1
        )
        calls = definition_calls(definition)
        definition_depth = definition_depths.get(id(definition), 0)
        for call in calls:
            if id(call) in layout_call_ids:
                layout_call_ids.remove(id(call))
                latent_call_ids.discard(id(call))
            call_owners[id(call)] = definition
            call_depths[id(call)] = definition_depth
        all_calls.extend(calls)
        pending_calls.extend(calls)

    def queue_layout_calls(definition, *, projected_receiver_writes=False):
        key = id(definition), projected_receiver_writes
        if key in layout_slices:
            return
        layout_slices.add(key)
        for call in lexical_return_calls(
            definition, projected_receiver_writes=projected_receiver_writes,
            return_storage_effects=not projected_receiver_writes,
        ):
            if (not isinstance(call.func, ast.Name)
                    or not inspect.isfunction(_resolve_ast_parent_reference(
                        call.func, node_bindings.get(id(call), root_bindings),
                    ))):
                continue
            if id(call) in call_owners:
                continue
            # A value dependency of a field write requires a source layout,
            # without making the containing helper an executable root.
            layout_call_ids.add(id(call))
            latent_call_ids.add(id(call))
            call_owners[id(call)] = definition
            call_depths[id(call)] = definition_depths.get(id(definition), 0)
            all_calls.append(call)
            pending_calls.append(call)

    def admit_occurrence_class(instance):
        """Admit one configured live object's class as source/schema context."""

        owner = type(instance)
        identity = (
            str(getattr(owner, "__module__", "")),
            str(getattr(owner, "__qualname__", owner.__name__)),
        )
        if identity in target_definitions:
            return target_definitions[identity]
        definition = _source_ast_definition(owner)
        if not isinstance(definition, ast.ClassDef):
            return None
        definition._python_source_identity = identity
        module.body.append(definition)
        index_lexical_scopes(definition, module)
        _annotate_visual_source_owners(definition)
        admitted = [definition]
        admitted.extend(
            member
            for member, _depth in _walk_definitions_with_depth(definition)
        )
        definitions.extend(admitted)
        for member in admitted:
            definitions_by_name.setdefault(member.name, []).append(member)
            definition_depths[id(member)] = 0

        definition_bindings = _import_ast_bindings(
            definition,
            _ast_definition_bindings(owner),
            package=str(
                getattr(inspect.getmodule(owner), "__package__", "") or ""
            ),
        )
        definition_bindings["self"] = instance
        definition_bindings["cls"] = owner
        definition_bindings = _ast_local_constructor_bindings(
            definition,
            definition_bindings,
        )
        target_definitions[identity] = definition
        target_bindings[identity] = definition_bindings
        install_definition_bindings(definition, definition_bindings)

        for member in definition.body:
            if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            member_target = _class_member_source_target(owner, member)
            if not callable(member_target):
                continue
            member_identity = (
                str(getattr(member_target, "__module__", "")),
                str(getattr(
                    member_target,
                    "__qualname__",
                    getattr(member_target, "__name__", ""),
                )),
            )
            member._python_source_identity = member_identity
            target_definitions[member_identity] = member
            target_bindings[member_identity] = definition_bindings
        return definition

    def activate_construction_methods(class_definition):
        """Constructing a held class demands its construction methods.

        A class pursuit discovers has them activated at discovery; a class
        the submitted text defines is held without being discovered, so the
        same demand is made when a call first constructs it.  The class's
        own span is the demand.
        """

        for member in class_definition.body:
            if not (
                isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and member.name in {"__new__", "__init__"}
            ):
                continue
            member_identity = _source_definition_identity(member)
            if member_identity is None or id(member) in activated_definitions:
                continue
            member_key = tuple(map(str, member_identity))
            constructor_bindings = _ast_local_constructor_bindings(
                member,
                target_bindings.get(member_key)
                or node_bindings.get(id(member), root_bindings),
            )
            target_bindings[member_key] = constructor_bindings
            install_definition_bindings(member, constructor_bindings)
            requeue_definition(
                member,
                demand=post_source_span(
                    class_definition, class_definition, stage=PURSUIT,
                ),
            )

    while pending_calls:
        if max_work_items and work_items >= max_work_items:
            raise RuntimeError(
                "extraction contract python max_work_items exceeded: "
                f"{max_work_items}"
            )
        node = pending_calls.popleft()
        work_items += 1
        call_depth = call_depths.get(id(node), 0)
        call_bindings = node_bindings.get(id(node), root_bindings)
        owner_definition = call_owners.get(id(node))
        revision = binding_revisions.get(
            id(owner_definition) if owner_definition is not None else 0,
            0,
        )
        process_key = (id(node), revision)
        if process_key in processed_revisions:
            continue
        processed_revisions[process_key] = True
        call_bindings = node_bindings.get(id(node), root_bindings)
        target = call_target(node, call_bindings)
        identity_target = target.__func__ if inspect.ismethod(target) else target
        if isinstance(identity_target, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A source-class method call remains dynamically dispatched, but
            # its named method body is still a reachable dependency seed.
            # Visit it now; the reducer later selects the exact class-table
            # callee from the concorded receiver identity.
            if id(identity_target) not in activated_definitions:
                requeue_definition(identity_target, demand=call_demand(node))
            continue
        if not callable(identity_target):
            # Program: the AbstractTensor YoungMan, whose entry calls
            # ``YoungManAlgorithm(...)``, a class only the submitted text
            # defines.  Wrong record: with no Python object the call was
            # "unresolved ... dynamic_or_primitive", so no construction method
            # was ever pursued; every method of the class carried no receipt
            # (its ``open``/``pickle`` calls were never lowered) and stayed
            # inactive, and deployment refused ``define_offsets``' raise
            # status ("process operation did not become control IR").  Rule:
            # a bare-name call of a submitted-text class is a construction,
            # admitted as the resolved branch admits one: the class, then its
            # construction methods.
            definition = lexical_definition(node, owner_definition, constructions=True)
            if definition is not None and id(definition) not in activated_definitions:
                requeue_definition(definition, demand=call_demand(node))
            if isinstance(definition, ast.ClassDef):
                activate_construction_methods(definition)
            for element in static_loop_target_callables(
                node, owner_definition, call_bindings,
            ):
                # ``for f in TABLE: f()`` over a statically bound table calls
                # each element.  Admit every element through the ordinary
                # call path with a lookup occurrence that is only a worklist
                # item (never inserted into the program, never in all_calls),
                # like the dispatcher entry lookups above.
                lookup = ast.copy_location(ast.Call(
                    func=ast.Name(id=element.__name__, ctx=ast.Load()),
                    args=[], keywords=[],
                ), node)
                static_table_lookups.append(lookup)
                node_bindings[id(lookup)] = {
                    **call_bindings, element.__name__: element,
                }
                call_owners[id(lookup)] = owner_definition
                call_depths[id(lookup)] = call_depth
                pending_calls.append(lookup)
            continue
        extraction_decision = (
            include.decide(identity_target)
            if include is not None and hasattr(include, "decide")
            else None
        )
        if extraction_decision is not None:
            node._extraction_contract = extraction_decision.receipt()
        identity_text = ".".join(filter(None, (
            str(getattr(identity_target, "__module__", "")),
            str(getattr(
                identity_target,
                "__qualname__",
                getattr(identity_target, "__name__", ""),
            )),
        )))
        if extraction_decision is None or extraction_decision.action.value != "reject":
            for entry_expression in python_dispatch_entry_expressions(node, identity_text):
                # A dispatcher-held lexical function is a source dependency
                # even though its invocation is implicit in Thread.start().
                # This temporary lookup node is never inserted as a call or
                # executed; the original target argument retains its identity.
                entry_definition = lexical_definition(ast.Call(
                    func=entry_expression, args=[], keywords=[]), owner_definition)
                if entry_definition is not None and id(entry_definition) not in activated_definitions:
                    requeue_definition(
                        entry_definition, demand=call_demand(node),
                    )
        if resolve_python_identity(identity_text) is not None:
            # A declared graph-native identity is already a complete lowering
            # decision.  Retain its extraction receipt on this occurrence,
            # but do not also ingest and call the Python implementation body.
            # Doing both leaves two competing producers for one authored call
            # and makes the helper's constructor/backend internals part of the
            # submitted program.
            continue
        if (extraction_decision is not None
                and extraction_decision.action.value == "intrinsic"):
            signature = ingest_callable_signature_by_reference(identity_target)
            if signature is not None:
                node._intrinsic_signature_cell = signature
        if include is not None and not (
            extraction_decision.ingest_parent
            if extraction_decision is not None
            else include(identity_target)
        ):
            # A rich extraction contract is authoritative. In particular,
            # intrinsic/use-native/host-call choices must never fall through
            # to the historical "perhaps decompile it" host-code resolver.
            if extraction_decision is not None:
                continue
            from ...compiler.host_code_modules import (
                resolve_host_code_identity,
            )
            if resolve_host_code_identity(identity_target) is None:
                continue
        identity = pursued_callable_identity(identity_target)
        argument_bindings = _ast_call_argument_bindings(
            node,
            identity_target,
            call_bindings,
            occurrence_policy=include,
        )
        if identity in target_definitions:
            definition = target_definitions[identity]
            combined, bindings_changed = _merge_ast_bindings(
                target_bindings.get(identity, {}), argument_bindings,
            )
            if bindings_changed or id(definition) not in activated_definitions:
                # Class admission registers method identities without executing
                # their bodies. The first reachable call must activate a method
                # even when its receiver/arguments equal those registration
                # bindings; a binding revision is not a reachability proof.
                combined = _ast_local_constructor_bindings(
                    definition,
                    combined,
                )
                # Installing bindings walks the whole definition.  A class
                # the submitted text defines keeps each method's own
                # bindings (self/cls and its locals were seeded per method);
                # a construction only activates it.  A discovered class
                # carries its owner in its class-level bindings, as before.
                if not (
                    isinstance(definition, ast.ClassDef)
                    and getattr(definition, "_python_source_identity", None)
                    is None
                ):
                    target_bindings[identity] = combined
                    install_definition_bindings(definition, combined)
                if id(node) not in latent_call_ids:
                    requeue_definition(definition, demand=call_demand(node))
            if isinstance(definition, ast.ClassDef):
                activate_construction_methods(definition)
            elif id(node) in layout_call_ids:
                queue_layout_calls(definition)
            continue
        if identity in unavailable_identities:
            continue

        if isinstance(node.func, ast.Name):
            call_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            call_name = node.func.attr
        else:
            call_name = None
        existing = definitions_by_name.get(call_name, ())
        exact_existing = tuple(
            definition
            for definition in existing
            if getattr(definition, "_python_source_identity", None) == identity
        )
        if len(exact_existing) == 1:
            definition = exact_existing[0]
            target_definitions[identity] = definition
            definition_bindings, changed = _merge_ast_bindings(
                _ast_local_constructor_bindings(
                    definition, _ast_definition_bindings(identity_target),
                ),
                argument_bindings,
            )
            target_bindings[identity] = definition_bindings
            install_definition_bindings(definition, definition_bindings)
            # The old module-wide initial queue hid this admission edge: a
            # lexical callee's calls had already been queued even when its
            # argument bindings did not change.  Reachable pursuit must enqueue
            # the body exactly when the call first admits the definition.
            if id(node) not in latent_call_ids:
                requeue_definition(definition, demand=call_demand(node))
            elif id(node) in layout_call_ids:
                queue_layout_calls(definition)
            continue

        source_target = identity_target
        emit(
            f"[ast-parent] call line={getattr(node, 'lineno', '?')} col={getattr(node, 'col_offset', '?')} "
            f"resolving {call_name or '<unknown>'} -> {identity[1]} "
            f"source={_safe_repr(getattr(node.func, 'id', None) or getattr(node.func, 'attr', None) or getattr(node.func, 'name', None))}"
        )
        source_definition = _source_ast_definition(source_target)
        specialization = static_closures.get(source_target) if inspect.isfunction(source_target) else None
        if source_definition is not None and specialization is not None:
            source_definition._turing_static_closure_cell = specialization[1]
            source_definition.name = specialization[0][1].rsplit(".", 1)[-1]
        if source_definition is None:
            # Readable source is only the first implementation source.  A
            # source-less host callable may still have a complete binary body
            # which the repository machine-code pipeline can raise to SSA.
            # Attach that immutable module to this exact call occurrence; the
            # reducer gives it an ordinary FunctionTable reference later.
            from ...compiler.host_code_modules import (
                extract_host_code_library,
                materialize_host_code_library,
            )

            decompile_machine = (
                extraction_decision is None
                or str(getattr(extraction_decision.action, "value", ""))
                == "decompile_machine"
            )
            decompile_parameters = (
                dict(extraction_decision.parameters)
                if extraction_decision is not None and decompile_machine
                else {}
            )
            host_library = (
                extract_host_code_library(
                    source_target,
                    **({
                        "max_functions": int(
                            decompile_parameters["max_functions"]
                        ),
                        "max_total_bytes": int(
                            decompile_parameters["max_total_bytes"]
                        ),
                        "max_dependency_depth": int(
                            decompile_parameters["max_dependency_depth"]
                        ),
                    } if extraction_decision is not None else {}),
                )
                if decompile_machine
                else None
            )
            if host_library is not None:
                host_root = host_library.root
                node._host_ssa_module = materialize_host_code_library(
                    host_library
                )
                node._host_ssa_root = host_library.materialized_root_function
                node._host_ssa_raw_blockers = host_library.blockers
                node._host_ssa_blockers = host_library.effective_blockers
                node._host_ssa_hard_blockers = host_library.hard_blockers
                node._host_ssa_legalization_shortfalls = (
                    host_library.legalization_shortfalls
                )
                node._host_machine_state_complete = (
                    host_library.machine_state_complete
                )
                node._host_machine_bodies_complete = (
                    host_library.machine_bodies_complete
                )
                node._host_dependency_context_complete = (
                    host_library.dependency_context_complete
                )
                node._host_repository_ssa_complete = (
                    host_library.repository_ssa_complete
                )
                node._host_uses_machine_state_dialect = (
                    any(
                        unit.result.uses_machine_state_dialect
                        for unit in host_library.units
                    )
                )
                node._host_native_module = getattr(
                    host_root.result, "retained_native_module", None
                )
                node._host_ssa_cache_key = host_library.root_cache_key
                node._host_ssa_cache_path = str(host_root.cache_path)
                node._host_ssa_cache_hit = all(
                    unit.cache_hit for unit in host_library.units
                )
                node._host_ssa_library_cache_keys = tuple(
                    unit.cache_key for unit in host_library.units
                )
                node._host_ssa_library_cache_paths = tuple(
                    str(unit.cache_path) for unit in host_library.units
                )
                node._host_ssa_dependency_edges = host_library.dependencies
                node._host_ssa_unresolved_dependencies = (
                    host_library.unresolved_dependencies
                )
                emit(
                    f"[ast-parent] decompiled host module for {identity[1]} "
                    f"root={host_library.materialized_root_function!r} "
                    f"units={len(host_library.units)} "
                    f"functions={len(node._host_ssa_module.functions)} "
                    f"blockers={len(host_library.effective_blockers)} "
                    f"unresolved_dependencies="
                    f"{len(host_library.unresolved_dependencies)} "
                    f"cache_hit={node._host_ssa_cache_hit}"
                )
                continue
            unavailable_identities.add(identity)
            emit(
                f"[ast-parent] unresolved source for {identity[1]} "
                f"reason=source_unavailable"
            )
            continue
        process_graph_boundary = getattr(
                source_target,
                "__process_graph_boundary__",
                None,
            )
        if process_graph_boundary is not None:
                # Preserve an explicitly declared terminal boundary while the
                # callable is still available for source discovery.  Ordinary
                # discovered functions retain AST only; this callable marker
                # is intentionally limited to the declared host crossing.
                source_definition._process_graph_boundary = (
                    process_graph_boundary
                )
                source_definition._process_graph_boundary_callable = (
                    source_target
                )
        if isinstance(source_definition, ast.ClassDef):
            _stamp_reference_class_identity(source_target, source_definition)
            _annotate_visual_source_owners(source_definition)
        source_definition._python_source_identity = identity
        remember_authored_attribute_stores(source_definition)
        source_definition = _filter_discovered_definition(source_definition, module, source_target)
        # The source normalizers read declaration markers by what the
        # defining module binds their names to (``_read_compiled_region_
        # markers``); a discovered definition carries no imports of its own,
        # so it carries the names its module binds to the marker objects
        # (plain strings: the AST is copied and pickled later).
        defining_module = sys.modules.get(str(getattr(source_target, "__module__", "") or ""))
        if defining_module is not None:
            from src import compiled_regions as _regions

            marker_names = {
                str(name): spelling
                for name, value in vars(defining_module).items()
                for target, spelling in (
                    (_regions.compiled_region, _regions.MARKER),
                    (_regions.compiled_module, _regions.MODULE_MARKER),
                )
                if value is target
            }
            if marker_names:
                source_definition._turing_marker_names = marker_names
        # Program: the bootstrap pursues ``OctetCodebook.train`` from the call
        # ``OctetCodebook.train(...)`` (the method alone, line 2 of its own
        # source), then the class from ``cls(...)`` inside it.  Wrong record:
        # the class arrived with its own copy of ``train``; both copies were
        # normalized and registered under one identity, the standalone stayed
        # in the module body, and the class copy's destructuring receipt named
        # a statement in no body of the owner the reader found ("assignment
        # projection statement is in no body of its owner").  Rule: one
        # identity, one definition.  A class whose method was already
        # discovered holds THAT definition: the class's own copy is neither
        # normalized nor registered, and the discovered method moves from the
        # module body into the class, keeping its bindings and receipts.
        adopted_members: dict[int, ast.AST] = {}
        if isinstance(source_definition, ast.ClassDef):
            for index, member in enumerate(source_definition.body):
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                member_target = _class_member_source_target(source_target, member)
                if not callable(member_target):
                    continue
                member_identity = (
                    str(getattr(member_target, "__module__", "")),
                    str(getattr(
                        member_target, "__qualname__",
                        getattr(member_target, "__name__", ""),
                    )),
                )
                existing = target_definitions.get(member_identity)
                if (existing is None or existing is member
                        or not any(item is existing for item in module.body)):
                    continue
                placeholder = ast.copy_location(ast.Pass(), member)
                adopted_members[id(placeholder)] = existing
                source_definition.body[index] = placeholder
        if source_ast_normalizers:
            discovered_module = ast.Module(
                body=[source_definition], type_ignores=[]
            )
            for normalize in source_ast_normalizers:
                normalize(discovered_module)
            ast.fix_missing_locations(discovered_module)
            source_definition = discovered_module.body[0]
        if adopted_members:
            body = source_definition.body
            placed = 0
            for index, item in enumerate(body):
                existing = adopted_members.get(id(item))
                if existing is not None and type(item) is ast.Pass:
                    body[index] = existing
                    placed += 1
                    module.body[:] = [
                        statement for statement in module.body
                        if statement is not existing
                    ]
            if placed != len(adopted_members):
                raise RuntimeError(
                    "class admission lost an adopted method placeholder"
                )
        source_depth = call_depth + 1
        if max_dependency_depth and source_depth > max_dependency_depth:
            raise RuntimeError(
                "extraction contract python max_dependency_depth exceeded: "
                f"{source_depth}/{max_dependency_depth} at {identity[0]}.{identity[1]}"
            )
            # The AST node's short ``name`` is insufficient once an unbounded
            # closure contains same-named definitions from different modules.
            # Preserve the exact live Python identity used to discover it;
            # later map/function tables can qualify without retaining the
            # callable itself.
        source_definition._python_source_identity = identity

        module.body.append(source_definition)
        index_lexical_scopes(source_definition, module)
        _annotate_visual_source_owners(source_definition)
        emit(
                f"[ast-parent] discovered definition {getattr(source_definition, 'name', identity)!r} "
                f"from {identity[1]} work_item={work_items} "
                f"kind={type(source_definition).__name__} line={getattr(source_definition, 'lineno', '?')}"
            )
        if progress is not None:
                bang = "!" * min(work_items, 12)
                progress(
                    f"{_heat_escape(work_items)}[upward search W{work_items}]{bang} "
                    f"found {getattr(source_definition, 'name', identity)!r} "
                    + (
                        f"(contract depth {source_depth}/{max_dependency_depth})"
                        if max_dependency_depth else
                        "(unbounded -- no constant depth limit)"
                    )
                    + f"{bang}{_HEAT_RESET}"
                )
            # ``source_definition`` itself is included first, matching what
            # ``ast.walk(source_definition)`` used to yield before this loop
            # tracked depth -- it is the node the upward search just found,
            # already logged above, not a downward descent in its own right.
        new_definitions = [source_definition]
        adopted = {id(existing) for existing in adopted_members.values()}
        for member, member_depth in _walk_definitions_with_depth(source_definition):
                if id(member) in adopted or (
                    adopted and any(
                        node is member for existing in adopted_members.values()
                        for node in ast.walk(existing)
                    )
                ):
                    # (An adopted method and its nested definitions are
                    # already discovered: indexed once, not again.)
                    continue
                new_definitions.append(member)
                emit(
                    f"[ast-parent] nested {type(member).__name__} {getattr(member, 'name', '?')!r} "
                    f"depth={member_depth} inside {getattr(source_definition, 'name', identity)!r} "
                    f"line={getattr(member, 'lineno', '?')}"
                )
                if progress is not None:
                    arrows = "v" * min(member_depth, 12)
                    progress(
                        f"{_depth_escape(member_depth)}[downward descent D{member_depth}]{arrows} "
                        f"found {getattr(member, 'name', '?')!r} nested inside "
                        f"{getattr(source_definition, 'name', identity)!r}{arrows}{_HEAT_RESET}"
                    )
        definitions.extend(new_definitions)
        for new_definition in new_definitions:
            definition_depths[id(new_definition)] = source_depth
        for new_definition in new_definitions:
                definitions_by_name.setdefault(
                    new_definition.name,
                    [],
                ).append(new_definition)
            # Attribute selection is a dependency edge to the selected
            # attribute, not to every definition on its owning object.  Keep
            # the owner available to _ast_definition_bindings() as lexical
            # context for self/cls, but ingest only the requested method AST.
            # Appending the whole class here makes unrelated methods look like
            # executed dependencies and recursively pulls their callees into
            # the submitted program.
        definition = source_definition
        target_definitions[identity] = definition
        definition_bindings = _import_ast_bindings(
                source_definition,
                _ast_definition_bindings(source_target, source_definition),
                package=str(
                    getattr(
                        inspect.getmodule(source_target),
                        "__package__",
                        package,
                    )
                    or ""
                ),
            )
        if isinstance(source_definition, ast.ClassDef):
            # Every method in this discovered class resolves ``self``/``cls``
            # against the class whose source was selected.  The old global
            # rescanner happened to regain that owner on later full passes;
            # the worklist must install it explicitly when admitting the
            # class.  This is source identity only: no instance is created
            # and no runtime attribute lookup is performed.
            definition_bindings.setdefault("self", source_target)
            definition_bindings.setdefault("cls", source_target)
        definition_bindings, _changed = _merge_ast_bindings(
                definition_bindings,
                argument_bindings,
            )
        # Local aliases depend on the actual receiver/argument identities.
        # Compute them only after those call-site bindings have been merged;
        # otherwise a method is analyzed once with merely its owner class and
        # fields selected from a watched instance (for example ``self.tape``)
        # never enter the local environment.
        definition_bindings = _ast_local_constructor_bindings(
                source_definition,
                definition_bindings,
            )
        target_bindings[identity] = definition_bindings
        install_definition_bindings(source_definition, definition_bindings)
        owner_declaration = _source_owner_declaration_shell(source_target)
        owner_declarations = tuple(filter(None, (
            owner_declaration,
            *_source_owner_annotation_declaration_shells(
                source_target, source_definition=source_definition,
                record_identities=tuple(str(record.identity) for record in
                    (getattr(getattr(include, "program_abi", None), "records", {}) or {}).values()),
            ),
        )))
        for owner_declaration in owner_declarations:
            owner_identity = _source_definition_identity(owner_declaration)
            if (
                owner_identity is None
                or tuple(map(str, owner_identity))
                in retained_owner_declarations
            ):
                continue
            # This shell is declaration evidence only.  It deliberately has
            # no methods, so retaining a selected dependency method does not
            # activate the rest of its owner's executable surface.
            retained_owner_declarations.add(tuple(map(str, owner_identity)))
            module.body.append(owner_declaration)
            index_lexical_scopes(owner_declaration, module)
            _annotate_visual_source_owners(owner_declaration)
            definitions.append(owner_declaration)
            definitions_by_name.setdefault(
                owner_declaration.name, []
            ).append(owner_declaration)
            definition_depths[id(owner_declaration)] = source_depth
            owner_bindings = dict(definition_bindings)
            owner_bindings["self"] = definition_bindings.get("self")
            owner_bindings["cls"] = definition_bindings.get("self")
            install_definition_bindings(owner_declaration, owner_bindings)
        for new_definition in new_definitions:
            new_definition._python_bindings = definition_bindings
            new_definition._python_aggregate_binding_kinds = dict(
                getattr(source_definition, "_python_aggregate_binding_kinds", {})
                or {}
            )
        if isinstance(source_definition, ast.ClassDef):
            # A class admission brings its directly-owned methods with it.
            # Register those methods by exact live identity now; matching a
            # later call by basename can alias unrelated methods such as
            # MSELoss.backward and AbstractTensor.backward.
            for member_definition in source_definition.body:
                if not isinstance(member_definition, (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )):
                    continue
                member_target = _class_member_source_target(source_target, member_definition)
                if not callable(member_target):
                    continue
                member_identity = (
                    str(getattr(member_target, "__module__", "")),
                    str(getattr(
                        member_target,
                        "__qualname__",
                        getattr(member_target, "__name__", ""),
                    )),
                )
                member_definition._python_source_identity = member_identity
                if id(member_definition) in adopted:
                    # The method was discovered first: it keeps its own
                    # registration and the bindings its calls merged.
                    continue
                target_definitions[member_identity] = member_definition
                target_bindings[member_identity] = definition_bindings
                if member_definition.name in {"__new__", "__init__"}:
                    # Constructing the class reaches its construction methods,
                    # even without an explicit source `instance.__init__()`
                    # call. Other methods remain registered but inactive until
                    # selected by an actual call.
                    constructor_bindings = _ast_local_constructor_bindings(
                        member_definition, definition_bindings,
                    )
                    target_bindings[member_identity] = constructor_bindings
                    install_definition_bindings(member_definition, constructor_bindings)
                    # Constructing the class is what demands its
                    # constructor: the class's own span is the demand.
                    requeue_definition(
                        member_definition,
                        demand=post_source_span(
                            source_definition, source_definition,
                            stage=PURSUIT,
                        ),
                    )
            members = {member.name: member for member in source_definition.body
                       if isinstance(member, ast.FunctionDef)}
            initializer = members.get("__init__")
            dataclass_params = vars(source_target).get("__dataclass_params__")
            if initializer is None and getattr(dataclass_params, "init", False):
                initializer = members.get("__post_init__")
            if initializer is not None:
                pending_methods = [initializer]
                visited = set()
                while pending_methods:
                    member = pending_methods.pop()
                    if member in visited:
                        continue
                    visited.add(member)
                    queue_layout_calls(member, projected_receiver_writes=True)
                    receiver = method_receiver_formal(member)
                    pending_methods.extend(
                        members[call.func.attr]
                        for call in lexical_calls(member)
                        if isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id == receiver and call.func.attr in members
                    )
        elif id(node) in layout_call_ids:
            queue_layout_calls(source_definition)
        if id(node) not in latent_call_ids:
            requeue_definition(source_definition, demand=call_demand(node))
        if profile_verbose:
                print(
                    "[ast-parent-profile] "
                    f"resolved={identity[0]}.{identity[1]} "
                    f"new_definitions={len(new_definitions)} "
                    f"total_definitions={len(definitions)} "
                    f"work_items={work_items} elapsed={time.perf_counter() - started:.3f}s",
                    flush=True,
                )

    parent_links = []
    unresolved_calls = []
    definitions_by_source_identity = {
        tuple(map(str, source_identity)): definition
        for definition in definitions
        if (
            isinstance(
                (source_identity := getattr(
                    definition, "_python_source_identity", None
                )),
                tuple,
            )
            and len(source_identity) == 2
        )
    }
    for call in tuple(dict.fromkeys(all_calls)):
        call_bindings = node_bindings.get(id(call), root_bindings)
        target = call_target(call, call_bindings)
        if inspect.ismethod(target):
            target = target.__func__
        if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Its body was pursued above.  Do not freeze ``self.method`` to
            # this definition: class-table dispatch remains authoritative.
            continue
        target_identity = ".".join(filter(None, (
            str(getattr(target, "__module__", "")),
            str(getattr(
                target,
                "__qualname__",
                getattr(target, "__name__", ""),
            )),
        ))) if callable(target) else ""
        if resolve_python_identity(target_identity) is not None:
            # The call node itself carries the declarative operator/program
            # replacement.  It must not acquire a FunctionTable callee edge.
            continue
        definition = None
        if callable(target):
            identity = pursued_callable_identity(target)
            definition = target_definitions.get(identity)
            if definition is None:
                # Binding revisions can refine a call's receiver after its
                # source body was admitted under an earlier worklist cache
                # key.  The submitted AST carries the exact module/qualname
                # identity on every discovered definition; use that durable
                # source record before considering any spelling fallback.
                definition = definitions_by_source_identity.get(identity)
        # Program: Token Orchard's _byte_values calls builtins.bytes(payload),
        # but the lexical fallback linked it to String.bytes. An already
        # resolved callable owns this edge even when its source is unavailable.
        if (definition is None and not callable(target)
                and isinstance(call.func, ast.Name)):
            # A lexical function name can be matched to its unique in-scope
            # definition.  An attribute spelling cannot: ``items.append`` is
            # not a reference to an unrelated discovered class's ``append``
            # method.  Owner resolution above is the only sound way to link
            # an attribute call.  Falling back by basename aliases unrelated
            # methods and routes runtime receivers into the wrong shell.
            definition = lexical_definition(call, call_owners.get(id(call)))
        if definition is not None and definition is not call:
            emit(
                f"[ast-parent] linked parent {getattr(definition, 'name', '?')!r} -> call line={getattr(call, 'lineno', '?')}"
            )
            parent_links.append((definition, call))
            continue
        if isinstance(call.func, ast.Name):
            unresolved_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            unresolved_name = call.func.attr
        else:
            unresolved_name = type(call.func).__name__
        target = call_target(call, call_bindings)
        identity_target = (
            target.__func__ if inspect.ismethod(target) else target
        )
        if not callable(identity_target):
            reason = "dynamic_or_primitive"
        elif include is not None and not include(identity_target):
            reason = "declared_boundary"
        elif _source_ast_definition(identity_target) is None:
            reason = "source_unavailable"
        else:
            reason = "missing_source_parent"
        emit(
            f"[ast-parent] unresolved call {unresolved_name!r} line={getattr(call, 'lineno', '?')} reason={reason}"
        )
        unresolved_calls.append(
            {
                "name": unresolved_name,
                "line": getattr(call, "lineno", None),
                "column": getattr(call, "col_offset", None),
                "reason": reason,
                "target_module": (
                    str(getattr(identity_target, "__module__", ""))
                    if callable(identity_target) else None
                ),
                "target_qualname": (
                    str(getattr(
                        identity_target,
                        "__qualname__",
                        getattr(identity_target, "__name__", ""),
                    ))
                    if callable(identity_target) else None
                ),
                "owner_name": (
                    str(getattr(call_owners.get(id(call)), "name", "")) or None
                ),
                "owner_source_identity": getattr(
                    call_owners.get(id(call)), "_python_source_identity", None
                ),
                # The owner definition's source-span row, the same row a
                # lowered function records as ``authored_function_identity``.
                # The full-native gate joins on it to tell a boundary in a
                # linked function from one in a retained definition that no
                # recipe called (the glyph formatters are installed for every
                # program).
                "owner_definition_row": (
                    tuple(row[:2])
                    if (row := getattr(
                        call_owners.get(id(call)),
                        "_turing_source_span_row", None,
                    )) is not None
                    else None
                ),
                "extraction_contract": extraction_receipt(call),
            }
        )

    ast.fix_missing_locations(module)
    if profile_verbose:
        print(
            "[ast-parent-profile] "
            f"complete work_items={work_items} definitions={len(definitions)} "
            f"parent_links={len(parent_links)} unresolved={len(unresolved_calls)} "
            f"elapsed={time.perf_counter() - started:.3f}s",
            flush=True,
        )
    return module, tuple(parent_links), tuple(unresolved_calls), root_bindings


def _resolve(val):
    """
    Make sure anything coming out of a domain-queue is *numeric*:

    • _RandomFloatQueue → draw a float
    • other callables   → call them once
    • list/tuple        → promote to NumPy array (avoids list*float errors)
    • everything else   → leave unchanged
    """
    if isinstance(val, _RandomFloatQueue):
        return val()                    # our queue is callable → random float
    if isinstance(val, Callable):
        try:
            return val()                # user-supplied lambda, etc.
        except TypeError:
            pass                        # not a no-arg callable – ignore
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=float)
    return val

init(autoreset=True)

MAX_HUES = 12  # maximum distinct hues before wrapping
def multi_sort(collection, key_funcs):
    compound_keys = [
        tuple(func(item) for func in key_funcs)
        for item in collection
    ]
    items_with_keys = list(zip(collection, compound_keys))
    items_with_keys.sort(key=lambda x: x[1])
    return [item for item, _ in items_with_keys]

_torch_module = None
_torch_checked = False


def _optional_torch():
    """Import Torch only for ProcessGraph paths that explicitly request it."""

    global _torch_module, _torch_checked
    if not _torch_checked:
        try:
            import torch as module  # type: ignore
        except Exception:  # pragma: no cover - optional dependency
            module = None
        _torch_module = module
        _torch_checked = True
    return _torch_module

class ExpressionTensor:
    def __init__(self, data, contexts=None, sequence_length=1, domain_shape=None, function_index=None):
        self.data = data
        self.contexts = contexts or [0]
        self.sequence_length = sequence_length
        self.domain_shape = domain_shape or self._infer_shape(data)
        self.function_index = function_index

    def _infer_shape(self, data):
        shape = []
        while isinstance(data, list):
            shape.append(len(data))
            data = data[0] if data else []
        return tuple(shape)

    @property
    def shape(self):
        return self.domain_shape

    def __getitem__(self, idx):
        return self.data[idx]

    def __setitem__(self, idx, value):
        self.data[idx] = value

    def to_numpy(self):

        # Helper to walk the nested structure and collect types
        def collect_types(x, depth=0):
            #print(f"Collecting types from: {x} at depth {depth}")
            types = []
            if isinstance(x, list):
                for item in x:
                    types.extend(collect_types(item, depth + 1))
            else:
                types.append(type(x))
            return types

        try:
            arr = np.array(self.data)
            # if object dtype, fallback to advanced conversion
            if arr.dtype == object:
                raise ValueError("object-dtype array, falling back to advanced conversion")
            return arr
        except Exception as e:
            # Fallback: recursively stack nested lists of arrays/scalars into one ndarray
            import numpy as _np
            def _recurse_stack(d):
                if isinstance(d, list):
                    subs = [_recurse_stack(x) for x in d]
                    if not subs:
                        raise ValueError("Empty list cannot be stacked")
                    shapes = [s.shape for s in subs]
                    dtypes = [s.dtype for s in subs]
                    if len(set(shapes)) == 1 and len(set(dtypes)) == 1:
                        return _np.stack(subs, axis=0)
                    else:
                        raise ValueError("Inconsistent shapes or dtypes in nested data")
                # leaf: convert scalar or array
                arr = _np.array(d)
                return arr
            try:
                return _recurse_stack(self.data)
            except Exception:
                pass

            # On failure, report types in the nested structure
            print("⚠️ Failed to convert ExpressionTensor to numpy array.")
            print(f"Error: {e}")
            all_types = collect_types(self.data)
            from collections import Counter
            type_counts = Counter(all_types)
            print("Types found in tensor data:")
            for t, count in type_counts.items():
                print(f"  {t}: {count}")
            raise ValueError("Mixed types detected in ExpressionTensor data, cannot safely convert to numpy.") from e


    def __array__(self):
        return self.to_numpy()

    def __repr__(self):
        return f"ExpressionTensor(shape={self.shape}, data={self.data})"


from ...compiler.live_tiles import TiledObject


class ProcessGraph(TiledObject):
    __live_storage_root__ = True
    def __init__(
        self,
        recombinatorics_level=0,
        expand_complex=False,
        materialize_memory=True,
        function_table=None,
        external_function_table=None,
        boundary_namespace=None,
        source_language="python",
    ):
        # ``materialize_memory`` controls the later allocation/scheduling
        # products, not the authority that stores graph topology.  Every
        # ProcessGraph is backed by the AbstractTensor memory graph so callers
        # asking to defer memory-layout work cannot silently select a second
        # NetworkX topology.
        self.materialize_memory = materialize_memory
        self.MG = BitTensorMemoryGraph(size=0)
        self.G = self.MG.G
        self._graph_lock = threading.RLock()
        self._graph_condition = threading.Condition(self._graph_lock)
        self._graph_revision = 0
        self._graph_subscribers = []
        self._graph_accessor = ProcessGraphAccessor(self)
        from ...compiler.evolution_metagraph import active_evolution_metagraph
        self._evolution_metagraph = active_evolution_metagraph()
        self._evolution_graph = (
            None
            if self._evolution_metagraph is None
            else self._evolution_metagraph.open_graph(
                "process-graph",
                "source ingestion",
            )
        )
        self.levels = {}
        self.node_map = {}
        self._graph_profile_verbose = False
        self._graph_build_counter = 0
        self._graph_progress = None
        # integer level for recombinatorics aggressiveness: 0=no, higher unlock more transforms
        self.recombinatorics_level = recombinatorics_level
        self.expand_complex = expand_complex
        self.domain_shape = ()
        self.roots = []
        self.role_schemas = role_schemas
        if isinstance(boundary_namespace, (str, os.PathLike)):
            from .boundary_namespace import BoundaryNamespace
            boundary_namespace = BoundaryNamespace(
                boundary_namespace, language=source_language,
            )
        elif boundary_namespace is not None and not hasattr(
            boundary_namespace, "rules_for_scope"
        ):
            raise TypeError("boundary_namespace must be a path or BoundaryNamespace")
        self.boundary_namespace = boundary_namespace
        self.source_language = str(source_language)
        
        self.scheduler = ILPScheduler(self)
        self.consumer_queues = {}
        self.function_table = (
            FunctionTable() if function_table is None else function_table
        )
        self.external_function_table = (
            ExternalFunctionTable()
            if external_function_table is None
            else external_function_table
        )
        TiledObject.__post_init__(self)

    def __getstate__(self):
        """Serialize compiler state without live synchronization observers."""

        state = dict(self.__dict__)
        serialized_bindings = {}
        for name, value in (state.get("python_bindings") or {}).items():
            if isinstance(value, types.ModuleType):
                serialized_bindings[name] = ("module", value.__name__)
                continue
            module = getattr(value, "__module__", None)
            qualname = getattr(value, "__qualname__", None)
            if module and qualname and "<locals>" not in str(qualname):
                serialized_bindings[name] = (
                    "qualified",
                    str(module),
                    str(qualname),
                )
                continue
            try:
                serialized_bindings[name] = (
                    "pickle",
                    pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL),
                )
            except Exception:
                # Live interpreter state (ContextVar, locks, active contexts)
                # and local closures are not compiler state and are resolved
                # again from imported source bindings when needed.  CPython's
                # pickle reports local functions as AttributeError rather
                # than PicklingError, so every ordinary serialization failure
                # means this binding is not checkpointable.
                continue
        state["python_bindings"] = serialized_bindings
        for name in (
            "_graph_lock",
            "_graph_condition",
            "_graph_accessor",
            "_graph_subscribers",
            "_evolution_metagraph",
            "_evolution_graph",
            "_graph_progress",
            "_source_owner_index",
        ):
            state.pop(name, None)
        return state

    def __copy__(self):
        """A shallow, independent live ProcessGraph.

        ``copy.copy`` used to go through ``__getstate__``/``__setstate__``,
        which pickle-dumps and pickle-loads EVERY Python binding (all the
        compiled law pieces of a dt system) on each call.  The reducer takes
        one such copy per function, so a 35-piece system spent hours there
        (the stall that looked like a loop).  The bindings are read-only
        compiler inputs, so the copy shares them; only the live
        synchronization state is fresh, exactly as ``__setstate__`` leaves it.
        Checkpointing (pickle, deepcopy) keeps the serialized path."""

        clone = self.__class__.__new__(self.__class__)
        state = dict(self.__dict__)
        for name in (
            "_graph_lock", "_graph_condition", "_graph_accessor",
            "_graph_subscribers", "_evolution_metagraph", "_evolution_graph",
            "_graph_progress", "_source_owner_index",
        ):
            state.pop(name, None)
        clone.__dict__.update(state)
        clone.python_bindings = dict(self.__dict__.get("python_bindings") or {})
        clone._graph_lock = threading.RLock()
        clone._graph_condition = threading.Condition(clone._graph_lock)
        clone._graph_subscribers = []
        clone._graph_accessor = ProcessGraphAccessor(clone)
        clone._evolution_metagraph = None
        clone._evolution_graph = None
        clone._graph_progress = None
        return clone

    def __setstate__(self, state):
        """Restore a checkpoint as an independent live ProcessGraph."""

        self.__dict__.update(state)
        restored_bindings = {}
        for name, descriptor in (
            self.__dict__.get("python_bindings") or {}
        ).items():
            try:
                if descriptor[0] == "module":
                    value = importlib.import_module(descriptor[1])
                elif descriptor[0] == "qualified":
                    value = importlib.import_module(descriptor[1])
                    for part in descriptor[2].split("."):
                        value = getattr(value, part)
                elif descriptor[0] == "pickle":
                    value = pickle.loads(descriptor[1])
                else:
                    continue
            except (ImportError, AttributeError, TypeError, ValueError):
                continue
            restored_bindings[name] = value
        self.python_bindings = restored_bindings
        self.boundary_namespace = getattr(self, "boundary_namespace", None)
        self.source_language = getattr(self, "source_language", "python")
        self._graph_lock = threading.RLock()
        self._graph_condition = threading.Condition(self._graph_lock)
        self._graph_subscribers = []
        self._graph_accessor = ProcessGraphAccessor(self)
        self._evolution_metagraph = None
        self._evolution_graph = None
        self._graph_progress = None

    def _safe_repr(self, value, *, max_length=180):
        return _safe_repr(value, max_length=max_length)

    def _node_debug_summary(self, node):
        if isinstance(node, ast.AST):
            parts = []
            if hasattr(node, "lineno") and getattr(node, "lineno", None) is not None:
                parts.append(f"line={node.lineno}")
            if hasattr(node, "col_offset") and getattr(node, "col_offset", None) is not None:
                parts.append(f"col={node.col_offset}")
            if isinstance(node, ast.Constant):
                parts.append(f"value={self._safe_repr(node.value)}")
            elif isinstance(node, ast.Name):
                parts.append(f"id={node.id}")
            elif isinstance(node, ast.Attribute):
                parts.append(f"attr={node.attr}")
            elif isinstance(node, ast.Call):
                func_kind = type(node.func).__name__
                parts.append(f"func={func_kind}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parts.append(f"body={len(node.body)}")
            if hasattr(node, "name") and getattr(node, "name", None) not in {None, ""}:
                parts.append(f"name={node.name}")
            if hasattr(node, "value") and not isinstance(node.value, ast.AST):
                parts.append(f"value={self._safe_repr(node.value)}")
            if hasattr(node, "arg") and getattr(node, "arg", None) not in {None, ""}:
                parts.append(f"arg={node.arg}")
            if hasattr(node, "id") and getattr(node, "id", None) not in {None, ""}:
                parts.append(f"id={node.id}")
            return " | ".join(parts) if parts else type(node).__name__

        parts = []
        for attr in ("name", "id", "arg", "value", "label"):
            candidate = getattr(node, attr, None)
            if candidate is None:
                continue
            if isinstance(candidate, (str, int, float, bool)) or candidate is None:
                parts.append(f"{attr}={self._safe_repr(candidate)}")
            elif not isinstance(candidate, (list, tuple, dict, set)):
                parts.append(f"{attr}={self._safe_repr(candidate)}")
        if not parts:
            parts.append(self._safe_repr(node))
        return " | ".join(parts)

    def _emit_graph_build_log(self, message: str, *, progress=None) -> None:
        """Emit verbose compiler progress for each ingested AST item."""

        if self._graph_profile_verbose:
            print(message, flush=True)
        sink = progress if progress is not None else self._graph_progress
        if sink is not None:
            sink(message)

    def graph_accessor(self) -> ProcessGraphAccessor:
        """Return the stable accessor used by live compilation observers."""

        return self._graph_accessor

    def observe_evolution_node(self, node_id, data) -> None:
        if self._evolution_graph is None:
            return
        source_span = data.get("source_span")
        if not source_span:
            expression = data.get("expr_obj")
            if expression is not None and hasattr(expression, "lineno"):
                source_span = {
                    "line": getattr(expression, "lineno", None),
                    "column": getattr(expression, "col_offset", None),
                    "end_line": getattr(expression, "end_lineno", None),
                    "end_column": getattr(expression, "end_col_offset", None),
                }
        self._evolution_metagraph.component(
            self._evolution_graph,
            node_id,
            label=str(data.get("label") or data.get("op") or node_id),
            kind=str(data.get("type") or data.get("op") or "operation"),
            attributes={
                "source_span": source_span,
                "schema_version": data.get("schema_version"),
                "source_scope": tuple(data.get("source_scope") or ()),
                "source_class": data.get("source_class"),
                "source_language": self.source_language,
                "boundary_rule": data.get("boundary_rule"),
                "boundary_action": data.get("boundary_action"),
                "extraction_action": (
                    data.get("attributes") or {}
                ).get("extraction_action"),
                "extraction_rule": (
                    data.get("attributes") or {}
                ).get("extraction_rule"),
                "extraction_identity": (
                    data.get("attributes") or {}
                ).get("extraction_identity"),
            },
        )

    def _apply_boundary_resolution(self, node_id, resolution) -> None:
        receipt = getattr(resolution, "receipt", None)
        excluded = tuple(getattr(resolution, "excluded_rule_ids", ()) or ())
        if receipt is None and not excluded:
            return
        data = self.G.nodes[node_id]
        if receipt is not None:
            mapping = receipt.mapping()
            data["boundary_rule"] = mapping["rule_id"]
            data["boundary_action"] = mapping["action"]
            data["boundary_receipt"] = mapping
            receipts = tuple(self.G.graph.get("boundary_namespace_receipts") or ())
            if mapping not in receipts:
                self.G.graph["boundary_namespace_receipts"] = (*receipts, mapping)
        if excluded:
            data["boundary_excluded_rule_ids"] = excluded
        self.observe_evolution_node(node_id, data)

    def observe_evolution_edge(self, source, target, role="data") -> None:
        if self._evolution_graph is None:
            return
        from ...compiler.evolution_metagraph import EvolutionComponentRef
        self._evolution_metagraph.relationship(
            self._evolution_graph,
            EvolutionComponentRef(self._evolution_graph.id, str(source)),
            EvolutionComponentRef(self._evolution_graph.id, str(target)),
            role=str(role or "data"),
        )

    @contextmanager
    def graph_mutation(self):
        """Serialize a topology mutation and publish one new revision."""

        snapshot = None
        callbacks = ()
        with self._graph_condition:
            yield self.G
            self._graph_revision += 1
            self._graph_condition.notify_all()
            callbacks = tuple(self._graph_subscribers)
            if callbacks:
                copied = self.G.copy(as_view=False)
                for node_id, level in self.levels.items():
                    if node_id in copied:
                        copied.nodes[node_id].setdefault("level", level)
                snapshot = ProcessGraphSnapshot(self._graph_revision, copied)
        if snapshot is not None:
            for callback in callbacks:
                callback(snapshot)

    def full_recombinatorics(self, expr, level=1):
        """
        Apply symbolic transforms with increasing aggressiveness based on level:
        level>=1: doit
        level>=2: expand
        level>=3: expand_mul, expand_power_exp
        level>=4: expand_log, trigsimp
        level>=5: cancel, apart
        level>=6: factor, simplify
        """
        if level >= 1:
            expr = expr.doit()
        if level >= 2:
            expr = sympy.expand(expr, power_exp=True, log=True,
                                 multinomial=True, complex=self.expand_complex, trig=True)
        if level >= 3:
            expr = sympy.expand_mul(expr)
            expr = sympy.expand_power_exp(expr)
        if level >= 4:
            expr = sympy.expand_log(expr)
            expr = sympy.trigsimp(expr)
        if level >= 5:
            expr = sympy.cancel(expr)
            try:
                expr = sympy.apart(expr)
            except Exception:
                pass
        if level >= 6:
            expr = sympy.factor(expr)
            expr = sympy.simplify(expr)
        return expr
    
    def deduplicate_node(self, G, nid):
        """
        Deduplicate a node in the graph by checking if it has the same label and type.
        If found, return the existing node's ID; otherwise, return the original ID.
        """
        node_data = G.nodes[nid]
        label = node_data['label']
        node_type = node_data['type']
        
        for other_nid, other_data in G.nodes(data=True):
            if other_nid != nid and other_data['label'] == label and other_data['type'] == node_type:
                G.remove_node(nid)
                return other_nid
        return nid



    def ensure_node(
        self, node, store_id=None, deduplicate=True, special_case=None,
    ):

        nid = id(node)

            

        with self.graph_mutation():
            if nid in self.G:
                return nid, True
            node_type = type(node).__name__
            #print(f"Building graph node: type={type(node).__name__}, repr={repr(node)}")

            semantic_type = special_case.type if special_case is not None else node_type
            sig = operator_signatures.get(
                semantic_type, operator_signatures['Default']
            )
            extra_args = {}
            for param in sig.get('parameters', []):
                value = getattr(node, param, None)
                if value is not None:
                    extra_args[param] = value
            source_span = None
            if isinstance(node, ast.AST) and getattr(node, "lineno", None) is not None:
                source_span = {
                    "line": getattr(node, "lineno", None),
                    "column": getattr(node, "col_offset", None),
                    "end_line": getattr(node, "end_lineno", None),
                    "end_column": getattr(node, "end_col_offset", None),
                }
            source_scope = tuple(getattr(node, "_turing_source_scope", ()))
            source_class = getattr(node, "_turing_source_class", None)
            receipt = extraction_receipt(node)
            semantic_attributes = (
                dict(special_case.attributes) if special_case is not None else {}
            )
            occurrence_receipts = tuple(
                getattr(node, "_extraction_occurrences", ()) or ()
            )
            if occurrence_receipts:
                semantic_attributes.setdefault(
                    "extraction_occurrences",
                    occurrence_receipts,
                )
            if receipt is not None:
                semantic_attributes.setdefault("extraction_contract", receipt)
                semantic_attributes.setdefault("extraction_action", receipt["action"])
                semantic_attributes.setdefault("extraction_rule", receipt.get("rule_id"))
                semantic_attributes.setdefault(
                    "extraction_identity", receipt.get("identity")
                )
                semantic_attributes.setdefault(
                    "extraction_classification", receipt.get("classification")
                )
            label = str(node)
            if receipt is not None and isinstance(node, ast.Call):
                label = (
                    f"{receipt['action']}: "
                    f"{receipt.get('identity') or label}"
                )
            elif special_case is not None:
                label = special_case.type
            self.G.add_node(nid,
                label=label,
                type=semantic_type,
                op=semantic_type if special_case is not None else None,
                expr_obj=node,
                source_span=source_span,
                source_scope=source_scope,
                source_class=source_class,
                extra_args={**extra_args, **semantic_attributes},
                attributes=semantic_attributes,
                constant=(
                    special_case.constant if special_case is not None else None
                ),
                extraction_contract=receipt,
                domain_node=DomainNode(
                    shape=(1,1,1), #default will be function pointer
                    unit_size=1,  # default unit size for function pointers
                ),
                store_id=store_id,
                parents=[],
                children=[])
            self.node_map[nid] = node
            self.observe_evolution_node(nid, self.G.nodes[nid])
            if isinstance(node, ast.AST):
                self._post_ingestion_value(
                    nid, node, semantic_type,
                    semantic_type if special_case is not None else "",
                    label,
                )

            # AST nodes are source occurrences.  Two separate attributes,
            # calls, names, or constants may have the same display label and
            # type while denoting different values and edges.  Their object
            # identity already deduplicates a repeated visit to the *same*
            # occurrence; label-based deduplication must be reserved for
            # non-AST structural objects.  In particular, merging every
            # ``GetAttr`` occurrence collapsed ``x.detach().tanh()`` into a
            # self-cycle and discarded the tensor receiver.
            if deduplicate and not isinstance(node, ast.AST):
                new_nid = self.deduplicate_node(self.G, nid)
                if new_nid != nid:
                    del self.node_map[nid]
                    return new_nid, True
            return nid, False

    def _post_ingestion_value(self, nid, node, semantic_type, op, label):
        """Post one ingested AST node's ``ingestion_value`` row DERIVED from
        its ``source_span`` (plan 60, section 3.1 (c)), and its
        ``schema_node`` row when the node lies under a schema ``AnnAssign``
        (a module-level or class-body annotation, section 3.3).

        Rows live in this build's ``ingestion_value_scope``; a build that
        minted none (``build_from_expression``) posts nothing.  A node the
        owner visitor did not stamp is no source construct: its row is
        ``Unsourced(SYNTHESIZED_NO_SOURCE)`` under the latch.
        """

        scope = self.G.graph.get("ingestion_value_scope")
        if scope is None:
            return
        from ...compiler.concordance_declarations import (
            INGESTION, INGESTION_VALUE, NodeFact, SCHEMA_NODE,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        book = current_identity_book()
        span = post_source_span(None, node)
        if span is None:
            raise ValueError(
                f"{INGESTION_VALUE.name}: no source cell for "
                f"{(scope, int(nid))!r} -- the node carries no source span"
            )
        identity = book.post(
            INGESTION_VALUE, (scope, int(nid)),
            NodeFact(str(semantic_type), str(op), str(label)),
            stage=INGESTION,
            provenance=Derived(tuple(cell for cell in (
                span, authored_attribute_store(book, node), getattr(node, "_turing_ingestion_conversion_cell", None),
                getattr(node, "_turing_property_read_cell", None),
                getattr(node, "_turing_callable_row_cell", None),
            ) if cell is not None)), mode=Mode.CONCORD,
        )
        # External callable classification is an ingestion fact. Downstream
        # dual-IR projections must not reclassify a same-spelled method from
        # a mutable node attribute or retained Python syntax.
        extraction_identity = (self.G.nodes[nid].get('attributes') or {}).get('extraction_identity')
        if isinstance(extraction_identity, str) and extraction_identity:
            from ...compiler.concordance_declarations import SOURCE_EXTRACTION_IDENTITY
            book.post(SOURCE_EXTRACTION_IDENTITY, (identity,), extraction_identity,
                      stage=INGESTION, provenance=Derived((identity, span)), mode=Mode.CONCORD)
        admission = getattr(node, "_intrinsic_admission", None)
        if isinstance(node, ast.Call) and admission is not None:
            from ...compiler.concordance_declarations import (
                INGEST_SOURCE, SOURCE_INTRINSIC_ADMISSION,
            )
            from ...compiler.identity_concordance import Novel

            canonical_op, decision_receipt, signature = admission
            if (not isinstance(decision_receipt, dict)
                    or decision_receipt.get("action") != "intrinsic"
                    or extraction_identity != decision_receipt.get("identity")):
                raise ValueError("intrinsic admission lost its exact source decision")
            book.post(
                SOURCE_INTRINSIC_ADMISSION, (identity,),
                (canonical_op, decision_receipt, signature),
                stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
                mode=Mode.CONCORD,
            )
        conversion = getattr(node, "_turing_ingestion_conversion_cell", None)
        if conversion is not None:
            from ...compiler.concordance_declarations import SOURCE_EXCEPTION_NODE
            book.post(SOURCE_EXCEPTION_NODE, (identity,), conversion, stage=INGESTION,
                      provenance=Derived((identity, conversion)), mode=Mode.CONCORD)
            guard = getattr(node, "_turing_exception_guard", None)
            if guard is not None:
                # Exception ingestion's FailureArms.guard declared this If
                # the guard of one exception record's activity. The reducer
                # reads the declaration by the If's occurrence (the key its
                # SOURCE_ACTIVITY_NODE owners carry) to find the protected
                # body a failing operator leaves.
                from ...compiler.concordance_declarations import SOURCE_EXCEPTION_GUARD
                error, protected, return_flag = guard
                book.post(SOURCE_EXCEPTION_GUARD, (span,), (
                    str(error), bool(protected),
                    None if return_flag is None else str(return_flag),
                ), stage=INGESTION, provenance=Derived((identity, span, conversion)),
                    mode=Mode.CONCORD)
        authored_raise = getattr(node, "_turing_authored_raise_cell", None)
        if authored_raise is not None:
            from ...compiler.concordance_declarations import (
                SOURCE_EXCEPTION_OPERATION, SOURCE_PROCESS_OPERATION, SOURCE_SPAN,
            )
            from ...compiler.thread_operations import PROCESS_OPERATORS, PROCESS_RESULT_DTYPES
            dispatch = getattr(node, "_turing_dispatch_operation", None)
            if (not isinstance(node, ast.Call) or not isinstance(dispatch, dict)
                    or dispatch.get("operation") != "exception_raise"
                    or conversion is None or authored_raise.page != SOURCE_SPAN
                    or book.page(SOURCE_SPAN).cell(authored_raise.row, authored_raise.column).kind != "Raise"
                    or authored_raise not in {source for source, _stage in book.edges_into(conversion)}):
                raise ValueError("converted terminal raise lost its exact authored occurrence")
            semantic = PROCESS_OPERATORS["exception_raise"]
            process = book.post(SOURCE_PROCESS_OPERATION, (identity,), (
                "exception_raise", semantic, PROCESS_RESULT_DTYPES[semantic],
                dispatch["source_identity"], tuple(dispatch.get("control_scopes", ())),
            ), stage=INGESTION, provenance=Derived((identity, authored_raise, conversion)),
                mode=Mode.CONCORD)
            book.post(SOURCE_EXCEPTION_OPERATION, (identity,), (
                "exception_raise", dispatch.get("exception_type"),
                dispatch.get("exception_message"), int(dispatch.get("error_code", 100)),
                None, None, bool(dispatch.get("suppress_context", False)), process, (),
            ), stage=INGESTION,
                provenance=Derived((identity, process, authored_raise, conversion)),
                mode=Mode.CONCORD)
        resource = getattr(node, '_turing_resource_contract', None)
        if resource is not None:
            from ...compiler.concordance_declarations import SOURCE_RESOURCE_SCOPE
            enter, cleanup = node._turing_resource_operations
            entry_source, cleanup_source = post_source_span(None, enter), post_source_span(None, cleanup)
            if entry_source is None or cleanup_source is None:
                raise ValueError('resource scope lost its exact entry or cleanup occurrence')
            book.post(SOURCE_RESOURCE_SCOPE, (identity,), (resource, entry_source, cleanup_source),
                      stage=INGESTION, provenance=Derived((identity, resource, entry_source, cleanup_source)),
                      mode=Mode.CONCORD)
        # AST opcode information is converted here, at node ingestion.
        # No consumer after conversion needs node.op from the source AST.
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            from ...compiler.concordance_declarations import SOURCE_OPERATOR_KIND
            from ..ssa_registry import ssa_name_map
            family = "binop" if isinstance(node, ast.BinOp) else "unaryop"
            handler = ssa_name_map.get(f"{family}:{type(node.op).__name__.lower()}")
            if handler is not None:
                node_cell = book.latest_ref(INGESTION_VALUE, (scope, int(nid)))
                book.post(SOURCE_OPERATOR_KIND, (node_cell,), handler.value,
                          stage=INGESTION, provenance=Derived((node_cell,)), mode=Mode.CONCORD)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            # Program: `book is None` guards the later `book.borrowed` call.
            # The generic graph `equal` operator loses Python's `is` versus
            # `==` distinction. Record that distinction at source ingestion.
            from ...compiler.concordance_declarations import SOURCE_OPERATOR_KIND
            book.post(SOURCE_OPERATOR_KIND, (identity,),
                      f"compare:{type(node.ops[0]).__name__}",
                      stage=INGESTION, provenance=Derived((identity, span)),
                      mode=Mode.CONCORD)
        if span is None:
            return
        module_name, qualname, path = span.row
        owner = (getattr(self, "_source_owner_index", None) or {}).get(
            (module_name, qualname)
        )
        if (
            not isinstance(owner, (ast.Module, ast.ClassDef))
            or not path or path[0][0] != "body" or path[0][1] < 0
            or path[0][1] >= len(owner.body)
        ):
            return
        statement = owner.body[path[0][1]]
        if not (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
        ):
            return
        statement_span = (
            span if statement is node else post_source_span(None, statement)
        )
        if statement_span is None:
            return
        book.post(
            SCHEMA_NODE, (scope, int(nid)), True, stage=INGESTION,
            provenance=Derived((statement_span,)), mode=Mode.CONCORD,
        )

    def _post_field_value_use(self, src_id, tgt_id):
        """A non-AST field value (``keyword.arg``, ``Attribute.attr``,
        ``FunctionDef.name``: a ``str``, an ``int``, ``None``) gets its
        ``ingestion_value`` row from the AST node whose field it is (edges
        lane C).

        Such a value is one node per Python object (``ensure_node`` keys by
        ``id``), so an interned ``'dim'`` is shared by every keyword that
        spells it; no single span is its source.  Every connect to an AST
        endpoint is one authored use: the row is posted (first use) or
        re-posted with the same fact (CONCORD: no new cell, one more edge),
        DERIVED from that AST endpoint's ``ingestion_value`` cell.  Without
        an ingestion scope, or with no AST endpoint, nothing is posted and
        ``node_identity_cell`` keeps its Unsourced fallback."""

        scope = self.G.graph.get("ingestion_value_scope")
        if scope is None:
            return
        source_map = getattr(self, "node_map", {}) or {}
        source_object = source_map.get(src_id)
        target_object = source_map.get(tgt_id)
        source_ast = isinstance(source_object, ast.AST)
        target_ast = isinstance(target_object, ast.AST)
        if source_ast == target_ast:
            return
        value, holder = (tgt_id, src_id) if source_ast else (src_id, tgt_id)
        if value not in source_map:
            return
        from ...compiler.concordance_declarations import (
            INGESTION, INGESTION_VALUE, NodeFact,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        book = current_identity_book()
        holder_cell = book.latest_ref(INGESTION_VALUE, (scope, int(holder)))
        if holder_cell is None:
            return
        row = (scope, int(value))
        fact = book.page(INGESTION_VALUE).latest(row)
        if fact is None:
            data = self.G.nodes[value]
            fact = NodeFact(
                str(data.get("type") or ""), str(data.get("op") or ""),
                str(data.get("label") or ""),
            )
        book.post(
            INGESTION_VALUE, row, fact, stage=INGESTION,
            provenance=Derived((holder_cell,)), mode=Mode.CONCORD,
        )

    def connect(self, src_id, tgt_id, producer_role, consumer_role, store_id=None):
        """Connect one operand edge: stage it, then commit it alone.

        ``build_graph`` stages every edge of a consumer and commits them
        together (``_commit_edges``); this is the one-edge caller.
        """

        self._stage_edge(src_id, tgt_id, consumer_role)
        self._commit_edges(
            tgt_id, [(src_id, producer_role, consumer_role, store_id)],
        )

    def _stage_edge(self, src_id, tgt_id, consumer_role):
        """The part of an authored edge that does not touch ``tgt_id``'s
        operand list: the source's ``children`` slot, the field-value use
        row, and the evolution event.  Posted in the order the edges are
        authored, whenever the commit happens."""

        if 'children' not in self.G.nodes[src_id]:
            self.G.nodes[src_id]['children'] = []
        self._post_field_value_use(src_id, tgt_id)
        self.observe_evolution_edge(src_id, tgt_id, consumer_role)

    def _commit_edges(self, tgt_id, edges):
        """Write ``edges`` (``(src, producer_role, consumer_role, store)``,
        in authored order) into ``tgt_id``'s operand list with ONE
        ``_set_operands``.

        Step 9 (plan 100, 1.2): an authored operand edge is a row first.
        ``_set_operands`` is the one writer of ``parents``, ``children`` and
        the networkx edge; it posts the Append on ``identity_transition``
        under this build's ``ingestion_value_scope`` DERIVED(operand cell,
        consumer cell).  The ``Edge`` record stays an edge attribute.

        One call per consumer, not one per edge: appending to the end moves
        no earlier position, so the rows are the ones the edge-at-a-time
        writes posted, in the same order, and a consumer with N operands
        stops being rewritten N times.  A source already among the operands
        (or earlier in ``edges``) adds only its ``Edge`` record, as before.
        """

        if not edges:
            return
        with self.graph_mutation():
            from ...common.tensors.topological_reducer import _set_operands
            from ...compiler.concordance_declarations import INGEST_EDGE

            parents = list(self.G.nodes[tgt_id].get('parents') or ())
            known = {p for p, _ in parents}
            appended = []
            for src_id, _producer_role, consumer_role, _store_id in edges:
                if src_id not in known:
                    known.add(src_id)
                    appended.append((src_id, consumer_role))
            if appended:
                _set_operands(
                    self, tgt_id, [*parents, *appended],
                    cause=INGEST_EDGE, edge_payload={'extra': set()},
                    append_only=True,
                )
            for src_id, producer_role, consumer_role, store_id in edges:
                if not self.G.has_edge(src_id, tgt_id):
                    self.G.add_edge(src_id, tgt_id, extra=set())
                if 'extra' not in self.G[src_id][tgt_id]:
                    self.G[src_id][tgt_id]['extra'] = set()
                self.G[src_id][tgt_id]['extra'].add(Edge(
                    id=(src_id, tgt_id, producer_role, consumer_role),
                    operation=None,
                    source=src_id,
                    target=tgt_id,
                    store_id=store_id
                ))

    def _spec_build_tasks(
        self, nid, args, spec, direction, store_id, schema_repeats,
        role_indices,
    ):
        """Return schema-directed child visits without invoking traversal."""

        if os.environ.get("TURING_GRAPH_BUILD_VERBOSE", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            print(spec.items())
        tasks = []
        for role, param in spec.items():
            indices = role_indices[role]
            if param == 1:
                offset = schema_repeats.get(role, 0)
                # Preserve the recursive builder's strict schema contract:
                # a missing required role is malformed input, not an empty
                # child list that may be silently omitted.
                selected = (indices[offset],)
                schema_repeats[role] = offset + 1
            elif param == "many":
                selected = indices[schema_repeats.get(role, 0):]
                schema_repeats[role] = len(indices)
            elif isinstance(param, tuple):
                count = param[1] if len(param) == 2 else param[0]
                selected = []
                for _ in range(count):
                    offset = schema_repeats.get(role, 0)
                    selected.append(indices[offset])
                    schema_repeats[role] = offset + 1
            else:
                selected = ()
            for idx in selected:
                if direction == "down":
                    tasks.append((
                        args[idx], nid, None, role, f"arg{idx}", store_id,
                    ))
                else:
                    tasks.append((
                        args[idx], None, nid, "output", role, store_id,
                    ))
        return tasks

    def build_graph(
        self, node, producer_id=None, consumer_id=None, producer_role=None,
        consumer_role=None, store_id=None, progress=None,
    ):
        """Build a complete source graph using an explicit work stack.

        A work item is either a node visit or a postorder connection.  This
        preserves the former recursive depth-first order while making deep
        authored expressions and cyclic object identities independent of the
        Python call-stack limit.
        """

        if not self.domain_shape:
            self.domain_shape = (1,)
        initial = (
            node, producer_id, consumer_id, producer_role, consumer_role,
            store_id,
        )
        pending = [("visit", initial)]
        root_nid = None
        # Edges are authored one child at a time.  A run of consecutive
        # edges into the same consumer (leaf children: nothing is connected
        # between them) is committed with ONE ``_set_operands``; the run
        # ends the moment an edge into any other node is authored, so the
        # order edges reach ``parents``, ``children`` and the networkx graph
        # is exactly the edge-at-a-time order (a node shared by several
        # consumers lists them in authored order).
        run_target = None
        run_edges: list = []

        def commit_run():
            nonlocal run_target
            if run_edges:
                edges = list(run_edges)
                run_edges.clear()
                self._commit_edges(run_target, edges)
            run_target = None

        def stage_edge(src, tgt, producer_role, consumer_role, store):
            nonlocal run_target
            if run_edges and run_target != tgt:
                commit_run()
            self._stage_edge(src, tgt, consumer_role)
            run_target = tgt
            run_edges.append((src, producer_role, consumer_role, store))

        graph_build_verbose = os.environ.get(
            "TURING_GRAPH_BUILD_VERBOSE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

        while pending:
            action, payload = pending.pop()
            if action == "finish":
                (
                    nid, frame_producer, frame_consumer,
                    frame_producer_role, frame_consumer_role, frame_store,
                ) = payload
                if frame_producer is not None:
                    stage_edge(
                        frame_producer, nid, frame_producer_role,
                        frame_consumer_role, frame_store,
                    )
                if frame_consumer is not None:
                    stage_edge(
                        nid, frame_consumer, frame_producer_role,
                        frame_consumer_role, frame_store,
                    )
                if frame_producer is None and frame_consumer is None:
                    self.roots.append(nid)
                continue

            (
                current, frame_producer, frame_consumer,
                frame_producer_role, frame_consumer_role, frame_store,
            ) = payload
            self._graph_build_counter += 1
            boundary_resolution = None
            if self.boundary_namespace is not None:
                boundary_resolution = self.boundary_namespace.resolve(current, self)
            special = (
                None if boundary_resolution is None
                else boundary_resolution.special_case
            )
            if special is None:
                special = getattr(current, "_special_case", None)
            if special is None and self.source_language.casefold() == "python":
                special = interpret_python_special_case(current)
            if special is None:
                special = interpret_special_case(current)
            nid, already_defined = self.ensure_node(
                current, frame_store, special_case=special,
            )
            if root_nid is None:
                root_nid = nid
            node_type = type(current).__name__
            location = ""
            if isinstance(current, ast.AST):
                location = (
                    f" line={getattr(current, 'lineno', '?')} "
                    f"col={getattr(current, 'col_offset', '?')}"
                )
            if (
                hasattr(current, "name")
                and getattr(current, "name", None) not in {None, ""}
            ):
                location += f" name={current.name}"
            self._emit_graph_build_log(
                f"[graph-build #{self._graph_build_counter}] "
                f"{node_type}{location} nid={nid} "
                f"already_defined={already_defined} "
                f"producer={frame_producer_role or '-'} "
                f"consumer={frame_consumer_role or '-'} "
                f"details={self._node_debug_summary(current)}",
                progress=progress,
            )
            if already_defined:
                if frame_producer is not None:
                    stage_edge(
                        frame_producer, nid, frame_producer_role,
                        frame_consumer_role, frame_store,
                    )
                if frame_consumer is not None:
                    stage_edge(
                        nid, frame_consumer, frame_producer_role,
                        frame_consumer_role, frame_store,
                    )
                continue

            finish = (
                nid, frame_producer, frame_consumer,
                frame_producer_role, frame_consumer_role, frame_store,
            )
            if boundary_resolution is not None:
                self._apply_boundary_resolution(nid, boundary_resolution)
            if special is not None:
                data = self.G.nodes[nid]
                data["type"] = special.type
                data["op"] = special.type
                data["attributes"] = special.attributes
                data["extra_args"] = special.attributes
                data["constant"] = special.constant
                if special.terminal:
                    pending.append(("finish", finish))
                if special.type == "GetAttr" and isinstance(
                    current, ast.Attribute
                ):
                    pending.append(("visit", (
                        current.value, None, nid, "output", "value",
                        frame_store,
                    )))
                if special.terminal:
                    continue
                node_type = special.type

            tensor_op = tensor_operation_name(current)
            if tensor_op is not None:
                data = self.G.nodes[nid]
                attributes = data.get("attributes")
                if attributes is None:
                    attributes = {}
                    data["attributes"] = attributes
                attributes["tensor_candidate"] = tensor_op
                # Literal keyword arguments are part of the authored tensor
                # operation, not incidental AST children.  Preserve them at
                # ingestion so structural values such as ``dim``/``axis`` are
                # present when the operation first acquires its identity.
                # Planning and SSA lowering must consume this exact source
                # fact; they must never have to infer it later from a result
                # shape or silently substitute an operator default.
                for keyword in getattr(current, "keywords", ()):
                    if keyword.arg is None:
                        continue
                    try:
                        literal = ast.literal_eval(keyword.value)
                    except (TypeError, ValueError):
                        continue
                    existing = attributes.get(keyword.arg, literal)
                    if existing != literal:
                        raise ValueError(
                            "tensor operation attribute conflicts with its "
                            f"authored keyword: {tensor_op}.{keyword.arg}"
                        )
                    attributes[keyword.arg] = literal
                if (
                    isinstance(getattr(current, "func", None), ast.Name)
                    or getattr(current, "_tensor_code_reference", None)
                    == tensor_op
                ):
                    # Free tensor functions and explicitly supplied backend
                    # source references are authoritative. Method spelling
                    # alone is only a candidate until the receiver is proven
                    # tensor-valued after lexical reduction/specialization.
                    attributes["tensor"] = tensor_op

            schema = (
                None if boundary_resolution is None
                else boundary_resolution.role_schema
            )
            if special is not None and special.role_schema is not None:
                schema = special.role_schema
            if schema is None:
                schema = self.role_schemas.get(node_type)
            args = getattr(current, "args", [])
            args = list(args) if isinstance(args, list) else [args]
            if graph_build_verbose:
                print(
                    f"[build_graph] Node {nid} ({node_type}) with schema: "
                    f"{schema}"
                )
                print(f"[build_graph] Node {nid} args: {args}")
            child_tasks = []
            if schema:
                role_indices = {}
                all_keys = (
                    list(schema.get("up", {}).keys())
                    + list(schema.get("down", {}).keys())
                )
                for key in all_keys:
                    value = getattr(current, key, None)
                    if value not in args:
                        if isinstance(value, list):
                            start = len(args)
                            args.extend(value)
                            role_indices[key] = list(range(start, len(args)))
                        else:
                            args.append(value)
                            role_indices[key] = [len(args) - 1]
                    else:
                        role_indices[key] = [args.index(value)]
                repeats = {role: 0 for role in role_indices}
                child_tasks.extend(self._spec_build_tasks(
                    nid, args, schema.get("up", {}), "up", frame_store,
                    repeats, role_indices,
                ))
                child_tasks.extend(self._spec_build_tasks(
                    nid, args, schema.get("down", {}), "down", frame_store,
                    repeats, role_indices,
                ))
            else:
                child_tasks.extend(
                    (arg, None, nid, "output", f"arg{idx}", frame_store)
                    for idx, arg in enumerate(args)
                )

            pending.append(("finish", finish))
            pending.extend(
                ("visit", task) for task in reversed(child_tasks)
            )

        commit_run()
        return root_nid

    def _walk_all_fields(self, node, consumer_id=None, producer_role=None, consumer_role=None, store_id=None, verbose=True):
        """
        Bold mode: For objects without schema or args, traverse all public fields and attributes.
        """
        nid, already_defined = self.ensure_node(node, store_id)
        if already_defined:
            return nid

        # Use __dict__ if available, else dir()
        fields = {}
        if hasattr(node, '__dict__'):
            fields = node.__dict__
        else:
            # fallback: get all attributes that aren't private/magic
            for attr in dir(node):
                if attr.startswith('_'):  # skip magic/private by default
                    continue
                try:
                    value = getattr(node, attr)
                except Exception:
                    continue
                fields[attr] = value

        for field, value in fields.items():
            if value is not None:
                # For containers, descend recursively
                if isinstance(value, (list, tuple, set)):
                    for i, elem in enumerate(value):
                        self.build_graph(elem, consumer_id=nid, producer_role="output", consumer_role=f"{field}[{i}]", store_id=store_id, verbose=verbose)
                else:
                    self.build_graph(value, consumer_id=nid, producer_role="output", consumer_role=field, store_id=store_id, verbose=verbose)

        # Connect if needed (mirrors your usual logic)
        if consumer_id is not None:
            self.connect(nid, consumer_id, producer_role, consumer_role, store_id)
        if producer_role is None and consumer_role is None:
            self.roots.append(nid)

        #inspect if we have recovered at the end of all processing
        # a nid with no connections, implying we ran the graph
        # in the wrong direction for our process, then we can
        # run the edges through a quick swap and run this function again recursively
        # with a single depth flag to avoid infinite recursion

        if verbose:
            print(f"[walk_all_fields] Processed node {nid} with fields: {list(fields.keys())}")
        if not self.G.nodes[nid]['children'] and not self.G.nodes[nid]['parents']:
            if verbose:
                print(f"[walk_all_fields] Node {nid} has no connections, checking for recovery...")

        return nid


    @compiled_region(
        "python-ast-ingestion", "compiler.frontend.python_ast_ingestion",
        kind="frontend-partition",
        consumes="one complete Python AST and extraction policy",
        produces="one built ProcessGraph",
        disposition="candidate-after-process-graph-lowering",
    )
    def build_from_ast(
        self,
        node_or_path,
        *args,
        semantic=None,
        filename=None,
        resolve_unresolved_parents=False,
        parent_bindings=None,
        parent_include=None,
        pursuit_roots=None,
        activation_roots=None,
        tensor_code_references=None,
        source_ast_normalizers=(),
        source_control_normalizers=(),
        retained_ast_normalizers=(),
        retain=(),
        source_record_classes=(),
        source_parameter_records=(),
        profile_verbose=False,
        progress=None,
        boundary_namespace=None,
        source_language=None,
        source_cells=None,
        **kwargs,
    ):
        """Import Python source as a structural AST ProcessGraph.

        NOT the compiler entrypoint. This is one frontend step -- it builds
        the raw structural graph and nothing past it: no global/free-name
        binding, no control/region splitting (if/for/raise/comprehensions
        stay unresolved AST-node placeholders), no scheduling. Calling this
        directly and then handing the result to
        transmogrifier.ssa_builder.process_graph_to_ssa_instrs will "succeed"
        (no exception) while silently emitting garbage ops for anything
        beyond straight-line scalar expressions -- verified by trying it on
        a real function from amd64_machine_semantics.py, which produced
        Instr(op='<ast.Name object at 0x...>', args=[]) for most nodes.

        For real compilation of a Python function -- including control flow
        -- use
        src.common.tensors.accelerator_backends.aot_compile.compile_ast_aot,
        which calls this method internally as one step of a real pipeline
        (global/free-name binding via ``python_bindings``, control/region
        splitting through control_source.ControlProgram, scheduling). Pass
        ``precompile_only=True`` to plan without requiring an installed
        runtime.
        """
        import os

        if boundary_namespace is not None:
            if isinstance(boundary_namespace, (str, os.PathLike)):
                from .boundary_namespace import BoundaryNamespace
                boundary_namespace = BoundaryNamespace(
                    boundary_namespace,
                    language=source_language or self.source_language,
                )
            elif not hasattr(boundary_namespace, "rules_for_scope"):
                raise TypeError(
                    "boundary_namespace must be a path or BoundaryNamespace"
                )
            self.boundary_namespace = boundary_namespace
        if source_language is not None:
            self.source_language = str(source_language)

        supplied_ast = isinstance(node_or_path, ast.AST)
        if supplied_ast:
            tree = node_or_path
        elif isinstance(node_or_path, str) and os.path.exists(node_or_path):
            filename = filename or node_or_path
            with open(node_or_path, "r", encoding="utf-8") as stream:
                tree = ast.parse(stream.read(), filename=filename)
        elif isinstance(node_or_path, str):
            try:
                tree = ast.parse(node_or_path, filename=filename or "<string>")
            except Exception as exc:
                raise ValueError(f"Could not parse string as source code: {exc}") from exc
        else:
            raise TypeError(
                "build_from_ast expects an AST node, a filename, or a source string"
            )

        def _context_definition(call):
            """The ``FunctionDef`` a context expression names, or ``None``.

            Resolution lives here rather than in the rewrite because only the
            ingesting tree knows how its own names bind. A manager that cannot
            be read keeps its ``with``, which keeps whatever blocker it had --
            silently dropping an unreadable context is the failure to avoid.
            """

            holder = call.func
            if not (isinstance(holder, ast.Attribute)
                    and isinstance(holder.value, ast.Name)):
                return None
            module = None
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for alias in node.names:
                        if (alias.asname or alias.name) == holder.value.id:
                            module = f"{node.module}.{alias.name}"
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if (alias.asname
                                or alias.name.split(".")[0]) == holder.value.id:
                            module = alias.name
            if module is None:
                return None
            try:
                target = getattr(
                    importlib.import_module(module), holder.attr, None,
                )
                # A @contextmanager wraps the generator that holds the halves.
                target = getattr(target, "__wrapped__", target)
                body = ast.parse(
                    textwrap.dedent(inspect.getsource(target))
                ).body
            except Exception:  # noqa: BLE001 -- unreadable is not fatal
                return None
            return body[0] if body and isinstance(
                body[0], ast.FunctionDef) else None

        # A context manager is a get/set on a slot, not control flow, so it is
        # turned into the statements it already is the moment the AST arrives
        # -- the same treatment the walrus gets below, and for the same reason:
        # nothing downstream should have to learn the construct.
        tree = inline_context_managers(tree, _context_definition)
        # The module every ``source_span`` row of the submitted program's own
        # definitions lives in (plan 60, section 1.1).  An explicit filename
        # is the authored module identity, and a tree already stamped by its
        # producer keeps that identity.  A bare in-memory submission has no
        # Python module name, so its exact syntax is its stable source scope.
        # Using the shared spelling ``<string>`` made two independent source
        # submissions propose different class/method facts on one concordance
        # row (for example two unrelated ``Bucket.__init__`` declarations).
        # Content-addressing that otherwise-anonymous scope keeps the source
        # chain exact before any declaration is posted; no later pass has to
        # distinguish or rebuild the declarations.
        source_module_identity = _source_module_identity(tree, filename)
        tree._turing_source_module = source_module_identity
        # Generated source (``source_cells``: top-level definition name ->
        # the book cell of the declaration it was generated from): every node
        # of that definition carries its declaration cell, the module all of
        # them, and ``post_source_span`` derives the spans from them.
        # The values are ``SourceDefinition`` identities, never book cells:
        # the stamps outlive this book (see ``SourceDefinition``).
        stamp_generated_source_cells(tree, source_cells)

        retained = () if retain is None else (
            (retain,) if inspect.isclass(retain) else tuple(retain)
        )
        retained_identities = []
        existing_classes = {
            definition.name
            for definition in getattr(tree, "body", ())
            if isinstance(definition, ast.ClassDef)
        }
        record_classes = () if source_record_classes is None else tuple(
            source_record_classes
        )
        from ...compiler.concordance_declarations import (
            CONTRACT_DEMAND, CONTRACT_DEMAND_PAGE, DemandFact, DemandKind,
            INGESTION, SOURCE_RECORD_CLASS,
        )
        from ...compiler.identity_concordance import (
            Derived, Mode, Novel, current_identity_book,
        )

        book = current_identity_book()

        def post_contract_demand(kind, identity, record=None):
            """One ``contract_demand`` root: what the extraction contract
            asked for (plan 60, section 3.3), NOVEL, no minted id."""

            return book.post(
                CONTRACT_DEMAND_PAGE, (kind, str(identity)), DemandFact(record),
                stage=INGESTION, provenance=Novel(CONTRACT_DEMAND, ()),
                mode=Mode.CONCORD,
            )

        def external_class_identity(external_class):
            return (
                f"{getattr(external_class, '__module__', '')}."
                f"{getattr(external_class, '__qualname__', external_class.__name__)}"
            ).strip(".")

        retain_demands = {
            external_class_identity(retained_class): post_contract_demand(
                DemandKind.RETAIN, external_class_identity(retained_class),
            )
            for retained_class in retained if inspect.isclass(retained_class)
        }
        record_demands = {
            external_class_identity(record_class): post_contract_demand(
                DemandKind.PARAMETER_RECORD,
                external_class_identity(record_class),
            )
            for record_class in record_classes if inspect.isclass(record_class)
        }
        for record in tuple(source_parameter_records or ()):
            post_contract_demand(
                DemandKind.PARAMETER_RECORD,
                f"{record.get('function')}.{record.get('parameter')}",
                dict(record),
            )
        for root in dict.fromkeys(map(str, (
            *tuple(pursuit_roots or ()),
            *tuple(activation_roots or ()),
        ))):
            post_contract_demand(DemandKind.PURSUIT_ROOT, root)

        def ingest_external_class(external_class, *, selected):
            if not inspect.isclass(external_class):
                raise TypeError(
                    "external source records must be class objects"
                )
            identity = external_class.__name__
            if selected:
                retained_identities.append(identity)
            qualified_identity = external_class_identity(external_class)
            if identity in existing_classes:
                definition = next(
                    candidate
                    for candidate in tree.body
                    if isinstance(candidate, ast.ClassDef)
                    and candidate.name == identity
                )
            else:
                definition = _source_ast_definition(external_class)
                if not isinstance(definition, ast.ClassDef):
                    raise ValueError(
                        f"cannot ingest source record {external_class!r}: "
                        "source is unavailable"
                    )
                definition = _attach_external_methods(
                    external_class, definition,
                )
                if retained_ast_normalizers:
                    retained_module = ast.Module(
                        body=[definition], type_ignores=[]
                    )
                    for normalize in retained_ast_normalizers:
                        normalize(retained_module)
                    ast.fix_missing_locations(retained_module)
                    definition = retained_module.body[0]
                tree.body.append(definition)
                existing_classes.add(identity)
            retained_qualname = str(getattr(
                external_class, "__qualname__", external_class.__name__,
            ))
            definition._python_record_identity_keys = (
                qualified_identity,
                retained_qualname,
                str(external_class.__name__),
            )
            # The retained class's span rows live in its defining module
            # under its live qualified name (plan 60, section 1.1).  Only the
            # span identity is stamped: ``_python_source_identity`` would
            # change how pursuit and the class schema key this definition.
            if _source_definition_identity(definition) is None:
                definition._turing_source_module = str(
                    getattr(external_class, "__module__", "")
                )
                definition._turing_source_qualname = retained_qualname
            # A retained class is external source. Its method free names live
            # in the defining module, not in the submitted program's globals.
            # Preserve that exact lexical environment so source pursuit can
            # follow method dependencies instead of leaving helper calls as
            # unresolved tokens. No value is executed or instantiated here.
            retained_bindings = _ast_definition_bindings(external_class)
            definition._python_bindings = _reducer_facing_bindings(
                retained_bindings
            )
            for member in definition.body:
                if isinstance(
                    member, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    member._python_bindings = definition._python_bindings
            page = book.page(SOURCE_RECORD_CLASS)
            row = (qualified_identity,)
            incumbent = page.latest(row)
            if incumbent is not None and incumbent is not definition:
                raise ValueError(
                    "source record class concordance disagreement for "
                    f"{qualified_identity!r}"
                )
            if incumbent is None:
                # DERIVED from the demand that asked for the class (RETAIN
                # or PARAMETER_RECORD) and the ClassDef's own span (plan
                # 60, section 3.6).
                demand = (
                    retain_demands.get(qualified_identity)
                    if selected else record_demands.get(qualified_identity)
                )
                span = post_source_span(definition, definition)
                book.post(
                    SOURCE_RECORD_CLASS, row, definition, stage=INGESTION,
                    provenance=Derived(tuple(
                        cell for cell in (demand, span) if cell is not None
                    )),
                    mode=Mode.CONCORD,
                )
            return definition

        for retained_class in retained:
            ingest_external_class(retained_class, selected=True)
        record_definitions = tuple(
            ingest_external_class(record_class, selected=False)
            for record_class in record_classes
        )

        # Program-ABI record bindings are already the authoritative answer to
        # the source-level type of a boundary parameter.  Publish that answer
        # to source pursuit before it decides which method bodies are live.
        # The value is the exact class AST already present in this graph, so
        # method selection continues through the normal source-method
        # concordance and never constructs a Python object or a stand-in.
        def qualified_definitions(body, prefix=()):
            for definition in body:
                if isinstance(definition, ast.ClassDef):
                    yield from qualified_definitions(
                        definition.body, (*prefix, definition.name),
                    )
                elif isinstance(
                    definition, (ast.FunctionDef, ast.AsyncFunctionDef),
                ):
                    qualified = ".".join((*prefix, definition.name))
                    yield qualified, definition

        parameter_records = tuple(source_parameter_records or ())
        latent_dependency_seed_definitions = tuple(
            member
            for owner in record_definitions
            for member in owner.body
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        dependency_seed_definitions = []
        record_class_page = current_identity_book().page(
            "source_record_class_concordance"
        )
        for qualified_name, definition in qualified_definitions(tree.body):
            for record in parameter_records:
                if not fnmatchcase(
                    qualified_name, str(record.get("function") or ""),
                ):
                    continue
                owner = record_class_page.latest((str(record["identity"]),))
                if not isinstance(owner, ast.ClassDef):
                    continue
                parameter = str(record["parameter"])
                selected = [
                    member
                    for call in ast.walk(definition)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == parameter
                    for member in owner.body
                    if isinstance(member, (
                        ast.FunctionDef, ast.AsyncFunctionDef,
                    ))
                    and member.name == call.func.attr
                ]
                # Follow only same-owner method edges here. The class graph
                # owns those calls physically; this traversal merely finds
                # each reachable method's module-level source dependencies.
                pending = list(selected)
                seen_methods = set()
                while pending:
                    method = pending.pop(0)
                    if id(method) in seen_methods:
                        continue
                    seen_methods.add(id(method))
                    dependency_seed_definitions.append(method)
                    pending.extend(
                        member
                        for call in ast.walk(method)
                        if isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.value.id in {"self", "cls"}
                        for member in owner.body
                        if isinstance(member, (
                            ast.FunctionDef, ast.AsyncFunctionDef,
                        ))
                        and member.name == call.func.attr
                    )

        # Dissolve recognised spans at the seam -- before parent-expansion, IR
        # mapping, state-machine planning, and the normalizer each walk the
        # tree -- so a repr-expanded feed array is collapsed exactly once and
        # never seen expanded again by any downstream pass.
        tree = _lower_consumed_generator_loops(tree)
        tree = dissolve_spans(tree)

        if not resolve_unresolved_parents:
            # Without pursuit the tree already holds every definition; a
            # returned closure becomes a capture record before spans and
            # pursuit activity are stamped (closure_values.py).
            self._closure_value_receipts = lower_returned_closures(tree)
        parent_links = ()
        unresolved_calls = ()
        self._graph_profile_verbose = bool(profile_verbose) or bool(
            os.environ.get("TURING_GRAPH_BUILD_VERBOSE", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self._graph_progress = progress
        self._graph_build_counter = 0
        if not resolve_unresolved_parents:
            # No pursuit runs, so none marks what is being compiled.  With no
            # roots, pursuit's own rule is that every authored definition is
            # active; a build that does not pursue applies the same rule, and
            # the demand is the module's own span.
            from ...compiler.concordance_declarations import PURSUIT

            _annotate_visual_source_owners(tree)
            module_span = post_source_span(tree, tree, stage=PURSUIT)
            for definition in (
                node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ):
                _mark_source_pursuit_active(definition, demand=module_span)
        if resolve_unresolved_parents:
            bindings = dict(getattr(self, "python_bindings", {}) or {})
            bindings.update(parent_bindings or {})
            tree, parent_links, unresolved_calls, root_bindings = (
                _expand_unresolved_ast_parents(
                tree,
                bindings,
                    package=getattr(self, "python_package", None),
                    include=parent_include,
                    pursuit_roots=pursuit_roots,
                    activation_roots=activation_roots,
                    dependency_seed_definitions=tuple(
                        definition
                        for index, definition
                        in enumerate(dependency_seed_definitions)
                        if all(
                            definition is not prior
                            for prior
                            in dependency_seed_definitions[:index]
                        )
                    ),
                    latent_dependency_seed_definitions=(
                        latent_dependency_seed_definitions
                    ),
                    tensor_code_references=tensor_code_references,
                    source_ast_normalizers=source_ast_normalizers,
                    profile_verbose=profile_verbose,
                    progress=progress,
                )
            )
            # The real imports this just resolved (importlib, against
            # ``python_package``) previously never left this call --
            # ``static_bindings`` (topological_reducer.py), the actual
            # lookup an ordinary Name resolves against, only ever saw
            # whatever ``python_bindings`` the caller supplied up front,
            # never anything discovered here.  A name imported by the
            # source itself (``from .machine_path_forest import
            # MachinePathHeadStatus``) was real and resolved, just
            # discarded before reduction could ever see it.
            # ``parent_bindings`` name the classes of the entry's formals
            # (the host's actuals): lookup context for pursuit only.  A
            # formal is a parameter, never a static global of the program.
            for name, value in (parent_bindings or {}).items():
                if root_bindings.get(name) is value and name not in (
                    getattr(self, "python_bindings", {}) or {}
                ):
                    root_bindings.pop(name)
            self.python_bindings = root_bindings
            # Source pursuit is what resolves ``open``/``Path.open`` to the
            # extraction contract's shell-file boundary. Lower the lexical
            # resource scope only now, from that exact receipt; doing it before
            # pursuit would have to guess from spelling and doing it after graph
            # construction would leave a false control-divergence ``With``.
            if source_control_normalizers:
                # Resolve basic native operation/result contracts before
                # converting exception syntax. Resources still retain their
                # authored With until that conversion has captured cleanup.
                tree = lower_python_threading(tree, lower_resources=False)
                for normalize in source_control_normalizers:
                    normalize(tree)
            tree = lower_python_shell_file_contexts(tree)
            tree = lower_python_threading(tree)
            # Pursuit has gathered every definition that can name a
            # closure-returning function, so the whole-tree conversion sees
            # all of its call sites (closure_values.py).
            self._closure_value_receipts = lower_returned_closures(tree)
            dispatch_operations = tuple(getattr(tree, "_turing_dispatch_operations", ()))
            if dispatch_operations:
                self.G.graph["dispatch_operations"] = dispatch_operations
            shell_file_contexts = tuple(
                getattr(tree, "_turing_shell_file_contexts", ()) or ()
            )
            if shell_file_contexts:
                self.G.graph["shell_file_contexts"] = shell_file_contexts
            # The pickle scopes the special cases replaced by tensor-payload
            # host calls (python_special_cases._PickleTensorPayloadLowerer).
            tensor_payload_scopes = tuple(
                getattr(tree, "_turing_tensor_payload_scopes", ()) or ()
            )
            if tensor_payload_scopes:
                self.G.graph["tensor_payload_scopes"] = tensor_payload_scopes
            if parent_include is not None and hasattr(parent_include, "receipts"):
                self.G.graph["extraction_contract_receipts"] = (
                    parent_include.receipts()
                )
                self.G.graph["extraction_contract_fingerprint"] = getattr(
                    parent_include, "fingerprint", None
                )
                execution = getattr(parent_include, "execution", None)
                if execution is not None and hasattr(execution, "receipt"):
                    self.G.graph["execution_contract"] = execution.receipt()

        # Pursuit has finished rewriting the tree: stamp every node's span
        # row and index the owning definitions (plan 60, section 1.5) before
        # the map IR and the parameter annotations describe it.  The index is
        # an in-process lookup for ``ensure_node``, never a fact.
        self._source_owner_index = _annotate_visual_source_owners(tree)
        for definition in ast.walk(tree):
            post_source_parameter_defaults(definition)
        # The scope every ``ingestion_value`` row this build posts lives in
        # (``ensure_node``); ingestion ids are unique across one build.
        self.G.graph["ingestion_value_scope"] = book.mint_scope(
            f"ingestion:{tree._turing_source_module}"
        )
        # Preserve class declarations as schema metadata beside the exact AST
        # nodes ProcessGraph is about to ingest; do not create a second AST
        # ingestion path or infer process topology from them.
        self.G.graph["map_ir"] = _map_ir_from_ast(tree)
        # Parameter annotations are part of the authored ABI, not live
        # Python-callable state.  Preserve their exact AST spellings per
        # lexical function so repository-SSA linking can type a detached
        # callee long after ``python_callable`` has deliberately been removed.
        # Each is a ``parameter_annotation`` row DERIVED from the ``arg``
        # span (plan 60, section 3.4); the dict is materialized from the page.
        from ...compiler.concordance_declarations import (
            CLASS_DECLARATION, FUNCTION_RETURN_ANNOTATION,
            PARAMETER_ANNOTATION,
        )

        annotation_rows = []
        # Program: ``close_region_feed_set(program: FusedProgram)`` defined
        # NESTED inside another function.  Wrong record: only top-level
        # functions and class members got a PARAMETER_ANNOTATION row, so the
        # consumer join for the nested function found no declaration.  Rule:
        # every authored function, nested or not, posts its annotation rows
        # at this stage with the same provenance cells.
        for definition in (tree,):
            functions = tuple(
                node for node in ast.walk(definition)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            live_definition = {}
            for function in sorted(
                functions, key=lambda node: (node.lineno, node.col_offset),
            ):
                function_span = post_source_span(function, function)
                if function_span is not None:
                    live_definition[tuple(map(str, function_span.row[:2]))] = function
            for function in functions:
                arguments = function.args
                parameters = (
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                    *((arguments.vararg,) if arguments.vararg else ()),
                    *((arguments.kwarg,) if arguments.kwarg else ()),
                )
                function_span = post_source_span(function, function)
                if function_span is None:
                    raise ValueError("parameter annotations require an authored source identity")
                module_name, identity = function_span.row[:2]
                # Program: ``EngineCycleSim.stalled``, a property getter
                # ``-> bool`` and its setter ``-> None``.  Wrong record:
                # both posted their annotations under the one qualified name
                # and the setter's ``None`` disagreed with the getter's
                # ``bool``.  Rule: as ``hold_authored`` holds, Python rebinds
                # the name and the LAST definition is the live one; only it
                # states the name's annotations.
                if live_definition.get((module_name, str(identity))) is not function:
                    continue
                # Whole-book compilation pursues IdentityBook.mint_scope as
                # a lifted top-level definition beside the module mint_scope.
                # Its AST name is still mint_scope, but its source cell already
                # owns the full qualified identity. Rebuilding that identity
                # from the lifted name conflated stage: Any with Stage | None.
                annotation_rows.append(((module_name, identity), ()))
                # Lane D, D2.  ``def single(n) -> list[int]`` (corpus c215):
                # the return annotation is authored ABI exactly as the
                # parameters' are, but no page held it, so a caller's
                # ``single(n)[0]`` had no element class until the callee's
                # linked ABI arrived.  Post it beside the parameters, from
                # its own span and the classes it names.
                if function.returns is not None:
                    returns_span = post_source_span(function, function.returns)
                    if returns_span is not None:
                        return_sources = [returns_span]
                        # A lifted helper can import a class already declared
                        # on this book. Resolve its own annotation binding
                        # before joining that declaration to the return span.
                        annotation = function.returns
                        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                            try:
                                annotation = ast.parse(annotation.value, mode="eval").body
                            except SyntaxError:
                                annotation = None
                        result_type = _resolve_ast_parent_reference(
                            annotation, getattr(function, "_python_bindings", None) or {},
                        )
                        if inspect.isclass(result_type):
                            declared = book.latest_ref(CLASS_DECLARATION, (
                                result_type.__module__, result_type.__qualname__,
                            ))
                            if declared is not None:
                                return_sources.append(declared)
                        for name in dict.fromkeys(
                            node.id for node in ast.walk(function.returns)
                            if isinstance(node, ast.Name)
                        ):
                            declared_class = book.latest_ref(
                                CLASS_DECLARATION, (module_name, str(name)),
                            )
                            if declared_class is not None:
                                return_sources.append(declared_class)
                        book.post(
                            FUNCTION_RETURN_ANNOTATION,
                            (module_name, str(identity)),
                            ast.unparse(function.returns),
                            stage=INGESTION,
                            provenance=Derived(tuple(dict.fromkeys(
                                return_sources
                            ))),
                            mode=Mode.CONCORD,
                        )
                for parameter in parameters:
                    # The called inventory (compiler/called_inventory.py): the
                    # class the callers pass for this formal is the formal's
                    # evidence where no annotation states one.  An annotation
                    # that does not admit the inventory's class is a named
                    # refusal, never a silent preference.
                    from ...compiler.called_inventory import called_class
                    inventory = called_class(
                        book, str(identity), str(parameter.arg),
                    )
                    inventory_cell = None
                    annotation_node = parameter.annotation
                    if parameter.annotation is None:
                        if inventory is None:
                            continue
                    else:
                        if inventory is not None:
                            inventory_cell = inventory[1]
                            admitted = {
                                node.id for node in ast.walk(parameter.annotation)
                                if isinstance(node, ast.Name)
                            }
                            # ``list[int]`` is admitted by an annotation that
                            # names the container and admits the element class.
                            head, _, element = inventory[0].partition("[")
                            element = element.rstrip("]")
                            if element:
                                spelled_ok = head in admitted and (
                                    element in admitted
                                    or (element == "bool" and "int" in admitted)
                                    or (element in ("bool", "int")
                                        and "float" in admitted)
                                )
                            else:
                                spelled_ok = inventory[0] in admitted or (
                                    (inventory[0] == "bool" and "int" in admitted)
                                    or (inventory[0] in ("bool", "int")
                                        and "float" in admitted)
                                )
                            # Mapping[str, float] supplied by the host is
                            # also the exact annotation this ingestion path
                            # installed. Splitting at '[' treated 'str, float'
                            # as one class and rejected a record against
                            # itself. Exact annotation structure is sufficient
                            # evidence; no member type is inferred or widened.
                            spelled_ok = spelled_ok or ast.dump(
                                ast.parse(inventory[0], mode="eval").body,
                                include_attributes=False,
                            ) == ast.dump(parameter.annotation, include_attributes=False)
                            if not spelled_ok:
                                raise ValueError(
                                    f"formal {parameter.arg} of {identity} is "
                                    f"annotated {ast.unparse(parameter.annotation)} "
                                    f"but its call records pass {inventory[0]}"
                                )
                    row = (module_name, str(identity), str(parameter.arg))
                    parameter_span = post_source_span(function, parameter)
                    if parameter_span is None:
                        continue
                    parameter_sources = [parameter_span]
                    if inventory_cell is not None:
                        parameter_sources.append(inventory_cell)
                    for name in dict.fromkeys(
                        node.id for node in ast.walk(annotation_node)
                        if isinstance(node, ast.Name)
                    ):
                        declared_class = book.latest_ref(
                            CLASS_DECLARATION,
                            (module_name, str(name)),
                        )
                        if declared_class is not None:
                            parameter_sources.append(declared_class)
                    book.post(
                        PARAMETER_ANNOTATION, row,
                        ast.unparse(annotation_node),
                        stage=INGESTION,
                        provenance=Derived(tuple(dict.fromkeys(
                            parameter_sources
                        ))),
                        mode=Mode.CONCORD,
                    )
                    annotation_rows.append(((module_name, identity), row))
        annotation_page = book.page(PARAMETER_ANNOTATION)
        function_parameter_annotations = {}
        for identity, row in annotation_rows:
            parameters = function_parameter_annotations.setdefault(identity, {})
            if row:
                parameters[row[2]] = annotation_page.latest(row)
        self.G.graph["function_parameter_annotations"] = (
            function_parameter_annotations
        )
        if retained_identities:
            self.G.graph["map_ir"]["selected_class_identities"] = tuple(
                dict.fromkeys(retained_identities)
            )
        # A name being a locally-defined class is a fact about the source,
        # known the moment ``map_ir`` sees its ``ClassDef`` -- not something
        # later passes should rediscover (or, absent that, fall through to
        # treating the name as an unresolved external). Publish it here,
        # once, so every later stage that creates or resolves a call to
        # this name reads the same authoritative answer: the view is
        # materialized from the ``class_declaration`` rows the map IR posted.
        class_page = book.page(CLASS_DECLARATION)
        class_names = []
        for item in self.G.graph["map_ir"].get("objects", ()):
            span_row = item.get("class_node_id")
            declared = (
                None if span_row is None else class_page.latest(
                    tuple(span_row[:2]),
                )
            )
            class_names.append(
                str(declared.class_name) if declared is not None
                else str(item["class_name"])
            )
        self.G.graph["class_definitions"] = frozenset(class_names)
        from ...compiler.state_machine_ast import plan_marked_state_machines
        state_machine_plans, state_machine_shortfalls = (
            plan_marked_state_machines(tree)
        )
        self.G.graph["state_machine_controls"] = state_machine_plans
        self.G.graph["state_machine_control_shortfalls"] = (
            state_machine_shortfalls
        )
        if semantic is None:
            semantic = not supplied_ast and not resolve_unresolved_parents
        if semantic:
            from ...compiler.ast_process_graph import build_semantic_ast

            return build_semantic_ast(self, tree, filename=filename)
        # Special-cased statement constructs, handled in the ingestion
        # special-cases area (node_special_cases): a walrus in a once-evaluated
        # position is hoisted to a plain assignment so no raw NamedExpr leaks to
        # the deep compiler, and an annotated assignment becomes an ordinary
        # assignment whose declared type is captured as metadata (the real type
        # annotator) rather than discarded.
        tree = hoist_walrus_assignments(tree)
        # A two-argument constant-name lookup uses the ordinary field path.
        # The three-argument form keeps its default until presence is proved.
        tree = fold_constant_getattr(tree)
        # ``obj[...]`` carries an inexpressible Ellipsis; expand it to an
        # ndim-driven full-slice index so the subscript grows an explicit
        # dependency on ``obj.ndim`` (known deterministically before it fires)
        # instead of an opaque literal.
        tree = expand_ellipsis_subscripts(tree)
        self.G.graph["type_annotations"] = {
            **(self.G.graph.get("type_annotations") or {}),
            **annotate_types(tree),
        }
        tree = ast.fix_missing_locations(tree)
        # Re-stamp after the walrus/getattr/ellipsis rewrites: ``ensure_node``
        # posts each node's ``ingestion_value`` row from the final tree.
        self._source_owner_index = _annotate_visual_source_owners(tree)

        if profile_verbose:
            print(
                "[ast-build-profile] begin build_graph "
                f"definitions={sum(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for item in ast.walk(tree))} "
                f"nodes={sum(1 for _ in ast.walk(tree))}",
                flush=True,
            )
            build_started = time.perf_counter()
        root = self.build_graph(tree, *args, progress=progress, **kwargs)
        if profile_verbose:
            print(
                "[ast-build-profile] complete build_graph "
                f"graph_nodes={self.G.number_of_nodes()} "
                f"graph_edges={self.G.number_of_edges()} "
                f"elapsed={time.perf_counter() - build_started:.3f}s",
                flush=True,
            )
        # The schema-node view is the ``schema_node`` page's ingestion rows
        # (posted by ``ensure_node``), replacing the pre-build ``id()`` tuples
        # (plan 60, section 3.3 (d)); a root is the schema statement itself.
        from ...compiler.concordance_declarations import SCHEMA_NODE

        schema_rows = book.page(SCHEMA_NODE).scope_rows(
            self.G.graph["ingestion_value_scope"]
        )
        map_ir = self.G.graph["map_ir"]
        map_ir["schema_node_ids"] = tuple(int(row[1]) for row in schema_rows)
        map_ir["schema_roots"] = tuple(
            int(row[1]) for row in schema_rows
            if isinstance(
                self.G.nodes.get(row[1], {}).get("expr_obj"), ast.AnnAssign,
            )
        )
        # Occurrence policy is attached while the dependency worklist reaches
        # its fixed point. Some call nodes may already have been materialized
        # by an earlier AST walk, so publish the final receipts onto their
        # canonical graph nodes here as well.
        for node_id, data in self.G.nodes(data=True):
            occurrence_receipts = tuple(getattr(
                data.get("expr_obj"),
                "_extraction_occurrences",
                (),
            ) or ())
            if occurrence_receipts:
                data.setdefault("attributes", {})[
                    "extraction_occurrences"
                ] = occurrence_receipts
                data.setdefault("extra_args", {})[
                    "extraction_occurrences"
                ] = occurrence_receipts
        for definition, call in parent_links:
            definition_id = id(definition)
            call_id = id(call)
            if definition_id not in self.G or call_id not in self.G:
                continue
            self.connect(
                definition_id,
                call_id,
                "definition",
                "callee",
            )
            self.G.nodes[call_id].setdefault("attributes", {})[
                "resolved_ast_parent"
            ] = definition_id
        if resolve_unresolved_parents:
            self.G.graph["resolved_ast_parent_count"] = len(parent_links)
            self.G.graph["unresolved_ast_calls"] = unresolved_calls
            self.G.graph["extraction_boundary_calls"] = tuple(
                call for call in unresolved_calls
                if call.get("extraction_contract") is not None
            )
            self.G.graph["rejected_extraction_calls"] = tuple(
                call for call in unresolved_calls
                if (call.get("extraction_contract") or {}).get("action")
                == "reject"
            )
            missing_parent_calls = tuple(
                call
                for call in unresolved_calls
                if call["reason"] == "missing_source_parent"
            )
            self.G.graph["missing_ast_parent_calls"] = missing_parent_calls
            self.G.graph["ast_parent_closure_complete"] = (
                not missing_parent_calls
            )
            if missing_parent_calls:
                raise RuntimeError(
                    "AST parent ingestion did not reach a source-definition "
                    f"fixed point: {missing_parent_calls!r}"
                )
        return root
    
    def finalize_graph_with_outputs(self):
        """
        Ensure every node satisfies its min_outputs.
        If missing, generate explicit Store nodes to fulfill output slots.
        """
        for nid in list(self.G.nodes):
            node_data = self.G.nodes[nid]
            op_type = node_data['type']
            sig = operator_signatures.get(op_type, operator_signatures['Default'])
            min_outputs = sig.get('min_outputs', 1)
            current_outputs = len(node_data['children'])
            store_id = node_data.get('store_id', None)
            while current_outputs < min_outputs:
                store_label = f"Store[{nid}:{current_outputs}]"
                store_node_id = id(store_label)
                #print(f"store_node_id: {store_node_id}, store_label: {store_label}, store_id: {store_id}")
                domain_node = DomainNode(
                    shape=(1, 1, 1),  # default shape for store nodes
                    unit_size=1,  # default unit size for store nodes
                )
                dom_id = id(domain_node)
                domain_node.id = dom_id  # ensure domain node has a unique ID
                with self.graph_mutation():
                    self.G.add_node(
                        store_node_id,
                        label=store_label,
                        type="Store",
                        domain_node=domain_node,
                        store_id=store_id,
                        expr_obj=store_label,
                        parents=[],
                        children=[]
                    )

                    edge = Edge(
                        id = (nid, store_node_id, 'output', 'result'),
                        operation = None,
                        source = nid,
                        store_id = store_id,
                        target = store_node_id,
                    )
                    # Step 9 (plan 100, 1.2): the store's one operand edge
                    # is a row; the one writer materializes ``parents``,
                    # ``children`` and the networkx edge.
                    from ...common.tensors.topological_reducer import (
                        _posted_node_identity_cell, _set_operands,
                        post_derived_node_identity,
                    )
                    from ...compiler.concordance_declarations import (
                        INGEST_EDGE, INGESTION,
                    )

                    # The Store fills an output slot of ``nid``: its row
                    # derives from the producer's cell (edges lane C).
                    if self.G.graph.get("ingestion_value_scope") is not None:
                        post_derived_node_identity(
                            self, store_node_id,
                            (_posted_node_identity_cell(self, nid),),
                            stage=INGESTION,
                        )
                    _set_operands(
                        self, store_node_id, [(nid, 'result')],
                        cause=INGEST_EDGE, edge_payload={'extra': [edge]},
                    )

                current_outputs += 1

            # Handle tracking all indices going into index base nodes
            # As they define the allocation domain
            if op_type == 'IndexedBase':
                dynamic = False
                # Gather all incoming edges
                incoming_edges = self.G.in_edges(nid, data=True)
                index_symbols = []
                numeric_indices = []
                for src, tgt, data in incoming_edges:
                    if src in self.G.nodes:
                        src_node = self.G.nodes[src]
                        src_type = src_node['type']
                        if src_type in ('Symbol', 'Input', 'Var'):
                            dynamic = True
                        label = src_node['label']
                        index_symbols.append((label, src_type))
                        candidate = src_node.get('constant')
                        if candidate is None:
                            candidate = (src_node.get('attributes') or {}).get(
                                'value'
                            )
                        if candidate is None and isinstance(
                            src_node.get('expr_obj'), ast.Constant
                        ):
                            candidate = src_node['expr_obj'].value
                        if candidate is None:
                            candidate = label
                        try:
                            numeric = float(candidate)
                        except (TypeError, ValueError, OverflowError):
                            dynamic = True
                        else:
                            if not math.isfinite(numeric) or not numeric.is_integer():
                                dynamic = True
                            numeric_indices.append(numeric)
                self.G.nodes[nid]['index_symbols'] = index_symbols
                if not index_symbols:
                    self.G.nodes[nid]['domain_shape'] = ()
                elif not dynamic and len(numeric_indices) == len(index_symbols):
                    # If all indices are static, we can set a fixed domain shape
                    # from zero through each integral coordinate.  Every
                    # incoming index is one axis, not one row in a two-column
                    # ``(label, type)`` table.
                    extents = [
                        (min(value, 0.0), max(value, 0.0))
                        for value in numeric_indices
                    ]
                    domain_shape = tuple(
                        int(extent[1] - extent[0] + 1) for extent in extents
                    )
                    self.G.nodes[nid]['domain_shape'] = domain_shape
                else:
                    # If dynamic, we cannot set a fixed shape, but we can track the symbols
                    self.G.nodes[nid]['domain_shape'] = "dynamic"
                # Set the domain shape based on index symbols

    def group_edges_by_dataset(self, dataG):
        """
        Returns a nested dict grouping each edge by the (role, level, type) tuples found in its 'extras'.
        Structure: { level: { type: { role: [ (src, tgt), ... ] } } }
        """
        grouped = {}
        if dataG is None or not isinstance(dataG, BitTensorMemoryGraph):
            raise ValueError("dataG must be a valid BitTensorMemoryGraph instance")
        
        for src, tgt, attrs in dataG.edges(data=True):
            for ds in attrs.get('extras', []):
                level, typ, role = ds
                # Initialize nested dicts if needed
                grouped.setdefault(level, {}).setdefault(typ, {}).setdefault('input', [])
                grouped[level][typ].setdefault('intermediate', [])
                grouped[level][typ].setdefault('output', [])
                grouped[level][typ].setdefault(role, []).append((src, tgt))
        return grouped

    def check_set_involvement(self, node, nodeset):
        """
        Check if a node is involved in a nodeset.
        Returns True if the node is part of the nodeset, False otherwise.
        """
        for (lvl, typ, role), candidate_node in nodeset:
            if candidate_node == node:
                return (lvl, typ, role)  # return the role, level, type if involved
        return None  # not involved in this nodeset

    def create_data_flow_dag(self, nodesets, uG):
        # use BitTensorMemoryGraph for data flow DAG
        dataG = BitTensorMemoryGraph(size=0)
        datasets = {}   # will map dataset_id -> set of DomainNode.id
        for dataset_id, ns in nodesets.items():         # unpack the dict item
            datasets[dataset_id] = set()
            # for each process node in this nodeset
            for member in ns.member_nodes:              # Node objects
                proc_nid = member.id                     # matches uG’s node IDs
                if proc_nid not in uG:
                    continue
                dom_node = uG.nodes[proc_nid]['domain_node']
                datasets[dataset_id].add(dom_node.id)
                #print(f"Adding domain node {dom_node.id} for dataset {dataset_id} from process node {proc_nid}")
                # add the domain node as a vertex in the new DAG
                dataG.add_node(
                    dom_node.id,
                    proc_node=proc_nid,
                    label=uG.nodes[proc_nid]['label'],
                    type=uG.nodes[proc_nid]['type'],
                    original_node=proc_nid,
                    domain_node=dom_node,
                    dataset_id=dataset_id,
                )

            import itertools

            # … after you’ve added all nodes …

            # now add every uG edge (in or out) for each member
            for member in ns.member_nodes:
                n = member.id
                for src, tgt in itertools.chain(uG.in_edges(n), uG.out_edges(n)):
                    dom_src = uG.nodes[src]['domain_node'].id
                    dom_tgt = uG.nodes[tgt]['domain_node'].id

                    if dataG.has_edge(dom_src, dom_tgt):
                        dataG.edges[dom_src, dom_tgt].setdefault('extras', []).append(dataset_id)
                    else:
                        dataG.add_edge(dom_src, dom_tgt, extras=[dataset_id])

        return dataG


    def compute_levels(self, method='asap', order='processing', interference_mode='asap-maxslack'):
        """
        Compute levels using ILPScheduler.
        - method='asap' for earliest
        - method='alap' for latest
        """
        self.finalize_graph_with_outputs()  # ensure min_outputs satisfied
        self.levels = self.scheduler.compute_levels(method, order)
        if self._evolution_metagraph is not None and self._evolution_graph is not None:
            # The embedded ProcessGraph scheduler is authoritative. Publish
            # its exact result after finalization so observers never need to
            # (and must not) derive a second schedule from visual topology.
            self._evolution_metagraph.finalize_schedule(
                self._evolution_graph,
                self.levels,
                method=method,
                order=order,
            )
        if not self.materialize_memory:
            return self.levels
        
        
        self.proc_interference_graph, self.proc_lifespans = self.compute_asap_maxslack_interference(interference_mode)
        self.produce_proc_and_mem_bins(self.proc_lifespans)
        self.universal_graph_interference_bins = self.merge_proc_and_mem_graphs(self.G, self.mG, self.process_bins, self.memory_bins, self.proc_interference_graph)
        self.nodesets = self.condense_to_nodesets()
        self.dataG = self.create_data_flow_dag(self.nodesets, self.uG)
        #print exauhstive summary of items produced
        verbose = False
        if verbose:
            print(f"Levels computed: {len(self.levels)} nodes")
            print(f"Process interference graph: {len(self.proc_interference_graph.nodes)} nodes, {len(self.proc_interference_graph.edges)} edges")
            print(f"Memory interference graph: {len(self.mG.nodes)} nodes, {len(self.mG.edges)} edges")
            print(f"Process bins: {len(self.process_bins)} bins")
            print(f"Memory bins: {len(self.memory_bins)} bins")
            print(f"Nodesets: {len(self.nodesets)} sets")
            print(f"Recombinatorics level: {self.recombinatorics_level}")
            print(f"Domain shape: {self.domain_shape}")
            print(f"Universal graph: {len(self.uG.nodes)} nodes, {len(self.uG.edges)} edges")
            print(f"Universal interference bins: {len(self.uGI.nodes)} nodes, {len(self.uGI.edges)} edges")
            print(f"Universal interference graph: {len(self.uGI.nodes)} nodes, {len(self.uGI.edges)} edges")

    def extract_full_process_graph(self):
        nodes = {}
        for nid, data in self.G.nodes(data=True):
            nodes[nid] = {
                'type': data['type'],
                'label': data['label'],
                'expr_obj': data['expr_obj'],
                'parents': list(data['parents']),
                'children': list(data['children']),
                'level': self.levels.get(nid),
            }
        levels_map = {}
        for nid, lvl in self.levels.items():
            levels_map.setdefault(lvl, []).append(nid)
        # include roots list so consumer knows final outputs
        return {'nodes': nodes, 'levels': levels_map, 'roots': list(self.roots)}

    def build_from_expression(self, expr_or_tensor, *domain_dims):
        # bypass SymPy path for a recorded ProvenanceGraph
        from src.turing_machine.turing_provenance import ProvenanceGraph
        if isinstance(expr_or_tensor, sympy.Basic):
            from ...compiler.symbolic_process_graph import (
                ingest_sympy_expression,
            )

            ingest_sympy_expression(self, expr_or_tensor)
            return self
        if isinstance(expr_or_tensor, ProvenanceGraph):
            # Provenance is already a graph.  Import it directly instead of
            # asking the symbolic/AST introspector to interpret the recorder
            # object itself.  Keep the provenance node ids stable so edges,
            # schedules, and downstream SSA values all share one identity.
            self.domain_shape = (1,)
            self.roots = []
            by_idx = {node.idx: node for node in expr_or_tensor.nodes}
            incoming = {idx: [] for idx in by_idx}
            outgoing = {idx: [] for idx in by_idx}
            for edge in expr_or_tensor.edges:
                role = f"arg{edge.arg_pos}"
                incoming[edge.dst_idx].append((edge.src_idx, role))
                outgoing[edge.src_idx].append((edge.dst_idx, role))

            for idx, node in by_idx.items():
                domain_node = DomainNode(shape=(1, 1, 1), unit_size=1)
                domain_node.id = id(domain_node)
                parents = sorted(
                    incoming[idx], key=lambda item: int(item[1][3:])
                )
                children = sorted(
                    outgoing[idx], key=lambda item: int(item[1][3:])
                )
                result_length = node.metadata.get("result_length")
                tensor = (
                    {"dtype": "bit", "shape": (int(result_length),)}
                    if result_length is not None
                    else {}
                )
                with self.graph_mutation():
                    self.G.add_node(
                        idx,
                        label=node.op,
                        type=node.op,
                        op=node.op,
                        expr_obj=node,
                        extra_args={
                            "kwargs": dict(node.kwargs),
                            "arg_ids": tuple(node.args),
                            "out_obj_id": node.out_obj_id,
                            "metadata": dict(node.metadata),
                        },
                        attributes=dict(node.kwargs),
                        metadata=dict(node.metadata),
                        constant=None,
                        tensor=tensor,
                        bit_quanta=(
                            {
                                "quanta": int(result_length),
                                "bits_per_quantum": 1,
                                "pid_domains": (),
                                "source_nodes": tuple(parent for parent, _ in parents),
                            }
                            if result_length is not None
                            else None
                        ),
                        control={"recorded_by": "turing_provenance"},
                        source_span=None,
                        input_roles=tuple(role for _, role in parents),
                        output_roles=("result",),
                        schema_version=1,
                        domain_node=domain_node,
                        store_id=None,
                        parents=parents,
                        children=children,
                    )
                    self.node_map[idx] = node

            for edge in expr_or_tensor.edges:
                role = f"arg{edge.arg_pos}"
                graph_edge = Edge(
                    id=(edge.src_idx, edge.dst_idx, "result", role),
                    operation=None,
                    source=edge.src_idx,
                    target=edge.dst_idx,
                    store_id=None,
                )
                with self.graph_mutation():
                    self.G.add_edge(edge.src_idx, edge.dst_idx, extra=[graph_edge])

            self.roots = [idx for idx in by_idx if not outgoing[idx]]
            return self

        if isinstance(expr_or_tensor, tuple) and isinstance(expr_or_tensor[1], ExpressionTensor):
            registry, et = expr_or_tensor
            #print(registry)
            
            self.domain_shape = et.domain_shape
            self.roots = []
            def expr_fn(*indices):
                idx = et.data[0, -1][indices].item()
                return registry[idx]
            self.build_lateral_graph_across_domain(*self.domain_shape, expr_fn)
        elif callable(expr_or_tensor):
            self.build_lateral_graph_across_domain(*domain_dims, expr_or_tensor)
        else:
            # treat as single scalar SymPy expression (or trivial 1D shape)
            self.domain_shape = (1,)
            self.roots = []
            self.build_graph(expr_or_tensor)


    def to_sympy(self):
        from ...compiler.symbolic_process_graph import (
            process_graph_to_sympy_package,
        )

        return process_graph_to_sympy_package(self)

        # Historical source-schema-specific implementation retained below for
        # archaeology.  The canonical projector above is now authoritative.
        meta = self.extract_full_process_graph()
        nodes_meta = meta['nodes']
        cache = {}

        def emit(nid):
            if nid in cache:
                return cache[nid]
            m = nodes_meta[nid]
            typ = m['type']

            role_map = {}
            for p, role in m['parents']:
                value = emit(p)
                role_map.setdefault(role, []).append(value)

            if typ in ('Store', 'Output'):
                out = emit(m['parents'][0][0])
            elif typ == 'ImaginaryUnit':
                out = sympy.I
            elif typ == 'Symbol':
                out = sympy.Symbol(m['label'])
            elif typ == 'Integer':
                out = sympy.Integer(int(m['label']))
            elif typ in ('One','Zero','NegativeOne'):
                val = {'One':1,'Zero':0,'NegativeOne':-1}[typ]
                out = sympy.Integer(val)
            elif typ == 'IndexedBase':
                out = sympy.IndexedBase(m['label'])
            elif typ == 'Indexed':
                base = role_map.get("base", [])[0]
                indices = role_map.get("index", [])
                out = sympy.Indexed(base, *indices)
            elif typ == 'Idx':
                if "limit" in role_map and len(role_map["limit"]) == 2:
                    out = sympy.Idx(m['label'], (role_map["limit"][0], role_map["limit"][1]))
                elif "limit" in role_map and len(role_map["limit"]) == 1:
                    out = sympy.Idx(m['label'], role_map["limit"][0])
                else:
                    out = sympy.Idx(m['label'])
            elif typ in ('Mul','Add','Pow','Tuple'):
                cls = {'Mul': sympy.Mul, 'Add': sympy.Add, 'Pow': sympy.Pow, 'Tuple': sympy.Tuple}[typ]
                all_args = sum(role_map.values(), [])
                out = cls(*all_args, evaluate=False)
            elif typ == 'Sum':
                expr_obj = m['expr_obj']
                out = sympy.Sum(expr_obj.args[0], expr_obj.limits)
            else:
                expr_obj = m['expr_obj']
                all_args = sum(role_map.values(), [])
                if isinstance(expr_obj, sympy.Function):
                    out = expr_obj.func(*all_args)
                else:
                    raise ValueError(f"Unhandled type: {typ}")
            
            cache[nid] = out
            return out

        # --- Build nested list of expressions from roots ---
        roots_copy = self.roots.copy()

        def build_nested_list(emit_fn, roots, shape):
            if len(shape) == 1:
                return [emit_fn(roots.pop(0)) for _ in range(shape[0])]
            return [build_nested_list(emit_fn, roots, shape[1:]) for _ in range(shape[0])]

        nested_list_exprs = build_nested_list(emit, roots_copy, self.domain_shape)

        # --- Flatten for simplification ---
        def flatten_nested_list(nested):
            flat = []
            for item in nested:
                if isinstance(item, list):
                    flat.extend(flatten_nested_list(item))
                else:
                    flat.append(item)
            return flat

        flat_exprs = flatten_nested_list(nested_list_exprs)

        # --- Simplify / CSE ---
        simplified = [self.full_recombinatorics(e, self.recombinatorics_level) for e in flat_exprs] \
                    if self.recombinatorics_level > 0 else flat_exprs

        replacements, reduced_exprs = sympy.cse(simplified)

        # --- Build registry (defs first, then main) ---
        expression_registry = []
        registry_defs_count = 0

        for sym, defn in replacements:
            expression_registry.append(sympy.Tuple(sym, defn))
            registry_defs_count += 1

        main_start = registry_defs_count
        for expr in reduced_exprs:
            expression_registry.append(expr)

        # --- Build nested list of indices matching domain shape ---
        flat_indices = list(range(main_start, main_start + len(reduced_exprs)))

        def rebuild_nested_list(shape, flat):
            if len(shape) == 1:
                return [flat.pop(0) for _ in range(shape[0])]
            return [rebuild_nested_list(shape[1:], flat) for _ in range(shape[0])]

        nested_list_indices = rebuild_nested_list(self.domain_shape, flat_indices.copy())

        # --- Convert indices to tensor/array ---
        torch = _optional_torch()
        if torch is not None:
            indices_tensor = torch.tensor(nested_list_indices, dtype=torch.long)
            expr_tensor_data = indices_tensor.unsqueeze(0).unsqueeze(0)  # add context and sequence dims
        else:
            indices_tensor = np.array(nested_list_indices, dtype=int)
            expr_tensor_data = np.expand_dims(np.expand_dims(indices_tensor, 0), 0)

        # --- Build ExpressionTensor ---
        et = ExpressionTensor(
            contexts=[0],
            sequence_length=1,
            domain_shape=self.domain_shape,
            function_index=None
        )
        et.data = expr_tensor_data

        return expression_registry, et

    def run(self, data_sources, operator_funcs=None):
        import numpy as np
        if operator_funcs is None:
            operator_funcs = {}

        results = {}

        # Compose final lookup
        op_dispatch = {**default_funcs, **operator_funcs}

        # Traverse levels in order
        for lvl in sorted(set(self.levels.values())):
            for nid, node_level in self.levels.items():
                if node_level != lvl:
                    continue

                node_data = self.G.nodes[nid]
                typ = node_data['type']
                parents = node_data['parents']

                if not parents:
                    results[nid] = data_sources.get(node_data['label'], node_data['expr_obj'])
                else:
                    role_map = {}
                    for parent_id, role in parents:
                        val = results[parent_id]
                        role_map.setdefault(role, []).append(val)
                    func = op_dispatch.get(typ)
                    if not func:
                        raise TypeError(f"No handler for node type '{typ}'")
                    results[nid] = func(role_map)



        # Build the nested structure according to store_id
        tensor_data = self._create_nested_data_container(self.domain_shape)

        for nid, data in self.G.nodes(data=True):
            break #diagnostic avoidance
            if data['type'] == 'Store':

                if isinstance(results[nid], np.ndarray):
                    # diagnostic dump
                    print(f"Node {nid} ({node_data['label']}): Result is numpy array with shape {results[nid].shape}")
                    
                

                store_idx = data.get('store_id')
                value = results.get(nid)
                if store_idx is not None:
                    self._insert_into_nested(tensor_data, store_idx, value)

        return ExpressionTensor(data=tensor_data, domain_shape=self.domain_shape)

    def consumer_at(self, src):
        """
        Return the real consumer queue if it exists.
        Otherwise, **soft-fail** by returning the dummy queue that
        always yields random floats, so upstream logic keeps running.
        """
        q = self.consumer_queues.get(src)   # whatever container you use
        if q is not None:
            return q
        # soft-fail: keep the pipeline alive
        return _DUMMY_QUEUE
        
    ###############################################################################
    #  Improved single-step executor
    ###############################################################################
    def run_process_node(self, proc_id: int, incoming_value=None):
        """
        Execute a single *process* node (identified by ``proc_id``) once all of its
        mandatory inputs have arrived.

        Parameters
        ----------
        proc_id : int
            The node-id used in ``self.G`` for the process node we are about to run.
        incoming_value : Any, optional
            Fresh data that has just landed in one of this node’s DomainNode
            buffers.  We **cache** it but do *not* rely on the caller to tell us
            which role it belongs to – that information is on the edge metadata.

        Returns
        -------
        result : Any
            • The computed value for ``proc_id`` **once the node is ready**.  
            • *None* if the node is still waiting on other inputs.
        """

        # ------------------------------------------------------------------ setup
        if not hasattr(self, "_value_cache"):
            self._value_cache: dict[int, Any] = {}        # finalised results
        if not hasattr(self, "_pending_inputs"):
            # role-map under construction for each node:  role -> [values …]
            self._pending_inputs: dict[int, dict[str, list]] = {}

        if proc_id in self._value_cache:          # already evaluated
            return self._value_cache[proc_id]

        node_meta   = self.G.nodes[proc_id]
        parents     = node_meta.get("parents", [])
        node_type   = node_meta["type"]

        # ----------------------------------------------------------------- stash the *incoming* value (if any)
        #   We know *which* parent delivered it by consulting the process-graph
        #   edges looking at producer_role / consumer_role pairs stored in Edge.extra.
        if incoming_value is not None:
            for p_id, _ in parents:
                if not self.G.has_edge(p_id, proc_id):
                    continue
                for e in self.G[p_id][proc_id].get("extra", []):
                    if getattr(e, "target", None) == proc_id:
                        role = e.id[3]                     # consumer_role
                        self._pending_inputs \
                            .setdefault(proc_id, {}) \
                            .setdefault(role,   []) \
                            .append(incoming_value)
                        break

        # --------------------------------------------------------- are we “ready”?
        sig          = operator_signatures.get(node_type, operator_signatures["Default"])
        min_inputs   = sig.get("min_inputs", 0)
        pending_roles= self._pending_inputs.get(proc_id, {})
        have_inputs  = sum(len(v) for v in pending_roles.values())

        # If the operator needs more data, just return – we will be called again
        if have_inputs < min_inputs:
            return None

        # ------------------------------------------------------------- build role_map
        role_map: dict[str, list] = pending_roles.copy()
        role_map = {role: [_resolve(v) for v in vals]
                    for role, vals in role_map.items()}
        # Fill literals / zero-parent nodes on demand
        if not parents and not role_map:
            # constants, symbols, etc.
            lit = node_meta.get("expr_obj")
            if isinstance(lit, (int, float, complex, sympy.Basic)):
                role_map.setdefault("value", []).append(lit)

        # ------------------------------------------------------------- dispatch
        op_dispatch   = {**default_funcs}        # you can merge user overrides here
        handler = op_dispatch.get(node_type)

        # ----------  ✨ stop-gap for bare symbols / unknown nodes  ----------
        if handler is None:
            # treat the node as a literal SymPy object and just return it
            lit = node_meta.get("expr_obj")
            if isinstance(lit, sympy.Basic):
                self._value_cache[proc_id] = lit        # memoise
                return lit                              # hand it downstream
            # fall back to original failure for truly unsupported types
            raise TypeError(
                f"No handler registered for node-type '{node_type}' "
                f"with id {proc_id} (parents: {parents})"
            )
        # -------------------------------------------------------------------


        # Convert ExpressionTensor → ndarray so user handlers don’t have to care
        for k, lst in role_map.items():
            for i, item in enumerate(lst):
                if isinstance(item, ExpressionTensor):
                    lst[i] = item.to_numpy()

        try:
            result = handler(role_map)
        except Exception as err:
            raise RuntimeError(f"While executing node {proc_id} ({node_type}): {err}") from err

        # -------------------------------------------------------- commit + cleanup
        self._value_cache[proc_id]  = result
        self._pending_inputs.pop(proc_id, None)           # free memory

        # Also make the result available to this node’s DomainNode so that
        # downstream consumers can `get()` it without recomputing.
        if proc_id in self.dataG.nodes:
            dn = self.dataG.nodes[proc_id]["domain_node"]
            dn.put(("value", result))                      # simple convention

        return result


    def sort_roles(self, grouped):
        """
        Sort roles in the order: input, intermediate, output, followed by any remaining roles.
        """
        basics = ['input', 'intermediate', 'output']
        ordered_keys = []
        for lvl in sorted(grouped):
            for typ in sorted(grouped[lvl]):
                roles_present = list(grouped[lvl][typ].keys())
                for role in basics:
                    if role in grouped[lvl][typ]:
                        ordered_keys.append((lvl, typ, role))
                for role in sorted(roles_present):
                    if role not in basics:
                        ordered_keys.append((lvl, typ, role))
        return ordered_keys


    # ------------------------------------------------------------------ helpers
    def _ensure_domain(self, nid):
        """Return a DomainNode for nid, creating one if necessary."""
        dn = self.dataG.nodes[nid].get('domain_node')
        if dn is None:
            dn       = DomainNode(shape=(1, 1, 1), unit_size=1)
            dn.id    = id(dn)
            self.dataG.nodes[nid]['domain_node'] = dn
        return dn


    # ---------------------------------------------------------------- run_at
    def run_at(self, level=None, type=None, role_=None):
        """
        Execute the data-flow slice identified by (level, type, role_).
        Returns list of results produced at that slice.
        """
        results  = []
        grouped  = self.group_edges_by_dataset(self.dataG)
        for lvl, typ, role in self.sort_roles(grouped):

            # fast-path filters -------------------------------------------------
            if level is not None and lvl != level:      continue
            if type  is not None and typ != type:       continue
            if role_ is not None and role != role_:     continue

            edges = grouped[lvl][typ][role]

            if role == "input":
                for src, tgt in edges:
                    self._ensure_domain(src).put(tgt, self.consumer_at(src))

            elif role == "intermediate":
                for src, tgt in edges:
                    src_dn = self._ensure_domain(src)
                    tgt_dn = self._ensure_domain(tgt)

                    if tgt in self.mG.nodes:            # writing to memory node
                        for next_tgt in self.dataG.edges[src, tgt].get('extras', []):
                            val = src_dn.get(tgt)
                            new_val = self.run_process_node(
                                self.dataG.nodes[src].get('proc_node'), val)
                            tgt_dn.put(next_tgt, new_val)
                    else:                               # plain forward
                        tgt_dn.put(tgt, src_dn.get(tgt))

            elif role == "output":
                print("Running output role...")
                for src, _ in edges:
                    results.extend(self._ensure_domain(src).get_all())
                    print(f"Output from {src}: {results}")

        return results

    def merge_proc_and_mem_graphs(self, proc_graph, mem_graph, proc_bins, mem_bins, proc_interference_graph):
        """
        Merge process and memory graphs into a single graph.
        """
        # replace networkx DiGraph with BitTensorMemoryGraph
        self.uG = BitTensorMemoryGraph(size=0)
        self.uGI = BitTensorMemoryGraph(size=0)  # interference graph
        self.uG.add_nodes_from(proc_graph.nodes(data=True))
        self.uG.add_nodes_from(mem_graph.nodes(data=True))
        self.uGI.add_nodes_from(self.uG.nodes(data=True))
        self.uGI.add_edges_from(mem_graph.edges(data=False))
        self.uGI.add_edges_from(proc_interference_graph.edges(data=False))

        universal_graph_interference_bins = []
        #print(mem_bins, proc_bins)
        for idx, (stage1, stage2) in enumerate(zip(mem_bins, proc_bins)):
            while len(universal_graph_interference_bins) <= idx:
                universal_graph_interference_bins.append([])

            for node in stage1:
                if node in mem_graph:
                    for src, dst, data in proc_graph.edges(data=True):
                        for extra_item in data.get('extra', []):
                            #print(f"Processing edge {src} -> {dst} with extra item {extra_item}")
                            # our memory node ids come from the Edge subedge that defined them
                            if id(extra_item) == mem_graph.nodes[node].get('edge_id') and (src in stage2 or dst in stage2):
                                self.uG.add_edge(src, node, label=f"{self.G.nodes[src]['label']} -> {self.mG.nodes[node]['label']}")
                                self.uG.add_edge(node, dst, label=f"{self.mG.nodes[node]['label']} -> {self.G.nodes[dst]['label']}")
                                if not universal_graph_interference_bins[idx]:
                                    universal_graph_interference_bins[idx] = []
                                #for all permutations of src, node, and dst, add edges
                                for perm in self.tuple_perms((src, node, dst), 2):
                                    self.uGI.add_edge(*perm)
                                universal_graph_interference_bins[idx].append(node)
                                universal_graph_interference_bins[idx].append(src)
                                universal_graph_interference_bins[idx].append(dst)
        return universal_graph_interference_bins
    def tuple_perms(self, tup, r):
        """Generate all r-length permutations of the input tuple."""
        from itertools import permutations
        return list(permutations(tup, r))
    def _create_nested_data_container(self, shape):
        """Create an empty nested list structure of given shape."""
        if not shape:
            return None
        if len(shape) == 1:
            return [None] * shape[0]
        return [self._create_nested_data_container(shape[1:]) for _ in range(shape[0])]

    def _insert_into_nested(self, container, index_tuple, value):
        """Insert value into nested list structure at index_tuple."""
        sub = container
        for idx in index_tuple[:-1]:
            sub = sub[idx]
        sub[index_tuple[-1]] = value
    def produce_proc_and_mem_bins(self, lifespans):
        """
        Produce process and memory bins from lifespans.
        Returns process_bins, memory_bins, min_time, max_time.
        """
        process_bins, memory_bins, min_time, max_time = self.bin_lifespans_to_bins(lifespans)
        self.process_bins = process_bins
        self.memory_bins = memory_bins
        self.min_time = min_time
        self.max_time = max_time
        return process_bins, memory_bins, min_time, max_time
    def print_lifespans_ascii(self, width=50, sort_keys=None):
        """
        Prints an ASCII visualization of lifespans.

        :param width: width of timeline
        :param sort_keys: optional list of key functions for multi-level sort
                        Defaults to ascending start, then descending end.
        """


        for label, bins in [("process", self.process_bins),
                            ("memory", self.memory_bins),
                            ("universal", self.universal_graph_interference_bins)]:
            if not bins:
                print(f"No lifespans to visualize for {label}.")
                continue
            scale = width // (self.max_time - self.min_time + 1)

            # Build node lifespans
            node_lifespans = {}
            for idx, bin_nodes in enumerate(bins):
                for node in bin_nodes:
                    if node not in node_lifespans:
                        node_lifespans[node] = [idx, idx]
                    else:
                        node_lifespans[node][1] = idx

            # Convert to summary records
            node_summaries = [
                {'id': node, 'start': start, 'end': end, 'duration': end - start}
                for node, (start, end) in node_lifespans.items()
            ]

            # Determine sort
            if sort_keys is None:
                sort_keys = [
                    lambda x: x['start'],      # ascending start
                    lambda x: x['end']        # ascending end
                ]

            sorted_nodes = multi_sort(node_summaries, sort_keys)

            # Print
            print(f"\n=== Lifespan Timeline ({label}) ===")
            print(f"Time range: [{self.min_time}, {self.max_time}]")

            for node_info in sorted_nodes:
                node, start, end, duration = (node_info['id'], node_info['start'],
                                            node_info['end'], node_info['duration'])
                line = [' '] * width
                scaled_start = start * scale
                scaled_end = (end+1) * scale
                for i in range(scaled_start, min(scaled_end, width)):
                    line[i] = '#'
                print(f"Node {node}: |{''.join(line)}| start={start} end={end} duration={duration}")

    def bin_lifespans_to_bins(self, lifespans):
        """
        Converts lifespans into bins where each bin contains a list of node IDs.
        """
        # Determine global min/max time
        min_time = min(start for start, end in lifespans.values())
        max_time = max(end for start, end in lifespans.values())
        total_span = max_time - min_time
        start_time = min_time
        offset = 0

        if start_time < 0:
            # If start time is negative, adjust min_time to 0
            min_time = 0
            max_time += -start_time
            offset = -start_time
            total_span += offset

        
        bins = [[] for _ in range(total_span + 1)]
        memory_bins = [[] for _ in range(total_span + 1)]
        
        # replace networkx DiGraph with BitTensorMemoryGraph
        self.mG = BitTensorMemoryGraph(size=0)  # memory graph for edges
        for node, (start, end) in lifespans.items():
            start += offset
            end += offset

            start_idx = (start - min_time)
            end_idx = (end - min_time)

            

            for i in range(start_idx, end_idx + 1):
                bins[i].append(node)

        for idx, bin in enumerate(bins):
            # for each bin,  establish output and input edges as concurrent memory need nodes in the memory bins to make a concurrency graph of storage demands
            if bin:
                for node in bin:
                    for (src, dst, extra) in self.G.edges(node, data='extra'):
                        if extra:
                            for edge in extra:
                                if isinstance(edge, Edge):
                                    # check the schema of the edge for domain node shape hints
                                    # in the event of "many" count, we need to obtain the true shape
                                    # at the present moment
                                    source_node = self.G.nodes[src]
                                    target_node = self.G.nodes[dst]
                                    target_type = target_node['type']
                                    shape = (1,)  # default shape for domain nodes
                                    if target_type in self.role_schemas:
                                        if 'base' in self.role_schemas[target_type]['up']:
                                            # all items get domain nodes but base items
                                            # will have a size associated with them

                                            shape = self.role_schemas[target_type]['up']['base']
                                            
                                            if shape == 'many':
                                                symbolic_engine_object = source_node.get('expr_obj', None)
                                                if symbolic_engine_object is not None:
                                                    print(f"Symbolic engine object for source node: {symbolic_engine_object}")
                                                shape = symbolic_engine_object.shape if hasattr(symbolic_engine_object, 'shape') else (1,)
                                    
                                    domain_node = DomainNode(
                                        shape if isinstance(shape, (list, tuple)) else (shape,),
                                    
                                    )
                                    domain_node.id = id(domain_node)
                                    self.mG.add_node(
                                        id(domain_node),
                                        edge_id=id(edge),
                                        label=f"Memory for: {source_node['label']} -> {target_node['label']}",
                                        domain_node=domain_node,
                                        type='Memory',
                                        store_id=source_node.get('store_id', None),
                                    )
                                    memory_bins[idx].append(id(domain_node))
                                    # we don't extend the domain node over an additional idx
                                    # because it's tracking the process nodes that already
                                    # extend their lifespan over the same idx
        for bin in memory_bins:
            if bin:
                nodes_in_bin = set(bin)
                # Create edges between all nodes in the bin
                for i, src in enumerate(nodes_in_bin):
                    for j, dst in enumerate(nodes_in_bin):
                        if src != dst:
                            self.mG.add_edge(src, dst)

        return bins, memory_bins, min_time, max_time

    

    def compute_asap_maxslack_interference(self, mode='asap-maxslack'):
        interference_graph, lifespans = self.scheduler.compute_asap_maxslack_interference(mode)

        
        return interference_graph, lifespans

    def lateral_graph_merge(self, graphs_meta):
        for G_loc, lvl_loc, nm_loc in graphs_meta:
            for n in G_loc.nodes:
                if n in self.G:            # duplicate only if you reused the same expr object
                    continue               # (rare with id(obj) – safe to ignore)
                meta = G_loc.nodes[n]
                with self.graph_mutation():
                    self.G.add_node(
                        n,
                        label    = meta.get('label', ''),
                        type     = meta.get('type',  ''),
                        expr_obj = meta.get('expr_obj'),
                        parents  = set(),
                        children = set(),
                    )
                    self.node_map[n] = nm_loc.get(n)
                    self.levels[n]   = lvl_loc.get(n, 0)

            for u, v in G_loc.edges:
                if not self.G.has_edge(u, v):
                    with self.graph_mutation():
                        self.G.add_edge(u, v)
                        self.G.nodes[u]['children'].add(v)
                        self.G.nodes[v]['parents'].add(u)

    def group_by_level_and_type(self):
        grouping={}
        for nid in self.G.nodes:
            lvl=self.levels[nid]; tp=self.G.nodes[nid]['type']
            grouping.setdefault(lvl,{}).setdefault(tp,[]).append(nid)
        return grouping

    def build_lateral_graph_across_domain(self, *dims_and_expr):
        *dims, expr_fn = dims_and_expr

        self.domain_shape = dims
        self.roots = []

        def recurse_build(index_prefix, remaining_dims):
            if not remaining_dims:
                try:
                    base_expr = expr_fn(*index_prefix)
                except TypeError:
                    base_expr = expr_fn()
                expr = self.full_recombinatorics(base_expr, self.recombinatorics_level) if self.recombinatorics_level > 0 else base_expr
                self.build_graph(expr, store_id=index_prefix)
                
            else:
                for i in range(remaining_dims[0]):
                    recurse_build(index_prefix + (i,), remaining_dims[1:])

        recurse_build((), dims)
        

    def parse_requirements(self, proc_graph):
        nodes = proc_graph['nodes']
        levels_map = proc_graph['levels']
        # map node id to its level
        id2lvl = {nid: lvl for lvl, ids in levels_map.items() for nid in ids}
        # classified node collections
        input_nodes = {}
        intermediate_nodes = {}
        output_nodes = {}
        operations = {}
        # build Operation objects and classify parent/child roles
        for nid, data in nodes.items():
            lvl = id2lvl[nid]
            sig = operator_signatures.get(data['type'], operator_signatures['Default'])
            if sig == "Store":
                print("parse requirements operatore signature scan, found a Store, confirmed presence")
                exit()
            op = Operation(
                id=nid,
                inputs=data['parents'],
                max_inputs=sig['max_inputs'],
                outputs=data['children'],
                max_outputs=sig['max_outputs'],
                string=data['label'],
                type=data['type'],
                sequence_order=lvl,
                time_penalty=0.0
            )
            operations[nid] = op
            # classify inputs vs intermediates by examining grandparents
            for parent_id, _ in data['parents']:
                grandparents = nodes[parent_id]['parents']
                if grandparents:
                    intermediate_nodes.setdefault(lvl, {}).setdefault(data['type'], []).append(parent_id)
                else:
                    input_nodes.setdefault(lvl, {}).setdefault(data['type'], []).append(parent_id)
            # classify outputs vs intermediates by examining grandchildren
            for child_id, _ in data['children']:
                grandchildren = nodes[child_id]['children']
                if grandchildren:
                    intermediate_nodes.setdefault(lvl, {}).setdefault(data['type'], []).append(child_id)
                else:
                    output_nodes.setdefault(lvl, {}).setdefault(data['type'], []).append(child_id)

        return input_nodes, intermediate_nodes, output_nodes, operations
    
    def condense_to_nodesets(self, proc_graph=None):
        """
        After building graph, optionally condense inputs, intermediates and outputs into NodeSets,
        grouped by (type, level). Returns a dict of NodeSets keyed by (role, level, type).
        """
        if proc_graph is None:
            proc_graph = self.extract_full_process_graph()
        nodes = proc_graph['nodes']
        levels_map = proc_graph['levels']

        # classify by role (input/inter/output)
        inputs, intermediates, outputs, operations = self.parse_requirements(proc_graph)

        nodesets = {}
            

        def create_nodesets(node_group, role):

            for lvl, type_dict in node_group.items():
                for typ, nid_dict in type_dict.items():
                    ids = list(nid_dict)
                    # Determine trivial shape
                    shape = (len(ids), 1, 1)
                    ns = NodeSet(*shape)
                    ns.member_nodes = [Node(id=nid,
                                            location_in_set=ns.nd_from_flat(i),
                                            location_in_memory=self.uG.nodes[nid].get('domain_node', None),
                                            readwrite=READWRITE)
                                       for i, nid in enumerate(ids)]
                    nodesets[(lvl, typ, role)] = ns

        create_nodesets(inputs, "input")
        create_nodesets(intermediates, "intermediate")
        create_nodesets(outputs, "output")
        

        return nodesets
    
    def serialize_bands(self):
        bands={}
        for nid,lvl in self.levels.items():
            tp=self.G.nodes[nid]['type']; lbl=self.G.nodes[nid]['label']
            bands.setdefault(lvl,{}).setdefault(tp,[]).append(lbl)
        return bands



    def setup_consumer_queues(self, src, random_data=False):
        """
        Set up the consumer queue for a given source node.
        If random_data is True, use a generator to supply random float data to the queue.
        """
        if src not in self.consumer_queues:
            self.consumer_queues[src] = deque()

        def random_float_generator():
            while True:
                yield random.uniform(0.0, 1.0)

        if random_data:
            generator = random_float_generator()
            for _ in range(10):  # Populate the queue with 10 initial values
                self.consumer_queues[src].append(next(generator))
        else:
            self.consumer_queues[src].append(None)  # Default behavior

# Example usage:
# animate_data_flow(pg.dataG)

# ----------------------------
# Demo execution (compartmentalized to main)
# ----------------------------
# ----------------------------
def main():
    # Demonstration fixtures are deliberately lazy: importing ProcessGraph is
    # a compiler/library operation and must not execute the expensive symbolic
    # chalkboard construction owned by its demo suite.
    from .graph_express2_tests import test_suite

    # ----------------------------
    # Unified runner
    # ----------------------------
    def run(process_graph, data_sources, expected_fn):
        torch = _optional_torch()
        try:
            result = process_graph.run(data_sources, default_funcs)
            expected = expected_fn(data_sources)
            if isinstance(result, sympy.Basic):
                # If symbolic, turn into numeric function
                symbols = sorted(result.free_symbols, key=lambda s: s.name)
                func = sympy.lambdify(symbols, result, modules='numpy')
                values = [data_sources[str(s)] for s in symbols]
                numeric_result = func(*values)
                assert np.allclose(numeric_result, expected), \
                    f"Graph symbolic did not match expected: {numeric_result} vs {expected}"
            elif torch is not None and isinstance(result, torch.Tensor):
                # If tensor, convert to numpy and compare
                result_np = result.numpy()
                expected_np = np.array(expected)
                assert np.allclose(result_np, expected_np), \
                    f"Graph tensor did not match expected: {result_np} vs {expected_np}"
            else:
                assert np.allclose(result, expected), \
                    f"Graph numeric did not match expected: {result} vs {expected}"
            print("✅ Test passed. Graph matches expected value.")
        except Exception as e:
            print(f"❌ Test failed: {e}")
            
        return result



        


    # ----------------------------
    # Execute all tests
    # ----------------------------
    for idx, test in enumerate(test_suite):
        print(f"\n=== Running test {idx+1}: {test['name']} ===")
        pg = ProcessGraph(5, False)
        pg.build_from_expression(test['expr_fn'], *test['dims'])
        
        
        
        #print("\n--- ASAP schedule ---")
        #pg.compute_levels(method='asap')
        #pg.print_parallel_bands()
        
        #print("\n--- ALAP schedule ---")
        #pg.compute_levels(method='alap')
        #pg.print_parallel_bands()

        #print("\n--- Maxmimum Slack Schedule ---")
        #pg.compute_levels(method='max_slack') 
        #pg.print_parallel_bands()

        # run the original data correctness
        pg.compute_levels(method='alap')  # use ASAP for correct run to match tests
        #pg.print_lifespans_ascii()
        
        data_sources = test['data_sources']()
        #pg.animate_data_flow(pg.dataG, duration=5, fps=2)
        pg.plot_simple_graph(pg.dataG, layout='shell')
        #print(run(pg, data_sources, test['expected_fn']))




if __name__ == "__main__":
    main()
