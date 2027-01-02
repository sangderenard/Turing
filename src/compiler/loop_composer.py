"""Planner-owned loop classification and backend-source composition.

The ProcessGraph remains the semantic authority.  This module decides how a
backend should realize each retained loop; it does not reinterpret tensor
operators and it does not execute a Python loop as a substitute for compiled
control flow.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import copy
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Iterable, Mapping

import networkx as nx
from .live_tiles import TiledObject

from .control_source import (
    ControlDeploymentLane,
    ControlDeploymentRegion,
    ControlProgram,
    ControlSequenceMutation,
    ControlExpression,
    ControlUniform,
    LoopControlBlock,
    LoopBlock,
    RecursionRegion,
    SequenceBlock,
    StatementBlock,
    StreamPublishBlock,
    ValidationBlock,
    WhileBlock,
    validation_diagnostic_value_ids,
)
from .loop_ir import (
    ConditionDomain,
    IterableDomain,
    IterableAccess,
    LoopCarriedState,
    LoopDomainKind,
    LoopEffects,
    LoopPolicy,
    LoopRealization,
    LoopIterationOutput,
    LoopStateEffect,
    LoopStateEffectMode,
    LoopValue,
    RangeDomain,
    SemanticLoop,
)
from .hierarchical_plan import PlanClosure, PlanLine
from .process_graph_value_ids import next_process_value_id
from .ssa_record_return_state import return_site_cell_for, return_site_span
# Step 9 (plan 100, 1.2): the causes this module's operand rewrites record
# on ``identity_transition`` through ``_set_operands`` (imported where used:
# ``topological_reducer`` is imported lazily in this module).
from .concordance_declarations import (
    LOOP_BODY_CLONE as _LOOP_BODY_CLONE,
    LOOP_CONTINUATION_REWIRE_OPERANDS as _LOOP_CONTINUATION_REWIRE_OPERANDS,
    LOOP_EDGE_REBUILD as _LOOP_EDGE_REBUILD,
    LOOP_MATERIALIZER as _LOOP_MATERIALIZER,
    LOOP_PARENT_REPLACEMENT as _LOOP_PARENT_REPLACEMENT,
)


def _spliced_tuple_extent(graph_obj: Any, node_id: int, seen=frozenset()) -> str | None:
    """Project cardinality from tuple/star edges, without allocating the row."""
    if node_id in seen or node_id not in graph_obj:
        return None
    data = graph_obj.nodes[node_id]
    expression = data.get('expr_obj')
    if not isinstance(expression, ast.Tuple) or not any(
        isinstance(item, ast.Starred) for item in expression.elts
    ):
        return None
    # Controller tuple598 is (*failures, (dt, metrics, reasons)). Its extent
    # is the incumbent failures length PLUS ONE row, not a public tensor's
    # shape or the three leaves of that row. Exact operand/AST identities
    # prove each splice. Existing lowering evaluates this bound at loop entry,
    # so subsequent mutation of failures cannot extend the tuple iteration.
    parents = [int(parent) for parent, role in data.get('parents', ())
               if str(role).startswith('elts') and parent in graph_obj]
    terms = []
    for item in expression.elts:
        if not isinstance(item, ast.Starred):
            continue
        wrappers = [parent for parent in parents if graph_obj.nodes[parent].get('expr_obj') is item]
        if len(wrappers) != 1:
            return None
        sources = [int(parent) for parent, role in graph_obj.nodes[wrappers[0]].get('parents', ())
                   if str(role) == 'value' and parent in graph_obj]
        if len(sources) != 1:
            return None
        source = sources[0]
        attributes = graph_obj.nodes[source].get('attributes') or {}
        if attributes.get('aggregate_kind') not in {'list', 'tuple', 'bytes', 'bytearray'}:
            return None
        nested = _spliced_tuple_extent(graph_obj, source, seen | {node_id})
        terms.append(nested or f"__iterable_extent_{int(graph_obj.nodes[source].get('value_id', source))}__")
    fixed = sum(not isinstance(item, ast.Starred) for item in expression.elts)
    if fixed:
        terms.append(str(fixed))
    return '(' + ' + '.join(terms) + ')'


class LoopStrategy(str, Enum):
    CONSTANT = "constant"
    UNROLL = "unroll"
    NATIVE_SOURCE = "native_source"
    DISPATCH = "dispatch"
    KPN = "kpn"


_CONTROL_IR_NODE_TYPES = frozenset({
    "LoopExit",
    "LoopStateTransition",
    "LoopResult",
    "LoopStatePort",
    "LoopAggregateResult",
})


def _is_control_ir_node(data: Mapping[str, Any] | dict[str, Any]) -> bool:
    return (
        str(data.get("type")) in _CONTROL_IR_NODE_TYPES
        or isinstance(
            data.get("expr_obj"),
            (ast.For, ast.While, ast.comprehension),
        )
    )


def _destructure_loop_target(
    target: ast.AST,
    value: object,
) -> tuple[tuple[str, object], ...]:
    """Apply Python loop-target destructuring without executing the loop."""

    if isinstance(target, ast.Name):
        return ((target.id, value),)
    if isinstance(target, ast.Starred):
        return _destructure_loop_target(target.value, value)
    if not isinstance(target, (ast.Tuple, ast.List)):
        raise ValueError(
            "unsupported loop target for static destructuring: "
            f"{ast.dump(target, include_attributes=False)}"
        )
    try:
        items = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(
            f"cannot destructure non-iterable loop item {value!r}"
        ) from error
    starred = tuple(
        index
        for index, element in enumerate(target.elts)
        if isinstance(element, ast.Starred)
    )
    if len(starred) > 1:
        raise ValueError("loop target contains multiple starred bindings")
    if not starred:
        if len(items) != len(target.elts):
            raise ValueError(
                "loop item does not match target destructuring: "
                f"target={ast.unparse(target)!r}, item={value!r}"
            )
        assigned = tuple(zip(target.elts, items))
    else:
        star = starred[0]
        trailing = len(target.elts) - star - 1
        if len(items) < len(target.elts) - 1:
            raise ValueError(
                "loop item does not match starred target destructuring: "
                f"target={ast.unparse(target)!r}, item={value!r}"
            )
        assigned = (
            *tuple(zip(target.elts[:star], items[:star])),
            (target.elts[star], list(items[star:len(items) - trailing])),
            *tuple(zip(
                target.elts[star + 1:],
                items[len(items) - trailing:] if trailing else (),
            )),
        )
    return tuple(
        binding
        for element, item in assigned
        for binding in _destructure_loop_target(element, item)
    )



def _item_at_target_path(item: object, path: tuple[int, ...]) -> object:
    """The value one loop target binds from one iterated item.

    Program: a loop over a constant iterable with a nested target,
    ``for (x0, y0), (x1, y1) in ...``.  Wrong record: targets are listed
    flat in lexical order and each was read as ``item[position]``, so x1 read
    index 2 of a 2-element item (IndexError in EngineCycleSim.step's
    deployment).  Rule: a target reads its own index path into the item.
    """

    value = item
    for index in path:
        value = tuple(value)[index]
    return value

@dataclass(frozen=True)
class LoopDescriptor(TiledObject):
    node_id: int
    source_type: str
    target: str
    iterator_kind: str
    body_nodes: tuple[int, ...]
    condition_nodes: tuple[int, ...]
    break_nodes: tuple[tuple[int, int | None, bool], ...] = ()
    continue_nodes: tuple[tuple[int, int | None, bool], ...] = ()
    return_nodes: tuple[tuple[int, int | None, bool], ...] = ()
    target_bindings: tuple[tuple[str, int], ...] = ()
    # Per target binding, its index path into one iterated item:
    # ``for i, (x, y) in ...`` binds i=(0,), x=(1, 0), y=(1, 1).
    target_paths: tuple[tuple[int, ...], ...] = ()
    carried_bindings: tuple[tuple[str, int, int], ...] = ()
    start: Any = None
    stop: Any = None
    step: Any = None
    start_node: int | None = None
    stop_node: int | None = None
    step_node: int | None = None
    iterable_node: int | None = None
    # Expressions consumed entirely by the loop domain. Their numerical
    # regions remain in the plan for provenance but must not also execute as
    # flat runtime work (for example the Indexed/Slice pair in ``items[2:]``
    # after it becomes a resident iterable with start=2).
    domain_node_ids: tuple[int, ...] = ()
    iterable_constant: tuple[object, ...] | None = None
    trip_count: int | None = None
    yield_nodes: tuple[int, ...] = ()
    # (source statement node, published value node, optional count node).
    # These are stream effects such as yield, not loop reductions.
    publication_nodes: tuple[tuple[int, int, int | None], ...] = ()
    state_effects: tuple[LoopStateEffect, ...] = ()
    iteration_outputs: tuple[LoopIterationOutput, ...] = ()
    backpressured_output: bool = False
    # Every source ``return`` with a value inside this loop's body:
    # (position hint, guard chain ((predicate id, expect_true), ...
    # outermost first), per-slot value ids in function-output order,
    # (return-site cell, returned-expression span)).  The SITE -- the
    # return construct, keyed on the book by its cell -- is the identity;
    # the hint (the returned expression's node, or a surviving slot
    # element, None when neither exists) only orders the edge after that
    # node when it is a body node.  Unlike ``return_nodes`` (the sole-root
    # "terminal loop exit" special case), these carry the return's OWN
    # values so the function exit can merge them per slot (control-aware
    # result merging).
    return_controls: tuple[
        tuple[
            int | None, tuple[tuple[int, bool], ...], tuple[int | None, ...],
            tuple[Any, tuple[int, int, int, int] | None],
        ], ...
    ] = ()
    # Every source break/continue in this loop's body:
    # (statement node id, action, guard chain outermost-first,
    #  (((pre-loop identity, carried update), value at the site), ...),
    #  arm_owned).
    # The last element is the enclosing ``if`` arm's (first, last) source
    # line when the statement ends that arm.  Such a site is ARM-OWNED when
    # a value it carries is produced by a body region INSIDE the arm (the
    # value dominates the exit edge only there): the conditional program
    # places it inside that arm and the loop schedule must not place it a
    # second time.  Otherwise (a bare ``if c: break``, an arm that only
    # rebinds constants/parameters, or values computed before the ``if``)
    # the lexical placement under the full guard chain is exact and a
    # region-less conditional program would have nothing to nest it into
    # the loop.
    control_sites: tuple[
        tuple[
            int, str, tuple[tuple[int, bool], ...],
            tuple[tuple[int, int], ...], tuple[int, int] | None,
        ], ...
    ] = ()
    # Names bound ONLY on break paths (never on the fall-through path):
    # (name, pre-loop identity, continuation identity).  The continuation
    # is the last break site's value; port materialization rewires its
    # post-loop consumers onto a LoopResult port whose exit Phi merges the
    # zero-trip/normal value with every break edge's value.
    break_bindings: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class LoopPlan(TiledObject):
    loop: LoopDescriptor
    strategy: LoopStrategy
    reason: str
    semantic: SemanticLoop | None = None


@dataclass(frozen=True)
class LoopShaderReduction(TiledObject):
    """Planner verdict for replacing coordinator iterations with one shader."""

    loop_node_id: int
    region_indices: tuple[int, ...]
    carried_bindings: tuple[tuple[str, int, int], ...]
    collapsible: bool
    blockers: tuple[str, ...]
    estimated_dispatches_removed: int | None
    control_program: ControlProgram | None = None
    preferred_shell: str = "glsl"
    dispatch_closure_count: int = 0
    # Numerical regions whose complete semantics are emitted by the control
    # program itself (for example a filtered-comprehension predicate lowered
    # as a predicated resident append).  They remain compilation artifacts for
    # provenance, but the outer shell must not schedule them a second time.
    structurally_owned_region_indices: tuple[int, ...] = ()
    # Numerical regions consumed while constructing the structured iteration
    # domain. Unlike body/predicate ownership, this replacement remains valid
    # even when another body effect prevents emitting the complete loop.
    domain_region_indices: tuple[int, ...] = ()


def aggregate_member_iterable(
    graph: Any, iterable_node: int | None, target: ast.AST | None,
) -> tuple[int, ...] | None:
    """The member value ids a ``for NAME in (a, b, ...)`` loop iterates.

    Program: ``for q in (Q1, Q2)`` with Q1, Q2 declared inputs.  The tuple
    display is an aggregate whose ``aggregate_leaf_value_ids`` are the exact
    members the source wrote; iteration k's target IS member k (no constant
    exists for a runtime tensor).  A list display may be mutated in the
    body, so only a tuple qualifies.
    """

    if iterable_node is None or int(iterable_node) not in graph.G:
        return None
    if not isinstance(target, ast.Name):
        return None
    attributes = graph.G.nodes[int(iterable_node)].get("attributes") or {}
    leaves = tuple(int(v) for v in attributes.get("aggregate_leaf_value_ids") or ())
    if (
        attributes.get("aggregate_kind") != "tuple"
        or attributes.get("producer_kind") != "aggregate"
        or not leaves
        or any(leaf not in graph.G for leaf in leaves)
    ):
        return None
    return leaves


def _effect_runs_every_iteration(
    graph: Any, loop: LoopDescriptor, effect: LoopStateEffect,
) -> bool:
    """Whether the book proves ``effect`` runs once in every iteration.

    The proof is the ingested activity graph (``control_activity.binding``):
    every activity point of the effect's call carries exactly the guards of
    the loop's own entry followed by the loop's ``body`` guard.  A point that
    also carries a conditional's arm (``if c: xs.append(v)``) is guarded by
    that conditional; an effect or loop with no readable activity binding has
    no proof.  Both answer False.
    """

    from .concordance_declarations import SOURCE_ACTIVITY_NODE
    from .control_activity import binding
    from .identity_concordance import current_identity_book

    book = current_identity_book()
    try:
        loop_points, _loop_cell = binding(graph, int(loop.node_id), book=book)
        effect_points, _effect_cell = binding(
            graph, int(effect.effect_node_id), book=book,
        )
    except ValueError:
        return False
    if not loop_points or not effect_points:
        return False
    page = book.page(SOURCE_ACTIVITY_NODE)
    enter = loop_points[0]
    entry = page.cell(enter.row, enter.column)
    if entry[0] != "For":
        return False
    required = (*tuple(entry[1]), (enter.row[1], "body"))
    return all(
        tuple(page.cell(point.row, point.column)[1]) == required
        for point in effect_points
    )


def _local_insert_seed(graph, loop, effect):
    """Prove the immutable source and positions of a private list insert loop.

    In a reduction VJP, the initial shape and the reduced axes are already
    concorded tuples. The list is a fresh copy. Preserve the mutation and
    activity proofs when publishing the final members to the tuple reader.
    """
    from ..common.tensors.topological_reducer import (
        _source_numeric_scope, node_identity_cell,
    )
    from .concordance_declarations import (
        SOURCE_ACTIVITY_NODE, SOURCE_PYTHON_IDENTITY, SOURCE_SEQUENCE_MUTATION,
        SOURCE_THREAD_CAPTURE_USE,
    )
    from .concorded_literals import literal
    from .control_activity import ActivitySchedule, binding
    from .identity_concordance import (
        _canonical_identity_base, _identity_bases_of, current_identity_book,
    )
    from .process_graph_facts import local_operands
    from .ssa_record_return_state import live_return_slot_values

    if (
        len(effect.argument_value_ids) != 2
        or len(loop.target_bindings) != 1
        or loop.target_bindings[0][1] != effect.argument_value_ids[0]
        or loop.iterable_node is None or loop.iterable_constant is None
        or loop.break_nodes or loop.continue_nodes or loop.return_nodes
        or loop.return_controls or loop.control_sites
    ):
        return None
    book = current_identity_book()
    scope = graph.G.graph.get("authored_function_identity") or _source_numeric_scope(graph)
    owner = int(effect.state_input_id)
    call = int(effect.effect_node_id)
    if (
        owner in graph.roots or owner in live_return_slot_values(graph)
        or any(value not in graph.G for value in (
            call, loop.iterable_node, *effect.argument_value_ids,
        ))
    ):
        return None
    captured = book.page(SOURCE_THREAD_CAPTURE_USE)
    owner_base = _canonical_identity_base(book, node_identity_cell(graph, owner))
    if any(_canonical_identity_base(book, captured.latest(row)[0]) == owner_base
           for row in captured.rows()):
        return None

    def proves(cell, value):
        return _identity_bases_of(book, cell, value) == {
            _canonical_identity_base(book, node_identity_cell(graph, value))
        }

    mutation = book.latest_ref(SOURCE_SEQUENCE_MUTATION, (scope, call))
    if mutation is None or book.page(mutation.page).cell(mutation.row, mutation.column) != (
        owner, "insert", "duplicates", effect.argument_value_ids, "sequence",
    ) or not all(proves(mutation, i) for i in (call, owner, *effect.argument_value_ids)):
        return None

    def materialization(node, kind):
        if (graph.G.nodes[node].get("attributes") or {}).get(
            "producer_kind"
        ) != "aggregate_materialization":
            return None
        cell = book.latest_ref(SOURCE_PYTHON_IDENTITY, (scope, node))
        if cell is None or not proves(cell, node):
            return None
        identity = book.page(cell.page).cell(cell.row, cell.column)
        if identity[0] != kind:
            return None
        edges, edge_cell = local_operands(graph, node)
        roles = {role: value for value, role in edges}
        if len(edges) != 2 or roles.keys() != {"callee", "arg:0"}:
            return None
        return roles["arg:0"], cell, edge_cell

    constructor = materialization(owner, "builtins.list")
    if constructor is None:
        return None
    source, constructor_cell, edge_cell = constructor
    initial, initial_cells = literal(graph, source)
    indices, index_cells = literal(graph, loop.iterable_node)
    if (
        type(initial) is not tuple or any(type(n) is not int for n in initial)
        or type(indices) is not tuple or indices != loop.iterable_constant
        or len(indices) != loop.trip_count or not initial_cells or not index_cells
        or any(type(i) is not int or not -sys.maxsize - 1 <= i <= sys.maxsize
               for i in indices)
    ):
        return None
    # Before the loop the same list still denotes the original members.
    # A read there, an escape, or a second writer keeps the loop resident.
    reads = []
    causes = [mutation, constructor_cell, edge_cell, *initial_cells, *index_cells]

    def guards(node):
        points, cell = binding(graph, int(node), book=book)
        if not points:
            raise ValueError("list publication has no activity binding")
        causes.append(cell)
        enter = points[0]
        return book.page(SOURCE_ACTIVITY_NODE).cell(enter.row, enter.column)[1]

    try:
        schedule = ActivitySchedule(graph, book=book)
        entry_guards = guards(loop.node_id)
        if guards(owner) != entry_guards or (
            schedule.position(owner, "exit") >= schedule.position(loop.node_id, "enter")
        ):
            return None
        end = schedule.position(loop.node_id, "exit")
        for child in graph.G.successors(owner):
            if child == call:
                continue
            reader = materialization(child, "builtins.tuple")
            if (
                reader is None or reader[0] != owner
                or guards(child) != entry_guards
                or schedule.position(child, "enter") <= end
            ):
                return None
            reads.append((int(child), None))
            causes.extend(reader[1:])
    except ValueError:
        return None
    if not reads:
        return None
    return owner, tuple(reads), initial, (*causes, schedule.cell)


def local_append_publication(
    graph: Any, loop: LoopDescriptor, effect: LoopStateEffect,
) -> tuple[int, tuple[tuple[int, int | None], ...], tuple, tuple] | None:
    """List, reads, initial members and proof cells for an unrollable list writer.

    Program: ``pooled = []`` then, in ``for q in (Q1, Q2)``,
    ``pooled.append(f(q))``, then ``pooled[0]`` / ``pooled[1]``.  Wrong
    record: the append is a SEQUENCE_MUTATION, so the planner retained the
    loop and every ``pooled[k]`` read went through sequence storage of
    tensor handles.  Rule: when the trip count is static, the list is an
    empty display, its only mutation is this one unconditional append, and
    every other use is a read at a literal in-range index, iteration ``k``
    defines member ``k`` and the read IS that iteration's value (the
    evaporator redirects it, as it redirects a body value read after the
    loop).  Anything else (len(), escape, another writer, a dynamic index)
    answers None and the loop stays retained.
    """

    if (
        graph is None
        or effect.mode is not LoopStateEffectMode.SEQUENCE_MUTATION
        or effect.operator not in {"append", "insert"}
        or effect.argument_kind != "value"
        or loop.trip_count is None
        or int(effect.state_input_id) not in graph.G
    ):
        return None
    if sum(
        1 for other in loop.state_effects
        if int(other.state_input_id) == int(effect.state_input_id)
    ) != 1:
        return None
    list_id = int(effect.state_input_id)
    attributes = graph.G.nodes[list_id].get("attributes") or {}
    if effect.operator == "insert":
        if not _effect_runs_every_iteration(graph, loop, effect):
            return None
        return _local_insert_seed(graph, loop, effect)
    if (
        len(effect.argument_value_ids) != 1
        or attributes.get("aggregate_kind") != "list"
        or attributes.get("producer_kind") != "aggregate"
        or tuple(attributes.get("aggregate_leaf_value_ids") or ())
    ):
        return None
    # Program: ``rows = []`` then, in ``for idx in range(4)``, ``if idx < n:
    # rows.append(vertex_offsets[idx] * 2.0)``, then
    # ``AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)``.  Wrong
    # record: the append's activity points are guarded by the loop's body AND
    # the ``if``'s body, yet this rule answered "iteration k defines member
    # k"; the stack became the display of all four iteration values, ``n``
    # was no formal of the lowered root, and the LLVM lane returned the
    # four-row mean for every ``n`` (silent; Python gives the mean of the
    # first ``n`` rows).  Rule: "unconditional" is read from the activity
    # graph -- an append some conditional guards has no member per
    # iteration, the loop stays retained and sequence lowering owns it.
    if not _effect_runs_every_iteration(graph, loop, effect):
        return None
    reads = []
    for child, _role in graph.G.nodes[list_id].get("children") or ():
        child = int(child)
        if child == int(effect.effect_node_id):
            continue
        data = graph.G.nodes.get(child, {})
        # Program: ``coordinates = []; for extent in shape:
        # coordinates.append(...)`` then ``tuple(coordinates)`` (the composite
        # ``AbstractTensor.nonzero``; scratch nzc/c06).  Wrong record: a
        # whole-list consumer counted as an escape, so the static loop was
        # retained and the tuple of its tensors had no record.  Rule: a
        # consumer that takes the list whole as ``arg:0`` -- declared
        # ``builtins.tuple`` / ``builtins.list``, or the tensor op ``stack`` /
        # ``cat`` / ``concat`` / ``concatenate`` -- reads every member in
        # order, so after the unroll the list is the display of the iteration
        # values.  It is carried as a read with literal ``None``.
        consumer_roles = {
            int(parent): str(role)
            for parent, role in data.get("parents") or ()
        }
        consumer_attributes = data.get("attributes") or {}
        if consumer_roles.get(list_id) == "arg:0" and (
            consumer_attributes.get("extraction_identity")
            in {"builtins.tuple", "builtins.list"}
            or str(data.get("op") or "").casefold()
            in {"stack", "cat", "concat", "concatenate"}
        ):
            reads.append((child, None))
            continue
        if str(data.get("type") or "") != "Indexed":
            return None
        roles = {
            str(role): int(parent)
            for parent, role in data.get("parents") or ()
        }
        if roles.get("base") != list_id or "index" not in roles:
            return None
        index_data = graph.G.nodes.get(roles["index"], {})
        literal = (index_data.get("attributes") or {}).get(
            "value", index_data.get("constant")
        )
        if (
            isinstance(literal, bool) or not isinstance(literal, int)
            or not -int(loop.trip_count) <= literal < int(loop.trip_count)
        ):
            return None
        reads.append((child, int(literal)))
    return list_id, tuple(reads), (), ()


def planned_collection_bindings(
    graph: Any,
    loop: LoopDescriptor,
    resident_value_ids: frozenset[int] | None = None,
) -> tuple[tuple[int, int, str, int | str], ...]:
    """Lower supported loop-state effects to resident indexed writes."""

    induction_name = f"iteration_{int(loop.node_id)}"
    source_start = 0 if loop.start is None else loop.start
    bindings = []
    for effect in loop.state_effects:
        if (
            effect.mode is not LoopStateEffectMode.INDEXED_PUBLICATION
            or not effect.argument_value_ids
            or effect.loop_result_id is None
        ):
            continue
        value_id = int(effect.argument_value_ids[0])
        value_attributes = graph.G.nodes[value_id].get("attributes") or {}
        if value_attributes.get("producer_kind") == "aggregate":
            continue
        # The latch commits a carried result into its state slot before loop
        # effects are published.  A body effect that consumes that result must
        # therefore read the post-commit state slot, not the transient Phi
        # endpoint that selected the result inside the body.
        source_id = next(
            (
                int(initial)
                for _name, initial, updated in loop.carried_bindings
                if int(updated) == value_id
            ),
            value_id,
        )
        bindings.append((
            source_id,
            int(effect.loop_result_id),
            induction_name,
            source_start,
        ))
    for output in loop.iteration_outputs:
        value_id = int(output.value_id)
        if (
            resident_value_ids is not None
            and value_id not in resident_value_ids
        ):
            continue
        value_attributes = graph.G.nodes[value_id].get("attributes") or {}
        if value_attributes.get("producer_kind") == "aggregate":
            continue
        bindings.append((
            value_id,
            int(output.result_value_id),
            induction_name,
            source_start,
        ))
    return tuple(dict.fromkeys(bindings))


@dataclass(frozen=True)
class LoopBackendCapabilities:
    backend: str
    native_for: bool = False
    native_while: bool = False
    dynamic_bounds: bool = False
    kpn: bool = False
    unroll_limit: int = 8


def _post_planner_node_row(
    graph: Any, node_id: int, transform_name: str, operand_node: int,
    operand_cell: Any = None,
) -> Any:
    """The ``canonical_value`` row of a node the planner added after the
    canonical relabel (a loop port, an unrolled constant): NOVEL under the
    named transform from ``operand_cell`` (else the identity cell of
    ``operand_node``, the loop construct), on a row with no ``NEW`` because
    the id is the graph's dense ``next_process_value_id`` (plan 80, A2.6).
    Returns the Ref, or None when the graph has no canonical scope."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import CANONICAL_VALUE, LOOP_COMPOSER
    from .identity_concordance import (
        Mode, Novel, current_identity_book,
    )

    read_scope = graph.G.graph.get("lexical_read_scope")
    if read_scope is None or not graph.G.graph.get("canonical_value_ids"):
        return None
    book = current_identity_book()
    transform = book.registry.transforms[transform_name]
    if operand_cell is None:
        try:
            operand_cell = node_identity_cell(graph, int(operand_node))
        except ValueError:
            return None
    data = graph.G.nodes[int(node_id)]
    return book.post(
        CANONICAL_VALUE, (tuple(read_scope), int(node_id)),
        (str(data.get("type") or ""), str(data.get("op") or ""),
         str(data.get("label") or "")),
        stage=LOOP_COMPOSER, provenance=Novel(transform, (operand_cell,)),
        mode=Mode.CONCORD,
    )


def _post_loop_carried_binding(
    graph: Any, loop_id: int, updated: int, initial: int, names: tuple,
) -> Any:
    """Row (read scope, loop, updated, initial) -> binding names, DERIVED
    from the ``name_binding`` cells of the initial and the updated version
    of each name and the loop construct's identity cell (plan 80, A2.6)."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        BindingFact, LOOP_CARRIED_BINDING, LOOP_COMPOSER, NAME_BINDING,
    )
    from .identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    book = current_identity_book()
    scope = tuple(graph.G.graph.get("lexical_read_scope"))
    row = (scope, int(loop_id), int(updated), int(initial))
    fact = tuple(names)
    page = book.pages.get(LOOP_CARRIED_BINDING.name)
    if page is not None and page.latest(row) is not None:
        # ``concord`` semantics: the first statement owns the row.
        if page.latest(row) != fact:
            raise ValueError(
                f"loop_carried_binding disagreement for {row!r}: "
                f"recorded={page.latest(row)!r}, proposed={fact!r}"
            )
        return book.latest_ref(LOOP_CARRIED_BINDING, row)
    cells: list = []
    bindings = book.pages.get(NAME_BINDING.name)
    if bindings is not None:
        wanted = {int(initial), int(updated)}
        for binding_row in bindings.scope_rows(scope):
            if str(binding_row[1]) not in names:
                continue
            binding_fact = bindings.latest(binding_row)
            if (
                isinstance(binding_fact, BindingFact)
                and int(binding_fact.value_id) in wanted
            ):
                cells.append(book.latest_ref(NAME_BINDING, binding_row))
    try:
        if int(loop_id) in graph.G:
            cells.append(node_identity_cell(graph, int(loop_id)))
    except ValueError:
        pass
    if not cells:
        book.page(LOOP_CARRIED_BINDING).concord(row, fact)
        return book.latest_ref(LOOP_CARRIED_BINDING, row)
    return book.post(
        LOOP_CARRIED_BINDING, row, fact, stage=LOOP_COMPOSER,
        provenance=Derived(tuple(dict.fromkeys(cells))), mode=Mode.CONCORD,
    )


def selected_loop_return_sources(book, graph, result_id):
    """Read a single authored return rewritten to its exact carried result."""
    from .concordance_declarations import (
        BindingFact, CANONICAL_VALUE, ContainerKind, INGESTION_VALUE, LOOP_CARRIED_BINDING,
        LOOP_COMPOSER, LOOP_RESULT_PORT_BINDING, NAME_BINDING, PROCESS_GRAPH_OPERANDS,
        READ_SCOPE_FORK, RETURN_SITE_CONTAINER, RETURN_SITE_SLOT, SCOPE_ORIGIN, ScopeFork,
    )
    from .identity_concordance import Ref, _canonical_identity_base

    target = graph.G
    scope = tuple(target.graph.get("lexical_read_scope") or ())
    if not scope:
        return ()

    def current(page, row):
        ref = book.latest_ref(page, row)
        return (None, None) if ref is None else (ref, book.page(page).cell(row, ref.column))

    result, fact = current(CANONICAL_VALUE, (scope, result_id))
    port, binding = current(LOOP_RESULT_PORT_BINDING, (scope, result_id))
    edges, operands = current(PROCESS_GRAPH_OPERANDS, (scope, result_id))
    data = target.nodes.get(result_id, {})
    if (None in (result, port, edges) or not isinstance(fact, tuple) or fact[:2] != ("LoopResult", "loopresult")
            or not isinstance(binding, str) or not binding
            or (result, LOOP_COMPOSER) not in book.edges_into(port)
            or data.get("type") != "LoopResult"
            or tuple(role for _, role in operands) != ("control", "value")):
        return ()
    (loop, _), (update, _) = operands
    if any(ref.page != CANONICAL_VALUE or ref.row[0] != scope
           or book.latest_ref(ref.page, ref.row) != ref for ref in (loop, update)):
        return ()
    loop_id, update_id = loop.row[1], update.row[1]
    live_ports = tuple(data.get("parents") or ())
    attributes = data.get("attributes") or {}
    if (len(live_ports) != 2 or set(live_ports) != {(loop_id, "control"), (update_id, "value")}
            or attributes.get("binding_name") != binding or attributes.get("loop_id") != loop_id
            or attributes.get("result_kind") != "carried"
            or not {result, loop, update} <= {ref for ref, _ in book.edges_into(edges)}):
        return ()

    carried = book.page(LOOP_CARRIED_BINDING)
    match = tuple(row for row in carried.scope_rows(scope)
                  if row[1] == loop_id and binding in (carried.latest(row) or ()))
    if len(match) != 1:
        return ()
    carry_row, = match
    carry, names = current(LOOP_CARRIED_BINDING, carry_row)
    if carry is None or names != (binding,) or carry_row[2] != update_id:
        return ()
    seed_id = carry_row[3]
    loop_data = target.nodes.get(loop_id, {})
    loop_attributes = loop_data.get("attributes") or {}
    authored_carries = loop_attributes.get("loop_carried_bindings") or {}
    result_ports = loop_attributes.get("loop_result_ports") or {}
    if (authored_carries.get(binding) != (seed_id, update_id)
            or result_ports.get(binding) != result_id
            or tuple(name for name, value in result_ports.items() if value == result_id) != (binding,)):
        return ()
    seed, _ = current(CANONICAL_VALUE, (scope, seed_id))
    minted = book.mint_of(result)
    if (seed is None or seed == update or minted is None or minted[0].name != "loop_result_port"
            or minted[1] not in ((loop,), (carry,))):
        return ()
    carry_parents = {ref for ref, stage in book.edges_into(carry) if stage == LOOP_COMPOSER}
    if loop not in carry_parents:
        return ()
    versions = {}
    for ref in carry_parents:
        if ref.page != NAME_BINDING or ref.row[:2] != (scope, binding):
            continue
        current_ref, version = current(NAME_BINDING, ref.row)
        if current_ref != ref or not isinstance(version, BindingFact) or version.value_id in versions:
            return ()
        versions[version.value_id] = ref
    if set(versions) != {seed_id, update_id}:
        return ()

    sites = target.graph.get("return_site_spans") or {}
    if len(sites) != 1:
        return ()
    site, = sites
    if (not isinstance(site, Ref) or site.page != INGESTION_VALUE
            or book.latest_ref(site.page, site.row) != site):
        return ()
    returned_name = graph.node_map.get(site.row[1])
    if not isinstance(returned_name, ast.Name) or returned_name.id != binding:
        return ()
    row = (scope, site, 0)
    container, kind = current(RETURN_SITE_CONTAINER, (scope, site))
    slot, payload = current(RETURN_SITE_SLOT, row)
    if kind != ContainerKind.VALUE or slot is None or payload != result:
        return ()
    slot_parents = {ref for ref, stage in book.edges_into(slot) if stage == LOOP_COMPOSER}
    previous = tuple(ref for ref in slot_parents
                     if ref.page == RETURN_SITE_SLOT and ref.row == row and ref.column + 1 == slot.column)
    if len(previous) != 1 or not {result, site} <= slot_parents:
        return ()
    previous, = previous
    before = book.page(RETURN_SITE_SLOT).cell(row, previous.column)
    inherited = ()
    if before != update:
        origin, fork = current(SCOPE_ORIGIN, (scope,))
        if (not isinstance(fork, ScopeFork) or not fork.copy_on_read or fork.projection is not None
                or not isinstance(before, Ref) or before.page != CANONICAL_VALUE
                or before.row != (tuple(fork.source_scope), update_id)
                or _canonical_identity_base(book, update) != before
                or book.latest_ref(before.page, before.row) != before):
            return ()
        original, original_value = current(RETURN_SITE_SLOT, (tuple(fork.source_scope), site, 0))
        if original is None or original_value != before or (original, READ_SCOPE_FORK) not in book.edges_into(previous):
            return ()
        inherited = (origin, original, before)
    return (
        result, port, edges, loop, carry, seed, update, versions[seed_id], versions[update_id],
        site, container, slot, previous, *inherited,
    )


def _post_loop_region_membership(
    graph: Any, loop_id: int, region_indices: tuple,
) -> None:
    """Row (read scope, loop) -> the regions this loop owns: the
    ``deployment_region`` cells of ``region_indices`` under the graph's
    planning scope when those rows exist (else the ordinals), DERIVED from
    those cells and the loop construct's identity cell (plan 80, A2.4).
    ``place_loop_carried_region_producers.owned_regions`` reads either."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        DEPLOYMENT_REGION, LOOP_COMPOSER, LOOP_REGION_MEMBERSHIP,
    )
    from .glsl_deployment_strategy import _post_if_changed
    from .identity_concordance import current_identity_book

    book = current_identity_book()
    scope = tuple(graph.G.graph.get("lexical_read_scope"))
    row = (scope, int(loop_id))
    planning_scope = graph.G.graph.get("planning_scope")
    region_cells = []
    if planning_scope is not None:
        for index in region_indices:
            cell = book.latest_ref(DEPLOYMENT_REGION, (planning_scope, int(index)))
            if cell is None:
                region_cells = []
                break
            region_cells.append(cell)
    fact = tuple(region_cells) if region_cells else tuple(region_indices)
    cells = list(region_cells)
    try:
        if int(loop_id) in graph.G:
            cells.append(node_identity_cell(graph, int(loop_id)))
    except ValueError:
        pass
    if not cells:
        book.page(LOOP_REGION_MEMBERSHIP).revise(row, fact)
        return
    _post_if_changed(
        LOOP_REGION_MEMBERSHIP, row, fact, stage=LOOP_COMPOSER,
        cells=tuple(cells),
    )


def _rebuild_graph_edges(graph: Any) -> None:
    """Make NetworkX edges and cached parent/child tables agree."""

    from ..common.tensors.topological_reducer import _set_operands

    graph.G.remove_edges_from(tuple(graph.G.edges))
    for node_id in graph.G:
        graph.G.nodes[node_id]["children"] = []
    for node_id, data in graph.G.nodes(data=True):
        (data.get("attributes") or {}).pop("recursion_region_id", None)
        (data.get("attributes") or {}).pop("control_ir_owned", None)
        normalized = [
            (int(parent), role)
            for parent, role in data.get("parents") or ()
            if int(parent) in graph.G
        ]
        # The one writer materializes the edge and ``children`` for every
        # operand position; a parent that left the graph retires.
        _set_operands(graph, node_id, normalized, cause=_LOOP_EDGE_REBUILD)
    try:
        generations = tuple(nx.topological_generations(graph.G))
    except nx.NetworkXUnfeasible:
        # A retained loop deliberately has feedback: its next-iteration value
        # depends on the body, while the body depends on the loop-carried
        # input port.  That is irreducible recursion, not an invalid attempt
        # to schedule the body as straight-line SSA.  Preserve the feedback
        # edges for SemanticLoop/LoopBlock lowering and topologically order
        # only the condensation graph, whose nodes are the strongly connected
        # components of this graph.
        components = tuple(nx.strongly_connected_components(graph.G))
        condensed = nx.condensation(graph.G, scc=components)
        recursive_components = []
        generations = []
        for generation in nx.topological_generations(condensed):
            members = set()
            for component_id in generation:
                component_members = frozenset(
                    int(node_id)
                    for node_id in condensed.nodes[component_id]["members"]
                )
                members.update(component_members)
                if (
                    len(component_members) > 1
                    or any(
                        graph.G.has_edge(node_id, node_id)
                        for node_id in component_members
                    )
                ):
                    recursive_components.append(component_members)
            generations.append(tuple(sorted(members)))
        recursion_table = {}
        for component_index, component in enumerate(recursive_components):
            incoming = []
            outgoing = []
            feedback = []
            for source, target, edge_data in graph.G.edges(data=True):
                edge = (
                    int(source),
                    int(target),
                    str(edge_data.get("role", "")),
                )
                if source in component and target in component:
                    feedback.append(edge)
                elif source not in component and target in component:
                    incoming.append(edge)
                elif source in component and target not in component:
                    outgoing.append(edge)
            recursion_table[component_index] = {
                "kind": "irreducible_recursion",
                "lower_as": "while",
                "control_ir": True,
                "members": tuple(sorted(component)),
                "control_members": tuple(sorted(
                    node_id
                    for node_id in component
                    if _is_control_ir_node(graph.G.nodes[node_id])
                )),
                "incoming": tuple(sorted(incoming)),
                "outgoing": tuple(sorted(outgoing)),
                "feedback": tuple(sorted(feedback)),
            }
            for node_id in component:
                attributes = graph.G.nodes[node_id].setdefault(
                    "attributes", {}
                )
                attributes["recursion_region_id"] = component_index
                if _is_control_ir_node(graph.G.nodes[node_id]):
                    attributes["control_ir_owned"] = True
        graph.G.graph["recursion_table"] = recursion_table
    else:
        graph.G.graph.pop("recursion_table", None)
    graph.levels = {
        int(node_id): int(level)
        for level, generation in enumerate(generations)
        for node_id in generation
    }


_CACHED_VALUE_ID_LEDGERS = (
    "aggregate_leaf_value_ids",
    "materialized_source_value_ids",
    "materialized_value_ids",
)


def _retarget_cached_value_ids(
    data: dict[str, Any],
    old_value_id: int,
    replacements: tuple[int, ...],
) -> None:
    """Keep a node's cached id copies equal to its (about to be) rewritten edges.

    Several node attributes are verbatim copies of parent edges or of other
    nodes' ids -- the leaf ledgers (`aggregate_leaf_value_ids`,
    `materialized_source_value_ids`, `materialized_value_ids`), a port's
    `value_source_id`, and a loop node's own `loop_carried_bindings` /
    `loop_target_initials` / `loop_state_effects` /
    `loop_iteration_outputs`. Every consumer that prefers the cache over the
    edge (region capture expansion, iterable trip counts, the retained-loop
    port builder itself, `_tensor_descriptor`'s identity check) reads the
    PRE-rewrite id forever if only the edge moves. The canonical relabel in
    `topological_reducer._normalize_lexical_values` already remaps exactly
    this set; the two edge rewriters here must too. `replacements` follows
    `_replace_parent_value`: one id substitutes in place, several expand a
    ledger entry the way an `elts`/`argN` edge is expanded.
    """

    old_value_id = int(old_value_id)
    new_ids = tuple(int(value_id) for value_id in replacements)
    if not new_ids:
        return
    single = new_ids[0] if len(new_ids) == 1 else None

    def substitute(value_ids) -> tuple[int, ...]:
        rewritten: list[int] = []
        for value_id in value_ids:
            if int(value_id) == old_value_id:
                rewritten.extend(new_ids)
            else:
                rewritten.append(int(value_id))
        return tuple(rewritten)

    attributes = data.get("attributes")
    if not isinstance(attributes, dict):
        return
    for ledger in _CACHED_VALUE_ID_LEDGERS:
        entries = attributes.get(ledger)
        if entries and any(int(entry) == old_value_id for entry in entries):
            attributes[ledger] = substitute(entries)
    if single is not None:
        # A conditional's initial value is the same retained collection
        # whose continuation edge moves here. Leaving its ListComp id behind
        # misclassifies a one-branch rebind as an unrelated two-list merge.
        if attributes.get("initial_value_id") == old_value_id:
            attributes["initial_value_id"] = single
        if attributes.get("value_source_id") == old_value_id:
            attributes["value_source_id"] = single
        carried = attributes.get("loop_carried_bindings")
        if isinstance(carried, dict) and any(
            int(initial) == old_value_id or int(updated) == old_value_id
            for initial, updated in carried.values()
        ):
            attributes["loop_carried_bindings"] = {
                name: (
                    single if int(initial) == old_value_id else int(initial),
                    single if int(updated) == old_value_id else int(updated),
                )
                for name, (initial, updated) in carried.items()
            }
        break_bindings = attributes.get("loop_break_bindings")
        if isinstance(break_bindings, dict) and any(
            int(initial) == old_value_id or int(continuation) == old_value_id
            for initial, continuation in break_bindings.values()
        ):
            attributes["loop_break_bindings"] = {
                name: (
                    single if int(initial) == old_value_id else int(initial),
                    single if int(continuation) == old_value_id
                    else int(continuation),
                )
                for name, (initial, continuation) in break_bindings.items()
            }
        break_sites = attributes.get("loop_break_sites")
        if isinstance(break_sites, dict) and any(
            old_value_id in (int(initial), int(updated), int(value))
            for site_values in break_sites.values()
            for (initial, updated), value in site_values.items()
        ):
            attributes["loop_break_sites"] = {
                span: {
                    (
                        single if int(initial) == old_value_id
                        else int(initial),
                        single if int(updated) == old_value_id
                        else int(updated),
                    ): (single if int(value) == old_value_id else int(value))
                    for (initial, updated), value in site_values.items()
                }
                for span, site_values in break_sites.items()
            }
        initials = attributes.get("loop_target_initials")
        if isinstance(initials, dict) and any(
            int(value_id) == old_value_id for value_id in initials.values()
        ):
            attributes["loop_target_initials"] = {
                name: single if int(value_id) == old_value_id else int(value_id)
                for name, value_id in initials.items()
            }
        effects = attributes.get("loop_state_effects")
        if effects and any(
            int(effect.get(key, -1)) == old_value_id
            for effect in effects
            for key in ("state_input_id", "effect_node_id")
        ):
            attributes["loop_state_effects"] = tuple(
                {
                    **effect,
                    **{
                        key: single
                        for key in ("state_input_id", "effect_node_id")
                        if int(effect.get(key, -1)) == old_value_id
                    },
                }
                for effect in effects
            )
        outputs = attributes.get("loop_iteration_outputs")
        if outputs and any(
            int(output.get(key, -1)) == old_value_id
            for output in outputs
            for key in ("value_id", "result_value_id", "materializer_node_id")
        ):
            attributes["loop_iteration_outputs"] = tuple(
                {
                    **output,
                    **{
                        key: single
                        for key in (
                            "value_id", "result_value_id",
                            "materializer_node_id",
                        )
                        if int(output.get(key, -1)) == old_value_id
                    },
                }
                for output in outputs
            )


def _retarget_plan_value_ids(
    plan: LoopPlan, old_value_id: int, new_value_id: int
) -> LoopPlan:
    """Return ``plan`` with every cached ``old_value_id`` renamed.

    A plan is built from the loop node's attributes before any port exists
    (`_loop_plans`), so its `state_input_id`s, carried initials and
    iteration outputs are copies of graph values. Once an earlier loop's
    `rewire_continuation` redirects those values' consumer edges, the copies
    are stale exactly like a node attribute would be; `add_port` builds the
    later loop's state port from the copy, so it must be renamed too.
    """

    old_value_id = int(old_value_id)
    new_value_id = int(new_value_id)

    def rename(value_id: int) -> int:
        return new_value_id if int(value_id) == old_value_id else int(value_id)

    def rename_effects(
        effects: tuple[LoopStateEffect, ...],
    ) -> tuple[LoopStateEffect, ...]:
        return tuple(
            replace(
                effect,
                state_input_id=rename(effect.state_input_id),
                effect_node_id=rename(effect.effect_node_id),
                argument_value_ids=tuple(
                    rename(value_id) for value_id in effect.argument_value_ids
                ),
            )
            if old_value_id in (
                int(effect.state_input_id), int(effect.effect_node_id),
                *map(int, effect.argument_value_ids),
            )
            else effect
            for effect in effects
        )

    def rename_outputs(
        outputs: tuple[LoopIterationOutput, ...],
    ) -> tuple[LoopIterationOutput, ...]:
        return tuple(
            replace(
                output,
                value_id=rename(output.value_id),
                result_value_id=rename(output.result_value_id),
                materializer_node_id=rename(output.materializer_node_id),
            )
            if old_value_id in (
                int(output.value_id), int(output.result_value_id),
                int(output.materializer_node_id),
            )
            else output
            for output in outputs
        )

    loop = plan.loop
    carried = tuple(
        (name, rename(initial), rename(updated))
        for name, initial, updated in loop.carried_bindings
    )
    return_controls = tuple(
        (
            None if node_id is None else rename(node_id),
            tuple((rename(predicate_id), expect_true) for predicate_id, expect_true in chain),
            tuple(None if slot is None else rename(slot) for slot in slots),
            site,
        )
        for node_id, chain, slots, site in loop.return_controls
    )
    control_sites = tuple(
        (
            rename(site_id),
            action,
            tuple(
                (rename(predicate_id), expect_true)
                for predicate_id, expect_true in chain
            ),
            tuple(
                ((rename(initial), rename(updated)), rename(value))
                for (initial, updated), value in site_values
            ),
            arm_span,
        )
        for site_id, action, chain, site_values, arm_span in loop.control_sites
    )
    break_bindings = tuple(
        (name, rename(initial), rename(continuation))
        for name, initial, continuation in loop.break_bindings
    )
    renamed_loop = (
        replace(
            loop,
            carried_bindings=carried,
            state_effects=rename_effects(loop.state_effects),
            iteration_outputs=rename_outputs(loop.iteration_outputs),
            return_controls=return_controls,
            control_sites=control_sites,
            break_bindings=break_bindings,
        )
        if (
            carried != tuple(loop.carried_bindings)
            or return_controls != tuple(loop.return_controls)
            or control_sites != tuple(loop.control_sites)
            or break_bindings != tuple(loop.break_bindings)
            or any(
                old_value_id in (
                    int(effect.state_input_id), int(effect.effect_node_id),
                    *map(int, effect.argument_value_ids),
                )
                for effect in loop.state_effects
            )
            or any(
                old_value_id in (
                    int(output.value_id), int(output.result_value_id),
                    int(output.materializer_node_id),
                )
                for output in loop.iteration_outputs
            )
        )
        else loop
    )
    semantic = plan.semantic
    renamed_semantic = semantic
    if semantic is not None:
        semantic_carried = tuple(
            replace(
                state,
                initial_value_id=rename(state.initial_value_id),
                next_value_id=rename(state.next_value_id),
            )
            if old_value_id in (
                int(state.initial_value_id), int(state.next_value_id),
            )
            else state
            for state in semantic.carried
        )
        renamed_semantic = replace(
            semantic,
            carried=semantic_carried,
            state_effects=rename_effects(semantic.state_effects),
            iteration_outputs=rename_outputs(semantic.iteration_outputs),
        )
    if renamed_loop is loop and renamed_semantic is semantic:
        return plan
    return replace(plan, loop=renamed_loop, semantic=renamed_semantic)


def _replace_parent_value(
    graph: Any,
    old_value_id: int,
    replacements: tuple[int, ...],
) -> None:
    """Replace one value use without identifying its distinct consumers."""

    from ..common.tensors.topological_reducer import _set_operands

    old_value_id = int(old_value_id)
    for _node_id, data in graph.G.nodes(data=True):
        _retarget_cached_value_ids(data, old_value_id, replacements)
        parents = tuple(data.get("parents") or ())
        if not any(int(parent) == old_value_id for parent, _role in parents):
            continue
        rewritten = []
        for parent, role in parents:
            if int(parent) != old_value_id:
                rewritten.append((int(parent), role))
                continue
            if len(replacements) == 1:
                rewritten.append((int(replacements[0]), role))
                continue
            role_text = str(role)
            prefix = (
                "arg"
                if role_text.startswith("arg")
                else "elts"
                if role_text in {"elt", "elts"}
                else role_text
            )
            rewritten.extend(
                (
                    int(replacement),
                    f"{prefix}{index}" if prefix == "arg" else prefix,
                )
                for index, replacement in enumerate(replacements)
            )
        _set_operands(
            graph, _node_id, rewritten, cause=_LOOP_PARENT_REPLACEMENT,
            same=(
                {old_value_id: int(replacements[0])}
                if len(replacements) == 1 else None
            ),
        )
    graph.roots = [
        (
            int(replacements[-1])
            if int(root) == old_value_id and replacements
            else int(root)
        )
        for root in graph.roots
    ]


def _source_loop_control_work(graph: Any, loop: LoopDescriptor):
    """The incumbent loop-work fact, also required before unroll selection."""
    from .process_graph_facts import operation as process_operation
    from .concordance_declarations import SOURCE_LOOP_CONTROL_WORK, CONTROL_PROGRAM_BUILD
    from .identity_concordance import current_identity_book, Derived, Mode
    from ..common.tensors.topological_reducer import node_identity_cell
    process_cells = tuple(cell for node in loop.body_nodes if node in graph.G
                          for _operation, cell in (process_operation(graph, int(node)),)
                          if cell is not None)
    site_cells = tuple(node_identity_cell(graph, int(site))
                       for site, _action, _chain, _values, _arm in loop.control_sites)
    if not process_cells and not site_cells:
        return None
    book = current_identity_book()
    row = (graph.G.graph['lexical_read_scope'], int(loop.node_id))
    fact = (site_cells, process_cells)
    previous = book.latest_ref(SOURCE_LOOP_CONTROL_WORK, row)
    if previous is not None and book.page(SOURCE_LOOP_CONTROL_WORK).cell(previous.row, previous.column) == fact:
        return previous
    return book.post(SOURCE_LOOP_CONTROL_WORK, row, fact, stage=CONTROL_PROGRAM_BUILD,
        provenance=Derived((node_identity_cell(graph, int(loop.node_id)), *site_cells, *process_cells)),
        mode=Mode.CONCORD if previous is None else Mode.REVISE)


def exact_enumerate_row_binding(
    graph: Any, loop_node_id: int, iterable_node_id: int,
    target_bindings: Iterable[tuple[str, int]], induction: str,
) -> tuple[tuple[int, int, str, int | str | None], ...]:
    """The authored counter and whole-row identities of enumerate(source).

    Shared by early type publication and retained control composition. Nested
    destructuring keeps the composer's existing separate column treatment.
    """
    G = getattr(graph, "G", graph)
    expression = G.nodes.get(int(loop_node_id), {}).get("expr_obj")
    data = G.nodes.get(int(iterable_node_id), {})
    attributes = data.get("attributes") or {}
    identity = attributes.get("extraction_identity") or attributes.get("static_python_reference")
    if (identity not in {"enumerate", "builtins.enumerate"}
            or not isinstance(expression, ast.For)
            or not isinstance(expression.target, (ast.Tuple, ast.List))
            or len(expression.target.elts) != 2
            or not all(isinstance(member, ast.Name) for member in expression.target.elts)):
        return ()
    targets = tuple(target_bindings)
    names = tuple(member.id for member in expression.target.elts)
    if len(set(names)) != 2 or len(targets) != 2 or set(dict(targets)) != set(names):
        return ()
    sources = tuple(int(parent) for parent, role in data.get("parents", ())
                    if str(role) in {"arg", "args", "arg:0", "arg0"})
    if len(sources) != 1 or sources[0] not in G:
        return ()
    ids = dict(targets)
    if len(set(ids.values())) != 2:
        return ()
    return ((sources[0], int(ids[names[0]]), str(induction), "induction"),
            (sources[0], int(ids[names[1]]), str(induction), None))


def exact_zip_projected_iterable_bindings(
    graph: Any,
    loop_node_id: int,
    iterable_node_id: int,
    target_bindings: Iterable[tuple[str, int]],
    induction: str,
) -> tuple[tuple[int, int, str, int | None], ...]:
    """Correlate a nested ``zip`` target with its exact source columns.

    This is the one structural writer used both by eager descriptor
    publication and retained-loop composition.  The outer target position
    selects the exact zip argument; destructuring inside that target selects
    a column of that argument's row.  Flattened target order is never used as
    a proxy for either relation.
    """

    G = getattr(graph, "G", graph)
    loop_expression = G.nodes.get(int(loop_node_id), {}).get("expr_obj")
    iterable_data = G.nodes.get(int(iterable_node_id), {})
    identity = str(
        (iterable_data.get("attributes") or {}).get("extraction_identity")
        or (iterable_data.get("attributes") or {}).get(
            "static_python_reference"
        )
        or ""
    )
    if identity not in {"zip", "builtins.zip"} or not isinstance(
        loop_expression, (ast.For, ast.comprehension),
    ) or not isinstance(loop_expression.target, (ast.Tuple, ast.List)):
        return ()
    numbered_sources: dict[int, int] = {}
    for parent, role in iterable_data.get("parents", ()):
        match = re.fullmatch(r"arg(?::)?(\d+)", str(role))
        if match is None:
            continue
        position = int(match.group(1))
        if position in numbered_sources:
            return ()
        numbered_sources[position] = int(parent)
    if not numbered_sources or set(numbered_sources) != set(
        range(len(numbered_sources))
    ):
        return ()
    sources = tuple(
        numbered_sources[position] for position in range(len(numbered_sources))
    )
    if len(loop_expression.target.elts) != len(sources):
        return ()
    target_bindings = tuple(target_bindings)
    target_ids = dict(target_bindings)

    def project(
        target: ast.AST, source: int,
    ) -> tuple[tuple[int, int, str, int | None], ...]:
        if isinstance(target, ast.Name):
            target_id = target_ids.get(target.id)
            return () if target_id is None else ((
                int(source), int(target_id), str(induction), None,
            ),)
        if not isinstance(target, (ast.Tuple, ast.List)):
            return ()
        projected = []
        for column, member in enumerate(target.elts):
            if not isinstance(member, ast.Name):
                return ()
            target_id = target_ids.get(member.id)
            if target_id is None:
                return ()
            projected.append((
                int(source), int(target_id), str(induction), int(column),
            ))
        return tuple(projected)

    bindings = tuple(
        binding
        for source, target in zip(
            sources, loop_expression.target.elts, strict=True,
        )
        for binding in project(target, source)
    )
    return bindings if {
        int(binding[1]) for binding in bindings
    } == {
        int(target_id) for _name, target_id in target_bindings
    } else ()


def loop_requires_iterative_control(graph: Any, plan: LoopPlan) -> bool:
    """The evaporator's existing terminal/conditional control boundary.

    ``last([1.5])`` folds its isinstance branch out of the graph while the
    authored loop still contains that If. Evaporation rejects that exact AST
    boundary; its retained realization must consult the same predicate or an
    UNROLL plan with no emitted iterations erases the loop's carried value.
    """
    # An authored ``If`` whose node is resident in the body of a ``for`` loop
    # whose ingested activity can be unrolled is cloned per iteration with
    # its own conditional identity and its own activity occurrence
    # (``evaporate_unrolled_loops``, ``_unroll_loop_activity``).  One with no
    # resident node (folded out of the graph, as ``last([1.5])``'s isinstance
    # branch) has nothing to clone, and keeps its iterative owner; so does
    # every If of a loop whose activity layout is not admitted.
    resident_ifs = {
        id(expression)
        for node_id in plan.loop.body_nodes
        if int(node_id) in graph.G
        for expression in (graph.G.nodes[int(node_id)].get("expr_obj"),)
        if isinstance(expression, ast.If)
    } if _loop_activity_layout(graph, int(plan.loop.node_id)) is not None else set()
    return bool(_source_loop_control_work(graph, plan.loop) or plan.loop.return_controls) or any(
        isinstance(member_expression, ast.If)
        and id(member_expression) not in resident_ifs
        for loop_expression in (
            graph.G.nodes.get(int(plan.loop.node_id), {}).get("expr_obj"),
        )
        if isinstance(loop_expression, (ast.For, ast.AsyncFor, ast.While))
        for statement in loop_expression.body
        for member_expression in ast.walk(statement)
    )


def loops_never_iterate(graph: Any, plans: Iterable[LoopPlan]) -> bool:
    """Every plan's loop provably runs zero times and has no ``else`` arm.

    The planner names such a loop ``CONSTANT`` ("the loop has no iterations")
    from its static trip count.  Its body never runs, so nothing the body
    holds -- an authored ``if``/``break``/``return``, a call, a keyed delete,
    an indexed store, a failure site, a collection mutation -- can take
    effect; every carried name leaves the loop holding its entry value.  A
    ``for ... else`` arm DOES run on zero trips, so a loop with one is not
    admitted here.
    """
    plans = tuple(plans)
    if not plans:
        return False
    for plan in plans:
        if plan.strategy is not LoopStrategy.CONSTANT or plan.loop.trip_count != 0:
            return False
        expression = graph.G.nodes.get(int(plan.loop.node_id), {}).get("expr_obj")
        if not isinstance(expression, (ast.For, ast.AsyncFor)) or expression.orelse:
            return False
    return True


def _loop_activity_layout(
    graph: Any, loop_id: int, *, never_iterates: bool = False,
) -> tuple | None:
    """``(scope, loop occurrence, body rows)`` when ingested iteration
    activity can be unrolled per iteration; ``None`` otherwise.

    The ingested layout (``source_control_ingestion.visit``) is ``enter ->
    iter -> select -> body_enter -> target, body -> body_exit``, with
    ``body_exit -> select`` the declared ``repeat`` backedge, ``body_exit ->
    exit`` the ``iteration_extent`` and ``select -> orelse/exit`` the
    ``exhausted`` edges.  The body is every activity point guarded by
    ``(loop, 'body')``.  Only that layout is admitted: an edge entering or
    leaving the body any other way, or a terminal ``return`` in the body,
    keeps the loop's iterative control.
    """

    from .concordance_declarations import (
        SOURCE_ACTIVITY_EDGE as _EDGE, SOURCE_ACTIVITY_NODE as _NODE,
        SOURCE_TERMINAL_RETURN as _RETURN,
    )
    from .control_activity import activity_scope, binding
    from .identity_concordance import current_identity_book

    if int(loop_id) not in graph.G or not isinstance(
        graph.G.nodes[int(loop_id)].get("expr_obj"), (ast.For, ast.comprehension),
    ):
        return None
    book = current_identity_book()
    try:
        scope = activity_scope(graph, book=book)
        points, _cell = binding(graph, int(loop_id), book=book)
    except ValueError:
        return None
    if points is None:
        return None
    node_page = book.page(_NODE)
    enter = points[0]
    if node_page.cell(enter.row, enter.column)[0] not in {"For", "comprehension"}:
        return None
    occurrence = enter.row[1]
    body = frozenset(
        row for row in node_page.scope_rows(scope)
        if (occurrence, "body") in tuple(node_page.latest(row)[1])
    )
    if not body:
        return None
    # A loop that never iterates (``loops_never_iterate``) unrolls to zero
    # copies of its body: every edge into or out of the body -- a ``break``
    # or ``return`` included -- is dropped with it, so no edge shape refuses.
    if never_iterates:
        return scope, occurrence, body
    for _scope, before, after, relation in book.page(_EDGE).scope_rows(scope):
        leaves, enters = before.row in body, after.row in body
        if leaves == enters:
            continue
        if enters and not (
            before.row == (scope, occurrence, "select")
            and after.row == (scope, occurrence, "body_enter")
            and relation == "body"
        ):
            return None
        if leaves and not (
            before.row == (scope, occurrence, "body_exit")
            and (after.row, relation) in {
                ((scope, occurrence, "select"), "repeat"),
                ((scope, occurrence, "exit"), "iteration_extent"),
            }
        ):
            return None
    return_page = book.page(_RETURN)
    for row in return_page.scope_rows(scope):
        if (occurrence, "body") in tuple(return_page.latest(row)[2]):
            return None
    return scope, occurrence, body


def _unroll_loop_activity(
    graph: Any,
    loop_id: int,
    layout: tuple,
    iteration_mappings: tuple[dict[int, int], ...],
) -> frozenset[int]:
    """Give an evaporated loop's copy its own unrolled activity graph.

    Program: ``for x in range(6): if x * 2 > n: total += x`` (corpus c65),
    and the AbstractTensor YoungMan's ``for map_name in map_names:
    loaded_map = self._load_map(...); if loaded_map is not None: maps[...] =
    loaded_map``.  Wrong record: evaporation cloned the body's values per
    iteration but bound every clone to the authored body's activity points,
    so the activity graph still held ONE occurrence of the body under a
    ``repeat`` backedge for a loop that no longer exists, and conditional
    ownership (``control_activity.memberships``) could name only one If for
    all iterations.  Rule: the copy's read scope gets a new activity scope,
    every row of it DERIVED from the row it continues -- points and edges
    outside the body as they were; body points once per iteration, on a
    ``SOURCE_SPAN`` occurrence ``<path>@<loop path>[k]`` derived from the
    authored span and the loop's, guarded by that iteration's owners (the
    loop's own ``body`` guard is gone); the backedge replaced by ``body_exit
    k -> body_enter k+1`` and the last iteration flowing on to the loop's
    ``exhausted`` successors; each clone bound to its iteration's points.
    The read scope's ``source_activity_scope`` row is revised to the new
    scope, so every later reader follows the book to the current graph.
    """

    from .concordance_declarations import (
        LOOP_COMPOSER, SOURCE_ACTIVITY_ARM_RELATION, SOURCE_ACTIVITY_BINDING,
        SOURCE_ACTIVITY_CALL, SOURCE_ACTIVITY_CHILD, SOURCE_ACTIVITY_EDGE,
        SOURCE_ACTIVITY_NODE, SOURCE_ACTIVITY_POLICY, SOURCE_ACTIVITY_SCOPE,
        SOURCE_SPAN, SOURCE_TERMINAL_RETURN,
    )
    from .control_activity import binding
    from .identity_concordance import Derived, Mode, current_identity_book
    from ..common.tensors.topological_reducer import node_identity_cell

    book = current_identity_book()
    scope, occurrence, body = layout
    count = len(iteration_mappings)
    read_scope = tuple(graph.G.graph["lexical_read_scope"])
    scope_cell = book.latest_ref(SOURCE_ACTIVITY_SCOPE, (read_scope,))
    unrolled = book.mint_scope(f"{scope!r}|unrolled", LOOP_COMPOSER)
    node_page = book.page(SOURCE_ACTIVITY_NODE)
    span_page = book.page(SOURCE_SPAN)
    body_occurrences = frozenset(row[1] for row in body)
    loop_path = str(occurrence.row[2])
    # The fold may already have removed a guard from the process graph.
    # Its retained control record still belongs to the original activity
    # body and must retire with that body, just like a resident guard.
    retired_controls = set()
    for node_id in graph.G.graph.get("source_control_records") or {}:
        old_points, _ = binding(graph, int(node_id), book=book, scope=scope)
        if old_points is not None and any(point.row in body for point in old_points):
            retired_controls.add(int(node_id))

    def unique(cells):
        return tuple(dict.fromkeys(cell for cell in cells if cell is not None))

    spans: dict = {}

    def iteration_span(authored, index):
        key = (authored, index)
        if key not in spans:
            module, qualname, path = authored.row
            spans[key] = book.post(
                SOURCE_SPAN, (module, qualname, f"{path}@{loop_path}[{index}]"),
                span_page.cell(authored.row, authored.column),
                stage=LOOP_COMPOSER,
                provenance=Derived(unique((authored, occurrence))),
                mode=Mode.CONCORD,
            )
        return spans[key]

    points: dict = {}

    def point(old_row, index):
        key = (old_row, index)
        if key in points:
            return points[key]
        old = book.latest_ref(SOURCE_ACTIVITY_NODE, old_row)
        kind, owners = node_page.cell(old.row, old.column)
        _old_scope, authored, phase = old_row
        if index is None:
            current, current_owners = authored, tuple(owners)
        else:
            current = iteration_span(authored, index)
            current_owners = tuple(
                (
                    iteration_span(owner, index)
                    if owner in body_occurrences else owner,
                    arm,
                )
                for owner, arm in owners
                if (owner, arm) != (occurrence, "body")
            )
        points[key] = book.post(
            SOURCE_ACTIVITY_NODE, (unrolled, current, phase),
            (kind, current_owners), stage=LOOP_COMPOSER,
            provenance=Derived(unique((
                old, current, *(owner for owner, _arm in current_owners),
            ))),
            mode=Mode.CONCORD,
        )
        return points[key]

    def copies(old_row):
        return (
            tuple((index,) for index in range(count))
            if old_row in body else ((None,),)
        )

    for old_row in tuple(node_page.scope_rows(scope)):
        for (index,) in copies(old_row):
            point(old_row, index)

    edge_page = book.page(SOURCE_ACTIVITY_EDGE)
    exhausted = tuple(
        after.row
        for _scope, before, after, relation in edge_page.scope_rows(scope)
        if before.row == (scope, occurrence, "select") and relation == "exhausted"
    )

    def edge(old, before, after, relation):
        book.post(
            SOURCE_ACTIVITY_EDGE, (unrolled, before, after, relation), True,
            stage=LOOP_COMPOSER,
            provenance=Derived(unique((old, before, after))),
            mode=Mode.CONCORD,
        )

    for row in tuple(edge_page.scope_rows(scope)):
        _scope, before, after, relation = row
        old = book.latest_ref(SOURCE_ACTIVITY_EDGE, row)
        leaves, enters = before.row in body, after.row in body
        if not leaves and not enters:
            edge(old, point(before.row, None), point(after.row, None), relation)
        elif leaves and enters:
            for index in range(count):
                edge(old, point(before.row, index), point(after.row, index), relation)
        elif enters:
            if count:
                edge(old, point(before.row, None), point(after.row, 0), relation)
        elif relation == "repeat":
            for index in range(count - 1):
                edge(old, point(before.row, index),
                     point((scope, occurrence, "body_enter"), index + 1), "flow")
            if count:
                for successor in exhausted:
                    edge(old, point(before.row, count - 1),
                         point(successor, None), "flow")
        else:
            for index in range(count):
                edge(old, point(before.row, index), point(after.row, None), relation)

    def carry(page, row, new_row, value, *cells):
        old = book.latest_ref(page, row)
        book.post(
            page, new_row, value, stage=LOOP_COMPOSER,
            provenance=Derived(unique((
                old, *(source for source, _stage in book.edges_into(old)),
                *cells,
            ))),
            mode=Mode.CONCORD,
        )

    for row in tuple(book.page(SOURCE_ACTIVITY_CHILD).scope_rows(scope)):
        _scope, owner, ordinal = row
        first, last = book.page(SOURCE_ACTIVITY_CHILD).latest(row)
        for (index,) in copies(owner.row):
            new_owner = point(owner.row, index)
            new_first = point(first.row, index if first.row in body else None)
            new_last = point(last.row, index if last.row in body else None)
            carry(SOURCE_ACTIVITY_CHILD, row, (unrolled, new_owner, ordinal),
                  (new_first, new_last), new_owner, new_first, new_last)
    for row in tuple(book.page(SOURCE_ACTIVITY_CALL).scope_rows(scope)):
        _scope, authored = row
        value = book.page(SOURCE_ACTIVITY_CALL).latest(row)
        if authored in body_occurrences:
            for index in range(count):
                current = iteration_span(authored, index)
                carry(SOURCE_ACTIVITY_CALL, row, (unrolled, current), value, current)
        else:
            carry(SOURCE_ACTIVITY_CALL, row, (unrolled, authored), value, authored)
    for row in tuple(book.page(SOURCE_ACTIVITY_ARM_RELATION).scope_rows(scope)):
        _scope, owner, before_arm, after_arm = row
        value = book.page(SOURCE_ACTIVITY_ARM_RELATION).latest(row)
        owners = (
            tuple(iteration_span(owner, index) for index in range(count))
            if owner in body_occurrences else (owner,)
        )
        for current in owners:
            carry(SOURCE_ACTIVITY_ARM_RELATION, row,
                  (unrolled, current, before_arm, after_arm), value, current)
    for row in tuple(book.page(SOURCE_TERMINAL_RETURN).scope_rows(scope)):
        _scope, authored = row
        enter, leave, owners = book.page(SOURCE_TERMINAL_RETURN).latest(row)
        if enter.row in body or leave.row in body:
            # Only a zero-trip loop is unrolled with a return in its body
            # (``_loop_activity_layout``); none of its copies exist.
            continue
        carry(SOURCE_TERMINAL_RETURN, row, (unrolled, authored),
              (point(enter.row, None), point(leave.row, None), owners),
              authored, point(enter.row, None), point(leave.row, None))
    policy = book.page(SOURCE_ACTIVITY_POLICY).latest((scope,))
    if policy is not None:
        carry(SOURCE_ACTIVITY_POLICY, (scope,), (unrolled,), policy)

    # Every incumbent process binding outside the body keeps its points in
    # the new graph; an authored body node is replaced by its clones.
    binding_page = book.page(SOURCE_ACTIVITY_BINDING)
    for row in tuple(binding_page.scope_rows(scope)):
        first, last = binding_page.latest(row)
        if first.row in body or last.row in body:
            continue
        new_first, new_last = point(first.row, None), point(last.row, None)
        carry(SOURCE_ACTIVITY_BINDING, row, (unrolled, row[1]),
              (new_first, new_last), row[1], new_first, new_last)
    for index, mapping in enumerate(iteration_mappings):
        for source_id, clone_id in mapping.items():
            if (
                int(clone_id) not in graph.G
                or (graph.G.nodes[int(clone_id)].get("attributes") or {}).get(
                    "unrolled_from"
                ) != int(source_id)
            ):
                continue
            source_points, source_binding = binding(graph, int(source_id), book=book)
            if source_points is None:
                continue
            first, last = source_points
            new_first = point(first.row, index if first.row in body else None)
            new_last = point(last.row, index if last.row in body else None)
            clone_cell = node_identity_cell(graph, int(clone_id), book=book)
            book.post(
                SOURCE_ACTIVITY_BINDING, (unrolled, clone_cell),
                (new_first, new_last), stage=LOOP_COMPOSER,
                provenance=Derived(unique((
                    source_binding, clone_cell, new_first, new_last,
                ))),
                mode=Mode.CONCORD,
            )
    book.post(
        SOURCE_ACTIVITY_SCOPE, (read_scope,), unrolled, stage=LOOP_COMPOSER,
        provenance=Derived(unique((scope_cell, occurrence))),
        mode=Mode.REVISE,
    )
    return frozenset(retired_controls)


def _failure_site_loops() -> frozenset[Any]:
    """Source occurrences of the loops that hold a protected failure site."""

    from .concordance_declarations import SOURCE_FAILURE_SITE
    from .identity_concordance import current_identity_book

    page = current_identity_book().pages.get(SOURCE_FAILURE_SITE.name)
    if page is None:
        return frozenset()
    return frozenset(
        loop for row in page.rows() for loop in page.latest(row)[2]
    )


def _loop_occurrence(graph: Any, loop_id: int) -> Any:
    """The source occurrence cell of one loop node, or None."""

    from .concordance_declarations import SOURCE_SPAN
    from .identity_concordance import current_identity_book
    from ..transmogrifier.graph.graph_express2 import source_span_row

    if int(loop_id) not in graph.G:
        return None
    expression = graph.G.nodes[int(loop_id)].get("expr_obj")
    if not isinstance(expression, ast.AST):
        return None
    row = source_span_row(None, expression)
    return (None if row is None
            else current_identity_book().latest_ref(SOURCE_SPAN, row))


def local_object_a_call_receives(graph_obj: Any, object_id: int) -> bool:
    """Whether ``object_id`` was built or returned by a call in this function
    (or is held by such an object) and another call takes it: its fields then
    live in shared storage.

    Program: ``p = make(a); p.acc.total = p.acc.total + b; add(p.acc, 1);
    return p.acc.total``.  Wrong record: ``p.acc`` is a field read, not a
    call, so its write got no Store and ``add`` saw the factory's value (a=-3,
    b=-3 gave -203, Python -503).

    So do the fields of one a call returned and a loop writes (``p = make(a);
    for i in range(3): p.x = p.x + b; return p.x``): they are read back from
    its slots (``fields_read_from_slots``), and the write was deleted.
    """

    if int(object_id) not in graph_obj or not (
        isinstance(
            graph_obj.nodes[int(object_id)].get("expr_obj"), ast.Call,
        )
        or (graph_obj.nodes[int(object_id)].get("attributes") or {}).get(
            "held_object_class"
        ) is not None
    ):
        return False
    if (graph_obj.nodes[int(object_id)].get("attributes") or {}).get(
        "fields_read_from_slots"
    ):
        return True
    return any(
        int(node_id) != int(object_id)
        and str(data.get("type") or data.get("op") or "").casefold() == "call"
        and any(
            int(parent) == int(object_id)
            for parent, _role in data.get("parents") or ()
        )
        for node_id, data in graph_obj.nodes(data=True)
    )


def _stores_into_shared_object(graph_obj: Any, node_id: int) -> bool:
    """Whether ``node_id`` is a field write other code can observe: its object
    is a formal, or a local one a call receives."""

    data = graph_obj.nodes[int(node_id)] if int(node_id) in graph_obj else {}
    if (
        data.get("type") != "SetAttr"
        or (data.get("attributes") or {}).get("attribute_slot") is None
    ):
        return False
    return any(
        str(role) == "object" and int(parent) in graph_obj and (
            graph_obj.nodes[int(parent)].get("type") == "Input"
            or local_object_a_call_receives(graph_obj, int(parent))
        )
        for parent, role in data.get("parents") or ()
    )


def evaporate_unrolled_loops(
    graph: Any,
    plans: Iterable[LoopPlan],
) -> tuple[LoopPlan, ...]:
    """Rewrite planner-selected finite loops into straight-line value SSA.

    This runs only after graph value IDs are canonical.  It does not emit a
    control block and it does not preserve source container syntax.  Each
    iteration receives its own induction constants and numerical body values;
    carried values are threaded directly between those copies.  Collection
    effects and comprehension outputs become inputs of their existing,
    distinct materialization producer.
    """

    if not graph.G.graph.get("canonical_value_ids"):
        raise ValueError("loop evaporation requires canonical value IDs")

    plans = tuple(plans)
    plans_by_expression = {
        id(graph.G.nodes[int(plan.loop.node_id)].get("expr_obj")): plan
        for plan in plans
        if int(plan.loop.node_id) in graph.G
    }
    nested_groups: dict[int, tuple[LoopPlan, ...]] = {}
    for _node_id, data in graph.G.nodes(data=True):
        expression = data.get("expr_obj")
        if not isinstance(expression, ast.GeneratorExp):
            continue
        group = tuple(
            plans_by_expression[id(generator)]
            for generator in expression.generators
            if id(generator) in plans_by_expression
        )
        if len(group) < 2:
            continue
        for member in group:
            nested_groups[int(member.loop.node_id)] = group
    evaporated: list[LoopPlan] = []
    # carried ``updated`` (the body's last binding of a name) -> the value the
    # unrolled copies leave the name holding after the loop.
    carried_finals: dict[int, int] = {}
    deployment_regions = list(
        graph.G.graph.get("control_deployment_regions", ())
    )
    next_deployment_region_id = max(
        (
            int(region.region_id)
            for region in deployment_regions
        ),
        default=-1,
    ) + 1
    handled_loop_ids: set[int] = set()
    effect_live_call_clones: set[int] = set()
    cloned_call_members: dict[int, list[int]] = {}
    #: True while the loop being evaporated has its activity graph unrolled.
    clone_activity_owned = [False]
    #: The deep-copy memo of the iteration being cloned (see ``add_clone``).
    iteration_memo: list[dict] = [{}]
    failure_site_loops = _failure_site_loops()

    def add_clone(source_id: int, parents: tuple[tuple[int, str], ...]) -> int:
        clone_id = next_process_value_id(graph)
        # One deep-copy memo per iteration: a copied node's ``expr_obj`` is
        # the very object inside its copied parent's AST, as in the authored
        # graph, so AST identity stays exact within an iteration and distinct
        # across iterations (corpus c156: a chained comparison's inner ``and``
        # copies were otherwise related to every iteration's outer ``and``).
        cloned = copy.deepcopy(dict(graph.G.nodes[int(source_id)]), iteration_memo[0])
        cloned["parents"] = []
        cloned["children"] = []
        cloned["value_id"] = clone_id
        attributes = dict(cloned.get("attributes") or {})
        attributes["unrolled_from"] = int(source_id)
        cloned["attributes"] = attributes
        graph.G.add_node(clone_id, **cloned)
        # The clone's ``canonical_value`` row is NOVEL from the cell of the
        # body node it copies, so its operand edges (below) find a sourced
        # row instead of an Unsourced one synthesized by the reducer.
        clone_cell = _post_planner_node_row(
            graph, clone_id, "loop_body_clone", int(source_id),
        )
        if clone_cell is not None:
            # Program: the repository compressor unrolls the fixed 4-gram
            # loop in ``lz_encode``.  Its cloned Add is eligible deployment
            # work, but a Novel canonical row does not give the activity
            # reader an edge back to the authored body operation.  Publish
            # the clone's control owner from the authored node's exact
            # activity binding at the transformation that creates it.
            from .concordance_declarations import (
                LOOP_COMPOSER, SOURCE_ACTIVITY_BINDING,
            )
            from .control_activity import activity_scope, binding
            from .identity_concordance import (
                Derived, Mode, current_identity_book,
            )
            from ..common.tensors.topological_reducer import node_identity_cell

            activity_book = current_identity_book()
            # _varints' unrolled to_dtype("int64") cloned the Constant as
            # value 75 without its literal cell. The metadata reader then
            # had only graph attributes and an opaque Novel clone identity.
            # A clone keeps its exact authored literal fact in its own scope,
            # derived from that fact and both identities at this writer.
            from .concordance_declarations import SOURCE_LITERAL_VALUE
            from .concorded_literals import literal, MISSING as LITERAL_MISSING

            literal_scope = tuple(graph.G.graph["lexical_read_scope"])
            if str(cloned.get("type") or "").casefold() in {"constant", "const"}:
                literal_value, literal_cells = literal(graph, int(source_id))
                if literal_value is not LITERAL_MISSING:
                    activity_book.post(
                        SOURCE_LITERAL_VALUE, (literal_scope, int(clone_id)),
                        literal_value, stage=LOOP_COMPOSER,
                        provenance=Derived((*literal_cells, clone_cell,
                            node_identity_cell(graph, int(source_id)))),
                        mode=Mode.CONCORD,
                    )
            # Program: corpus c239 ``v = maybe(row + i, flag - i); if v is not
            # None: s += v`` in a range loop.  Wrong record: an iteration's
            # copy of the ``None`` had no class row (the authored one is
            # NoneType), so the planner refused it as an unclassed host
            # scalar.  Rule: a copy's value class is its source's, DERIVED
            # from the source's class cell and the copy's identity.
            from .concordance_declarations import SOURCE_VALUE_CLASS
            from ..common.tensors.topological_reducer import (
                _concord_source_value_class, _resolved_source_value_class,
                _source_numeric_scope,
            )

            class_identity, class_limbs = _resolved_source_value_class(
                graph, int(source_id),
            )
            if class_identity is not None:
                class_scope = _source_numeric_scope(graph)
                class_cell = activity_book.latest_ref(
                    SOURCE_VALUE_CLASS, (class_scope, int(source_id)),
                )
                _concord_source_value_class(
                    class_scope, int(clone_id), str(class_identity),
                    precision_limbs=int(class_limbs),
                    source="loop body clone",
                    provenance=Derived(tuple(
                        cell for cell in (class_cell, clone_cell)
                        if cell is not None
                    )),
                )
            # Program: ``def peek(r: vec2) -> 'float32'`` called as
            # ``t = t + r.x + peek(r)`` in a ``range(3)`` loop that builds
            # ``r = vec2(t, 2.0)`` each iteration (Studio ``trace_bounce``
            # passes its per-bounce records to helpers the same way).  Wrong
            # record: the authored call's result shape (the callee's return,
            # posted by the callsite edge as ``call_result``) is on the book
            # before unrolling, but an iteration's copy of the call had no
            # shape row; a record actual gives the call no value class to
            # copy either, so the region refused the copy ("region value 17
            # has no settled dtype").  Rule: a copy of a call is the same
            # call of the same callee; its result shape is its source's,
            # transformed from the source's state cell to the copy.
            if str(cloned.get("op") or cloned.get("type") or "").casefold() == "call":
                from .identity_concordance import (
                    concordant_shape_transformation_state,
                    record_shape_transformation, shape_scope_of,
                )

                shape_scope = shape_scope_of(graph)
                source_value = int(
                    graph.G.nodes[int(source_id)].get("value_id", source_id)
                )
                result_state = concordant_shape_transformation_state(
                    shape_scope, source_value,
                )
                if result_state is not None:
                    record_shape_transformation(
                        shape_scope, source_value, shape_scope, int(clone_id),
                        stage="loop_body_clone",
                        operation="loop_body_clone",
                        source_state=result_state,
                        target_state=result_state,
                        source_cells=(clone_cell,),
                    )
            points, activity_cell = binding(
                graph, int(source_id), book=activity_book,
            )
            # A loop whose activity graph is unrolled binds each clone to its
            # own iteration's points (``_unroll_loop_activity``); binding it
            # here to the authored body points would leave a record that
            # still says every iteration is the one source occurrence.
            if points is not None and not clone_activity_owned[0]:
                scope = activity_scope(graph, book=activity_book)
                source_cell = node_identity_cell(
                    graph, int(source_id), book=activity_book,
                )
                activity_book.post(
                    SOURCE_ACTIVITY_BINDING, (scope, clone_cell), points,
                    stage=LOOP_COMPOSER,
                    provenance=Derived((
                        source_cell, clone_cell, activity_cell, *points,
                    )),
                    mode=Mode.CONCORD,
                )
        from ..common.tensors.topological_reducer import _set_operands

        _set_operands(graph, clone_id, list(parents), cause=_LOOP_BODY_CLONE)
        return clone_id

    def add_constant(value: object, loop_id: int, *, sources=()) -> int:
        constant_id = next_process_value_id(graph)
        expression = ast.Constant(value=value)
        graph.G.add_node(
            constant_id,
            type="Constant",
            label=repr(value),
            op="const",
            expr_obj=expression,
            constant=value,
            value_id=constant_id,
            parents=[],
            children=[],
            attributes={
                "value": value,
                **({} if sources else {"unrolled_induction_of": int(loop_id)}),
            },
        )
        # The constant is a planner-made node: its ``canonical_value`` row
        # is NOVEL from the loop construct it unrolls (plan 80, A2.6), so
        # ``node_identity_cell`` finds a sourced row instead of minting an
        # Unsourced one.
        constant_cell = _post_planner_node_row(
            graph, constant_id, "loop_composer_constant", int(loop_id),
        )
        if constant_cell is not None:
            from .concordance_declarations import SOURCE_LITERAL_VALUE, LOOP_COMPOSER
            from .identity_concordance import Derived, Mode, current_identity_book
            from ..common.tensors.topological_reducer import node_identity_cell

            current_identity_book().post(
                SOURCE_LITERAL_VALUE,
                (tuple(graph.G.graph["lexical_read_scope"]), constant_id),
                value, stage=LOOP_COMPOSER,
                provenance=Derived((constant_cell, node_identity_cell(graph, loop_id), *sources)),
                mode=Mode.CONCORD,
            )
        return constant_id

    def post_cloned_layout(source_id: int, mapping: dict[int, int]) -> None:
        from ..common.tensors.topological_reducer import node_identity_cell
        from .concordance_declarations import (
            LOOP_COMPOSER,
            SOURCE_AGGREGATE_LAYOUT,
            SourceAggregateLayout,
            SourceAggregateMember,
        )
        from .identity_concordance import (
            Derived, Mode, current_identity_book,
        )

        scope = graph.G.graph.get("source_aggregate_layout_scope")
        clone_id = mapping.get(int(source_id))
        if scope is None or clone_id is None:
            return
        book = current_identity_book()
        row = (scope, int(source_id))
        layout = book.page(SOURCE_AGGREGATE_LAYOUT).latest(row)
        if not isinstance(layout, SourceAggregateLayout):
            return
        source_cell = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, row)
        # Program: corpus c274 unrolled (``w = {i, n}`` else ``w = {7, 8}``
        # in a range loop).  Wrong record: a conditional layout (a merge of
        # two arm displays) was not cloned, so each iteration's copy of the
        # merge kept its source's ``source_aggregate_layout_row`` and read the
        # authored body's members; its set keys had no class.  Rule: the
        # copy's conditional layout is the source's with its control cell and
        # arm layouts carried through this iteration's mapping, as members are.
        conditional_cell = layout.conditional_cell
        arm_layout_cells = tuple(layout.arm_layout_cells)
        if conditional_cell is not None or arm_layout_cells:
            def carried_identity(cell):
                if (
                    cell is None or not isinstance(cell.row, tuple)
                    or len(cell.row) != 2 or not isinstance(cell.row[1], int)
                ):
                    return cell
                copied = mapping.get(int(cell.row[1]))
                if copied is None or int(copied) not in graph.G:
                    return cell
                return node_identity_cell(graph, int(copied))

            def carried_arm(cell):
                if cell is None or not isinstance(cell.row, tuple) or len(cell.row) != 2:
                    return cell
                copied = mapping.get(int(cell.row[1]))
                if copied is None:
                    return cell
                carried = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, (scope, int(copied)))
                return cell if carried is None else carried

            conditional_cell = carried_identity(conditional_cell)
            arm_layout_cells = tuple(carried_arm(cell) for cell in arm_layout_cells)
        members = []
        for member in layout.members:
            value_id = int(mapping.get(int(member.value_id), member.value_id))
            if value_id not in graph.G:
                return
            members.append(SourceAggregateMember(
                value_id,
                (
                    member.value_cell if value_id == int(member.value_id)
                    else node_identity_cell(graph, value_id)
                ),
                tuple(dict.fromkeys((
                    source_cell, member.value_cell, *member.source_cells,
                ))),
            ))
        target_row = (scope, int(clone_id))
        book.post(
            SOURCE_AGGREGATE_LAYOUT, target_row,
            SourceAggregateLayout(
                str(layout.aggregate_kind), tuple(members),
                conditional_cell=conditional_cell,
                arm_layout_cells=arm_layout_cells,
            ),
            stage=LOOP_COMPOSER,
            provenance=Derived(tuple(dict.fromkeys(cell for cell in (
                source_cell, node_identity_cell(graph, int(clone_id)),
                *(member.value_cell for member in members),
                conditional_cell, *arm_layout_cells,
            ) if cell is not None))),
            mode=Mode.CONCORD,
        )
        attributes = dict(graph.G.nodes[int(clone_id)].get("attributes") or {})
        attributes["source_aggregate_layout_row"] = target_row
        graph.G.nodes[int(clone_id)]["attributes"] = attributes

    for plan in plans:
        loop_id = int(plan.loop.node_id)
        if loop_id in handled_loop_ids:
            continue
        # Program: ``for boundary in tuple(sorted({... for v in ()})): if
        # boundary > t: dt = minimum(dt, ...); break`` (dt_controller's
        # ``run_superstep`` with no event boundaries).  Wrong record: the
        # planner proved zero trips (``CONSTANT``), but the body's ``if`` and
        # ``break`` blocked evaporation and the override kept the loop
        # iterative; its never-bound target ``boundary`` then had no dtype
        # and lowering refused.  Rule: a loop that provably runs zero times
        # (and has no ``else`` arm) has no body to protect; it evaporates,
        # and every carried name leaves it holding its entry value.
        never_iterates = loops_never_iterate(graph, (plan,))
        # Program: ``d = {1: 5, 2: 6}; for i in range(1): d[3] = n + i;
        # del d[2]`` then ``len(d)`` (corpus c711).  Wrong record: unrolling
        # copies the body's values and collection effects, and a keyed
        # ``del`` is neither (it produces no value and is no state effect),
        # so the pruning below deleted it and the key stayed (3 for 2).
        # Rule: a loop whose body holds a keyed delete is not unrolled; the
        # retained loop runs the delete where the body states it.
        # The same holds for a dict ``pop`` statement, a keyed delete.
        from .resident_sequence_materialization import (
            _discarded_dict_pop,
            _loop_carried_storage_aliases,
        )

        storage_aliases = _loop_carried_storage_aliases(graph.G)
        if not never_iterates and any(
            int(node_id) in graph.G
            and (
                graph.G.nodes[int(node_id)].get("type") == "DelItem"
                or _discarded_dict_pop(
                    graph.G, int(node_id), storage_aliases,
                ) is not None
            )
            for node_id in plan.loop.body_nodes
        ):
            continue
        # Program: ``def bump(xs: list[int], n: int) -> None: for i in
        # range(4): xs[i % 2] += n`` called as ``bump(xs, n)`` (corpus c375).
        # Wrong record: an in-place store into a list the loop does not
        # rebind (a formal, or any list whose store is no carried binding's
        # update) is neither a carried value nor a state effect, so nothing
        # seeded the store for cloning; the ancestry pruning then deleted the
        # whole body, ``bump`` lowered to a bare ``Ret`` and the caller's
        # call was dropped (1011 for -4995).  Rule: a loop whose body holds
        # an indexed store that no carried binding owns is not unrolled; the
        # retained loop runs the store where the body states it.
        carried_store_updates = {
            int(updated)
            for _name, _initial, updated in plan.loop.carried_bindings
        }
        if any(
            int(node_id) in graph.G
            and graph.G.nodes[int(node_id)].get("type") == "IndexedStore"
            and int(node_id) not in carried_store_updates
            for node_id in plan.loop.body_nodes
        ):
            continue
        group = nested_groups.get(loop_id)
        if group is not None and plan is not group[0]:
            continue
        selected_plans = group or (plan,)
        never_iterates = loops_never_iterate(graph, selected_plans)
        # Program: ``def bump(xs: list[int], n: int) -> None: for i in
        # range(4): xs[i % 2] += n`` called as ``bump(xs, n)`` (corpus c375).
        # Wrong record: an in-place store into a list the loop does not
        # rebind (a formal, or any list whose store is no carried binding's
        # update) is neither a carried value nor a state effect, so nothing
        # seeded the store for cloning; the ancestry pruning then deleted the
        # whole body, ``bump`` lowered to a bare ``Ret`` and the caller's
        # call was dropped (1011 for -4995).  Rule: a loop whose body holds
        # an indexed store that no carried binding owns is not unrolled; the
        # retained loop runs the store where the body states it.  Every
        # member of a nested group is checked against its own carried
        # bindings, since the group unrolls jointly from its first member.
        if not never_iterates and any(
            int(node_id) in graph.G
            and graph.G.nodes[int(node_id)].get("type") == "IndexedStore"
            and int(node_id) not in {
                int(updated)
                for _name, _initial, updated in member.loop.carried_bindings
            }
            for member in selected_plans
            for node_id in member.loop.body_nodes
        ):
            continue
        # Program: ``def rep(acc, by): for i in range(3): acc.total =
        # acc.total * 2 + by`` (and the same loop on a local ``p = Acc(a)``
        # followed by ``peek(p)``).  Wrong record: the write has no consumer,
        # so its copies were never seeded and the object kept its old field
        # (a=b=-3 gave -303 for -4545).  Rule: as for the indexed store
        # above, the retained loop runs a store into shared object storage
        # where the body states it.
        if not never_iterates and any(
            _stores_into_shared_object(graph.G, int(node_id))
            for member in selected_plans
            for node_id in member.loop.body_nodes
        ):
            continue
        loop = selected_plans[0].loop
        # Guarded terminal edges still need their iterative owner. Authored
        # calls do not: ``add_clone`` gives every unrolled occurrence a fresh
        # ProcessGraph value/callsite id while retaining its exact callee and
        # argument edges, so ordinary post-unroll callsite specialization can
        # publish each occurrence independently.
        # Source returns are terminal edges too: evaporating their loop
        # erases every authored exit it owns (``for ...: if c: return m``).
        # Program: ``for x in range(6): if x * 2 > n: total += x`` (scratch
        # c86; also with an else arm, c88).  Wrong record: evaporation
        # emits no control block, but the body's authored ``if`` is a
        # control-owned merge -- its per-iteration Phi clones all kept
        # ``source_conditional_id`` of the ONE source If, so the planner
        # built a single conditional from iteration 0's predicate and
        # iteration 5's arm, and every other iteration's total became an
        # unaccounted formal (the C lane returned 0 for 15).  Rule: a loop
        # whose body holds an authored ``if`` statement keeps its iterative
        # control; a conditional EXPRESSION (``a if c else b``) is a value
        # select and still evaporates.
        blocked_by_control = any(
            loop_requires_iterative_control(graph, member)
            for member in selected_plans
        )
        blocked_by_call = any(
            any((graph.G.nodes[node_id].get("attributes") or {}).get(key)
                is not None for key in ("callee_ref", "method_ref", "constructor_ref"))
            for member in selected_plans
            for node_id in member.loop.body_nodes if node_id in graph.G
        )
        blocked_by_constructor = any(
            (graph.G.nodes[node_id].get("attributes") or {}).get(
                "constructor_ref"
            ) is not None
            for member in selected_plans
            for node_id in member.loop.body_nodes if node_id in graph.G
        )
        if os.environ.get("TURING_DEBUG_LOOP_EVAPORATION"):
            print(
                f"DEBUG-LOOP-EVAPORATION loop={loop_id} "
                f"body_nodes={len(loop.body_nodes)} "
                f"control_sites={blocked_by_control} calls={blocked_by_call} "
                f"strategy={getattr(plan.strategy, 'name', plan.strategy)!r} "
                f"iterator_kind={loop.iterator_kind!r} "
                f"start={loop.start!r} stop={loop.stop!r} step={loop.step!r} "
                f"iterable_constant={type(loop.iterable_constant).__name__}",
                file=sys.stderr, flush=True,
            )
        if not never_iterates and (
            blocked_by_control or blocked_by_constructor
        ):
            continue
        # Program: ``try: for i in range(4): total = total + 12 // (i - n)``.
        # Wrong record: evaporation copied the body into one straight-line
        # region, so the failing division had no place to branch from and
        # the later iterations ran on (179 for Python's 150).  Rule: a loop
        # that holds a failure site (``source_failure_site``, posted by the
        # reducer) keeps its iterative control; the site's exit leaves it.
        if not never_iterates and any(
            _loop_occurrence(graph, member.loop.node_id) in failure_site_loops
            for member in selected_plans
        ):
            continue
        # Collection mutations are resident memory effects, not values that can
        # be replaced by cloning the loop body's numerical producer cone. The
        # evaporator expands indexed publications and comprehension
        # materializers explicitly below; until it likewise emits one
        # append/add/extend call per iteration, deleting the source loop would
        # delete the mutation. Preserve iterative control so ordinary
        # sequence-SSA lowering owns the complete effect.
        if not never_iterates and any(
            effect.mode in {
                LoopStateEffectMode.SEQUENCE_MUTATION,
                LoopStateEffectMode.MAPPING_MUTATION,
            }
            and local_append_publication(graph, member.loop, effect) is None
            for member in selected_plans
            for effect in member.loop.state_effects
        ):
            continue
        iteration_assignments: tuple[dict[int, object], ...] | None = None
        member_leaves: tuple[int, ...] | None = None
        if group is not None:
            generator_expression = next(
                data.get("expr_obj")
                for _node_id, data in graph.G.nodes(data=True)
                if isinstance(data.get("expr_obj"), ast.GeneratorExp)
                and tuple(
                    id(generator)
                    for generator in data["expr_obj"].generators
                )
                == tuple(
                    id(graph.G.nodes[int(member.loop.node_id)]["expr_obj"])
                    for member in group
                )
            )
            # A Python default describes how a missing call argument is
            # supplied; it does not freeze that parameter for every call.
            # Only an explicit planner specialization may make a parameter-
            # dependent iterable source-static and therefore evaporatable.
            specializations = dict(
                graph.G.graph.get("planner_specializations") or {}
            )
            assignments: list[dict[int, object]] = []

            def expand_generator(
                index: int,
                environment: dict[str, object],
                bound: dict[int, object],
            ) -> bool:
                if index == len(group):
                    assignments.append(dict(bound))
                    return True
                member = group[index]
                generator = generator_expression.generators[index]
                items = _static_iterable_expression(
                    generator.iter,
                    {**specializations, **environment},
                )
                if items is None:
                    return False
                target_bindings = member.loop.target_bindings
                for item in items:
                    destructured = dict(
                        _destructure_loop_target(generator.target, item)
                    )
                    if any(
                        str(name) not in destructured
                        for name, _target_id in target_bindings
                    ):
                        return False
                    nested_environment = dict(environment)
                    nested_bound = dict(bound)
                    for name, target_id in target_bindings:
                        value = destructured[str(name)]
                        nested_environment[str(name)] = value
                        nested_bound[int(target_id)] = value
                    try:
                        accepted = all(
                            _static_predicate_expression(
                                condition,
                                {**specializations, **nested_environment},
                            )
                            for condition in generator.ifs
                        )
                    except ValueError:
                        return False
                    if accepted and not expand_generator(
                        index + 1,
                        nested_environment,
                        nested_bound,
                    ):
                        return False
                return True

            if not expand_generator(0, {}, {}):
                continue
            iteration_assignments = tuple(assignments)
            iteration_values = tuple(range(len(iteration_assignments)))
        elif plan.strategy not in {
            LoopStrategy.UNROLL,
            LoopStrategy.CONSTANT,
        }:
            continue
        elif loop.iterator_kind == "arithmetic_sequence":
            if None in (loop.start, loop.stop, loop.step):
                continue
            iteration_values = tuple(
                range(int(loop.start), int(loop.stop), int(loop.step))
            )
        elif loop.iterable_constant is not None:
            iteration_values = tuple(loop.iterable_constant)
        else:
            member_leaves = aggregate_member_iterable(
                graph, loop.iterable_node,
                getattr(
                    graph.G.nodes[int(loop.node_id)].get("expr_obj"),
                    "target", None,
                ),
            )
            if member_leaves is None:
                continue
            iteration_values = tuple(range(len(member_leaves)))

        empty_generator_materializers = set()
        if not iteration_values:
            for member in selected_plans:
                member_id = int(member.loop.node_id)
                if member_id not in graph.G or not isinstance(
                    graph.G.nodes[member_id].get("expr_obj"),
                    ast.comprehension,
                ):
                    continue
                for successor in tuple(graph.G.successors(member_id)):
                    if not isinstance(
                        graph.G.nodes[successor].get("expr_obj"),
                        ast.GeneratorExp,
                    ):
                        continue
                    empty_value = add_constant((), member_id)
                    _replace_parent_value(
                        graph,
                        int(successor),
                        (empty_value,),
                    )
                    empty_generator_materializers.add(int(successor))

        target_ids = tuple(dict.fromkeys(
            int(target_id)
            for member in selected_plans
            for _name, target_id in member.loop.target_bindings
        ))
        body_ids = frozenset(
            int(value_id)
            for member in selected_plans
            for value_id in member.loop.body_nodes
        )
        required_outputs = {
            int(updated)
            for member in selected_plans
            for _name, _initial, updated in member.loop.carried_bindings
        }
        required_outputs.update(
            int(value_id)
            for member in selected_plans
            for effect in member.loop.state_effects
            for value_id in effect.argument_value_ids
        )
        required_outputs.update(
            int(output.value_id)
            for member in selected_plans
            for output in member.loop.iteration_outputs
        )
        # A linked call can be value-dead while remaining effect-live: the
        # callee owns its receiver mutation, so loop-state classification
        # correctly does not duplicate that mutation as an opaque effect.
        # Seed the exact authored call occurrence itself.  Its existing
        # operand edges then pull the receiver and arguments into ``needed``;
        # ``add_clone`` preserves the exact callee address on every unrolled
        # occurrence.  Without this seed the evaporator deleted calls such as
        # ``self.field.step(dt)`` because no local value consumed their result.
        linked_call_occurrences = {
            int(node_id)
            for member in selected_plans
            for node_id in member.loop.body_nodes
            if node_id in graph.G
            and isinstance(graph.G.nodes[node_id].get("expr_obj"), ast.Call)
            and any(
                (graph.G.nodes[node_id].get("attributes") or {}).get(key)
                is not None
                for key in ("callee_ref", "method_ref", "constructor_ref")
            )
        }
        required_outputs.update(linked_call_occurrences)
        carried_bindings = tuple(dict.fromkeys(
            binding
            for member in selected_plans
            for binding in member.loop.carried_bindings
        ))
        # Program: corpus c670 ``d = {1: n, 2: 5}; for i in range(3): if i
        # == n: d[2] = i`` then ``d[2] * 10 + d[1]`` (and the YoungMan's
        # ``maps[map_name] = loaded_map`` under ``if loaded_map is not None``).
        # Wrong record: the merge of ``d`` after the body's ``if`` (Phi 15:
        # test, body = the keyed store, orelse = the dict's birth) is no loop
        # body node and no carried binding -- an in-place store rebinds no
        # name -- so evaporation cloned the store per iteration, left Phi 15
        # with its test's loop operand gone, and the reads after the loop read
        # it ("process node 7 lacks an ingested evaluation point").  Rule: a
        # merge owned by a body ``If`` is body work, and one whose arms reach
        # exactly one value from outside the body (through other such merges)
        # is that binding's carried version: in Python the ``d`` an iteration
        # starts with is the one the previous iteration ended with.  Its
        # carried binding is posted like a discovered one.
        body_conditionals = {
            int(node_id) for node_id in body_ids
            if int(node_id) in graph.G
            and isinstance(graph.G.nodes[int(node_id)].get("expr_obj"), ast.If)
        }
        conditional_merges = {
            int(node_id) for node_id, data in graph.G.nodes(data=True)
            if int(node_id) not in body_ids
            and (data.get("attributes") or {}).get("source_conditional_id")
            is not None
            and int((data.get("attributes") or {})["source_conditional_id"])
            in body_conditionals
        }
        if conditional_merges:
            carried_updates = {int(updated) for _n, _i, updated in carried_bindings}

            def outside_arms(merge_id: int, seen: frozenset = frozenset()) -> set:
                found: set = set()
                for parent, role in graph.G.nodes[merge_id].get("parents") or ():
                    if str(role) not in {"body", "orelse"}:
                        continue
                    parent = int(parent)
                    if parent in conditional_merges and parent not in seen:
                        found |= outside_arms(parent, seen | {merge_id})
                    elif parent not in body_ids and parent not in conditional_merges:
                        found.add(parent)
                return found

            consumed_by_merge = {
                int(parent)
                for merge_id in conditional_merges
                for parent, role in graph.G.nodes[merge_id].get("parents") or ()
                if str(role) in {"body", "orelse"}
                and int(parent) in conditional_merges
            }
            added: list[tuple[str, int, int]] = []
            for merge_id in sorted(conditional_merges - consumed_by_merge):
                name = (graph.G.nodes[merge_id].get("attributes") or {}).get(
                    "binding_name"
                )
                outside = outside_arms(merge_id)
                if name is None or merge_id in carried_updates or len(outside) != 1:
                    continue
                initial = next(iter(outside))
                if any(int(other_initial) == initial
                       for _n, other_initial, _u in carried_bindings):
                    continue
                _post_loop_carried_binding(
                    graph, int(loop.node_id), merge_id, initial, (str(name),),
                )
                added.append((str(name), initial, merge_id))
            body_ids = frozenset((*body_ids, *conditional_merges))
            carried_bindings = (*carried_bindings, *added)
            required_outputs.update(merge_id for _n, _i, merge_id in added)
        state_effects = tuple(dict.fromkeys(
            effect
            for member in selected_plans
            for effect in member.loop.state_effects
        ))
        iteration_outputs = tuple(dict.fromkeys(
            output
            for member in selected_plans
            for output in member.loop.iteration_outputs
        ))
        iteration_dependent = {
            int(node_id)
            for target_id in target_ids
            for node_id in nx.descendants(graph.G, target_id)
        }
        iteration_dependent.discard(int(loop.node_id))
        # Program: corpus c271 ``for i in range(3): if i == n % 3: t = [i, n]
        # else: t = [7, 8]``.  Wrong record: the structural fold left the
        # constant display ``[7, 8]`` with no element edges -- its members
        # are named by its SOURCE_AGGREGATE_LAYOUT record alone -- so this
        # walk over graph edges never needed (or cloned) the constants, they
        # were removed with the body, and each iteration's copy of the
        # display named deleted members ("List 53 lacks one exact element
        # producer").  Rule: a layout record's members are its display's
        # operands; the walk reads them as it reads edges.
        from .concordance_declarations import (
            SOURCE_AGGREGATE_LAYOUT as _LAYOUT, SourceAggregateLayout as _Layout,
        )
        from .identity_concordance import current_identity_book as _layout_book

        layout_scope = graph.G.graph.get("source_aggregate_layout_scope")
        layout_page = _layout_book().page(_LAYOUT)

        def layout_operands(value_id):
            if layout_scope is None:
                return ()
            layout = layout_page.latest((layout_scope, int(value_id)))
            if not isinstance(layout, _Layout):
                return ()
            return tuple(int(member.value_id) for member in layout.members)

        from .concordance_declarations import CALLSITE_RETURN_MEMBER, LOOP_COMPOSER
        from .identity_concordance import Derived, Mode
        from ..common.tensors.topological_reducer import node_identity_cell

        book = _layout_book()
        call_scope = graph.G.graph.get("lexical_read_scope")
        member_page = book.page(CALLSITE_RETURN_MEMBER)
        call_members = {}
        needed = set(required_outputs)
        pending = list(required_outputs)
        while pending:
            value_id = pending.pop()
            if value_id not in graph.G:
                continue
            # pair(x, modulus) in a finite comprehension owns its exact
            # result projections. They are successors in the operand graph,
            # so an ancestry-only copy left both iterations naming the
            # authored projections. The call-member row owns the slot.
            data = graph.G.nodes[value_id]
            if call_scope is not None and data.get("type") == "Call":
                leaves = (data.get("attributes") or {}).get("aggregate_leaf_value_ids") or ()
                for index, leaf in enumerate(leaves):
                    row = (call_scope, int(value_id), index, int(leaf))
                    cell = book.latest_ref(CALLSITE_RETURN_MEMBER, row)
                    if cell is None or int(leaf) not in graph.G:
                        continue
                    call_members.setdefault(value_id, []).append((index, int(leaf), cell))
                    if int(leaf) not in needed:
                        needed.add(int(leaf))
                        pending.append(int(leaf))
            for parent in (
                *(int(parent) for parent, _role in data.get("parents") or ()),
                *layout_operands(value_id),
            ):
                parent = int(parent)
                if (
                    parent in body_ids or parent in iteration_dependent
                ) and parent not in needed:
                    needed.add(parent)
                    pending.append(parent)
        body_order = tuple(
            value_id
            for value_id in nx.topological_sort(graph.G)
            if (
                int(value_id) in needed
                and int(value_id) not in target_ids
            )
        )

        carried_values = {
            int(initial): int(initial)
            for _name, initial, _updated in carried_bindings
        }
        # Program: ``b = n + 5; c = b; for i in range(3): c = c * 2 + b``.
        # Wrong record: every body read of the shared seed (``b``'s value)
        # was threaded as ``c``'s carried value, so each copy computed
        # ``c * 3`` (54 for 30).  Rule: a body operand the book attributes to
        # a binding the loop does not carry under that seed reads the
        # pre-loop value, as the retained-loop builder resolves it.
        from ..common.tensors.topological_reducer import (
            _operand_positions, lexical_read_binding,
        )

        carried_names_by_initial: dict[int, set[str]] = {}
        for name, initial, _updated in carried_bindings:
            carried_names_by_initial.setdefault(int(initial), set()).add(
                str(name)
            )
        retained_reads: dict[tuple[int, Any, int], tuple[int, ...]] = {}
        for source_id in body_order:
            for role, ordinal, parent in _operand_positions(
                graph.G.nodes[source_id].get("parents") or ()
            ):
                names = carried_names_by_initial.get(int(parent))
                if not names:
                    continue
                read = lexical_read_binding(
                    graph.G, int(source_id), role, ordinal,
                )
                if read is not None and str(read) not in names:
                    retained_reads[(int(source_id), role, ordinal)] = (
                        int(parent),
                    )
        publications: dict[int, list[int]] = {
            int(
                effect.state_input_id
                if effect.loop_result_id is None
                else effect.loop_result_id
            ): []
            for effect in state_effects
            if effect.mode is LoopStateEffectMode.INDEXED_PUBLICATION
        }
        local_appends: dict[int, tuple[Any, list[int], str]] = {}
        for effect in state_effects:
            published = local_append_publication(graph, loop, effect)
            if published is not None:
                owner, reads, initial, causes = published
                local_appends[int(effect.effect_node_id)] = (
                    (owner, reads),
                    [add_constant(item, loop.node_id, sources=causes) for item in initial],
                    effect.operator,
                )
        materializations: dict[int, list[int]] = {
            int(output.materializer_node_id): []
            for output in iteration_outputs
        }
        last_mapping: dict[int, int] = {}
        iteration_lane_nodes: list[tuple[int, ...]] = []

        # A single loop whose ingested activity has the admitted
        # layout gets its own unrolled activity graph; its clones are bound
        # there (``_unroll_loop_activity``), not to the authored body points.
        activity_layout = (
            _loop_activity_layout(
                graph, int(loop.node_id), never_iterates=never_iterates,
            )
            if group is None else None
        )
        clone_activity_owned[0] = activity_layout is not None
        iteration_mappings: list[dict[int, int]] = []
        for iteration_index, iteration in enumerate(iteration_values):
            iteration_memo[0] = {}
            mapping = dict(carried_values)
            if iteration_assignments is not None:
                mapping.update(
                    (
                        target_id,
                        add_constant(value, loop.node_id),
                    )
                    for target_id, value in (
                        iteration_assignments[iteration_index].items()
                    )
                )
            else:
                source_expression = graph.G.nodes[
                    int(loop.node_id)
                ].get("expr_obj")
                if not isinstance(
                    source_expression, (ast.For, ast.comprehension)
                ):
                    raise ValueError(
                        "iterable loop has no destructurable source target: "
                        f"loop={loop.node_id}"
                    )
                if member_leaves is not None:
                    # Iteration k binds the target to member k itself.
                    mapping.update(
                        (int(target_id), int(member_leaves[iteration]))
                        for name, target_id in loop.target_bindings
                    )
                    values_by_name = None
                else:
                    values_by_name = dict(_destructure_loop_target(
                        source_expression.target, iteration
                    ))
                if values_by_name is not None:
                    mapping.update(
                        (
                            int(target_id),
                            add_constant(
                                values_by_name[str(name)], loop.node_id,
                            ),
                        )
                        for name, target_id in loop.target_bindings
                    )
            for source_id in body_order:
                parents = tuple(
                    (
                        int(parent)
                        if int(parent) in retained_reads.get(
                            (int(source_id), role, ordinal), ()
                        )
                        else int(mapping.get(int(parent), int(parent))),
                        str(role),
                    )
                    for role, ordinal, parent in _operand_positions(
                        graph.G.nodes[source_id].get("parents") or ()
                    )
                )
                mapping[source_id] = add_clone(source_id, parents)
                if source_id in linked_call_occurrences:
                    effect_live_call_clones.add(mapping[source_id])
            for call_id, members in call_members.items():
                call_copy = mapping[call_id]
                for index, leaf, source_cell in members:
                    member_copy = mapping[leaf]
                    book.post(
                        CALLSITE_RETURN_MEMBER, (call_scope, call_copy, index, member_copy),
                        member_page.latest(source_cell.row), stage=LOOP_COMPOSER,
                        provenance=Derived((source_cell, node_identity_cell(graph, call_copy),
                                            node_identity_cell(graph, member_copy))),
                        mode=Mode.REVISE,
                    )
                    cloned_call_members.setdefault(call_copy, []).append(member_copy)
            # Program: ``xs = [0, 0]; for i in range(4): xs = [i + n, i]``
            # then ``len(xs)`` (corpus c245; lanes plan C2, C16).  Wrong
            # record: a display cloned into an iteration had no
            # SOURCE_AGGREGATE_LAYOUT row (only its source did), and its
            # deep-copied AST no longer named its cloned members, so the
            # list birth found no exact element producer and refused.
            # Rule: a cloned display's layout is its source's layout with
            # every member carried through this iteration's mapping, as the
            # canonical relabel carries layouts into canonical ids.
            for source_id in body_order:
                post_cloned_layout(int(source_id), mapping)
            # Program: ``for x in range(6): if x * 2 > n: total += x``
            # (corpus c65; scratch c86), and the AbstractTensor YoungMan's
            # ``for map_name in map_names: loaded_map = self._load_map(...);
            # if loaded_map is not None: maps[map_name] = loaded_map``.
            # Wrong record: an authored ``If`` node is a sink (no value reads
            # it), so it was never in ``body_order`` and never cloned, and
            # every iteration's cloned merge kept ``source_conditional_id``
            # = the ONE source If: the planner built one conditional from
            # iteration 0's test and iteration 5's arm.  That is why such a
            # loop was refused evaporation.  Rule: a clone's conditional
            # owner is its iteration's clone of that If (its operand edges
            # carried through this iteration's mapping, as any body node's).
            for source_id in body_order:
                clone_attributes = graph.G.nodes[
                    int(mapping[int(source_id)])
                ].get("attributes") or {}
                conditional = clone_attributes.get("source_conditional_id")
                if (
                    conditional is None
                    or int(conditional) not in body_ids
                    or int(conditional) not in graph.G
                ):
                    continue
                if int(conditional) not in mapping:
                    mapping[int(conditional)] = add_clone(
                        int(conditional),
                        tuple(
                            (
                                int(mapping.get(int(parent), int(parent))),
                                str(role),
                            )
                            for role, _ordinal, parent in _operand_positions(
                                graph.G.nodes[int(conditional)].get("parents")
                                or ()
                            )
                        ),
                    )
                clone_attributes["source_conditional_id"] = int(
                    mapping[int(conditional)]
                )
            # Program: corpus c274 unrolled (``w = {i, n}`` / ``w = {7, 8}``
            # in a range loop's ``if``).  Wrong record: a clone deep-copies its
            # source's attributes, so a copied display or merge still named the
            # authored body's leaves (``aggregate_leaf_value_ids`` (17, 18),
            # removed with the body) and its merge's ``initial_value_id``; the
            # planner read no member class and each iteration's set held
            # 'unknown' keys.  Rule: an attribute view naming body values names
            # this iteration's copies, through the same mapping as the edges.
            # Program: corpus c156 ``for x in xs: if x <= n < x + 4 <= 12``
            # unrolled.  Wrong record: every iteration's copy kept its source's
            # authored coordinates, and lexical placement orders by (line,
            # column, node id), so iterations 1 and 2's inner ``and`` were
            # placed inside iteration 0's (a CondBr read a value defined in a
            # later block).  Rule: a copy declares its iteration slot -- (k,
            # trip count, loop first line, loop last line), innermost first --
            # and the position readers map its line into that slot
            # (``fortran_c_shell._unrolled_line``): iterations keep their
            # order inside the loop's span.
            loop_expression = graph.G.nodes[int(loop.node_id)].get("expr_obj")
            slot = (
                (
                    int(iteration_index), len(iteration_values),
                    int(loop_expression.lineno),
                    int(getattr(loop_expression, "end_lineno", None)
                        or loop_expression.lineno),
                )
                if getattr(loop_expression, "lineno", None) is not None
                else None
            )
            for source_id, clone_id in tuple(mapping.items()):
                if (
                    int(clone_id) not in graph.G
                    or (graph.G.nodes[int(clone_id)].get("attributes") or {}).get(
                        "unrolled_from"
                    ) != int(source_id)
                ):
                    continue
                clone_attributes = graph.G.nodes[int(clone_id)].get("attributes") or {}
                if slot is not None:
                    clone_attributes["unrolled_iteration_slots"] = (
                        *tuple(clone_attributes.get("unrolled_iteration_slots") or ()),
                        slot,
                    )
                    # Program: corpus c156 unrolled.  Wrong record: the region
                    # carver fused the three iterations' ``x <= n`` into one
                    # region; a region is placed where its last member
                    # completes, so iteration 0's conditional read a value its
                    # region produced only at iteration 2's slot.  Rule: in a
                    # loop whose body holds an authored If, an iteration is a
                    # control unit -- its copies are partitioned apart
                    # (``_control_partition_keys``).
                    if body_conditionals:
                        clone_attributes["unrolled_control_iteration"] = (
                            *tuple(clone_attributes.get("unrolled_control_iteration") or ()),
                            (int(loop.node_id), int(iteration_index)),
                        )
                leaves = clone_attributes.get("aggregate_leaf_value_ids")
                if isinstance(leaves, (tuple, list)):
                    clone_attributes["aggregate_leaf_value_ids"] = tuple(
                        int(mapping.get(int(leaf), int(leaf))) for leaf in leaves
                    )
                initial = clone_attributes.get("initial_value_id")
                if initial is not None:
                    clone_attributes["initial_value_id"] = int(
                        mapping.get(int(initial), int(initial))
                    )
            iteration_mappings.append(dict(mapping))
            for _name, initial, updated in carried_bindings:
                if int(updated) in mapping:
                    carried_values[int(initial)] = int(mapping[int(updated)])
                elif int(updated) not in graph.G:
                    # Static branch specialization may remove the update Phi
                    # before this finite loop is evaporated.  That is a proven
                    # no-update iteration, so retain the incoming carried
                    # identity instead of manufacturing an ABI input.
                    carried_values[int(initial)] = int(
                        mapping.get(int(initial), int(initial))
                    )
                else:
                    raise ValueError(
                        "unrolled loop omitted a live carried update: "
                        f"loop={loop.node_id}, binding={_name!r}, "
                        f"initial={initial}, updated={updated}"
                    )
            for effect in state_effects:
                if int(effect.effect_node_id) in local_appends:
                    members = local_appends[int(effect.effect_node_id)][1]
                    argument = int(effect.argument_value_ids[-1])
                    member = int(mapping.get(argument, argument))
                    if effect.operator == "insert":
                        # The first operand is the proved iteration value.
                        # Each insertion indexes the list as it stands now.
                        members.insert(iteration, member)
                    else:
                        members.append(member)
                    continue
                if (
                    effect.mode
                    is not LoopStateEffectMode.INDEXED_PUBLICATION
                    or not effect.argument_value_ids
                ):
                    continue
                collection_id = int(
                    effect.state_input_id
                    if effect.loop_result_id is None
                    else effect.loop_result_id
                )
                publications[collection_id].append(
                    int(mapping.get(
                        int(effect.argument_value_ids[0]),
                        int(effect.argument_value_ids[0]),
                    ))
                )
            for output in iteration_outputs:
                materializations[
                    int(output.materializer_node_id)
                ].append(int(mapping[int(output.value_id)]))
            last_mapping = mapping
            iteration_lane_nodes.append(tuple(dict.fromkeys(
                int(value_id)
                for value_id in mapping.values()
                if int(value_id) in graph.G
            )))

        if activity_layout is not None:
            retired_controls = _unroll_loop_activity(
                graph, int(loop.node_id), activity_layout,
                tuple(iteration_mappings),
            )
            # The retained control-record snapshot still named the authored
            # body's If, whose activity the unrolled graph no longer holds
            # ("retained source control 8 lacks activity binding", corpus
            # c65).  Each iteration's If is the control now: snapshot the
            # clones, and the authored body's records leave with their nodes,
            # as an unrolled append effect leaves the mutation snapshot.
            from .glsl_deployment_strategy import _retain_source_control_records

            _retain_source_control_records(graph.G)
            graph.G.graph["source_control_records"] = {
                int(node_id): record
                for node_id, record in (
                    graph.G.graph.get("source_control_records") or {}
                ).items()
                if int(node_id) not in retired_controls and int(node_id) not in body_ids
            }
        clone_activity_owned[0] = False
        for _name, _initial, updated in carried_bindings:
            # ``last_mapping`` only gets assigned inside the per-iteration
            # loop above (line ~765). A loop whose traced iterable is empty
            # never enters that loop, so ``last_mapping`` stays the {}
            # this block was seeded with and every carried binding's
            # "updated" value looks unavailable. That is not a genuine
            # unavailability: zero iterations means the carried value never
            # changed, so its correct final value is simply its pre-loop
            # ``_initial`` binding. Falling through to "skip the redirect"
            # instead left every downstream consumer (for example a value
            # only used inside a sibling ``if`` branch's separately
            # extracted region) pointed at a node this same function then
            # deletes as part of the evaporated loop body, surfacing much
            # later as "missing ProcessGraph input" with no loop plan left
            # to explain it.
            final_value = last_mapping.get(int(updated), int(_initial))
            if int(final_value) != int(updated):
                carried_finals[int(updated)] = int(final_value)
            _replace_parent_value(
                graph,
                next(
                    (
                        int(node_id)
                        for node_id, data in graph.G.nodes(data=True)
                        if data.get("type") == "LoopExit"
                        and (
                            data.get("attributes") or {}
                        ).get("binding_name") == _name
                        and any(
                            int(parent) == int(loop.node_id)
                            and str(role) == "control"
                            for parent, role in (
                                data.get("parents") or ()
                            )
                        )
                    ),
                    int(updated),
                ),
                (int(final_value),),
            )
        # Program: ``for b in (): if b > t: dt = minimum(dt, b - t); break``
        # then ``step(dt)`` (dt_controller's ``run_superstep``).  Wrong
        # record: ``dt`` is bound only on the break path (``break_bindings``:
        # pre-loop value, break value); the post-loop read named the break
        # value, a body node, and with zero copies nothing replaced it ("lacks
        # an ingested evaluation point").  Rule: a loop that never iterates
        # never breaks, so each break-bound name leaves it holding its
        # pre-loop value.
        if never_iterates:
            for member in selected_plans:
                for _name, initial, continuation in member.loop.break_bindings:
                    if int(continuation) not in graph.G or int(initial) not in graph.G:
                        continue
                    if int(continuation) != int(initial):
                        carried_finals[int(continuation)] = int(initial)
                    _replace_parent_value(
                        graph, int(continuation), (int(initial),),
                    )
        # Program: ``xs = [0, 0]; for i in range(4): xs = [i + n, i]`` then
        # ``xs[0] * 100`` (corpus c245; lanes plan C2).  Wrong record: the
        # structural fold had already read ``xs[0]`` at the loop exit as the
        # body display's member ``i + n`` -- a body node -- and evaporation
        # redirected only carried bindings, so the post-loop read kept the
        # source body node with its target operand removed (an ``Add`` of
        # one operand; refused at emission).  Rule: a body value read after
        # the loop is its last iteration's copy, as a carried binding's
        # final value is.
        if last_mapping:
            for body_id in sorted(body_ids):
                final_id = last_mapping.get(int(body_id))
                if final_id is None or int(body_id) not in graph.G:
                    continue
                if any(
                    int(child) not in body_ids
                    and int(child) not in target_ids
                    and int(child) not in {
                        int(member.loop.node_id) for member in selected_plans
                    }
                    and (graph.G.nodes[int(child)].get("attributes") or {}).get(
                        "unrolled_from"
                    ) is None
                    for child in graph.G.successors(int(body_id))
                ):
                    _replace_parent_value(graph, int(body_id), (int(final_id),))
        retired_local_lists: set[int] = set()
        for (list_id, reads), values, operator in local_appends.values():
            # Member k of the display is iteration k's value: each literal
            # read of it is redirected to that value through the incumbent
            # operand writer, then the read and the display are retired.
            whole = any(literal is None for _read_id, literal in reads)
            for read_id, literal in reads:
                if literal is None:
                    continue
                _replace_parent_value(
                    graph, int(read_id), (int(values[literal]),),
                )
                retired_local_lists.add(int(read_id))
            if whole:
                # A whole-list consumer (``tuple(L)``, ``stack(L)``) reads the
                # display itself: the list keeps its identity and its members
                # are the iteration values, written through the incumbent
                # operand writer, so the consumer reads an authored display.
                from ..common.tensors.topological_reducer import _set_operands

                _set_operands(
                    graph, int(list_id),
                    [(int(value), "elts") for value in values],
                    cause=_LOOP_PARENT_REPLACEMENT,
                )
                list_attributes = graph.G.nodes[int(list_id)].setdefault(
                    "attributes", {},
                )
                list_attributes["aggregate_leaf_value_ids"] = tuple(
                    int(value) for value in values
                )
                if operator == "insert":
                    # A list copied from a tuple is now the final display.
                    # Its old copy operand was retired by _set_operands.
                    list_attributes["producer_kind"] = "aggregate"
                    list_attributes.pop("materialized_source_value_ids", None)
                    graph.G.nodes[int(list_id)].update(type="List", op=None)
                # ``tuple(L)`` / ``list(L)`` materializes the same members in
                # the same order: its member ledger is the display's.
                for read_id, literal in reads:
                    if literal is not None or int(read_id) not in graph.G:
                        continue
                    consumer = graph.G.nodes[int(read_id)].setdefault(
                        "attributes", {},
                    )
                    if (
                        (operator == "insert" or consumer.get("extraction_identity")
                         in {"builtins.tuple", "builtins.list"})
                        and consumer.get("producer_kind")
                        == "aggregate_materialization"
                    ):
                        # The materialization IS the display of the same
                        # members, as an aggregate formal is made one
                        # (glsl ``_publish_aggregate_formal_members``):
                        # type Tuple, member ledger, operands through the
                        # incumbent writer.
                        kind = (
                            "tuple"
                            if operator == "insert" or consumer.get("extraction_identity")
                            == "builtins.tuple" else "list"
                        )
                        consumer.update({
                            "producer_kind": "aggregate",
                            "aggregate_kind": kind,
                            "aggregate_leaf_value_ids": tuple(
                                int(value) for value in values
                            ),
                            "sequence_key_columns": (),
                            "sequence_column_count": 1,
                            "sequence_writable": kind == "list",
                        })
                        consumer.pop("materialized_source_value_ids", None)
                        node = graph.G.nodes[int(read_id)]
                        node["type"] = "Tuple" if kind == "tuple" else "List"
                        node["op"] = None
                        node["tensor"] = {}
                        _set_operands(
                            graph, int(read_id),
                            [(int(value), "elts") for value in values],
                            cause=_LOOP_PARENT_REPLACEMENT,
                        )
                continue
            retired_local_lists.add(int(list_id))
        if local_appends:
            # The pre-fold mutation snapshot still names the evaporated
            # append effects; control lowering would install them on a
            # display that no longer exists.  An effect the unroll retires
            # leaves the snapshot with its node (as the structural fold's
            # rejected effects do).
            from .glsl_deployment_strategy import (
                _retain_source_sequence_mutation_records,
            )

            _retain_source_sequence_mutation_records(
                graph.G, getattr(graph, "function_table", None),
            )
            graph.G.graph["source_sequence_mutation_records"] = {
                int(effect_id): record
                for effect_id, record in (
                    graph.G.graph.get("source_sequence_mutation_records")
                    or {}
                ).items()
                if int(effect_id) not in local_appends
            }
        for collection_id, values in publications.items():
            if values:
                _replace_parent_value(
                    graph, int(collection_id), tuple(values)
                )
        for materializer_id, values in materializations.items():
            if materializer_id not in graph.G:
                continue
            materializer = graph.G.nodes[materializer_id]
            parents = tuple(materializer.get("parents") or ())
            structural = {
                int(parent)
                for parent, _role in parents
                if parent in graph.G
                and isinstance(
                    graph.G.nodes[int(parent)].get("expr_obj"),
                    (ast.GeneratorExp, ast.comprehension),
                )
            }
            from ..common.tensors.topological_reducer import _set_operands

            _set_operands(graph, materializer_id, [
                *(
                    (int(parent), role)
                    for parent, role in parents
                    if int(parent) not in structural
                    and int(parent) != int(loop.node_id)
                    and str(role) not in {"elt", "generators"}
                ),
                *(
                    (int(value_id), f"arg{index}")
                    for index, value_id in enumerate(values)
                ),
            ], cause=_LOOP_MATERIALIZER)
            attributes = dict(materializer.get("attributes") or {})
            attributes["materialization_kind"] = "unrolled_loop"
            attributes["materialized_value_ids"] = tuple(values)
            materializer["attributes"] = attributes

        removable = {
            *retired_local_lists,
            *(
                int(member.loop.node_id)
                for member in selected_plans
            ),
            *target_ids,
            *body_ids,
            *empty_generator_materializers,
            *(
                int(effect.state_output_id)
                for effect in state_effects
                if effect.state_output_id is not None
            ),
            *(
                int(effect.loop_result_id)
                for effect in state_effects
                if effect.loop_result_id is not None
            ),
        }
        removable.update(
            int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if data.get("type") == "LoopExit"
            and any(
                int(parent) in {
                    int(member.loop.node_id)
                    for member in selected_plans
                }
                and str(role) == "control"
                for parent, role in data.get("parents") or ()
            )
        )
        _rebuild_graph_edges(graph)
        removable = {
            node_id
            for node_id in removable
            if node_id in graph.G and node_id not in graph.roots
        }
        externally_used = {
            node_id
            for node_id in removable
            if any(
                int(successor) not in removable
                for successor in graph.G.successors(node_id)
            )
        }
        graph.G.remove_nodes_from(removable - externally_used)
        _rebuild_graph_edges(graph)
        parallel_candidate = bool(
            not carried_bindings
            and not any(
                member.loop.backpressured_output
                for member in selected_plans
            )
            and (state_effects or iteration_outputs)
            and iteration_lane_nodes
        )
        if parallel_candidate:
            deployment_id = next_deployment_region_id
            next_deployment_region_id += 1
            live_lane_nodes = tuple(
                tuple(
                    value_id
                    for value_id in node_ids
                    if value_id in graph.G
                )
                for node_ids in iteration_lane_nodes
            )
            live_lane_nodes = tuple(
                node_ids for node_ids in live_lane_nodes if node_ids
            )
            lanes = tuple(
                ControlDeploymentLane(
                    index=index,
                    value_ids=node_ids,
                    source_node_ids=node_ids,
                )
                for index, node_ids in enumerate(live_lane_nodes)
            )
            if lanes:
                region = ControlDeploymentRegion(
                    region_id=deployment_id,
                    kind="parallel_candidate",
                    schedule="independent_lanes",
                    schedule_preference=str(
                        graph.G.graph.get(
                            "deployment_schedule_preference", "alap"
                        )
                    ),
                    lanes=lanes,
                    origin="unrolled_loop",
                    source_loop_node_id=int(loop.node_id),
                )
                deployment_regions.append(region)
                for lane in lanes:
                    for value_id in lane.source_node_ids:
                        attributes = dict(
                            graph.G.nodes[value_id].get("attributes") or {}
                        )
                        memberships = tuple(attributes.get(
                            "deployment_memberships", ()
                        ))
                        attributes["deployment_memberships"] = tuple(
                            dict.fromkeys((
                                *memberships,
                                (deployment_id, lane.index),
                            ))
                        )
                        graph.G.nodes[value_id]["attributes"] = attributes
        handled_loop_ids.update(
            int(member.loop.node_id) for member in selected_plans
        )
        evaporated.extend(selected_plans)

    if evaporated:
        live = {
            int(root)
            for root in graph.roots
            if int(root) in graph.G
        }
        # The final result is a graph root. An earlier return such as
        # "if n == 0: return header(0)" is consumed by its live return
        # slot, even when no graph edge leads from it to the final result.
        from .ssa_record_return_state import live_return_slot_values
        live.update(live_return_slot_values(graph))
        # These activations are semantically live through the exact call
        # binding, even when their return value is unused.  They are not
        # function result roots and must not be recast as such merely to
        # survive ancestry pruning.
        live.update(effect_live_call_clones)
        # Program: ``ys = [x * n for x in xs]; ys.append(n)`` with ``xs`` a
        # folded literal, then ``len(ys) * 100 + sum(ys)`` (c266).  Wrong
        # record: the ``append`` after the comprehension has no consumer, so
        # this ancestry pruning deleted its node; its retained mutation
        # record then named a missing node, the effect was placed after
        # every read and the arena kept the comprehension's three rows
        # (306 for 407; clean audit).  Rule: a node a retained sequence
        # mutation names as its effect is live, as in the dead-call pruning
        # (``_retain_source_sequence_mutation_records``).
        from .glsl_deployment_strategy import (
            _retain_source_sequence_mutation_records,
        )

        _retain_source_sequence_mutation_records(graph.G, getattr(graph, "function_table", None))
        live.update(
            int(effect_id)
            for effect_id in (
                graph.G.graph.get("source_sequence_mutation_records") or {}
            )
        )
        # Program: ``ys = [6]; grow(ys, 2)`` beside ``any([x > n for x in
        # xs])`` with ``xs`` a folded literal (c269, fuzzer p25_42).  Wrong
        # record: the ``grow`` call returns ``None`` and has no consumer,
        # so the same pruning deleted the call; ``len(ys)`` read 1 for 3
        # and ``ys[-1]`` read 6 for 1 (clean audit).  Rule: a call that
        # receives a mutated collection is an effect on it (the definition
        # ``_sequence_effect_read_edges`` orders), so it is live.
        from .glsl_deployment_strategy import _mutated_sequence_node_ids
        from .resident_sequence_materialization import (
            _call_escaped_argument_edges,
        )

        mutated = _mutated_sequence_node_ids(graph.G)
        live.update(
            int(call_id)
            for call_id, argument_id in _call_escaped_argument_edges(graph.G)
            if int(argument_id) in mutated
        )
        # Program: ``for x in [3, -2, 0]: t += x * n`` beside ``xs = [6, 7,
        # n]; xs.sort()`` then ``xs[0] - xs[2]`` (corpus c244, fuzzer
        # p11_29/p11_116; lanes plan C15).  Wrong record: ``sort`` keeps no
        # retained mutation record and returns ``None`` with no consumer, so
        # this pruning deleted the call; the structural fold then read the
        # display's order (9 for -10; clean audit).  Rule: a method call that
        # mutates its receiver (the receivers ``_mutated_sequence_node_ids``
        # names through ``_method_mutated_receiver_ids``) is an effect on it,
        # so it is live.
        from .resident_sequence_materialization import (
            _method_mutation_edges,
        )

        live.update(
            int(call_id) for call_id, _receiver in _method_mutation_edges(graph.G)
        )
        # Program: ``for y in [x * n for x in [6, 3]]: t += y`` beside ``m =
        # [[n, 5], [5, 5]]; m[1][0] = n`` then ``t + m[1][0]`` (fuzzer
        # p85_45).  Wrong record: a store through the projection ``m[1]``
        # publishes a version nothing reads (the later read projects ``m``
        # again), so this pruning deleted the store; the structural fold then
        # read the inner display's initializer (5 for n; clean audit).
        # Likewise ``for i in range(5): d[i] = i * n`` then ``del d[1];
        # len(d)`` (lanes plan C3): ``del`` produces no value, so the pruning
        # deleted it and ``len`` counted the deleted key (500 for 400).
        # Rule: an indexed store or ``del`` outside the evaporated loops is an
        # effect, so it is live.
        evaporated_body_ids = {
            int(node_id)
            for plan in plans
            if int(plan.loop.node_id) in handled_loop_ids
            for node_id in plan.loop.body_nodes
        }
        live.update(
            int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if str(data.get("type")) in {"IndexedStore", "DelItem"}
            and int(node_id) not in evaporated_body_ids
        )
        # Dataflow ancestry alone is insufficient to retain source control:
        # loop nodes own their bodies semantically, and are not necessarily a
        # value predecessor of the function's return roots.  Evaporating an
        # unrelated finite comprehension must therefore keep every loop that
        # was *not* evaporated, together with the values in its iteration
        # body.  Otherwise the planner deletes the enclosing while/for while
        # leaving their body reads alive as impossible external inputs.
        for plan in plans:
            if int(plan.loop.node_id) in handled_loop_ids:
                continue
            live.add(int(plan.loop.node_id))
            live.update(map(int, plan.loop.body_nodes))
            live.update(map(int, plan.loop.condition_nodes))
            live.update(
                int(value_id)
                for _name, value_id in plan.loop.target_bindings
            )
            if plan.loop.iterable_node is not None:
                live.add(int(plan.loop.iterable_node))
            for output in plan.loop.iteration_outputs:
                live.update((
                    int(output.value_id),
                    int(output.result_value_id),
                    int(output.materializer_node_id),
                ))
            for effect in plan.loop.state_effects:
                live.add(int(effect.effect_node_id))
                live.add(int(effect.state_input_id))
                if effect.state_output_id is not None:
                    live.add(int(effect.state_output_id))
                if effect.loop_result_id is not None:
                    live.add(int(effect.loop_result_id))
                live.update(map(int, effect.argument_value_ids))
        # Program: ``for f in (True, False, n > 2): if f: r += 1`` unrolled
        # (corpus c382).  Wrong record: an ``If`` node is a sink -- it owns
        # its arms by control, not by value -- so this ancestry pruning
        # deleted every iteration's If; the structural fold then decided the
        # constant iterations from retained records alone and the return read
        # iteration 1's version (1 for 2).  Rule: an If node is live, as a
        # retained loop is: control ownership, not dataflow, keeps it.
        live.update(
            int(node_id) for node_id, data in graph.G.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.If)
        )
        # Program: ``dt_net_medium_edge`` ``run_superstep(..., targets)`` with
        # ``targets.energy_exchange_fraction: float | None`` never tested
        # against ``None``.  Wrong record: the presence lowering gave the
        # field its canonical presence Input and posted its
        # ``optional_record_presence_receipts`` row, but the Input has no
        # graph consumer, so this ancestry pruning deleted it while the
        # receipt survived; ``materialize_parameter_record_abi`` then found a
        # receipt naming no node ("optional presence is neither a minted SSA
        # value nor an authored graph value: 370").  Rule: a presence Input a
        # receipt names is a ProgramABI formal -- the caller owns that cell --
        # and is live, as a retained loop is: the ABI, not dataflow, keeps it.
        live.update(
            int(node_id) for node_id, data in graph.G.nodes(data=True)
            if (data.get("attributes") or {}).get("binding_kind")
            == "program_abi_optional_presence"
        )
        # Loop plans are snapshots taken before evaporation rewrites the
        # graph.  A sibling/nested rewrite can legitimately remove IDs still
        # named by a retained plan; only live graph nodes may seed ancestry.
        live.intersection_update(int(node_id) for node_id in graph.G)
        for root in tuple(live):
            live.update(int(node_id) for node_id in nx.ancestors(graph.G, root))
        # Program: ``ys = [1, n]; ys.extend([1, 4])`` beside ``ws = [z - n
        # for z in zs]`` with ``zs`` a folded literal (corpus c248, lanes
        # plan C16).  Wrong record: the structural fold turned the
        # all-constant ``[1, 4]`` into a Constant with no element edges, so
        # its members had no consumer and this pruning deleted them; the
        # list birth then found no producer for a member its
        # SOURCE_AGGREGATE_LAYOUT row names (loud).  Rule: the members a
        # live aggregate's layout names are live with it.
        layout_scope = graph.G.graph.get("source_aggregate_layout_scope")
        if layout_scope is not None or cloned_call_members:
            from .concordance_declarations import (
                SOURCE_AGGREGATE_LAYOUT, SourceAggregateLayout,
            )
            from .identity_concordance import current_identity_book

            layout_page = current_identity_book().page(SOURCE_AGGREGATE_LAYOUT)
            pending = list(live)
            while pending:
                aggregate_id = pending.pop()
                members = list(cloned_call_members.get(aggregate_id, ()))
                if layout_scope is not None:
                    layout = layout_page.latest((layout_scope, int(aggregate_id)))
                    if isinstance(layout, SourceAggregateLayout):
                        members.extend(int(member.value_id) for member in layout.members)
                for member_id in members:
                    if member_id in live or member_id not in graph.G:
                        continue
                    for node_id in (
                        member_id, *nx.ancestors(graph.G, member_id),
                    ):
                        if int(node_id) not in live:
                            live.add(int(node_id))
                            pending.append(int(node_id))
        # Program: ``dt_net_medium_edge`` with ``rollback`` a runtime field,
        # ``print(f"{len(unresolved)} of {iters} substep(s) ...")`` in
        # ``run_superstep``.  Wrong record: the f-string's formatter calls
        # (342, 369) have no graph consumer -- only the glyph recipe row names
        # them as its components' producers -- so this ancestry pruning
        # deleted them from every specialized copy while the live JoinedStr
        # (341) kept its recipe; SSA lowering then extended 341 from a
        # sequence nothing produced ("no dtype layout declared for
        # 'unknown'").  Rule: as with aggregate layouts above, the producers
        # a live glyph recipe names are live with it.
        from .concordance_declarations import SOURCE_GLYPH_SEQUENCE, SourceGlyphSequence
        from .identity_concordance import current_identity_book
        from .resident_sequence_materialization import (
            _glyph_component_resident_sequence_ids,
        )

        glyph_page = current_identity_book().page(SOURCE_GLYPH_SEQUENCE)
        pending = list(live)
        while pending:
            owner_id = pending.pop()
            if owner_id not in graph.G:
                continue
            recipe_row = (graph.G.nodes[owner_id].get("attributes") or {}).get(
                "source_glyph_sequence_row"
            )
            if recipe_row is None:
                continue
            recipe = glyph_page.latest(tuple(recipe_row))
            if not isinstance(recipe, SourceGlyphSequence):
                continue
            for component in recipe.components:
                for producer_id in _glyph_component_resident_sequence_ids(component):
                    if int(producer_id) in live or int(producer_id) not in graph.G:
                        continue
                    for node_id in (
                        int(producer_id), *nx.ancestors(graph.G, int(producer_id)),
                    ):
                        if int(node_id) not in live:
                            live.add(int(node_id))
                            pending.append(int(node_id))
        graph.G.remove_nodes_from(
            tuple(node_id for node_id in graph.G if node_id not in live)
        )
        _rebuild_graph_edges(graph)
        identities = graph.G.graph.get("identity_table") or {}
        # Versions whose nodes evaporated revise to
        # ``Unresolved(BINDING_VERSION_REMOVED)`` (plan 80, A2.7).
        from .concordance_declarations import LOOP_COMPOSER
        from .glsl_deployment_strategy import _post_identity_table_mutation

        # The name's loop-exit version (the body's last binding) is the value
        # its last unrolled copy produced: a ``name_binding`` ALIAS row from
        # the evaporated version to that copy.  Without it the version leaves
        # the table with its node and the name's history ends at the pre-loop
        # value, so the authored output of ``y = b; for ..: y = f(y); return y``
        # names the pre-loop ``y``.
        def settled_final(value_id: int) -> int:
            seen = {value_id}
            while value_id in carried_finals:
                value_id = carried_finals[value_id]
                if value_id in seen:
                    break
                seen.add(value_id)
            return value_id

        final_aliases = {
            int(value_id): settled_final(int(value_id))
            for value_ids in identities.values()
            for value_id in value_ids
            if int(value_id) in carried_finals
            and settled_final(int(value_id)) in graph.G
        }
        if final_aliases:
            _post_identity_table_mutation(
                graph, aliases=final_aliases, stage=LOOP_COMPOSER,
            )
            identities = {
                name: tuple(
                    final_aliases.get(int(value_id), int(value_id))
                    for value_id in value_ids
                )
                for name, value_ids in identities.items()
            }
        _post_identity_table_mutation(graph, removed=(
            int(value_id)
            for value_ids in identities.values()
            for value_id in value_ids
            if int(value_id) not in graph.G
        ), stage=LOOP_COMPOSER)
        graph.G.graph["identity_table"] = {
            str(name): tuple(
                int(value_id)
                for value_id in value_ids
                if int(value_id) in graph.G
            )
            for name, value_ids in identities.items()
            if any(int(value_id) in graph.G for value_id in value_ids)
        }
        graph.G.graph["evaporated_loop_plans"] = tuple(evaporated)
        # The settled final copy of every evaporated carried version, the
        # graph view of the ``name_binding`` aliases posted above: a retained
        # loop planned before this evaporation may carry such a version as
        # its initial value (corpus c382, ``r`` from an unrolled loop into a
        # retained one), and reads it here (``_plan_with_current_carried``).
        graph.G.graph["evaporated_carried_finals"] = {
            **dict(graph.G.graph.get("evaporated_carried_finals") or {}),
            **{
                int(value_id): settled_final(int(value_id))
                for value_id in carried_finals
                if settled_final(int(value_id)) in graph.G
            },
        }
        live_deployment_regions = []
        for region in deployment_regions:
            live_lanes = []
            for lane in region.lanes:
                live_nodes = tuple(
                    value_id
                    for value_id in lane.source_node_ids
                    if int(value_id) in graph.G
                )
                if not live_nodes:
                    continue
                new_index = len(live_lanes)
                for value_id in live_nodes:
                    attributes = dict(
                        graph.G.nodes[value_id].get("attributes") or {}
                    )
                    memberships = tuple(
                        membership
                        for membership in attributes.get(
                            "deployment_memberships", ()
                        )
                        if tuple(map(int, membership))
                        != (int(region.region_id), int(lane.index))
                    )
                    attributes["deployment_memberships"] = tuple(
                        dict.fromkeys((
                            *memberships,
                            (int(region.region_id), new_index),
                        ))
                    )
                    graph.G.nodes[value_id]["attributes"] = attributes
                live_lanes.append(replace(
                    lane,
                    index=new_index,
                    value_ids=tuple(
                        value_id
                        for value_id in lane.value_ids
                        if int(value_id) in graph.G
                    ),
                    source_node_ids=live_nodes,
                ))
            if live_lanes:
                live_deployment_regions.append(replace(
                    region, lanes=tuple(live_lanes)
                ))
        graph.G.graph["control_deployment_regions"] = tuple(
            live_deployment_regions
        )
        graph.G.graph["canonical_value_ids"] = True
    return tuple(evaporated)


def bind_control_deployments_to_regions(
    deployments: Iterable[ControlDeploymentRegion],
    scheduled_regions: Iterable[Iterable[int]],
) -> tuple[ControlDeploymentRegion, ...]:
    """Bind source-node deployment lanes to scheduled numerical regions.

    Loop evaporation records exact cloned node membership before scheduling.
    Region reduction may fuse those nodes; this adapter translates stable
    node provenance into the scheduled-region identities consumed by Control
    IR and SSA without selecting a backend.
    """

    scheduled = tuple(
        frozenset(map(int, node_ids)) for node_ids in scheduled_regions
    )
    bound = []
    for deployment in deployments:
        lanes = []
        for lane in deployment.lanes:
            source_nodes = frozenset(map(int, lane.source_node_ids))
            region_indices = tuple(
                index
                for index, node_ids in enumerate(scheduled)
                if source_nodes.intersection(node_ids)
            )
            if not region_indices:
                continue
            lanes.append(replace(
                lane,
                index=len(lanes),
                region_indices=region_indices,
            ))
        if lanes:
            bound.append(replace(deployment, lanes=tuple(lanes)))
    return tuple(bound)


def materialize_retained_loop_ports(
    graph: Any,
    plans: Iterable[LoopPlan],
) -> tuple[LoopPlan, ...]:
    """Create result/state ports only for loops that survived evaporation."""

    if not graph.G.graph.get("canonical_value_ids"):
        raise ValueError("retained loop ports require canonical value IDs")
    identities = {
        str(name): list(value_ids)
        for name, value_ids in (
            graph.G.graph.get("identity_table") or {}
        ).items()
    }
    materialized_plans = []
    from .concordance_declarations import (
        BindingFact, CANONICAL_VALUE, INGESTION_VALUE, LOOP_CARRIED_BINDING, LOOP_COMPOSER,
        LOOP_RESULT_PORT_BINDING, NAME_BINDING, RETURN_SITE_SLOT, SEMANTIC_OUTPUT,
    )
    from .identity_concordance import (
        Derived, Mode, Ref, current_identity_book,
    )

    book = current_identity_book()
    read_scope = graph.G.graph.get("lexical_read_scope")
    read_scope = None if read_scope is None else tuple(read_scope)
    #: port id -> its ``canonical_value`` Ref (posted by ``add_port``).
    port_rows: dict[int, Any] = {}

    def carried_cell(loop_id: int, updated: int) -> Any:
        """The ``loop_carried_binding`` cell of the binding a port continues."""

        page = book.pages.get(LOOP_CARRIED_BINDING.name)
        if page is None or read_scope is None:
            return None
        for row in page.scope_rows(read_scope):
            if int(row[1]) == int(loop_id) and int(row[2]) == int(updated):
                return book.latest_ref(LOOP_CARRIED_BINDING, row)
        return None

    def insert_port_version(name: str, continued: int, port_id: int) -> None:
        """Place a loop's result port in ``name``'s version history.

        Program: ``while index < rounds: checksum += index`` then
        ``checksum += 100; return checksum``.  Wrong record: the port was
        appended after the post-loop ``checksum += 100`` version, so the
        history read ``(..., 4, 9, port)`` and the returned name resolved
        to the loop's exit value, dropping the add.  Rule: the port is the
        version right after the loop's last version of the name; a version
        bound after the loop stays newer than it.  The port's
        ``name_binding`` row keeps the next free version row, so an authored
        version's row is never revised to the port.
        """

        versions = identities.setdefault(str(name), [])
        position = next((
            index + 1
            for index in reversed(range(len(versions)))
            if int(versions[index]) == int(continued)
        ), len(versions))
        versions.insert(position, int(port_id))
        post_port_version(str(name), int(port_id), len(versions) - 1)

    def post_port_version(
        name: str, port_id: int, version: int | None = None,
    ) -> None:
        """The port's version of ``name`` on ``name_binding``: row (scope,
        name, its position in the identity table, or the given ``version``),
        DERIVED from the port's ``canonical_value`` row (plan 80, A2.7)."""

        port_row = port_rows.get(int(port_id))
        if port_row is None or read_scope is None:
            return
        versions = identities.get(str(name), [])
        if version is None:
            version = len(versions) - 1
            while version >= 0 and int(versions[version]) != int(port_id):
                version -= 1
        if version < 0:
            return
        row = (read_scope, str(name), int(version))
        fact = BindingFact(int(port_id), False, (None,) * 4, "")
        existing = book.pages.get(NAME_BINDING.name)
        if existing is not None and existing.latest(row) is not None:
            if existing.latest(row) == fact:
                return
            book.post(
                NAME_BINDING, row, fact, stage=LOOP_COMPOSER,
                provenance=Derived((book.latest_ref(NAME_BINDING, row), port_row)),
                mode=Mode.REVISE,
            )
            return
        book.post(
            NAME_BINDING, row, fact, stage=LOOP_COMPOSER,
            provenance=Derived((port_row,)), mode=Mode.CONCORD,
        )

    def add_port(
        node_type: str,
        label: str,
        parents: tuple[tuple[int, str], ...],
        attributes: dict[str, object],
    ) -> int:
        node_id = next_process_value_id(graph)
        semantic_sources = tuple(
            int(parent)
            for parent, role in parents
            if str(role) in {"value", "state"} and int(parent) in graph.G
        )
        port_attributes = dict(attributes)
        port_tensor = {}
        if len(semantic_sources) == 1:
            source_id = semantic_sources[0]
            source_data = graph.G.nodes[source_id]
            port_attributes["value_source_id"] = source_id
            port_tensor = copy.deepcopy(dict(source_data.get("tensor") or {}))
            source_attributes = source_data.get("attributes") or {}
            # Program: ``xs = [7, 8]; for i in range(n): xs = [xs[1] + n,
            # i]`` then ``return xs[0]`` (corpus c247).  Wrong record: the
            # exit port copied the body display's leaf ledger, so the
            # post-loop ``xs[0]`` folded to the body member and a loop that
            # ran zero times returned it instead of 7 (silent).  Rule: the
            # body's members are the port's members only on iterations
            # that ran; the port keeps the kind, never the leaves.
            for key in (
                "producer_kind", "aggregate_kind", "tensor_output_descriptors",
            ):
                if key in source_attributes:
                    port_attributes[key] = copy.deepcopy(source_attributes[key])
        graph.G.add_node(
            node_id,
            type=node_type,
            label=label,
            op=node_type.lower(),
            expr_obj=None,
            value_id=node_id,
            parents=list(parents),
            children=[],
            attributes=port_attributes,
            tensor=port_tensor,
        )
        # The port is a planner-made node after the canonical relabel: its
        # ``canonical_value`` row is NOVEL (``LOOP_RESULT_PORT`` /
        # ``LOOP_STATE_PORT``) from the ``loop_carried_binding`` cell of the
        # binding it continues, else from the loop construct's cell (a state
        # port, an aggregate result, a break-bound result) -- plan 80, A2.6.
        loop_id = attributes.get("loop_id")
        continued = next(
            (int(parent) for parent, role in parents
             if str(role) in {"value", "state"}), None,
        )
        operand_cell = (
            carried_cell(int(loop_id), int(continued))
            if loop_id is not None and continued is not None else None
        )
        port_row = _post_planner_node_row(
            graph, node_id,
            "loop_result_port" if node_type in {"LoopResult", "LoopAggregateResult"}
            else "loop_state_port",
            int(loop_id) if loop_id is not None else int(node_id),
            operand_cell,
        )
        if port_row is not None:
            port_rows[int(node_id)] = port_row
        # A LoopResult continues exactly one authored binding; that is its
        # identity on the book, which the exit lowering joins against the
        # loop's carried bindings instead of matching value ids.  DERIVED
        # from the port's row and the carried cell it continues.
        if (
            node_type == "LoopResult"
            and read_scope is not None
            and attributes.get("binding_name") is not None
        ):
            binding_row = (read_scope, int(node_id))
            binding_fact = str(attributes["binding_name"])
            cells = tuple(
                cell for cell in (port_row, operand_cell) if cell is not None
            )
            if cells:
                book.post(
                    LOOP_RESULT_PORT_BINDING, binding_row, binding_fact,
                    stage=LOOP_COMPOSER, provenance=Derived(cells),
                    mode=Mode.CONCORD,
                )
            else:
                book.page(LOOP_RESULT_PORT_BINDING).concord(
                    binding_row, binding_fact,
                )
        return node_id

    def rewire_continuation(
        old_value_id: int,
        new_value_id: int,
        owned_nodes: frozenset[int],
        binding: str | None = None,
    ) -> None:
        from ..common.tensors.topological_reducer import (
            _operand_positions, lexical_read_binding,
        )

        def reads_binding(node_id: int, role: Any, ordinal: int) -> bool:
            # A port continues ONE binding.  Two bindings can hold the same
            # value after the loop (``second = total``); an edge whose read
            # the book attributes to another binding is that binding's
            # continuation, not this port's.
            if binding is None:
                return True
            read = lexical_read_binding(graph.G, node_id, role, ordinal)
            return read is None or str(read) == str(binding)

        rewired_reads: list[tuple[int, Any, int]] = []
        for node_id, data in graph.G.nodes(data=True):
            if int(node_id) in owned_nodes or int(node_id) == new_value_id:
                continue
            parents = list(data.get("parents") or ())
            positions = list(_operand_positions(parents))
            reads_old = [
                (role, ordinal) for role, ordinal, parent in positions
                if int(parent) == old_value_id
            ]
            if reads_old and not any(
                reads_binding(node_id, role, ordinal)
                for role, ordinal in reads_old
            ):
                # Every read of the old value here is another binding's.
                continue
            rewired_reads.extend(
                (int(node_id), role, ordinal)
                for role, ordinal in reads_old
                if reads_binding(node_id, role, ordinal)
            )
            rewired_parents = [
                (
                    new_value_id
                    if int(parent) == old_value_id
                    and reads_binding(node_id, role, ordinal)
                    else int(parent),
                    role,
                )
                for role, ordinal, parent in positions
            ]
            # The operand rewrite goes through the one writer of a node's
            # operand list so ``identity_transition`` records the move (plan
            # 80, A2.6); ``same`` pairs the old parent with the port at the
            # same position.  A node that reads nothing of the old value
            # passes its list unchanged (no row moves).
            from ..common.tensors.topological_reducer import _set_operands

            _set_operands(
                graph, int(node_id), rewired_parents,
                cause=_LOOP_CONTINUATION_REWIRE_OPERANDS,
                same=(
                    {int(old_value_id): int(new_value_id)} if reads_old
                    else None
                ),
            )
            # Every cached copy of an id this edge rewrite touches -- a
            # port's `value_source_id`, the leaf ledgers, and a not-yet
            # materialized loop node's own carried/initial/state-effect
            # records -- must move with the edge, or a later loop's rewire
            # leaves an earlier loop's port (or a later loop's plan) naming
            # the PRE-rewire value forever (diagnosed via
            # tools/repro_step_with_dt_control_used.py: "loopstateport
            # value-source identity conflicts with its semantic edge", and
            # the parents-graph cycle behind it: loop A retargeted loop B's
            # effect-node edge while B's pending plan still said
            # state_input_id=8).
            _retarget_cached_value_ids(data, old_value_id, (new_value_id,))
        if rewired_reads:
            # The rewrite is a morph of each consumer's operand identity.
            # Record it on the book, then withdraw what those consumers (and
            # everything below them) derived from the superseded operand, so
            # the next descriptor query derives from the continuation port
            # instead of keeping an answer about the pre-loop value.
            from .concordance_declarations import (
                LOOP_CONTINUATION_REWIRE as _REWIRE_STAGE,
            )
            from .glsl_deployment_strategy import (
                _invalidate_tensor_descriptor_dependents,
            )

            # Keyed by the read scope (not the function name): row (scope,
            # consumer, role, ordinal) DERIVED from the consumer's
            # ``lexical_read_binding`` cell at that position, the port's
            # ``canonical_value`` row and the ``identity_transition`` cell
            # the rewrite posted, when each is on the book.
            rewire_page = book.registry.pages.get(
                "loop_continuation_rewire_concordance"
            )
            read_page = book.registry.pages.get("lexical_read_binding")
            transition_page = book.registry.pages.get("identity_transition")
            port_row = port_rows.get(int(new_value_id))
            rewire_cells = []
            for consumer, role, ordinal in rewired_reads:
                fact = (int(old_value_id), int(new_value_id), binding)
                if read_scope is None or rewire_page is None:
                    book.page("loop_continuation_rewire_concordance").revise(
                        (graph.G.graph.get("function_name"), consumer,
                         str(role), int(ordinal)),
                        fact,
                    )
                    continue
                cells = []
                if read_page is not None:
                    cell = book.latest_ref(
                        read_page, (read_scope, int(consumer), role, int(ordinal)),
                    )
                    if cell is not None:
                        cells.append(cell)
                if port_row is not None:
                    cells.append(port_row)
                if transition_page is not None:
                    cell = book.latest_ref(
                        transition_page,
                        (read_scope, int(consumer), role, int(ordinal)),
                    )
                    if cell is not None:
                        cells.append(cell)
                row = (read_scope, int(consumer), role, int(ordinal))
                if cells:
                    rewire_cells.append(book.post(
                        rewire_page, row, fact, stage=_REWIRE_STAGE,
                        provenance=Derived(tuple(cells)), mode=Mode.REVISE,
                    ))
                else:
                    book.page(rewire_page).revise(row, fact)
            _invalidate_tensor_descriptor_dependents(
                graph, (int(new_value_id),), "loop-continuation-rewired",
                source_cells=tuple(rewire_cells),
            )
        graph.roots = [
            new_value_id
            if int(root) == old_value_id
            and reads_binding("return", "root", position)
            else int(root)
            for position, root in enumerate(graph.roots)
        ]
        # ``previous = value`` can leave no numerical body region. The port
        # then is the only producer after the loop. Moving the graph root
        # alone left return_site_slot and semantic_output at the loop Input,
        # so the next fold discarded the port and returned a zeroed formal.
        # A returned Name's exact ingestion cell owns its binding. Follow
        # only slot revisions (not the value's unrelated alias/name history)
        # and keep returns owned by this loop on their iteration value.
        port_cell = port_rows.get(int(new_value_id))
        slots = book.pages.get(RETURN_SITE_SLOT.name)
        # Program: ``while True: ...; m = coerce_metrics(m); ...; continue;
        # return x, m``.  Wrong record: each ``return_controls`` site is the
        # pair ``(return_site_cell, span)``, but this set held those pairs
        # while the test below compared bare spans against it, so no
        # in-loop return was ever "owned"; its ``m`` slot was revised to the
        # loop's LoopResult port (38) while the emitted edge carried the
        # iteration value (10) -- "return-site-edge-disagreement".  Rule: a
        # return site is its site cell; the loop owns exactly the cells its
        # ``return_controls`` name.
        owned_return_sites = {
            site[0] for _node, _chain, _values, site in plan.loop.return_controls
            if site is not None and site[0] is not None
        }

        def returned_name_cells(slot_cell: Any, site: Any) -> tuple[Any, ...]:
            pending = [slot_cell, site]
            seen = set()
            names = []
            while pending:
                cell = pending.pop()
                if cell is None or cell.key in seen:
                    continue
                seen.add(cell.key)
                if cell.page is INGESTION_VALUE:
                    expression = graph.node_map.get(int(cell.row[1]))
                    if isinstance(expression, ast.Name) and expression.id == str(binding):
                        names.append(cell)
                elif cell.page is RETURN_SITE_SLOT:
                    pending.extend(source for source, _stage in book.edges_into(cell)
                                   if source.page in {RETURN_SITE_SLOT, INGESTION_VALUE})
            return tuple(dict.fromkeys(names))

        if binding is not None and port_cell is not None and slots is not None and read_scope is not None:
            for row in tuple(slots.scope_rows(read_scope)):
                fact = slots.latest(row)
                if (row[1] in owned_return_sites or not isinstance(fact, Ref)
                        or fact.page is not CANONICAL_VALUE or int(fact.row[1]) != int(old_value_id)):
                    continue
                previous = book.latest_ref(RETURN_SITE_SLOT, row)
                name_cells = returned_name_cells(previous, row[1])
                if not name_cells:
                    continue
                book.post(RETURN_SITE_SLOT, row, port_cell, stage=LOOP_COMPOSER,
                          provenance=Derived((previous, port_cell, *name_cells)), mode=Mode.REVISE)
            outputs = book.pages.get(SEMANTIC_OUTPUT.name)
            if outputs is not None:
                for row in tuple(outputs.scope_rows(read_scope)):
                    fact = outputs.latest(row)
                    position = int(row[1])
                    if (int(fact[1]) != int(old_value_id)
                            or position >= len(graph.roots)
                            or int(graph.roots[position]) != int(new_value_id)
                            or not reads_binding("return", "root", position)):
                        continue
                    previous = book.latest_ref(SEMANTIC_OUTPUT, row)
                    book.post(SEMANTIC_OUTPUT, row, (str(fact[0]), int(new_value_id)),
                              stage=LOOP_COMPOSER, provenance=Derived((previous, port_cell)), mode=Mode.REVISE)
                    output_versions = identities.get(str(fact[0]), [])
                    if output_versions and int(output_versions[-1]) == int(old_value_id):
                        output_versions[-1] = int(new_value_id)
                        post_port_version(str(fact[0]), int(new_value_id))
        # The plan records of loops not yet materialized are the same cache
        # one level up: `state_input_id`, a carried binding's initial, and an
        # iteration output all name graph values whose consumer edges were
        # just redirected. `add_port` for those loops reads the plan, not the
        # edge, so retarget the plan the same way (and its semantic mirror).
        for index in range(materialized_count[0], len(pending_plans)):
            pending_plans[index] = _retarget_plan_value_ids(
                pending_plans[index], old_value_id, new_value_id
            )

    # Plans still ahead in this list are retargeted by `rewire_continuation`
    # as earlier loops redirect the values they name (see the helper); the
    # plan actually processed is always read from the list at that moment.
    pending_plans = list(plans)
    materialized_count = [0]
    for index in range(len(pending_plans)):
        materialized_count[0] = index + 1
        plan = pending_plans[index]
        if plan.strategy in {LoopStrategy.UNROLL, LoopStrategy.CONSTANT}:
            materialized_plans.append(plan)
            continue
        loop = plan.loop
        loop_data = graph.G.nodes[int(loop.node_id)]
        attributes = loop_data.setdefault("attributes", {})
        if attributes.get("loop_ports_materialized"):
            materialized_plans.append(plan)
            continue
        recursion_region_id = attributes.get("recursion_region_id")
        region_nodes = (
            tuple(
                int(node_id)
                for node_id, data in graph.G.nodes(data=True)
                if (
                    recursion_region_id is not None
                    and (data.get("attributes") or {}).get(
                        "recursion_region_id"
                    ) == recursion_region_id
                )
            )
            if recursion_region_id is not None
            else ()
        )
        carried_update_cone = {
            int(ancestor)
            for _name, _initial, updated in loop.carried_bindings
            if int(updated) in graph.G
            for ancestor in nx.ancestors(graph.G, int(updated))
        }
        owned_nodes = frozenset((
            int(loop.node_id),
            *map(int, loop.body_nodes),
            *region_nodes,
            *carried_update_cone,
            *(int(effect.effect_node_id) for effect in loop.state_effects),
        ))
        carried_results = {}
        for name, _initial, updated in loop.carried_bindings:
            result_id = add_port(
                "LoopResult",
                str(name),
                (
                    (int(updated), "value"),
                    (int(loop.node_id), "control"),
                ),
                {
                    "binding_name": str(name),
                    "loop_id": int(loop.node_id),
                    "result_kind": "carried",
                },
            )
            rewire_continuation(
                int(updated), result_id, owned_nodes, str(name),
            )
            insert_port_version(str(name), int(updated), result_id)
            carried_results[str(name)] = result_id
        for name, initial, continuation in loop.break_bindings:
            if str(name) in carried_results:
                continue
            result_id = add_port(
                "LoopResult",
                str(name),
                (
                    (int(continuation), "value"),
                    (int(loop.node_id), "control"),
                ),
                {
                    "binding_name": str(name),
                    "loop_id": int(loop.node_id),
                    "result_kind": "break_bound",
                    "initial_value_id": int(initial),
                },
            )
            rewire_continuation(
                int(continuation), result_id, owned_nodes, str(name),
            )
            insert_port_version(str(name), int(continuation), result_id)
            carried_results[str(name)] = result_id

        planned_iteration_outputs = []
        for output_index, output in enumerate(loop.iteration_outputs):
            collection_id = add_port(
                "LoopResult",
                f"iteration_output_{output_index}",
                (
                    (int(output.value_id), "value"),
                    (int(loop.node_id), "control"),
                ),
                {
                    "loop_id": int(loop.node_id),
                    "result_kind": "collection",
                    "materializer_node_id": int(
                        output.materializer_node_id
                    ),
                },
            )
            materializer = graph.G.nodes[
                int(output.materializer_node_id)
            ]
            materializer_attributes = dict(
                materializer.get("attributes") or {}
            )
            graph.G.nodes[collection_id]["attributes"].update({
                key: materializer_attributes[key]
                for key in ("aggregate_kind", "sequence_key_columns",
                            "sequence_column_count", "sequence_writable")
                if key in materializer_attributes
            })
            aggregate_kind = str(
                materializer_attributes.get("aggregate_kind") or ""
            )
            if aggregate_kind in {
                "list", "tuple", "dict", "set", "frozenset",
                "bytes", "bytearray",
            }:
                # The comprehension's LoopResult is the resident collection
                # that leaves the loop.  Its semantic class is declared by
                # the materializer's aggregate contract, not inferred from
                # a Python object or from the element dtype.
                from ..common.tensors.topological_reducer import (
                    _concord_source_value_class,
                    _source_numeric_scope,
                    node_identity_cell,
                )

                class_sources = tuple(filter(None, (
                    port_rows.get(int(collection_id)),
                    node_identity_cell(
                        graph, int(output.materializer_node_id),
                    ),
                )))
                _concord_source_value_class(
                    _source_numeric_scope(graph),
                    int(collection_id),
                    f"builtins.{aggregate_kind}",
                    source="retained comprehension aggregate result",
                    provenance=(
                        Derived(class_sources) if class_sources else None
                    ),
                )
            if loop.iterable_node is not None:
                graph.G.nodes[collection_id]["attributes"]["collection_iterable_value_id"] = int(loop.iterable_node)
            materializer_attributes.update({
                # A comprehension owns resident sequence storage.  Its
                # elements are collected by the retained producer loop; it
                # is not a frozen closure aggregate whose members can be
                # enumerated as loop-source identities.
                "producer_kind": "sequence_materialization",
                "materialized_source_value_ids": (collection_id,),
                "collection_owner_id": collection_id,
            })
            materializer["attributes"] = materializer_attributes
            # A carried binding rewires its continuation onto the LoopResult
            # port; a collection output did not, so a reduction such as
            # ``any(... for ...)`` kept consuming the comprehension node --
            # which the loop no longer produces.  The loop published every
            # element into the collection and the reduction read an unrelated
            # anonymous slot.  The collection port is the value that leaves
            # this loop, so the continuation must name it.
            rewire_continuation(
                int(output.materializer_node_id),
                collection_id,
                owned_nodes,
            )
            # The same move supersedes the materializer in every binding
            # history that names it (a returned slot's ``result_0`` among
            # them): the history entry is the version the port now carries,
            # not a second value beside it.
            for superseded_name, superseded_versions in identities.items():
                if int(output.materializer_node_id) in superseded_versions:
                    superseded_versions[:] = [
                        collection_id
                        if int(version) == int(output.materializer_node_id)
                        else version
                        for version in superseded_versions
                    ]
                    post_port_version(superseded_name, collection_id)
            # ``sorted(<comprehension>)``: the reducer could not post the
            # sort contract, because the sort's source is this loop's
            # collection and that identity is minted here (it supersedes
            # the comprehension).  The call carries the contract's policy and
            # key; this is the one place the final source is known, so the
            # one contract is posted here: destination = the sorted call,
            # source = the collection port.
            from .concordance_declarations import (
                SOURCE_SORT_CONTRACT, SourceSortContract,
            )
            from ..common.tensors.topological_reducer import (
                _source_numeric_scope as _sort_scope,
                node_identity_cell as _sort_identity_cell,
            )

            for sort_call_id, sort_call in tuple(graph.G.nodes(data=True)):
                sort_attributes = sort_call.get("attributes") or {}
                pending = sort_attributes.get("source_sort_contract_pending")
                if pending is None or not any(
                    int(parent) == int(collection_id) and str(role) == "arg:0"
                    for parent, role in sort_call.get("parents") or ()
                ):
                    continue
                sort_cell = book.post(
                    SOURCE_SORT_CONTRACT,
                    (_sort_scope(graph), int(sort_call_id)),
                    SourceSortContract(
                        pending["argument_kind"],
                        tuple(pending["argument_value_ids"]),
                        pending["key_column"], pending["reverse"],
                        int(sort_call_id), "sorted", pending["policy"],
                        int(collection_id),
                    ),
                    stage=LOOP_COMPOSER,
                    provenance=Derived(tuple(filter(None, (
                        port_rows.get(int(collection_id)),
                        _sort_identity_cell(graph, int(sort_call_id)),
                    )))),
                    mode=Mode.CONCORD,
                )
                sort_attributes["source_sort_contract_row"] = sort_cell.row
                del sort_attributes["source_sort_contract_pending"]
            planned_iteration_outputs.append(LoopIterationOutput(
                value_id=int(output.value_id),
                result_value_id=collection_id,
                materializer_node_id=int(output.materializer_node_id),
            ))

        effects = []
        for effect in loop.state_effects:
            if effect.mode in {
                LoopStateEffectMode.SEQUENCE_MUTATION,
                LoopStateEffectMode.MAPPING_MUTATION,
            }:
                # The sequence descriptor points at caller-owned arena,
                # length and status cells.  append/add/extend mutate those
                # cells in place, so manufacturing a LoopStatePort here
                # falsely turns the mutation into a value-carried update
                # with no producer in the retained loop body.
                effects.append({
                    "state_name": str(effect.state_name),
                    "operator": str(effect.operator),
                    "effect_mode": effect.mode.value,
                    "sequence_policy": effect.sequence_policy,
                    "argument_kind": effect.argument_kind,
                    "source_contract_cell": effect.source_contract_cell,
                    "state_input_id": int(effect.state_input_id),
                    "effect_node_id": int(effect.effect_node_id),
                    "state_output_id": None,
                    "loop_result_id": None,
                    "argument_value_ids": tuple(
                        map(int, effect.argument_value_ids)
                    ),
                })
                continue
            aggregate_leaves: tuple[int, ...] = ()
            if effect.argument_value_ids:
                argument_id = int(effect.argument_value_ids[0])
                if argument_id in graph.G:
                    argument_attributes = (
                        graph.G.nodes[argument_id].get("attributes") or {}
                    )
                    if (
                        argument_attributes.get("producer_kind")
                        == "aggregate"
                    ):
                        aggregate_leaves = tuple(map(
                            int,
                            argument_attributes.get(
                                "aggregate_leaf_value_ids",
                                (),
                            ),
                        ))
            if aggregate_leaves:
                aggregate_consumers = tuple(
                    int(node_id)
                    for node_id, data in graph.G.nodes(data=True)
                    if int(node_id) not in owned_nodes
                    and any(
                        int(parent) == int(effect.state_input_id)
                        for parent, _role in (
                            data.get("parents") or ()
                        )
                    )
                )
                result_ids = []
                for path_index, leaf_id in enumerate(aggregate_leaves):
                    state_port = add_port(
                        "LoopStatePort",
                        (
                            f"{effect.state_name}."
                            f"{path_index}.{effect.operator}"
                        ),
                        (
                            (int(effect.state_input_id), "state"),
                            (int(effect.effect_node_id), "effect"),
                        ),
                        {
                            "binding_name": str(effect.state_name),
                            "operator": str(effect.operator),
                            "loop_id": int(loop.node_id),
                            "aggregate_path": (int(path_index),),
                        },
                    )
                    result_id = add_port(
                        "LoopResult",
                        f"{effect.state_name}.{path_index}",
                        (
                            (state_port, "value"),
                            (int(loop.node_id), "control"),
                        ),
                        {
                            "binding_name": str(effect.state_name),
                            "loop_id": int(loop.node_id),
                            "result_kind": "state_leaf",
                            "aggregate_path": (int(path_index),),
                        },
                    )
                    result_ids.append(result_id)
                    effects.append({
                        "state_name": str(effect.state_name),
                        "operator": str(effect.operator),
                        "effect_mode": effect.mode.value,
                        "state_input_id": int(effect.state_input_id),
                        "effect_node_id": int(effect.effect_node_id),
                        "state_output_id": state_port,
                        "loop_result_id": result_id,
                        "argument_value_ids": (int(leaf_id),),
                    })
                for consumer_id in aggregate_consumers:
                    consumer = graph.G.nodes[consumer_id]
                    from ..common.tensors.topological_reducer import (
                        _set_operands,
                    )

                    _set_operands(graph, consumer_id, [
                        *(
                            (int(parent), role)
                            for parent, role in (
                                consumer.get("parents") or ()
                            )
                            if int(parent) != int(effect.state_input_id)
                        ),
                        *(
                            (int(result_id), f"arg{index}")
                            for index, result_id in enumerate(result_ids)
                        ),
                    ], cause=_LOOP_MATERIALIZER)
                    consumer_attributes = dict(
                        consumer.get("attributes") or {}
                    )
                    consumer_attributes["materialization_kind"] = (
                        "retained_loop_aggregate"
                    )
                    consumer_attributes["materialized_value_ids"] = tuple(
                        result_ids
                    )
                    consumer_attributes["loop_aggregate_axis"] = 0
                    consumer["attributes"] = consumer_attributes
                if int(effect.state_input_id) in set(graph.roots):
                    aggregate_id = add_port(
                        "LoopAggregateResult",
                        str(effect.state_name),
                        tuple(
                            (int(result_id), f"arg{index}")
                            for index, result_id in enumerate(result_ids)
                        ),
                        {
                            "binding_name": str(effect.state_name),
                            "materialization_kind": (
                                "retained_loop_aggregate"
                            ),
                            "materialized_value_ids": tuple(result_ids),
                            "loop_aggregate_axis": 0,
                        },
                    )
                    graph.roots = [
                        aggregate_id
                        if int(root) == int(effect.state_input_id)
                        else int(root)
                        for root in graph.roots
                    ]
                    identities.setdefault(
                        str(effect.state_name), []
                    ).append(aggregate_id)
                    post_port_version(str(effect.state_name), aggregate_id)
                continue
            state_port = add_port(
                "LoopStatePort",
                f"{effect.state_name}.{effect.operator}",
                (
                    (int(effect.state_input_id), "state"),
                    (int(effect.effect_node_id), "effect"),
                ),
                {
                    "binding_name": str(effect.state_name),
                    "operator": str(effect.operator),
                    "loop_id": int(loop.node_id),
                },
            )
            result_id = add_port(
                "LoopResult",
                str(effect.state_name),
                (
                    (state_port, "value"),
                    (int(loop.node_id), "control"),
                ),
                {
                    "binding_name": str(effect.state_name),
                    "loop_id": int(loop.node_id),
                    "result_kind": "state",
                },
            )
            rewire_continuation(
                int(effect.state_input_id),
                result_id,
                owned_nodes | {state_port},
            )
            identities.setdefault(
                str(effect.state_name), []
            ).append(result_id)
            post_port_version(str(effect.state_name), result_id)
            effects.append({
                "state_name": str(effect.state_name),
                "operator": str(effect.operator),
                "effect_mode": effect.mode.value,
                "sequence_policy": effect.sequence_policy,
                "argument_kind": effect.argument_kind,
                "source_contract_cell": effect.source_contract_cell,
                "state_input_id": int(effect.state_input_id),
                "effect_node_id": int(effect.effect_node_id),
                "state_output_id": state_port,
                "loop_result_id": result_id,
                "argument_value_ids": tuple(
                    map(int, effect.argument_value_ids)
                ),
            })
        if effects:
            attributes["loop_state_effects"] = tuple(effects)
        attributes["loop_carried_updated_ids"] = tuple(
            int(updated) for _name, _initial, updated in loop.carried_bindings
        )
        attributes["loop_result_ports"] = {
            **carried_results,
            **{
                str(effect["state_name"]): int(effect["loop_result_id"])
                for effect in effects
                if effect["loop_result_id"] is not None
            },
        }
        attributes["loop_ports_materialized"] = True
        planned_effects = tuple(
            LoopStateEffect(
                state_name=str(effect["state_name"]),
                operator=str(effect["operator"]),
                state_input_id=int(effect["state_input_id"]),
                effect_node_id=int(effect["effect_node_id"]),
                state_output_id=(
                    None
                    if effect["state_output_id"] is None
                    else int(effect["state_output_id"])
                ),
                loop_result_id=(
                    None
                    if effect["loop_result_id"] is None
                    else int(effect["loop_result_id"])
                ),
                argument_value_ids=tuple(
                    map(int, effect["argument_value_ids"])
                ),
                mode=LoopStateEffectMode(
                    effect.get("effect_mode", "opaque")
                ),
                sequence_policy=effect.get("sequence_policy"),
                argument_kind=str(effect.get("argument_kind", "value")),
                source_contract_cell=effect.get("source_contract_cell"),
            )
            for effect in effects
        )
        planned_loop = replace(
            loop,
            state_effects=planned_effects,
            iteration_outputs=tuple(planned_iteration_outputs),
        )
        planned_semantic = (
            None
            if plan.semantic is None
            else replace(
                plan.semantic,
                state_effects=planned_effects,
                iteration_outputs=tuple(planned_iteration_outputs),
            )
        )
        materialized_plans.append(replace(
            plan,
            loop=planned_loop,
            semantic=planned_semantic,
        ))

    graph.G.graph["identity_table"] = {
        # Preserve binding versions, including a final merge aliased back to
        # an earlier value. Deduplicating it can make another arm current.
        name: tuple(map(int, value_ids))
        for name, value_ids in identities.items()
    }
    _rebuild_graph_edges(graph)
    return tuple(materialized_plans)


def _constant(graph: Any, node_id: int | None) -> tuple[bool, Any]:
    if node_id is None or node_id not in graph.G:
        return False, None
    data = graph.G.nodes[node_id]
    expression = data.get("expr_obj")
    if isinstance(expression, ast.Constant):
        return True, expression.value
    if "constant" in data:
        return True, data["constant"]
    attributes = data.get("attributes") or {}
    if "value" in attributes:
        return True, attributes["value"]
    return False, None


def _trip_count(start: Any, stop: Any, step: Any) -> int | None:
    if not all(isinstance(value, int) for value in (start, stop, step)):
        return None
    if step == 0:
        return None
    return len(range(start, stop, step))


def _static_iterable_expression(
    expression: ast.AST | None,
    specializations: dict[str, object],
    known_value: Any = None,
) -> tuple[object, ...] | None:
    """Evaluate structural iterable syntax from compiler-known literals only.

    ``known_value(member)`` -> ``(known, value)`` reads the value the graph
    already settled for a sub-expression (a specialized formal's constant
    node), so nested iterables see what the outer graph knows.
    """

    def resolve(node: ast.AST):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in specializations:
            return specializations[node.id]
        if isinstance(node, ast.Name) and known_value is not None:
            known, value = known_value(node)
            if known:
                return value
        if isinstance(node, ast.Attribute) and not node.attr.startswith("_"):
            base = resolve(node.value)
            try:
                return getattr(base, node.attr)
            except AttributeError as error:
                # A statically-resolved base can be a real None (the base
                # expression's own constant-propagated value at this point
                # in the traced code, not a compiler artifact) -- that is
                # exactly "not a compiler-known iterable literal" here, not
                # a crash. Re-raising as ValueError keeps this function's
                # own contract: every non-resolvable expression fails the
                # same way, regardless of which branch decided it couldn't.
                raise ValueError(str(error)) from error
        if isinstance(node, (ast.Tuple, ast.List)):
            values = [resolve(item) for item in node.elts]
            return tuple(values) if isinstance(node, ast.Tuple) else values
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"range", "enumerate", "zip"}
        ):
            args = [resolve(argument) for argument in node.args]
            keywords = {
                keyword.arg: resolve(keyword.value)
                for keyword in node.keywords
                if keyword.arg is not None
            }
            constructor = {
                "range": range,
                "enumerate": enumerate,
                "zip": zip,
            }[node.func.id]
            return constructor(*args, **keywords)
        # Program: ``for b in tuple(sorted({float(v) for v in bounds if
        # lo < float(v) < hi})):`` with ``bounds`` specialized to ``()``
        # (dt_controller's ``run_superstep``).  Wrong record: the
        # comprehension and the ``tuple(sorted(...))`` around it were not
        # structural iterable syntax here, so the loop had no static trip
        # count although it provably runs zero times.  Rule: an ordering or
        # sequence constructor of a known iterable is known, and a
        # comprehension whose first generator ranges over a known-empty
        # iterable is empty (its element and predicates never run).
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"tuple", "list", "sorted", "reversed", "set", "frozenset"}
            and len(node.args) == 1
            and not node.keywords
            and not isinstance(node.args[0], ast.Starred)
        ):
            argument = resolve(node.args[0])
            if node.func.id in {"set", "frozenset"} and len(tuple(argument)):
                # A non-empty set's iteration order is not source order.
                raise ValueError("a non-empty set is no ordered literal")
            return {
                "tuple": tuple, "list": list, "sorted": sorted,
                "reversed": lambda items: tuple(reversed(tuple(items))),
                "set": lambda items: (), "frozenset": lambda items: (),
            }[node.func.id](argument)
        if (
            isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp))
            and node.generators
            and not node.generators[0].is_async
        ):
            if not len(tuple(resolve(node.generators[0].iter))):
                return ()
            raise ValueError("a non-empty comprehension is no literal here")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"items", "keys", "values"}
            and not node.args
            and not node.keywords
        ):
            owner = resolve(node.func.value)
            if isinstance(owner, Mapping):
                return getattr(owner, node.func.attr)()
        raise ValueError("expression is not a compiler-known iterable literal")

    if expression is None:
        return None
    try:
        value = resolve(expression)
        if isinstance(value, (str, bytes, bytearray)):
            return None
        return tuple(value)
    except (TypeError, ValueError):
        return None


def _static_predicate_expression(
    expression: ast.AST,
    environment: dict[str, object],
) -> bool:
    """Evaluate a comprehension predicate from source-known scalar values."""

    def resolve(node: ast.AST):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in environment:
            return environment[node.id]
        if isinstance(node, ast.UnaryOp):
            value = resolve(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BoolOp):
            values = [bool(resolve(value)) for value in node.values]
            return (
                all(values)
                if isinstance(node.op, ast.And)
                else any(values)
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left = resolve(node.left)
            right = resolve(node.comparators[0])
            operation = node.ops[0]
            if isinstance(operation, ast.Eq):
                return left == right
            if isinstance(operation, ast.NotEq):
                return left != right
            if isinstance(operation, ast.Lt):
                return left < right
            if isinstance(operation, ast.LtE):
                return left <= right
            if isinstance(operation, ast.Gt):
                return left > right
            if isinstance(operation, ast.GtE):
                return left >= right
        raise ValueError("predicate is not source-static")

    return bool(resolve(expression))


class LoopComposer:
    """Classify ProcessGraph loops for one backend deployment planner."""

    def __init__(self, capabilities: LoopBackendCapabilities):
        self.capabilities = capabilities

    def describe(self, graph: Any, node_id: int) -> LoopDescriptor:
        data = graph.G.nodes[node_id]
        expression = data.get("expr_obj")
        if not isinstance(
            expression,
            (ast.For, ast.While, ast.comprehension),
        ):
            raise TypeError(f"node {node_id} is not a ProcessGraph loop")
        attributes = data.get("attributes") or {}
        parents = tuple(data.get("parents") or ())
        by_role: dict[str, list[int]] = {}
        for parent, role in parents:
            by_role.setdefault(str(role), []).append(parent)

        source_type = type(expression).__name__
        target = str(attributes.get("target", ""))
        if isinstance(expression, (ast.For, ast.comprehension)):
            target = target or ast.unparse(expression.target)
        iterator_kind = str(
            attributes.get(
                "iterator_kind",
                "while" if isinstance(expression, ast.While) else "iterable",
            )
        )
        if (
            isinstance(expression, (ast.For, ast.comprehension))
            and iterator_kind == "arithmetic_sequence"
        ):
            # Arithmetic iteration is a source fact established below from an
            # actual ``range(...)`` AST.  Discovery metadata is not allowed to
            # relabel an arbitrary iterable as a numeric range.
            iterator_kind = "iterable"
        body_nodes = tuple(
            by_role.get("body", ())
            or by_role.get("generators", ())
        )
        expression_nodes = {
            id(node_data.get("expr_obj")): candidate
            for candidate, node_data in graph.G.nodes(data=True)
            if node_data.get("expr_obj") is not None
        }
        signature_nodes: dict[tuple[Any, ...], int] | None = None

        def ast_signature(member: ast.AST) -> tuple[Any, ...]:
            return (
                type(member),
                getattr(member, "lineno", None),
                getattr(member, "col_offset", None),
                getattr(member, "end_lineno", None),
                getattr(member, "end_col_offset", None),
                ast.dump(member, include_attributes=False),
            )

        def graph_node_for_ast(member: ast.AST) -> int | None:
            nonlocal signature_nodes
            direct = expression_nodes.get(id(member))
            if direct is not None:
                return int(direct)
            if signature_nodes is None:
                signature_nodes = {}
                for candidate, node_data in graph.G.nodes(data=True):
                    candidate_expression = node_data.get("expr_obj")
                    if not isinstance(candidate_expression, ast.AST):
                        continue
                    signature = ast_signature(candidate_expression)
                    signature_nodes[signature] = min(
                        int(candidate),
                        signature_nodes.get(signature, int(candidate)),
                    )
            matched = signature_nodes.get(ast_signature(member))
            if matched is not None:
                return matched
            # Lexical normalization materializes Name/GetAttr values without
            # retaining a raw ``expr_obj`` on those synthetic nodes. Recover
            # them from their canonical identity and receiver edge rather than
            # requiring an AST object that intentionally no longer exists.
            if isinstance(member, ast.Name):
                history = tuple(
                    (graph.G.graph.get("identity_table") or {}).get(
                        member.id, ()
                    )
                )
                for candidate in reversed(history):
                    if int(candidate) in graph.G:
                        return int(candidate)
                candidates = [
                    int(candidate)
                    for candidate, node_data in graph.G.nodes(data=True)
                    if (
                        (node_data.get("attributes") or {}).get(
                            "binding_name"
                        ) == member.id
                        or node_data.get("label") == member.id
                    )
                ]
                return min(candidates) if candidates else None
            if isinstance(member, ast.Attribute):
                receiver = graph_node_for_ast(member.value)
                candidates = [
                    int(candidate)
                    for candidate, node_data in graph.G.nodes(data=True)
                    if node_data.get("type") == "GetAttr"
                    and (node_data.get("attributes") or {}).get(
                        "attribute"
                    ) == member.attr
                    and (
                        receiver is None
                        or any(
                            int(parent) == int(receiver)
                            for parent, role in (
                                node_data.get("parents") or ()
                            )
                            if str(role) in {"value", "object", "operand"}
                        )
                    )
                ]
                return min(candidates) if candidates else None
            return None

        loop_controls: list[tuple[str, int, int | None, bool]] = []
        control_sites: list[tuple[
            int, str, tuple[tuple[int, bool], ...],
            tuple[tuple[tuple[int, int], int], ...], bool,
        ]] = []
        loop_break_sites = dict(
            (graph.G.nodes[int(node_id)].get("attributes") or {})
            .get("loop_break_sites") or {}
        ) if int(node_id) in graph.G else {}
        # A later specialization prunes dead bindings.  A site VALUE that no
        # longer exists names a binding nothing reads, so its pair is
        # dropped.  A pre-loop identity may be pruned while still valid: a
        # parameter's Input node has no consumer once the loop reads only
        # the port, yet the identity table still declares it.
        declared_identity_ids = {
            int(value_id)
            for history in (graph.G.graph.get("identity_table") or {}).values()
            for value_id in history
        }

        def live_site_pair(initial: int, value: int) -> bool:
            return int(value) in graph.G and (
                int(initial) in graph.G or int(initial) in declared_identity_ids
            )
        # (position hint, guard chain, per-slot value ids, (site cell, span)):
        # every ``return <value>`` in this loop's body, whatever its nesting,
        # one entry per authored return site.
        return_controls: list[tuple[
            int | None, tuple[tuple[int, bool], ...], tuple[int | None, ...],
            tuple[Any, tuple[int, int, int, int] | None],
        ]] = []
        return_slot_values = dict(
            graph.G.graph.get("return_slot_values") or {}
        )

        def return_site_is_unreachable(site_cell: Any) -> bool:
            if site_cell is None:
                return False
            from .concordance_declarations import (
                RETURN_SITE_SLOT, RETURN_SITE_UNREACHABLE,
            )
            from .identity_concordance import Unresolved, current_identity_book

            scope = graph.G.graph.get("lexical_read_scope")
            book = current_identity_book()
            page = book.pages.get(RETURN_SITE_SLOT.name)
            if scope is None or page is None:
                return False
            rows = tuple(
                row for row in page.scope_rows(tuple(scope))
                if row[1] == site_cell
            )
            if not rows:
                return False
            return all(
                isinstance(fact := page.latest(row), Unresolved)
                and fact.reason == RETURN_SITE_UNREACHABLE
                for row in rows
            )

        def terminal_return_expressions(
            statements: Iterable[ast.stmt],
        ) -> set[int]:
            statements = tuple(statements)
            if not statements:
                return set()
            terminal = statements[-1]
            if isinstance(terminal, ast.Return):
                return {id(terminal)}
            if isinstance(terminal, ast.If):
                return {
                    *terminal_return_expressions(terminal.body),
                    *terminal_return_expressions(terminal.orelse),
                }
            return set()

        loop_statements = (
            tuple(expression.body)
            if isinstance(expression, (ast.For, ast.While, ast.AsyncFor))
            else ()
        )
        terminal_return_ids = terminal_return_expressions(loop_statements)
        for candidate in ast.walk(expression):
            if isinstance(candidate, ast.If):
                terminal_return_ids.update(
                    terminal_return_expressions(candidate.body)
                )
                terminal_return_ids.update(
                    terminal_return_expressions(candidate.orelse)
                )

        def collect_loop_controls(
            statements: Iterable[ast.stmt],
            guard: tuple[int, bool] | None = None,
            chain: tuple[tuple[int, bool], ...] = (),
            arm: bool = False,
        ) -> None:
            statements = list(statements)
            for statement in statements:
                if isinstance(statement, (ast.For, ast.While, ast.AsyncFor)):
                    # Its break/continue edges belong to the nested loop.
                    continue
                if isinstance(statement, (ast.Break, ast.Continue)):
                    statement_id = graph_node_for_ast(statement)
                    action = (
                        "break" if isinstance(statement, ast.Break)
                        else "continue"
                    )
                    if statement_id is not None:
                        loop_controls.append((
                            action,
                            statement_id,
                            None if guard is None else guard[0],
                            True if guard is None else guard[1],
                        ))
                        from .loop_site_facts import site_values as read_site_values
                        site_values, _site_cell = read_site_values(graph, statement_id, int(node_id))
                        control_sites.append((
                            int(statement_id),
                            action,
                            tuple(chain),
                            # A later specialization prunes dead bindings;
                            # an id that no longer exists names a value
                            # nothing reads, so its pair is dropped here
                            # (the builder applies the same filter).
                            tuple(sorted(
                                ((int(initial), int(updated)), int(value))
                                for (initial, updated), value
                                in site_values.items()
                                if live_site_pair(initial, value)
                            )),
                            # The enclosing ``if`` arm's source line span when
                            # this statement ends that arm; whether the arm
                            # OWNS the site is settled at body assembly,
                            # where the body regions are known.
                            (
                                (
                                    min(
                                        int(getattr(item, "lineno", -1))
                                        for item in statements
                                    ),
                                    max(
                                        int(getattr(
                                            item, "end_lineno",
                                            getattr(item, "lineno", -1),
                                        ))
                                        for item in statements
                                    ),
                                )
                                if arm and statement is statements[-1]
                                else None
                            ),
                        ))
                    continue
                if isinstance(statement, ast.Return) and statement.value is not None:
                    returned = statement.value
                    site_cell = return_site_cell_for(graph, returned)
                    # Program: the int64 `offsets` span makes the
                    # `not isinstance(offset, int) or isinstance(offset,
                    # bool)` return in `validate_batch_envelope` impossible.
                    # The structural fold revises that site's slot rows to
                    # RETURN_SITE_UNREACHABLE while the retained loop still
                    # owns its source AST. Do not rebuild a loop return edge
                    # for a site the authoritative page has retired.
                    if return_site_is_unreachable(site_cell):
                        continue
                    return_value_id = graph_node_for_ast(statement.value)
                    slot_values = return_slot_values.get((
                        int(getattr(returned, "lineno", -1)),
                        int(getattr(returned, "col_offset", -1)),
                        int(getattr(returned, "end_lineno", -1)),
                        int(getattr(returned, "end_col_offset", -1)),
                    ))
                    if return_value_id is None and slot_values is not None:
                        # Tuple containers can disappear during structural
                        # reduction while their exact return-slot receipt and
                        # element expressions remain. Keep the function exit,
                        # anchored at a surviving element; assembly below
                        # waits for every element before taking that edge.
                        return_value_id = next((
                            int(value_id) for value_id in reversed(slot_values)
                            if value_id is not None and int(value_id) in graph.G
                        ), None)
                        if return_value_id is None:
                            # ``return ()`` (TUPLE container, zero slots, in
                            # ``-> tuple[int, ...]`` or the ``return ()`` arm
                            # of ``-> ... | None``): no element survives, so
                            # the hint is the site cell's own VALUE_ID, read
                            # through the page's declared row shape.  Same
                            # rule as glsl ``arm_return_control``.
                            from .identity_concordance import RowFieldKind
                            site_cell = return_site_cell_for(graph, returned)
                            return_value_id = next((
                                int(item) for declared, item in zip(
                                    site_cell.page.row_fields, site_cell.row)
                                if declared.kind is RowFieldKind.VALUE_ID
                                and isinstance(item, int)
                                and int(item) in graph.G
                            ), None) if site_cell is not None else None
                    if slot_values is not None:
                        # The site is the return CONSTRUCT: its cell on the
                        # book (the ``return_site_*`` rows' key) and its
                        # span.  Every authored return is its own site even
                        # when several return one value (``return m`` three
                        # times); the value node is only a position hint.
                        return_controls.append((
                            None if return_value_id is None
                            else int(return_value_id),
                            tuple(chain),
                            tuple(slot_values),
                            (
                                site_cell,
                                return_site_span(returned),
                            ),
                        ))
                    condition_id = (
                        graph_node_for_ast(expression.test)
                        if isinstance(expression, ast.While) else None
                    )
                    condition_is_true = False
                    if condition_id is not None:
                        known, condition_value = _constant(graph, condition_id)
                        condition_is_true = bool(known and condition_value is True)
                    # A return from an unconditional loop whose value is the
                    # callable's sole public root is a terminal loop exit. It
                    # may branch to the function epilogue without executing a
                    # distinct post-loop authored path.  A return that already
                    # has its return control (``slot_values``) leaves through
                    # function_exit on that control; a loop exit beside it
                    # would make while_exit reachable with no return value.
                    if (
                        condition_is_true
                        and slot_values is None
                        and id(statement) in terminal_return_ids
                        and return_value_id is not None
                        and tuple(map(int, graph.roots)) == (int(return_value_id),)
                    ):
                        loop_controls.append((
                            "loop-return",
                            int(return_value_id),
                            None if guard is None else guard[0],
                            True if guard is None else guard[1],
                        ))
                    continue
                if isinstance(statement, ast.If):
                    predicate_id = graph_node_for_ast(statement.test)
                    if predicate_id is None:
                        # Specialization can remove the predicate and dead arm
                        # while retaining the source AST and return-slot ledger.
                        # A shared live slot does not resurrect that dead return.
                        # Consult only explicit specialization values, never
                        # Python defaults or symbolic numeric placeholders.
                        environment = {
                            name: value for name, value in (
                                graph.G.graph.get("planner_specializations") or {}
                            ).items()
                            if value is None or type(value) in {bool, int, float, str}
                        }
                        try:
                            selected = _static_predicate_expression(
                                statement.test, environment,
                            )
                        except (ValueError, TypeError):
                            pass
                        else:
                            collect_loop_controls(
                                statement.body if selected else statement.orelse,
                                guard, chain, arm=True,
                            )
                            continue
                    next_true = (
                        guard if predicate_id is None
                        else (int(predicate_id), True)
                    )
                    next_false = (
                        guard if predicate_id is None
                        else (int(predicate_id), False)
                    )
                    # ``guard`` keeps the innermost predicate only (the
                    # legacy break/continue contract); ``chain`` keeps every
                    # enclosing predicate outermost-first so a control two
                    # ``if``s deep is guarded by both.
                    true_chain = (
                        chain if predicate_id is None
                        else (*chain, (int(predicate_id), True))
                    )
                    false_chain = (
                        chain if predicate_id is None
                        else (*chain, (int(predicate_id), False))
                    )
                    collect_loop_controls(
                        statement.body, next_true, true_chain, arm=True,
                    )
                    collect_loop_controls(
                        statement.orelse, next_false, false_chain, arm=True,
                    )
                    continue
                for field in ("body", "orelse", "finalbody"):
                    nested = getattr(statement, field, None)
                    if isinstance(nested, list):
                        collect_loop_controls(nested, guard, chain)

        if isinstance(expression, (ast.For, ast.While)):
            collect_loop_controls(expression.body)
        # A range is control structure, not an opaque iterable value.  Some
        # ingested graphs retain only the ``iterable`` edge on the loop node;
        # recover the exact range-argument nodes from the already-ingested AST
        # identities so dynamic bounds remain graph dependencies rather than
        # becoming a fabricated ``u_control_None``.
        iterator_expression = (
            expression.iter
            if isinstance(expression, (ast.For, ast.comprehension))
            else None
        )
        if (
            isinstance(iterator_expression, ast.Call)
            and isinstance(iterator_expression.func, ast.Name)
            and iterator_expression.func.id == "range"
            and 1 <= len(iterator_expression.args) <= 3
        ):
            iterator_kind = "arithmetic_sequence"
            argument_ids = tuple(
                graph_node_for_ast(argument)
                for argument in iterator_expression.args
            )
            if all(node is not None for node in argument_ids):
                if len(argument_ids) == 1:
                    by_role["stop"] = [argument_ids[0]]
                else:
                    by_role["start"] = [argument_ids[0]]
                    by_role["stop"] = [argument_ids[1]]
                    if len(argument_ids) == 3:
                        by_role["step"] = [argument_ids[2]]
        if isinstance(expression, (ast.For, ast.While)):
            # Reduction may preserve structurally identical AST nodes without
            # preserving their Python object identity.  Use the same
            # identity-or-source-signature lookup used for iterator bounds so
            # an evaporated loop owns (and removes/clones) its complete body,
            # rather than leaving reads of its induction variable behind as
            # impossible external inputs.
            ast_body_nodes = tuple(
                member_node
                for statement in expression.body
                for member in ast.walk(statement)
                if (member_node := graph_node_for_ast(member)) is not None
            )
            body_nodes = tuple(dict.fromkeys((
                *body_nodes,
                *ast_body_nodes,
            )))
            # ``graph_node_for_ast(Name)`` may resolve a load in this body to
            # the value defined before the loop.  That value is a captured
            # dependency, not loop-owned work.  Keeping it in ``body_nodes``
            # makes sequential loops which exchange a value appear to overlap
            # lexically and can assign both controls to one numerical region.
            # Retain only nodes whose authored source span is inside the loop
            # body, plus the loop's target bindings (which are synthetic and
            # intentionally have no source span).
            body_lines = tuple(
                (
                    int(getattr(statement, "lineno", -1)),
                    int(getattr(
                        statement,
                        "end_lineno",
                        getattr(statement, "lineno", -1),
                    )),
                )
                for statement in expression.body
                if getattr(statement, "lineno", None) is not None
            )
            target_value_ids = frozenset(map(
                int,
                (attributes.get("loop_target_bindings") or {}).values(),
            ))

            def is_lexical_body_node(candidate: int) -> bool:
                candidate = int(candidate)
                if candidate in target_value_ids:
                    return True
                if candidate not in graph.G:
                    return False
                source_span = graph.G.nodes[candidate].get("source_span") or {}
                line = source_span.get("line")
                if line is None:
                    candidate_expression = graph.G.nodes[candidate].get(
                        "expr_obj"
                    )
                    line = getattr(candidate_expression, "lineno", None)
                if line is None:
                    return False
                line = int(line)
                return any(start <= line <= end for start, end in body_lines)

            # A synthesized effect node (the ``SetAttr`` minted for
            # ``obj.field += v`` in the body) has no authored AST member, so
            # ``graph_node_for_ast`` never proposes it as a candidate -- yet
            # it IS the body's work and carries the writing statement's
            # span. Left unowned, port materialization rewires the loop's
            # own effect chain onto its own result port and closes a cycle
            # through the loop (the 13-node SCC measured by
            # tools/audit_ancestry_retained_loop_graph.py). Admit every
            # node the lexical test itself accepts, not only the ones an
            # AST walk happened to reach.
            body_nodes = tuple(dict.fromkeys((
                *body_nodes,
                *(
                    int(candidate)
                    for candidate, candidate_data in graph.G.nodes(data=True)
                    if candidate_data.get("expr_obj") is None
                    and (candidate_data.get("source_span") or {}).get("line")
                    is not None
                ),
            )))
            body_nodes = tuple(
                candidate
                for candidate in body_nodes
                if is_lexical_body_node(candidate)
            )
        elif not body_nodes and isinstance(expression, ast.comprehension):
            comprehension_owners = tuple(
                successor
                for successor in graph.G.successors(node_id)
                if isinstance(
                    graph.G.nodes[successor].get("expr_obj"),
                    (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
                )
            )
            element_roots = tuple(
                parent
                for successor in comprehension_owners
                for parent, role in (
                    graph.G.nodes[successor].get("parents") or ()
                )
                if str(role) in {"elt", "key", "value"}
            )
            # The element expression *is* the comprehension's body, and a
            # ``for`` statement claims its whole body subtree.  Claiming only
            # the element's root node left every operand below it -- a cast, a
            # mapping lookup, an arithmetic step -- outside the loop, where it
            # bound the target's pre-loop value and the loop's own projected
            # load was left with no consumer.  Walk the authored element and
            # filter conditions the same way ``ast.For`` walks its statements.
            authored_members = [
                member
                for successor in comprehension_owners
                for field in ("elt", "key", "value")
                if (
                    owner_expression := getattr(
                        graph.G.nodes[successor].get("expr_obj"), field, None
                    )
                ) is not None
                for member in ast.walk(owner_expression)
            ]
            authored_members.extend(
                member
                for condition in expression.ifs
                for member in ast.walk(condition)
            )
            comprehension_target_bindings = {
                str(name): int(value_id)
                for name, value_id in (
                    attributes.get("loop_target_bindings") or {}
                ).items()
            }

            def comprehension_graph_node(member: ast.AST) -> int | None:
                # The reducer removes a comprehension target's authored Name
                # node after binding it.  The generic Name fallback then sees
                # the function-wide identity history and can select a later
                # same-spelled assignment.  In
                # ``{name: index for index, name in ...}`` followed by
                # ``index = node_index[name]``, that made the later lookup part
                # of the comprehension body and gave two sibling loops the
                # same scheduled region.  The generator already carries the
                # exact scoped source/value correlation; consume it here.
                if (
                    isinstance(member, ast.Name)
                    and member.id in comprehension_target_bindings
                ):
                    return comprehension_target_bindings[member.id]
                return graph_node_for_ast(member)

            element_nodes = tuple(dict.fromkeys(
                member_node
                for member in authored_members
                if (
                    member_node := comprehension_graph_node(member)
                ) is not None
            ))
            # A load resolved inside the element may name a value defined
            # before the comprehension -- the mapping being looked up, a bound
            # constant.  Those are captured dependencies the planner is right
            # to evaluate once.  Only work that reaches the loop's own target
            # is loop-owned, so keep exactly what descends from a target
            # binding, plus the element roots themselves.
            target_value_ids = frozenset(map(
                int,
                (attributes.get("loop_target_bindings") or {}).values(),
            ))
            target_dependents: set[int] = set()
            pending = [
                target_id
                for target_id in target_value_ids
                if target_id in graph.G
            ]
            while pending:
                current = pending.pop()
                for successor in graph.G.successors(current):
                    successor = int(successor)
                    if successor in target_dependents:
                        continue
                    target_dependents.add(successor)
                    pending.append(successor)
            # Lowered expressions can contribute nodes with no authored AST
            # occurrence of their own. Their exact dependencies still place
            # them in the expression body of this comprehension.
            element_dependencies = {
                int(member)
                for root in element_roots
                for member in nx.ancestors(graph.G, int(root))
            }
            body_nodes = tuple(dict.fromkeys((
                *element_roots,
                *(member for member in element_nodes if int(member) in target_dependents),
                *sorted(element_dependencies & target_dependents),
            )))
        if body_nodes:
            original_position = {
                int(member): position
                for position, member in enumerate(body_nodes)
            }

            def body_order(member: int):
                member_expression = graph.G.nodes[member].get("expr_obj")
                return (
                    getattr(member_expression, "lineno", float("inf")),
                    getattr(member_expression, "col_offset", float("inf")),
                    original_position.get(int(member), len(original_position)),
                    int(member),
                )

            body_graph = graph.G.subgraph(tuple(dict.fromkeys(body_nodes)))
            try:
                body_nodes = tuple(
                    int(member)
                    for member in nx.lexicographical_topological_sort(
                        body_graph,
                        key=body_order,
                    )
                )
            except nx.NetworkXUnfeasible as error:
                raise ValueError(
                    f"loop {node_id} has a cyclic single-iteration body; "
                    "loop-carried dependencies must cross explicit ports"
                ) from error
        condition_nodes = tuple(
            by_role.get("ifs", ())
            or by_role.get("test", ())
        )
        iterable_node = next(
            iter(by_role.get("iterable", ()) or by_role.get("iter", ())),
            None,
        )
        if iterable_node is None and iterator_expression is not None:
            # Lexical reduction can retain the loop and the iterable
            # expression as separate nodes while dropping their redundant raw
            # AST parent edge. Recover the already-ingested value by the same
            # identity/signature rule used for range arguments and loop bodies;
            # this is the authored iterable, not a captured trip-count guess.
            recovered_iterable = graph_node_for_ast(iterator_expression)
            if recovered_iterable is not None and recovered_iterable in graph.G:
                iterable_node = int(recovered_iterable)

        def resident_sequence(value_id: int) -> bool:
            """Prove a loop iterable owns repository sequence storage."""

            data = graph.G.nodes.get(int(value_id), {})
            data_attributes = data.get("attributes") or {}
            if data_attributes.get("aggregate_kind") in {
                "list", "set", "tuple", "bytes", "bytearray", "dict",
            }:
                return True
            # A value used as another authored loop's iterable already owns
            # the resident sequence domain for that loop.  A nested tail such
            # as ``for other in items[index + 1:]`` must therefore remain a
            # view of ``items`` with an adjusted start, not become a second
            # physical collection merely because the value came from a call.
            # The iterable edge is the proof; no operation name or captured
            # Python value participates in this decision.
            if any(
                int(candidate) != int(node_id)
                and isinstance(candidate_data.get("expr_obj"), (
                    ast.For, ast.comprehension,
                ))
                and any(
                    int(parent) == int(value_id)
                    and str(role) in {"iterable", "iter"}
                    for parent, role in candidate_data.get("parents") or ()
                )
                for candidate, candidate_data in graph.G.nodes(data=True)
            ):
                return True
            if str(data.get("type") or data.get("op") or "").casefold() != "getattr":
                return False
            field_name = str(data_attributes.get("attribute") or "")
            receiver_id = next((
                int(parent)
                for parent, role in data.get("parents") or ()
                if str(role) in {"value", "object", "base", "receiver"}
                and int(parent) in graph.G
            ), None)
            if receiver_id is None:
                return False
            receiver = graph.G.nodes[receiver_id]
            if str(receiver.get("type") or receiver.get("op") or "").casefold() not in {
                "indexed", "load",
            }:
                return False
            row_sequence_id = next((
                int(parent)
                for parent, role in receiver.get("parents") or ()
                if str(role) == "base" and int(parent) in graph.G
            ), None)
            if row_sequence_id is None:
                return False
            identities = graph.G.graph.get("identity_table") or {}
            binding = next((
                str(name)
                for name, history in identities.items()
                if row_sequence_id in set(map(int, history))
            ), None)
            from ..transmogrifier.graph.node_special_cases import (
                function_type_annotations,
            )

            annotation = (
                None if binding is None
                else function_type_annotations(graph.G.graph).get(binding)
            )
            try:
                authored = ast.parse(str(annotation), mode="eval").body
            except SyntaxError:
                return False
            if not isinstance(authored, ast.Subscript):
                return False
            element = authored.slice
            record_name = (
                element.id if isinstance(element, ast.Name)
                else element.attr if isinstance(element, ast.Attribute)
                else ""
            )
            records = dict(
                (graph.G.graph.get("program_abi") or {}).get("records") or {}
            )
            matches = tuple(
                record
                for identity, record in records.items()
                if str(identity) == str(record_name)
                or str(identity).rsplit(".", 1)[-1] == str(record_name)
                or str(record.get("identity") or "").rsplit(".", 1)[-1]
                == str(record_name)
            )
            if len(matches) != 1:
                return False
            field = dict(matches[0].get("fields") or {}).get(field_name)
            return bool(
                isinstance(field, Mapping)
                and str(field.get("storage") or "") == "table"
            )

        resident_tail_start: int | str | None = None
        resident_tail_domain_nodes: tuple[int, ...] = ()
        if (
            iterator_kind != "arithmetic_sequence"
            and iterable_node is not None
            and isinstance(iterator_expression, ast.Subscript)
            and isinstance(iterator_expression.slice, ast.Slice)
            and iterator_expression.slice.upper is None
            and (
                iterator_expression.slice.step is None
                or isinstance(iterator_expression.slice.step, ast.Constant)
                and iterator_expression.slice.step.value == 1
            )
        ):
            indexed = graph.G.nodes[int(iterable_node)]
            base_id = next((
                int(parent)
                for parent, role in indexed.get("parents") or ()
                if str(role) == "base" and int(parent) in graph.G
            ), None)
            slice_id = next((
                int(parent)
                for parent, role in indexed.get("parents") or ()
                if str(role) == "index" and int(parent) in graph.G
                and isinstance(
                    graph.G.nodes[int(parent)].get("expr_obj"), ast.Slice,
                )
            ), None)
            lower = iterator_expression.slice.lower
            lower_value: int | str | None = 0 if lower is None else (
                int(lower.value)
                if isinstance(lower, ast.Constant)
                and isinstance(lower.value, int)
                and not isinstance(lower.value, bool)
                else None
            )
            if lower_value is None and slice_id is not None:
                lower_id = next((
                    int(parent)
                    for parent, role in (
                        graph.G.nodes[slice_id].get("parents") or ()
                    )
                    if str(role) == "lower" and int(parent) in graph.G
                ), None)
                if lower_id is not None:
                    lower_value = "value_" + str(int(
                        graph.G.nodes[lower_id].get("value_id", lower_id)
                    ))
            if (
                lower_value is not None
                and (
                    not isinstance(lower_value, int)
                    or lower_value >= 0
                )
                and base_id is not None
                and resident_sequence(base_id)
            ):
                resident_tail_domain_nodes = tuple(dict.fromkeys((
                    int(iterable_node),
                    *(
                        int(parent)
                        for parent, _role in indexed.get("parents") or ()
                        if int(parent) in graph.G and int(parent) != int(base_id)
                    ),
                )))
                iterable_node = int(base_id)
                resident_tail_start = lower_value

        # Numeric bounds belong only to source arithmetic sequences.  Graph
        # ingestion may annotate an ordinary iterable loop with the iteration
        # observed while discovering the program (often ``stop=1`` for one
        # captured visit).  Treating that observation as a bound compiles an
        # execution instance, drops the iterable binding, and severs every
        # aggregate element/field identity.  A non-range loop is bounded by its
        # iterable identity or by a source-static iterable—never by discovery
        # values.
        if iterator_kind == "arithmetic_sequence":
            start = attributes.get("start")
            stop = attributes.get("stop")
            step = attributes.get("step")
        else:
            start = 0 if resident_tail_start is None else resident_tail_start
            stop = None
            step = 1
        if iterator_kind == "arithmetic_sequence":
            for role, default in (
                ("start", 0),
                ("stop", None),
                ("step", 1),
            ):
                nodes = by_role.get(role, ())
                if nodes:
                    known, value = _constant(graph, nodes[0])
                    if known:
                        if role == "start":
                            start = value
                        elif role == "stop":
                            stop = value
                        else:
                            step = value
                elif role == "start" and start is None:
                    start = default
                elif role == "step" and step is None:
                    step = default

        iterable_constant = None
        count = _trip_count(start, stop, step)
        if count is None and iterator_kind != "arithmetic_sequence":
            def known_value(member):
                known, value = _constant(graph, graph_node_for_ast(member))
                return (known and value is not None), value

            iterable_constant = _static_iterable_expression(
                iterator_expression,
                dict(graph.G.graph.get("planner_specializations") or {}),
                known_value=known_value,
            )
            # ``for b in boundary_values`` reads a name; its iterable node
            # holds the bound expression (``tuple(sorted({...}))``).
            bound_expression = (
                graph.G.nodes[int(iterable_node)].get("expr_obj")
                if iterable_node is not None and int(iterable_node) in graph.G
                else None
            )
            if (
                iterable_constant is None
                and isinstance(bound_expression, ast.AST)
                and bound_expression is not iterator_expression
            ):
                iterable_constant = _static_iterable_expression(
                    bound_expression,
                    dict(graph.G.graph.get("planner_specializations") or {}),
                    known_value=known_value,
                )
            if iterable_constant is not None:
                count = len(iterable_constant)
        if (
            count is None
            and iterator_kind != "arithmetic_sequence"
            and isinstance(iterator_expression, (ast.Tuple, ast.List))
        ):
            try:
                literal_iterable = ast.literal_eval(iterator_expression)
            except (ValueError, TypeError):
                literal_iterable = None
            if isinstance(literal_iterable, (tuple, list)):
                iterable_constant = tuple(literal_iterable)
                count = len(iterable_constant)
        if count is None and iterator_kind == "iterable" and isinstance(
            expression, ast.For
        ):
            member_leaves = aggregate_member_iterable(
                graph, iterable_node, expression.target,
            )
            if member_leaves is not None:
                count = len(member_leaves)
        if count is None and iterable_node is not None:
            known, iterable = _constant(graph, iterable_node)
            if known and isinstance(iterable, (tuple, list, range)):
                count = len(iterable)
                iterable_constant = tuple(iterable)

        if (
            count is not None
            and iterator_kind != "arithmetic_sequence"
            and iterable_node is not None
        ):
            # Program: rows = []; rows.append(pair); out = [x for x in rows].
            # The bound display proved zero trips and evaporation retired
            # both operands of the comprehension. A static domain needs the
            # contents at iteration, including order. Use the same collection
            # identities as structural folding for every source of a bound.
            from .glsl_deployment_strategy import _mutated_sequence_node_ids

            if int(iterable_node) in _mutated_sequence_node_ids(graph.G):
                count = None
                iterable_constant = None

        yield_nodes = tuple(
            sorted(
                expression_nodes[id(member)]
                for statement in (
                    expression.body
                    if isinstance(expression, (ast.For, ast.While))
                    else ()
                )
                for member in ast.walk(statement)
                if isinstance(member, (ast.Yield, ast.YieldFrom))
                and id(member) in expression_nodes
            )
        )
        state_effects = tuple(dict.fromkeys(
            LoopStateEffect(
                state_name=str(effect["state_name"]),
                operator=str(effect["operator"]),
                state_input_id=int(effect["state_input_id"]),
                effect_node_id=int(effect["effect_node_id"]),
                state_output_id=(
                    None
                    if effect.get("state_output_id") is None
                    else int(effect["state_output_id"])
                ),
                loop_result_id=(
                    None
                    if effect.get("loop_result_id") is None
                    else int(effect["loop_result_id"])
                ),
                argument_value_ids=tuple(
                    int(value_id)
                    for value_id in effect["argument_value_ids"]
                ),
                mode=LoopStateEffectMode(
                    effect.get("effect_mode", "opaque")
                ),
                sequence_policy=effect.get("sequence_policy"),
                argument_kind=str(effect.get("argument_kind", "value")),
                source_contract_cell=effect.get("source_contract_cell"),
            )
            for effect in attributes.get("loop_state_effects", ())
        ))
        iteration_outputs = tuple(dict.fromkeys(
            LoopIterationOutput(
                value_id=int(output["value_id"]),
                result_value_id=int(output["result_value_id"]),
                materializer_node_id=int(
                    output["materializer_node_id"]
                ),
            )
            for output in attributes.get("loop_iteration_outputs", ())
        ))
        if not iteration_outputs and isinstance(expression, ast.comprehension):
            from .source_bytes_join import byte_join_cell

            # A generator expression is itself the materializer when its
            # consumer is a reduction such as any/all/sum or receives it via
            # starred arguments.  Collection comprehensions and tuple/list
            # calls publish an explicit materializer in the reducer; this is
            # the general finite-generator fallback.
            generator_owner = next((
                int(successor)
                for successor in graph.G.successors(int(node_id))
                if isinstance(
                    graph.G.nodes[int(successor)].get("expr_obj"),
                    ast.GeneratorExp,
                )
                and any(
                    int(parent) == int(node_id)
                    and str(role) == "generators"
                    for parent, role in (
                        graph.G.nodes[int(successor)].get("parents") or ()
                    )
                )
            ), None)
            if generator_owner is not None:
                element_id = next((
                    int(parent)
                    for parent, role in (
                        graph.G.nodes[generator_owner].get("parents") or ()
                    )
                    if str(role) == "elt"
                ), None)
                # A declared byte join consumes this yield in place. There
                # is no intermediate scalar arena for the generator itself.
                consumed = any(
                    effect.source_contract_cell is not None
                    and effect.argument_value_ids == (element_id,)
                    and effect.source_contract_cell == byte_join_cell(
                        graph, effect.state_input_id,
                    )
                    for effect in state_effects
                )
                if element_id is not None and not consumed:
                    iteration_outputs = (LoopIterationOutput(
                        value_id=element_id,
                        result_value_id=generator_owner,
                        materializer_node_id=generator_owner,
                    ),)
        publication_nodes = tuple(
            (
                int(yield_id),
                next(
                    int(parent)
                    for parent, role in (
                        graph.G.nodes[yield_id].get("parents") or ()
                    )
                    if str(role) == "value"
                ),
                None,
            )
            for yield_id in yield_nodes
        )
        target_bindings = dict(
            attributes.get("loop_target_bindings") or {}
        )

        def lexical_target_names(target_node: ast.AST) -> tuple[str, ...]:
            if isinstance(target_node, ast.Name):
                return (target_node.id,)
            if isinstance(target_node, (ast.Tuple, ast.List)):
                return tuple(
                    name
                    for element in target_node.elts
                    for name in lexical_target_names(element)
                )
            return ()

        ordered_target_names = (
            lexical_target_names(expression.target)
            if isinstance(expression, (ast.For, ast.comprehension))
            else tuple(target_bindings)
        )

        def lexical_target_paths(
            target_node: ast.AST, prefix: tuple[int, ...] = (),
        ) -> dict[str, tuple[int, ...]]:
            if isinstance(target_node, ast.Name):
                return {target_node.id: prefix}
            paths: dict[str, tuple[int, ...]] = {}
            if isinstance(target_node, (ast.Tuple, ast.List)):
                for index, element in enumerate(target_node.elts):
                    paths.update(lexical_target_paths(element, (*prefix, index)))
            return paths

        target_name_paths = (
            lexical_target_paths(expression.target)
            if isinstance(expression, (ast.For, ast.comprehension))
            else {}
        )
        if (
            iterable_constant is not None
            and isinstance(expression, ast.comprehension)
            and expression.ifs
            and ordered_target_names
        ):
            filtered = []
            specializations = dict(
                graph.G.graph.get("planner_specializations") or {}
            )
            for item in iterable_constant:
                values = dict(_destructure_loop_target(
                    expression.target, item
                ))
                environment = {
                    **specializations,
                    **{
                        name: values[name]
                        for name in ordered_target_names
                    },
                }
                try:
                    accepted = all(
                        _static_predicate_expression(
                            predicate,
                            environment,
                        )
                        for predicate in expression.ifs
                    )
                except ValueError:
                    accepted = True
                if accepted:
                    filtered.append(item)
            iterable_constant = tuple(filtered)
            count = len(iterable_constant)

        return LoopDescriptor(
            node_id=int(node_id),
            source_type=source_type,
            target=target,
            iterator_kind=iterator_kind,
            body_nodes=body_nodes,
            condition_nodes=condition_nodes,
            break_nodes=tuple(
                (node_id, predicate_id, expect_true)
                for kind, node_id, predicate_id, expect_true in loop_controls
                if kind == "break"
            ),
            continue_nodes=tuple(
                (node_id, predicate_id, expect_true)
                for kind, node_id, predicate_id, expect_true in loop_controls
                if kind == "continue"
            ),
            return_nodes=tuple(
                (node_id, predicate_id, expect_true)
                for kind, node_id, predicate_id, expect_true in loop_controls
                if kind == "loop-return"
            ),
            return_controls=tuple(return_controls),
            control_sites=tuple(control_sites),
            break_bindings=tuple(sorted(
                (str(name), int(binding[0]), int(binding[1]))
                for name, binding in (
                    attributes.get("loop_break_bindings") or {}
                ).items()
                if live_site_pair(binding[0], binding[1])
            )),
            target_bindings=tuple(
                (
                    str(name),
                    int(target_bindings[name]),
                )
                for name in ordered_target_names
                if name in target_bindings
            ),
            target_paths=tuple(
                tuple(target_name_paths.get(name, (index,)))
                for index, name in enumerate(
                    name for name in ordered_target_names
                    if name in target_bindings
                )
            ),
            carried_bindings=tuple(
                sorted(
                    (
                        str(name),
                        int(binding[0]),
                        int(binding[1]),
                    )
                    for name, binding in (
                        attributes.get("loop_carried_bindings") or {}
                    ).items()
                )
            ),
            start=start,
            stop=stop,
            step=step,
            start_node=(
                next(iter(by_role.get("start", ())), None)
                if iterator_kind == "arithmetic_sequence"
                else None
            ),
            stop_node=(
                next(iter(by_role.get("stop", ())), None)
                if iterator_kind == "arithmetic_sequence"
                else None
            ),
            step_node=(
                next(iter(by_role.get("step", ())), None)
                if iterator_kind == "arithmetic_sequence"
                else None
            ),
            iterable_node=iterable_node,
            domain_node_ids=resident_tail_domain_nodes,
            iterable_constant=iterable_constant,
            trip_count=count,
            yield_nodes=yield_nodes,
            publication_nodes=publication_nodes,
            state_effects=state_effects,
            iteration_outputs=iteration_outputs,
            backpressured_output=bool(publication_nodes),
        )

    def plan(
        self, loop: LoopDescriptor, *, nesting_depth: int = 0,
        graph: Any = None,
    ) -> LoopPlan:
        from .work_contract import active_contract
        depth_limit = active_contract().loops.unroll_depth
        if loop.trip_count == 0:
            return LoopPlan(
                loop,
                LoopStrategy.CONSTANT,
                "the loop has no iterations",
            )
        if (
            (depth_limit is None or nesting_depth < depth_limit)
            and loop.trip_count is not None
            and loop.trip_count <= self.capabilities.unroll_limit
            and all(
                effect.mode
                is LoopStateEffectMode.INDEXED_PUBLICATION
                or local_append_publication(graph, loop, effect) is not None
                for effect in loop.state_effects
            )
        ):
            return LoopPlan(
                loop,
                LoopStrategy.UNROLL,
                "the static trip count fits the backend unroll limit",
            )
        if (
            loop.iterator_kind == "while"
            and self.capabilities.native_while
        ):
            return LoopPlan(
                loop,
                LoopStrategy.NATIVE_SOURCE,
                "the backend can retain this while loop in compiled source",
            )
        if self.capabilities.native_for and (
            loop.trip_count is not None
            or self.capabilities.dynamic_bounds
        ):
            return LoopPlan(
                loop,
                LoopStrategy.NATIVE_SOURCE,
                "the backend can retain this iteration in compiled source",
            )
        if self.capabilities.kpn:
            return LoopPlan(
                loop,
                LoopStrategy.KPN,
                "the backend delegates unresolved loop control to a KPN",
            )
        return LoopPlan(
            loop,
            LoopStrategy.DISPATCH,
            "the loop requires planner-coordinated dispatches",
        )

    def discover(self, graph: Any) -> tuple[LoopPlan, ...]:
        """Discover and select loop realizations without constructing loop IR."""

        if not graph.G.graph.get("canonical_value_ids"):
            raise ValueError(
                "loop discovery requires canonical value IDs and specialization"
            )
        plans = []
        for node_id, data in graph.G.nodes(data=True):
            if isinstance(
                data.get("expr_obj"),
                (ast.For, ast.While, ast.comprehension),
            ):
                descriptor = self.describe(graph, node_id)
                plans.append(self.plan(descriptor, graph=graph))

        from .work_contract import active_contract
        depth_limit = active_contract().loops.unroll_depth
        if depth_limit is not None:
            plans = [self.plan(plan.loop, nesting_depth=sum(
                int(plan.loop.node_id) in owner.loop.body_nodes
                for owner in plans if owner is not plan), graph=graph)
                for plan in plans]

        # Realization decisions form a hierarchy.  A multi-carried loop is a
        # coordinated recurrence: its whole (initial, updated) vector must
        # advance on one backedge.  That semantic-preservation requirement
        # outranks the optional unroll identity, and it closes over lexical
        # owners because evaporating an owner would also erase its retained
        # child control.  Only loops outside this closure remain eligible for
        # low-priority unrolling.
        nested_loop_ids = {
            int(candidate.loop.node_id)
            for owner in plans
            for candidate in plans
            if (
                int(candidate.loop.node_id) != int(owner.loop.node_id)
                and int(candidate.loop.node_id) in set(map(
                    int, owner.loop.body_nodes,
                ))
            )
        }
        # A loop that provably runs zero times (``loops_never_iterate``) has
        # no authored control or recurrence to preserve: its body never
        # runs.  It keeps its ``CONSTANT`` plan and evaporates.
        protected = {
            int(plan.loop.node_id)
            for plan in plans
            if not loops_never_iterate(graph, (plan,)) and (
                _source_loop_control_work(graph, plan.loop) is not None
                or len(plan.loop.carried_bindings) > 1
                or (
                    plan.loop.carried_bindings
                    and int(plan.loop.node_id) in nested_loop_ids
                )
            )
        }
        changed = True
        while changed:
            changed = False
            for plan in plans:
                loop_id = int(plan.loop.node_id)
                if loop_id in protected:
                    continue
                if protected.intersection(map(int, plan.loop.body_nodes)):
                    protected.add(loop_id)
                    changed = True

        def preserve(plan: LoopPlan) -> LoopPlan:
            if int(plan.loop.node_id) not in protected:
                return plan
            if (
                plan.loop.iterator_kind == "while"
                and self.capabilities.native_while
            ) or (
                plan.loop.iterator_kind != "while"
                and self.capabilities.native_for
            ):
                strategy = LoopStrategy.NATIVE_SOURCE
            elif self.capabilities.kpn:
                strategy = LoopStrategy.KPN
            else:
                strategy = LoopStrategy.DISPATCH
            return replace(
                plan,
                strategy=strategy,
                reason=(
                    "authored control/effect or coordinated recurrence preservation "
                    "outranks loop unrolling"
                ),
            )

        return tuple(preserve(plan) for plan in plans)

    def materialize_semantic_ir(
        self,
        graph: Any,
        plans: Iterable[LoopPlan],
    ) -> tuple[LoopPlan, ...]:
        """Build exactly one semantic IR for each retained loop."""

        if not graph.G.graph.get("canonical_value_ids"):
            raise ValueError(
                "semantic loop IR requires canonical value IDs"
            )
        plans = tuple(plans)
        duplicate = tuple(
            int(plan.loop.node_id)
            for plan in plans
            if plan.semantic is not None
        )
        if duplicate:
            raise ValueError(
                "semantic loop IR already exists for retained loops "
                f"{duplicate!r}"
            )
        return tuple(
            replace(plan, semantic=self._semantic_loop(graph, plan))
            for plan in plans
        )

    def compose(self, graph: Any) -> tuple[LoopPlan, ...]:
        """Compatibility API for callers that need semantic retained-loop IR."""

        return self.materialize_semantic_ir(graph, self.discover(graph))

    def _semantic_loop(self, graph: Any, plan: LoopPlan) -> SemanticLoop:
        """Translate discovered structure into the shared configurable IR."""

        loop = plan.loop
        realization = {
            LoopStrategy.UNROLL: LoopRealization.UNROLL,
            LoopStrategy.NATIVE_SOURCE: LoopRealization.NATIVE,
            LoopStrategy.KPN: LoopRealization.KPN,
            LoopStrategy.DISPATCH: LoopRealization.DISPATCH,
            LoopStrategy.CONSTANT: LoopRealization.UNROLL,
        }[plan.strategy]
        if loop.iterator_kind == "arithmetic_sequence":
            kind = LoopDomainKind.RANGE
            domain = RangeDomain(
                LoopValue(loop.start_node, loop.start),
                LoopValue(loop.stop_node, loop.stop),
                LoopValue(loop.step_node, loop.step),
            )
        elif loop.source_type == "While":
            if len(loop.condition_nodes) != 1:
                raise ValueError(
                    f"while loop {loop.node_id} needs one condition value"
                )
            kind = LoopDomainKind.CONDITION
            domain = ConditionDomain(int(loop.condition_nodes[0]))
        else:
            if loop.iterable_node is None:
                loop_data = graph.G.nodes[int(loop.node_id)]
                loop_expression = loop_data.get("expr_obj")
                try:
                    source = ast.unparse(loop_expression)
                except Exception:  # noqa: BLE001 -- diagnostic only
                    source = repr(loop_expression)
                raise ValueError(
                    f"iterable loop {loop.node_id} has no iterable value; "
                    f"source={source!r}; "
                    f"parents={tuple(loop_data.get('parents') or ())!r}; "
                    f"attributes={dict(loop_data.get('attributes') or {})!r}"
                )
            kind = LoopDomainKind.ITERABLE
            access = (
                IterableAccess.STATIC
                if loop.iterable_constant is not None
                else IterableAccess.RESIDENT
            )
            source_value_ids: tuple[int, ...] = ()
            iterable_data = graph.G.nodes[int(loop.iterable_node)]
            iterable_expression = iterable_data.get("expr_obj")
            # Program: ``xs = [7, 9, 11]; xs.append(n); for x in list(xs):
            # t = t * 10 + x``.  Wrong record: every materialization was a
            # closure aggregate whose members are its arguments, so the loop
            # ran once per ARGUMENT (once, over ``xs`` itself) and returned
            # 7 (silent, C and LLVM).  Rule: ``list(s)``/``tuple(s)`` of a
            # sequence is a recorded snapshot -- a resident copy of ``s``'s
            # rows -- and is iterated as the resident sequence it is.
            from .resident_sequence_materialization import (
                _source_sequence_snapshots,
            )

            snapshot_ids = {
                int(mutation.sequence_value_id)
                for mutation in _source_sequence_snapshots(graph.G)
            }
            if isinstance(iterable_expression, ast.GeneratorExp):
                access = IterableAccess.GENERATOR
            elif int(loop.iterable_node) in snapshot_ids:
                access = IterableAccess.RESIDENT
            elif (
                (iterable_data.get("attributes") or {}).get("producer_kind")
                in {
                    "loop_materialization",
                    "aggregate_materialization",
                }
            ):
                argument_ids = tuple(map(
                    int,
                    (iterable_data.get("attributes") or {}).get(
                        "materialized_source_value_ids",
                        (),
                    ),
                ))
                if not argument_ids:
                    argument_ids = tuple(
                        int(parent)
                        for parent, role in (
                            iterable_data.get("parents") or ()
                        )
                        if str(role).startswith("arg:")
                    )
                access = IterableAccess.CLOSURE_AGGREGATE
                source_value_ids = argument_ids
            domain = IterableDomain(
                LoopValue(
                    int(loop.iterable_node),
                    loop.iterable_constant,
                ),
                loop.target_bindings,
                access,
                source_value_ids,
            )
        body = set(loop.body_nodes)
        captures = tuple(sorted({
            int(parent)
            for node_id in body
            if node_id in graph.G
            for parent, _role in (
                graph.G.nodes[node_id].get("parents") or ()
            )
            if parent not in body
        }))
        body_closure = PlanClosure(
            name=f"loop_{loop.node_id}_body",
            captures=captures,
            items=tuple(
                PlanLine.create(
                    str(
                        graph.G.nodes[node_id].get("op")
                        or graph.G.nodes[node_id].get("type")
                        or "node"
                    ),
                    inputs=tuple(
                        parent
                        for parent, _role in (
                            graph.G.nodes[node_id].get("parents") or ()
                        )
                    ),
                    outputs=(node_id,),
                )
                for node_id in loop.body_nodes
                if node_id in graph.G
            ),
        )
        return SemanticLoop(
            loop_id=loop.node_id,
            domain_kind=kind,
            domain=domain,
            body_node_ids=loop.body_nodes,
            body_closure=body_closure,
            carried=tuple(
                LoopCarriedState(name, initial, updated)
                for name, initial, updated in loop.carried_bindings
            ),
            state_effects=loop.state_effects,
            iteration_outputs=loop.iteration_outputs,
            effects=LoopEffects(
                break_value_ids=tuple(
                    predicate_id
                    for _node_id, predicate_id, _expect_true
                    in loop.break_nodes
                    if predicate_id is not None
                ) + tuple(
                    predicate_id
                    for _node_id, predicate_id, _expect_true
                    in loop.return_nodes
                    if predicate_id is not None
                ),
                continue_value_ids=tuple(
                    predicate_id
                    for _node_id, predicate_id, _expect_true
                    in loop.continue_nodes
                    if predicate_id is not None
                ),
                yield_value_ids=tuple(
                    value_id
                    for _statement_id, value_id, _count_id
                    in loop.publication_nodes
                )
            ),
            policy=LoopPolicy(
                realization=realization,
                unroll_limit=self.capabilities.unroll_limit,
                backpressure=loop.backpressured_output,
                allow_parallel_iterations=(
                    not loop.carried_bindings
                    and not loop.backpressured_output
                    and bool(
                        loop.state_effects or loop.iteration_outputs
                    )
                    and all(
                        effect.mode
                        is LoopStateEffectMode.INDEXED_PUBLICATION
                        and effect.loop_result_id is not None
                        for effect in loop.state_effects
                    )
                ),
            ),
        )


def analyze_shader_loop_reductions(
    graph: Any,
    plans: Iterable[LoopPlan],
    region_nodes: Iterable[Iterable[int]],
) -> tuple[LoopShaderReduction, ...]:
    """Classify loops after shader compartmentalization.

    This is deliberately a second planner pass.  Loop discovery alone cannot
    decide whether retaining a loop in backend source is profitable or legal;
    that decision needs the actual deployment regions.  The pass records
    blockers instead of silently falling back to a CPU iteration loop.
    """

    plans = tuple(plans)
    regions = tuple(tuple(nodes) for nodes in region_nodes)
    recursion_regions = tuple(
        RecursionRegion(
            region_id=int(region_id),
            kind=str(record["kind"]),
            lower_as=str(record["lower_as"]),
            members=tuple(map(int, record["members"])),
            control_ir=bool(record.get("control_ir", True)),
            control_members=tuple(map(
                int, record.get("control_members", ())
            )),
            incoming=tuple(record.get("incoming", ())),
            outgoing=tuple(record.get("outgoing", ())),
            feedback=tuple(record.get("feedback", ())),
        )
        for region_id, record in sorted(
            (graph.G.graph.get("recursion_table") or {}).items()
        )
    )
    # ``ast.Try`` is deliberately absent here.  A Try node is ordinary,
    # already-evaluable dataflow -- ``topological_reducer.py``'s ``ast.Try``
    # reduction resolves a name whose branches disagree straight to the
    # Try node's own id (mirroring how an ``ast.If``'s differing branches
    # become a ``Phi``), and ``evaluate_node``'s own ``ast.Try`` handling
    # already knows how to run body/handlers and return whichever arm's
    # value applies.  What remains forbidden is control divergence with no
    # such resolution: ``raise`` has no continuation value to merge, and
    # ``with``/``async with``/``await`` have no reduction at all yet.
    forbidden = (
        ast.Raise,
        ast.With,
        ast.AsyncWith,
        ast.Await,
    )
    reductions = []
    identity_table = graph.G.graph.get("identity_table") or {}
    nodes_by_value = {
        int(data.get("value_id", node_id)): data
        for node_id, data in graph.G.nodes(data=True)
    }
    node_ids_by_value = {
        int(data.get("value_id", node_id)): int(node_id)
        for node_id, data in graph.G.nodes(data=True)
    }

    def expanded_row_arguments(value_ids: Iterable[int]) -> tuple[int, ...]:
        """Expose fixed aggregate leaves as sequence row columns."""

        from .concordance_declarations import (
            SOURCE_AGGREGATE_LAYOUT,
            SourceAggregateLayout,
        )
        from .identity_concordance import current_identity_book

        aggregate_scope = graph.G.graph.get("source_aggregate_layout_scope")
        aggregate_page = current_identity_book().page(
            SOURCE_AGGREGATE_LAYOUT
        )
        expanded: list[int] = []
        for value_id in map(int, value_ids):
            data = nodes_by_value.get(value_id, {})
            attributes = data.get("attributes") or {}
            leaf_ids = tuple(map(
                int, attributes.get("aggregate_leaf_value_ids", ())
            ))
            layout = (
                None if aggregate_scope is None else
                aggregate_page.latest((aggregate_scope, int(value_id)))
            )
            if not leaf_ids and isinstance(layout, SourceAggregateLayout):
                if str(layout.aggregate_kind) == "tuple":
                    leaf_ids = tuple(
                        int(member.value_id) for member in layout.members
                    )
            if (
                attributes.get("aggregate_kind") == "tuple"
                or isinstance(layout, SourceAggregateLayout)
                and str(layout.aggregate_kind) == "tuple"
            ) and leaf_ids:
                expanded.extend(leaf_ids)
            else:
                expanded.append(value_id)
        return tuple(expanded)
    planner_constants = dict(
        graph.G.graph.get("planner_specializations") or {}
    )

    def specialized_input_value(data: Mapping[str, Any]) -> object | None:
        attributes = data.get("attributes") or {}
        name = str(attributes.get("binding_name") or data.get("label") or "")
        value = planner_constants.get(name)
        return value if isinstance(value, (bool, int, float)) else None

    def control_scalar_expression(
        node_id: int | None,
        visiting: frozenset[int] = frozenset(),
    ) -> tuple[str, tuple[int, ...]]:
        """Lower a scalar bound expression to control source and root inputs."""

        if node_id is None:
            raise ValueError("control expression has no node")
        node_id = int(node_id)
        if node_id in visiting:
            return f"u_control_{node_id}", (node_id,)
        data = graph.G.nodes[node_id]
        value = data.get("constant")
        if value is None:
            value = (data.get("attributes") or {}).get("value")
        if isinstance(value, (bool, int, float)):
            return repr(value), ()
        if (
            data.get("type") == "Input"
            and (data.get("attributes") or {}).get("binding_kind")
            == "parameter"
        ):
            specialized = specialized_input_value(data)
            if specialized is not None:
                return repr(specialized), ()
            return f"u_control_{node_id}", (node_id,)

        parents = tuple(data.get("parents") or ())
        # A counted loop can use len(points) as its bound when points is a
        # declared tensor span.  The builtin call's result is not a root
        # scalar: read the span's existing iterable extent in the preheader.
        # Other len() receivers keep their incumbent control binding.
        attributes = data.get("attributes") or {}
        identity_program = attributes.get("python_identity_program") or {}
        if (
            data.get("type") == "Call"
            and (
                attributes.get("extraction_identity") == "builtins.len"
                or (
                    attributes.get("python_replacement_kind") == "program"
                    and identity_program.get("kind") == "program"
                    and tuple(identity_program.get("identities") or ())
                    == ("builtins.len",))
            )
            and len(parents) == 2
        ):
            arguments = [
                int(parent) for parent, role in parents if role == "arg:0"
            ]
            if len(arguments) == 1:
                receiver_id = arguments[0]
                receiver = graph.G.nodes[receiver_id]
                receiver_attributes = receiver.get("attributes") or {}
                if (
                    receiver.get("type") == "Input"
                    and receiver_attributes.get("binding_kind") == "parameter"
                    and receiver_attributes.get("program_abi_storage") == "span"
                    and int(receiver_attributes.get("program_abi_rank") or 0) > 0
                ):
                    source_id = int(receiver.get("value_id", receiver_id))
                    return f"__iterable_extent_{source_id}__", ()
        binary = {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "mult": "*",
            "div": "/",
            "floordiv": "/",
            "mod": "%",
        }.get(str(data.get("op") or data.get("type")).lower())
        if binary is not None and len(parents) == 2:
            ordered = sorted(
                parents,
                key=lambda item: {
                    "lhs": 0,
                    "left": 0,
                    "rhs": 1,
                    "right": 1,
                }.get(str(item[1]), 2),
            )
            left, left_uniforms = control_scalar_expression(
                int(ordered[0][0]), visiting | {node_id}
            )
            right, right_uniforms = control_scalar_expression(
                int(ordered[1][0]), visiting | {node_id}
            )
            return (
                f"({left} {binary} {right})",
                tuple(dict.fromkeys((*left_uniforms, *right_uniforms))),
            )
        if (
            str(data.get("op") or data.get("type")).lower()
            in {"neg", "usub"}
            and len(parents) == 1
        ):
            operand, uniforms = control_scalar_expression(
                int(parents[0][0]), visiting | {node_id}
            )
            return f"(-{operand})", uniforms
        return f"u_control_{node_id}", (node_id,)

    carried_initial_value_ids = {
        int(initial)
        for planned_loop in plans
        for _name, initial, updated in planned_loop.loop.carried_bindings
        if int(initial) != int(updated)
    }

    def structured_control_expression(
        node_id: int,
        visiting: frozenset[int] = frozenset(),
        read: tuple | None = None,
        *, aggregate_truth: bool = True,
    ) -> ControlExpression | None:
        # ``read`` is the operand position this node is read at, so a
        # ``value`` leaf carries the key of its ``lexical_read_binding`` row
        # and the lowering resolves it by binding, never by the value id two
        # bindings may share.
        from ..common.tensors.topological_reducer import _operand_positions

        node_id = int(node_id)
        if node_id in visiting:
            return ControlExpression("value", value_id=node_id, read=read)
        # State-effect and aggregate records speak in deterministic SSA value
        # identities, while loop/control membership speaks in graph node
        # identities.  They often coincide, but topology reduction may remove
        # the original graph node while retaining its canonical value on a
        # replacement node. Resolve through the graph's explicit ``value_id``
        # correlation; never treat the old integer as an alias or remint it.
        resolved_node_id = (
            node_id
            if node_id in graph.G
            else node_ids_by_value.get(node_id)
        )
        if resolved_node_id is None:
            return ControlExpression("value", value_id=node_id, read=read)
        data = graph.G.nodes[int(resolved_node_id)]
        value_id = int(data.get("value_id", node_id))
        if read is not None:
            # The compiler's heap kernel computes ``size = size - 1`` in
            # its outer loop, then the inner loop tests ``child < size``.
            # Rebuilding the producer's Sub through that Name read made the
            # inner predicate claim the outer region, and dependency-atom
            # refinement sank ``replacement = heap[size]`` into the inner
            # body. Its post-loop use then had no zero-trip definition.
            # A lexical-read receipt already identifies the captured value:
            # read it here, not its producing expression at this new site.
            # An authored inline expression has no such binding receipt and
            # still expands recursively below.
            scope = graph.G.graph.get("lexical_read_scope")
            if scope is not None:
                from .identity_concordance import current_identity_book

                binding = current_identity_book().page("lexical_read_binding").latest(
                    (tuple(scope), *read)
                )
                if isinstance(binding, str):
                    return ControlExpression("value", value_id=value_id, read=read)
        if value_id in carried_initial_value_ids:
            return ControlExpression("value", value_id=value_id, read=read)
        known, literal = _constant(graph, int(resolved_node_id))
        # append((1.0, 2.0, (3.0,))) carries the nested row's data,
        # not bool((3.0,)). The graph already retained the exact constant.
        # Predicates still query aggregate length; data operands retain it.
        if not aggregate_truth and known and isinstance(literal, (tuple, list)):
            return ControlExpression("const", value_id=value_id, literal=literal)
        if known and isinstance(literal, (bool, int, float)):
            return ControlExpression(
                "const", value_id=value_id, literal=literal
            )
        expression = data.get("expr_obj")
        op = str(data.get("op") or data.get("type") or "").lower()
        parents = tuple(data.get("parents") or ())
        attributes = data.get("attributes") or {}
        if (
            attributes.get("producer_kind")
            in {"aggregate", "aggregate_materialization", "loop_materialization"}
        ):
            # Python aggregate truth is a storage query, not the aggregate
            # pointer re-used as a boolean value.  Retain it as explicit
            # control IR so the SSA lowerer reloads the mutable length at the
            # latch and produces the next while predicate.
            return ControlExpression(
                "sequence_nonempty",
                (ControlExpression("value", value_id=value_id, read=read),),
                value_id=value_id,
                literal=attributes.get("aggregate_kind") in {"dict", "set"},
            )
        if data.get("type") == "Input":
            specialized = specialized_input_value(data)
            if specialized is not None:
                return ControlExpression(
                    "const", value_id=value_id, literal=specialized
                )
            return ControlExpression("value", value_id=value_id, read=read)
        if isinstance(expression, ast.BoolOp):
            operator_name = "and" if isinstance(expression.op, ast.And) else "or"
            values = [
                structured_control_expression(
                    parent, visiting | {node_id},
                    (int(resolved_node_id), role, ordinal),
                )
                for role, ordinal, parent in sorted(
                    _operand_positions(parents),
                    key=lambda item: int(str(item[0]).split(":")[-1])
                    if str(item[0]).startswith("value:") else 0,
                )
                if str(role).startswith("value")
            ]
            if not values or any(value is None for value in values):
                return None
            result = values[0]
            for value in values[1:]:
                result = ControlExpression(
                    operator_name, (result, value), value_id=value_id
                )
            return result
        operation = {
            "add": "add", "sub": "sub", "mul": "mul",
            "div": "div", "truediv": "div",
            "less": "lt", "lt": "lt",
            "lessequal": "le", "less_equal": "le", "le": "le",
            "greater": "gt", "gt": "gt",
            "greaterequal": "ge", "greater_equal": "ge", "ge": "ge",
            "equal": "eq", "eq": "eq",
            "notequal": "ne", "not_equal": "ne", "ne": "ne",
            "logical_and": "and", "land": "and",
            "logical_or": "or", "lor": "or",
            "logical_not": "not", "lnot": "not",
            "neg": "neg", "usub": "neg",
            "bitand": "bitand", "bitor": "bitor",
            "bitxor": "bitxor", "shl": "shl", "shr": "shr",
            "item": "item", "float": "float",
            "int": "int", "bool": "bool",
        }.get(op)
        if operation is None and isinstance(expression, ast.Compare) and len(expression.ops) == 1:
            operation = {
                ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge",
                ast.Eq: "eq", ast.NotEq: "ne",
            }.get(type(expression.ops[0]))
        if operation is None and isinstance(expression, ast.Call):
            if isinstance(expression.func, ast.Name):
                operation = {
                    "float": "float", "int": "int", "bool": "bool"
                }.get(expression.func.id)
        if operation is None:
            return ControlExpression("value", value_id=value_id, read=read)
        ignored_roles = {"callee", "ops", "operator"}
        operands = tuple(
            operand
            for role, ordinal, parent in _operand_positions(parents)
            if str(role) not in ignored_roles
            for operand in (
                structured_control_expression(
                    int(parent), visiting | {node_id},
                    (int(resolved_node_id), role, ordinal),
                ),
            )
            if operand is not None
        )
        arity = 1 if operation in {
            "item", "float", "int", "bool", "not", "neg"
        } else 2
        if len(operands) < arity:
            return None
        return ControlExpression(
            operation, operands[:arity], value_id=value_id
        )

    plans_by_loop_id = {
        int(plan.loop.node_id): plan for plan in plans
    }
    cloned_body_nodes: dict[int, list[int]] = {}
    cloned_nodes = {
        int(node) for node, data in graph.G.nodes(data=True)
        if (data.get("attributes") or {}).get("unrolled_from") is not None
    }
    if plans_by_loop_id and cloned_nodes:
        from .control_activity import memberships

        for node, guards in memberships(graph).items():
            if node not in cloned_nodes:
                continue
            for owner, arm in guards:
                if owner in plans_by_loop_id and arm == "body":
                    cloned_body_nodes.setdefault(owner, []).append(node)

    def expanded_loop_body_nodes(
        loop: LoopDescriptor,
        visiting: frozenset[int] = frozenset(),
    ) -> tuple[int, ...]:
        """Include the authored work owned by structurally nested loops.

        Statement loops already receive their complete AST subtree from
        discovery.  A comprehension is different: each ``generator`` clause
        is a sibling field of the materializer AST, and a nested collection
        comprehension inside its element is represented by its own loop
        descriptor.  The outer descriptor therefore contains the child loop
        node but not necessarily the child's numerical body nodes.  Region
        compartmentalization then gave the outer control only its local
        markers while the hierarchy correctly declared the child nested,
        leaving no lexical marker at which overlay could insert it.

        Expand through the compiler's authored loop-containment relation,
        retaining encounter order.  This is identity correlation, not a
        region-number offset: the child loop's real graph node is the proof
        of containment and its own descriptor supplies the exact body IDs.
        """

        loop_id = int(loop.node_id)
        if loop_id in visiting:
            raise ValueError("cyclic authored loop containment")
        expanded: list[int] = []
        for member in map(int, loop.body_nodes):
            expanded.append(member)
            child = plans_by_loop_id.get(member)
            if child is not None:
                expanded.extend(expanded_loop_body_nodes(
                    child.loop, visiting | {loop_id},
                ))
        # Discovery precedes evaporation. A retained outer loop owns the
        # live copies of its unrolled inner body through their activity
        # guards, even after the inner loop and its original nodes leave.
        expanded.extend(cloned_body_nodes.get(loop_id, ()))
        return tuple(dict.fromkeys(expanded))

    routed_generator_mutations: dict[
        int, list[ControlSequenceMutation]
    ] = {}
    routed_generator_outputs: dict[int, set[int]] = {}
    routed_effect_nodes: set[int] = set()
    for consumer_plan in plans:
        for effect in consumer_plan.loop.state_effects:
            if (
                effect.mode is not LoopStateEffectMode.SEQUENCE_MUTATION
                or effect.argument_kind not in {"generator", "filtered_sequence"}
                or len(effect.argument_value_ids) != 1
                or effect.sequence_policy is None
            ):
                continue
            argument_id = int(effect.argument_value_ids[0])
            # materialize_retained_loop_ports replaces the GeneratorExp
            # argument by its LoopResult (11). That result already records
            # its exact materializer (8) in LoopIterationOutput. Reading the
            # LoopResult's missing AST lost the route and emitted both a
            # generator append and the enclosing extend for one source call.
            materializers = {int(output.materializer_node_id)
                for producer in plans for output in producer.loop.iteration_outputs
                if int(output.result_value_id) == argument_id}
            if len(materializers) > 1:
                raise ValueError('one generator result has conflicting materializers')
            materializer_id = next(iter(materializers), argument_id)
            if materializer_id not in graph.G:
                continue
            materializer = graph.G.nodes[materializer_id]
            expression = materializer.get("expr_obj")
            if not isinstance(expression, (ast.GeneratorExp, ast.ListComp)):
                continue
            generators = tuple(expression.generators)
            # A nested generator/comprehension is several dependent retained loops.  Route
            # it only once hierarchy composition has an explicit multi-loop
            # yield edge; keeping the typed iterator shortfall is safer than
            # flattening or materializing it here.
            if len(generators) != 1:
                continue
            generator_loop_id = next((
                int(parent)
                for parent, role in (materializer.get("parents") or ())
                if str(role).startswith("generators")
                and int(parent) in plans_by_loop_id
            ), None)
            if generator_loop_id is None:
                continue
            producer_plan = plans_by_loop_id[generator_loop_id]
            yielded_value_id = next((
                int(parent)
                for parent, role in (materializer.get("parents") or ())
                if str(role) == "elt"
            ), None)
            if yielded_value_id is None:
                continue
            predicates = tuple(
                structured_control_expression(int(value_id))
                for value_id in producer_plan.loop.condition_nodes
            )
            if any(predicate is None for predicate in predicates):
                continue
            predicate_expression = None
            for predicate in predicates:
                predicate_expression = (
                    predicate
                    if predicate_expression is None
                    else ControlExpression(
                        "and", (predicate_expression, predicate)
                    )
                )
            yielded_arguments = expanded_row_arguments((yielded_value_id,))
            routed_generator_mutations.setdefault(
                generator_loop_id, []
            ).append(ControlSequenceMutation(
                sequence_value_id=int(effect.state_input_id),
                operator=(
                    "add"
                    if effect.sequence_policy == "unique" else "append"
                ),
                argument_value_ids=yielded_arguments,
                effect_node_id=int(effect.effect_node_id),
                policy=effect.sequence_policy,
                argument_kind="value",
                predicate_expression=predicate_expression,
            ))
            routed_generator_outputs.setdefault(
                generator_loop_id, set()
            ).add(materializer_id)
            routed_effect_nodes.add(int(effect.effect_node_id))

    for plan in plans:
        loop = plan.loop
        if int(loop.node_id) in routed_generator_outputs:
            routed_outputs = routed_generator_outputs[int(loop.node_id)]
            loop = replace(
                loop,
                iteration_outputs=tuple(
                    output
                    for output in loop.iteration_outputs
                    if (
                        int(output.result_value_id) not in routed_outputs
                        and int(output.materializer_node_id)
                        not in routed_outputs
                    )
                ),
            )
        loop_members = {int(loop.node_id), *map(int, loop.body_nodes)}
        recursion_region_id = next(
            (
                region.region_id
                for region in recursion_regions
                if loop_members.intersection(region.members)
            ),
            None,
        )
        # Source spellings are not identities.  Separate lexical loops
        # routinely reuse ``i``, ``item`` or ``packet``; using that spelling as
        # a control key lets projection retain or discard another loop's
        # bindings.  The planner-assigned loop node is stable and unique within
        # this graph, so every backend receives an identity-derived induction
        # symbol while the source name remains diagnostic metadata only.
        induction_name = f"iteration_{int(loop.node_id)}"
        # ``reversed(source)`` changes iteration order, not storage identity.
        # Preserve the exact operand as the resident iterable and express the
        # reversal in the counted-loop bounds below.  There is no native
        # Python iterator object to expose as another public input.
        iterable_source_id = loop.iterable_node
        # Program: ``xs = [i * 3 for i in range(n)]; any(x > 10 for x in
        # xs)`` (scratch c214).  Wrong record: the generator loop's iterable
        # named the ListComp node (19) while the comprehension's rows live
        # in the collection its loop publishes (30); one collection had two
        # sequence keys and C refused 19 as a private sequence with no
        # capacity.  Rule: a loop over a comprehension iterates the result
        # its producing loop records for that materializer
        # (``LoopIterationOutput``), the same record the generator routing
        # above reads in the other direction.
        if loop.iterable_node is not None:
            published = {
                int(output.result_value_id)
                for producer in plans
                for output in producer.loop.iteration_outputs
                if int(output.materializer_node_id) == int(loop.iterable_node)
                and int(output.result_value_id) != int(loop.iterable_node)
            }
            if len(published) > 1:
                raise ValueError(
                    "one comprehension has conflicting published results"
                )
            if published:
                iterable_source_id = published.pop()
        reverse_iterable = False
        mapping_projection_columns: tuple[int, ...] | None = None
        if (
            loop.stop is None
            and loop.stop_node is None
            and loop.iterable_node is not None
            and loop.iterable_constant is None
        ):
            iterable_data = graph.G.nodes[int(loop.iterable_node)]
            iterable_identity = str(
                (iterable_data.get("attributes") or {}).get(
                    "extraction_identity"
                )
                or (iterable_data.get("attributes") or {}).get(
                    "static_python_reference"
                )
                or ""
            )
            if iterable_identity in {"reversed", "builtins.reversed"}:
                reversed_sources = tuple(
                    int(parent)
                    for parent, role in iterable_data.get("parents", ())
                    if re.fullmatch(r"arg(?::)?0", str(role))
                )
                if len(reversed_sources) == 1:
                    iterable_source_id = reversed_sources[0]
                    reverse_iterable = True
            mapping_columns = {
                "items": (0, 1),
                "keys": (0,),
                "values": (1,),
            }.get(str(
                iterable_data.get("type") or iterable_data.get("op") or ""
            ).casefold())
            if mapping_columns is not None:
                mapping_sources = tuple(
                    int(parent)
                    for parent, role in iterable_data.get("parents", ())
                    if str(role) in {"operand", "value", "object", "base"}
                )
                if len(mapping_sources) == 1:
                    iterable_source_id = mapping_sources[0]
                    mapping_projection_columns = mapping_columns
        # A range loop's lexical target is the induction value itself.  Record
        # that identity through the existing projected-iterable binding table
        # so region calls consuming the source target ID receive the loop
        # Phi, rather than accidentally promoting that ID to a function
        # argument.  ``iterable_id`` is provenance only for an ``induction``
        # projection; no collection load is emitted.
        projected_iterable_bindings = (
            (
                int(loop.node_id),
                int(loop.target_bindings[0][1]),
                induction_name,
                "induction",
            ),
        ) if (
            loop.iterator_kind == "arithmetic_sequence"
            and len(loop.target_bindings) == 1
        ) else ()
        if reverse_iterable and len(loop.target_bindings) == 1:
            # Iterator wrappers do not own element storage.  Bind the lexical
            # target as a projection of the exact operand, just as enumerate
            # does for its element arm; the LoopBlock's negative induction
            # supplies the reversed access order.
            projected_iterable_bindings = ((
                int(iterable_source_id),
                int(loop.target_bindings[0][1]),
                induction_name,
                None,
            ),)
        if (
            mapping_projection_columns is not None
            and len(loop.target_bindings) == len(mapping_projection_columns)
        ):
            # Mapping iterator views own no arena.  Their exact operand owns
            # the keyed columns and extent, while the method determines which
            # authored column each lexical target reads.  Publish that source
            # relation before SSA sequence construction so union tags and
            # payloads are attached to the same resident descriptor.
            projected_iterable_bindings = tuple(
                (
                    int(iterable_source_id), int(target_id), induction_name,
                    int(column),
                )
                for column, (_name, target_id) in zip(
                    mapping_projection_columns,
                    loop.target_bindings,
                    strict=True,
                )
            )
        enumerated_source_id = None
        induction_offsets: tuple[tuple[int, int], ...] = ()
        iterable_extent_ids: tuple[int, ...] = ()
        if (
            loop.stop is None
            and loop.stop_node is None
            and loop.iterable_node is not None
            and len(loop.target_bindings) > 1
            and loop.iterable_constant is None
            and mapping_projection_columns is None
        ):
            iterable_id = int(loop.iterable_node)
            iterable_data = graph.G.nodes[iterable_id]
            reference = (iterable_data.get("attributes") or {}).get(
                "static_python_reference"
            )
            if reference == "enumerate":
                # Program: ``for k, x in enumerate(xs, 3)``.  Wrong
                # record: the count was bound to the loop induction, which
                # starts at 0, and the ``start`` argument was dropped, so C
                # and LLVM silently counted from 0.  Rule: the counter target
                # is the induction plus ``start``, recorded as an induction
                # offset (``ControlProgram.induction_offsets``).  Any other
                # extra argument still refuses by name.
                started = [
                    (int(parent), str(role))
                    for parent, role in iterable_data.get("parents", ())
                    if str(role) not in {"arg", "args", "arg:0", "arg0", "callee"}
                ]
                if [role for _parent, role in started] in (
                    ["arg:1"], ["kw:start"],
                ) and len(
                    loop.target_bindings
                ) >= 2:
                    start_node = started[0][0]
                    induction_offsets = ((
                        int(loop.target_bindings[0][1]),
                        int(graph.G.nodes[start_node].get(
                            "value_id", start_node,
                        )),
                    ),)
                elif started:
                    raise ValueError(
                        "enumerate with a start argument has no loop "
                        f"lowering; iterable={iterable_id}, roles={started!r}"
                    )
                source_id = next(
                    (
                        int(parent)
                        for parent, role in iterable_data.get("parents", ())
                        if str(role) in {"arg", "args", "arg:0", "arg0"}
                    ),
                    None,
                )
                enumerated_source_id = source_id
                if source_id is not None and len(loop.target_bindings) >= 2:
                    source_data = graph.G.nodes[source_id]
                    source_reference = (
                        source_data.get("attributes") or {}
                    ).get("static_python_reference")
                    zip_sources: tuple[int, ...] = ()
                    if source_reference == "zip":
                        numbered_sources: dict[int, int] = {}
                        for parent, role in source_data.get("parents", ()):
                            match = re.fullmatch(r"arg(?::)?(\d+)", str(role))
                            if match is None:
                                continue
                            position = int(match.group(1))
                            if position in numbered_sources:
                                numbered_sources = {}
                                break
                            numbered_sources[position] = int(parent)
                        if numbered_sources and set(numbered_sources) == set(
                            range(len(numbered_sources))
                        ):
                            zip_sources = tuple(
                                numbered_sources[position]
                                for position in range(len(numbered_sources))
                            )
                    # ``enumerate`` authors a two-member result whose first
                    # member is the induction and whose second member is one
                    # element of its exact source iterable.  When that source
                    # element is itself destructured, the lexical target list
                    # is flattened (``i, (left, right)`` becomes three exact
                    # target identities).  The old exact-two check discarded
                    # every binding in that case.  Preserve the first target
                    # as enumerate's induction, then project the remaining
                    # authored targets from the source row in lexical order.
                    projected_sources = (
                        zip_sources
                        if len(zip_sources) == len(loop.target_bindings) - 1
                        else tuple(
                            source_id for _target in loop.target_bindings[1:]
                        )
                    )
                    projected_iterable_bindings = (
                        (
                            source_id,
                            int(loop.target_bindings[0][1]),
                            induction_name,
                            "induction",
                        ),
                        *tuple(
                            (
                                projected_source,
                                int(target_id),
                                induction_name,
                                (
                                    None
                                    if len(loop.target_bindings) == 2
                                    else int(position)
                                ),
                            )
                            for position, (
                                projected_source, (_name, target_id),
                            ) in enumerate(zip(
                                projected_sources,
                                loop.target_bindings[1:],
                                strict=True,
                            ))
                        ),
                    )
                    if zip_sources:
                        # ``zip`` does not author storage. Its row members
                        # remain projections of the exact argument sequences,
                        # and its cardinality is their shortest live length.
                        projected_iterable_bindings = (
                            projected_iterable_bindings[0],
                            *tuple(
                                (
                                    int(projected_source), int(target_id),
                                    induction_name, None,
                                )
                                for projected_source, (_name, target_id)
                                in zip(
                                    zip_sources,
                                    loop.target_bindings[1:],
                                    strict=True,
                                )
                            ),
                        )
                        iterable_extent_ids = tuple(map(int, zip_sources))
                    exact_row = exact_enumerate_row_binding(
                        graph, int(loop.node_id), iterable_id,
                        loop.target_bindings, induction_name,
                    )
                    if exact_row:
                        projected_iterable_bindings = exact_row
            else:
                projected_iterable_bindings = tuple(
                    (
                        iterable_id,
                        int(target_id),
                        induction_name,
                        int(position),
                    )
                    for position, (_name, target_id)
                    in enumerate(loop.target_bindings)
                )
                # Program: ``for p, q in zip(xs, ys): t += p * q`` (fuzzer
                # p4_49).  Wrong record: the zip call was taken as the row
                # source, so each target projected a column of a value that
                # authors no storage and the loop's extent was the extent of
                # a shapeless call ("axis 0 is outside shape ()").  Rule: as
                # under ``enumerate`` above, zip's members are projections of
                # its exact argument sequences, and its cardinality is their
                # shortest live length.
                if reference == "zip":
                    numbered_sources: dict[int, int] = {}
                    for parent, role in iterable_data.get("parents", ()):
                        match = re.fullmatch(r"arg(?::)?(\d+)", str(role))
                        if match is None:
                            continue
                        position = int(match.group(1))
                        if position in numbered_sources:
                            numbered_sources = {}
                            break
                        numbered_sources[position] = int(parent)
                    if numbered_sources and set(numbered_sources) == set(
                        range(len(numbered_sources))
                    ):
                        zip_sources = tuple(
                            numbered_sources[position]
                            for position in range(len(numbered_sources))
                        )
                        # Program: ``for (hashes, powers), modulus in
                        # zip(tables, _MODULI)`` in the repository octet
                        # compressor.  The eager type publisher and retained
                        # loop consume this one exact structural writer.
                        exact_zip_bindings = (
                            exact_zip_projected_iterable_bindings(
                                graph, int(loop.node_id), int(iterable_id),
                                loop.target_bindings, induction_name,
                            )
                        )
                        if exact_zip_bindings:
                            projected_iterable_bindings = exact_zip_bindings
                            iterable_extent_ids = tuple(map(int, zip_sources))
        iterable_extent_id = (
            int(enumerated_source_id)
            if enumerated_source_id is not None
            else int(projected_iterable_bindings[0][0])
            if projected_iterable_bindings
            else iterable_source_id
        )
        if not iterable_extent_ids and iterable_extent_id is not None:
            iterable_extent_ids = (int(iterable_extent_id),)
        # A static zip column still uses the shared runtime induction, but
        # its storage and extent come from the literal rather than from a
        # made-up span formal. Other columns keep their live lengths.
        from .concorded_literals import literal
        from .string_table import string_token

        closed_string_columns = {}
        for source_id, target_id, name, column in projected_iterable_bindings:
            if column is not None or loop.iterable_constant is not None:
                continue
            items, _cells = literal(graph, source_id)
            if type(items) is tuple and items and all(type(item) is str for item in items):
                closed_string_columns[source_id, target_id, name] = tuple(map(string_token, items))
        closed_lengths = {
            source_id: len(items) for (source_id, _target_id, _name), items in closed_string_columns.items()
        }
        projected_iterable_bindings = tuple(
            binding for binding in projected_iterable_bindings
            if binding[:3] not in closed_string_columns
        )
        dynamic_bounds = tuple(
            (
                name,
                *control_scalar_expression(node_id),
            )
            for name, node_id, value in (
                ("start", loop.start_node, loop.start),
                ("stop", loop.stop_node, loop.stop),
                ("step", loop.step_node, loop.step),
            )
            if node_id is not None and value is None
        )
        bound_expressions = {
            name: expression
            for name, expression, _uniforms in dynamic_bounds
        }
        bound_uniform_ids = tuple(dict.fromkeys(
            value_id
            for _name, _expression, uniforms in dynamic_bounds
            for value_id in uniforms
        ))
        nested_body_nodes = expanded_loop_body_nodes(loop)
        body = set(nested_body_nodes)
        expression_nodes = {
            id(data.get("expr_obj")): int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.AST)
        }

        def expression_signature(expression: ast.AST) -> tuple[Any, ...]:
            return (
                type(expression),
                getattr(expression, "lineno", None),
                getattr(expression, "col_offset", None),
                getattr(expression, "end_lineno", None),
                getattr(expression, "end_col_offset", None),
                ast.dump(expression, include_attributes=False),
            )

        signature_nodes = {
            expression_signature(data["expr_obj"]): int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.AST)
        }

        def node_for_expression(expression: ast.AST) -> int | None:
            return expression_nodes.get(id(expression), signature_nodes.get(
                expression_signature(expression)
            ))

        # ``expanded_loop_body_nodes`` is a graph expansion, not a lexical
        # traversal.  In particular, an expression nested below an assignment
        # can appear after the following ``continue`` node.  Sorting region
        # markers against loop-control edges with that order places the
        # calculation in an unreachable block after the terminator.  Derive
        # the primary rank from the authored AST: all descendants of one
        # statement execute before the next statement begins.  Keep graph
        # expansion only as a deterministic fallback for synthesized nodes
        # which have no correlated source expression.
        lexical_nodes: list[int] = []
        loop_expression = graph.G.nodes[int(loop.node_id)].get("expr_obj")
        def source_order_walk(node: ast.AST, return_value: bool = False):
            """Pre-order: a statement's descendants before its successor.

            ``ast.walk`` is breadth-first, so an arm's ``Break`` node sorted
            BEFORE the arm's own assignment expressions and the exit edge
            was taken before the value it carries was computed.
            """

            # Return controls are keyed by Return.value, often a structural
            # Tuple. Its element expressions must run before that key's
            # exit edge, not after it in unreachable_return_control.
            # A yield publishes its operands the same way.  Program:
            # identity_spill._merge_partitions.<locals>.resident (bootstrap
            # unit 43) -- ``yield position, key, fact, stamps[key]`` sorted
            # before the region computing ``stamps[key]``, so the publish
            # read a value defined after it (use-not-dominated; unit 50
            # refused the dependency).  Rule: a yield follows its operands.
            return_value = return_value or isinstance(
                node, (ast.Return, ast.Yield, ast.YieldFrom),
            )
            if not return_value:
                yield node
            for child in ast.iter_child_nodes(node):
                yield from source_order_walk(child, return_value)
            if return_value:
                yield node

        # A return construct has no graph node of its own (its returned
        # ``Name`` occurrence is resolved away), so its lexical position is
        # recorded where the walk meets it: after every node of its
        # expression and before the next statement's first node.  Keyed by
        # the returned expression's span, the key ``return_controls`` sites
        # carry.
        return_construct_position: dict[tuple[int, int, int, int], float] = {}
        if isinstance(loop_expression, (ast.For, ast.AsyncFor, ast.While)):
            for statement in loop_expression.body:
                for expression in source_order_walk(statement):
                    node_id = node_for_expression(expression)
                    if (
                        node_id is not None
                        and int(node_id) in body
                        and int(node_id) not in lexical_nodes
                    ):
                        lexical_nodes.append(int(node_id))
                    if isinstance(expression, ast.Return):
                        span = return_site_span(expression.value)
                        if span is not None:
                            return_construct_position.setdefault(
                                span, len(lexical_nodes) - 0.5,
                            )
        lexical_nodes.extend(
            int(node_id)
            for node_id in nested_body_nodes
            if int(node_id) not in lexical_nodes
        )
        lexical_position = {
            node_id: position for position, node_id in enumerate(lexical_nodes)
        }

        # A guard whose only true-arm action is raise is compiled validation,
        # including when it is lexically inside a retained loop.  Record it at
        # its source position so it runs on every iteration, not once after the
        # loop.  Other Raise shapes remain blockers.
        #
        # The mirror shape -- `if cond: body else: raise` -- is the same
        # guard clause with the branches swapped: the loop's real work is
        # the non-raising arm, reached only once the raise is proven
        # unreachable this iteration.  The reducer no longer merges a Phi
        # across an if where exactly one arm is a dead end (see the
        # terminal-branch skip in topological_reducer.py's ast.If
        # handling), so validating the raise here is enough on its own to
        # make the whole statement compile.
        validations: list[tuple[int, int, bool, tuple[int, ...]]] = []
        nested_validations: list[tuple[int, int, bool, tuple[int, ...]]] = []
        validated_raise_signatures: set[tuple[Any, ...]] = set()
        # Only a guard that is a direct statement of THIS loop's body is the
        # composer's; a guard nested in another ``if`` of the body is placed
        # inside that arm by the producer-region placement
        # (``_validation_control_blocks``), never at the body level where
        # its predicate is not computed.
        loop_syntax = graph.G.nodes[int(loop.node_id)].get("expr_obj")
        direct_body_guards = {
            id(member)
            for member in (
                (*loop_syntax.body, *loop_syntax.orelse)
                if isinstance(loop_syntax, (ast.For, ast.While)) else ()
            )
            if isinstance(member, ast.If)
        }
        for node_id in loop.body_nodes:
            if node_id not in graph.G:
                continue
            statement = graph.G.nodes[node_id].get("expr_obj")
            if not isinstance(statement, ast.If):
                continue
            owned_here = (
                not direct_body_guards or id(statement) in direct_body_guards
            )
            # A validation arm may prepare diagnostics before its terminal
            # raise.  Requiring every statement in the arm to be ``Raise``
            # rejects ordinary authored guards such as ``if failed: log();
            # raise RuntimeError(...)`` once they live in a retained loop.
            # The preceding statements remain owned by the conditional; only
            # the terminal transfer becomes the validation edge.
            body_is_raise = bool(statement.body) and isinstance(
                statement.body[-1], ast.Raise
            )
            orelse_is_raise = bool(statement.orelse) and isinstance(
                statement.orelse[-1], ast.Raise
            )
            if body_is_raise and not statement.orelse:
                raise_items = (statement.body[-1],)
                raises_when_true = True
            elif orelse_is_raise and not body_is_raise:
                raise_items = (statement.orelse[-1],)
                raises_when_true = False
            else:
                continue
            test = statement.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test = test.operand
                raises_when_true = not raises_when_true
            predicate_id = node_for_expression(test)
            if predicate_id is None:
                continue
            raise_node_id = node_for_expression(raise_items[0])
            if raise_node_id is None:
                continue
            if not owned_here:
                # A nested guard is still a validation, not a blocking raise;
                # its block is built below and placed inside its arm by the
                # producer-region placement.
                nested_validations.append((
                    int(raise_node_id),
                    int(predicate_id),
                    not raises_when_true,
                    validation_diagnostic_value_ids(
                        raise_items[0], node_for_expression,
                    ),
                ))
                validated_raise_signatures.update(
                    expression_signature(item) for item in raise_items
                )
                continue
            validations.append((
                int(raise_node_id),
                int(predicate_id),
                not raises_when_true,
                validation_diagnostic_value_ids(
                    raise_items[0], node_for_expression,
                ),
            ))
            validated_raise_signatures.update(
                expression_signature(item) for item in raise_items
            )
        def earliest_member(index: int) -> int:
            return min(
                lexical_position[node_id]
                for node_id in regions[index]
                if node_id in lexical_position
            )

        body_region_indices = tuple(sorted(
            (
            index
            for index, nodes in enumerate(regions)
            if body.intersection(nodes)
            ),
            key=earliest_member,
        ))
        # A region's earliest member says when it *may* start, not when it may
        # run: the same region also holds later members whose operands another
        # region produces.  Ordering by the earliest member alone put a fused
        # cast-and-compare ahead of the region computing the compare's other
        # operand, so the compare read that operand's pre-loop value while the
        # real one was versioned into a value nothing read -- a use before
        # definition that every backend emitted without complaint.  Order the
        # body over the regions' own dependency graph instead, and keep each
        # region as early as its dependencies allow.
        body_region_owner = {
            int(node_id): index
            for index in body_region_indices
            for node_id in regions[index]
        }
        # The same recursion-table control set the fusion reducer and
        # `_topological_region_order` discount: the loop's own While /
        # LoopStatePort / LoopResult / LoopExit nodes, through which raw
        # ancestry wraps around to the previous iteration.
        recursion_control_members = frozenset(
            int(member)
            for record in (graph.G.graph.get("recursion_table") or {}).values()
            if record.get("control_ir", True)
            for member in record.get("control_members", ())
        )
        region_dependencies = nx.DiGraph()
        region_dependencies.add_nodes_from(body_region_indices)
        for index in body_region_indices:
            for node_id in regions[index]:
                if int(node_id) not in graph.G:
                    continue
                # A dependency may pass THROUGH nodes no region owns -- a
                # source-linked call mediating region_1 -> stencil ->
                # region_3 is invisible to a direct parent check, which left
                # the accumulator free to schedule before the stencil whose
                # outputs it consumes.  Project each path onto its nearest
                # region-owned ancestors, exactly as the fusion reducer
                # projects execution edges through structural nodes.
                pending = [
                    int(parent)
                    for parent, _role in (
                        graph.G.nodes[int(node_id)].get("parents") or ()
                    )
                ]
                seen: set[int] = set()
                while pending:
                    parent = pending.pop()
                    if parent in seen or parent not in graph.G:
                        continue
                    seen.add(parent)
                    if parent in recursion_control_members:
                        # Walking through the loop's own control/port nodes
                        # (While, LoopStatePort, LoopResult, LoopExit) wraps
                        # around to the previous iteration and reports every
                        # region as depending on every other. The fusion
                        # reducer discounts exactly these nodes before its
                        # own acyclicity check; do the same here, so the
                        # condensation fallback below is reserved for
                        # genuine same-iteration recursion instead of being
                        # the normal path for any loop with a state effect.
                        continue
                    producer = body_region_owner.get(parent)
                    if producer is not None:
                        if producer != index:
                            region_dependencies.add_edge(producer, index)
                        continue
                    pending.extend(
                        int(grandparent)
                        for grandparent, _role in (
                            graph.G.nodes[parent].get("parents") or ()
                        )
                    )
        try:
            body_region_indices = tuple(nx.lexicographical_topological_sort(
                region_dependencies, key=earliest_member,
            ))
        except nx.NetworkXUnfeasible:
            # A retained loop deliberately has feedback: a region may consume
            # another's loop-carried value from the previous iteration.  That
            # is irreducible recursion, not an ordering error -- the same
            # verdict _rebuild_graph_edges already reaches for the node
            # graph.  Order the condensation; mutually-recursive regions
            # share a rank and fall to the earliest-member tie-break.
            condensed = nx.condensation(region_dependencies)
            body_region_indices = tuple(
                member
                for component in nx.lexicographical_topological_sort(
                    condensed,
                    key=lambda component: min(
                        earliest_member(member)
                        for member in condensed.nodes[component]["members"]
                    ),
                )
                for member in sorted(
                    condensed.nodes[component]["members"],
                    key=earliest_member,
                )
            )
        body_region_positions = {}
        for index in body_region_indices:
            body_region_positions[index] = max((
                earliest_member(index),
                *(
                    body_region_positions[producer]
                    for producer in region_dependencies.predecessors(index)
                    # A feedback predecessor (same strongly connected
                    # component, later in the condensed order) constrains the
                    # NEXT iteration, not this statement's position.
                    if producer in body_region_positions
                ),
            ))
        condition = set(map(int, loop.condition_nodes))

        def expression_value_ids(expression: ControlExpression | None):
            """Computed graph identities retained inside one expression.

            Leaf ``value`` nodes are captures whose producers keep their
            ordinary lexical ownership.  Non-leaf identities are operations
            represented structurally by the expression; a planned region
            producing one of them belongs at the expression's evaluation
            site.
            """

            if expression is None or expression.op == "value":
                return frozenset()
            found = {
                int(expression.value_id)
                for _ in (0,)
                if expression.value_id is not None
            }
            for operand in expression.operands:
                found.update(expression_value_ids(operand))
            return frozenset(found)

        # Domain expressions replaced by the structured loop bounds have no
        # second runtime evaluation. Exclude their complete numerical regions
        # from the flat schedule just as we do for a comprehension predicate
        # emitted inside structured control.
        domain_nodes = frozenset(map(int, loop.domain_node_ids))
        domain_regions = {
            index
            for index, nodes in enumerate(regions)
            if domain_nodes.intersection(map(int, nodes))
            and frozenset(map(int, nodes)).issubset(domain_nodes)
        }
        structurally_owned_region_indices: tuple[int, ...] = tuple(
            sorted(domain_regions)
        )
        if loop.iteration_outputs and condition:
            # A retained comprehension publishes through a predicated append
            # below. Its filter is evaluated inside the loop from the loaded
            # target row. Leaving the same predicate region in the flat
            # schedule executes it outside the loop and can give a later
            # reduction/validation false ownership of the loop's region.
            structurally_owned_values = frozenset().union(*(
                expression_value_ids(structured_control_expression(node_id))
                for node_id in sorted(condition)
            ))
            predicate_regions = {
                index
                for index, nodes in enumerate(regions)
                if condition.intersection(map(int, nodes))
                and frozenset(map(int, nodes)).issubset(
                    structurally_owned_values
                )
            }
            structurally_owned_region_indices = tuple(sorted(
                domain_regions | predicate_regions
            ))
            body_region_indices = tuple(
                index for index in body_region_indices
                if index not in predicate_regions
            )
            body_region_positions = {
                index: position
                for index, position in body_region_positions.items()
                if index in body_region_indices
            }
        import os as _os, sys as _sys
        if _os.environ.get("TURING_DEBUG_LOOP_ORDER"):
            _fn = graph.G.graph.get("function_name")
            _loop_expr = graph.G.nodes[int(loop.node_id)].get("expr_obj")
            print(
                f"DEBUGLOOP fn={_fn} loop_node={int(loop.node_id)} "
                f"source={ast.unparse(_loop_expr) if isinstance(_loop_expr, ast.AST) else None!r} "
                f"body_region_indices={body_region_indices} "
                f"body_region_positions={body_region_positions} "
                f"region_dependencies_edges={list(region_dependencies.edges())} "
                f"region_members={ {i: tuple(regions[i]) for i in body_region_indices} }",
                file=_sys.stderr,
            )
        while_predicate_expression = (
            structured_control_expression(loop.condition_nodes[0])
            if loop.source_type == "While" and loop.condition_nodes
            else None
        )
        if (
            while_predicate_expression is not None
            and while_predicate_expression.op == "value"
            and while_predicate_expression.read is None
            and int(loop.node_id) in graph.G
        ):
            # A bare-name test (``while go:``) is read by the loop itself;
            # its operand position keys the binding it read.
            from ..common.tensors.topological_reducer import _operand_positions

            test_reads = tuple(
                (int(loop.node_id), role, ordinal)
                for role, ordinal, parent in _operand_positions(
                    graph.G.nodes[int(loop.node_id)].get("parents") or ()
                )
                if int(parent) == int(loop.condition_nodes[0])
            )
            if len(test_reads) == 1:
                while_predicate_expression = replace(
                    while_predicate_expression, read=test_reads[0],
                )
        predicate_operation_values = expression_value_ids(
            while_predicate_expression
        )
        # Program: ``while index < count and everything[index] ==
        # position:`` inside a ``for`` (c37_while_in_for; bootstrap unit 43,
        # ``_merge_partitions.<locals>.resident``).  Wrong record: the test's
        # ``everything[index]`` is a ``value`` leaf of the predicate
        # expression, so its row-load region (11) was left to "ordinary
        # lexical ownership" -- but only the test ROOT was in ``condition``,
        # and the region fell after the loop: the header and latch tests read
        # a value defined at ``while_exit`` (use-not-dominated).  Rule: the
        # ordinary lexical owner of a producer is the construct whose source
        # extent contains it; a dataflow ancestor of the test root that lies
        # inside the test's source span is evaluated by the test, at every
        # header and latch.
        if loop.source_type == "While" and loop.condition_nodes:
            test_root = int(loop.condition_nodes[0])

            def span_of(node_id: int):
                span = graph.G.nodes[int(node_id)].get("source_span") or {}
                if span.get("line") is None or span.get("end_line") is None:
                    return None
                return (
                    (int(span["line"]), int(span.get("column") or 0)),
                    (int(span["end_line"]), int(span.get("end_column") or 0)),
                )

            test_span = span_of(test_root) if test_root in graph.G else None
            if test_span is not None:
                pending_tests = [test_root]
                while pending_tests:
                    current = pending_tests.pop()
                    for parent, _role in (
                        graph.G.nodes[current].get("parents") or ()
                    ):
                        parent = int(parent)
                        if parent in condition or parent not in graph.G:
                            continue
                        parent_span = span_of(parent)
                        if (
                            parent_span is None
                            or parent_span[0] < test_span[0]
                            or parent_span[1] > test_span[1]
                        ):
                            continue
                        condition.add(parent)
                        pending_tests.append(parent)
        condition_region_indices = tuple(
            index
            for index, nodes in enumerate(regions)
            if (
                condition.intersection(map(int, nodes))
                or predicate_operation_values.intersection(map(int, nodes))
            )
            and index not in body_region_indices
            and not loop.iteration_outputs
        )
        region_indices = tuple(dict.fromkeys((
            *condition_region_indices,
            *body_region_indices,
        )))
        # Which planned regions this loop owns, on the book: row ``(read
        # scope, loop node)`` -> region indices.  Later placement reads it
        # instead of inferring ownership from storage identities, which two
        # versions of one in-place arena share.
        membership_scope = graph.G.graph.get("lexical_read_scope")
        if membership_scope is not None:
            _post_loop_region_membership(
                graph, int(loop.node_id), tuple(sorted(map(int, region_indices))),
            )
        sequence_mutations = []
        expression_nodes = {
            id(data.get("expr_obj")): int(node_id)
            for node_id, data in graph.G.nodes(data=True)
            if isinstance(data.get("expr_obj"), ast.AST)
        }
        branch_memberships: dict[int, set[tuple[int, str]]] = {}
        def arm_has_terminal_return(statements: Iterable[ast.stmt]) -> bool:
            statements = tuple(statements)
            if not statements:
                return False
            terminal = statements[-1]
            if isinstance(terminal, ast.Return):
                return True
            if isinstance(terminal, ast.If):
                return (
                    arm_has_terminal_return(terminal.body)
                    or arm_has_terminal_return(terminal.orelse)
                )
            return False
        for owner_id, owner in graph.G.nodes(data=True):
            conditional = owner.get("expr_obj")
            if not isinstance(conditional, ast.If):
                continue
            for arm, statements in (
                ("body", conditional.body),
                ("orelse", conditional.orelse),
            ):
                for statement in statements:
                    for member in ast.walk(statement):
                        member_id = expression_nodes.get(id(member))
                        if member_id is not None and member_id != int(owner_id):
                            branch_memberships.setdefault(
                                member_id, set()
                            ).add((int(owner_id), arm))
        # A terminal arm guards the lexical fallthrough just as surely as an
        # explicit ``else``.  In ``if done: return; out.append(x)``, the append
        # is semantically in the false arm even though Python source does not
        # indent it there.  Record that control fact so terminal returns can be
        # moved after predicated resident effects without executing fallthrough
        # work on the returning path.
        if isinstance(graph.G.nodes[int(loop.node_id)].get("expr_obj"), ast.While):
            loop_expression = graph.G.nodes[int(loop.node_id)]["expr_obj"]
            for position, statement in enumerate(loop_expression.body):
                if not isinstance(statement, ast.If):
                    continue
                body_terminal = arm_has_terminal_return(statement.body)
                orelse_terminal = arm_has_terminal_return(statement.orelse)
                if body_terminal == orelse_terminal:
                    continue
                owner_id = node_for_expression(statement)
                if owner_id is None:
                    continue
                surviving_arm = "orelse" if body_terminal else "body"
                for later in loop_expression.body[position + 1:]:
                    for member in ast.walk(later):
                        member_id = expression_nodes.get(id(member))
                        if member_id is not None:
                            branch_memberships.setdefault(
                                int(member_id), set()
                            ).add((int(owner_id), surviving_arm))

        def mutation_predicate(effect_node_id: int):
            candidates = []
            for owner_id, arm in branch_memberships.get(
                int(effect_node_id), ()
            ):
                if int(owner_id) not in loop.body_nodes:
                    continue
                owner = graph.G.nodes.get(int(owner_id), {})
                if not isinstance(owner.get("expr_obj"), ast.If):
                    continue
                predicate_id = next((
                    int(parent)
                    for parent, role in owner.get("parents") or ()
                    if str(role) == "test"
                ), None)
                if predicate_id is not None:
                    candidates.append((int(owner_id), str(arm), predicate_id))
            if not candidates:
                return None
            predicates = []
            for _owner_id, arm, predicate_id in sorted(candidates):
                predicate = structured_control_expression(int(predicate_id))
                if predicate is None:
                    continue
                predicates.append(
                    predicate
                    if arm == "body"
                    else ControlExpression("not", (predicate,))
                )
            result = predicates[0]
            for predicate in predicates[1:]:
                result = ControlExpression("and", (result, predicate))
            return result

        output_predicate = None
        for condition_id in loop.condition_nodes:
            predicate = (
                structured_control_expression(int(condition_id))
                or ControlExpression("value", value_id=int(condition_id))
            )
            output_predicate = (
                predicate
                if output_predicate is None
                else ControlExpression("and", (output_predicate, predicate))
            )

        for effect in loop.state_effects:
            if effect.mode not in {
                LoopStateEffectMode.SEQUENCE_MUTATION,
                LoopStateEffectMode.MAPPING_MUTATION,
            }:
                continue
            if int(effect.effect_node_id) in routed_effect_nodes:
                continue
            policy = effect.sequence_policy
            state_node = (
                graph.G.nodes[int(effect.state_input_id)]
                if int(effect.state_input_id) in graph.G else {}
            )
            state_expression = state_node.get("expr_obj")
            state_type = str(state_node.get("type") or "").lower()
            if policy is None and (
                isinstance(state_expression, ast.List)
                or state_type in {"list", "tuple"}
            ):
                policy = "duplicates"
            if policy is None and (
                isinstance(state_expression, ast.Set)
                or state_type == "set"
                or (
                    isinstance(state_expression, ast.Call)
                    and isinstance(state_expression.func, ast.Name)
                    and state_expression.func.id == "set"
                )
            ):
                policy = "unique"
            argument_kind = effect.argument_kind
            join_cell = None
            if effect.operator == "extend" and len(effect.argument_value_ids) == 1:
                from .resident_sequence_materialization import unrolled_generator_rows
                from .source_bytes_join import byte_join_cell

                argument_id = int(effect.argument_value_ids[0])
                argument_node = graph.G.nodes.get(
                    argument_id, {}
                )
                argument_expression = argument_node.get("expr_obj")
                join_cell = byte_join_cell(graph, effect.state_input_id)
                if join_cell is not None:
                    if join_cell != effect.source_contract_cell:
                        raise ValueError("generator byte join changed its source effect")
                    # Fresh conversions must run once per accepted yield,
                    # before the span is copied and the next yield reuses it.
                    from .source_integer_octets import integer_octet_call
                    from .resident_sequence_materialization import integer_byte_mutation
                    record = integer_octet_call(graph, argument_id)
                    if record is not None and record[0].operation == "int_to_bytes":
                        fact, cell = record
                        sequence_mutations.append(integer_byte_mutation(
                            graph.G, argument_id, argument_id, fact, cell,
                            predicate_expression=output_predicate,
                            argument_expressions=(structured_control_expression(
                                int(fact.operand_id), aggregate_truth=False,
                            ),),
                        ))
                if unrolled_generator_rows(graph.G, argument_id) is not None:
                    argument_kind = "sequence"
                elif argument_kind == "value":
                    if isinstance(argument_expression, ast.GeneratorExp):
                        argument_kind = "generator"
                    elif isinstance(argument_expression, ast.ListComp) and any(
                        clause.ifs for clause in argument_expression.generators
                    ):
                        argument_kind = "filtered_sequence"
                    else:
                        argument_kind = "sequence"
            mutation_arguments = (
                effect.argument_value_ids if join_cell is not None else
                expanded_row_arguments(effect.argument_value_ids)
            )
            sort_key_column = None
            sort_reverse = False
            sort_contract_cell = None
            if effect.operator == "sort":
                from .concordance_declarations import (
                    SOURCE_SORT_CONTRACT, SourceSortContract,
                )
                from .identity_concordance import current_identity_book

                sort_contract_cell = effect.source_contract_cell
                sort_page = current_identity_book().registry.pages.get(
                    SOURCE_SORT_CONTRACT.name
                )
                if (
                    sort_contract_cell is None
                    or getattr(sort_contract_cell, "page", None) != sort_page
                ):
                    raise ValueError(
                        "loop sort effect has no exact source contract cell: "
                        f"effect={effect.effect_node_id}"
                    )
                sort_contract = current_identity_book().page(
                    SOURCE_SORT_CONTRACT
                ).cell(
                    sort_contract_cell.row, sort_contract_cell.column,
                )
                if not isinstance(sort_contract, SourceSortContract):
                    raise ValueError(
                        "loop sort effect source cell has no sort contract: "
                        f"{sort_contract_cell!r}"
                    )
                argument_kind = str(sort_contract.argument_kind)
                mutation_arguments = tuple(map(
                    int, sort_contract.argument_value_ids,
                ))
                sort_key_column = sort_contract.key_column
                sort_reverse = bool(sort_contract.reverse)
            if (
                effect.mode is LoopStateEffectMode.MAPPING_MUTATION
                and effect.operator == "update"
                and len(effect.argument_value_ids) == 1
            ):
                mapping_node = nodes_by_value.get(
                    int(effect.argument_value_ids[0]), {}
                )
                mapping_attributes = mapping_node.get("attributes") or {}
                leaves = tuple(map(
                    int,
                    mapping_attributes.get("aggregate_leaf_value_ids", ()),
                ))
                if mapping_attributes.get("aggregate_kind") == "dict":
                    midpoint = len(leaves) // 2
                    mutation_arguments = tuple(
                        value_id
                        for pair in zip(
                            leaves[:midpoint], leaves[midpoint:]
                        )
                        for value_id in pair
                    )
            mapping_argument_kind = None
            if effect.mode is LoopStateEffectMode.MAPPING_MUTATION:
                mapping_argument_kind = f"mapping_{effect.operator}"
                if effect.operator == "update":
                    mapping_argument_kind = "mapping_items"
                elif (
                    effect.operator == "pop"
                    and len(effect.argument_value_ids) == 2
                ):
                    default_node_id = node_ids_by_value.get(
                        int(effect.argument_value_ids[1])
                    )
                    default_known, default_literal = (
                        (False, None)
                        if default_node_id is None
                        else _constant(graph, int(default_node_id))
                    )
                    if default_known and default_literal is None:
                        mapping_argument_kind = "mapping_pop_default_none"
            sequence_mutations.append(ControlSequenceMutation(
                sequence_value_id=int(effect.state_input_id),
                operator=str(effect.operator),
                argument_value_ids=mutation_arguments,
                effect_node_id=int(effect.effect_node_id),
                policy=policy,
                argument_kind=(mapping_argument_kind or argument_kind),
                predicate_expression=output_predicate if join_cell is not None else mutation_predicate(
                    int(effect.effect_node_id)
                ),
                argument_expressions=() if join_cell is not None else tuple(
                    structured_control_expression(int(value_id), aggregate_truth=False)
                    for value_id in mutation_arguments
                ),
                extraction_identity=(
                    (graph.G.nodes[int(effect.effect_node_id)].get(
                        "attributes"
                    ) or {}).get("extraction_identity")
                    if int(effect.effect_node_id) in graph.G else None
                ),
                source_contract_cell=join_cell or sort_contract_cell,
                sort_key_column=sort_key_column,
                sort_reverse=sort_reverse,
            ))
        sequence_mutations.extend(
            routed_generator_mutations.get(int(loop.node_id), ())
        )
        # A retained comprehension is a compacting sequence producer, not an
        # induction-indexed array write.  In particular, a filtered generator
        # must advance its output length only for accepted elements.  Publish
        # every iteration output through the same append ABI used by authored
        # lists, with the comprehension predicates attached to the effect.
        def publication(output, kind):
            # tuple((key,item) for key,item in value.items()): composer used
            # to keep only flattened1/0, losing the actual yielded producer3
            # before its object ABI was admitted. Preserve this transition
            # on the shared book; SSA reads the original edge, not a guess
            # reconstructed from a coincidentally matching pair of columns.
            arguments = expanded_row_arguments((output.value_id,))
            from .ssa_object_context import _object_source_contract
            cell = _object_source_contract(graph.G, int(output.materializer_node_id),
                'publication', {'source_argument_value_ids': (int(output.value_id),),
                                'projected_argument_value_ids': arguments},
                (output.materializer_node_id, output.value_id, *arguments))
            return ControlSequenceMutation(
                sequence_value_id=int(output.result_value_id),
                operator=("update" if kind == "dict" else "add" if kind == "set" else "append"),
                argument_value_ids=arguments,
                # The append is this loop's effect (the generator collecting
                # into the materializer's result arena); the materializer
                # node stays the destination and may own its own effect.
                effect_node_id=int(loop.node_id),
                policy="unique" if kind in {"dict", "set"} else "duplicates",
                argument_kind="mapping_items" if kind == "dict" else "value",
                predicate_expression=output_predicate,
                argument_expressions=tuple(
                    structured_control_expression(int(value_id), aggregate_truth=False)
                    for value_id in arguments
                ),
                object_contract_cell=cell,
            )
        sequence_mutations.extend(
            publication(output, kind)
            for output in loop.iteration_outputs
            for kind in ((graph.G.nodes[int(output.materializer_node_id)].get("attributes") or {}).get("aggregate_kind"),)
        )
        sequence_mutations = tuple(sequence_mutations)
        represented_effect_nodes = {
            int(mutation.effect_node_id) for mutation in sequence_mutations
        }
        represented_effect_nodes.update(
            int(node_id)
            for controls in (
                loop.break_nodes, loop.continue_nodes, loop.return_nodes,
            )
            for node_id, _predicate_id, _expect_true in controls
        )

        def statement_is_specialized(statement: ast.stmt) -> bool:
            # A nested conditional requires its own composed predicate; its
            # descendants cannot make the outer branch complete by accident.
            if isinstance(statement, ast.If):
                return False
            descendant_ids = {
                int(node_id)
                for member in ast.walk(statement)
                for node_id in (node_for_expression(member),)
                if node_id is not None
            }
            return bool(descendant_ids.intersection(represented_effect_nodes))

        specialized_conditional_node_ids = tuple(
            int(node_id)
            for node_id in loop.body_nodes
            if node_id in graph.G
            and isinstance(graph.G.nodes[node_id].get("expr_obj"), ast.If)
            and all(
                statement_is_specialized(statement)
                for statement in (
                    *graph.G.nodes[node_id]["expr_obj"].body,
                    *graph.G.nodes[node_id]["expr_obj"].orelse,
                )
            )
        )
        blockers = []
        if plan.strategy not in {
            LoopStrategy.NATIVE_SOURCE,
            LoopStrategy.UNROLL,
        }:
            blockers.append(f"strategy={plan.strategy.value}")
        if (
            plan.semantic is not None
            and isinstance(plan.semantic.domain, IterableDomain)
            and plan.semantic.domain.access
            in {
                IterableAccess.CLOSURE_AGGREGATE,
                IterableAccess.GENERATOR,
            }
        ):
            if not (
                plan.semantic.domain.access
                is IterableAccess.CLOSURE_AGGREGATE
                and plan.semantic.domain.source_value_ids
                and len(loop.target_bindings) == 1
            ):
                blockers.append(
                    f"iterable-access={plan.semantic.domain.access.value}"
                )
        # A resident sequence mutation or an internally source-linked call is
        # itself compiled loop work.  The call body is linked after control SSA
        # owns the lexical insertion point, but the loop must survive now so
        # that later linking cannot hoist it to the function boundary.  Merely
        # spelling ``Call`` is insufficient: only a resolved function/method/
        # constructor reference proves an internal authored call.
        source_linked_calls = tuple(
            int(node_id)
            for node_id in loop.body_nodes
            if node_id in graph.G
            and any(
                (graph.G.nodes[node_id].get("attributes") or {}).get(key)
                is not None
                for key in (
                    "callee_ref", "method_ref", "constructor_ref", "class_ref"
                )
            )
        )
        # ``previous = value`` is a control-owned iterable load and carried
        # Phi, even when every numerical predicate region folded away. Its
        # exact carried binding is work; no shader closure is required.
        # Program: ``for t in xs: return t`` then ``return 0``.  Wrong
        # record: the body has no numerical region, so the loop was blocked
        # as region-less and dropped with its authored return; the function
        # always fell through (silent 0 for 70 in a dict-of-lists ``.get``
        # read).  Rule: a source ``return`` edge is loop work too.
        control_work = _source_loop_control_work(graph, loop)
        # A loop containing a source exit or dispatcher operation is control
        # work even with zero numerical regions. The nested Condition-with/
        # break source previously lost its complete loop as 'no-shader-region'.
        if (not region_indices and not sequence_mutations and not source_linked_calls
                and not loop.carried_bindings and not loop.return_controls and control_work is None):
            blockers.append("no-shader-region")
        if (
            loop.source_type == "While"
            and not condition_region_indices
            and while_predicate_expression is None
        ):
            blockers.append("no-condition-region")
        if any(
            effect.mode is LoopStateEffectMode.OPAQUE
            for effect in loop.state_effects
        ):
            blockers.append("opaque-state-effect")
        # The iterable, not the loop target, owns a ``for`` loop's runtime
        # bound.  A target can legitimately publish no value identity (for
        # example ``for [] in rows``), while the iterable still has an exact
        # resident identity whose logical length the SSA lowerer can load.
        # Treating target projection as proof of the bound orphaned the body
        # regions even though ``__iterable_extent_<id>__`` was available.
        if (
            loop.source_type != "While"
            and loop.stop is None
            and loop.stop_node is None
            and loop.iterable_node is None
            and loop.iterable_constant is None
        ):
            blockers.append("unresolved-loop-bound")
        for node_id in loop.body_nodes:
            if node_id not in graph.G:
                continue
            expression = graph.G.nodes[node_id].get("expr_obj")
            if (
                isinstance(expression, ast.Raise)
                and expression_signature(expression)
                in validated_raise_signatures
            ):
                continue
            if isinstance(expression, forbidden):
                blockers.append(type(expression).__name__)
        blockers = list(dict.fromkeys(blockers))

        # ``identity_table`` groups every value ever correlated with a source
        # name.  That class is scope-free: for one carried name it holds the
        # caller result, a local copy, an IndexedStore, the loop's LoopResult
        # port and a nested callee's parameter alongside the real body update.
        # Offering all of them as backedge candidates emits several pairs per
        # binding, and only the reducer's lexical update is the authoritative
        # version written by this cycle.  Use exactly that version here.
        # Which authored bindings each carried (updated, initial) pair is, on
        # the book: the pair alone is a value fact and two bindings can share
        # it or share its initial (``second = value``).
        read_scope = graph.G.graph.get("lexical_read_scope")
        if read_scope is not None:
            carried_names: dict[tuple[int, int], set[str]] = {}
            for name, initial, updated in loop.carried_bindings:
                carried_names.setdefault(
                    (int(updated), int(initial)), set()
                ).add(str(name))
            for (updated, initial), names in carried_names.items():
                _post_loop_carried_binding(
                    graph, int(loop.node_id), updated, initial,
                    tuple(sorted(names)),
                )
        carried_aliases = tuple(dict.fromkeys(
            (
                int(updated),
                int(initial),
            )
            for _name, initial, updated in loop.carried_bindings
            if int(updated) != int(initial)
            # Callsite structural specialization can prove the only branch
            # containing this update unreachable. The carried identity then
            # has no backedge value in the specialized graph.
            and int(updated) in graph.G
            # An IndexedStore is the write instruction for resident table
            # storage, not a newly produced table value.  The table pointer
            # remains the same across iterations; requiring this instruction
            # as a Phi backedge invents a value result that Store cannot and
            # should not produce.
            and graph.G.nodes[int(updated)].get("type") != "IndexedStore"
        ))
        def guarded_expression(
            chain: tuple[tuple[int, bool], ...],
        ) -> ControlExpression | None:
            """Conjoin every enclosing predicate, outermost first."""

            combined: ControlExpression | None = None
            for predicate_value_id, expect_true in chain:
                term = structured_control_expression(int(predicate_value_id))
                if term is None:
                    term = ControlExpression(
                        "value", value_id=int(predicate_value_id)
                    )
                if not expect_true:
                    term = ControlExpression("not", (term,))
                combined = (
                    term if combined is None
                    else ControlExpression("and", (combined, term))
                )
            return combined

        body_items: list[tuple[int, object]] = [
            (
                body_region_positions[region_index],
                StatementBlock((f"__scheduled_region_{region_index}__",)),
            )
            for region_index in body_region_indices
        ]
        # A break/continue ending an ``if`` arm is placed inside that arm by
        # the conditional program (the arm's values dominate the edge there);
        # every other site is placed here at its lexical position, guarded
        # by EVERY enclosing predicate (a site two ``if``s deep must not
        # fire when the outer predicate is false).
        body_region_nodes = {
            int(member)
            for index in body_region_indices
            for member in regions[index]
        }

        def node_line(value_id: int) -> int | None:
            data = graph.G.nodes.get(int(value_id)) or {}
            line = (data.get("source_span") or {}).get("line")
            if line is None:
                line = getattr(data.get("expr_obj"), "lineno", None)
            return None if line is None else int(line)

        def sibling_arm_span(
            arm_span: tuple[int, int],
        ) -> tuple[int, int] | None:
            """Line span of the other arm of the ``if`` that holds ``arm_span``."""

            def span_of(statements: list[ast.stmt]) -> tuple[int, int]:
                return (
                    min(int(getattr(item, "lineno", -1)) for item in statements),
                    max(int(getattr(
                        item, "end_lineno", getattr(item, "lineno", -1),
                    )) for item in statements),
                )

            loop_syntax = graph.G.nodes[int(loop.node_id)].get("expr_obj")
            for candidate in ast.walk(loop_syntax) if loop_syntax else ():
                if not isinstance(candidate, ast.If):
                    continue
                for arm, other in (
                    (candidate.body, candidate.orelse),
                    (candidate.orelse, candidate.body),
                ):
                    if arm and other and span_of(arm) == tuple(arm_span):
                        return span_of(other)
            return None

        def arm_owned_site(site_id):
            from .control_activity import binding, _ingested_kind
            from .concordance_declarations import SOURCE_ACTIVITY_NODE
            from .identity_concordance import current_identity_book
            book = current_identity_book()
            points, _cell = binding(graph, int(site_id))
            loop_points, _loop_cell = binding(graph, int(loop.node_id))
            if points is None or loop_points is None:
                raise ValueError('loop control site has no ingested ownership')
            controls = {}
            for node in graph.G:
                if _ingested_kind(graph, int(node)) not in {'If', 'IfExp', 'BoolOp'}:
                    continue
                control_points, _binding = binding(graph, int(node))
                if control_points is not None:
                    controls[control_points[0].row[1]] = int(node)
            _kind, owners = book.page(SOURCE_ACTIVITY_NODE).cell(points[0].row, points[0].column)
            for occurrence, arm in reversed(owners):
                if occurrence == loop_points[0].row[1]:
                    return False
                if occurrence in controls and arm in {'body', 'orelse'}:
                    return True
            return False

        from .loop_site_facts import site_values as read_site_values
        body_items.extend(
            (
                lexical_position[site_id],
                LoopControlBlock(
                    action,
                    chain[-1][0] if chain else None,
                    True,
                    guarded_expression(chain),
                    source_action=action,
                    site_node_id=int(site_id),
                    site_values=tuple(site_values),
                    site_state_cell=read_site_values(graph, int(site_id), int(loop.node_id))[1],
                ),
            )
            for site_id, action, chain, site_values, arm_span
            in loop.control_sites
            if site_id in lexical_position
            and not arm_owned_site(int(site_id))
        )


        # A source ``return`` inside the body is a loop exit that leaves the
        # FUNCTION, carrying its own slot values: placed at its lexical
        # position (like break/continue) so the non-returning path's later
        # work never runs on the returning path, and guarded by every
        # enclosing predicate rather than the innermost only.
        #
        # Each authored return is its own site: positioned by its CONSTRUCT
        # (``return_construct_position``), never dropped because the value
        # it returns is not a body node (``return m`` of a parameter).  The
        # position hint orders it after that node only when it is a body
        # node, and only then names it as the edge's ``site_node_id``.
        def return_position(node_id, slot_values, span):
            positions = [
                lexical_position[int(value_id)]
                for value_id in (node_id, *slot_values)
                if value_id is not None and int(value_id) in lexical_position
            ]
            if span in return_construct_position:
                positions.append(return_construct_position[span])
            elif node_id is None or node_id not in lexical_position:
                return None
            return max(positions) if positions else None

        for node_id, chain, slot_values, (site_cell, span) in loop.return_controls:
            position = return_position(node_id, slot_values, span)
            if position is None:
                continue
            body_items.append((
                position,
                LoopControlBlock(
                    "return",
                    chain[-1][0] if chain else None,
                    True,
                    guarded_expression(chain),
                    source_action="return",
                    site_node_id=(
                        int(node_id) if node_id is not None
                        and node_id in lexical_position else None
                    ),
                    return_value_ids=tuple(slot_values),
                    return_site_cell=site_cell,
                ),
            ))
        def validation_block(
            node_id, predicate_value_id, expect_true, diagnostic_value_ids,
        ):
            expression = graph.G.nodes[node_id].get("expr_obj")
            return ValidationBlock(
                predicate_value_id,
                error_code=node_id,
                expect_true=expect_true,
                predicate_expression=structured_control_expression(
                    predicate_value_id
                ),
                extraction_identity=(
                    f"builtins.{expression.exc.func.id}"
                    if isinstance(expression, ast.Raise)
                    and isinstance(expression.exc, ast.Call)
                    and isinstance(expression.exc.func, ast.Name)
                    else None
                ),
                diagnostic_value_ids=diagnostic_value_ids,
            )

        # Program: ``for i in range(n): if i == 6: if i > 20 or not allow:
        # raise ...`` (``_validate_row``'s ``if item is NEW:`` arm).  Wrong
        # record: the inner guard was placed at the loop-body level after the
        # outer conditional, re-evaluating ``i > 20`` where only the arm
        # computes it (audit ``use-not-dominated``).  Rule: a guard that is a
        # direct statement of the loop body runs at its lexical position; a
        # guard nested in another ``if`` of the body is handed, keyed by its
        # raise node, to the producer-region placement, which puts it after
        # the region computing its predicate -- inside that arm.
        if nested_validations:
            handed = dict(
                graph.G.graph.get("arm_nested_loop_validations") or {}
            )
            for item in nested_validations:
                handed[int(item[0])] = validation_block(*item)
            graph.G.graph["arm_nested_loop_validations"] = handed
        body_items.extend(
            (
                lexical_position[node_id],
                ValidationBlock(
                    predicate_value_id,
                    error_code=node_id,
                    expect_true=expect_true,
                    predicate_expression=structured_control_expression(
                        predicate_value_id
                    ),
                    extraction_identity=(
                        f"builtins.{expression.exc.func.id}"
                        if isinstance((expression := graph.G.nodes[node_id].get(
                            "expr_obj"
                        )), ast.Raise)
                        and isinstance(expression.exc, ast.Call)
                        and isinstance(expression.exc.func, ast.Name)
                        else None
                    ),
                    diagnostic_value_ids=diagnostic_value_ids,
                ),
            )
            for (
                node_id, predicate_value_id, expect_true,
                diagnostic_value_ids,
            ) in validations
            if node_id in lexical_position
        )
        for yield_id, publish_value_id, publish_count_id in loop.publication_nodes:
            if yield_id not in lexical_position:
                continue
            predicate = next((
                int(parent)
                for _owner_id, owner in graph.G.nodes(data=True)
                if any(
                    int(candidate) == int(yield_id) and str(role) == "body"
                    for candidate, role in (owner.get("parents") or ())
                )
                for parent, role in (owner.get("parents") or ())
                if str(role) == "test"
            ), None)
            body_items.append((
                lexical_position[yield_id],
                StreamPublishBlock(
                    stream_id=0,
                    value_id=publish_value_id,
                    payload_value_ids=tuple(map(int, (
                        graph.G.nodes[publish_value_id].get(
                            "attributes", {}
                        ).get("aggregate_leaf_value_ids", ())
                    ))),
                    count_value_id=publish_count_id,
                    predicate_value_id=predicate,
                ),
            ))
        scheduled_body = SequenceBlock(tuple(
            block for _position, block in sorted(
                body_items, key=lambda item: item[0]
            )
        ))
        terminal_controls = tuple(
            LoopControlBlock(
                "break",
                predicate_value_id,
                expect_true,
                (
                    None if predicate_value_id is None
                    else structured_control_expression(predicate_value_id)
                ),
                source_action="loop-return",
            )
            for _node_id, predicate_value_id, expect_true in loop.return_nodes
        )

        def planned_root():
            # The materialized ports (name -> LoopResult id) are the graph's
            # own statement of what each carried name means after the loop;
            # pair them with the discovery's (name, initial, updated) so the
            # SSA lowering can bind each port to its carried Phi's exit.
            loop_ports = dict(
                (
                    graph.G.nodes[int(loop.node_id)].get("attributes") or {}
                ).get("loop_result_ports") or {}
            ) if int(loop.node_id) in graph.G else {}
            carried_names = {str(name) for name, _i, _u in loop.carried_bindings}
            result_ports = (
                *(
                    (int(loop_ports[str(name)]), int(initial), int(updated))
                    for name, initial, updated in loop.carried_bindings
                    if str(name) in loop_ports
                ),
                # A break-bound port has no backedge version: its exit Phi
                # merges the pre-loop identity with the break edges.
                *(
                    (int(loop_ports[str(name)]), int(initial), int(initial))
                    for name, initial, _continuation in loop.break_bindings
                    if str(name) in loop_ports and str(name) not in carried_names
                ),
            )
            control_site_ids = tuple(
                int(site_id) for site_id, _a, _c, _v, _o in loop.control_sites
            )
            # A carried seed that is a literal in the graph (``peak = 0.0``)
            # may be folded away by region planning; carry the literal so the
            # SSA lowering emits a Const instead of a producerless argument.
            carried_seeds = []
            for _name, initial, _updated in loop.carried_bindings:
                initial = int(initial)
                if initial not in graph.G:
                    continue
                seed_data = graph.G.nodes[initial]
                if str(seed_data.get("type")) not in {
                    "Const", "const", "Constant",
                }:
                    continue
                literal = seed_data.get("constant")
                if literal is None:
                    literal = (seed_data.get("attributes") or {}).get("value")
                # run_superstep's integer iters=0 was converted to 0.0 here;
                # its Add backedge remains int64. Keep the source literal's
                # representation for the control-owned seed, including bool.
                if isinstance(literal, (bool, int, float)):
                    carried_seeds.append((initial, literal))
            carried_seeds = tuple(carried_seeds)
            if loop.source_type == "While":
                return WhileBlock(
                    predicate_value_id=int(loop.condition_nodes[0]),
                    condition=SequenceBlock(tuple(
                        StatementBlock((f"__scheduled_region_{index}__",))
                        for index in condition_region_indices
                    )),
                    body=scheduled_body,
                    carried_aliases=carried_aliases,
                    result_ports=result_ports,
                    control_site_ids=control_site_ids,
                    carried_seeds=carried_seeds,
                    recursion_region_id=recursion_region_id,
                    predicate_expression=while_predicate_expression,
                    sequence_mutations=sequence_mutations,
                    source_loop_node_id=int(loop.node_id),
                    terminal_controls=terminal_controls,
                )
            step_expression = (
                bound_expressions.get("step", "1")
                if loop.step is None else str(loop.step)
            )
            if reverse_iterable:
                step_expression = "-1"
            iterable_extent_expression = (
                _spliced_tuple_extent(
                    graph.G, int(iterable_extent_id)
                ) or f"__iterable_extent_{iterable_extent_id}__"
            ) if iterable_extent_id is not None else None
            # A counted loop's exclusive bound is only a ceiling while the
            # step is positive.  ``range(n - 1, -1, -1)`` counts DOWN, and its
            # ``-1`` is a floor: the forward ``lt`` test is false on the first
            # iteration, so the body never runs and every value the loop was
            # to publish stays at its seed.  The adjoint lowering already
            # states this pairing (a negative step with ``gt``); an authored
            # reverse range is the same loop and gets the same comparison.
            # Only a step PROVEN negative flips it -- a step that is still an
            # expression keeps the forward reading it has always had.
            try:
                literal_step = int(str(step_expression).strip())
            except ValueError:
                literal_step = None
            return LoopBlock(
                induction=induction_name,
                comparison="gt" if (
                    literal_step is not None and literal_step < 0
                ) else "lt",
                result_ports=result_ports,
                control_site_ids=control_site_ids,
                carried_seeds=carried_seeds,
                start=(
                    f"({iterable_extent_expression} - 1)"
                    if reverse_iterable else
                    bound_expressions.get("start", "0")
                    if loop.start is None else str(loop.start)
                ),
                stop="-1" if reverse_iterable else str(loop.stop) if loop.stop is not None else (
                    str(len(plan.semantic.domain.source_value_ids))
                    if (
                        plan.semantic is not None
                        and isinstance(plan.semantic.domain, IterableDomain)
                        and plan.semantic.domain.access
                        is IterableAccess.CLOSURE_AGGREGATE
                        and plan.semantic.domain.source_value_ids
                    )
                    else (
                        "min(" + ", ".join(
                            str(closed_lengths[source_id]) if source_id in closed_lengths
                            else f"__iterable_extent_{source_id}__"
                            for source_id in iterable_extent_ids
                        ) + ")"
                        if len(iterable_extent_ids) > 1
                        else iterable_extent_expression
                    )
                    if loop.stop_node is None and loop.iterable_node is not None
                    and loop.iterable_constant is None
                    else str(len(loop.iterable_constant))
                    if loop.iterable_constant is not None
                    else bound_expressions.get(
                        "stop", f"u_control_{loop.stop_node}"
                    )
                ),
                step=step_expression,
                body=scheduled_body,
                carried_aliases=carried_aliases,
                parallel_iterations=bool(
                    not prefer_c_dispatch
                    and plan.semantic is not None
                    and plan.semantic.policy.allow_parallel_iterations
                ),
                dispatch_shell="c" if prefer_c_dispatch else "glsl",
                recursion_region_id=recursion_region_id,
                schedule_preference=str(
                    graph.G.graph.get(
                        "deployment_schedule_preference", "alap"
                    )
                ),
                sequence_mutations=sequence_mutations,
                terminal_controls=terminal_controls,
                source_loop_node_id=int(loop.node_id),
            )
        trip_count = loop.trip_count
        removed = (
            None
            if trip_count is None
            else max(0, trip_count * len(region_indices) - len(region_indices))
        )
        # A retained extensive loop around a few coarse shader closures is a
        # dispatch program, not shader-internal control.  Dissolve it to a C
        # command shell by default.  Dense loops with many numerical regions
        # remain candidates for genuine same-ABI GLSL fusion/workgroup
        # mapping; they are not serialized into thousands of C commands.
        prefer_c_dispatch = bool(
            not blockers
            and loop.iterator_kind == "arithmetic_sequence"
            and not loop.carried_bindings
            and bool(loop.state_effects or loop.iteration_outputs)
            and 0 < len(region_indices) <= 4
            and (
                trip_count is None
                or trip_count > int(
                    (
                        plan.semantic.policy.unroll_limit
                        if plan.semantic is not None
                        and plan.semantic.policy.unroll_limit is not None
                        else 8
                    )
                )
            )
            and not loop.backpressured_output
        )
        reductions.append(LoopShaderReduction(
            loop_node_id=loop.node_id,
            region_indices=region_indices,
            carried_bindings=loop.carried_bindings,
            collapsible=not blockers,
            blockers=tuple(blockers),
            estimated_dispatches_removed=removed,
            control_program=(
                None
                if blockers
                else ControlProgram(
                    region_indices=region_indices,
                    uniforms=tuple(
                        ControlUniform(
                            f"u_control_{node_id}",
                            int(node_id),
                        )
                        for node_id in bound_uniform_ids
                    ),
                    value_aliases=tuple(
                        dict.fromkeys(
                            (
                                int(alias),
                                int(initial),
                            )
                            for name, initial, updated
                            in loop.carried_bindings
                            for alias in (
                                *tuple(identity_table.get(name, ())),
                                updated,
                            )
                            if int(alias) != int(initial)
                        )
                    ),
                    iterable_bindings=(
                        (
                            int(iterable_source_id),
                            int(loop.target_bindings[0][1]),
                            induction_name,
                        ),
                    )
                    if (
                        loop.stop is None
                        and loop.stop_node is None
                        and loop.iterable_node is not None
                        and len(loop.target_bindings) == 1
                        and loop.iterable_constant is None
                        and not reverse_iterable
                    )
                    else (),
                    static_iterable_bindings=tuple(
                        (*binding, items) for binding, items in closed_string_columns.items()
                    ) + (tuple(
                        (
                            int(loop.iterable_node),
                            int(target_id),
                            induction_name,
                            tuple(
                                (
                                    _item_at_target_path(
                                        item,
                                        loop.target_paths[position]
                                        if position < len(loop.target_paths)
                                        else (position,),
                                    )
                                    if len(loop.target_bindings) > 1
                                    else item
                                )
                                for item in loop.iterable_constant
                            ),
                        )
                        for position, (_name, target_id)
                        in enumerate(loop.target_bindings)
                    )
                    if (
                        loop.stop is None
                        and loop.stop_node is None
                        and loop.iterable_node is not None
                        and bool(loop.target_bindings)
                        and loop.iterable_constant is not None
                    )
                    else ()),
                    collection_bindings=(
                        ()
                        if loop.iteration_outputs
                        else planned_collection_bindings(
                            graph,
                            loop,
                            frozenset(
                                node_id
                                for region in regions
                                for node_id in region
                            ),
                        )
                    ),
                    closure_iterable_bindings=(
                        (
                            int(loop.iterable_node),
                            int(loop.target_bindings[0][1]),
                            induction_name,
                            tuple(
                                int(value_id)
                                for value_id in (
                                    plan.semantic.domain.source_value_ids
                                )
                            ),
                        ),
                    )
                    if (
                        plan.semantic is not None
                        and isinstance(
                            plan.semantic.domain, IterableDomain
                        )
                        and plan.semantic.domain.access
                        is IterableAccess.CLOSURE_AGGREGATE
                        and plan.semantic.domain.source_value_ids
                        and loop.iterable_node is not None
                        and len(loop.target_bindings) == 1
                    )
                    else (),
                    projected_iterable_bindings=(
                        projected_iterable_bindings
                    ),
                    induction_offsets=induction_offsets,
                    specialized_conditional_node_ids=(
                        specialized_conditional_node_ids
                    ),
                    recursion_regions=tuple(
                        region
                        for region in recursion_regions
                        if region.region_id == recursion_region_id
                    ),
                    root=planned_root(),
                )
            ),
            preferred_shell=("c" if prefer_c_dispatch else "glsl"),
            dispatch_closure_count=len(region_indices),
            structurally_owned_region_indices=(
                structurally_owned_region_indices
            ),
            domain_region_indices=tuple(sorted(domain_regions)),
        ))
        if control_work is not None and reductions[-1].control_program is not None:
            from .concordance_declarations import CONTROL_PROGRAM_BUILD
            from .control_source import post_control_program
            post_control_program(graph, reductions[-1].control_program, stage=CONTROL_PROGRAM_BUILD,
                                 cause=(control_work,), label=('loop_control', int(loop.node_id)))
    return tuple(reductions)


def indent_source(lines: Iterable[str], spaces: int = 4) -> tuple[str, ...]:
    prefix = " " * int(spaces)
    return tuple(prefix + line if line else line for line in lines)


__all__ = [
    "LoopBackendCapabilities",
    "LoopComposer",
    "LoopDescriptor",
    "LoopPlan",
    "LoopShaderReduction",
    "LoopStrategy",
    "analyze_shader_loop_reductions",
    "bind_control_deployments_to_regions",
    "evaporate_unrolled_loops",
    "indent_source",
    "materialize_retained_loop_ports",
    "planned_collection_bindings",
]
