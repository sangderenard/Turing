"""Call-argument binding: positional/parameter naming, aggregate-leaf ledger lookup and expanded callsite argument edges."""

from __future__ import annotations

import ast
from typing import Any

from ..transmogrifier.graph.edge_roles import positional_argument_index


def _positional_argument_index(role: str) -> int | None:
    """Normalize the two ProcessGraph spellings used for positional edges.

    Delegates to the graph package, which owns edge roles and therefore
    owns the operator that reads them. Kept as a name here because callers
    in this module already use it; the implementation must not be a second
    copy, since the two would drift and a position is not a thing to be
    slightly wrong about.
    """

    return positional_argument_index(role)


def _method_parameter_layout(graph: Any) -> tuple[
    str | None, tuple[str, ...], tuple[str, ...]
]:
    """Return receiver, positional-call parameters, and every parameter.

    ProcessGraph parameter identities are SSA-oriented and their combined
    ``function_parameters`` tuple is not an ABI guarantee: in particular an
    instance receiver can appear after another parameter.  Call binding must
    identify the receiver as a receiver, not manufacture an offset into that
    tuple.  The source spellings ``self`` and ``cls`` are authoritative when
    retained; a source positional list is the fallback for unconventional
    receiver names.
    """

    metadata = graph.graph
    all_parameters = tuple(metadata.get("function_parameters", ()))
    # An explicit empty tuple is the authored signature of f(*args) or
    # f(*, key). Only older graphs lacking the layout need the fallback.
    declared = metadata.get("positional_parameters")
    if declared is None:
        excluded = {*metadata.get("keyword_only_parameters", ()), *_variadic_parameter_layout(graph)}
        declared = (name for name in all_parameters if name not in excluded)
    positional = tuple(declared)
    binding = metadata.get("method_binding")
    receiver = None
    if binding == "instance":
        receiver = next(
            (name for name in all_parameters if name == "self"),
            positional[0] if positional else None,
        )
    elif binding == "class":
        receiver = next(
            (name for name in all_parameters if name == "cls"),
            positional[0] if positional else None,
        )
    call_positional = tuple(
        name for name in positional if name != receiver
    )
    return receiver, call_positional, all_parameters


def _variadic_parameter_layout(graph: Any) -> tuple[str | None, str | None]:
    """Return the authored ``*args`` and ``**kwargs`` parameter identities.

    These identities are not positional parameters.  Reconstructing either
    one from the tail of ``function_parameters`` confuses ``*args`` with
    ``**kwargs`` and loses the source ABI distinction.  The extractor writes
    both fields directly from the function definition; call binding only
    reads that receipt.
    """

    metadata = graph.graph
    positional = metadata.get("variadic_positional_parameter")
    keyword = metadata.get("variadic_keyword_parameter")
    return (
        str(positional) if positional is not None else None,
        str(keyword) if keyword is not None else None,
    )


def positional_variadic_tail(call, signature, inputs):
    """Return the direct positional tail in Python order after fixed argument binding."""
    fixed = (*signature.posonlyargs, *signature.args)
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        raise ValueError("variadic call with starred arguments requires a proved expanded input")
    names = {param.arg for param in (*signature.args, *signature.kwonlyargs)}
    supplied = {param.arg for param in fixed[:len(call.args)]}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("variadic call requires an exact separate keyword binding")
        if kw.arg not in names or kw.arg in supplied:
            raise ValueError("variadic call has no distinct declared keyword binding")
        supplied.add(kw.arg)
    roles = tuple(f"arg:{i}" for i in range(len(fixed), len(call.args)))
    values = {role: parent for parent, role in inputs if role in roles}
    if len(values) != len(roles):
        raise ValueError("variadic input has an unresolved positional argument")
    return tuple((values[role], role) for role in roles)


def require_collected_variadic_formal(metadata, fixed_positional, edges):
    """Reject a call frame that would ignore or scalar-bind its remaining arguments."""
    name = metadata.get("variadic_positional_parameter")
    if name is None:
        return
    roles = tuple(str(role) for _, role in edges)
    if any((index := _positional_argument_index(role)) is not None and index >= len(fixed_positional)
           for role in roles):
        raise ValueError(f"call has positional values but no proved tuple binding for *{name}")
    packed = [role for role in roles if role.startswith("variadic:")]
    if packed and packed != [f"variadic:{name}"]:
        raise ValueError(f"call has a conflicting positional tuple binding for *{name}")


def _callsite_parameter_name(
    role: str,
    receiver: str | None,
    positional: tuple[str, ...],
) -> str | None:
    """Resolve one call edge through the callee's authored ABI layout.

    A bound-method receiver is an argument edge too.  It is spelled
    ``operand`` rather than ``arg:N`` in ProcessGraph, so consumers that only
    decoded positional/keyword roles silently omitted the exact record
    descriptor for ``self``.  Optional receiver fields were then lowered as
    always-present payload storage instead of payload/presence pairs.
    """

    position = _positional_argument_index(str(role))
    if position is not None and position < len(positional):
        return str(positional[position])
    if str(role) == "operand" and receiver is not None:
        return str(receiver)
    # Captured values are authored call edges too. Return-shape inference
    # must bind them just as the final call binder does; otherwise a tuple
    # return computed from a captured tensor has no member descriptors.
    if str(role).startswith(("kw:", "variadic:", "closure:")):
        return str(role).split(":", 1)[1]
    return None


def _record_aggregate_ledger_lookup(
    graph: Any, value_id: int, data: Any, attributes: Any, leaves: Any,
) -> None:
    """Put every ledger lookup on the book, found or not.

    This is the chokepoint every aggregate-member decision passes through,
    and a miss here is silent: no ledger means no callsite aggregate
    descriptors, so no indexed member leaves, so no ``parameter_member_
    formals`` receipt, so the members read as formals no caller can name --
    and the first thing that says so is the full-native contract at the far
    end of the build, naming value ids with nothing to tie them back to.

    ``restore(self, snapshot)`` is the live case.  Its snapshot comes from
    ``saved = state.copy_shallow() if rollback else None`` -- a CONDITIONAL
    producer.  The ledger belongs to ``copy_shallow()``'s own result node,
    and what the conditional node in between carries instead is what this
    record exists to show, without guessing at it.
    """
    try:
        from .identity_concordance import (
            authored_function_name,
            concordant_shape_transformation_state,
            current_identity_book,
            descriptor_from_shape_transformation_state,
        )

        owner = (
            graph.G.graph.get("function_name")
            or graph.G.graph.get("qualified_name")
            or graph.G.graph.get("function_ref")
        )
        interesting = {
            "aggregate_leaf_value_ids", "optional_presence",
            "conditional_member_bindings", "producer_kind", "aggregate_kind",
            "aggregate_index", "aggregate_parent_binding",
        }
        # An EMPTIED ledger -- the key present, the tuple empty -- is the
        # case worth the extra detail.  It is indistinguishable from "never
        # had one" to every reader, because the lookup below tests the
        # tuple's truth and not the key's presence.  The full attribute key
        # set fingerprints which writer produced the node, which is the one
        # thing the shorter record could not say.
        emptied = "aggregate_leaf_value_ids" in attributes and not leaves
        # Holding a ledger is not enough.  The consumer additionally
        # requires every leaf to still be RESIDENT in the graph
        # (``all(int(leaf) in caller.G ...)`` where callsite aggregate
        # descriptors are collected), and a ledger whose leaves were folded
        # away fails that test as silently as a missing ledger does.
        # ``_repair_missing_aggregate_leaf_projections`` is supposed to
        # rebuild those, but it declines whenever the stored descriptor
        # count does not match the leaf count, which leaves the dangling
        # ledger in place and nobody the wiser.
        resident = sum(1 for leaf in leaves if int(leaf) in graph.G)
        from ..common.tensors.topological_reducer import node_identity_cell
        from .concordance_declarations import (
            AGGREGATE_LEDGER, PLANNER_HIERARCHY,
        )
        from .identity_concordance import (
            ConcordanceRefusal, Derived, Mode,
        )

        ledger_book = current_identity_book()
        ledger_row = (str(owner), int(value_id), "ledger_lookup")
        ledger_fact = (
                "emptied" if emptied
                else "absent" if not leaves
                else "resident" if resident == len(leaves)
                else "dangling",
                len(leaves),
                resident,
                str(data.get("type") or data.get("op") or ""),
                type(data.get("expr_obj")).__name__,
                tuple(sorted(interesting.intersection(attributes))),
                *((
                    tuple(sorted(map(str, attributes))),
                    len(tuple(attributes.get("tensor_output_descriptors") or ())),
                ) if emptied else ()),
        )
        stored_ledger = ledger_book.pages.get(AGGREGATE_LEDGER.name)
        if stored_ledger is not None and stored_ledger.latest(ledger_row) == ledger_fact:
            return
        ledger_cells = []
        for ledger_node in (int(value_id), *(
            int(leaf) for leaf in leaves if int(leaf) in graph.G
        )):
            try:
                ledger_cells.append(node_identity_cell(graph, ledger_node))
            except ValueError:
                pass
        ledger_cells = tuple(dict.fromkeys(ledger_cells))
        if ledger_cells:
            try:
                ledger_book.post(
                    AGGREGATE_LEDGER, ledger_row, ledger_fact,
                    stage=PLANNER_HIERARCHY, provenance=Derived(ledger_cells),
                    mode=Mode.REVISE,
                )
                return
            except ConcordanceRefusal:
                pass
        raise ValueError(
            f"aggregate_ledger: no source cell for {ledger_row!r} -- the "
            "ledger lookup read nodes with no identity cell on the book"
        )
    except Exception:  # noqa: BLE001 -- diagnostics never fail a build
        pass


def _authored_aggregate_leaves(graph: Any, value_id: int) -> tuple[int, ...]:
    """Return the exact leaf ledger for an authored aggregate value.

    ``*value`` has its own AST node, while the aggregate ledger belongs to
    ``value``. Follow only that explicit Starred-to-value edge; absence of a
    ledger is absence of a compiler fact and must not trigger reconstruction
    from shapes, names, or neighboring values.
    """

    value_id = int(value_id)
    if value_id not in graph.G:
        return ()
    data = graph.G.nodes[value_id]
    attributes = data.get("attributes") or {}
    leaves = tuple(map(int, attributes.get("aggregate_leaf_value_ids", ())))
    _record_aggregate_ledger_lookup(graph, value_id, data, attributes, leaves)
    if leaves:
        return leaves
    if not isinstance(data.get("expr_obj"), ast.Starred):
        return ()
    sources = tuple(
        int(parent)
        for parent, role in data.get("parents") or ()
        if str(role) in {"value", "operand", "arg:0"}
    )
    if len(sources) != 1 or sources[0] not in graph.G:
        return ()
    source_attributes = graph.G.nodes[sources[0]].get("attributes") or {}
    return tuple(map(
        int, source_attributes.get("aggregate_leaf_value_ids", ()),
    ))


def _expanded_callsite_argument_edges(
    graph: Any, node_id: int,
) -> tuple[tuple[int, str], ...]:
    """Apply Python's positional ``*aggregate`` binding to graph edges.

    Expansion is permitted only from ProcessGraph's authored aggregate-leaf
    ledger. An unrecorded aggregate remains unexpanded so the missing source
    identity becomes an honest call-boundary error instead of an inferred ABI.
    """

    raw = tuple(
        (int(parent), str(role))
        for parent, role in graph.G.nodes[int(node_id)].get("parents") or ()
        if str(role) not in {"callee", "func", "definition"}
    )
    positional = sorted(
        (
            (_positional_argument_index(role), parent)
            for parent, role in raw
            if _positional_argument_index(role) is not None
        ),
        key=lambda item: int(item[0]),
    )
    non_positional = tuple(
        (parent, role)
        for parent, role in raw
        if _positional_argument_index(role) is None
    )
    expanded: list[tuple[int, str]] = []
    next_position = 0
    for original_position, parent in positional:
        next_position = max(next_position, int(original_position))
        parent_data = graph.G.nodes.get(int(parent), {})
        if isinstance(parent_data.get("expr_obj"), ast.Starred):
            leaves = _authored_aggregate_leaves(graph, int(parent))
            if leaves:
                expanded.extend(
                    (leaf, f"arg:{next_position + offset}")
                    for offset, leaf in enumerate(leaves)
                )
                next_position += len(leaves)
                continue
        expanded.append((int(parent), f"arg:{next_position}"))
        next_position += 1
    return (*expanded, *non_positional)


def _declared_output_terminals(
    graph: Any,
    *,
    produced_values: set[int] | None = None,
) -> dict[str, int]:
    """Expand structural return aggregates into their numerical SSA leaves."""

    identities = graph.G.graph.get("identity_table") or {}
    terminals: dict[str, int] = {}
    visiting: set[int] = set()

    def expand(name: str, node_id: int) -> None:
        node_id = int(node_id)
        if node_id in visiting or node_id not in graph.G:
            return
        visiting.add(node_id)
        data = graph.G.nodes[node_id]
        expression = data.get("expr_obj")
        attributes = data.get("attributes") or {}
        class_name = attributes.get("class_ref")
        if data.get("type") in {"LoopExit", "LoopResult"}:
            value_parent = next(
                (
                    int(parent)
                    for parent, role in (data.get("parents") or ())
                    if str(role) == "value"
                ),
                None,
            )
            if value_parent is not None:
                expand(name, value_parent)
        elif isinstance(expression, ast.Call) and class_name is not None:
            descriptor = (
                graph.G.graph.get("class_table", {}).get(class_name)
                or {}
            )
            fields = tuple(descriptor.get("fields") or ())
            parents = tuple(
                (int(parent), str(role))
                for parent, role in (data.get("parents") or ())
                if str(role) not in {"callee", "func", "definition"}
            )
            positional = {
                position: parent
                for parent, role in parents
                if (
                    position := _positional_argument_index(role)
                ) is not None
            }
            keywords = {
                role[3:]: parent
                for parent, role in parents
                if role.startswith("kw:")
            }
            for index, field in enumerate(fields):
                parent = keywords.get(field, positional.get(index))
                if parent is not None:
                    expand(f"{name}.{field}", parent)
        elif isinstance(
            expression, (ast.Tuple, ast.List)
        ):
            elements = [
                int(parent)
                for parent, role in (data.get("parents") or ())
                if str(role) in {"elts", "element", "item"}
            ]
            for index, parent in enumerate(elements):
                expand(f"{name}.{index}", parent)
        elif produced_values is None or node_id in produced_values:
            terminals[str(name)] = node_id
        visiting.remove(node_id)

    for name in graph.G.graph.get("function_outputs", ()):
        values = identities.get(name, ())
        if values:
            expand(str(name), int(values[-1]))
    return terminals


def _call_arguments(
    parents: tuple[tuple[int, str], ...],
    values: dict[int, Any],
    static_arguments: dict[str, Any] | None = None,
    graph: Any | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Reconstruct positional and keyword arguments from ProcessGraph roles."""

    positional: dict[int, Any] = {}
    starred: set[int] = set()
    keywords: dict[str, Any] = {}
    fallback_index = 1 << 30
    for parent, role_value in parents:
        role = str(role_value)
        if role == "kwargs":
            keywords.update(dict(values[parent]))
            continue
        if role == "args":
            for value in values[parent]:
                positional[len(positional)] = value
            continue
        if role.startswith("kw:"):
            keywords[role[3:]] = values[parent]
            continue
        if role in {"operand", "func", "callee"}:
            continue
        index = fallback_index
        declared = positional_argument_index(role)
        if declared is not None:
            index = declared
        elif role == "arg":
            # A bare, unnumbered positional edge: the only case where
            # arrival order legitimately decides, because the role states
            # no index of its own.
            index = len(positional)
        else:
            continue
        positional[index] = values[parent]
        if (
            graph is not None
            and parent in graph.G
            and isinstance(
                graph.G.nodes[parent].get("expr_obj"), ast.Starred
            )
        ):
            starred.add(index)
        fallback_index += 1
    for role, value in (static_arguments or {}).items():
        if role.startswith("kw:"):
            keywords[role[3:]] = value
        elif (index := _positional_argument_index(role)) is not None:
            positional[index] = value
    arguments = []
    for index in sorted(positional):
        value = positional[index]
        if index in starred:
            arguments.extend(value)
        else:
            arguments.append(value)
    return arguments, keywords
