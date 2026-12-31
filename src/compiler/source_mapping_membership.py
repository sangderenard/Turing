"""Prove key membership and value origin for versions of a fresh mapping."""

import ast
from collections import defaultdict

from .concordance_declarations import (
    CANONICAL_VALUE, NAME_BINDING, READ_SCOPE_FORK, REDUCTION, SEMANTIC_OUTPUT,
    SOURCE_ACTIVITY_EDGE, SOURCE_ACTIVITY_NODE, SOURCE_AGGREGATE_LAYOUT,
    SOURCE_AGGREGATE_VALUE_ORIGIN, SOURCE_CLOSURE_FREE_NAMES, SOURCE_VALUE_CLASS,
    SOURCE_LITERAL_VALUE, SOURCE_MAPPING_DISPLAY_ROWS, SOURCE_SEQUENCE_MUTATION,
)
from .concorded_literals import literal
from .control_activity import binding as activity_binding
from .identity_concordance import Derived, Mode
from .process_graph_facts import local_operands
from .source_evidence_resolver import ClassEvidence, require_class


_LITERAL_KEYS = {str, int, bool, bytes, type(None)}


def mapping_get_operands(graph, node, links):
    """Read the operands of an ordinary bound get on a proved builtin map."""
    expr = graph.G.nodes[node].get("expr_obj")
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "get" and len(expr.args) in {1, 2} and not expr.keywords
            and not any(isinstance(argument, ast.Starred) for argument in expr.args)):
        return None
    expected = {"operand", *(f"arg:{index}" for index in range(len(expr.args)))}
    values = {role: value for value, role in links}
    if len(links) == len(expected) and set(values) == expected:
        return values
    return None


def _read_scope_lineage(book, value):
    visited = set()
    while value is not None and value.page == CANONICAL_VALUE and value not in visited:
        visited.add(value)
        yield value
        originals = tuple(parent for parent, stage in book.edges_into(value)
                          if stage == READ_SCOPE_FORK and parent.page == CANONICAL_VALUE)
        value = originals[0] if len(originals) == 1 else None


def mapping_value_origin(book, value, class_identity):
    """Find the source value selection on the exact read or its lexical fork."""
    for value in _read_scope_lineage(book, value):
        selection = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, value.row)
        if selection is not None and any(
            child.page == SOURCE_VALUE_CLASS
            and book.latest_ref(SOURCE_VALUE_CLASS, child.row) == child
            and book.page(SOURCE_VALUE_CLASS).cell(child.row, child.column)[:2] == (class_identity, 1)
            for child, _ in book.edges_out_of(selection)
        ):
            return selection
    return None


def source_captured_values(graph, book):
    """Read local bindings reachable through a nested function's environment."""
    from ..common.tensors.topological_reducer import _source_numeric_scope

    closure_page = book.page(SOURCE_CLOSURE_FREE_NAMES)
    captures = tuple(book.latest_ref(SOURCE_CLOSURE_FREE_NAMES, row)
                     for row in closure_page.scope_rows(_source_numeric_scope(graph)))
    free_names = {name for cell in captures for name in closure_page.cell(cell.row, cell.column)[2]}
    names = book.page(NAME_BINDING)
    output_scope = graph.G.graph.get("lexical_read_scope")
    captured_bindings = {names.latest(row).value_id for row in names.scope_rows(output_scope)
                         if row[1] in free_names}
    return captured_bindings, captures


def source_mapping_version_reader(graph, book):
    """Build the proof query for a single graph's private builtin mappings."""
    from ..common.tensors.topological_reducer import _source_numeric_scope, node_identity_cell

    scope = _source_numeric_scope(graph)
    writes_page = book.page(SOURCE_SEQUENCE_MUTATION)
    activity_edges = None
    output_page = book.page(SEMANTIC_OUTPUT)
    output_scope = graph.G.graph.get("lexical_read_scope")
    outputs = {output_page.latest(row)[1] for row in output_page.scope_rows(output_scope)}
    captured_bindings, captures = source_captured_values(graph, book)

    def store_entry(members, key, index, value):
        # Equal keys keep the first key object and insertion position.
        if key in members:
            index = members[key][0]
        members[key] = (index, value)

    def after(read, store):
        nonlocal activity_edges
        read_points, read_binding = activity_binding(graph, read, book=book)
        store_points, store_binding = activity_binding(graph, store, book=book)
        if read_points is None or store_points is None:
            return None
        start, target = read_points[1], store_points[0]
        if any(book.page(SOURCE_ACTIVITY_NODE).cell(point.row, point.column)[1]
               for point in (start, target)):
            return None
        if activity_edges is None:
            outgoing, incoming = defaultdict(list), defaultdict(list)
            for row in book.page(SOURCE_ACTIVITY_EDGE).scope_rows(start.row[0]):
                edge = book.latest_ref(SOURCE_ACTIVITY_EDGE, row)
                outgoing[row[1]].append(edge)
                incoming[row[2]].append(edge)
            activity_edges = outgoing, incoming
        outgoing, incoming = activity_edges
        current, visited = start, set()
        proof = [read_binding, store_binding, start, target]
        while current != target:
            edges = outgoing[current]
            if current in visited or len(edges) != 1:
                return None
            visited.add(current)
            edge, = edges
            current = edge.row[2]
            if edge.row[3] != "flow" or len(incoming[current]) != 1:
                return None
            proof.append(edge)
        return tuple(proof)

    def store_shape(node):
        write = book.latest_ref(SOURCE_SEQUENCE_MUTATION, (scope, node))
        if write is None:
            return None
        base, method, policy, args, kind = writes_page.cell(write.row, write.column)
        if (method, policy, kind) != ("setitem", "unique", "mapping") or len(args) != 2:
            return None
        links, operands = local_operands(graph, node)
        if len(links) != 3 or set(links) != {(base, "base"), (args[0], "index"), (args[1], "value")}:
            return None
        key, evidence = literal(graph, args[0])
        if type(key) not in _LITERAL_KEYS:
            return None
        return base, key, (args[0], args[1]), (write, operands, *evidence)

    def display_operands(node):
        syntax = graph.G.nodes[node].get("expr_obj")
        if not isinstance(syntax, ast.Dict):
            return None
        links, operands = local_operands(graph, node)
        keys = [value for value, role in links if role == "keys"]
        payloads = [value for value, role in links if role == "values"]
        if (len(links) != len(keys) + len(payloads) or len(payloads) != len(syntax.keys)
                or len(keys) != sum(key is not None for key in syntax.keys)):
            return None
        source_keys = iter(keys)
        return tuple(
            (None if key is None else next(source_keys), value)
            for key, value in zip(syntax.keys, payloads, strict=True)
        ), operands

    def version_members(read, node, active=frozenset(), *, at_birth=False):
        demand = (int(read), int(node), at_birth)
        if demand in active:
            return None
        active = active | {demand}
        visited, writes, causes = set(), [], []
        while graph.G.nodes[node].get("type") == "IndexedStore":
            write = store_shape(node)
            if at_birth or node in visited or write is None:
                return None
            visited.add(node)
            node, key, value, proof = write
            writes.append((key, value))
            causes.extend(proof)
        root = node
        layout = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, node_identity_cell(graph, root).row)
        display = display_operands(root)
        if display is None or layout is None:
            return None
        items, display_cell = display
        causes.extend((layout, display_cell))
        members = {}
        for key_node, value_node in items:
            if key_node is None:
                spread = version_members(root, value_node, active)
                if spread is None:
                    return None
                spread_members, proof = spread
                for key, (index, value) in spread_members.items():
                    store_entry(members, key, index, value)
                causes.extend(proof)
            else:
                key, proof = literal(graph, key_node)
                if type(key) not in _LITERAL_KEYS:
                    return None
                store_entry(members, key, key_node, value_node)
                causes.extend(proof)
        if at_birth:
            return members, tuple(causes)
        # Every visible reference to the allocation must be accounted for.
        # A write through a different alias cursor is safe only when the
        # original control graph puts it after this read.
        pending, seen = [root], set()
        while pending:
            version = pending.pop()
            if version in seen:
                continue
            if version in captured_bindings:
                # A nested function can reach the map without a local graph
                # edge from the allocation to the call.
                return None
            seen.add(version)
            for use in graph.G.successors(version):
                links, operands = local_operands(graph, use)
                data = graph.G.nodes[use]
                expr = data.get("expr_obj")
                if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], (ast.In, ast.NotIn)):
                    if (version, "rhs") not in links or any(value == version and role != "rhs" for value, role in links):
                        return None
                elif data.get("type") == "Indexed" and (version, "base") in links:
                    if any(value == version and role != "base" for value, role in links):
                        return None
                elif (isinstance(expr, ast.Attribute) and expr.attr == "get"
                      and links == ((version, "value"),) and use not in outputs
                      and not graph.G.out_degree(use)):
                    # The bound method is sometimes an unused lowering
                    # operand. A method value that escapes can expose the map.
                    pass
                elif (lookup := mapping_get_operands(graph, use, links)) is not None:
                    if (lookup["operand"] != version or version in {
                        value for value, role in links if role != "operand"
                    }):
                        return None
                    key, key_proof = literal(graph, lookup["arg:0"])
                    if type(key) not in _LITERAL_KEYS:
                        return None
                    causes.extend(key_proof)
                elif data.get("type") == "IndexedStore":
                    write = store_shape(use)
                    if write is None or write[0] != version or write[2][1] in {root, *visited, *seen}:
                        return None
                    if use not in visited:
                        ordered_after = after(read, use)
                        if ordered_after is None:
                            return None
                        causes.extend(ordered_after)
                    pending.append(use)
                    causes.extend(write[3])
                elif isinstance(expr, ast.Dict):
                    spread = display_operands(use)
                    if (spread is None or (None, version) not in spread[0]
                            or any(key == version or value == version and key is not None
                                   for key, value in spread[0])):
                        return None
                    # A dict unpack copies the mapping's entries at that
                    # site. It does not hand out the mapping itself.
                    operands = spread[1]
                elif isinstance(expr, ast.Call) and (version, "kwargs") in links:
                    if (not any(keyword.arg is None for keyword in expr.keywords)
                            or any(value == version and role != "kwargs" for value, role in links)):
                        return None
                else:
                    return None
                causes.append(operands)
        for key, (index, value) in reversed(writes):
            store_entry(members, key, index, value)
        return members, (*causes, *captures)
    return version_members


def source_mapping_display_rows(graph, node, book):
    """Record the exact physical rows of a source dict unpack."""
    from ..common.tensors.topological_reducer import node_identity_cell

    subject = node_identity_cell(graph, node)
    for source in _read_scope_lineage(book, subject):
        prior = book.current_ref(SOURCE_MAPPING_DISPLAY_ROWS, source.row)
        if prior is None:
            continue
        original = book.page(SOURCE_MAPPING_DISPLAY_ROWS).cell(prior.row, prior.column)
        if source == subject:
            return original, prior
        members = {cell for _, key, value in original for cell in (key, value)}
        if not all(cell.row[-1] in graph.G for cell in members):
            continue
        current = {cell: node_identity_cell(graph, cell.row[-1]) for cell in members}
        if not all(cell in _read_scope_lineage(book, current[cell]) for cell in members):
            continue
        rows = tuple((name, current[key], current[value]) for name, key, value in original)
        evidence = (source, prior)
        break
    else:
        proved = source_mapping_version_reader(graph, book)(node, node, at_birth=True)
        if proved is None:
            return None
        members, evidence = proved
        rows = tuple(
            (key, node_identity_cell(graph, index), node_identity_cell(graph, payload))
            for key, (index, payload) in members.items()
        )
    receipt = book.post(
        SOURCE_MAPPING_DISPLAY_ROWS, subject.row, rows, stage=REDUCTION, mode=Mode.CONCORD,
        provenance=Derived(tuple(dict.fromkeys((
            subject, *evidence, *(cell for _, key, value in rows for cell in (key, value)),
        )))),
    )
    return rows, receipt


def post_local_mapping_versions(function_table, book):
    """Record exact reads without turning a later store into an earlier read."""
    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )

    for entry in function_table:
        graph = entry.graph
        if graph is None:
            continue
        scope = _source_numeric_scope(graph)
        version_members = source_mapping_version_reader(graph, book)

        for node, data in graph.G.nodes(data=True):
            expr = data.get("expr_obj")
            if isinstance(expr, ast.Dict) and None in expr.keys:
                source_mapping_display_rows(graph, node, book)
                continue
            membership = (isinstance(expr, ast.Compare) and len(expr.ops) == 1
                          and isinstance(expr.ops[0], (ast.In, ast.NotIn)))
            indexed = data.get("type") == "Indexed"
            bound_get = (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                         and expr.func.attr == "get")
            if not (membership or indexed or bound_get):
                continue
            links, operands = local_operands(graph, node)
            get = mapping_get_operands(graph, node, links) if bound_get else None
            if not membership and not indexed and get is None:
                continue
            if get is None:
                values = {role: value for value, role in links}
                key_role, base_role = ("lhs", "rhs") if membership else ("index", "base")
                if len(links) != 2 or set(values) != {key_role, base_role}:
                    continue
            else:
                values, key_role, base_role = get, "arg:0", "operand"
            key, key_proof = literal(graph, values[key_role])
            if type(key) not in _LITERAL_KEYS:
                continue
            proved = version_members(node, values[base_role])
            if proved is None:
                continue
            members, mapping_proof = proved
            subject = node_identity_cell(graph, node)
            causes = (subject, operands, *key_proof, *mapping_proof)
            if membership:
                book.post(
                    SOURCE_LITERAL_VALUE, subject.row, (key in members) == isinstance(expr.ops[0], ast.In),
                    stage=REDUCTION, mode=Mode.CONCORD,
                    provenance=Derived(tuple(dict.fromkeys(causes))),
                )
            elif key in members or get is not None:
                source = members[key][1] if key in members else get.get("arg:1")
                if source is None:
                    book.post(
                        SOURCE_LITERAL_VALUE, subject.row, None, stage=REDUCTION, mode=Mode.CONCORD,
                        provenance=Derived(tuple(dict.fromkeys(causes))),
                    )
                    continue
                original = node_identity_cell(graph, source)
                selection = book.post(
                    SOURCE_AGGREGATE_VALUE_ORIGIN, subject.row, original,
                    stage=REDUCTION, mode=Mode.CONCORD,
                    provenance=Derived(tuple(dict.fromkeys((*causes, original)))),
                )
                value = require_class(scope, source, book=book)
                if isinstance(value, ClassEvidence) and book.latest_ref(SOURCE_VALUE_CLASS, (scope, node)) is None:
                    _concord_source_value_class(
                        scope, node, value.class_identity, precision_limbs=value.precision_limbs,
                        source="source mapping value at read version",
                        provenance=Derived(tuple(dict.fromkeys((selection, value.subject_cell, *value.proof_cells)))),
                    )
