"""Source aggregate reads follow the producer's identities across calls."""

import ast
from dataclasses import dataclass, replace
from functools import cache

import networkx as nx

from .call_argument_binding import _callsite_parameter_name, _method_parameter_layout, _variadic_parameter_layout
from .concordance_declarations import (
    CALLABLE_IDENTITY, FUNCTION_ADDRESS, FUNCTION_RETURN_ANNOTATION, NAME_BINDING, PARAMETER_ANNOTATION, REDUCTION,
    RETURN_SITE_CONTAINER, RETURN_SITE_SLOT, SEMANTIC_OUTPUT, SOURCE_ACTIVITY_CALL, SOURCE_ACTIVITY_EDGE,
    SOURCE_ACTIVITY_NODE, SOURCE_ACTIVITY_SCOPE,
    SOURCE_AGGREGATE_LAYOUT, SOURCE_AGGREGATE_VALUE_ORIGIN, SOURCE_CLOSURE_CAPTURE,
    SOURCE_FORMAL_ORDER, SOURCE_KEYWORD_FORMALS, SOURCE_MODULE_FUTURE_FEATURE, SOURCE_PARAMETER_DEFAULT,
    SOURCE_RETURNED_CLOSURE_CAPTURE, SOURCE_SEQUENCE_MUTATION, SOURCE_SPAN,
    SOURCE_VALUE_CLASS, STATIC_SYMBOL_DEFINITION,
    ContainerKind,
)
from .concorded_literals import literal, origin_cell
from .control_activity import binding as activity_binding, normal_exit_dominators
from .identity_concordance import Derived, Mode, Ref
from .process_graph_facts import local_operands
from .source_evidence_resolver import ClassEvidence, require_class
from .source_mapping_membership import mapping_get_operands, source_captured_values, source_mapping_version_reader
from ..transmogrifier.function_table import function_address_identity


@dataclass(frozen=True)
class CallFrame:
    caller: int
    call: int
    actuals: dict[int, "int | ValueOrigin"]
    keywords: dict[int, dict[str, "int | ValueOrigin"]]
    proofs: tuple
    parent: "CallFrame | None" = None
    open_keyword_packs: frozenset[int] = frozenset()
    excluded_keywords: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ValueOrigin:
    address: int
    node: int
    container: int | None = None
    frame: CallFrame | None = None
    proofs: tuple = ()
    definite: bool = True
    published_at: tuple[int, int] | None = None
    overwritten_keys: frozenset[str | int | bool] = frozenset()


@dataclass(frozen=True)
class SequenceRowEffects:
    keys: frozenset = frozenset()
    filters: tuple = ()
    proofs: tuple = ()


def post_source_aggregate_projections(function_table, book):
    """Publish the original values of proved reads, without copying storage."""
    from ..common.tensors.topological_reducer import (
        _concord_source_value_class, _source_numeric_scope, node_identity_cell,
    )

    entries = {int(entry.reference.address): entry for entry in function_table
               if entry.graph is not None}
    pending = set()
    pending_members = set()

    @cache
    def links(address, node):
        return local_operands(entries[address].graph, node)

    def identity(address, node):
        return node_identity_cell(entries[address].graph, node, book=book)

    def single_roles(address, node, roles):
        operands, receipt = links(address, node)
        values = {role: value for value, role in operands}
        if set(values) != set(roles) or len(values) != len(operands):
            return None
        return values, receipt

    def readers_only(address, node, allowed, origin):
        graph = entries[address].graph.G
        proofs = []
        for successor in graph.successors(node):
            if successor == allowed:
                continue
            presence = presence_observation(address, node, successor)
            if presence is not None:
                proofs.extend(presence)
                continue
            # Another read can share this aggregate only when it takes a
            # scalar. A second projection of mutable storage could mutate
            # the object that the demanded path is about to read.
            if graph.nodes[successor].get("type") != "Indexed":
                return None
            indexed = single_roles(address, successor, ("base", "index"))
            if indexed is None or indexed[0]["base"] != node:
                return None
            key, key_cells = literal(entries[address].graph, indexed[0]["index"])
            if type(key) not in {str, int, bool}:
                return None
            if key in origin.overwritten_keys:
                # A proved store supplies an immutable scalar, as must the
                # original slot if it exists. This use can observe the row
                # without lending out storage or claiming the old value.
                declared = declared_mapping_entry(replace(origin, overwritten_keys=frozenset()), key)
                if declared is None:
                    return None
                selected, original = declared
                scalar = () if selected is None else immutable_scalar(selected)
                if scalar is None:
                    return None
                proofs.extend((indexed[1], *key_cells, *original, *scalar))
                continue
            selected = member(origin, key)
            if selected is None:
                return None
            scalar = immutable_scalar(selected)
            if scalar is None:
                return None
            proofs.extend((indexed[1], *key_cells, *selected.proofs, *scalar))
        return tuple(proofs)

    def frame_value(address, node, frame):
        if frame is not None and node in frame.actuals:
            return frame_actual(frame, frame.actuals[node])
        return ValueOrigin(address, node, frame=frame)

    def frame_actual(frame, node):
        actual = node if isinstance(node, ValueOrigin) else frame_value(frame.caller, node, frame.parent)
        return replace(
            actual, container=frame.call if actual.address == frame.caller else actual.container,
            proofs=(*frame.proofs, *actual.proofs),
        )

    def member(origin, key):
        if key in origin.overwritten_keys:
            return None
        demand = (origin.address, origin.node, type(key), key)
        if demand in pending_members:
            return None
        pending_members.add(demand)
        try:
            expression = entries[origin.address].graph.G.nodes[origin.node].get("expr_obj")
            if isinstance(expression, ast.Call):
                return returned_member(origin, key)
            return declared_member(origin, key)
        finally:
            pending_members.remove(demand)

    def declared_mapping_entry(origin, key):
        """Return the value (or an exact absence) and the display's operand proof."""
        if key in origin.overwritten_keys:
            return None
        address, node, frame = origin.address, origin.node, origin.frame
        graph = entries[address].graph.G
        expression = graph.nodes[node].get("expr_obj")
        layout = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, identity(address, node).row)
        if layout is None or not isinstance(expression, ast.Dict):
            return None
        fact = book.page(layout.page).cell(layout.row, layout.column)
        if fact.aggregate_kind != "dict" or fact.conditional_cell is not None:
            return None
        operands, receipt = links(address, node)
        keys = [value for value, role in operands if role == "keys"]
        values = [value for value, role in operands if role == "values"]
        if len(values) != len(expression.keys) or len(keys) != sum(
            item is not None for item in expression.keys
        ):
            return None
        key_nodes = iter(keys)
        found, known = None, True
        proofs = [layout, receipt]
        for authored_key, value in zip(expression.keys, values, strict=True):
            if authored_key is None:
                supplied = None if frame is None else frame.keywords.get(value)
                if supplied is None or set(graph.successors(value)) != {node}:
                    return None
                proofs.extend(frame.proofs)
                if key in supplied:
                    found, known = frame_actual(frame, supplied[key]), True
                elif value in frame.open_keyword_packs and key not in frame.excluded_keywords:
                    # An opaque keyword pack can supply this key. A named
                    # formal cannot occur in the pack on a successful call.
                    found, known = None, False
                continue
            key_origin = frame_value(address, next(key_nodes), frame)
            name, cells = literal(entries[key_origin.address].graph, key_origin.node)
            if type(name) not in {str, int, bool}:
                return None
            proofs.extend((*key_origin.proofs, *cells))
            if name == key:
                found, known = frame_value(address, value, frame), True
        if not known:
            return None
        if found is not None:
            container = node if found.address == address else found.container
            found = ValueOrigin(found.address, found.node, container, found.frame, (*proofs, *found.proofs))
        return found, tuple(proofs)

    def declared_member(origin, key):
        address, node, frame = origin.address, origin.node, origin.frame
        graph = entries[address].graph.G
        expression = graph.nodes[node].get("expr_obj")
        if isinstance(expression, ast.Dict):
            entry = declared_mapping_entry(origin, key)
            return None if entry is None else entry[0]
        if isinstance(expression, (ast.List, ast.Tuple)) and type(key) is int:
            layout = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, identity(address, node).row)
            if layout is None:
                return None
            fact = book.page(layout.page).cell(layout.row, layout.column)
            if -len(fact.members) <= key < len(fact.members):
                _, receipt = links(address, node)
                value = frame_value(address, fact.members[key].value_id, frame)
                container = node if value.address == address else value.container
                return ValueOrigin(
                    value.address, value.node, container, value.frame, (layout, receipt, *value.proofs),
                )
        return None

    def call_target(address, node):
        wrapper = entries[address].graph
        binding = book.latest_ref(CALLABLE_IDENTITY, (_source_numeric_scope(wrapper), node))
        if binding is None:
            return None
        callee_address = book.page(binding.page).cell(binding.row, binding.column)
        callee_entry = entries.get(callee_address)
        if callee_entry is None:
            return None
        declaration = book.latest_ref(FUNCTION_ADDRESS, (function_address_identity(callee_entry),))
        if declaration is None or declaration not in {cell for cell, _ in book.edges_into(binding)}:
            return None
        return callee_address, (binding, declaration)

    @cache
    def call_result(address, node):
        target = call_target(address, node)
        if target is None:
            return None
        callee_address, call_proofs = target
        callee_entry = entries[callee_address]
        scope = callee_entry.graph.G.graph.get("lexical_read_scope")
        if scope is None:
            return None
        outputs = tuple(book.page(SEMANTIC_OUTPUT).scope_rows(scope))
        slots = tuple(book.page(RETURN_SITE_SLOT).scope_rows(scope))
        if outputs != ((scope, 0),) or len(slots) != 1:
            return None
        output = book.latest_ref(SEMANTIC_OUTPUT, outputs[0])
        slot = book.latest_ref(RETURN_SITE_SLOT, slots[0])
        _, returned = book.page(output.page).cell(output.row, output.column)
        result = identity(callee_address, int(returned))
        if book.page(slot.page).cell(slot.row, slot.column) != result:
            return None
        return ValueOrigin(callee_address, int(returned), proofs=(*call_proofs, output, slot))

    def single_argument_binding(call, callee_address):
        callee = entries[callee_address].graph
        order = book.latest_ref(SOURCE_FORMAL_ORDER, (_source_numeric_scope(callee),))
        if order is None:
            return None
        declared = book.page(order.page).cell(order.row, order.column)
        receiver, positional, parameters = _method_parameter_layout(callee.G)
        if declared != parameters:
            return None
        operands, operand_cell = links(call.address, call.node)
        data_operands = [(value, role) for value, role in operands if role != "callee"]
        # One issued argument identifies both the formal and the dictionary
        # that can be changed by this call. Possible aliases through other
        # arguments or captures require a separate effect proof.
        if len(data_operands) != 1:
            return None
        actual, role = data_operands[0]
        name = _callsite_parameter_name(role, receiver, positional)
        if name not in declared:
            return None
        formal = book.latest_ref(NAME_BINDING, (callee.G.graph["lexical_read_scope"], name, 0))
        if formal is None:
            return None
        node = book.page(formal.page).cell(formal.row, formal.column).value_id
        data = callee.G.nodes.get(node, {})
        attributes = data.get("attributes") or {}
        if (data.get("type") != "Input" or attributes.get("binding_kind") != "parameter"
                or attributes.get("binding_name") != name):
            return None
        return actual, ValueOrigin(callee_address, node), (formal, order, operand_cell)

    def returned_formal_actual(call, returned):
        callee = entries[returned.address].graph
        node = returned.node
        revisions = []
        seen = set()
        # The semantic output can be the dictionary after its last indexed
        # store. That value names the same storage at a later version.
        while callee.G.nodes[node].get("type") == "IndexedStore":
            store = single_roles(returned.address, node, ("base", "index", "value"))
            if store is None or node in seen:
                return None
            seen.add(node)
            revisions.extend((identity(returned.address, node), store[1]))
            node = store[0]["base"]
        binding = single_argument_binding(call, returned.address)
        if binding is not None:
            actual, formal, proofs = binding
            if node != formal.node:
                return None
            return actual, formal, (*proofs, *revisions)
        if any((data.get("attributes") or {}).get("binding_kind") == "closure"
               for _, data in callee.G.nodes(data=True)):
            return None
        frame = bind_arguments(call.address, call.node, returned.address, returned.proofs, parent_frame=call.frame)
        if (frame is None or frame.keywords or frame.open_keyword_packs
                or len(frame.actuals) != len(_method_parameter_layout(callee.G)[2])):
            return None
        actual = frame.actuals.get(node)
        if type(actual) is not int or actual in captured_values(call.address)[0]:
            return None
        proofs = list(frame.proofs)
        for formal, argument in frame.actuals.items():
            if formal == node:
                continue
            candidate = frame_actual(frame, argument)
            if (candidate.address, candidate.node) == (call.address, actual):
                return None
            independent = fresh_storage(candidate)
            if independent is None:
                return None
            proofs.extend((*candidate.proofs, *independent[1]))
        return actual, ValueOrigin(returned.address, node), (*proofs, *revisions)

    def immutable_scalar(origin):
        wrapper = entries[origin.address].graph
        evidence = require_class(_source_numeric_scope(wrapper), origin.node, book=book)
        if isinstance(evidence, ClassEvidence) and evidence.class_identity in {
            "builtins.bool", "builtins.int", "builtins.float", "builtins.str", "builtins.NoneType",
        }:
            return (evidence.subject_cell, *evidence.proof_cells)
        return None

    def fresh_storage(origin, active=frozenset(), *, before_closure_return=None):
        """Find mutable identities reachable from an unescaped local value."""
        graph = entries[origin.address].graph
        subject = identity(origin.address, origin.node)
        if subject in active:
            return None
        layout = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, subject.row)
        if layout is None:
            scalar = immutable_scalar(origin)
            if scalar is not None:
                return set(), scalar
        captured, capture_proofs = captured_values(origin.address)
        if (origin.node in captured and subject != before_closure_return
                or set(graph.G.successors(origin.node)) - {origin.container}):
            return None
        expression = graph.G.nodes[origin.node].get("expr_obj")
        if (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                and expression.func.id in {"list", "tuple"}
                and len(expression.args) == 1 and not expression.keywords):
            operands = single_roles(origin.address, origin.node, ("callee", "arg:0"))
            if operands is None:
                return None
            builtin = builtin_binding(origin.address, operands[0]["callee"], expression.func.id)
            if builtin is None:
                return None
            argument = frame_value(origin.address, operands[0]["arg:0"], origin.frame)
            source = entries[argument.address].graph.G
            if not isinstance(source.nodes[argument.node].get("expr_obj"), ast.Tuple):
                return None
            parts = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, identity(argument.address, argument.node).row)
            if parts is None:
                return None
            declared = book.page(parts.page).cell(parts.row, parts.column)
            if declared.aggregate_kind != "tuple" or declared.conditional_cell is not None:
                return None
            proofs = [operands[1], builtin, parts, *argument.proofs, *capture_proofs]
            for part in declared.members:
                item = frame_value(argument.address, part.value_id, argument.frame)
                scalar = immutable_scalar(item)
                if scalar is None:
                    return None
                proofs.extend((*item.proofs, *scalar))
            return ({subject} if expression.func.id == "list" else set()), tuple(proofs)
        if layout is None:
            return None
        fact = book.page(layout.page).cell(layout.row, layout.column)
        if fact.conditional_cell is not None or fact.aggregate_kind not in {"dict", "list", "set", "tuple"}:
            return None
        if (not isinstance(expression, (ast.Dict, ast.List, ast.Set, ast.Tuple))
                or isinstance(expression, ast.Dict) and any(key is None for key in expression.keys)):
            return None
        storage = {subject} if fact.aggregate_kind in {"dict", "list", "set"} else set()
        proofs = [layout, *capture_proofs]
        if isinstance(expression, ast.Dict):
            operands, operand_cell = links(origin.address, origin.node)
            keys = [key for key, role in operands if role == "keys"]
            if len(keys) != len(expression.keys):
                return None
            proofs.append(operand_cell)
            for key in keys:
                child = frame_value(origin.address, key, origin.frame)
                scalar = immutable_scalar(child)
                if scalar is None:
                    return None
                proofs.extend((*child.proofs, *scalar))
        for part in fact.members:
            child = frame_value(origin.address, part.value_id, origin.frame)
            if child.address == origin.address:
                child = ValueOrigin(child.address, child.node, origin.node, child.frame, child.proofs)
            if isinstance(expression, ast.Set):
                scalar = immutable_scalar(child)
                footprint = None if scalar is None else (set(), scalar)
            else:
                footprint = fresh_storage(child, active | {subject})
            if footprint is None:
                return None
            cells, evidence = footprint
            storage.update(cells)
            proofs.extend((*child.proofs, *evidence))
        return storage, tuple(proofs)

    def mapping_key_read(origin, version, use):
        graph = entries[origin.address].graph
        use_data = graph.G.nodes[use]
        if use_data.get("type") == "Indexed":
            read = single_roles(origin.address, use, ("base", "index"))
            if read is not None and read[0]["base"] == version:
                return read[0]["index"], read[1]
        if isinstance(use_data.get("expr_obj"), ast.Call):
            operands, operand_cell = links(origin.address, use)
            read = mapping_get_operands(graph, use, operands)
            if read is not None and read["operand"] == version:
                return read["arg:0"], operand_cell
        return None

    def builtin_binding(address, callee, name):
        definition = book.latest_ref(STATIC_SYMBOL_DEFINITION, ("builtins", name, ""))
        try:
            source = origin_cell(book, identity(address, callee))
        except ValueError:
            return None
        if definition is not None and definition in {cell for cell, _ in book.edges_into(source)}:
            return definition
        return None

    @cache
    def returned_values(address):
        scope = entries[address].graph.G.graph["lexical_read_scope"]
        page = book.page(SEMANTIC_OUTPUT)
        return {page.latest(row)[1] for row in page.scope_rows(scope)}

    @cache
    def captured_values(address):
        return source_captured_values(entries[address].graph, book)

    @cache
    def uncalled_factory_scope(address):
        """The sibling capture can still name its original display at return."""
        graph = entries[address].graph.G
        view = book.latest_ref(SOURCE_ACTIVITY_SCOPE, (graph.graph["lexical_read_scope"],))
        if view is None:
            return None
        scope = book.page(view.page).cell(view.row, view.column)
        if book.page(SOURCE_ACTIVITY_CALL).scope_rows(scope):
            return None
        points = book.page(SOURCE_ACTIVITY_NODE)
        simple = {"FunctionDef", "AsyncFunctionDef", "arg", "Name", "Assign", "List",
                  "Tuple", "Constant", "Return", "Pass"}
        evidence = [view]
        nested = set()
        for row in points.scope_rows(scope):
            point = book.latest_ref(SOURCE_ACTIVITY_NODE, row)
            occurrence = point.row[1]
            kind = points.cell(point.row, point.column)[0]
            if (occurrence.page != SOURCE_SPAN or kind not in simple
                    or any(role == "decorator_list" for role, _ in occurrence.row[2])):
                return None
            if kind in {"FunctionDef", "AsyncFunctionDef"}:
                nested.add(occurrence.row[:2])
            evidence.append(point)
        parameters = book.page(PARAMETER_ANNOTATION)
        nested.discard(tuple(graph.graph.get("authored_function_identity") or ()))
        for owner in nested:
            postponed = book.latest_ref(SOURCE_MODULE_FUTURE_FEATURE, (owner[0], "annotations"))
            if postponed is not None:
                evidence.append(postponed)
                continue
            annotations = [book.latest_ref(PARAMETER_ANNOTATION, row)
                           for row in parameters.scope_rows(owner[0]) if row[:2] == owner]
            result = book.latest_ref(FUNCTION_RETURN_ANNOTATION, owner)
            if result is not None:
                annotations.append(result)
            for annotation in annotations:
                source = book.page(annotation.page).cell(annotation.row, annotation.column)
                if not isinstance(ast.parse(source, mode="eval").body, (ast.Name, ast.Constant)):
                    return None
                evidence.append(annotation)
        return tuple(evidence) if len(evidence) > 1 else None

    def length_observations(address, node, selected):
        """Reading length cannot expose any contents of an exact builtin display."""
        if selected is None or node in returned_values(address):
            return None
        graph = entries[address].graph.G
        selected_expression = entries[selected.address].graph.G.nodes[selected.node].get("expr_obj")
        if not isinstance(selected_expression, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
            return None
        proofs = [identity(selected.address, selected.node), *selected.proofs]
        for use in graph.successors(node):
            arguments = single_roles(address, use, ("callee", "arg:0"))
            if arguments is None or arguments[0]["arg:0"] != node:
                return None
            definition = builtin_binding(address, arguments[0]["callee"], "len")
            if definition is None:
                return None
            proofs.extend((arguments[1], definition))
        return tuple(proofs)

    def iterated_mapping_observations(address, node, selected):
        """Prove that iteration exposes only scalar fields of existing rows."""
        if selected is None or node in returned_values(address):
            return None
        graph = entries[address].graph.G
        captured, capture_proofs = captured_values(address)
        if node in captured:
            return None
        if not all(graph.nodes[use].get("type") in {"For", "comprehension"}
                   for use in graph.successors(node)):
            return None
        rows = sequence_rows(selected.address, selected.node, selected.container)
        if rows is None:
            return None
        candidates, evidence, _grew = rows
        proofs = [*selected.proofs, *evidence, *capture_proofs]
        for candidate in candidates:
            row = entries[candidate.address].graph.G.nodes[candidate.node].get("expr_obj")
            if not isinstance(row, ast.Dict) or candidate.node in returned_values(candidate.address):
                return None
            row_captures, row_capture_proofs = captured_values(candidate.address)
            if candidate.node in row_captures:
                return None
            uses = readers_only(candidate.address, candidate.node, candidate.container, candidate)
            if uses is None:
                return None
            proofs.extend((*candidate.proofs, *uses, *row_capture_proofs))
        for use in graph.successors(node):
            iterated = row_iteration(address, node, use)
            if iterated is None:
                return None
            element, iteration = iterated
            effect = row_alias_effects(address, element, candidates)
            if effect is None:
                return None
            proofs.extend((iteration, *effect[1]))
        return tuple(proofs)

    def observer_argument(address, node, observed, callee, target_proofs, *, parent_frame=None):
        """Bind one borrowed argument without hiding aliases in the call frame."""
        graph = entries[callee].graph.G
        if any((data.get("attributes") or {}).get("binding_kind") == "closure"
               for _, data in graph.nodes(data=True)):
            return None
        frame = bind_arguments(address, node, callee, target_proofs, parent_frame=parent_frame)
        if frame is None or frame.keywords:
            return None
        if any(value not in frame.actuals for value, data in graph.nodes(data=True)
               if data.get("type") == "Input"
               and (data.get("attributes") or {}).get("binding_kind") == "parameter"):
            return None
        borrowed = tuple(formal for formal, actual in frame.actuals.items() if actual == observed)
        if len(borrowed) != 1:
            return None
        formal, = borrowed
        evidence = list(frame.proofs)
        for parameter, argument in frame.actuals.items():
            if parameter == formal:
                continue
            actual = frame_actual(frame, argument)
            # The remaining operands cannot be alternate paths to the map
            # or its entries. An immutable scalar has no such paths. A
            # private display is also safe if its entire footprint is fresh.
            isolated = fresh_storage(actual)
            if isolated is None:
                return None
            evidence.extend((*actual.proofs, *isolated[1]))
        return ValueOrigin(callee, formal, frame=frame), tuple(evidence)

    def preserved_mapping_key(origin, actual, key, active=frozenset(), *, read_only=False):
        """Prove that every observed use of this map leaves its key intact."""
        graph = entries[origin.address].graph
        captured, capture_proofs = captured_values(origin.address)
        proofs = list(capture_proofs)
        versions = [origin.node]
        seen = set()
        written_keys = set()
        observed_keys = set()
        exposed = []
        if origin.address in active:
            return None
        active = active | {origin.address}
        while versions:
            version = versions.pop()
            if version in seen:
                continue
            seen.add(version)
            if version in captured or read_only and version in returned_values(origin.address):
                return None
            for use in graph.G.successors(version):
                data = graph.G.nodes[use]
                if data.get("type") == "IndexedStore":
                    if read_only:
                        return None
                    stored = single_roles(origin.address, use, ("base", "index", "value"))
                    if stored is None or stored[0]["base"] != version or stored[0]["value"] == version:
                        return None
                    other_key, cells = literal(graph, stored[0]["index"])
                    if type(other_key) not in {str, int, bool} or other_key == key:
                        return None
                    written_keys.add(other_key)
                    proofs.extend((stored[1], identity(origin.address, use), *cells))
                    versions.append(use)
                    continue
                read = mapping_key_read(origin, version, use)
                if read is not None:
                    other_key, cells = literal(graph, read[0])
                    if type(other_key) not in {str, int, bool}:
                        return None
                    proofs.extend((read[1], *cells))
                    if graph.G.out_degree(use) or use in returned_values(origin.address):
                        observations = None
                        if other_key not in written_keys:
                            selected = member(actual, other_key)
                            observations = length_observations(origin.address, use, selected)
                            if observations is None:
                                observations = iterated_mapping_observations(origin.address, use, selected)
                        if observations is None:
                            exposed.append(other_key)
                        else:
                            proofs.extend(observations)
                            observed_keys.add(other_key)
                    continue
                if data.get("type") == "Call":
                    target = call_target(origin.address, use)
                    if target is not None:
                        callee, target_proofs = target
                        binding = observer_argument(origin.address, use, version, callee, target_proofs)
                        if binding is not None:
                            borrowed, argument_proofs = binding
                            preserved = preserved_mapping_key(
                                borrowed, actual, key, active, read_only=True,
                            )
                            if preserved is not None:
                                evidence, observations = preserved
                                proofs.extend((*argument_proofs, *evidence))
                                observed_keys.update(observations)
                                continue
                # Lexical normalization may keep an unused bound-method
                # lookup next to the get call. It exposes no data.
                expression = data.get("expr_obj")
                lookup = single_roles(origin.address, use, ("value",))
                if (not isinstance(expression, ast.Attribute) or expression.attr != "get"
                        or graph.G.out_degree(use) or use in returned_values(origin.address)
                        or lookup is None or lookup[0]["value"] != version):
                    return None
                proofs.append(lookup[1])
        if observed_keys & written_keys or read_only and exposed:
            return None
        if exposed:
            if any(other == key or other in written_keys for other in exposed):
                return None
            wanted = member(actual, key)
            protected = None if wanted is None else fresh_storage(wanted)
            if protected is None:
                return None
            proofs.extend((*wanted.proofs, *protected[1]))
            for other in dict.fromkeys(exposed):
                member_origin = member(actual, other)
                sibling = None if member_origin is None else fresh_storage(member_origin)
                if sibling is None or protected[0] & sibling[0]:
                    return None
                proofs.extend((*member_origin.proofs, *sibling[1]))
        return tuple(proofs), frozenset(observed_keys)

    def returned_member(call, key):
        returned = call_result(call.address, call.node)
        if returned is None:
            return None
        formal_actual = returned_formal_actual(call, returned)
        if formal_actual is None:
            selected = member(returned, key)
            uses = readers_only(returned.address, returned.node, None, returned)
            if selected is None or uses is None:
                return None
            return ValueOrigin(
                selected.address, selected.node, selected.container, selected.frame,
                (*returned.proofs, *uses, *selected.proofs),
            )

        actual, formal_origin, binding = formal_actual
        actual_origin = resolve(call.address, actual)
        # The proof is for a real, fresh builtin dictionary. Its protocol
        # methods cannot override a write to one key with a write to another.
        if not isinstance(entries[actual_origin.address].graph.G.nodes[actual_origin.node].get("expr_obj"), ast.Dict):
            return None
        selected = member(actual_origin, key)
        preserved = preserved_mapping_key(formal_origin, actual_origin, key)
        caller_uses = readers_only(call.address, actual, call.node, actual_origin)
        local = (actual_origin.address, actual_origin.node) == (call.address, actual)
        producer_uses = () if local else readers_only(
            actual_origin.address, actual_origin.node, actual_origin.container, actual_origin,
        )
        if selected is None or preserved is None or caller_uses is None or producer_uses is None:
            return None
        preservation_proofs, _ = preserved
        return ValueOrigin(
            selected.address, selected.node, selected.container, selected.frame,
            (*returned.proofs, *binding, *actual_origin.proofs, *preservation_proofs,
             *caller_uses, *producer_uses, *selected.proofs),
        )

    def append_effect(address, sequence, use, frame=None):
        scope = _source_numeric_scope(entries[address].graph)
        mutation = book.latest_ref(SOURCE_SEQUENCE_MUTATION, (scope, use))
        if mutation is None:
            return None
        dst, operator, policy, arguments, kind = book.page(mutation.page).cell(
            mutation.row, mutation.column,
        )
        if (dst, operator, policy, kind) != (sequence, "append", "duplicates", "sequence"):
            return None
        operands = single_roles(address, use, ("operand", "arg:0"))
        if operands is None or len(arguments) != 1:
            return None
        if operands[0] != {"operand": sequence, "arg:0": arguments[0]}:
            return None
        activity = activity_domain(address, use)
        if activity is None:
            return None
        cells, definite = activity
        return ValueOrigin(address, arguments[0], use, frame, (mutation, operands[1], *cells), definite)

    def unused_append_lookup(address, sequence, node):
        graph = entries[address].graph.G
        expression = graph.nodes[node].get("expr_obj")
        if (not isinstance(expression, ast.Attribute) or expression.attr != "append"
                or graph.out_degree(node)):
            return None
        scope = graph.graph["lexical_read_scope"]
        output_page = book.page(SEMANTIC_OUTPUT)
        if any(output_page.latest(row)[1] == node for row in output_page.scope_rows(scope)):
            return None
        use = single_roles(address, node, ("value",))
        return use[1] if use is not None and use[0]["value"] == sequence else None

    @cache
    def tuple_activation(address, call):
        """Join an immutable tuple's issued projections to its authored slots."""
        target = call_target(address, call)
        if target is None:
            return None
        factory, target_cells = target
        scope = entries[factory].graph.G.graph["lexical_read_scope"]
        sites = tuple(book.page(RETURN_SITE_CONTAINER).scope_rows(scope))
        if len(sites) != 1 or book.page(RETURN_SITE_CONTAINER).latest(sites[0]) != ContainerKind.TUPLE:
            return None
        site = book.latest_ref(RETURN_SITE_CONTAINER, sites[0])
        slots = tuple(sorted(book.page(RETURN_SITE_SLOT).scope_rows(scope), key=lambda row: row[-1]))
        if any(row[:2] != sites[0] or row[-1] != index for index, row in enumerate(slots)):
            return None
        wrapper = entries[address].graph
        projections = {}
        for use in wrapper.G.successors(call):
            indexed = single_roles(address, use, ("base", "index"))
            if wrapper.G.nodes[use].get("type") != "Indexed" or indexed is None or indexed[0]["base"] != call:
                return None
            index, index_cells = literal(wrapper, indexed[0]["index"])
            if type(index) is not int or not -len(slots) <= index < len(slots):
                return None
            slot = book.latest_ref(RETURN_SITE_SLOT, slots[index])
            value = book.page(slot.page).cell(slot.row, slot.column)
            if (not isinstance(value, Ref) or value.row[-1] not in entries[factory].graph.G
                    or value != identity(factory, value.row[-1])):
                return None
            projections[use] = (value.row[-1], (*target_cells, site, slot, indexed[1], *index_cells))
        return factory, projections

    @cache
    def resolved_callable_reads(address):
        """Recover the lexical callable an exact direct call read."""
        wrapper = entries[address].graph
        read_scope = wrapper.G.graph["lexical_read_scope"]
        numeric_scope = _source_numeric_scope(wrapper)
        bindings = book.page(NAME_BINDING)
        reads = {}
        for row in book.page(CALLABLE_IDENTITY).scope_rows(numeric_scope):
            _, call = row
            expression = (wrapper.G.nodes.get(call) or {}).get("expr_obj")
            if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name):
                continue
            target = call_target(address, call)
            if target is None:
                continue
            binding = target[1][0]
            matches = []
            for source, _stage in book.edges_into(binding):
                if source.page != NAME_BINDING or source.row[1] != expression.func.id:
                    continue
                local = book.latest_ref(NAME_BINDING, (read_scope, *source.row[1:]))
                if local is not None and (source == local or
                        source in {cause for cause, _ in book.edges_into(local)}):
                    matches.append((local, source))
            if len(matches) == 1:
                local, source = matches[0]
                value = bindings.cell(local.row, local.column).value_id
                reads.setdefault(value, {})[call] = (binding, local, source)
        return reads

    def forwarded_invocations(address, selector, parent=None, active=frozenset(), *, definite=True):
        """Follow a callable actual into its exact reached formals."""
        if (address, selector) in active or selector in returned_values(address):
            return None
        active = active | {(address, selector)}
        graph = entries[address].graph.G
        invocations = []
        resolved = resolved_callable_reads(address).get(selector, {})
        for use in dict.fromkeys((*graph.successors(selector), *resolved)):
            if not isinstance(graph.nodes[use].get("expr_obj"), ast.Call):
                return None
            operands, operand_cell = links(address, use)
            roles = tuple(role for value, role in operands if value == selector)
            lexical = resolved.get(use, ())
            if lexical and "callee" not in roles:
                roles = (*roles, "callee")
            if len(roles) != 1:
                return None
            activity = activity_domain(address, use)
            if activity is None:
                return None
            cells, unconditional = activity
            reached_once = definite and unconditional
            if roles == ("callee",):
                invocations.append((address, use, parent, (operand_cell, *lexical, *cells), reached_once))
                continue
            target = call_target(address, use)
            if target is None:
                return None
            callee, target_cells = target
            passed = (*target_cells, *cells, *(parent.proofs if parent is not None else ()))
            frame = bind_arguments(address, use, callee, passed, parent_frame=parent)
            if frame is None:
                return None
            formals = [formal for formal, actual in frame.actuals.items() if actual == selector]
            if len(formals) != 1:
                return None
            nested = forwarded_invocations(callee, formals[0], frame, active, definite=reached_once)
            if nested is None:
                return None
            invocations.extend(nested)
        return invocations

    @cache
    def lexical_value(scope, name):
        page = book.page(NAME_BINDING)
        rows = tuple(row for row in page.scope_rows(scope) if row[1] == name)
        if len(rows) != 1 or not page.latest(rows[0]).authored:
            return None, None
        return page.latest(rows[0]).value_id, book.latest_ref(NAME_BINDING, rows[0])

    @cache
    def activity_domain(address, node):
        points, receipt = activity_binding(entries[address].graph, node, book=book)
        if points is None:
            return None
        unconditional = not any(book.page(SOURCE_ACTIVITY_NODE).cell(
            point.row, point.column,
        )[1] for point in points)
        if unconditional:
            guaranteed, exit_proof = normal_exit_dominators(points[1].row[0], book=book)
            if points[1] in guaranteed:
                return (receipt, *points, exit_proof), True
        return (receipt, *points), False

    def unconditional_activity(address, node):
        activity = activity_domain(address, node)
        return activity[0] if activity is not None and activity[1] else None

    @cache
    def activity_graph(scope):
        page = book.page(SOURCE_ACTIVITY_EDGE)
        edges = tuple(book.latest_ref(SOURCE_ACTIVITY_EDGE, row) for row in page.scope_rows(scope))
        if any(edge.row[3] == "unadmitted" for edge in edges):
            return None
        graph = nx.DiGraph((edge.row[1], edge.row[2]) for edge in edges)
        return graph, edges

    @cache
    def execution_precedes(address, earlier, later):
        wrapper = entries[address].graph
        first, first_binding = activity_binding(wrapper, earlier, book=book)
        second, second_binding = activity_binding(wrapper, later, book=book)
        if first is None or second is None or first[0].row[0] != second[0].row[0]:
            return None
        activity = activity_graph(first[0].row[0])
        if activity is None:
            return None
        graph, edges = activity
        if (not all(point in graph for point in (*first, *second))
                or not nx.has_path(graph, first[1], second[0])
                or nx.has_path(graph, second[0], first[0])):
            return None
        # With no reverse path, co-executed activities cannot switch order
        # on another branch or at a loop back edge in this invocation.
        return (first_binding, second_binding, *first, *second, *edges)

    def packed_capture(address, use, callee, instantiation, captured_actual, activation, selector,
                       selector_binding, *, invocation=None, invocation_cells=()):
        """Prove which activation supplies an invoked closure's capture."""
        factory, projections = activation
        factory_graph = entries[factory].graph
        callee_graph = entries[callee].graph
        if selector not in projections:
            return None
        slot_value, selector_cells = projections[selector]
        code = book.latest_ref(CALLABLE_IDENTITY, (_source_numeric_scope(factory_graph), slot_value))
        if code is None or book.page(code.page).cell(code.row, code.column) != callee:
            return None
        captured_value, actual_cells = projections[captured_actual]
        factory_scope = factory_graph.G.graph["lexical_read_scope"]
        scope = callee_graph.G.graph["lexical_read_scope"]
        page = book.page(SOURCE_CLOSURE_CAPTURE)
        matches = tuple(
            row for row in page.scope_rows(scope)
            for _environment, parent, _formal in (page.latest(row),)
            if parent.row[0] == factory_scope
            and book.page(NAME_BINDING).cell(parent.row, parent.column).value_id == captured_value
        )
        if len(matches) != 1:
            return None
        capture = book.latest_ref(SOURCE_CLOSURE_CAPTURE, matches[0])
        _environment, _parent, formal = page.cell(capture.row, capture.column)
        issued = identity(address, instantiation)
        actual = identity(address, captured_actual)
        call_address, call_node = invocation or (address, use)
        receipt = book.post(
            SOURCE_RETURNED_CLOSURE_CAPTURE,
            (_source_numeric_scope(entries[call_address].graph), call_node, issued, matches[0][1]),
            (actual, formal, issued), stage=REDUCTION, mode=Mode.CONCORD,
            provenance=Derived(tuple(dict.fromkeys(filter(None, (
                identity(call_address, call_node), selector_binding, code, capture, actual, issued,
                *selector_cells, *actual_cells, *invocation_cells,
            ))))),
        )
        return capture, receipt

    def bind_arguments(address, use, callee, proofs, direct_capture=None, parent_frame=None):
        graph = entries[callee].graph
        operands, call_cell = links(address, use)
        caller_scope = entries[address].graph.G.graph["lexical_read_scope"]
        callee_scope = graph.G.graph["lexical_read_scope"]
        bind = book.page(NAME_BINDING)
        receiver, positional, parameters = _method_parameter_layout(graph.G)
        variadic, kwargs = _variadic_parameter_layout(graph.G)
        order = book.latest_ref(SOURCE_FORMAL_ORDER, (_source_numeric_scope(graph),))
        if (receiver is not None or variadic is not None or order is None
                or book.page(order.page).cell(order.row, order.column) != parameters):
            return None
        argument_bindings = {name: book.latest_ref(NAME_BINDING, (callee_scope, name, 0))
                             for name in parameters}
        resident_formals = {
            attributes.get("binding_name")
            for _, data in graph.G.nodes(data=True)
            if data.get("type") == "Input"
            and (attributes := data.get("attributes") or {}).get("binding_kind") == "parameter"
        }
        if any(argument_bindings.get(name) is None for name in resident_formals):
            return None
        parameter_ids = {key: bind.cell(cell.row, cell.column).value_id
                         for key, cell in argument_bindings.items() if cell is not None}
        fixed = set(parameters) - {kwargs}
        signature = book.latest_ref(SOURCE_KEYWORD_FORMALS, order.row)
        keyword_formals = frozenset(
            book.page(signature.page).cell(signature.row, signature.column)
        ) if signature is not None else frozenset(fixed)
        actuals, keywords = {}, {}
        bound_names = set()
        # A closed spread binds the existing entries of its argument. Keep
        # each entry's source frame when a wrapper forwards its own kwargs.
        expanded = []
        spread_proofs = []
        capture_proofs = []
        open_pack = False
        for source, role in operands:
            if role != "kwargs":
                expanded.append((source, role))
                continue
            if parent_frame is not None and source in parent_frame.keywords:
                members = {
                    key: frame_actual(parent_frame, value)
                    for key, value in parent_frame.keywords[source].items()
                }
                spread_proofs.extend(parent_frame.proofs)
                open_pack |= source in parent_frame.open_keyword_packs
            else:
                caller = entries[address].graph
                proven = mapping_version_query(address)(use, source)
                if proven is None:
                    evidence = require_class(_source_numeric_scope(caller), source, book=book)
                    if (not isinstance(evidence, ClassEvidence)
                            or evidence.class_identity != "builtins.dict"):
                        return None
                    spread_proofs.extend((evidence.subject_cell, *evidence.proof_cells))
                    open_pack = True
                    continue
                entries_at_call, evidence = proven
                members = {key: value for key, (_, value) in entries_at_call.items()}
                spread_proofs.extend(evidence)
            if any(type(key) is not str for key in members):
                return None
            expanded.extend((value, f"kw:{key}") for key, value in members.items())
        for source, role in expanded:
            if role == "callee" or direct_capture is not None and role == f"closure:{direct_capture}":
                continue
            if role.startswith("closure:"):
                name = role.split(":", 1)[1]
                capture = book.latest_ref(SOURCE_CLOSURE_CAPTURE, (callee_scope, name, 0))
                if capture is None:
                    return None
                environment, parent, formal = book.page(capture.page).cell(capture.row, capture.column)
                if parent.row[0] != caller_scope or bind.cell(parent.row, parent.column).value_id != source:
                    return None
                target = bind.cell(formal.row, formal.column).value_id
                if target in actuals:
                    return None
                actuals[target] = source
                capture_proofs.extend((capture, environment, parent, formal))
                continue
            if not role.startswith(("arg:", "kw:")):
                return None
            parameter = _callsite_parameter_name(role, receiver, positional)
            is_named = role.startswith("kw:")
            binds_fixed = parameter in (keyword_formals if is_named else fixed)
            if binds_fixed and parameter not in bound_names:
                # The signature binds even an unused formal. Input nodes
                # are materialized only for formals the body actually reads.
                bound_names.add(parameter)
                if parameter in parameter_ids:
                    actuals[parameter_ids[parameter]] = source
            elif kwargs is not None and is_named and not binds_fixed and parameter not in keywords:
                keywords[parameter] = source
            else:
                return None
        defaults = tuple(
            book.latest_ref(SOURCE_PARAMETER_DEFAULT, (_source_numeric_scope(graph), parameter))
            for parameter in parameters if parameter in fixed and parameter not in bound_names
            and not (open_pack and parameter in keyword_formals)
        )
        if any(cell is None for cell in defaults):
            return None
        pack = parameter_ids.get(kwargs)
        return CallFrame(
            address, use, actuals, {pack: keywords} if pack is not None else {},
            tuple(filter(None, (
                call_cell, order, signature, *proofs, *argument_bindings.values(), *defaults,
                *spread_proofs, *capture_proofs,
            ))),
            parent_frame,
            frozenset({pack}) if pack is not None and open_pack else frozenset(),
            keyword_formals if signature is not None else frozenset(),
        )

    @cache
    def mapping_version_query(address):
        return source_mapping_version_reader(entries[address].graph, book)

    def captured_append_effects(address, sequence, use, inherited_capture=None, *, issued_target=None,
                                parent_frame=None):
        target = call_target(address, use) if issued_target is None else issued_target
        if target is None:
            return None
        callee, target_proofs = target
        graph = entries[callee].graph
        caller_scope = entries[address].graph.G.graph["lexical_read_scope"]
        callee_scope = graph.G.graph["lexical_read_scope"]
        if inherited_capture is None:
            operands, _ = links(address, use)
            captures = tuple(role.split(":", 1)[1] for source, role in operands
                             if source == sequence and role.startswith("closure:"))
            if len(captures) != 1 or sum(source == sequence for source, _ in operands) != 1:
                return None
            name, = captures
            capture = book.latest_ref(SOURCE_CLOSURE_CAPTURE, (callee_scope, name, 0))
            if capture is None:
                return None
            inherited_cells = ()
        else:
            capture, receipt = inherited_capture
            name = None
            inherited_cells = (receipt,)
        environment, parent, formal = book.page(capture.page).cell(capture.row, capture.column)
        bind = book.page(NAME_BINDING)
        if inherited_capture is None and (
            parent.row[0] != caller_scope or bind.cell(parent.row, parent.column).value_id != sequence
        ):
            return None
        captured = bind.cell(formal.row, formal.column).value_id
        frame = bind_arguments(
            address, use, callee, (capture, environment, parent, formal, *target_proofs, *inherited_cells),
            name, parent_frame,
        )
        if frame is None:
            return None
        activity = activity_domain(address, use)
        if activity is None:
            return None
        activity_cells, called = activity
        lookups, rows = [], []
        for effect in graph.G.successors(captured):
            lookup = unused_append_lookup(callee, captured, effect)
            if lookup is not None:
                lookups.append(lookup)
            else:
                rows.append(append_effect(callee, captured, effect, frame))
        if not rows or any(row is None for row in rows):
            return None
        return [replace(row, definite=called and row.definite) for row in rows], (
            *frame.proofs, *lookups, *activity_cells,
        )

    def sequence_rows(address, node, container, *, same_storage_uses=frozenset()):
        graph = entries[address].graph
        if graph.G.nodes[node].get("type") in {"Phi", "IndexedStore"}:
            return filtered_sequence_rows(address, node, container, same_storage_uses)
        layout = book.latest_ref(SOURCE_AGGREGATE_LAYOUT, identity(address, node).row)
        if layout is None:
            return factory_sequence_rows(address, node, container, same_storage_uses)
        fact = book.page(layout.page).cell(layout.row, layout.column)
        if (fact.aggregate_kind not in {"list", "tuple"} or fact.conditional_cell is not None
                or same_storage_uses and fact.aggregate_kind != "list"):
            return None
        rows = [ValueOrigin(address, row.value_id, node) for row in fact.members]
        proofs = [layout]
        grew = False
        row_uses = []
        for use in graph.G.successors(node):
            if use == container or use in same_storage_uses:
                continue
            if fact.aggregate_kind != "list":
                return None
            lookup = unused_append_lookup(address, node, use)
            if lookup is not None:
                proofs.append(lookup)
                continue
            row = append_effect(address, node, use)
            if row is not None:
                rows.append(row)
                proofs.extend(row.proofs)
            else:
                captured = captured_append_effects(address, node, use)
                if captured is None:
                    row_uses.append((node, use))
                    continue
                appended, cells = captured
                rows.extend(appended)
                proofs.extend((*cells, *(cell for row in appended for cell in row.proofs)))
            grew = True
        observed = apply_sequence_row_effects(address, rows, row_uses)
        if observed is None:
            return None
        rows, observation_proofs = observed
        # Without a proved order for appended candidates the filter must
        # establish a unique possible match, rather than guessing which ran
        # first. A successful next returns the original appended object.
        return rows, (*proofs, *observation_proofs), grew

    def source_row_filter(address, comprehension_id, sequence, *, kind=ast.ListComp):
        """Read a comprehension that retains existing rows by a keyed predicate."""
        wrapper = entries[address].graph
        graph = wrapper.G
        if not isinstance(graph.nodes[comprehension_id].get("expr_obj"), kind):
            return None
        display = single_roles(address, comprehension_id, ("elt", "generators"))
        if display is None:
            return None
        element, clause = (display[0][role] for role in ("elt", "generators"))
        generator = graph.nodes[clause]
        iteration = single_roles(address, clause, ("iter", "ifs"))
        if (not isinstance(generator.get("expr_obj"), ast.comprehension)
                or generator["expr_obj"].is_async or iteration is None or iteration[0]["iter"] != sequence
                or tuple((generator.get("attributes") or {}).get("loop_target_bindings", {}).values()) != (element,)):
            return None
        predicate = source_row_predicate(address, iteration[0]["ifs"], element)
        if predicate is None:
            return None
        evaluate, reads, evidence = predicate
        lookups = []
        for use in set(graph.successors(element)) - {comprehension_id, *reads}:
            data = graph.nodes[use]
            receiver = single_roles(address, use, ("value",))
            # Binding a method on the exact builtin dictionary cannot
            # mutate it. Account for unused selectors left by reduction,
            # while refusing a bound method that escapes the predicate.
            if (data.get("type") != "GetAttr" or graph.out_degree(use) or use in returned_values(address)
                    or receiver is None or receiver[0]["value"] != element):
                return None
            lookups.append(receiver[1])
        return clause, element, evaluate, reads, (display[1], iteration[1], *evidence, *lookups)

    def presence_observation(address, node, use):
        graph = entries[address].graph
        expression = graph.G.nodes[use].get("expr_obj")
        if (not isinstance(expression, ast.Compare) or len(expression.ops) != 1
                or not isinstance(expression.ops[0], (ast.Is, ast.IsNot))):
            return None
        compared = single_roles(address, use, ("lhs", "rhs"))
        if compared is None or node not in compared[0].values():
            return None
        other = next((value for value in compared[0].values() if value != node), None)
        if other is None:
            return None
        value, evidence = literal(graph, other)
        return (compared[1], *evidence) if value is None and evidence else None

    def scalar_sequence_observation(address, projection, selected):
        """Read scalar leaves without exposing the row's mutable sequence."""
        graph = entries[address].graph.G
        captured, capture_proofs = captured_values(address)
        if projection in returned_values(address) or projection in captured:
            return None
        shape = require_class(_source_numeric_scope(entries[selected.address].graph), selected.node, book=book)
        if not isinstance(shape, ClassEvidence) or shape.class_identity not in {"builtins.list", "builtins.tuple"}:
            return None
        private = fresh_storage(selected)
        if private is None or private[0] - {identity(selected.address, selected.node)}:
            return None
        proofs = [shape.subject_cell, *shape.proof_cells, *private[1], *capture_proofs]
        for use in graph.successors(projection):
            iteration = row_iteration(address, projection, use)
            if iteration is not None:
                proofs.append(iteration[1])
                continue
            indexed = single_roles(address, use, ("base", "index"))
            if graph.nodes[use].get("type") != "Indexed" or indexed is None or indexed[0]["base"] != projection:
                return None
            key = ValueOrigin(address, indexed[0]["index"])
            kind = require_class(_source_numeric_scope(entries[address].graph), key.node, book=book)
            if not isinstance(kind, ClassEvidence) or kind.class_identity not in {"builtins.int", "builtins.bool"}:
                return None
            proofs.extend((indexed[1], kind.subject_cell, *kind.proof_cells))
        return tuple(proofs)

    def row_projection_observation(address, node, use, candidates):
        graph = entries[address].graph
        projection = mapping_key_read(ValueOrigin(address, node), node, use)
        if projection is None:
            return None
        key, evidence = literal(graph, projection[0])
        if type(key) not in {str, int, bool}:
            return None
        without_default = graph.G.nodes[use].get("type") == "Indexed"
        proofs = [projection[1], *evidence]
        if not without_default:
            operands, cell = links(address, use)
            lookup = mapping_get_operands(graph, use, operands)
            if lookup is None:
                return None
            if "arg:1" in lookup:
                default = immutable_scalar(ValueOrigin(address, lookup["arg:1"]))
                if default is None:
                    return None
                proofs.extend((cell, *default))
        for row in candidates:
            entry = declared_mapping_entry(row, key)
            if entry is None:
                return None
            selected, entry_proofs = entry
            if selected is not None:
                scalar = immutable_scalar(selected)
                observations = scalar_sequence_observation(address, use, selected) if scalar is None else scalar
                if observations is None:
                    return None
                proofs.extend((*selected.proofs, *observations))
            elif without_default:
                return None
            proofs.extend(entry_proofs)
        return tuple(proofs)

    def row_storage_lineage(address, node, alias, active=frozenset()):
        """Both arms of a row join must lead back to the same borrowed storage."""
        if node == alias:
            return ()
        if node in active:
            return None
        graph = entries[address].graph.G
        kind = graph.nodes[node].get("type")
        if kind == "IndexedStore":
            operands = single_roles(address, node, ("base", "index", "value"))
            roles = ("base",)
        elif kind == "Phi":
            operands = single_roles(address, node, ("test", "body", "orelse"))
            roles = ("body", "orelse")
        else:
            return None
        if operands is None:
            return None
        proofs = [identity(address, node), operands[1]]
        for role in roles:
            earlier = row_storage_lineage(address, operands[0][role], alias, active | {node})
            if earlier is None:
                return None
            proofs.extend(earlier)
        return tuple(proofs)

    def row_alias_effects(address, alias, candidates, *, writable=False, frame=None, active=frozenset()):
        """Follow a borrowed row without allowing its storage to escape."""
        graph = entries[address].graph.G
        captured, captured_proofs = captured_values(address)
        versions = [alias]
        seen, keys = set(), set()
        proofs = [identity(address, alias), *captured_proofs]
        while versions:
            version = versions.pop()
            if version in seen:
                continue
            if version in captured or version in returned_values(address):
                return None
            seen.add(version)
            for use in graph.successors(version):
                observed = presence_observation(address, version, use)
                if observed is None:
                    observed = row_projection_observation(address, version, use, candidates)
                if observed is not None:
                    proofs.extend(observed)
                    continue
                data = graph.nodes[use]
                expression = data.get("expr_obj")
                if data.get("type") == "Phi":
                    lineage = row_storage_lineage(address, use, alias)
                    if lineage is None:
                        return None
                    proofs.extend(lineage)
                    versions.append(use)
                    continue
                if isinstance(expression, ast.Attribute) and expression.attr == "get" and not graph.out_degree(use):
                    lookup = single_roles(address, use, ("value",))
                    if lookup is not None and lookup[0]["value"] == version and use not in returned_values(address):
                        proofs.append(lookup[1])
                        continue
                if isinstance(expression, ast.Call):
                    borrowed = borrowed_effect_argument(address, version, use, frame, active)
                    if borrowed is not None:
                        formal, call_proofs = borrowed
                        effect = row_alias_effects(
                            formal.address, formal.node, candidates, writable=writable,
                            frame=formal.frame, active=active | {address},
                        )
                        if effect is not None:
                            written, evidence = effect
                            keys.update(written)
                            proofs.extend((*call_proofs, *evidence))
                            continue
                if not writable or data.get("type") != "IndexedStore":
                    return None
                store = single_roles(address, use, ("base", "index", "value"))
                if store is None or store[0]["base"] != version:
                    return None
                key, key_proofs = literal(entries[address].graph, store[0]["index"])
                stored = frame_value(address, store[0]["value"], frame)
                value = immutable_scalar(stored)
                if type(key) not in {str, int, bool} or value is None:
                    return None
                proofs.extend((identity(address, use), store[1], *key_proofs, *stored.proofs, *value))
                keys.add(key)
                versions.append(use)
        return frozenset(keys), tuple(proofs)

    def row_iteration(address, sequence, use):
        graph = entries[address].graph.G
        data = graph.nodes[use]
        source = data.get("expr_obj")
        if (not isinstance(source, (ast.For, ast.comprehension)) or not isinstance(source.target, ast.Name)
                or isinstance(source, ast.comprehension) and source.is_async):
            return None
        operands, receipt = links(address, use)
        iterated = tuple(value for value, role in operands if role in {"iter", "iterable"})
        targets = (data.get("attributes") or {}).get("loop_target_bindings") or {}
        if iterated != (sequence,) or set(targets) != {source.target.id}:
            return None
        return targets[source.target.id], receipt

    def borrowed_effect_argument(address, value, call, frame, active):
        target = call_target(address, call)
        if target is None:
            return None
        callee, proofs = target
        if callee == address or callee in active:
            return None
        return observer_argument(address, call, value, callee, proofs, parent_frame=frame)

    def borrowed_slice_filter(address, sequence, store, candidates):
        selection = full_slice_selection(address, store)
        if selection is None or selection[0]["base"] != sequence:
            return None
        operands, written, predicate = selection
        clause, element, evaluate, reads, filter_proofs = predicate
        proofs = [written, *filter_proofs]
        for read in reads:
            observed = row_projection_observation(address, element, read, candidates)
            if observed is None:
                return None
            proofs.extend(observed)
        scope = _source_numeric_scope(entries[address].graph)
        mutation = book.latest_ref(SOURCE_SEQUENCE_MUTATION, (scope, store))
        if mutation is not None:
            shape = (sequence, "setitem", "duplicates", (operands["index"], operands["value"]), "sequence")
            if book.page(mutation.page).cell(mutation.row, mutation.column) != shape:
                return None
            proofs.append(mutation)
        return clause, evaluate, tuple(proofs)

    def borrowed_sequence_effects(formal, candidates, active):
        child = entries[formal.address].graph.G
        captured, capture_proofs = captured_values(formal.address)
        exposed = captured | returned_values(formal.address)
        versions, seen = [formal.node], set()
        keys, filters, evidence = set(), [], list(capture_proofs)
        while versions:
            sequence = versions.pop()
            if sequence in seen:
                continue
            if sequence in exposed:
                return None
            seen.add(sequence)
            uses = tuple(child.successors(sequence))
            handled = set()
            for use in uses:
                if child.nodes[use].get("type") != "IndexedStore":
                    continue
                proven = borrowed_slice_filter(formal.address, sequence, use, candidates)
                if proven is None:
                    return None
                clause, evaluate, proofs = proven
                handled.update((clause, use))
                filters.append(evaluate)
                evidence.extend(proofs)
                versions.append(use)
            for use in (use for use in uses if use not in handled):
                if child.nodes[use].get("type") == "Phi":
                    lineage = row_storage_lineage(formal.address, use, formal.node)
                    if lineage is None:
                        return None
                    evidence.extend(lineage)
                    versions.append(use)
                    continue
                checked = sequence_row_effect(
                    formal.address, sequence, use, candidates, frame=formal.frame, active=active,
                )
                if checked is None:
                    return None
                keys.update(checked.keys)
                filters.extend(checked.filters)
                evidence.extend(checked.proofs)
        return SequenceRowEffects(frozenset(keys), tuple(filters), tuple(evidence))

    def sequence_row_effect(address, sequence, use, candidates, *, frame=None, active=frozenset()):
        """Account for row writes and possible removals without losing their source."""
        wrapper = entries[address].graph
        graph = wrapper.G
        data = graph.nodes[use]
        source = data.get("expr_obj")
        if not candidates or any(not isinstance(
            entries[row.address].graph.G.nodes[row.node].get("expr_obj"), ast.Dict,
        ) for row in candidates):
            return None
        if isinstance(source, ast.For):
            loop = row_iteration(address, sequence, use)
            if loop is None:
                return None
            alias, receipt = loop
            effect = row_alias_effects(address, alias, candidates, writable=True, frame=frame, active=active)
            return None if effect is None else SequenceRowEffects(effect[0], proofs=(receipt, *effect[1]))
        if isinstance(source, ast.Call):
            arguments = single_roles(address, use, ("callee", "arg:0"))
            if arguments is not None and arguments[0]["arg:0"] == sequence:
                definition = builtin_binding(address, arguments[0]["callee"], "len")
                if definition is not None:
                    return SequenceRowEffects(proofs=(arguments[1], definition))
            borrowed = borrowed_effect_argument(address, sequence, use, frame, active)
            if borrowed is None:
                return None
            formal, call_proofs = borrowed
            effects = borrowed_sequence_effects(formal, candidates, active | {address})
            return None if effects is None else replace(effects, proofs=(*call_proofs, *effects.proofs))
        if not isinstance(source, ast.comprehension):
            return None
        generators = tuple(graph.successors(use))
        if len(generators) != 1:
            return None
        generated, = generators
        selection = source_row_filter(address, generated, sequence, kind=ast.GeneratorExp)
        calls = tuple(graph.successors(generated))
        if selection is None or len(calls) != 1 or generated in returned_values(address):
            return None
        call, = calls
        arguments = single_roles(address, call, ("callee", "arg:0", "arg:1"))
        if arguments is None or arguments[0]["arg:0"] != generated:
            return None
        definition = builtin_binding(address, arguments[0]["callee"], "next")
        default, evidence = literal(wrapper, arguments[0]["arg:1"])
        if definition is None or default is not None or not evidence:
            return None
        _, element, _, reads, selection_proofs = selection
        proofs = [definition, arguments[1], *evidence, *selection_proofs]
        for read in reads:
            observed = row_projection_observation(address, element, read, candidates)
            if observed is None:
                return None
            proofs.extend(observed)
        # Validate every possible row, including those a prior alias write
        # could make match. The observer may see None or a borrowed row.
        effect = row_alias_effects(address, call, candidates, writable=True, frame=frame, active=active)
        return None if effect is None else SequenceRowEffects(effect[0], proofs=(*proofs, *effect[1]))

    def apply_sequence_row_effects(address, rows, effects):
        keys, filters, proofs = set(), [], []
        for sequence, use in effects:
            effect = sequence_row_effect(address, sequence, use, rows)
            if effect is None:
                return None
            keys.update(effect.keys)
            filters.extend(effect.filters)
            proofs.extend(effect.proofs)
        if keys:
            rows = [replace(row, overwritten_keys=row.overwritten_keys | keys) for row in rows]
        if filters:
            checked = []
            for row in rows:
                definite = row.definite
                for evaluate in filters:
                    observed = evaluate(row)
                    if observed is None:
                        definite = False
                    else:
                        keep, evidence = observed
                        definite &= keep is True
                        proofs.extend(evidence)
                # A filter may run before a later append or on only one
                # branch. Keep every possible candidate and remove only its
                # guarantee of presence when we cannot prove survival.
                checked.append(replace(row, definite=definite))
            rows = checked
        return rows, tuple(proofs)

    def literal_key_membership(choices):
        def contains(key):
            matches = [row_key_matches(key, choice) for choice in choices]
            found = any(match is True for match, _ in matches)
            certain = found or all(match is not None for match, _ in matches)
            return (found if certain else None), tuple(cell for _, cells in matches for cell in cells)

        return contains

    @cache
    def membership_storage_uses(address, node, active=frozenset()):
        """Keep mutable membership operands local and account for their aliases."""
        if node in active or node in returned_values(address):
            return None
        captured, capture_proofs = captured_values(address)
        if node in captured:
            return None
        graph = entries[address].graph.G
        proofs = list(capture_proofs)
        for use in graph.successors(node):
            expression = graph.nodes[use].get("expr_obj")
            if isinstance(expression, ast.Compare) and len(expression.ops) == 1 and isinstance(
                expression.ops[0], (ast.In, ast.NotIn),
            ):
                comparison = single_roles(address, use, ("lhs", "rhs"))
                if comparison is None or comparison[0]["rhs"] != node or comparison[0]["lhs"] == node:
                    return None
                proofs.append(comparison[1])
            elif isinstance(expression, ast.Call) and len(expression.args) == 1 and not expression.keywords:
                arguments = single_roles(address, use, ("callee", "arg:0"))
                if arguments is None or arguments[0]["arg:0"] != node:
                    return None
                bound = builtin_binding(address, arguments[0]["callee"], "set")
                if bound is None:
                    return None
                proofs.extend((arguments[1], bound))
            elif graph.nodes[use].get("type") == "Phi":
                joined = single_roles(address, use, ("test", "body", "orelse"))
                if joined is None or joined[0]["test"] == node:
                    return None
                later = membership_storage_uses(address, use, active | {node})
                if later is None:
                    return None
                proofs.extend((joined[1], *later))
            else:
                return None
        return tuple(proofs)

    @cache
    def closed_key_membership(address, node, active=frozenset()):
        """Read a finite builtin membership domain without choosing a control arm."""
        if node in active:
            return None
        active = active | {node}
        wrapper = entries[address].graph
        graph = wrapper.G
        source = graph.nodes[node].get("expr_obj")
        value, proofs = literal(wrapper, node)
        key_types = {str, int, bool}
        if type(value) in {tuple, frozenset} and all(type(key) in key_types for key in value):
            return type(value), literal_key_membership(value), proofs
        if isinstance(source, (ast.Set, ast.List, ast.Tuple)):
            operands, display = links(address, node)
            if len(operands) != len(source.elts) or any(role != "elts" for _, role in operands):
                return None
            members = tuple(literal(wrapper, element) for element, _ in operands)
            if any(type(member) not in key_types for member, _ in members):
                return None
            kind = {ast.Set: set, ast.List: list, ast.Tuple: tuple}[type(source)]
            storage = () if kind is tuple else membership_storage_uses(address, node)
            if storage is None:
                return None
            return kind, literal_key_membership(tuple(member for member, _ in members)), (
                display, *storage, *(proof for _, evidence in members for proof in evidence),
            )
        if isinstance(source, ast.SetComp):
            display = single_roles(address, node, ("elt", "generators"))
            if display is None or len(source.generators) != 1 or not isinstance(source.elt, ast.Name):
                return None
            clause_id = display[0]["generators"]
            clause = graph.nodes[clause_id]
            generator = clause.get("expr_obj")
            iteration = single_roles(address, clause_id, ("iter",))
            bindings = (clause.get("attributes") or {}).get("loop_target_bindings") or {}
            if (not isinstance(generator, ast.comprehension) or generator.is_async or generator.ifs or iteration is None
                    or not isinstance(generator.target, ast.Name) or source.elt.id != generator.target.id
                    or bindings != {generator.target.id: display[0]["elt"]}):
                return None
            supplied = closed_key_membership(address, iteration[0]["iter"], active)
            storage = membership_storage_uses(address, node)
            if supplied is None or storage is None:
                return None
            return set, supplied[1], (display[1], iteration[1], *storage, *supplied[2])
        if isinstance(source, ast.Call) and len(source.args) == 1 and not source.keywords:
            arguments = single_roles(address, node, ("callee", "arg:0"))
            if arguments is None:
                return None
            callee = builtin_binding(address, arguments[0]["callee"], "set")
            supplied = closed_key_membership(address, arguments[0]["arg:0"], active) if callee is not None else None
            storage = membership_storage_uses(address, node)
            if supplied is None or storage is None:
                return None
            return set, supplied[1], (callee, arguments[1], *storage, *supplied[2])
        branch = graph.nodes[node].get("type") == "Phi"
        if branch:
            operands = single_roles(address, node, ("test", "body", "orelse"))
            sides = ("body", "orelse")
        elif isinstance(source, ast.BinOp) and isinstance(source.op, ast.Add):
            sides = ("lhs", "rhs")
            operands = single_roles(address, node, sides)
        else:
            return None
        if operands is None:
            return None
        left, right = (closed_key_membership(address, operands[0][side], active) for side in sides)
        if left is None or right is None or left[0] is not right[0] or not branch and left[0] is not tuple:
            return None

        def contains(key):
            a, a_proofs = left[1](key)
            b, b_proofs = right[1](key)
            if branch:
                result = a if a is b else None
            elif a is True or b is True:
                result = True
            else:
                result = False if a is False and b is False else None
            return result, (*a_proofs, *b_proofs)

        return left[0], contains, (operands[1], *left[2], *right[2])

    def source_row_predicate(address, predicate, element):
        """Evaluate a source row predicate from its exact operands and literal domains."""
        wrapper = entries[address].graph
        graph = wrapper.G
        expression = graph.nodes[predicate].get("expr_obj")
        if isinstance(expression, ast.BoolOp):
            operands, cell = links(address, predicate)
            by_role = {role: value for value, role in operands}
            positions = tuple(f"value:{index}" for index in range(len(expression.values)))
            if (not isinstance(expression.op, (ast.And, ast.Or)) or len(operands) != len(positions)
                    or set(by_role) != set(positions)):
                return None
            subpredicates = tuple(source_row_predicate(address, by_role[role], element) for role in positions)
            if any(part is None for part in subpredicates):
                return None
            short_circuit = isinstance(expression.op, ast.Or)

            def evaluate(row):
                evidence = []
                known = True
                for test, _, _ in subpredicates:
                    observed = test(row)
                    if observed is None:
                        return None
                    answer, proof = observed
                    evidence.extend(proof)
                    if answer is short_circuit:
                        return answer, tuple(evidence)
                    known &= answer is not None
                return (not short_circuit if known else None), tuple(evidence)

            return evaluate, {read for _, reads, _ in subpredicates for read in reads}, (
                cell, *(proof for _, _, proofs in subpredicates for proof in proofs),
            )
        comparison = single_roles(address, predicate, ("lhs", "rhs"))
        if not (isinstance(expression, ast.Compare) and len(expression.ops) == 1 and comparison is not None):
            return None
        operation = expression.ops[0]
        if not isinstance(operation, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)):
            return None
        left, right = (comparison[0][role] for role in ("lhs", "rhs"))
        observed = ValueOrigin(address, element)
        read = mapping_key_read(observed, element, left)
        substring = False
        if read is None and isinstance(operation, (ast.In, ast.NotIn)):
            left, right = right, left
            read = mapping_key_read(observed, element, left)
            substring = read is not None
        if read is None or not set(graph.successors(left)) <= {predicate}:
            return None
        read_expression = graph.nodes[left].get("expr_obj")
        if isinstance(read_expression, ast.Call) and len(read_expression.args) != 1:
            return None
        field, evidence = literal(wrapper, read[0])
        if type(field) not in {str, bool, int}:
            return None
        proofs = [comparison[1], read[1], *evidence]
        if isinstance(operation, (ast.In, ast.NotIn)) and not substring:
            domain = closed_key_membership(address, right)
            if domain is None:
                return None
            _, membership, domain_proofs = domain
            proofs.extend(domain_proofs)
        else:
            comparison_value, evidence = literal(wrapper, right)
            if type(comparison_value) not in {str, bool, int} or substring and type(comparison_value) is not str:
                return None
            membership = literal_key_membership((comparison_value,))
            proofs.extend(evidence)
        inclusion = isinstance(operation, (ast.In, ast.Eq))

        def evaluate(row):
            key = member(row, field)
            if key is None:
                return None
            owner = entries[key.address].graph
            value, literal_proofs = literal(owner, key.node)
            evidence = ()
            if type(value) not in {str, int, bool, type(None)}:
                proven = require_class(_source_numeric_scope(owner), key.node, book=book)
                if not isinstance(proven, ClassEvidence) or proven.class_identity not in {
                    "builtins.str", "builtins.int", "builtins.bool", "builtins.NoneType",
                }:
                    return None
                evidence = (proven.subject_cell, *proven.proof_cells)
            sources = (*key.proofs, *literal_proofs, *evidence)
            if substring:
                return ((comparison_value in value) == inclusion if type(value) is str else None), sources
            found, membership_proofs = membership(key)
            return (found == inclusion if found is not None else None), (*sources, *membership_proofs)

        return evaluate, {left}, tuple(proofs)

    def full_slice_selection(address, store):
        graph = entries[address].graph.G
        written = single_roles(address, store, ("base", "index", "value"))
        if written is None:
            return None
        operands, receipt = written
        sequence, index, selected = (operands[role] for role in ("base", "index", "value"))
        subscript = graph.nodes[index].get("expr_obj")
        if (sequence == store or not isinstance(subscript, ast.Slice)
                or any((subscript.lower, subscript.upper, subscript.step))
                or set(graph.successors(selected)) != {store}):
            return None
        predicate = source_row_filter(address, selected, sequence)
        return None if predicate is None else (operands, receipt, predicate)

    def filtered_sequence_rows(address, node, container, same_storage_uses):
        """Carry row identities through a full-slice filter and its control join."""
        graph = entries[address].graph.G
        merge = graph.nodes[node].get("type") == "Phi"
        if merge:
            joined = single_roles(address, node, ("test", "body", "orelse"))
            if joined is None:
                return None
            revisions = tuple(joined[0][role] for role in ("body", "orelse"))
            stores = []
            for value, unchanged in (revisions, revisions[::-1]):
                if graph.nodes[value].get("type") != "IndexedStore":
                    continue
                operands = single_roles(address, value, ("base", "index", "value"))
                if operands is not None and operands[0]["base"] == unchanged:
                    stores.append(value)
            if len(stores) != 1:
                return None
            store, = stores
            unmodified = next(value for value in revisions if value != store)
        else:
            store, unmodified = node, None
        selection = full_slice_selection(address, store)
        if selection is None:
            return None
        operands, written, predicate = selection
        sequence, index, selected = (operands[role] for role in ("base", "index", "value"))
        if sequence == node or merge and unmodified != sequence:
            return None
        scope = _source_numeric_scope(entries[address].graph)
        mutation = book.latest_ref(SOURCE_SEQUENCE_MUTATION, (scope, store))
        shape = (sequence, "setitem", "duplicates", (index, selected), "sequence")
        if mutation is not None and book.page(mutation.page).cell(mutation.row, mutation.column) != shape:
            return None
        clause, element, evaluate, reads, predicate_proofs = predicate
        # Every admitted use of the original sequence either reads the
        # filter, replaces the full slice, or names the untouched arm.
        # An additional writer needs its execution order proved separately.
        original = sequence_rows(address, sequence, store, same_storage_uses=frozenset({node, clause}))
        if original is None:
            return None
        rows, proofs, grew = original
        if mutation is None:
            # Source linking can prove the receiver's builtin list after the
            # reducer sees its first store, e.g. a factory's tuple projection.
            mutation = book.post(
                SOURCE_SEQUENCE_MUTATION, (scope, store), shape,
                stage=REDUCTION, mode=Mode.CONCORD,
                provenance=Derived(tuple(dict.fromkeys((
                    identity(address, store), written, *proofs,
                )))),
            )
        evidence = [*proofs, written, mutation, *predicate_proofs,
                    *((joined[1],) if merge else ())]
        appended = []
        row_uses = []
        for use in graph.successors(node):
            if use == container or use in same_storage_uses:
                continue
            lookup = unused_append_lookup(address, node, use)
            if lookup is not None:
                evidence.append(lookup)
                continue
            row = append_effect(address, node, use)
            if row is None:
                row_uses.append((node, use))
                continue
            after = execution_precedes(address, store, use)
            if after is None:
                return None
            appended.append(row)
            evidence.extend((*row.proofs, *after))
        kept, examined, filtered = [], [], []
        for row in rows:
            if row.container != sequence:
                frame = row.frame
                while frame is not None and frame.caller != address:
                    frame = frame.parent
                if row.published_at is not None and row.published_at[0] == address:
                    event = row.published_at[1]
                else:
                    event = row.container if row.address == address else (None if frame is None else frame.call)
                if event is None:
                    return None
                before = execution_precedes(address, event, selected)
                if before is None:
                    after = execution_precedes(address, store, event)
                    if after is None:
                        return None
                    kept.append(row)
                    filtered.append(row)
                    evidence.extend(after)
                    continue
                evidence.extend(before)
            uses = readers_only(row.address, row.node, row.container, row)
            if uses is None:
                return None
            observed = evaluate(row)
            if observed is None:
                return None
            examined.append(row)
            keep, matched = observed
            evidence.extend((*uses, *matched))
            if keep is not False:
                filtered.append(row)
            if merge or keep is not False:
                kept.append(replace(row, definite=row.definite and keep is True))
        for read in sorted(reads):
            post_row_key_class(address, element, read, examined, evidence)
        if merge:
            # Users of the write's arm can see only the rows retained by the
            # filter. Their writes still affect the original dictionaries.
            branch_uses = ((store, use) for use in graph.successors(store) if use != node)
            branch = apply_sequence_row_effects(address, [*filtered, *appended], branch_uses)
            if branch is None:
                return None
            branch_rows, branch_proofs = branch
            evidence.extend(branch_proofs)
            overwritten = {(row.address, row.node, row.published_at): row.overwritten_keys for row in branch_rows}
            kept = [replace(row, overwritten_keys=row.overwritten_keys | overwritten.get(
                (row.address, row.node, row.published_at), frozenset(),
            )) for row in kept]
        observed = apply_sequence_row_effects(address, [*kept, *appended], row_uses)
        if observed is None:
            return None
        output, observation_proofs = observed
        return output, tuple(dict.fromkeys((*evidence, *observation_proofs))), grew or bool(appended)

    def factory_sequence_rows(address, node, container, same_storage_uses):
        """Follow a list and its lexical writers out of one tuple activation."""
        caller = entries[address].graph
        indexed = single_roles(address, node, ("base", "index"))
        if indexed is None or caller.G.nodes[node].get("type") != "Indexed":
            return None
        instantiation = indexed[0]["base"]
        activation = tuple_activation(address, instantiation)
        if activation is None:
            return None
        factory, projections = activation
        if node not in projections or sum(projection[0] == projections[node][0] for projection in projections.values()) != 1:
            return None
        stored, sources = projections[node]
        graph = entries[factory].graph.G
        parents = tuple(graph.successors(stored))
        if (not isinstance(graph.nodes[stored].get("expr_obj"), ast.List) or len(parents) != 1
                or not isinstance(graph.nodes[parents[0]].get("expr_obj"), ast.Tuple)):
            return None
        original = sequence_rows(factory, stored, parents[0])
        if original is None:
            return None
        owned_rows, source_proofs, grew = original
        rows = [replace(row, published_at=(address, instantiation)) for row in owned_rows]
        instance_activity = unconditional_activity(address, instantiation)
        if instance_activity is None:
            return None
        proofs = [*sources, *source_proofs, *instance_activity]
        callbacks = {}
        for projected, (member, _) in projections.items():
            code = book.latest_ref(CALLABLE_IDENTITY, (_source_numeric_scope(entries[factory].graph), member))
            if code is None:
                continue
            callbacks[projected] = book.page(code.page).cell(code.row, code.column)
        row_uses = []
        for use in caller.G.successors(node):
            if use == container or use in same_storage_uses:
                continue
            lookup = unused_append_lookup(address, node, use)
            if lookup is not None:
                proofs.append(lookup)
                continue
            direct = append_effect(address, node, use)
            if direct is None:
                row_uses.append((node, use))
                continue
            rows.append(direct)
            proofs.extend(direct.proofs)
            grew = True
        scope = caller.G.graph["lexical_read_scope"]
        callback_targets = set(callbacks.values())
        invocations = []
        direct_sites = set()
        # A source callback can share a code address across activations. Its
        # chosen lexical binding and factory call establish the instance.
        for use, data in caller.G.nodes(data=True):
            call = data.get("expr_obj")
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
                continue
            selector, selector_binding = lexical_value(scope, call.func.id)
            target = call_target(address, use)
            if selector not in callbacks:
                if target is not None and target[0] in callback_targets:
                    projection = None if selector is None else single_roles(address, selector, ("base", "index"))
                    other = None if projection is None else projection[0]["base"]
                    separate = None if other is None or other == instantiation else tuple_activation(address, other)
                    if separate is None or separate[0] != factory or selector not in separate[1]:
                        return None
                    other_member, other_cells = separate[1][selector]
                    code = book.latest_ref(CALLABLE_IDENTITY, (_source_numeric_scope(entries[factory].graph), other_member))
                    if code is None or book.page(code.page).cell(code.row, code.column) != target[0]:
                        return None
                    # Each evaluation of the factory creates its own list.
                    # The other callback projects from a different evaluation.
                    proofs.extend((selector_binding, code, *target[1], *other_cells))
                continue
            if target is None or target[0] != callbacks[selector]:
                return None
            activity = activity_domain(address, use)
            if activity is None:
                return None
            cells, definite = activity
            invocations.append((address, use, selector, selector_binding, target[0], None,
                                (*target[1], *cells), definite))
            direct_sites.add(use)
        for selector, callee in callbacks.items():
            forwarded = forwarded_invocations(address, selector)
            if forwarded is None:
                return None
            for owner, use, parent, cells, definite in forwarded:
                if owner == address and parent is None and use in direct_sites:
                    continue
                invocations.append((owner, use, selector, None, callee, parent, cells, definite))

        for owner, use, selector, selector_binding, callee, parent_frame, invoke_cells, definite in invocations:
            target_cells = (*invoke_cells, *(parent_frame.proofs if parent_frame is not None else ()))
            capture = packed_capture(
                address, use, callee, instantiation, node, activation, selector, selector_binding,
                invocation=(owner, use), invocation_cells=target_cells,
            )
            child_graph = entries[callee].graph.G
            child_scope = child_graph.graph["lexical_read_scope"]
            child_captures = book.page(SOURCE_CLOSURE_CAPTURE)
            capture_rows = tuple(child_captures.scope_rows(child_scope))
            closure_inputs = {
                attrs.get("binding_name") for _, child_node in child_graph.nodes(data=True)
                for attrs in (child_node.get("attributes") or {},)
                if child_node.get("type") == "Input" and attrs.get("binding_kind") == "closure"
            }
            if closure_inputs != {row[1] for row in capture_rows}:
                return None
            for row in capture_rows:
                if capture is not None and row == capture[0].row:
                    continue
                _environment, parent_binding, _formal = child_captures.latest(row)
                if parent_binding.row[0] != graph.graph["lexical_read_scope"]:
                    return None
                other = book.page(NAME_BINDING).cell(parent_binding.row, parent_binding.column).value_id
                allowed, uncalled = None, ()
                if other in captured_values(factory)[0]:
                    uncalled = uncalled_factory_scope(factory)
                    if uncalled is None:
                        return None
                    allowed = identity(factory, other)
                footprint = fresh_storage(ValueOrigin(factory, other, parents[0]), before_closure_return=allowed)
                if footprint is None or identity(factory, stored) in footprint[0]:
                    return None
                proofs.extend((book.latest_ref(SOURCE_CLOSURE_CAPTURE, row), *uncalled, *footprint[1]))
            if capture is None:
                continue
            effect = captured_append_effects(
                owner, node, use, capture, issued_target=(callee, target_cells), parent_frame=parent_frame,
            )
            if effect is None:
                return None
            appended, effect_cells = effect
            for row in appended:
                producer_activity = activity_domain(row.address, row.container)
                if producer_activity is None:
                    return None
                producer_cells, unconditional = producer_activity
                rows.append(replace(row, definite=definite and unconditional and row.definite))
                proofs.extend((*row.proofs, *producer_cells))
            proofs.extend((*effect_cells, *invoke_cells))
            grew = True
        observed = apply_sequence_row_effects(address, rows, row_uses)
        if observed is None:
            return None
        rows, observation_proofs = observed
        return rows, tuple(dict.fromkeys((*proofs, *observation_proofs))), grew

    def row_key_matches(origin, expected):
        """Compare an exact row key or exclude it by its authored string parts."""
        wrapper = entries[origin.address].graph
        value, proofs = literal(wrapper, origin.node)
        if type(value) in {str, int, bool}:
            return value == expected, proofs
        expression = wrapper.G.nodes[origin.node].get("expr_obj")
        if type(expected) is not str or not isinstance(expression, ast.JoinedStr):
            return None, ()
        parts, operands = links(origin.address, origin.node)
        if len(parts) != len(expression.values) or any(role != "values" for _, role in parts):
            return None, ()
        # Formatted values can yield any text. Only the ordered literal
        # parts at either end constrain the result of every successful call.
        pieces, proofs = [], [identity(origin.address, origin.node), operands]
        for (part, _), syntax in zip(parts, expression.values, strict=True):
            if isinstance(syntax, ast.FormattedValue):
                pieces.append(None)
                continue
            text, cells = literal(wrapper, part)
            if not isinstance(syntax, ast.Constant) or type(text) is not str or text != syntax.value:
                return None, ()
            pieces.append(text)
            proofs.extend(cells)
        if None not in pieces:
            return "".join(pieces) == expected, tuple(proofs)
        first = pieces.index(None)
        last = len(pieces) - pieces[::-1].index(None)
        prefix = "".join(pieces[:first])
        suffix = "".join(pieces[last:])
        if len(expected) < len(prefix) + len(suffix) or not (
            expected.startswith(prefix) and expected.endswith(suffix)
        ):
            return False, tuple(proofs)
        return None, ()

    def post_row_key_class(address, element, read, rows, traversal):
        """Keep a borrowed predicate read typed without making its value constant."""
        nonlocal count
        scope = _source_numeric_scope(entries[address].graph)
        if not rows or book.latest_ref(SOURCE_VALUE_CLASS, (scope, read)) is not None:
            return
        key_read = mapping_key_read(ValueOrigin(address, element), element, read)
        if key_read is None:
            return
        key, key_proofs = literal(entries[address].graph, key_read[0])
        if type(key) not in {str, int, bool}:
            return
        classes = set()
        proofs = [identity(address, read), key_read[1], *key_proofs, *traversal]
        for row in rows:
            value = member(row, key)
            if value is None:
                return
            answer = require_class(_source_numeric_scope(entries[value.address].graph), value.node, book=book)
            if not isinstance(answer, ClassEvidence):
                return
            classes.add((answer.class_identity, answer.precision_limbs))
            proofs.extend((*value.proofs, answer.subject_cell, *answer.proof_cells))
        if len(classes) == 1:
            (class_identity, precision), = classes
            _concord_source_value_class(
                scope, int(read), class_identity, precision_limbs=precision, source="source row predicate member",
                provenance=Derived(tuple(dict.fromkeys(proofs))),
            )
            count += 1

    def first_matching_row(address, node, expression):
        """The first row of a finite source sequence with a proved key match."""
        if len(expression.args) not in {1, 2} or expression.keywords:
            return None
        call = single_roles(address, node, ("callee", *(f"arg:{i}" for i in range(len(expression.args)))))
        if call is None:
            return None
        call_operands, call_cell = call
        definition = builtin_binding(address, call_operands["callee"], "next")
        if definition is None:
            return None
        default = call_operands.get("arg:1")
        default_proof = ()
        if default is not None:
            syntax = expression.args[1]
            # The default is evaluated even on a hit. Only a literal can
            # be ignored safely while reading the original row identities.
            if not isinstance(syntax, ast.Constant):
                return None
            value, default_proof = literal(entries[address].graph, default)
            if not default_proof or type(value) is not type(syntax.value) or value != syntax.value:
                return None
        generator = call_operands["arg:0"]
        graph = entries[address].graph.G
        if (graph.nodes[generator].get("type") != "GeneratorExp" or generator in returned_values(address)
                or set(graph.successors(generator)) != {node}):
            return None
        generated = single_roles(address, generator, ("elt", "generators"))
        if generated is None:
            return None
        generated_operands, generator_cell = generated
        element = generated_operands["elt"]
        clause = generated_operands["generators"]
        source = graph.nodes[clause].get("expr_obj")
        iteration = single_roles(address, clause, ("iter", "ifs"))
        if not isinstance(source, ast.comprehension) or source.is_async or iteration is None:
            return None
        if tuple((graph.nodes[clause].get("attributes") or {}).get("loop_target_bindings", {}).values()) != (element,):
            return None
        iteration_operands, iteration_cell = iteration
        predicate = iteration_operands["ifs"]
        compare = graph.nodes[predicate].get("expr_obj")
        comparison = single_roles(address, predicate, ("lhs", "rhs"))
        if not (isinstance(compare, ast.Compare) and len(compare.ops) == 1
                and isinstance(compare.ops[0], ast.Eq) and comparison is not None):
            return None
        comparison_operands, comparison_cell = comparison
        for left, right in (("lhs", "rhs"), ("rhs", "lhs")):
            key_read = comparison_operands[left]
            if graph.nodes[key_read].get("type") != "Indexed":
                continue
            tested = single_roles(address, key_read, ("base", "index"))
            if tested is None or tested[0]["base"] != element:
                continue
            key, key_cells = literal(entries[address].graph, tested[0]["index"])
            match, match_cells = literal(entries[address].graph, comparison_operands[right])
            if type(key) not in {str, int, bool} or type(match) not in {str, int, bool}:
                continue
            iterable = iteration_operands["iter"]
            origin = resolve(address, iterable)
            local = (origin.address, origin.node) == (address, iterable)
            local_use = clause if local else origin.container
            rows = sequence_rows(origin.address, origin.node, local_use)
            caller_uses = () if local else readers_only(address, iterable, clause, origin)
            if rows is None or caller_uses is None:
                return None
            members, source_uses, grew = rows
            checked = [*origin.proofs, *source_uses, *caller_uses, definition, call_cell, generator_cell, *default_proof,
                       iteration_cell, comparison_cell, tested[1], *key_cells, *match_cells]
            hits, examined = [], []
            for row in members:
                selected = member(row, key)
                uses = readers_only(row.address, row.node, row.container, row)
                if selected is None or uses is None:
                    return None
                matches, tag_cells = row_key_matches(selected, match)
                if matches is None:
                    return None
                examined.append(row)
                checked.extend((*row.proofs, *uses, *selected.proofs, *tag_cells))
                if matches:
                    hits.append(row)
                    if not grew:
                        break
            if len(hits) == 1 and hits[0].definite:
                post_row_key_class(address, element, key_read, examined, checked)
                row = hits[0]
                return replace(row, proofs=tuple(checked))
            if not hits and default is not None:
                post_row_key_class(address, element, key_read, examined, checked)
                return ValueOrigin(address, default, node, proofs=tuple(checked))
        return None

    @cache
    def resolve(address, node):
        if (address, node) in pending:
            return ValueOrigin(address, node)
        pending.add((address, node))
        try:
            graph = entries[address].graph.G
            data = graph.nodes[node]
            expression = data.get("expr_obj")
            if data.get("type") == "Indexed":
                indexed = single_roles(address, node, ("base", "index"))
                if indexed is not None:
                    operands, projection = indexed
                    key, key_cells = literal(entries[address].graph, operands["index"])
                    if type(key) in {str, int, bool}:
                        base = operands["base"]
                        # Project a source call through its invocation. Its
                        # return may name a borrowed formal or a later
                        # version of that formal, whose allocation belongs
                        # to this caller and whose intervening effects still
                        # need to be checked.
                        source_call = (isinstance(graph.nodes[base].get("expr_obj"), ast.Call)
                                       and call_result(address, base) is not None)
                        origin = ValueOrigin(address, base) if source_call else resolve(address, base)
                        selected = member(origin, key)
                        local = (origin.address, origin.node) == (address, base)
                        caller_uses = readers_only(address, base, node, origin)
                        source_uses = () if local else readers_only(
                            origin.address, origin.node, origin.container, origin,
                        )
                        if selected is not None and caller_uses is not None and source_uses is not None:
                            return ValueOrigin(
                                selected.address, selected.node, selected.container, selected.frame,
                                (*origin.proofs, projection, *key_cells, *selected.proofs,
                                 *caller_uses, *source_uses),
                            )
            elif isinstance(expression, ast.Call):
                selected = call_result(address, node)
                if selected is not None:
                    return selected
                selected = first_matching_row(address, node, expression)
                if selected is not None:
                    return selected
            return ValueOrigin(address, node)
        finally:
            pending.remove((address, node))

    count = 0
    for address, entry in entries.items():
        scope = _source_numeric_scope(entry.graph)
        for node, data in entry.graph.G.nodes(data=True):
            if data.get("type") != "Indexed":
                continue
            origin = resolve(address, node)
            if not origin.proofs:
                continue
            result = identity(address, node)
            original = identity(origin.address, origin.node)
            cell = book.latest_ref(SOURCE_AGGREGATE_VALUE_ORIGIN, result.row)
            if cell is None:
                cell = book.post(
                    SOURCE_AGGREGATE_VALUE_ORIGIN, result.row, original,
                    stage=REDUCTION, mode=Mode.CONCORD,
                    provenance=Derived(tuple(dict.fromkeys((result, original, *origin.proofs)))),
                )
                count += 1
            source = require_class(_source_numeric_scope(entries[origin.address].graph), origin.node, book=book)
            if isinstance(source, ClassEvidence) and book.latest_ref(SOURCE_VALUE_CLASS, (scope, node)) is None:
                _concord_source_value_class(
                    scope, int(node), source.class_identity,
                    precision_limbs=source.precision_limbs, source="selected source aggregate member",
                    provenance=Derived(tuple(dict.fromkeys((cell, source.subject_cell, *source.proof_cells)))),
                )
                count += 1
    return count
