"""Planner concordance posts: the single-api posts the deployment planner makes for regions, callsite binding, activation and specialization."""

from __future__ import annotations

import ast
from typing import Any, Iterable, Mapping


def _class_proves_value(book: Any, class_cell: Any, value_cell: Any) -> bool:
    """Follow only class revisions to an exact source value identity cause."""

    from .concorded_literals import origin_cell
    from .concordance_declarations import (
        CANONICAL_VALUE, INGESTION_VALUE, SOURCE_VALUE_CLASS,
    )

    try:
        wanted = origin_cell(book, value_cell)
    except ValueError:
        return False
    pending, seen = [class_cell], set()
    while pending:
        current = pending.pop()
        if current in seen or current.page != SOURCE_VALUE_CLASS:
            continue
        seen.add(current)
        for source, _stage in book.edges_into(current):
            if source.page == SOURCE_VALUE_CLASS:
                pending.append(source)
            elif source.page in {CANONICAL_VALUE, INGESTION_VALUE}:
                try:
                    if origin_cell(book, source) == wanted:
                        return True
                except ValueError:
                    pass
    return False


def post_bound_display_rows(edges: Any, wrappers: Any, book: Any) -> None:
    """Publish element layout when every incoming edge passes a fresh scalar display."""
    from collections import defaultdict

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        LINKED_VALUE_ABI_SETTLEMENT, PROCESS_GRAPH_OPERANDS, VALUE_TYPE_ABI,
    )
    from .identity_concordance import concord_sequence_row_dtypes
    from .process_graph_facts import operands

    incoming = defaultdict(list)
    for caller, actual, callee, formal in edges:
        data = callee.nodes.get(int(formal)) or {}
        if (data.get("attributes") or {}).get("binding_kind") != "parameter":
            continue
        consumers = tuple(data.get("children") or ())
        if len(consumers) != 1:
            continue
        consumer, role = consumers[0]
        attrs = callee.nodes[int(consumer)].get("attributes") or {}
        if (role == "arg:0" and attrs.get("producer_kind") == "aggregate_materialization"
                and tuple(attrs.get("materialized_source_value_ids") or ()) == (int(formal),)):
            incoming[(id(callee), int(formal))].append((caller, int(actual)))

    def arm(graph, value_id):
        scope = graph.graph.get("lexical_read_scope")
        ref = book.latest_ref(VALUE_TYPE_ABI, (scope, value_id)) if scope else None
        if ref is not None:
            fact = book.page(VALUE_TYPE_ABI).cell(ref.row, ref.column)
            arms = tuple(getattr(fact, "physical_alternatives", ()))
            if len(arms) == 1:
                return ref, arms[0]
        return None, None

    def display_evidence(graph, value_id, formal_arm):
        data = graph.nodes.get(value_id) or {}
        expr = data.get("expr_obj")
        uses = tuple(data.get("children") or ())
        if not isinstance(expr, ast.List) or not expr.elts or len(uses) != 1:
            return ()
        call_id, role = uses[0]
        call = graph.nodes[int(call_id)].get("expr_obj")
        # The display is made at this argument. An aliased or mutated list
        # cannot borrow the types of the elements that initialized it.
        if not isinstance(call, ast.Call) or not str(role).startswith("arg:"):
            return ()
        if not any(ast.dump(expr, include_attributes=True) ==
                   ast.dump(argument, include_attributes=True) for argument in call.args):
            return ()
        wrapper = wrappers[id(graph)]
        source = node_identity_cell(wrapper, value_id, book=book)
        display_abi, display_arm = arm(graph, value_id)
        if (source not in formal_arm.source_cells or display_arm is None
                or display_arm.identity != "builtins.list" or display_arm.storage != "span"
                or display_arm.rank != 1 or display_arm.dtype != formal_arm.dtype):
            return ()
        members, operand = operands(wrapper, value_id)
        if (operand.page != PROCESS_GRAPH_OPERANDS or len(members) != len(expr.elts)
                or any(role != "elts" for _, role in members)):
            return ()
        call_edges, call_operand = operands(wrapper, int(call_id))
        if (call_operand.page != PROCESS_GRAPH_OPERANDS
                or (source, str(role)) not in call_edges):
            return ()
        proof = [source, display_abi, operand, call_operand]
        scalar_class = {"int64": "builtins.int", "float64": "builtins.float",
                        "bool": "builtins.bool"}[formal_arm.dtype]
        for leaf, _ in members:
            leaf_id = int(leaf.row[1])
            leaf_abi, leaf_arm = arm(graph, leaf_id)
            if (leaf != node_identity_cell(wrapper, leaf_id, book=book)
                    or leaf_arm is None or leaf_arm.identity != scalar_class
                    or leaf_arm.storage != "scalar" or leaf_arm.rank != 0
                    or leaf_arm.dtype != formal_arm.dtype or leaf_arm.shape != ()
                    or leaf not in {cell for cell, _ in book.edges_into(leaf_abi)}):
                return ()
            proof.extend((leaf, leaf_abi, *leaf_arm.source_cells))
        return tuple(proof)

    for (graph_key, formal), sources in incoming.items():
        wrapper = wrappers[graph_key]
        formal_abi, formal_arm = arm(wrapper.G, formal)
        if (formal_arm is None or formal_arm.identity != "builtins.list"
                or formal_arm.storage != "span" or formal_arm.rank != 1
                or formal_arm.dtype not in {"int64", "float64", "bool"}):
            continue
        receipts = [display_evidence(caller, actual, formal_arm) for caller, actual in sources]
        if all(receipts):
            causes = (node_identity_cell(wrapper, formal, book=book), formal_abi,
                      *(cell for receipt in receipts for cell in receipt))
            concord_sequence_row_dtypes(
                wrapper.G.graph["lexical_read_scope"], {formal: (formal_arm.dtype,)},
                source="fresh scalar display call arguments",
                sources=tuple(dict.fromkeys(causes)), stage=LINKED_VALUE_ABI_SETTLEMENT,
            )


def materialized_sequence_row_dtype(
    graph: Any, node_id: int,
) -> tuple[str | None, tuple[Any, ...]]:
    """Prove the one native row of ``list(bytes)``/``tuple(bytes)``.

    Program: ``_octets(data: bytes)`` constructs ``tensor(list(data))``.
    The list's class says nothing about its elements; its exact materializer
    input and the declared bytes iterator contract do. No payload is read.
    """

    from ..common.tensors.topological_reducer import (
        _source_numeric_scope, node_identity_cell,
    )
    from ..transmogrifier.graph.python_identity_programs import (
        BUILTIN_ITERABLE_ELEMENTS, resolve_python_identity,
    )
    from .concorded_literals import origin_cell
    from .concordance_declarations import (
        BUILTIN_ITERABLE_ELEMENT, INGESTION, INGEST_SOURCE,
        NAME_BINDING, PLANNER_HIERARCHY, PLANNER_SPECIALIZATION_PAGE,
        PROCESS_GRAPH_OPERANDS, SEQUENCE_ROW_DTYPE, SOURCE_PYTHON_IDENTITY,
        SOURCE_VALUE_CLASS, VALUE_TYPE_ABI,
        SpecializationFact, SpecializationSource,
    )
    from .identity_concordance import (
        Novel, Mode, Ref, concord_sequence_row_dtypes,
        current_identity_book,
    )
    from .process_graph_facts import operands
    from .source_evidence_resolver import ClassEvidence, require_class

    node_id = int(node_id)
    if node_id not in graph.G:
        return None, ()
    book = current_identity_book()
    numeric_scope = _source_numeric_scope(graph.G)
    lexical_scope = graph.G.graph.get("lexical_read_scope")
    if lexical_scope is None:
        return None, ()
    materializer = node_identity_cell(graph, node_id, book=book)
    identity = book.latest_ref(SOURCE_PYTHON_IDENTITY, (numeric_scope, node_id))
    if identity is None:
        # A specialized graph keeps the exact row selected by canonical
        # relabel; its numeric scope is the authored source scope, while the
        # current graph has a new specialization scope. Verify its identity
        # cause below rather than rebuilding that row from a function name.
        source_row = (graph.G.nodes[node_id].get("attributes") or {}).get(
            "source_python_identity_row"
        )
        if (isinstance(source_row, tuple) and len(source_row) == 2
                and int(source_row[1]) == node_id):
            identity = book.latest_ref(SOURCE_PYTHON_IDENTITY, source_row)
    if identity is None:
        return None, ()
    identity_fact = book.page(SOURCE_PYTHON_IDENTITY).cell(
        identity.row, identity.column,
    )
    if not (isinstance(identity_fact, tuple) and len(identity_fact) == 4
            and identity_fact[0] in {"builtins.list", "builtins.tuple"}):
        return None, ()
    program = resolve_python_identity(identity_fact[0])
    if (program is None or program.kind != "object"
            or program.object_type not in {"resident_sequence", "resident_tuple"}
            or identity_fact[1] != program.kind):
        return None, ()
    try:
        same_call = any(
            origin_cell(book, source) == origin_cell(book, materializer)
            for source, _stage in book.edges_into(identity)
            if source.page == materializer.page
        )
    except ValueError:
        same_call = False
    if not same_call:
        return None, ()
    edges, operand = operands(graph, node_id)
    arguments = tuple(source for source, role in edges if role == "arg:0")
    if (operand.page != PROCESS_GRAPH_OPERANDS
            or len(arguments) != 1
            or any(role.startswith("arg:") and role != "arg:0"
                   for _source, role in edges)
            or materializer not in {
                source for source, _stage in book.edges_into(operand)
            }):
        return None, ()
    source_nodes = tuple(
        int(candidate) for candidate in graph.G
        if node_identity_cell(graph, int(candidate), book=book) == arguments[0]
    )
    if len(source_nodes) != 1:
        return None, ()
    source_id = source_nodes[0]
    attrs = graph.G.nodes[node_id].get("attributes") or {}
    source_data = graph.G.nodes[source_id]
    source_attrs = source_data.get("attributes") or {}
    attrs = graph.G.nodes[node_id].get("attributes") or {}
    bound_row = book.latest_ref(SEQUENCE_ROW_DTYPE, (tuple(lexical_scope), source_id))
    if bound_row is not None and source_attrs.get("binding_kind") == "parameter":
        incoming_fact = book.page(SEQUENCE_ROW_DTYPE).cell(bound_row.row, bound_row.column)
        if (isinstance(incoming_fact, tuple) and len(incoming_fact) == 2
                and incoming_fact[1] == "fresh scalar display call arguments"
                and incoming_fact[0] in (("int64",), ("float64",), ("bool",))
                and attrs.get("producer_kind") == "aggregate_materialization"
                and attrs.get("sequence_column_count") == 1
                and not attrs.get("sequence_key_columns")
                and tuple(attrs.get("materialized_source_value_ids") or ()) == (source_id,)
                and arguments[0] in {cell for cell, _ in book.edges_into(bound_row)}):
            causes = tuple(dict.fromkeys((materializer, identity, operand, arguments[0], bound_row)))
            row = concord_sequence_row_dtypes(
                tuple(lexical_scope), {node_id: incoming_fact[0]},
                source="bound scalar display materialization", sources=causes,
                stage=PLANNER_HIERARCHY,
            )
            ref = book.latest_ref(SEQUENCE_ROW_DTYPE, (tuple(lexical_scope), node_id))
            if row == incoming_fact[0] and ref is not None:
                return row[0], (ref, *causes)
    binding_page = book.page(NAME_BINDING)
    specialization_page = book.page(PLANNER_SPECIALIZATION_PAGE)
    formal_bindings = tuple(
        binding
        for specialization_row in specialization_page.scope_rows(tuple(lexical_scope))
        for binding in (
            book.latest_ref(NAME_BINDING, (
                tuple(lexical_scope), specialization_row[1], 0,
            )),
        )
        if binding is not None
        and (binding_fact := binding_page.cell(binding.row, binding.column)) is not None
        and getattr(binding_fact, "authored", False)   # an Unresolved cell binds nothing
        and int(binding_fact.value_id) == source_id
    )
    if (
        identity_fact[0] == "builtins.list"
        and source_data.get("type") == "Constant"
        and len(formal_bindings) == 1
    ):
        # _tensor([0]) is copied into a distinct callsite fork as a literal
        # formal. The list class states no element type. The exact copy's
        # specialization fact contains the authored payload, and the formal
        # binding joins that fact to this materializer's sole operand.
        binding = formal_bindings[0]
        parameter = binding.row[1]
        specialization = book.latest_ref(
            PLANNER_SPECIALIZATION_PAGE,
            (tuple(lexical_scope), str(parameter)),
        )
        spec_fact = (
            book.page(PLANNER_SPECIALIZATION_PAGE).cell(
                specialization.row, specialization.column,
            ) if specialization is not None else None
        )
        binding_fact = (
            book.page(NAME_BINDING).cell(binding.row, binding.column)
            if binding is not None else None
        )
        # The formal may have been folded to Constant before its specialized
        # SOURCE_VALUE_CLASS is published. The callsite's class Ref must prove
        # the SAME actual canonical value cited by this literal fact.
        actual_classes = tuple(
            class_cell
            for class_cell in tuple(
                (graph.G.graph.get("planner_parameter_class_cells") or {})
                .get(str(parameter)) or ()
            )
            if isinstance(class_cell, Ref)
            and class_cell.page == SOURCE_VALUE_CLASS
            and book.page(SOURCE_VALUE_CLASS).cell(
                class_cell.row, class_cell.column,
            )[0] == "builtins.list"
            and any(
                source.page == arguments[0].page
                and _class_proves_value(book, class_cell, source)
                for source, _stage in book.edges_into(specialization)
            )
        ) if specialization is not None else ()
        if (
            isinstance(spec_fact, SpecializationFact)
            and spec_fact.source == SpecializationSource.LITERAL
            and type(spec_fact.value) is list
            and spec_fact.value
            and type(source_attrs.get("value")) is list
            and len(source_attrs["value"]) == len(spec_fact.value)
            and all(
                type(actual) is type(recorded) and actual == recorded
                for actual, recorded in zip(
                    source_attrs["value"], spec_fact.value, strict=True,
                )
            )
            and binding_fact is not None
            and int(binding_fact.value_id) == source_id
            and source_attrs.get("producer_kind") == "aggregate_parameter"
            and bool(actual_classes)
            and attrs.get("producer_kind") == "aggregate_materialization"
            and attrs.get("sequence_column_count") == 1
            and tuple(attrs.get("materialized_source_value_ids") or ())
                == (source_id,)
        ):
            from ..transmogrifier.dtype_layout import python_int_literal_dtype

            dtypes = tuple(
                python_int_literal_dtype(value)
                for value in spec_fact.value
                if type(value) is int
            )
            if len(dtypes) == len(spec_fact.value) and len(set(dtypes)) == 1:
                causes = tuple(dict.fromkeys((
                    materializer, arguments[0], identity, operand,
                    specialization, binding, *actual_classes,
                )))
                resolved = concord_sequence_row_dtypes(
                    tuple(lexical_scope), {node_id: (dtypes[0],)},
                    source="specialized literal materialization",
                    sources=causes, stage=PLANNER_HIERARCHY,
                )
                receipt = book.latest_ref(
                    SEQUENCE_ROW_DTYPE, (tuple(lexical_scope), node_id),
                )
                if resolved == (dtypes[0],) and isinstance(receipt, Ref):
                    return resolved[0], (receipt, *causes)
    if (
        identity_fact[0] == "builtins.list"
        and str(source_data.get("type") or "").casefold() == "tuple"
        and source_attrs.get("producer_kind") == "aggregate"
        and source_attrs.get("aggregate_kind") == "tuple"
        and source_attrs.get("sequence_column_count") == 1
        and tuple(source_attrs.get("sequence_key_columns") or ()) == ()
        and attrs.get("producer_kind") == "aggregate_materialization"
        and attrs.get("sequence_column_count") == 1
        and tuple(attrs.get("materialized_source_value_ids") or ())
            == (source_id,)
    ):
        # Run70 _tensor(list(values)): every specialized tuple member has an
        # exact scalar ABI and callsite class cell. The ordered 'elts' edges
        # must account for the whole materialized row, not just one member.
        leaves = tuple(source_attrs.get("aggregate_leaf_value_ids") or ())
        class_fact = source_attrs.get("callsite_sequence_element_class_fact")
        class_cells = tuple(
            source_attrs.get("callsite_sequence_element_class_cells") or ()
        )
        if (
            leaves and all(type(leaf) is int for leaf in leaves)
            and isinstance(class_fact, tuple)
            and len(class_fact) == 3
            and class_fact == (
                class_fact[0], 1, "callsite iterable element class",
            )
            and class_fact[0] in {
                "builtins.bool", "builtins.int", "builtins.float",
            }
            and class_cells
            and all(isinstance(cell, Ref) and cell.page == SOURCE_VALUE_CLASS
                    for cell in class_cells)
        ):
            aggregate_edges, aggregate_operands = operands(graph, source_id)
            leaf_cells = tuple(
                node_identity_cell(graph, leaf_id, book=book)
                for leaf_id in leaves
            )
            member_proofs = []
            if (aggregate_operands.page == PROCESS_GRAPH_OPERANDS
                    and aggregate_edges == tuple(
                        (leaf_cell, "elts") for leaf_cell in leaf_cells
                    )):
                for leaf_id, leaf_cell in zip(leaves, leaf_cells, strict=True):
                    abi = book.latest_ref(
                        VALUE_TYPE_ABI, (tuple(lexical_scope), leaf_id),
                    )
                    abi_fact = (
                        None if abi is None else book.page(VALUE_TYPE_ABI).cell(
                            abi.row, abi.column,
                        )
                    )
                    arms = tuple(
                        getattr(abi_fact, "physical_alternatives", ()) or ()
                    )
                    matching = (
                        () if len(arms) != 1 else tuple(dict.fromkeys(
                            class_cell for class_cell in class_cells
                            if class_cell in arms[0].source_cells
                            and class_cell in {
                                source for source, _stage in book.edges_into(abi)
                            }
                        ))
                    )
                    if (
                        len(arms) != 1 or len(matching) != 1
                        or arms[0].identity != class_fact[0]
                        or arms[0].storage != "scalar"
                        or arms[0].dtype != {
                            "builtins.bool": "bool",
                            "builtins.int": "int64",
                            "builtins.float": "float64",
                        }[class_fact[0]]
                        or arms[0].shape != () or arms[0].rank != 0
                        or leaf_cell not in {
                            source for source, _stage in book.edges_into(abi)
                        }
                        or book.page(SOURCE_VALUE_CLASS).cell(
                            matching[0].row, matching[0].column,
                        )[0] != class_fact[0]
                    ):
                        break
                    member_proofs.append((
                        leaf_cell, abi, matching[0], arms[0],
                    ))
            if (
                len(member_proofs) == len(leaves)
                and {proof[3].dtype for proof in member_proofs}
                    in ({"bool"}, {"int64"}, {"float64"})
                and {proof[2] for proof in member_proofs}
                    == set(class_cells)
            ):
                row_dtype = member_proofs[0][3].dtype
                causes = tuple(dict.fromkeys((
                    materializer, arguments[0], identity, operand,
                    aggregate_operands,
                    *(cell for leaf, abi, class_cell, arm in member_proofs
                      for cell in (
                          leaf, abi, class_cell, *arm.source_cells,
                      )),
                )))
                resolved = concord_sequence_row_dtypes(
                    tuple(lexical_scope), {node_id: (row_dtype,)},
                    source="specialized tuple scalar materialization",
                    sources=causes, stage=PLANNER_HIERARCHY,
                )
                receipt = book.latest_ref(
                    SEQUENCE_ROW_DTYPE, (tuple(lexical_scope), node_id),
                )
                if resolved == (row_dtype,) and isinstance(receipt, Ref):
                    return row_dtype, (receipt, *causes)
    classes = require_class(numeric_scope, source_id, book=book)
    if (not isinstance(classes, ClassEvidence)
            or not _class_proves_value(book, classes.subject_cell,
                                       arguments[0])):
        return None, ()
    declaration_fact = BUILTIN_ITERABLE_ELEMENTS.get(classes.class_identity)
    if declaration_fact is None or tuple(declaration_fact) != (
            "builtins.int", "int64"):
        return None, ()
    attrs = graph.G.nodes[node_id].get("attributes") or {}
    if (attrs.get("producer_kind") != "aggregate_materialization"
            or attrs.get("sequence_column_count") != 1
            or tuple(attrs.get("sequence_key_columns") or ())
            or tuple(attrs.get("materialized_source_value_ids") or ())
                != (source_id,)):
        return None, ()
    declaration = book.latest_ref(
        BUILTIN_ITERABLE_ELEMENT, (classes.class_identity,),
    )
    if declaration is None:
        declaration = book.post(
            BUILTIN_ITERABLE_ELEMENT, (classes.class_identity,),
            tuple(declaration_fact), stage=INGESTION,
            provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
        )
    elif book.page(BUILTIN_ITERABLE_ELEMENT).cell(
            declaration.row, declaration.column) != tuple(declaration_fact):
        return None, ()
    causes = tuple(dict.fromkeys((
        materializer, arguments[0], identity, operand,
        classes.subject_cell, *classes.proof_cells, declaration,
    )))
    scope = tuple(lexical_scope)
    resolved = concord_sequence_row_dtypes(
        scope, {node_id: (declaration_fact[1],)},
        source="builtin iterable materialization", sources=causes,
        stage=PLANNER_HIERARCHY,
    )
    receipt = book.latest_ref(SEQUENCE_ROW_DTYPE, (scope, node_id))
    if resolved != (declaration_fact[1],) or not isinstance(receipt, Ref):
        return None, ()
    return resolved[0], (receipt, *causes)


def _callsite_activation_owner(graph: Any) -> str:
    """Exact authored function identity used by callsite activation rows."""

    metadata = graph.G.graph if hasattr(graph, "G") else graph.graph
    authored = tuple(metadata.get("authored_function_identity") or ())
    if authored:
        return repr(authored)
    return str(
        metadata.get("qualified_name")
        or metadata.get("function_name")
        or "<module>"
    )


def _post_deployment_region(graph: Any, subgraph: Any, region_index: int) -> None:
    """The book rows of one carved region (plan 80, A2.4)."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        DEPLOYMENT_REGION, DEPLOYMENT_REGION_MEMBER, DISPATCH_STORE,
        DISPATCH_STORE_PAGE, EXECUTABLE_NODE, MemberRole,
        PLANNER_REGION_CARVE, RegionFact, SOURCE_ACTIVITY_CUT,
    )
    from .identity_concordance import (
        Derived, Mode, Novel, current_identity_book,
    )

    planning_scope = graph.G.graph.get("planning_scope")
    if planning_scope is None:
        return
    book = current_identity_book()
    metadata = subgraph.G.graph
    inputs = tuple(map(int, metadata.get("deployment_inputs", ())))
    outputs = tuple(map(int, metadata.get("deployment_outputs", ())))
    nodes = tuple(map(int, metadata.get("deployment_nodes", ())))
    members = tuple(dict.fromkeys((*inputs, *nodes, *outputs)))

    def member_cell(node_id: int) -> Any:
        # The classifier's verdict for this node under this planning scope;
        # a boundary node the pass never classified is named by its identity.
        cell = book.latest_ref(EXECUTABLE_NODE, (planning_scope, node_id))
        if cell is not None:
            return cell
        try:
            return node_identity_cell(graph, node_id)
        except ValueError:
            return None

    member_cells = {
        node_id: cell for node_id in members
        for cell in (member_cell(node_id),) if cell is not None
    }
    if not member_cells:
        return
    cut_cells = tuple(cell for node in nodes
                      for cell in (book.latest_ref(SOURCE_ACTIVITY_CUT, (planning_scope, node)),)
                      if cell is not None)
    cuts = {book.page(SOURCE_ACTIVITY_CUT).cell(cell.row, cell.column) for cell in cut_cells}
    if len(cuts) > 1:
        raise ValueError('atomic region crosses a concorded process activity boundary')
    region_row = (planning_scope, int(region_index))
    fact = RegionFact(
        str(metadata.get("compartment_schedule_preference") or "asap"),
        len(outputs), len(metadata.get("deployment_store_nodes", ())),
    )
    if book.latest_ref(DEPLOYMENT_REGION, region_row) is not None:
        # The same ordinal carved twice in one planning scope (a re-plan of
        # this graph without a new classifier pass) restates the region.
        book.post(
            DEPLOYMENT_REGION, region_row, fact, stage=PLANNER_REGION_CARVE,
            provenance=Derived((*member_cells.values(), *cut_cells)),
            mode=Mode.CONCORD,
        )
        return
    region_cell = book.post(
        DEPLOYMENT_REGION, region_row, fact, stage=PLANNER_REGION_CARVE,
        provenance=Derived((*member_cells.values(), *cut_cells)), mode=Mode.CONCORD,
    )
    output_member_cells: dict[int, Any] = {}
    for node_id, cell in member_cells.items():
        role = (
            MemberRole.OUTPUT if node_id in outputs
            else MemberRole.INPUT if node_id in inputs
            else MemberRole.NODE
        )
        member_ref = book.post(
            DEPLOYMENT_REGION_MEMBER, (planning_scope, int(region_index), node_id),
            role, stage=PLANNER_REGION_CARVE,
            provenance=Derived((cell, region_cell)), mode=Mode.CONCORD,
        )
        if role is MemberRole.OUTPUT:
            output_member_cells[node_id] = member_ref
    for output_id, store_id in zip(
        outputs, metadata.get("deployment_store_nodes", ()),
    ):
        member_ref = output_member_cells.get(int(output_id))
        if member_ref is None:
            continue
        book.post(
            DISPATCH_STORE_PAGE,
            (planning_scope, int(region_index), int(output_id)), int(store_id),
            stage=PLANNER_REGION_CARVE,
            provenance=Novel(DISPATCH_STORE, (member_ref,)), mode=Mode.CONCORD,
        )


def _post_if_changed(
    page: Any, row: tuple, fact: Any, *, stage: Any, cells: tuple,
) -> Any:
    """One REVISE post on ``page`` unless the row's latest cell already
    states ``fact`` from exactly these source cells.

    The planner's fixed points re-derive the same fact from the same cells
    on every round; ``post`` refuses such a revision (no changed source) and
    plan 80 R5 places the check at the writer, never in a ``try``.  A
    changed fact, or the same fact from a different cell set (a new
    callsite), is a revision with a cause and is posted.  Returns the Ref of
    the row's latest cell (the existing one when nothing was posted).
    """

    from .identity_concordance import Derived, Mode, current_identity_book

    book = current_identity_book()
    latest = book.latest_ref(page, row)
    if latest is not None:
        incumbent = book.pages[page.name].latest(row)
        if incumbent == fact and {
            source.key for source, _stage in book.edges_into(latest)
        } == {cell.key for cell in cells}:
            return latest
    return book.post(
        page, row, fact, stage=stage, provenance=Derived(tuple(cells)),
        mode=Mode.REVISE,
    )


def _argument_identity_cells(graph: Any, node_id: int) -> tuple:
    """The cells that identify one call argument as source data: the node's
    identity cell; for an authored literal its ``source_span`` cell; for a
    folded Constant the ``proven_literal`` cell the fold posted (the cause
    that turned a dynamic argument into a literal); for an aggregate literal
    the cells of its members."""

    from ..common.tensors.topological_reducer import (
        _post_source_span, node_identity_cell,
    )
    from .concordance_declarations import PROVEN_LITERAL
    from .identity_concordance import current_identity_book

    node_id = int(node_id)
    if node_id not in graph.G:
        return ()
    data = graph.G.nodes[node_id]
    cells: list = [node_identity_cell(graph, node_id)]
    expression = data.get("expr_obj")
    if isinstance(expression, ast.Constant):
        span = _post_source_span(expression)
        if span is not None:
            cells.append(span)
    literal = current_identity_book().latest_ref(
        PROVEN_LITERAL,
        (str(graph.G.graph.get("function_name")), int(data.get("value_id", node_id))),
    )
    if literal is not None:
        cells.append(literal)
    if data.get("type") == "Input":
        # A formal passed straight on is source-static when the caller's own
        # formal was specialized (``_source_static_value`` reads the
        # caller's ``planner_specializations``).  That decision is the
        # caller's ``planner_specialization`` row; cite it, so the callee's
        # row changes only with a cause.  Without it, dt_system_over's
        # lowering posted ``_propose_dt_pen``'s ``distribution`` as
        # dynamic, then -- once step_with_dt_control_used's ``distribution``
        # was specialized in the same pass -- as LITERAL from the same two
        # cells, and the book refused the causeless revision
        # (CONTINUATION_dt_compile_stall.md).
        from .concordance_declarations import PLANNER_SPECIALIZATION_PAGE

        scope = graph.G.graph.get("lexical_read_scope")
        binding = (data.get("attributes") or {}).get("binding_name")
        if scope is not None and binding:
            decided = current_identity_book().latest_ref(
                PLANNER_SPECIALIZATION_PAGE, (tuple(scope), str(binding)),
            )
            if decided is not None:
                cells.append(decided)
    if isinstance(expression, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
        for parent, _role in data.get("parents") or ():
            cells.extend(_argument_identity_cells(graph, int(parent)))
    return tuple(dict.fromkeys(cells))


def _formal_identity_cells(callee: Any, parameter: str) -> tuple:
    """The formal's identity, authored default and scalar evidence cells."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import SCALAR_PARAMETER, SOURCE_PARAMETER_DEFAULT
    from .identity_concordance import current_identity_book

    cells: list = []
    book = current_identity_book()
    function_scope = callee.G.graph.get("authored_function_identity")
    if function_scope is not None:
        default = book.latest_ref(
            SOURCE_PARAMETER_DEFAULT, (tuple(function_scope), str(parameter)),
        )
        if default is not None:
            cells.append(default)
    for node_id, data in callee.G.nodes(data=True):
        if data.get("type") != "Input" or str(
            (data.get("attributes") or {}).get("binding_name") or ""
        ) != str(parameter):
            continue
        cell = node_identity_cell(callee, int(node_id))
        cells.append(cell)
        scalar = book.latest_ref(SCALAR_PARAMETER, (cell.row[0], int(node_id)))
        if scalar is not None:
            cells.append(scalar)
    return tuple(dict.fromkeys(cells))


def _post_planner_specialization(
    callee: Any, parameter: str, fact: Any, cells: tuple, *, stage: Any = None,
) -> Any:
    """One ``planner_specialization`` row for ``callee``'s formal under the
    callee graph's own read scope (per copy, design 7.1); None when the
    graph has no scope (nothing to key the row by) or no cell proves it."""

    from .concordance_declarations import (
        PLANNER_SPECIALIZATION, PLANNER_SPECIALIZATION_PAGE,
    )

    scope = callee.G.graph.get("lexical_read_scope")
    if scope is None or not cells:
        return None
    return _post_if_changed(
        PLANNER_SPECIALIZATION_PAGE, (tuple(scope), str(parameter)), fact,
        stage=PLANNER_SPECIALIZATION if stage is None else stage, cells=cells,
    )


def _post_call_binding(
    graph: Any, node_id: int, reference: int, resolution: str,
    *, source_cells: tuple[Any, ...] = (),
) -> Any:
    """One ``call_binding`` row (caller read scope, call node) ->
    ``CallBinding(callee, resolution)`` DERIVED from the call node's identity
    cell and the callee's ``function_address`` cell (plan 80, A2.8).  None
    when the caller graph has no read scope; a callee with no address row
    derives from the call cell alone."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        CALL_BINDING, CallBinding, CallResolution, FUNCTION_ADDRESS,
        PLANNER_CALL_BINDING,
    )
    from .identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    scope = graph.G.graph.get("lexical_read_scope")
    if scope is None or int(node_id) not in graph.G:
        return None
    book = current_identity_book()
    try:
        cells = [node_identity_cell(graph, int(node_id))]
    except ValueError:
        return None
    table = getattr(graph, "function_table", None)
    if table is not None:
        try:
            entry = table.entry(int(reference))
        except (KeyError, TypeError, ValueError):
            entry = None
        if entry is not None:
            from ..transmogrifier.function_table import function_address_identity

            address = book.latest_ref(
                FUNCTION_ADDRESS, (function_address_identity(entry),),
            )
            if address is not None:
                cells.append(address)
    cells.extend(
        cell for cell in source_cells
        if cell is not None and cell not in cells
    )
    row = (tuple(scope), int(node_id))
    fact = CallBinding(int(reference), CallResolution(resolution))
    page = book.pages.get(CALL_BINDING.name)
    if page is not None and page.latest(row) is not None and page.latest(row) != fact:
        # A call re-resolved to another callee (a receiver class proven
        # later): a revision with the new address as its cause.
        return book.post(
            CALL_BINDING, row, fact, stage=PLANNER_CALL_BINDING,
            provenance=Derived(tuple(cells)), mode=Mode.REVISE,
        )
    return book.post(
        CALL_BINDING, row, fact, stage=PLANNER_CALL_BINDING,
        provenance=Derived(tuple(cells)), mode=Mode.CONCORD,
    )


def _post_callsite_activation(
    identity_row: tuple, activation_fact: tuple, binding_cell: Any,
) -> None:
    """The ``source_callsite_activation_concordance`` row DERIVED from the
    call's ``call_binding`` cell; raw (tagged) when there is none."""

    from .concordance_declarations import (
        PLANNER_CALL_BINDING, SOURCE_CALLSITE_ACTIVATION,
    )
    from .identity_concordance import (
        Derived, Mode, current_identity_book,
    )

    book = current_identity_book()
    if binding_cell is None:
        book.page(SOURCE_CALLSITE_ACTIVATION).set(identity_row, 0, activation_fact)
        return
    book.post(
        SOURCE_CALLSITE_ACTIVATION, identity_row, activation_fact,
        stage=PLANNER_CALL_BINDING, provenance=Derived((binding_cell,)),
        mode=Mode.CONCORD,
    )


def _control_specialization_scope(graph: Any) -> tuple:
    """The deciding graph's own read scope: one per callsite copy.

    Program: ``if True: ...`` in ``root`` (scratch iftrue/c1).  Wrong record:
    the structural fold also decides controls on the deployment's synthetic
    wrapper graph, which has no ``lexical_read_scope``, and the key refused
    there.  Rule: a graph with no read scope is keyed by its own numeric scope
    (``_source_numeric_scope``: the authored identity, or the book-minted
    synthetic scope) -- still one key per deciding graph.
    """

    from ..common.tensors.topological_reducer import _source_numeric_scope

    target = graph.G if hasattr(graph, "G") else graph
    scope = (getattr(target, "graph", {}) or {}).get("lexical_read_scope")
    if scope is None:
        return tuple(_source_numeric_scope(target)) if isinstance(
            _source_numeric_scope(target), tuple,
        ) else (_source_numeric_scope(target),)
    return tuple(scope)


def _post_control_specialization(
    graph: Any, control_id: int, record: dict, predicate_id: Any, *,
    predicate_known: bool,
) -> tuple:
    """One ``source_control_specialization_concordance`` row (function,
    retained control): the fold record DERIVED from the test's
    ``proven_literal`` cell (when the fold posted one) and the control node's
    identity cell; ``Unresolved(PREDICATE_NOT_KNOWN)`` reading the control
    cell when the test was not in ``known``.  Returns the cells posted."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        PLANNER_STRUCTURAL_FOLD, PREDICATE_NOT_KNOWN, PROVEN_LITERAL,
        SOURCE_CONTROL_SPECIALIZATION,
    )
    from .identity_concordance import (
        Unresolved, current_identity_book,
    )

    book = current_identity_book()
    function_name = str(graph.G.graph.get("function_name"))
    row = (_control_specialization_scope(graph), int(control_id))
    cells: list = []
    try:
        if int(control_id) in graph.G:
            cells.append(node_identity_cell(graph, int(control_id)))
        elif int(record.get("graph_control_id", -1)) in graph.G:
            cells.append(node_identity_cell(
                graph, int(record["graph_control_id"]),
            ))
    except ValueError:
        pass
    if predicate_id is not None and int(predicate_id) in graph.G:
        literal = book.latest_ref(PROVEN_LITERAL, (
            function_name,
            int(graph.G.nodes[int(predicate_id)].get("value_id", predicate_id)),
        ))
        if literal is not None:
            cells.append(literal)
    fact: Any = (
        record if predicate_known
        else Unresolved(PREDICATE_NOT_KNOWN, read=tuple(cells))
    )
    if cells:
        return (_post_if_changed(
            SOURCE_CONTROL_SPECIALIZATION, row, fact,
            stage=PLANNER_STRUCTURAL_FOLD, cells=tuple(cells),
        ),)
    page = book.pages.get(SOURCE_CONTROL_SPECIALIZATION.name)
    if page is not None and page.latest(row) == fact:
        return ()
    raise ValueError(
        f"{SOURCE_CONTROL_SPECIALIZATION.name}: no source cell for {row!r} -- "
        "the fold read neither a control identity cell nor a proven_literal"
    )


def _post_pruned_return_sites(
    graph: Any, selected_sites: Mapping[Any, Any], control_id: int,
    *, rejected_sites: Any = None,
) -> None:
    """The structural fold proved one top-level arm terminal and kept only
    its return site: every other site's ``return_site_slot`` rows revise to
    ``Unresolved(RETURN_SITE_UNREACHABLE)`` reading the previous slot cell
    and the folded control's identity cell (plan 80, A2.7; plan 70, 4).
    ``rejected_sites`` selects exact source-site Refs when a nonterminal
    structural arm is removed; otherwise ``selected_sites`` retains the
    established span-keyed terminal-return behavior."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        PLANNER_STRUCTURAL_FOLD, RETURN_SITE_SLOT, RETURN_SITE_UNREACHABLE,
    )
    from .identity_concordance import (
        Derived, Mode, Ref, Unresolved, current_identity_book,
    )

    scope = graph.G.graph.get("lexical_read_scope")
    if scope is None:
        return
    book = current_identity_book()
    slots = book.pages.get(RETURN_SITE_SLOT.name)
    if slots is None:
        return
    try:
        control_cell = (
            node_identity_cell(graph, int(control_id))
            if int(control_id) in graph.G else None
        )
    except ValueError:
        control_cell = None
    selected_spans = {
        tuple(site) for site in selected_sites if isinstance(site, tuple)
    }
    exact_rejected_sites = (
        None if rejected_sites is None else frozenset(rejected_sites)
    )
    return_site_spans = graph.G.graph.get("return_site_spans") or {}
    for row in tuple(slots.scope_rows(tuple(scope))):
        fact = slots.latest(row)
        if not isinstance(fact, Ref):
            continue
        site = row[1]
        # The return-site key is the ``source_span`` row of the returned
        # expression (a PAGE_REF); the ledger keys sites by its positions.
        if not isinstance(site, Ref):
            continue
        if exact_rejected_sites is not None:
            # Callsite specialization supplies exact source-site Refs. Keep
            # this arm site-local even if another contextual graph has the
            # same source span.
            if site not in exact_rejected_sites:
                continue
        else:
            # The exact return-site Ref may still point into ingestion while
            # a callsite-specialized graph is folded. Its reducer-authored
            # return_site_spans entry is the source-span receipt for that Ref.
            # Canonical rows can instead point directly at source_span; both
            # paths resolve the same exact site key.
            positions = return_site_spans.get(site)
            if positions is None:
                if site.page.name != "source_span":
                    continue
                site_page = book.pages.get(site.page.name)
                span = None if site_page is None else site_page.latest(site.row)
                if span is None:
                    continue
                positions = tuple(
                    getattr(span, name, None) for name in (
                        "lineno", "col_offset", "end_lineno", "end_col_offset",
                    )
                )
            else:
                positions = tuple(map(int, positions))
            if positions in selected_spans:
                continue
        previous = book.latest_ref(RETURN_SITE_SLOT, row)
        cells = tuple(cell for cell in (previous, control_cell) if cell is not None)
        book.post(
            RETURN_SITE_SLOT, row,
            Unresolved(RETURN_SITE_UNREACHABLE, read=cells),
            stage=PLANNER_STRUCTURAL_FOLD, provenance=Derived(cells),
            mode=Mode.REVISE,
        )


def _fold_literal_source_cells(graph: Any, node_id: int) -> tuple:
    """The cells a structural fold of ``node_id`` evaluated: the node's own
    identity cell, each operand's identity cell, and the
    ``planner_specialization`` cell of an operand Input the planner fed."""

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        PLANNER_SPECIALIZATION_PAGE, PROVEN_LITERAL,
    )
    from .identity_concordance import current_identity_book

    if node_id not in graph.G:
        return ()
    book = current_identity_book()
    scope = graph.G.graph.get("lexical_read_scope")
    cells: list = []

    def specialization_cell(data: Any) -> Any:
        binding = (data.get("attributes") or {}).get("binding_name")
        if data.get("type") != "Input" or binding is None or scope is None:
            return None
        return book.latest_ref(
            PLANNER_SPECIALIZATION_PAGE, (tuple(scope), str(binding)),
        )

    try:
        cells.append(node_identity_cell(graph, node_id))
        # The node itself may be the planner-fed Input (``rollback`` folded
        # to its literal): its own specialization cell is the cause.
        own = specialization_cell(graph.G.nodes[node_id])
        if own is not None:
            cells.append(own)
        for parent, _role in graph.G.nodes[node_id].get("parents") or ():
            if int(parent) not in graph.G:
                continue
            parent_data = graph.G.nodes[int(parent)]
            cells.append(node_identity_cell(graph, int(parent)))
            # A normalized compiler operation can consume a literal which an
            # earlier fold just established (optional-presence ``logical_not``
            # is the repository case).  The parent's canonical value names
            # the identity but not the decision that made it literal.  Carry
            # that exact row into this fold so the derived truth changes only
            # with its concordant cause.
            parent_literal = book.latest_ref(
                PROVEN_LITERAL,
                (
                    str(graph.G.graph.get("function_name")),
                    int(parent_data.get("value_id", parent)),
                ),
            )
            if parent_literal is not None:
                cells.append(parent_literal)
            specialization = specialization_cell(parent_data)
            if specialization is not None:
                cells.append(specialization)
    except ValueError:
        return ()
    return tuple(dict.fromkeys(cells))


def _post_identity_table_mutation(
    graph: Any, *, removed: Iterable[int] = (),
    aliases: Mapping[int, int] | None = None, cause_cells: tuple = (),
    stage: Any = None,
) -> None:
    """Record a post-reduction ``identity_table`` mutation on ``name_binding``
    (plan 80, A2.7; plan 60 R1).

    The reducer materialized the dict from the canonical ``name_binding``
    rows; every planner rewrite of the dict is a REVISE of the rows it
    changes, so the page and the dict stay one record:

    - a version whose value node was REMOVED revises to
      ``Unresolved(BINDING_VERSION_REMOVED)`` reading its previous cell and
      the removed node's ``canonical_value`` cell (the view skips
      ``Unresolved`` rows, which is today's filtered tuple);
    - a version whose value was ALIASED to another node revises to a
      ``BindingFact`` naming the alias source, DERIVED from its previous
      cell, the source node's identity cell and ``cause_cells`` (the
      ``identity_transition`` cells ``_set_operands`` wrote, when declared).

    A return slot (``return_site_slot``) whose value was aliased revises to
    the source's cell the same way.  The dict rewrite itself stays with the
    caller: unmigrated writers (the loop composer's port versions, the fold's
    output-slot rebinding) still write it raw, so the dict is not yet
    materialized from the page alone.
    """

    from ..common.tensors.topological_reducer import node_identity_cell
    from .concordance_declarations import (
        BINDING_VERSION_REMOVED, BindingFact, CANONICAL_VALUE, NAME_BINDING,
        NAME_BINDING_CAPTURE,
        PLANNER_STRUCTURAL_FOLD, RETURN_SITE_SLOT,
    )
    from .identity_concordance import (
        Derived, Mode, Ref, Unresolved, current_identity_book,
    )

    scope = graph.G.graph.get("lexical_read_scope")
    if scope is None:
        return
    scope = tuple(scope)
    removed = {int(node_id) for node_id in removed}
    aliases = {int(old): int(new) for old, new in (aliases or {}).items()}
    if not removed and not aliases:
        return
    stage = PLANNER_STRUCTURAL_FOLD if stage is None else stage
    book = current_identity_book()
    page = book.pages.get(NAME_BINDING.name)
    if page is None:
        return
    source_cells: dict[int, Any] = {}

    def source_cell(node_id: int) -> Any:
        if node_id not in source_cells:
            try:
                source_cells[node_id] = (
                    node_identity_cell(graph, node_id)
                    if node_id in graph.G else
                    book.latest_ref(CANONICAL_VALUE, (scope, node_id))
                )
            except ValueError:
                source_cells[node_id] = None
        return source_cells[node_id]

    def retire_capture(row, cells):
        captures = book.pages.get(NAME_BINDING_CAPTURE.name)
        capture = None if captures is None else captures.latest(row)
        if capture is None or (isinstance(capture, Unresolved)
                               and capture.reason == BINDING_VERSION_REMOVED):
            return
        capture_cells = tuple(dict.fromkeys((
            book.latest_ref(NAME_BINDING_CAPTURE, row),
            book.latest_ref(NAME_BINDING, row), *cells,
        )))
        book.post(NAME_BINDING_CAPTURE, row,
                  Unresolved(BINDING_VERSION_REMOVED, read=capture_cells),
                  stage=stage, provenance=Derived(capture_cells), mode=Mode.REVISE)

    for row in tuple(page.scope_rows(scope)):
        fact = page.latest(row)
        if not isinstance(fact, BindingFact):
            if isinstance(fact, Unresolved) and fact.reason == BINDING_VERSION_REMOVED:
                retire_capture(row, fact.read)
            continue
        value_id = int(fact.value_id)
        previous = book.latest_ref(NAME_BINDING, row)
        if value_id in removed:
            cells = tuple(
                cell for cell in (previous, source_cell(value_id))
                if cell is not None
            )
            book.post(
                NAME_BINDING, row,
                Unresolved(BINDING_VERSION_REMOVED, read=cells),
                stage=stage, provenance=Derived(cells), mode=Mode.REVISE,
            )
            # N4 dt_cap17 and lattice_value0 both lost canonical node310.
            # Retire the capture owned by this removed target in the same
            # transaction; otherwise the audit sees a live equality claim
            # whose two binding versions have explicitly ceased to exist.
            retire_capture(row, cells)
        elif value_id in aliases:
            replacement = aliases[value_id]
            new_fact = BindingFact(
                replacement, fact.authored, fact.span_positions,
                fact.context_sha256,
            )
            cells = tuple(dict.fromkeys(
                cell for cell in (
                    previous, source_cell(replacement), *cause_cells,
                ) if cell is not None
            ))
            book.post(
                NAME_BINDING, row, new_fact, stage=stage,
                provenance=Derived(cells), mode=Mode.REVISE,
            )
    if aliases:
        slots = book.pages.get(RETURN_SITE_SLOT.name)
        for row in tuple(slots.scope_rows(scope)) if slots is not None else ():
            fact = slots.latest(row)
            if not isinstance(fact, Ref) or fact.page is not CANONICAL_VALUE:
                continue
            old_value = fact.row[1]
            if not isinstance(old_value, int) or old_value not in aliases:
                continue
            replacement_cell = source_cell(aliases[old_value])
            if replacement_cell is None:
                continue
            previous = book.latest_ref(RETURN_SITE_SLOT, row)
            cells = tuple(dict.fromkeys(
                cell for cell in (previous, replacement_cell, *cause_cells)
                if cell is not None
            ))
            book.post(
                RETURN_SITE_SLOT, row, replacement_cell, stage=stage,
                provenance=Derived(cells), mode=Mode.REVISE,
            )
        # Program shape: a function whose returned name's value is aliased to
        # another node (a call-result projection aliased to its member).
        # Wrong record: ``semantic_output`` left naming the aliased id while
        # the name binding above (the identity table) now names the
        # replacement.  Rule: the pass that re-mints the output id revises
        # the row at the same moment, DERIVED from the row's previous cell
        # and the replacement node's cell.
        from .concordance_declarations import SEMANTIC_OUTPUT

        outputs = book.pages.get(SEMANTIC_OUTPUT.name)
        for row in tuple(outputs.scope_rows(scope)) if outputs is not None else ():
            fact = outputs.latest(row)
            if fact is None or int(fact[1]) not in aliases:
                continue
            replacement = aliases[int(fact[1])]
            cells = tuple(dict.fromkeys(
                cell for cell in (
                    book.latest_ref(SEMANTIC_OUTPUT, row),
                    source_cell(replacement), *cause_cells,
                ) if cell is not None
            ))
            book.post(
                SEMANTIC_OUTPUT, row, (fact[0], int(replacement)),
                stage=stage, provenance=Derived(cells), mode=Mode.REVISE,
            )


def _post_copy_planner_specializations(
    specialized: Any, specializations: Mapping[str, Any],
    specialization_cells: Mapping[str, tuple],
    specialization_dtypes: Mapping[str, str] | None = None,
) -> None:
    """The rows of one callee COPY: a literal argument of its callsite
    (``SpecializationFact(value, LITERAL)`` from the argument cells the
    caller collected) or the signature default of an omitted argument
    (``DEFAULT``, from the copy's own formal cells); then the dict is the
    page's read view."""

    from .concordance_declarations import (
        SOURCE_PARAMETER_DEFAULT, SpecializationFact, SpecializationSource,
    )
    from .identity_concordance import current_identity_book

    for parameter, value in specializations.items():
        cells = tuple(specialization_cells.get(str(parameter)) or ())
        source = SpecializationSource.LITERAL
        if not cells:
            cells = _formal_identity_cells(specialized, str(parameter))
            source = SpecializationSource.DEFAULT
            # An omitted dtype=None used to be copied from a graph dictionary
            # with only the formal identity as its cause. Read the authored
            # default itself; parameter_defaults is its cached view.
            for cell in cells:
                if cell.page == SOURCE_PARAMETER_DEFAULT:
                    value = current_identity_book().page(cell.page).cell(
                        cell.row, cell.column,
                    ).value
                    break
        # A declared argument's dtype is part of its literal (see
        # ``SpecializationFact.dtype``); a default has no callsite
        # declaration, so it carries none.
        dtype = (
            dict(specialization_dtypes or {}).get(str(parameter))
            if source is SpecializationSource.LITERAL else None
        )
        _post_planner_specialization(
            specialized, str(parameter),
            SpecializationFact(value, source, dtype), cells,
        )
    _materialize_planner_specializations(specialized)


def _materialize_planner_specializations(graph: Any) -> None:
    """Rebuild ``G.graph["planner_specializations"]`` as the read view of
    the graph's ``planner_specialization`` rows (latest fact per formal,
    ``Unresolved`` skipped).  A key only an unmigrated writer set survives:
    the page's facts win where both speak."""

    from .concordance_declarations import (
        PLANNER_SPECIALIZATION_PAGE, SpecializationFact,
    )
    from .identity_concordance import current_identity_book

    scope = graph.G.graph.get("lexical_read_scope")
    if scope is None:
        return
    page = current_identity_book().pages.get(PLANNER_SPECIALIZATION_PAGE.name)
    if page is None:
        return
    view = dict(graph.G.graph.get("planner_specializations") or {})
    for row in page.scope_rows(tuple(scope)):
        fact = page.latest(row)
        if isinstance(fact, SpecializationFact):
            view[str(row[1])] = fact.value
    graph.G.graph["planner_specializations"] = view


def carry_function_shell_specializations(source: Any, shell: Any) -> None:
    """A function's own shell restates its function-table graph's
    ``planner_specialization`` facts as rows of its own scope.

    Program: GLSL ``atomicAdd(uwords[0], 1u)`` at expansion depth 0.  Main
    passes ``__glsl_literal_0: 'int32' = 0`` and ``__glsl_literal_1:
    'uint32' = 1``; ``_propagate_callsite_planner_specializations`` posted
    ``index = 0 (int32)`` and ``value = 1 (uint32)`` under the table graph's
    scope.  ``extract_clean_process_subgraph`` cut the function shell with a
    fresh read-scope fork and a copy of the graph's
    ``planner_specializations`` dict, but this page does not read through a
    fork (``READ_THROUGH_EXCLUDED_PAGES``: a copy states its own).  Wrong
    record: the shell's dict folded both formals while its page held no row,
    so the declared widths were lost and the literals materialized int64
    ("exact integer domain='uint32'").  Rule: the shell IS that function's
    body, not a callsite variant, so each latest fact of the source scope is
    posted under the shell's scope, DERIVED from the source cell, and the
    dict is rebuilt as the page's view.
    """

    from .concordance_declarations import PLANNER_SPECIALIZATION_PAGE
    from .identity_concordance import current_identity_book

    origin = source.G.graph.get("lexical_read_scope")
    scope = shell.G.graph.get("lexical_read_scope")
    if origin is None or scope is None or tuple(origin) == tuple(scope):
        return
    book = current_identity_book()
    page = book.pages.get(PLANNER_SPECIALIZATION_PAGE.name)
    if page is None:
        return
    for row in page.scope_rows(tuple(origin)):
        fact = page.latest(row)
        cell = book.latest_ref(PLANNER_SPECIALIZATION_PAGE, row)
        if fact is None or cell is None:
            continue
        _post_planner_specialization(shell, str(row[1]), fact, (cell,))
    _materialize_planner_specializations(shell)


def planner_specialization_dtypes(metadata: Mapping[str, Any]) -> dict[str, str]:
    """The declared dtype of each formal of this copy that a DECLARED
    literal argument specialized (``SpecializationFact.dtype``), read from
    the copy's ``planner_specialization`` rows.  A formal whose latest fact
    declares no dtype has no entry."""

    from .concordance_declarations import (
        PLANNER_SPECIALIZATION_PAGE, SpecializationFact,
    )
    from .identity_concordance import current_identity_book

    scope = metadata.get("lexical_read_scope")
    page = current_identity_book().pages.get(PLANNER_SPECIALIZATION_PAGE.name)
    if scope is None or page is None:
        return {}
    dtypes: dict[str, str] = {}
    for row in page.scope_rows(tuple(scope)):
        fact = page.latest(row)
        if isinstance(fact, SpecializationFact) and fact.dtype is not None:
            dtypes[str(row[1])] = str(fact.dtype)
    return dtypes


def declared_specialization_dtype(graph: Any, node_id: int) -> str | None:
    """The dtype a DECLARED literal argument gave ``node_id``.

    A planner-fed Input reads its own ``planner_specialization`` row.  The
    structural fold turns that Input into a constant in place, so the
    constant is still the value the formal's first ``name_binding``
    version names in this copy's scope; it reads that formal's row, when
    the fact is the same literal.  (``proven_literal`` is keyed by function
    name, shared by every copy, so its causes do not name this copy's
    specialization.)"""

    from .concordance_declarations import (
        NAME_BINDING, PLANNER_SPECIALIZATION_PAGE, BindingFact,
        SpecializationFact,
    )
    from .identity_concordance import current_identity_book

    node_id = int(node_id)
    if node_id not in graph.G:
        return None
    book = current_identity_book()
    data = graph.G.nodes[node_id]
    scope = graph.G.graph.get("lexical_read_scope")
    binding = (data.get("attributes") or {}).get("binding_name")
    if str(data.get("type") or "").casefold() == "input":
        if scope is None or binding is None:
            return None
        page = book.pages.get(PLANNER_SPECIALIZATION_PAGE.name)
        fact = (
            page.latest((tuple(scope), str(binding)))
            if page is not None
            and book.latest_ref(
                PLANNER_SPECIALIZATION_PAGE, (tuple(scope), str(binding)),
            ) is not None
            else None
        )
        return (
            str(fact.dtype)
            if isinstance(fact, SpecializationFact) and fact.dtype is not None
            else None
        )
    attributes = data.get("attributes") or {}
    if scope is None or not attributes.get("structural_specialization"):
        return None
    literal = attributes.get("value")
    page = book.pages.get(PLANNER_SPECIALIZATION_PAGE.name)
    if page is None:
        return None
    value_ids = {node_id, int(data.get("value_id", node_id))}
    dtypes = set()
    for row in page.scope_rows(tuple(scope)):
        fact = page.latest(row)
        if not (
            isinstance(fact, SpecializationFact)
            and fact.dtype is not None
            and type(fact.value) is type(literal)
            and fact.value == literal
        ):
            continue
        binding_row = (row[0], row[1], 0)
        if book.latest_ref(NAME_BINDING, binding_row) is None:
            continue
        binding = book.page(NAME_BINDING).latest(binding_row)
        if isinstance(binding, BindingFact) and int(binding.value_id) in value_ids:
            dtypes.add(str(fact.dtype))
    return next(iter(dtypes)) if len(dtypes) == 1 else None


def _callsite_descriptor_receipt(descriptor: Any) -> Any:
    """Stable concordance spelling for one structured return descriptor."""

    if isinstance(descriptor, Mapping):
        shape = tuple(descriptor.get("shape") or ())
        # Repository compressor lowering reached ``_require_tensor`` with
        # two exact descriptors that shared shape/dtype but differed in the
        # rank/metadata contract.  Recording only (shape, dtype) made the
        # second graph write look identical to the first receipt while its
        # node metadata really changed, so the concordance correctly refused
        # a REVISE with no changed recorded source.  The receipt is the whole
        # descriptor state consumed by planning, including dynamic rank and
        # declared boundary identity; no type fact may change off-book.
        return (
            shape,
            str(descriptor.get("dtype") or "unknown"),
            int(descriptor.get("rank", len(shape)) or 0),
            (
                str(descriptor["metadata_state"])
                if descriptor.get("metadata_state") is not None else None
            ),
            (
                tuple(descriptor["sequence_row_shape"])
                if descriptor.get("sequence_row_shape") is not None else None
            ),
            descriptor.get("device"),
            (
                str(descriptor["python_type"])
                if descriptor.get("python_type") else None
            ),
        )
    if isinstance(descriptor, tuple):
        return tuple(_callsite_descriptor_receipt(item) for item in descriptor)
    return None


def _post_callsite_return_member(
    caller: Any, call_id: int, index: int, member_id: int, descriptor: Any,
    cells: tuple, *, stage: Any,
) -> Any:
    """Post one aggregate-call member's descriptor on ``callsite_return_member``.

    The row is keyed by the caller COPY's ``lexical_read_scope`` (copies of
    one function never share it), the call, the slot and the member value.
    Both writers of a member's shape post here -- the return publication
    from the callee return value's cells, the structural fold from the
    member's own shape cells -- so a disagreement between them is a REVISE
    with no changed source, which the book refuses, instead of an endless
    fixed point (scalar_loss_join: bw_mul members flipping () <-> (2, 3)).
    """

    from .concordance_declarations import CALLSITE_RETURN_MEMBER
    from .identity_concordance import current_identity_book

    scope = caller.G.graph.get("lexical_read_scope")
    scope = (
        tuple(scope) if scope is not None
        else ("function", str(caller.G.graph.get("function_name") or ""))
    )
    row = (scope, int(call_id), int(index), int(member_id))
    fact = _callsite_descriptor_receipt(descriptor)
    cells = tuple(cell for cell in cells if cell is not None)
    if cells:
        return _post_if_changed(
            CALLSITE_RETURN_MEMBER, row, fact, stage=stage, cells=cells,
        )
    book = current_identity_book()
    latest = book.latest_ref(CALLSITE_RETURN_MEMBER, row)
    if latest is not None and book.pages[
        CALLSITE_RETURN_MEMBER.name
    ].latest(row) == fact:
        return latest
    raise ValueError(
        f"{CALLSITE_RETURN_MEMBER.name}: no source cell for {row!r} -- the "
        "member's shape was read from no cell"
    )
