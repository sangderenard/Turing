"""Convert source evaluation and control ownership at the ingestion boundary.

This module is the AST writer. Its products contain only exact source cells,
typed activity points and graph edges. Readers live in control_activity.py.
"""
import ast

from .concordance_declarations import (
    SOURCE_ACTIVITY_NODE, SOURCE_ACTIVITY_EDGE, SOURCE_ACTIVITY_BINDING,
    SOURCE_ACTIVITY_CALL, SOURCE_ACTIVITY_CHILD, REDUCTION, SOURCE_ACTIVITY_ARM_RELATION,
    INGESTION_VALUE, NATIVE_EXCEPTION_CONTROL_GAP, READ_SCOPE_FORK, SOURCE_SPAN,
    SOURCE_TERMINAL_RETURN,
)
from .identity_concordance import Derived, Mode, current_identity_book


class UnadmittedSourceControlTopology(ValueError):
    """Source control reached reduction without an admitted graph contract."""

    def __init__(self, kind, gap):
        self.kind = str(kind)
        self.gap = gap
        super().__init__(
            f"source {self.kind} reached reduction without admitted control topology: {gap}"
        )


def _registered_source_spans(book, identity):
    """Read the exact spans behind a registration and its scope copies."""

    pending, seen, spans = [identity], set(), set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for origin, stage in book.edges_into(current):
            if origin.page == SOURCE_SPAN:
                spans.add(origin)
            elif origin.page == INGESTION_VALUE and stage == READ_SCOPE_FORK:
                pending.append(origin)
    return spans


def ingest_control_activity(graph, definition, scope):
    from ..common.tensors.topological_reducer import node_identity_cell
    from ..transmogrifier.graph.graph_express2 import live_source_copy, post_source_span
    book = current_identity_book()
    live_syntax = set(ast.walk(definition))
    registered_occurrences = {}
    registered_bindings = []
    nodes = () if graph is None else graph.G.nodes(data=True)
    for node_id, data in nodes:
        syntax = data.get('expr_obj')
        if not isinstance(syntax, ast.AST):
            continue
        live = live_source_copy(syntax, live_syntax.__contains__)
        if live is None:
            continue
        identity = node_identity_cell(graph, int(node_id), book=book)
        spans = _registered_source_spans(book, identity)
        if len(spans) != 1:
            continue
        occurrence, = spans
        if registered_occurrences.setdefault(live, occurrence) != occurrence:
            raise ValueError('source activity has conflicting registered occurrences')
        registered_bindings.append((identity, occurrence))

    def source(node):
        # The registration's span is exact even if another tree used the
        # same AST path in the meantime. A recorded copy carries that
        # identity to the live syntax, including when the path changes.
        cell = registered_occurrences.get(node)
        if cell is None:
            cell = post_source_span(None, node)
        if cell is None:
            raise ValueError('source control activity has no ingested occurrence')
        return cell

    def point(node, phase, owners):
        occurrence = source(node)
        return book.post(SOURCE_ACTIVITY_NODE, (scope, occurrence, phase),
                         (type(node).__name__, tuple(owners)), stage=REDUCTION,
                         provenance=Derived((occurrence,)), mode=Mode.CONCORD)

    def edge(before, after, relation='flow', proofs=()):
        return book.post(SOURCE_ACTIVITY_EDGE, (scope, before, after, relation), True,
                         stage=REDUCTION, provenance=Derived((before, after, *proofs)), mode=Mode.CONCORD)

    def sequence(nodes, before, after, owners, relation='flow'):
        tail = before
        reaches_successor = True
        for node in nodes:
            first, last = visit(node, owners)
            if not reaches_successor:
                continue
            edge(tail, first, relation)
            relation = 'flow'
            # Program: `if book is None: return 0; with book.borrowed(...)`.
            # The Return value reaches Return.exit, but that exit cannot flow
            # through If.exit into the following With. Converted resource
            # Try/With scopes keep their existing cleanup route; their owner
            # cells identify them exactly, so this narrow rule leaves them.
            protected = any(
                book.page(SOURCE_SPAN).cell(owner.row, owner.column).kind
                in {'Try', 'TryStar', 'With', 'AsyncWith'}
                for owner, _arm in owners
            )
            if isinstance(node, ast.Return) and not protected:
                occurrence = source(node)
                book.post(
                    SOURCE_TERMINAL_RETURN, (scope, occurrence),
                    (first, last, tuple(owners)), stage=REDUCTION,
                    provenance=Derived((occurrence, first, last,
                                        *(owner for owner, _arm in owners))),
                    mode=Mode.CONCORD,
                )
                reaches_successor = False
            else:
                tail = last
        if reaches_successor:
            edge(tail, after, relation)

    def comprehension_clause(clause, owners, continuation):
        """Describe one comprehension clause and its nested iteration work.

        In `canonical_codes_from_lengths`, the ListComp's `width in
        range(...)` clause is a process loop.  Its source activity previously
        had only generic enter/exit points, so the loop planner could not
        place the clause at `select`.  The iterator is evaluated before that
        point; target, filters and the nested clause or element are body-owned.
        """

        enter, leave = point(clause, 'enter', owners), point(clause, 'exit', owners)
        occurrence = source(clause)
        first, last = visit(clause.iter, (*owners, (occurrence, 'iter')))
        select = point(clause, 'select', owners)
        edge(enter, first); edge(last, select)
        body_owners = (*owners, (occurrence, 'body'))
        body_enter = point(clause, 'body_enter', body_owners)
        body_exit = point(clause, 'body_exit', body_owners)
        edge(select, body_enter, 'body')
        target_first, target_last = visit(clause.target, body_owners)
        edge(body_enter, target_first)
        tail = target_last
        for index, condition in enumerate(clause.ifs):
            test_first, test_last = visit(condition, body_owners)
            guard = point(clause, f'filter_{index}_select', body_owners)
            edge(tail, test_first)
            edge(test_last, guard)
            # A false filter skips this item and asks this exact clause for
            # its next item. It never enters the nested clause or element.
            edge(guard, select, 'repeat')
            tail = guard
        nested_first, nested_last = continuation(body_owners)
        edge(tail, nested_first, 'body' if clause.ifs else 'flow')
        edge(nested_last, body_exit)
        edge(body_exit, select, 'repeat')
        edge(select, leave, 'exhausted')
        edge(body_exit, leave, 'iteration_extent')
        return enter, leave

    def visit(node, owners=(), root=False):
        enter, leave = point(node, 'enter', owners), point(node, 'exit', owners)
        occurrence = source(node)
        if isinstance(node, ast.Call):
            book.post(SOURCE_ACTIVITY_CALL, (scope, occurrence),
                      (len(node.args), tuple(keyword.arg for keyword in node.keywords)), stage=REDUCTION,
                      provenance=Derived((enter, leave)), mode=Mode.CONCORD)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if any(clause.is_async for clause in node.generators):
                raise UnadmittedSourceControlTopology(
                    type(node).__name__, 'async_comprehension_activity',
                )

            def nested(index, nested_owners):
                if index < len(node.generators):
                    return comprehension_clause(
                        node.generators[index], nested_owners,
                        lambda body_owners: nested(index + 1, body_owners),
                    )
                if isinstance(node, ast.DictComp):
                    key_first, key_last = visit(node.key, nested_owners)
                    value_first, value_last = visit(node.value, nested_owners)
                    edge(key_last, value_first)
                    return key_first, value_last
                return visit(node.elt, nested_owners)

            if not node.generators:
                raise UnadmittedSourceControlTopology(
                    type(node).__name__, 'missing_comprehension_clause',
                )
            first, last = nested(0, owners)
            edge(enter, first); edge(last, leave)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            tail = enter
            for index, member in enumerate(node.elts):
                first, last = visit(member, owners)
                book.post(SOURCE_ACTIVITY_CHILD, (scope, enter, index), (first, last), stage=REDUCTION,
                          provenance=Derived((enter, first, last)), mode=Mode.CONCORD)
                edge(tail, first); tail = last
            edge(tail, leave)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if root:
                body = (node.body,) if isinstance(node, ast.Lambda) else node.body
                arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                             *((node.args.vararg,) if node.args.vararg is not None else ()),
                             *((node.args.kwarg,) if node.args.kwarg is not None else ()))
                sequence((*arguments, *body), enter, leave, owners)
            else:
                # Defining a function evaluates defaults/decorators, not its
                # worker body. That body gets its own function control graph.
                children = (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None),
                            *getattr(node, 'decorator_list', ()))
                sequence(children, enter, leave, owners)
        elif isinstance(node, (ast.If, ast.IfExp)):
            first, last = visit(node.test, owners)
            select = point(node, 'select', owners)
            edge(enter, first); edge(last, select)
            for arm in ('body', 'orelse'):
                children = getattr(node, arm)
                if isinstance(node, ast.IfExp):
                    children = (children,)
                sequence(children, select, leave, (*owners, (occurrence, arm)), arm)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            header = node.test if isinstance(node, ast.While) else node.iter
            header_arm = 'test' if isinstance(node, ast.While) else 'iter'
            first, last = visit(header, (*owners, (occurrence, header_arm)))
            select = point(node, 'select', owners)
            edge(enter, first); edge(last, select)
            body_enter = point(node, 'body_enter', (*owners, (occurrence, 'body')))
            body_exit = point(node, 'body_exit', (*owners, (occurrence, 'body')))
            edge(select, body_enter, 'body')
            children = tuple(node.body)
            if not isinstance(node, ast.While):
                children = (node.target, *children)
            sequence(children, body_enter, body_exit, (*owners, (occurrence, 'body')))
            # A loop's recurrence is explicit, not flattened into an authored
            # order between different workers or iterations. Scheduling the
            # static region excludes this declared backedge only.
            edge(body_exit, first if isinstance(node, ast.While) else select, 'repeat')
            sequence(node.orelse, select, leave, (*owners, (occurrence, 'orelse')), 'exhausted')
            edge(body_exit, leave, 'iteration_extent')
        elif isinstance(node, ast.BoolOp):
            tail = enter
            arm = 'body' if isinstance(node.op, ast.And) else 'orelse'
            for index, value in enumerate(node.values):
                first, last = visit(value, owners if index == 0 else (*owners, (occurrence, arm)))
                edge(tail, first, 'flow' if index == 0 else arm)
                edge(last, leave, 'short_circuit' if index + 1 < len(node.values) else 'flow')
                tail = last
        elif isinstance(node, ast.Try) and getattr(node, '_turing_resource_contract', None) is not None:
            if node.handlers or node.orelse:
                raise ValueError('resource control conversion cannot supply exception handlers')
            body_enter = point(node, 'body_enter', (*owners, (occurrence, 'body')))
            body_exit = point(node, 'body_exit', (*owners, (occurrence, 'body')))
            cleanup_enter = point(node, 'cleanup_enter', (*owners, (occurrence, 'finalbody')))
            edge(enter, body_enter, 'resource_entry')
            sequence(node.body, body_enter, body_exit, (*owners, (occurrence, 'body')))
            arm_relation = book.post(SOURCE_ACTIVITY_ARM_RELATION,
                (scope, occurrence, 'body', 'finalbody'), 'resource_cleanup', stage=REDUCTION,
                provenance=Derived((node._turing_resource_contract, body_exit, cleanup_enter)), mode=Mode.CONCORD)
            edge(body_exit, cleanup_enter, 'resource_cleanup', (arm_relation,))
            sequence(node.finalbody, cleanup_enter, leave, (*owners, (occurrence, 'finalbody')))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            # This pass records source activity only.  Resource admission is
            # decided after expression reduction has written each context
            # call's exact callable and input identities to the concordance.
            contexts = tuple(
                child
                for item in node.items
                for child in (
                    item.context_expr,
                    *((item.optional_vars,) if item.optional_vars is not None else ()),
                )
            )
            body_enter = point(node, 'body_enter', (*owners, (occurrence, 'body')))
            sequence(contexts, enter, body_enter, owners)
            sequence(node.body, body_enter, leave, (*owners, (occurrence, 'body')))
        elif isinstance(node, (ast.Try, ast.TryStar, ast.Raise)):
            requirements = ('exceptional_successor', 'handler', 'cleanup')
            gap = book.post(
                NATIVE_EXCEPTION_CONTROL_GAP, (source(node),),
                (type(node).__name__, requirements), stage=REDUCTION,
                provenance=Derived((enter, leave)), mode=Mode.CONCORD,
            )
            raise UnadmittedSourceControlTopology(type(node).__name__, gap)
        else:
            if isinstance(node, ast.Call):
                children = (node.func, *node.args, *(keyword.value for keyword in node.keywords))
            elif isinstance(node, ast.Assign):
                children = (node.value, *node.targets)
            elif isinstance(node, ast.AnnAssign):
                children = (*(() if node.value is None else (node.value,)), node.target)
            elif isinstance(node, ast.Dict):
                children = tuple(child for key, value in zip(node.keys, node.values)
                                 for child in (key, value) if child is not None)
            else:
                children = tuple(child for child in ast.iter_child_nodes(node)
                                 if isinstance(child, (ast.expr, ast.stmt, ast.comprehension)))
            sequence(children, enter, leave, owners)
        return enter, leave

    visit(definition, root=True)
    for identity, occurrence in registered_bindings:
        bind_activity(identity, scope, occurrence)
    # Join existing node registrations through their exact source-span
    # provenance. Some registered operators already carry lowered payloads,
    # so expr_obj is not an authoritative ingestion reader even here.
    for row in tuple(book.page(INGESTION_VALUE).rows()):
        identity = book.latest_ref(INGESTION_VALUE, row)
        occurrences = tuple(cell for cell, _stage in book.edges_into(identity)
                            if cell.page == SOURCE_SPAN)
        if len(occurrences) == 1:
            bind_activity(identity, scope, occurrences[0])


def ingest_graph_activity(graph, scope, *, stage):
    """The activity graph of a ProcessGraph body that has no source text.

    ``ingest_control_activity`` reads evaluation order from the AST.  A graph
    built without source (a SymPy law, a spliced graph reverse, a training
    graph) states it in its own operand edges: a value is evaluated after
    every operand it reads.  Each node is its own occurrence -- its identity
    cell -- with an ``enter`` and an ``exit`` point (kind: its operation,
    owners: none, since such a body has no authored control), one ``flow``
    edge from enter to exit, and one ``flow`` edge from each operand's exit to
    the consumer's enter.  Each node then binds its two points, exactly as
    ``bind_activity`` binds an AST occurrence.  Every row derives from the
    cells it joins.
    """

    import networkx as nx

    from ..common.tensors.topological_reducer import node_identity_cell

    book = current_identity_book()
    scope = tuple(scope)
    if not nx.is_directed_acyclic_graph(graph.G):
        raise UnadmittedSourceControlTopology(
            'ProcessGraph', 'graph_native_activity_recurrence',
        )
    identities, points = {}, {}
    for node in nx.topological_sort(graph.G):
        node = int(node)
        data = graph.G.nodes[node]
        identity = node_identity_cell(graph, node)
        kind = str(data.get('type') or data.get('op') or '')
        enter, leave = (
            book.post(SOURCE_ACTIVITY_NODE, (scope, identity, phase), (kind, ()),
                      stage=stage, provenance=Derived((identity,)), mode=Mode.CONCORD)
            for phase in ('enter', 'exit')
        )
        identities[node], points[node] = identity, (enter, leave)
        book.post(SOURCE_ACTIVITY_EDGE, (scope, enter, leave, 'flow'), True,
                  stage=stage, provenance=Derived((enter, leave)), mode=Mode.CONCORD)
        for parent, _role in data.get('parents') or ():
            before = points[int(parent)][1]
            book.post(SOURCE_ACTIVITY_EDGE, (scope, before, enter, 'flow'), True,
                      stage=stage, provenance=Derived((before, enter)), mode=Mode.CONCORD)
    for node, identity in identities.items():
        enter, leave = points[node]
        book.post(SOURCE_ACTIVITY_BINDING, (scope, identity), (enter, leave),
                  stage=stage, provenance=Derived((identity, enter, leave)), mode=Mode.CONCORD)
    return scope


def bind_activity(identity, scope, occurrence):
    book = current_identity_book()
    enter = book.latest_ref(SOURCE_ACTIVITY_NODE, (scope, occurrence, 'enter'))
    leave = book.latest_ref(SOURCE_ACTIVITY_NODE, (scope, occurrence, 'exit'))
    if enter is None or leave is None:
        return None
    return book.post(SOURCE_ACTIVITY_BINDING, (scope, identity), (enter, leave),
                     stage=REDUCTION, provenance=Derived((identity, enter, leave)), mode=Mode.CONCORD)
