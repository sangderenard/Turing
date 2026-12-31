"""Control-activity graph readers. No source AST is retained or interpreted."""
import hashlib

from .concordance_declarations import (
    SOURCE_ACTIVITY_NODE, SOURCE_ACTIVITY_EDGE, SOURCE_ACTIVITY_BINDING,
    SOURCE_ACTIVITY_POLICY, SOURCE_ACTIVITY_SCHEDULE,
    SOURCE_ACTIVITY_CHILD, SOURCE_ACTIVITY_CALL, SOURCE_ACTIVITY_SCOPE,
    CANONICAL_VALUE, INGESTION_VALUE, CONTROL_PROGRAM_BUILD,
)
from .identity_concordance import Derived, Mode, current_identity_book


def activity_scope(graph, *, book=None):
    book = current_identity_book() if book is None else book
    target = getattr(graph, 'G', graph)
    read_scope = target.graph.get('lexical_read_scope')
    if read_scope is None:
        raise ValueError('process graph has no declared control read scope')
    cell = book.latest_ref(SOURCE_ACTIVITY_SCOPE, (read_scope,))
    if cell is None:
        raise ValueError('process read scope has no concorded source activity graph')
    return book.page(SOURCE_ACTIVITY_SCOPE).cell(cell.row, cell.column)


def binding(graph, node, *, book=None, scope=None):
    """Read exact activity ownership; ingestion may supply its declared scope.

    Before function-graph folding publishes a lexical read scope, the ingestion
    writer already holds the scope passed to ingest_control_activity. This is
    that same key, not a name/operand-based reconstruction of ownership.
    """
    from ..common.tensors.topological_reducer import node_identity_cell
    book = current_identity_book() if book is None else book
    scope = activity_scope(graph, book=book) if scope is None else scope
    return _binding_from_identity(
        node_identity_cell(graph, int(node), book=book), scope, book,
        node=int(node),
    )


def normal_exit_dominators(scope, *, book=None):
    """Read the source points guaranteed to precede any normal function exit."""
    import networkx as nx
    from .concordance_declarations import (
        REDUCTION, SOURCE_NORMAL_EXIT_DOMINATORS, SOURCE_TERMINAL_RETURN,
    )

    book = current_identity_book() if book is None else book
    row = (scope,)
    prior = book.latest_ref(SOURCE_NORMAL_EXIT_DOMINATORS, row)
    if prior is not None:
        return book.page(SOURCE_NORMAL_EXIT_DOMINATORS).cell(prior.row, prior.column), prior

    nodes = book.page(SOURCE_ACTIVITY_NODE)
    edges = book.page(SOURCE_ACTIVITY_EDGE)
    graph = nx.DiGraph()
    graph.add_nodes_from(book.latest_ref(SOURCE_ACTIVITY_NODE, key) for key in nodes.scope_rows(scope))
    sources = tuple(book.latest_ref(SOURCE_ACTIVITY_EDGE, key) for key in edges.scope_rows(scope))
    graph.add_edges_from((edge.row[1], edge.row[2]) for edge in sources)
    entries = [
        point for point, count in graph.in_degree() if count == 0 and point.row[-1] == "enter"
        and nodes.cell(point.row, point.column)[0] in {"FunctionDef", "AsyncFunctionDef", "Lambda"}
    ]
    if len(entries) != 1 or any(edge.row[3] == "unadmitted" for edge in sources):
        return (), None
    entry, = entries
    epilogue = book.latest_ref(SOURCE_ACTIVITY_NODE, (*entry.row[:2], "exit"))
    terminal = book.page(SOURCE_TERMINAL_RETURN)
    returns = tuple(book.latest_ref(SOURCE_TERMINAL_RETURN, key) for key in terminal.scope_rows(scope))
    immediate = nx.immediate_dominators(graph, entry)
    exits = {
        epilogue, *(terminal.cell(item.row, item.column)[1] for item in returns),
    } & immediate.keys()
    if not exits:
        return (), None

    def ancestors(point):
        result = {point}
        while point != entry:
            point = immediate[point]
            result.add(point)
        return result

    guaranteed = tuple(sorted(set.intersection(*(ancestors(point) for point in exits)), key=repr))
    receipt = book.post(
        SOURCE_NORMAL_EXIT_DOMINATORS, row, guaranteed, stage=REDUCTION,
        provenance=Derived(tuple(filter(None, (entry, epilogue, *returns, *sources)))),
        mode=Mode.CONCORD,
    )
    return guaranteed, receipt


def _binding_from_identity(identity, scope, book, *, node):
    """Follow the incumbent canonical-to-ingestion activity binding."""
    pending, seen, found = [identity], set(), set()
    while pending:
        identity = pending.pop()
        if identity in seen:
            continue
        seen.add(identity)
        cell = book.latest_ref(SOURCE_ACTIVITY_BINDING, (scope, identity))
        if cell is not None:
            found.add(cell)
        elif identity.page == CANONICAL_VALUE:
            pending.extend(source for source, _stage in book.edges_into(identity)
                           if source.page in {CANONICAL_VALUE, INGESTION_VALUE})
    if not found:
        return None, None
    contracts = {book.page(SOURCE_ACTIVITY_BINDING).cell(cell.row, cell.column) for cell in found}
    if len(contracts) != 1:
        raise ValueError(
            "process node has ambiguous control-activity ownership: "
            f"node={int(node)} scope={scope!r} bindings="
            f"{tuple(sorted(map(repr, found)))!r}"
        )
    cell = next(iter(found))
    return next(iter(contracts)), cell


def normal_call_activity_corridor(book, scope, start, end):
    """Return a closed, unique normal source flow from Call exit to entry."""
    node_page = book.page(SOURCE_ACTIVITY_NODE)
    edge_page = book.page(SOURCE_ACTIVITY_EDGE)
    if (start is None or end is None or start == end
            or start.page != SOURCE_ACTIVITY_NODE
            or end.page != SOURCE_ACTIVITY_NODE
            or start.row[0] != scope or end.row[0] != scope):
        return None
    if (node_page.cell(start.row, start.column)[0], start.row[2]) != ('Call', 'exit'):
        return None
    if (node_page.cell(end.row, end.column)[0], end.row[2]) != ('Call', 'enter'):
        return None
    outgoing = {}
    incoming = {}
    for row in edge_page.scope_rows(scope):
        before, after = row[1], row[2]
        edge = book.latest_ref(SOURCE_ACTIVITY_EDGE, row)
        outgoing.setdefault(before, []).append((after, row[3], edge))
        incoming.setdefault(after, []).append(edge)
    nodes, edges, seen = [start], [], {start}
    current = start
    while current != end:
        options = outgoing.get(current, ())
        if len(options) != 1:
            return None
        following, relation, edge = options[0]
        if relation != 'flow' or following in seen:
            return None
        if following.page != SOURCE_ACTIVITY_NODE or following.row[0] != scope:
            return None
        if following != end:
            kind, owners = node_page.cell(following.row, following.column)
            if (kind, following.row[2]) not in {('Expr', 'exit'), ('Return', 'enter')} or owners:
                return None
            if len(incoming.get(following, ())) != 1:
                return None
        nodes.append(following)
        edges.append(edge)
        seen.add(following)
        current = following
    if len(incoming.get(end, ())) != 1:
        return None
    return tuple(nodes), tuple(edges)


def normal_mapping_get_prefix(book, scope, start, end):
    """Certify the narrow pure function-entry prefix before a mapping get."""
    node_page = book.page(SOURCE_ACTIVITY_NODE)
    edge_page = book.page(SOURCE_ACTIVITY_EDGE)
    if (start is None or end is None or start == end
            or start.page != SOURCE_ACTIVITY_NODE or end.page != SOURCE_ACTIVITY_NODE
            or start.row[0] != scope or end.row[0] != scope
            or (node_page.cell(start.row, start.column)[0], start.row[2])
            != ('FunctionDef', 'enter')
            or (node_page.cell(end.row, end.column)[0], end.row[2])
            != ('Call', 'enter')):
        return None
    outgoing, incoming = {}, {}
    for row in edge_page.scope_rows(scope):
        edge = book.latest_ref(SOURCE_ACTIVITY_EDGE, row)
        outgoing.setdefault(row[1], []).append((row[2], row[3], edge))
        incoming.setdefault(row[2], []).append(edge)
    allowed = {
        ('arg', 'enter'), ('arg', 'exit'),
        ('Name', 'enter'), ('Name', 'exit'),
        ('Assign', 'enter'),
    }
    nodes, edges, seen, current = [start], [], {start}, start
    while current != end:
        options = outgoing.get(current, ())
        if len(options) != 1:
            return None
        following, relation, edge = options[0]
        if (relation != 'flow' or following in seen
                or following.page != SOURCE_ACTIVITY_NODE
                or following.row[0] != scope):
            return None
        if following != end:
            kind, owners = node_page.cell(following.row, following.column)
            if (kind, following.row[2]) not in allowed or owners:
                return None
            if len(incoming.get(following, ())) != 1:
                return None
        nodes.append(following)
        edges.append(edge)
        seen.add(following)
        current = following
    if len(incoming.get(end, ())) != 1:
        return None
    return tuple(nodes), tuple(edges)


def post_call_activity_corridors(function_table, *, book=None):
    """Concord normal caller intervals between completed effects and aliases."""
    from .concordance_declarations import (
        REDUCTION, SOURCE_CALL_ACTIVITY_CORRIDOR,
        SOURCE_CALL_FIELD_EFFECT_COMPLETION, SOURCE_CALL_OBJECT_ALIAS,
    )
    book = current_identity_book() if book is None else book
    completions = book.page(SOURCE_CALL_FIELD_EFFECT_COMPLETION)
    aliases = book.page(SOURCE_CALL_OBJECT_ALIAS)
    for entry in function_table:
        wrapper = getattr(entry, 'graph', None)
        if wrapper is None:
            continue
        scope = wrapper.G.graph.get('authored_function_identity')
        if scope is None:
            continue
        for finished_row in completions.scope_rows(scope):
            finished = book.latest_ref(SOURCE_CALL_FIELD_EFFECT_COMPLETION, finished_row)
            actual, _formal, _exit, _callee_activity, publisher_binding, publisher_exit = (
                completions.cell(finished.row, finished.column)
            )
            try:
                publisher_points, exact_publisher_binding = binding(
                    wrapper, int(finished_row[1]), book=book, scope=scope,
                )
            except (ValueError, KeyError):
                continue
            if (publisher_points is None or exact_publisher_binding != publisher_binding
                    or publisher_points[1] != publisher_exit):
                continue
            for consumer_row in aliases.scope_rows(scope):
                if consumer_row[1] == finished_row[1]:
                    continue
                consumer_alias = book.latest_ref(SOURCE_CALL_OBJECT_ALIAS, consumer_row)
                if aliases.cell(consumer_alias.row, consumer_alias.column)[0] != actual:
                    continue
                try:
                    consumer_points, consumer_binding = binding(
                        wrapper, int(consumer_row[1]), book=book, scope=scope,
                    )
                except (ValueError, KeyError):
                    continue
                if consumer_points is None:
                    continue
                corridor = normal_call_activity_corridor(
                    book, scope, publisher_exit, consumer_points[0],
                )
                if corridor is None:
                    continue
                nodes, edges = corridor
                book.post(
                    SOURCE_CALL_ACTIVITY_CORRIDOR,
                    (scope, int(finished_row[1]), int(consumer_row[1]),
                     actual, str(finished_row[4])),
                    (finished, consumer_alias, publisher_binding, consumer_binding,
                     publisher_exit, consumer_points[0], nodes, edges),
                    stage=REDUCTION,
                    provenance=Derived((finished, consumer_alias, publisher_binding,
                                        consumer_binding, *nodes, *edges)),
                    mode=Mode.CONCORD,
                )


def memberships(graph, *, book=None):
    """Project exact owner/arm edges onto this graph's resident identities."""
    book = current_identity_book() if book is None else book
    target = getattr(graph, 'G', graph)
    bindings = {int(node): binding(graph, int(node), book=book)[0] for node in target}
    # A control owner may have been removed by folding, but a live guard
    # requires its exact retained canonical identity, not a same-line node.
    owners = {}
    for node, contract in bindings.items():
        if contract is not None:
            fact = book.page(SOURCE_ACTIVITY_NODE).cell(contract[0].row, contract[0].column)
            if _ingested_kind(graph, node, book=book) == fact[0]:
                owners.setdefault(contract[0].row[1], set()).add(node)
    # In lz_encode, the retained If122 is absent from the specialized graph
    # while its three cat results146/148/150 still have ingested body guards.
    # Resolve that same If through its fork-scoped canonical value and the
    # incumbent source-activity binding, before projecting the child guards.
    read_scope = target.graph.get('lexical_read_scope')
    if read_scope is not None:
        scope = activity_scope(graph, book=book)
        for node, record in (target.graph.get('source_control_records') or {}).items():
            node = int(node)
            if node in target:
                continue
            identity = book.latest_ref(CANONICAL_VALUE, (read_scope, node))
            if identity is None:
                raise ValueError(
                    f'retained source control {node} lacks canonical identity'
                )
            contract, _cell = _binding_from_identity(
                identity, scope, book, node=node,
            )
            if contract is None:
                raise ValueError(
                    f'retained source control {node} lacks activity binding'
                )
            fact = book.page(SOURCE_ACTIVITY_NODE).cell(
                contract[0].row, contract[0].column,
            )
            kinds = _ingested_kinds_from_identity(identity, book)
            authored_kind = type(record.get('expression')).__name__
            if kinds != {fact[0]} or fact[0] != authored_kind:
                raise ValueError(
                    f'retained source control {node} disagrees with activity kind'
                )
            owners.setdefault(contract[0].row[1], set()).add(node)
    # Program: ``try: raise BaseException("base") / except Exception: ... /
    # except BaseException: ...`` (tests/test_source_c_exceptions.py).
    # Exception ingestion spells each handler test as ``h = not False;
    # if h: h = __turing_exception_active(e)``. Wrong record: the structural
    # fold proved that If constant-true, selected its body, posted
    # source_control_specialization_concordance (function, If) = {selected
    # 'body', rejected 'orelse'} and removed the If; the control builder
    # (``_ordinary_conditional_control_programs``) therefore built no block
    # for it, but this projection still reported the body's
    # ``exception_active`` as guarded by that If, so the dispatcher installer
    # found no owner block and refused ("control owner is not retained").
    # Rule: an owner this graph's fold decided (absent here, listed in the
    # graph's ``structurally_specialized_conditional_node_ids``) guards
    # nothing in its selected arm or its test; the node's enclosing owners
    # are already in its activity fact. A resident node in the rejected arm
    # contradicts the fold and refuses. The fold's own book row is the
    # authority for which arm it kept; a receipt without that row refuses.
    from .concordance_declarations import SOURCE_CONTROL_SPECIALIZATION
    specialized_here = {
        int(owner) for owner in target.graph.get(
            'structurally_specialized_conditional_node_ids', ()
        ) if int(owner) not in target
    }
    decided = {}
    if specialized_here:
        from .planner_concordance_posts import _control_specialization_scope
        decision_scope = _control_specialization_scope(target)
        page = book.pages.get(SOURCE_CONTROL_SPECIALIZATION.name)
        for owner in specialized_here & {
            int(owner) for members in owners.values() for owner in members
        }:
            decision = None if page is None else page.latest((decision_scope, owner))
            if not isinstance(decision, dict) or decision.get('selected_role') not in {'body', 'orelse'}:
                raise ValueError(
                    f'structurally specialized control {owner} has no '
                    'specialization record naming its selected arm'
                )
            decided[owner] = (str(decision['selected_role']), str(decision['rejected_role']))
    result = {}
    for node, contract in bindings.items():
        if contract is None:
            continue
        fact = book.page(SOURCE_ACTIVITY_NODE).cell(contract[0].row, contract[0].column)
        guards = []
        for occurrence, arm in fact[1]:
            candidates = owners.get(occurrence, ())
            if len(candidates) > 1:
                raise ValueError('control owner has multiple resident identities')
            if candidates:
                owner = next(iter(candidates))
                if owner in decided:
                    _selected, rejected = decided[owner]
                    if str(arm) == rejected:
                        try:  # name the node in the refusal: its type, label and source line
                            data = target.nodes[node] if node in target else {}
                            attributes = data.get('attributes') or {}
                            named = (f" ({data.get('type')} {data.get('label') or attributes.get('name') or ''}"
                                     f" line {attributes.get('lineno', data.get('lineno', '?'))})")
                        except Exception:  # noqa: BLE001 - naming is best-effort, the refusal stands
                            named = ""
                        raise ValueError(
                            f'node {node}{named} is resident in the rejected {arm} '
                            f'of structurally decided control {owner}'
                        )
                    continue
                guards.append((owner, arm))
        if guards:
            result[node] = frozenset(guards)
    return result


class ActivitySchedule:
    """An existing scheduler's arrangement of the ingested activity graph."""
    def __init__(self, graph, preference=None, *, book=None):
        from .graph_work import DependencySnapshot, schedule_dependency_snapshot
        self.book = book = current_identity_book() if book is None else book
        self.scope = scope = activity_scope(graph, book=book)
        policy = (book.latest_ref(SOURCE_ACTIVITY_POLICY, (scope,)) if preference is None else
                  configure_activity_schedule(scope, preference, book=book))
        if policy is None:
            raise ValueError('control activity has no concorded scheduling configuration')
        configured = book.page(SOURCE_ACTIVITY_POLICY).cell(policy.row, policy.column)
        if preference is not None and preference != configured:
            raise ValueError('activity schedule disagrees with its configured policy')
        nodes = tuple(book.latest_ref(SOURCE_ACTIVITY_NODE, row)
                      for row in book.page(SOURCE_ACTIVITY_NODE).scope_rows(scope))
        indices = {cell: index for index, cell in enumerate(nodes)}
        edges, edge_cells = [], []
        parents, children = {i: [] for i in indices.values()}, {i: [] for i in indices.values()}
        for row in book.page(SOURCE_ACTIVITY_EDGE).scope_rows(scope):
            _scope, before, after, relation = row
            edge_cells.append(book.latest_ref(SOURCE_ACTIVITY_EDGE, row))
            if relation in {'repeat', 'unadmitted'}:
                continue
            a, b = indices[before], indices[after]
            edges.append((a, b)); parents[b].append((a, relation)); children[a].append((b, relation))
        records = tuple((i, tuple(parents[i]), tuple(children[i])) for i in indices.values())
        digest = hashlib.sha256(repr((nodes, tuple(edges), configured)).encode()).hexdigest()
        proposal = schedule_dependency_snapshot(DependencySnapshot(records, tuple(edges), configured, digest))
        levels = {cell: proposal.levels[index] for cell, index in indices.items()}
        target = getattr(graph, 'G', graph)
        view = book.latest_ref(SOURCE_ACTIVITY_SCOPE, (target.graph['lexical_read_scope'],))
        binding_cells = tuple(cell for node in target for _contract, cell in (binding(graph, int(node), book=book),)
                              if cell is not None)
        projection_cells = tuple(book.latest_ref(page, row)
                                 for page in (SOURCE_ACTIVITY_CHILD, SOURCE_ACTIVITY_CALL)
                                 for row in book.page(page).scope_rows(scope))
        self.cell = book.post(SOURCE_ACTIVITY_SCHEDULE, (scope, configured),
                             (tuple(levels.items()), proposal.provider), stage=CONTROL_PROGRAM_BUILD,
                             provenance=Derived(tuple(dict.fromkeys((policy, view, *nodes, *edge_cells, *binding_cells, *projection_cells)))), mode=Mode.CONCORD)
        self.graph = graph

    @property
    def levels(self):
        return dict(self.book.page(SOURCE_ACTIVITY_SCHEDULE).cell(self.cell.row, self.cell.column)[0])

    def position(self, node, phase='exit'):
        contract, _cell = binding(self.graph, int(node), book=self.book)
        if contract is None:
            raise ValueError(f'process node {node} lacks an ingested evaluation point')
        point = contract[0] if phase == 'enter' else contract[1]
        if phase not in {'enter', 'exit'}:
            selected = self.book.latest_ref(SOURCE_ACTIVITY_NODE, (*point.row[:2], phase))
            if selected is None:
                raise ValueError(f'process node {node} has no {phase} control point')
            point = selected
        return (int(self.levels[point]), 0, 0)

    def member_position(self, node, ordinal):
        contract, _cell = binding(self.graph, int(node), book=self.book)
        if contract is None:
            raise ValueError('display member has no exact activity owner')
        cell = self.book.latest_ref(SOURCE_ACTIVITY_CHILD, (self.scope, contract[0], int(ordinal)))
        if cell is None:
            raise ValueError('display member has no ingested evaluation point')
        _enter, leave = self.book.page(SOURCE_ACTIVITY_CHILD).cell(cell.row, cell.column)
        return (int(self.levels[leave]), 0, 0)

    def kind(self, node):
        contract, _cell = binding(self.graph, int(node), book=self.book)
        if contract is None:
            return None
        return self.book.page(SOURCE_ACTIVITY_NODE).cell(contract[0].row, contract[0].column)[0]

    def call_signature(self, node):
        contract, _cell = binding(self.graph, int(node), book=self.book)
        if contract is None:
            return None
        point = contract[0]
        return self.book.page(SOURCE_ACTIVITY_CALL).latest(point.row[:2])


def _ingested_kind(graph, node, *, book=None):
    from ..common.tensors.topological_reducer import node_identity_cell
    book = current_identity_book() if book is None else book
    kinds = _ingested_kinds_from_identity(
        node_identity_cell(graph, int(node), book=book), book,
    )
    return next(iter(kinds)) if len(kinds) == 1 else None


def _ingested_kinds_from_identity(identity, book):
    pending, seen, kinds = [identity], set(), set()
    while pending:
        cell = pending.pop()
        if cell in seen:
            continue
        seen.add(cell)
        if cell.page == INGESTION_VALUE:
            kinds.add(book.page(INGESTION_VALUE).cell(cell.row, cell.column).type)
        elif cell.page == CANONICAL_VALUE:
            pending.extend(source for source, _stage in book.edges_into(cell)
                           if source.page in {CANONICAL_VALUE, INGESTION_VALUE})
            # Program: corpus c65 (``for x in range(6): if x * 2 > n: ...``)
            # unrolled.  An iteration's copy of a body node is minted NOVEL
            # by the loop-body clone transform from the cell it copies, so
            # it has no derived edge to an ingestion row and the copied If
            # had no kind ("retained source control 17 disagrees with
            # activity kind").  Rule: a loop-body clone IS a copy of its
            # operand; its ingested kind is that operand's.  Other mints (a
            # loop-made constant, minted from the loop) are not copies.
            mint = book.mint_of(cell)
            if mint is not None and mint[0] == book.registry.transforms.get(
                'loop_body_clone'
            ):
                pending.extend(operand for operand in mint[1]
                               if operand.page in {CANONICAL_VALUE, INGESTION_VALUE})
    return kinds


def conditional_memberships(graph, *, book=None):
    """The branch planner reads the ingested ownership edges, not syntax."""
    target = getattr(graph, 'G', graph)
    if not target:
        # A selected unit's empty definition catalogue has no operations
        # or conditional ownership. Its function bodies retain their scopes.
        return {}
    book = current_identity_book() if book is None else book
    scope = target.graph.get('lexical_read_scope')
    view = None if scope is None else book.latest_ref(SOURCE_ACTIVITY_SCOPE, (scope,))
    if view is None:
        # A module catalogue retains definitions. It does not execute the
        # bodies nested under those definitions as module-level control.
        if any(_ingested_kind(graph, int(node), book=book) == 'Module' for node in target):
            return {}
        raise ValueError('conditional ownership requires ingested control activity')
    result = {}
    for node, guards in memberships(graph, book=book).items():
        kept = frozenset((owner, arm) for owner, arm in guards
                         if _ingested_kind(graph, owner, book=book) in {'If', 'IfExp', 'BoolOp', 'Try', 'TryStar'})
        if kept:
            result[node] = kept
    return result


def configure_activity_schedule(scope, preference, *, book=None):
    """The policy writer used by deployment configuration and graph queries."""
    from .concordance_declarations import POLICY_DECLARATION
    from .identity_concordance import Novel
    book = current_identity_book() if book is None else book
    if preference not in {'asap', 'alap'}:
        raise ValueError('activity schedule preference must be asap or alap')
    previous = book.latest_ref(SOURCE_ACTIVITY_POLICY, (scope,))
    if previous is not None and book.page(SOURCE_ACTIVITY_POLICY).cell(previous.row, previous.column) == preference:
        return previous
    return book.post(SOURCE_ACTIVITY_POLICY, (scope,), preference, stage=CONTROL_PROGRAM_BUILD,
                     provenance=Novel(POLICY_DECLARATION, ()), mode=Mode.REVISE)


def process_partition_frontiers(graph, nodes):
    """Existing atomic regions cannot span a retained process operation.

    The predicate is reachability in the ingested activity graph, not line
    order or coincident storage. It adds a partition constraint, no new
    synchronization or comparative edge between worker bodies.
    """
    import networkx as nx
    from .process_graph_facts import operation
    from .source_control_ir import source_operator
    from .concordance_declarations import SOURCE_ACTIVITY_CUT, PLANNER_REGION_CARVE
    from ..common.tensors.topological_reducer import node_identity_cell
    book = current_identity_book()
    processes = [(int(node), source_operator(graph, int(node), book=book)[1]) for node in graph.G
                 for fact, _cell in (operation(graph, int(node)),) if fact is not None]
    if not processes:
        return {int(node): () for node in nodes}
    schedule = ActivitySchedule(graph, book=book)
    topology = nx.DiGraph()
    topology.add_nodes_from(schedule.levels)
    for scope, before, after, relation in book.page(SOURCE_ACTIVITY_EDGE).scope_rows(schedule.scope):
        if relation not in {'repeat', 'unadmitted'}:
            topology.add_edge(before, after)
    frontiers = []
    for process, source in processes:
        points, cell = binding(graph, process, book=book)
        if points is None:
            raise ValueError('process boundary has no exact activity binding')
        frontiers.append((source, cell, nx.descendants(topology, points[1])))
    planning_scope = graph.G.graph.get('planning_scope')
    if planning_scope is None:
        raise ValueError('activity partition requires the incumbent planning scope')
    result = {}
    for node in nodes:
        points, cell = binding(graph, int(node), book=book)
        if points is None:
            raise ValueError(f'eligible process node {node} lacks an activity partition proof')
        completed = tuple(source for source, _binding, following in frontiers if points[1] in following)
        cut = book.post(SOURCE_ACTIVITY_CUT, (planning_scope, int(node)), completed,
                        stage=PLANNER_REGION_CARVE,
                        provenance=Derived((schedule.cell, node_identity_cell(graph, node, book=book), cell,
                                            *(source for source, _binding, _following in frontiers),
                                            *(binding_cell for _source, binding_cell, _following in frontiers))),
                        mode=Mode.CONCORD)
        result[int(node)] = book.page(SOURCE_ACTIVITY_CUT).cell(cut.row, cut.column)
    return result
