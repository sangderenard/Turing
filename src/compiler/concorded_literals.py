"""Read and evaluate admitted scalar literal graph nodes through concordance."""
import operator
from .concordance_declarations import (
    CANONICAL_VALUE, INGESTION_VALUE, SOURCE_LITERAL_VALUE, PROVEN_LITERAL,
    SOURCE_NUMERIC_SPECIALIZATION_PAGE, SYNCHRONIZATION_LITERAL, SOURCE_OPERATOR_KIND, CONTROL_PROGRAM_BUILD,
)
from .identity_concordance import Derived, Mode, current_identity_book
from ..transmogrifier.ssa_registry import Handler

MISSING = object()
_INTEGER_OPERATORS = {Handler.Or: operator.or_, Handler.And: operator.and_,
                      Handler.Xor: operator.xor, Handler.Neg: operator.neg,
                      Handler.Not: operator.invert, Handler.Add: operator.add,
                      Handler.Sub: operator.sub, Handler.Mul: operator.mul}


def origin_cell(book, cell):
    seen = set()
    while cell.page == CANONICAL_VALUE:
        if cell in seen:
            raise ValueError('cyclic canonical identity')
        seen.add(cell)
        parents = tuple(source for source, _stage in book.edges_into(cell)
                        if source.page in {CANONICAL_VALUE, INGESTION_VALUE})
        if len(parents) != 1:
            raise ValueError('canonical node has no unique ingested identity')
        cell = parents[0]
    return cell


def operator_handler(kind):
    """The ``Handler`` a recorded operator kind names, or None.

    The page also records kinds that are not SSA handlers (``compare:Gt``);
    they are not integer literal operators, so they name no handler.
    """
    try:
        return Handler(kind)
    except ValueError:
        return None


def proven_literal_copy_scope(book, proven, value_id, receiving_scope):
    """The read scope of the copy whose structural fold posted ``proven``, when
    that proof holds for the copy at ``receiving_scope``; else None.

    ``proven_literal`` is keyed by (plain function name, value id), so every
    specialization of one function shares the row and the latest proof may
    come from a sibling copy.  Program: GLSL ``uint bump(uint x)`` called as
    ``bump(uint(k))`` and three times as ``bump(7u)``: the proof of
    ``x + 1u`` == 8 cites copy fork 1 while the Const is made in fork 4.
    A proof binds to the receiving copy only when:

    - it cites exactly one canonical result cell ``(scope, value_id)``, and
      every canonical cell of its proof chain (through ``proven_literal``
      causes) is in that same scope: the fold was made in ONE copy;
    - that copy is the receiving copy, or both are forks of the same source
      scope (``scope_origin``): the same body, hence the same value ids;
    - every ``planner_specialization`` row the chain cites holds the same
      fact (value, source, dtype) as the receiving copy's row for that
      formal: the same folded inputs, hence the same fold.

    A sibling copy specialized differently (``x`` = 6, or ``x`` declared
    int32) never lends its proof, even when the literal and the value ids
    coincide (issue 250c1b07, review fabd0c85 comment 998).
    """
    from .concordance_declarations import (
        PLANNER_SPECIALIZATION_PAGE, SCOPE_ORIGIN,
    )

    value_id = int(value_id)
    scopes, specializations = set(), []
    result_scopes = set()
    pending, seen = [proven], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for cause, _stage in book.edges_into(current):
            if cause.page == PROVEN_LITERAL:
                pending.append(cause)
            elif cause.page == PLANNER_SPECIALIZATION_PAGE:
                specializations.append(cause)
            elif cause.page == CANONICAL_VALUE:
                if not (isinstance(cause.row, tuple) and len(cause.row) == 2):
                    return None
                scopes.add(cause.row[0])
                if current == proven and int(cause.row[1]) == value_id:
                    result_scopes.add(cause.row[0])
    if len(result_scopes) != 1 or scopes != result_scopes:
        return None
    (proof_scope,) = result_scopes
    if proof_scope == receiving_scope:
        return proof_scope

    def origin(scope):
        ref = book.latest_ref(SCOPE_ORIGIN, (scope,))
        if ref is None:
            return None
        return getattr(
            book.page(SCOPE_ORIGIN).cell(ref.row, ref.column),
            "source_scope", None,
        )

    source = origin(proof_scope)
    if source is None or origin(receiving_scope) != source:
        return None
    for cell in specializations:
        if not (isinstance(cell.row, tuple) and len(cell.row) == 2
                and cell.row[0] == proof_scope):
            return None
        own = book.latest_ref(
            PLANNER_SPECIALIZATION_PAGE, (receiving_scope, cell.row[1]),
        )
        if own is None:
            return None
        page = book.page(PLANNER_SPECIALIZATION_PAGE)
        if page.cell(cell.row, cell.column) != page.cell(own.row, own.column):
            return None
    return proof_scope


def literal_from_identity(book, identity, _seen=()):
    """Read one exact literal of a canonical value and its read-scope forks.

    A canonical relabel may post SOURCE_LITERAL_VALUE in the authored numeric
    scope instead of the lexical scope. Its direct provenance edge from this
    canonical identity is the bridge; a coincident numeric value ID is not.
    """
    if identity in _seen:
        return MISSING, ()
    pending, visited, matches = [identity], set(), set()
    while pending:
        current = pending.pop()
        # A SymPy ingestion's read-scope fork copies ``ingestion_value``
        # identities by the same ``read_scope_fork`` edge (the linked
        # finite-sum envelope's ``to_dtype(.., "int64")`` literal); follow it
        # exactly as the canonical relation is followed.
        if current in visited or current.page not in (CANONICAL_VALUE, INGESTION_VALUE):
            continue
        visited.add(current)
        direct = book.latest_ref(SOURCE_LITERAL_VALUE, current.row)
        if direct is not None:
            matches.add(direct)
        matches.update(target for target, _stage in book.edges_out_of(current)
                       if target.page == SOURCE_LITERAL_VALUE)
        pending.extend(source for source, stage in book.edges_into(current)
                       if source.page == current.page
                       and stage.name == 'read_scope_fork')
    for current in visited:
        sync = book.latest_ref(SYNCHRONIZATION_LITERAL, (current,))
        if sync is not None:
            matches.add(sync)
    if not matches:
        # Some source Neg nodes are forked before their source descriptor is
        # read. Apply the same admitted unary operator and mutable-binding
        # guard used by literal(graph), using only the exact operand receipt.
        from .concordance_declarations import LEXICAL_READ_BINDING, PROCESS_GRAPH_OPERANDS
        derived = []
        for current in visited:
            try:
                origin = origin_cell(book, current)
            except ValueError:
                continue
            if origin.page != INGESTION_VALUE:
                continue
            kind = book.latest_ref(SOURCE_OPERATOR_KIND, (origin,))
            edges = book.latest_ref(PROCESS_GRAPH_OPERANDS, current.row)
            if kind is None or edges is None:
                continue
            if operator_handler(book.page(SOURCE_OPERATOR_KIND).cell(kind.row, kind.column)) != Handler.Neg:
                continue
            operands = tuple(parent for parent, role in
                             book.page(PROCESS_GRAPH_OPERANDS).cell(edges.row, edges.column)
                             if role == 'operand' and parent.page == CANONICAL_VALUE)
            if len(operands) != 1 or book.latest_ref(LEXICAL_READ_BINDING, (
                    edges.row[0], edges.row[-1], 'operand', 0)) is not None:
                continue
            value, causes = literal_from_identity(book, operands[0], (*_seen, identity))
            if type(value) in {int, float}:
                derived.append((-value, (current, origin, kind, edges, *causes)))
        if not derived or any(type(value) is not type(derived[0][0]) or repr(value) != repr(derived[0][0])
                              for value, _ in derived[1:]):
            return MISSING, ()
        return derived[0][0], tuple(dict.fromkeys(
            cause for _value, causes in derived for cause in causes
        ))
    cells = tuple(sorted(matches, key=lambda cell: (repr(cell.row), cell.column)))
    values = tuple(
        book.page(cell.page).cell(cell.row, cell.column)
        if cell.page == SOURCE_LITERAL_VALUE else
        book.page(cell.page).cell(cell.row, cell.column)[2]
        for cell in cells
    )
    first = values[0]
    if any(type(value) is not type(first) or value != first
           for value in values[1:]):
        return MISSING, cells
    return first, cells


def literal(graph, node, seen=()):
    from ..common.tensors.topological_reducer import node_identity_cell, _source_numeric_scope
    if node in seen:
        return MISSING, ()
    book = current_identity_book()
    node_cell = node_identity_cell(graph, int(node))
    scope = _source_numeric_scope(graph)
    local_scope = graph.G.graph.get('lexical_read_scope')
    scopes = list(dict.fromkeys(
        candidate for candidate in (local_scope, scope)
        if candidate is not None
    ))
    if isinstance(scope, tuple) and len(scope) == 3:
        specialization = book.latest_ref(SOURCE_NUMERIC_SPECIALIZATION_PAGE, (scope[0], scope[2]))
        if specialization is not None and book.page(specialization.page).cell(specialization.row, specialization.column)[0] == scope:
            scopes.append(scope[0])
    for candidate in scopes:
        cell = book.latest_ref(SOURCE_LITERAL_VALUE, (candidate, int(node)))
        if cell is not None:
            return book.page(cell.page).cell(cell.row, cell.column), (cell,)
    # An unrolled literal is born in the clone's lexical scope. A later
    # callsite fork copies its canonical identity, not its authored numeric
    # scope. Follow only that exact copy relation to the literal's own row;
    # walking arbitrary computation causes would mistake an operand's
    # literal for its consumer's result.
    value, cells = literal_from_identity(book, node_cell)
    if value is not MISSING:
        return value, cells
    cell = book.latest_ref(PROVEN_LITERAL, (str(graph.G.graph.get('function_name')), int(node)))
    if cell is not None:
        return book.page(cell.page).cell(cell.row, cell.column), (cell,)
    try:
        source = origin_cell(book, node_cell)
    except ValueError:
        # A compiler-made node (a merge, a relabelled fork of several
        # sources) has no single authored operator, hence no literal to
        # derive; ``literal_from_identity`` above treats it the same way.
        return MISSING, ()
    if source.page != INGESTION_VALUE:
        return MISSING, ()
    kind_cell = book.latest_ref(SOURCE_OPERATOR_KIND, (source,))
    if kind_cell is None:
        return MISSING, ()
    handler = operator_handler(book.page(SOURCE_OPERATOR_KIND).cell(kind_cell.row, kind_cell.column))
    operation = _INTEGER_OPERATORS.get(handler)
    if operation is None:
        return MISSING, ()
    from .process_graph_facts import operands as graph_operands
    edge_facts, edge_cell = graph_operands(graph, node)
    from .process_graph_facts import local_value
    parents = {role: local_value(graph, cell) for cell, role in edge_facts}
    if 'lhs' in parents and 'rhs' in parents:
        operands = (parents['lhs'], parents['rhs'])
    elif 'operand' in parents:
        operands = (parents['operand'],)
    else:
        return MISSING, ()
    from .concordance_declarations import LEXICAL_READ_BINDING
    from ..common.tensors.topological_reducer import _operand_position_scope
    edge_scope = _operand_position_scope(graph)
    # A literal producer used through a mutable lexical binding is not a
    # constant-expression proof. Do not freeze a loop-carried initial value.
    for role in parents:
        if book.latest_ref(LEXICAL_READ_BINDING, (edge_scope, int(node), role, 0)) is not None:
            return MISSING, ()
    values, causes = [], [node_cell, source, kind_cell, edge_cell]
    for parent in operands:
        value, cells = literal(graph, parent, (*seen, node))
        if handler == Handler.Neg and type(value) is float:
            # Preserve the exact signed numeric literal without assigning it
            # the integer-only synchronization representation below.
            return -value, (*causes, *cells)
        if type(value) not in {int, bool} and not isinstance(value, int):
            return MISSING, ()
        values.append(int(value)); causes.extend(cells)
    value = operation(*values)
    cell = book.post(SYNCHRONIZATION_LITERAL, (node_cell,),
                     (handler.value, tuple(node_identity_cell(graph, n) for n in operands), value),
                     stage=CONTROL_PROGRAM_BUILD, provenance=Derived(tuple(dict.fromkeys(causes))), mode=Mode.CONCORD)
    return value, (cell,)
