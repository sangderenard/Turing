"""Exact local child-pool storage membership; no selection or escape grant."""
from .concordance_declarations import (
    CELL_SET, DESCRIPTOR_CELL, SEQUENCE_DESCRIPTOR, SEQUENCE_MEMBER, SSA_VALUE,
    SequenceLifetimeKind,
)
from .source_sequence_lifetime import _fact, _mint_links, validated_sequence_lifetime


def validated_sequence_child_storage(module, function_name, sequence_id):
    """Return complete local child-member proof, or None when unproved.

    The owner comes from the existing lifetime admission; child membership
    comes from the descriptor's typed role ledger and exact descriptor mints,
    never heap accounting or the fact that two values happen to be pointers.
    """
    try:
        return _validate_child_storage(module, str(function_name), int(sequence_id))
    except (ValueError, KeyError, AttributeError, TypeError):
        return None


def _validate_child_storage(module, name, sid):
    from .ssa_record_return_state import function_scope_of
    from ..transmogrifier.dtype_layout import layout_for
    from ..transmogrifier.ssa import SSASequenceCapacityPolicy
    table = module.sequence_tables[name]
    function = module.functions[name]
    book, scope = table.book, function_scope_of(function)
    lifetime = validated_sequence_lifetime(module, name, sid)
    if lifetime is None:
        return None
    lifetime_cell, fact = lifetime
    descriptor = table.sequences[sid]
    pools = descriptor.child_pools
    if (fact.kind is not SequenceLifetimeKind.LOCAL_NEW or not pools
            or descriptor.capacity_policy is not SSASequenceCapacityPolicy.DYNAMIC
            or fact.owner_cell is None
            or descriptor.live_flags_value_id is not None):
        return None
    # An owned glyph-key set uses the same dense child arenas as an owned
    # glyph list. Prove that storage without granting insertion/dedup dispatch:
    # the caller must still use the existing content-aware glyph-key helper.
    # Do not extend this admission to dictionaries, composite keys, shaped
    # rows, or scalar keys over a separate child value column.
    if descriptor.key_columns and (
            tuple(descriptor.key_columns) != (0,)
            or descriptor.positional_child_pools or len(pools) != 1
            or pools[0].handle_column != 0
            or not descriptor.writable
            or len(descriptor.column_value_ids) != 1
            or tuple(descriptor.column_dtypes) != ('int64',)
            or any(descriptor.column_shapes)
            or pools[0].shape_value_id is not None
            or len(pools[0].column_value_ids) != 1
            or tuple(pools[0].column_dtypes) != ('int64',)):
        return None
    if any(not pool.writable or pool.key_columns or pool.live_flags_value_id is not None
           or not 0 <= pool.handle_column < len(descriptor.column_value_ids)
           or len(pool.column_dtypes) != len(pool.column_value_ids)
           or (pool.shape_value_id is not None and not descriptor.positional_child_pools)
           for pool in pools):
        return None
    descriptor_cell = book.latest_ref(SEQUENCE_DESCRIPTOR, (table.owner,sid))
    causes = {p for p,_ in book.edges_into(descriptor_cell)}
    owner = book.latest_ref(SSA_VALUE,(scope,descriptor.heap_owner_value_id))
    owner_role = book.latest_ref(SEQUENCE_MEMBER,(table.owner,descriptor.heap_owner_value_id))
    if (owner is None or owner != fact.owner_cell or owner not in causes or owner_role is None
            or tuple(_fact(book,owner_role)) != ((sid,('heap_owner_value_id',)),)
            or descriptor_cell not in {p for p,_ in book.edges_into(owner_role)}):
        return None
    members = []
    for pool in pools:
        prefix = (('positional_child_pool', pool.handle_column) if descriptor.positional_child_pools
                  else ('child_pool',))
        members.extend((value_id, (*prefix, 'column', index), dtype, True)
                       for index, (value_id, dtype) in enumerate(
                           zip(pool.column_value_ids, pool.column_dtypes, strict=True)))
        for attribute, dtype, arena in (
            ('length_value_id', 'int64', True), ('capacity_value_id', 'int64', False),
            ('row_stride_value_id', 'int64', False), ('status_value_id', 'int', True),
            ('shape_value_id', 'int32', True), ('rank_value_id', 'int32', True),
            ('shape_stride_value_id', 'int64', False),
        ):
            value_id = getattr(pool, attribute)
            if value_id is not None:
                members.append((value_id, (*prefix, attribute), dtype, arena))
    ids = [value_id for value_id,_,_,_ in members]
    outer = {*descriptor.column_value_ids,descriptor.length_address_id,descriptor.capacity_value_id,
             descriptor.status_address_id,descriptor.heap_owner_value_id}
    if len(set(ids)) != len(ids) or outer.intersection(ids):
        return None
    proof = {lifetime_cell,descriptor_cell,fact.owner_cell,fact.contract_cell,owner,owner_role}
    for value_id,role,dtype,arena in members:
        cell = book.latest_ref(SSA_VALUE,(scope,value_id))
        role_cell = book.latest_ref(SEQUENCE_MEMBER,(table.owner,value_id))
        if (cell is None or cell not in causes or role_cell is None
                or tuple(_fact(book,role_cell)) != ((sid,role),)
                or descriptor_cell not in {p for p,_ in book.edges_into(role_cell)}
                or not _mint_links(book,cell,fact.contract_cell,fact.column_cells[0])):
            return None
        physical = _fact(book,cell)
        layout = layout_for(dtype)
        if arena:
            if (physical.dtype != 'ptr' or tuple(physical.shape or ())
                    or physical.physical_dtype != layout.name
                    or physical.storage != 'span' or physical.rank != 1 or not physical.arena
                    or physical.device is not None):
                return None
        elif (physical.dtype != 'int64' or tuple(physical.shape or ())
              or physical.physical_dtype != 'int64' or physical.arena
              or physical.storage != 'scalar' or physical.rank != 0
              or physical.device is not None):
            return None
        # Retain the exact same-row history through the birth, not a new
        # storage identity inferred from a matching native type.
        pending,seen,births = [cell],set(),[]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            mint = book.mint_of(current)
            if mint is not None:
                births.append(mint)
            else:
                pending.extend(p for p,_ in book.edges_into(current)
                               if p.page == SSA_VALUE and p.row == cell.row)
        if len(births) != 1 or births[0][0] != DESCRIPTOR_CELL:
            return None
        bundle, = births[0][1]
        if bundle.page != CELL_SET:
            return None
        proof.update((cell,role_cell,bundle,*seen,*(p for p,_ in book.edges_into(bundle))))
    return tuple(sorted(proof,key=lambda c:repr(c.key)))

def positional_child_tensor_geometry(module, function, contract):
    """Read the live view of one closed, local positional child selection."""
    import ast

    from .concordance_declarations import (
        ADDRESS, CANONICAL_VALUE, CONTROL_BLOCK, CONTROL_EXPRESSION, CONTROL_PREDICATE, CONTROL_PROGRAM,
        LOAD, LOOP_SCOPE, PHI_LOOP_HEADER, SSA_BLOCK, SSA_CONTROL_EDGE,
        ControlBlockKind, TENSOR_SHAPE_CONCORDANCE,
    )
    from .deployment_outlining import _branch_targets
    from .identity_concordance import CorrelationTable, identity_book, loop_scope_owner
    from .source_owned_child_read_phase import owned_child_read_phase_sources
    from .ssa_record_return_state import function_scope_of, posted_ssa_value_fact

    book = identity_book(module)
    scope = function_scope_of(function)
    if (contract is None or contract.page != TENSOR_SHAPE_CONCORDANCE
            or contract.row[0] != scope
            or book.latest_ref(contract.page, contract.row) != contract):
        return None
    fact = _fact(book, contract)
    if (not isinstance(fact, dict) or fact.get("source") != "control-positional-tensor-lookup"
            or (fact.get("program_abi_storage"), fact.get("program_abi_rank"),
                fact.get("tensor_metadata_state")) != ("span", 1, "dynamic")):
        return None
    shape, rank, count = (fact.get(f"tensor_{kind}_value_id")
                          for kind in ("shape", "rank", "element_count"))
    if any(type(value) is not int for value in (shape, rank, count)):
        return None
    causes = {parent for parent, _ in book.edges_into(contract)}
    programs = [cell for cell in causes if cell.page == CONTROL_PROGRAM]
    loops = [cell for cell in causes if cell.page == CONTROL_BLOCK
             and cell.row[1] is ControlBlockKind.LOOP]
    if len(programs) != 1:
        return None
    program, = programs
    if book.latest_ref(program.page, program.row) != program:
        return None

    definitions = {}
    for block in function.blocks.values():
        for position, instruction in enumerate(block.instrs):
            if instruction.res is not None:
                definitions.setdefault(int(instruction.res.id), []).append((block, position, instruction))

    def read(value_id, opcode, operands):
        matches = definitions.get(value_id, ())
        if len(matches) != 1:
            return None
        block, position, instruction = matches[0]
        if instruction.op != opcode or len(instruction.args) != operands:
            return None
        return block, position, tuple(int(value.id) for value in instruction.args)

    def mint_operands(value_id, transform):
        cell = book.latest_ref(SSA_VALUE, (scope, value_id))
        if cell is None:
            return None
        pending, seen, births = [cell], set(), []
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            birth = book.mint_of(current)
            if birth is not None:
                births.append(birth)
            else:
                pending.extend(parent for parent, _ in book.edges_into(current)
                               if parent.page == SSA_VALUE and parent.row == cell.row)
        if len(births) != 1 or births[0][0] != transform or len(births[0][1]) != 1:
            return None
        bundle, = births[0][1]
        if bundle.page != CELL_SET:
            return None
        operands = {parent.key: parent for parent, _ in book.edges_into(bundle)}
        keys = tuple(_fact(book, bundle))
        if len(keys) != len(operands) or set(keys) != set(operands):
            return None
        return bundle, tuple(operands[key] for key in keys)

    shape_read = read(shape, "GetElementPtr", 2)
    rank_read = read(rank, "Load", 1)
    count_read = read(count, "Load", 1)
    if None in (shape_read, rank_read, count_read) or count_read[2] != (shape,):
        return None
    rank_address = read(rank_read[2][0], "GetElementPtr", 2)
    shape_delta = read(shape_read[2][1], "Mul", 2)
    if rank_address is None or shape_delta is None:
        return None
    handle = rank_address[2][1]
    handle_read = read(handle, "Load", 1)
    handle_address = None if handle_read is None else read(handle_read[2][0], "GetElementPtr", 2)
    if handle_address is None:
        return None
    table = module.sequence_tables.get(function.name)
    if table is None:
        return None
    pools = tuple((sid, descriptor, pool) for sid, descriptor in table.sequences.items()
                  for pool in descriptor.positional_child_pools
                  if (descriptor.column_value_ids[pool.handle_column], pool.shape_value_id,
                      pool.rank_value_id, pool.shape_stride_value_id)
                  == (handle_address[2][0], shape_read[2][0], rank_address[2][0], shape_delta[2][1]))
    if len(pools) != 1 or shape_delta[2][0] != handle:
        return None
    (sequence_id, descriptor, pool), = pools
    resident = validated_sequence_child_storage(module, function.name, sequence_id)
    if resident is None:
        return None
    selected = tuple((value, datum) for cell in causes
                     if cell.page == SSA_VALUE and cell.row[0] == scope
                     and (value := cell.row[-1]) not in {shape, rank, count}
                     and (datum := read(value, "GetElementPtr", 2)) is not None
                     and datum[2][0] == pool.column_value_ids[0])
    if len(selected) != 1:
        return None
    (data_id, data_read), = selected
    data_delta = read(data_read[2][1], "Mul", 2)
    if data_delta is None or data_delta[2] != (handle, pool.row_stride_value_id):
        return None
    items = (handle_address, handle_read, data_delta, data_read,
             shape_delta, shape_read, rank_address, rank_read, count_read)
    if (any(item[0] is not data_read[0] for item in items)
            or tuple(item[1] for item in items) != tuple(sorted(item[1] for item in items))):
        return None

    target = int(contract.row[1])
    projections = _fact(book, program).projected_iterable_bindings
    matching = []
    for loop in loops:
        if loop.row[0] != program.row[0] or book.latest_ref(loop.page, loop.row) != loop:
            continue
        projected = tuple(
            (value.row[-1], ordinal) for sequence, value, induction, ordinal in projections
            if sequence.row[-1] == sequence_id and induction == _fact(book, loop).extra[0]
        )
        if (tuple(ordinal for _, ordinal in projected) == (0, 1)
                and (target, pool.handle_column) in projected):
            matching.append((loop, projected))
    if len(matching) != 1:
        return None
    (loop, projected), = matching
    index = handle_address[2][1]
    phi = read(index, "Phi", 2)
    index_mint = mint_operands(index, PHI_LOOP_HEADER)
    address_mint = mint_operands(handle_read[2][0], ADDRESS)
    if phi is None or index_mint is None or address_mint is None:
        return None
    expected_address_operands = tuple((scope, value) for value in handle_address[2])
    if (len(index_mint[1]) != 4 or index_mint[1][-1] != loop.row[2]
            or any(cell.page != SSA_VALUE or cell.row[0] != scope for cell in index_mint[1][:3])
            or any(cell.page != SSA_VALUE for cell in address_mint[1])
            or tuple(cell.row for cell in address_mint[1]) != expected_address_operands):
        return None
    start, stop, step = (int(cell.row[-1]) for cell in index_mint[1][:3])
    boundary = book.latest_ref(LOOP_SCOPE, (
        loop_scope_owner(function.name), int(loop.row[2].row[-1]), "boundary",
    ))
    if (boundary is None
            or loop.row[2] not in {parent for parent, _ in book.edges_into(boundary)}):
        return None
    header, latch, exit_block = _fact(book, boundary)
    phi_attributes = definitions[index][0][2].attributes
    incoming = tuple(phi_attributes.get("incoming_blocks", ()))
    loop_fact = _fact(book, loop)
    if (phi[0].name != header or phi_attributes.get("source_loop_node_id") != int(loop.row[2].row[-1])
            or phi_attributes.get("source_name") != loop_fact.extra[0]
            or len(incoming) != 2 or incoming[1] != latch
            or incoming[0] not in function.blocks or header not in function.blocks[incoming[0]].successors
            or phi[2][0] != start
            or handle_address[0].name in {header, latch, exit_block}):
        return None

    def literal(value_id, value):
        widened = read(value_id, "Cast", 1)
        if (widened is not None
                and definitions[value_id][0][2].attributes.get("binding") == "loop_range_width"):
            value_id = widened[2][0]
        literal_def = read(value_id, "Const", 0)
        if literal_def is None:
            return False
        authored = definitions[value_id][0][2].attributes.get("value")
        return type(authored) is int and authored == value

    if (loop_fact.extra[1:2] != ("0",) or loop_fact.extra[3:5] != ("1", "lt")
            or not literal(start, 0) or not literal(step, 1)):
        return None
    backedge = read(phi[2][1], "Add", 2)
    backedge_mint = mint_operands(phi[2][1], CONTROL_EXPRESSION)
    if (backedge is None or backedge[0].name != latch or backedge[2] != (index, step)
            or tuple(backedge[0].successors) != (header,)
            or backedge_mint is None
            or tuple((cell.page, cell.row) for cell in backedge_mint[1]) != (
                (SSA_VALUE, (scope, index)), (SSA_VALUE, (scope, step)),
            )):
        return None
    branch = phi[0].instrs[-1]
    if branch.op != "CondBr" or len(branch.args) != 1:
        return None
    body = branch.attributes.get("true_target")
    # Dominance uses the projected successors, while emitters follow the
    # terminator's live targets. Refuse any reachable discrepancy before
    # the graph can prove a path that the emitted loop does not take.
    entry = next(iter(function.blocks))
    if "entry" in function.blocks and entry != "entry":
        return None
    pending, graph = [entry], {}
    while pending:
        name = pending.pop()
        if name in graph:
            continue
        block = function.blocks.get(name)
        if block is None:
            return None
        terminals = tuple(op for op in block.instrs
                          if op.op.casefold() in {"br", "condbr", "ret", "return", "trap"})
        if len(terminals) != 1 or terminals[0] is not block.instrs[-1]:
            return None
        terminal, = terminals
        opcode = terminal.op.casefold()
        if opcode == "br" and not terminal.args:
            targets = _branch_targets(terminal)
        elif opcode == "condbr" and len(terminal.args) == 1:
            targets = _branch_targets(terminal)
            if any(key in terminal.attributes and terminal.attributes[key] != target
                   for key, target in zip(("true", "false"), targets, strict=True)):
                return None
        elif opcode in {"ret", "return"} or (terminal.op == "Trap" and terminal.attributes.get("fault_exit")):
            targets = ()
        else:
            return None
        if tuple(block.successors) != targets or any(target not in function.blocks for target in targets):
            return None
        graph[name] = targets
        pending.extend(targets)
    if {name for name, targets in graph.items() if header in targets} != set(incoming):
        return None
    # A node dominator does not prove that this specific edge was taken.
    # For example, a false path through the exit could still enter the body.
    pending, without_read_edge = [entry], set()
    while pending:
        name = pending.pop()
        if name in without_read_edge:
            continue
        without_read_edge.add(name)
        pending.extend(target for target in graph[name] if (name, target) != (header, body))
    if handle_address[0].name in without_read_edge:
        return None
    dominators = CorrelationTable._dominators(function).get(handle_address[0].name, ())
    comparison = {"lt": "Lt", "gt": "Gt"}.get(loop_fact.extra[4])
    condition_id = int(branch.args[0].id)
    condition = read(condition_id, comparison, 2)
    condition_mint = mint_operands(condition_id, CONTROL_PREDICATE)
    if (condition is None or condition[0] is not phi[0] or condition[2] != (index, stop)
            or condition_mint is None
            or tuple((cell.page, cell.row) for cell in condition_mint[1]) != (
                (SSA_VALUE, (scope, index)), (SSA_VALUE, (scope, stop)),
            )
            or branch.attributes.get("false_target") != exit_block
            or tuple(phi[0].successors) != (body, exit_block)
            or header not in dominators or body not in dominators or exit_block in dominators):
        return None

    def edge(before, after, arm, predicate=None):
        ends = tuple(book.latest_ref(SSA_BLOCK, (scope, function.name, block))
                     for block in (before, after))
        if None in ends:
            return None
        ref = book.latest_ref(SSA_CONTROL_EDGE, (scope, function.name, *ends, arm))
        if ref is None or _fact(book, ref) is not True:
            return None
        sources = {parent for parent, _ in book.edges_into(ref)}
        if not set(ends) <= sources or (predicate is not None and not any(
                parent.page == SSA_VALUE and parent.row == (scope, predicate)
                for parent in sources)):
            return None
        return ref

    loop_edges = (
        edge(incoming[0], header, "flow"), edge(latch, header, "flow"),
        edge(header, body, "body", condition_id), edge(header, exit_block, "orelse", condition_id),
    )
    if None in loop_edges:
        return None
    try:
        source_stop = ast.parse(loop_fact.extra[2], mode="eval").body
    except SyntaxError:
        return None
    expressions = source_stop.args if (
        isinstance(source_stop, ast.Call) and isinstance(source_stop.func, ast.Name)
        and source_stop.func.id == "min" and not source_stop.keywords and len(source_stop.args) >= 2
    ) else (source_stop,)
    resident_name = f"__iterable_extent_{sequence_id}__"
    if (any(not isinstance(item, ast.Name) for item in expressions)
            or sum(item.id == resident_name for item in expressions) != 1):
        return None
    length_position = next(index for index, item in enumerate(expressions) if item.id == resident_name)
    bound = stop
    bound_cells = []
    preheader = function.blocks[incoming[0]]
    leaves = []
    for _ in expressions[1:]:
        minimum = read(bound, "Select", 3)
        minimum_mint = mint_operands(bound, CONTROL_EXPRESSION)
        if (minimum is None or minimum[0] is not preheader or minimum_mint is None
                or tuple((cell.page, cell.row) for cell in minimum_mint[1]) != tuple(
                    (SSA_VALUE, (scope, value)) for value in minimum[2])):
            return None
        comparison_id, candidate, incumbent = minimum[2]
        less = read(comparison_id, "Lt", 2)
        less_mint = mint_operands(comparison_id, CONTROL_PREDICATE)
        if (less is None or less[0] is not preheader or less[1] >= minimum[1]
                or less[2] != (candidate, incumbent) or less_mint is None
                or tuple((cell.page, cell.row) for cell in less_mint[1]) != (
                    (SSA_VALUE, (scope, candidate)), (SSA_VALUE, (scope, incumbent)),
                )):
            return None
        leaves.append(candidate)
        bound = incumbent
        bound_cells.extend((minimum_mint[0], less_mint[0]))
    extents = (bound, *reversed(leaves))
    length = extents[length_position]
    length_read = read(length, "Load", 1)
    length_mint = mint_operands(length, LOAD)
    if (length_read is None or length_read[0] is not preheader
            or length_read[2] != (descriptor.length_address_id,) or length_mint is None
            or tuple((cell.page, cell.row) for cell in length_mint[1]) != (
                (SSA_VALUE, (scope, descriptor.length_address_id)),
                (CANONICAL_VALUE, (program.row[0], sequence_id)),
            )):
        return None
    read_phase = owned_child_read_phase_sources(
        book, loop.row[0], sequence_id, loop.row[2], target,
        positional_target_ids=tuple(value for value, _ in projected),
    )
    if not read_phase or not set(read_phase) <= causes:
        return None
    values = (data_id, shape, rank, count)
    physical = tuple(posted_ssa_value_fact(function, value, book=book) for value in values)
    if any(item is None for item in physical) or tuple(
        (item.physical_dtype, item.storage, item.rank) for item in physical
    ) != ((pool.column_dtypes[0], "span", 1), ("int32", "span", 1),
          ("int32", "scalar", 0), ("int32", "scalar", 0)):
        return None
    ssa_cells = tuple(book.latest_ref(SSA_VALUE, (scope, value)) for value in values)
    if not all(cell is not None and (cell in causes or any(
        source.page == SSA_VALUE and source.row == cell.row and source in causes
        for source, _ in book.edges_into(cell)
    )) for cell in ssa_cells):
        return None
    return values, (
        contract, *ssa_cells, *resident, boundary,
        index_mint[0], address_mint[0], backedge_mint[0], condition_mint[0],
        *loop_edges, *bound_cells, length_mint[0],
    )
