"""Producer-backed result contracts with explicit revision and conflict rules."""
from .transformation_priority import TransformationLedger, TransformationRule


def _type(value):
    # The proof tuple: (dtype, shape, device, physical_dtype).  The resident
    # physical_dtype is its accounting view.
    return (value.dtype, tuple(value.shape), value.device,
            (value.accounting or {}).get('physical_dtype'))


def _recorded_type(function, value):
    from .structural_concordance import function_value_structure

    structure, _cell = function_value_structure(function, int(value.id))
    # The fourth member is the POSTED physical dtype (None when no producer
    # posted one): the proof reads the row, not the accounting.
    return (structure.dtype, structure.shape, value.device,
            structure.physical_dtype)


def _posted_physical(function, value):
    """The storage/rank/arena POSTED on ``value``'s ``ssa_value`` row (the
    fields a producer declared; absent ones are omitted).

    Program: call-result settlement.  Wrong record: ``_publish_type`` posted
    only the winner's ``physical_dtype``, so a call result or formal whose
    winning proof was a callee's posted ``span`` of rank 3 was revised with
    no storage or rank.  Rule: the winning proof's source row is read for its
    whole posted physical set; nothing is read from accounting."""
    from .structural_concordance import function_value_structure

    structure, _cell = function_value_structure(function, int(value.id))
    fields = {}
    if structure.declared_storage is not None:
        fields['storage'] = structure.declared_storage
    if structure.rank is not None:
        fields['rank'] = structure.rank
    if structure.arena:
        fields['arena'] = True
    return fields


def _row_physical(function, value):
    """The physical fields recorded on ``value``'s own row ({} for none)."""
    from .frame_identity_book import _frame_physical_fields

    fields = _frame_physical_fields(function, int(value.id))
    return dict(fields) if isinstance(fields, dict) else {}


def _publish_type(function, value, winner, decision, carried=None,
                  extra_sources=()):
    """Commit the retained decision before changing its resident SSA view.

    Rule: post first; accounting is a view.  The whole winner -- dtype, shape
    and, when the winning proof carries one, the physical dtype -- is revised
    onto the value's row; the resident ``physical_dtype`` accounting is then
    set FROM that posted winner.  A winner with no posted physical dtype
    leaves the resident accounting untouched.

    ``carried`` is the posted storage/rank/arena of the source row of the
    ACCEPTED proposal (``_posted_physical``): a partial ``physical`` post
    merges over the recorded fact, so a field the winner's source did not
    post leaves the value's own posted field untouched."""
    from .concordance_declarations import FRAME_LINK, KEEP_PHYSICAL
    from .ssa_record_return_state import publish_ssa_value_type

    resident = _type(value)
    changed = (
        resident[:3] != winner[:3]
        or (winner[3] is not None and resident[3] != winner[3])
    )
    physical = {**({} if winner[3] is None
                   else {"physical_dtype": winner[3]}), **(carried or {})}
    publish_ssa_value_type(
        function, value, dtype=winner[0], shape=winner[1],
        stage=FRAME_LINK, sources=(decision, *extra_sources),
        physical=physical or KEEP_PHYSICAL,
    )
    value.device = winner[2]
    # Accounting is a view of the row just published.
    from .frame_identity_book import (
        _frame_accounting_from_posted, _frame_physical_fields,
    )
    value.accounting = _frame_accounting_from_posted(
        value.accounting, _frame_physical_fields(function, int(value.id)),
    )
    return changed

def _recorded_storage_type(function, value):
    recorded = _recorded_type(function, value)
    dtype = recorded[3] or recorded[0]
    return (dtype, recorded[1], recorded[2])

def _storage_type(value):
    # Logical Boolean/integer tensors can deliberately use double-valued
    # repository buffers. Absence, however, never becomes a numeric payload.
    dtype = value.dtype if value.dtype == 'none' else (value.accounting or {}).get('physical_dtype') or value.dtype
    return (dtype, tuple(value.shape), value.device)


def equivalent_physical_layout(left, right):
    """Contiguous views can differ in shape while sharing the same buffer ABI."""
    if left[0] != right[0] or (left[2] is not None and right[2] is not None and left[2] != right[2]):
        return False
    if left[1] == right[1]:
        return True
    from math import prod
    from operator import index
    try:
        shapes = [tuple(index(dimension) for dimension in shape) for shape in (left[1], right[1])]
    except (TypeError, ValueError):
        return False
    return all(dimension >= 0 for shape in shapes for dimension in shape) and prod(shapes[0]) == prod(shapes[1])


def _value_cells(*pairs):
    """The ``ssa_value`` cells of ``(function, value)`` pairs that the book
    holds (the proof of a proposal was read from these values)."""
    from .structural_concordance import function_value_structure

    cells = []
    for function, value in pairs:
        _structure, cell = function_value_structure(function, int(value.id))
        if cell not in cells:
            cells.append(cell)
    return tuple(cells)


def _refresh_scope_occurrences(functions):
    """Make every occurrence of a settled identity a view of its row.

    Program: ``any([x > n for x in xs])`` beside a mutating call
    (c244/c269/c283).  Wrong record: a planned region and its control
    function share one ``ssa_value`` scope, so the region's publication of
    the list's settled ``(3,)`` revised the row both functions read, while
    ``publish_ssa_value_type`` refreshed only the publishing function's own
    occurrences; the control function kept the provisional ``()`` and the
    final concordance refused the disagreement.  A bool stored by
    ``where_double`` similarly kept a stale i1 consumer occurrence and took
    the wrong branch. Rule: each same-scope occurrence takes the row's shape
    and physical layout (the rule ``publish_ssa_value_type`` states)."""
    from .concordance_declarations import SSA_VALUE, SSAValueFact
    from .identity_concordance import current_identity_book
    from .ssa_record_return_state import accepted_ssa_component, function_scope_of
    from .frame_identity_book import _frame_accounting_from_posted

    book = current_identity_book()
    for function in functions.values():
        if accepted_ssa_component(function):
            continue
        scope = function_scope_of(function)
        occurrences = [
            *function.args,
            *(
                value
                for block in function.blocks.values()
                for instruction in block.instrs
                for value in (*instruction.args, instruction.res)
                if value is not None
            ),
        ]
        for value in occurrences:
            # An occurrence declaring itself a view of its own id's storage
            # (``legalize_aggregate_output_views``) keeps its view shape; the
            # row is the storage's (tensor_ssa_lowering ``enrich``,
            # ``own_storage_view_only``: the same rule from the other side).
            declared_view = (value.accounting or {}).get("ssa_storage_view")
            if (
                isinstance(declared_view, dict)
                and declared_view.get("storage_value_id") == int(value.id)
                and tuple(declared_view.get("view_shape") or ())
                == tuple(value.shape or ())
            ):
                continue
            cell = book.latest_ref(SSA_VALUE, (scope, int(value.id)))
            if cell is None:
                continue
            fact = book.page(SSA_VALUE).cell(cell.row, cell.column)
            if not isinstance(fact, SSAValueFact):
                continue
            if value.dtype == fact.dtype:
                value.accounting = _frame_accounting_from_posted(
                    value.accounting,
                    {name: getattr(fact, name)
                     for name in ("physical_dtype", "storage", "rank", "arena", "device")},
                )
            if (
                fact.dtype not in (None, "", "unknown")
                and (value.dtype, tuple(value.shape or ()))
                != (fact.dtype, tuple(fact.shape or ()))
                and value.dtype == fact.dtype
            ):
                value.shape = tuple(fact.shape or ())


def settle_call_result_types(functions, emit_outputs, function_values):
    from .concordance_declarations import (
        PLANNING_VALUE, TENSOR_RUNTIME_RESHAPE_VALIDITY,
        TENSOR_RUNTIME_VIEW_GEOMETRY, TENSOR_SOURCE_OWNED_RETURN,
    )
    from .identity_concordance import current_identity_book
    from .ssa_record_return_state import (
        accepted_ssa_component, function_scope_of,
    )

    ledger = TransformationLedger((
        TransformationRule('provisional', 1),
        TransformationRule('callee_output', 2),
        TransformationRule('physical_storage', 3),
        TransformationRule('addressed_element', 3),
    ), {'provisional': ('callee_output', 'physical_storage', 'addressed_element'),
        'callee_output': ('physical_storage', 'addressed_element')}, concordant_ties=True)
    for function in functions.values():
        # Accepted dependency bodies retain the book that proved their
        # internal values.  They are immutable sources for this unit's call
        # edges, never targets of a second settlement on the ambient book.
        # Posting provisional decisions for them here produced raw rows for
        # every imported planned-region value because their exact cells live
        # on the accepted component book.
        if accepted_ssa_component(function):
            continue
        for value in function_values(function).values():
            accounting = value.accounting or {}
            recorded = _recorded_type(function, value)
            physical_fields = _row_physical(function, value)
            # The generated VJP's bw_matmul call result 81 has a posted
            # rank-2 span, but its shape is still unresolved ().  Storage
            # alone cannot make that empty shape a complete rank-3 type
            # decision: the exact unbroadcast result later supplies (2, 2).
            # An unstated rank does not contradict an exact scalar physical
            # dtype (the bool incumbent test).  Only a POSTED positive rank
            # proves that an empty shape is still missing extents.
            complete_shape = (
                bool(recorded[1])
                or physical_fields.get('rank') in {None, 0}
            )
            physical = (
                bool(accounting.get('physical_dtype') or accounting.get('program_abi_storage'))
                and recorded[0] not in {None, '', 'unknown'}
                and complete_shape
            )
            identity = (function.name, int(value.id))
            sources = _value_cells((function, value))

            ledger.propose(
                identity,
                'provisional',
                ('existing_concordance_state', recorded),
                after=recorded,
                sources=sources,
            )

            # Do not republish the resident state here.
            # It is already the concordance-backed state of this value.

    capture_planning_cells = {}
    # The posted storage/rank/arena of each identity's accepted callee-output
    # proof, read from the source row it was accepted from.  Kept OUT of the
    # proof tuple: equal-priority proposals that differ only in a posted
    # field would otherwise raise TransformationConflict.
    carried_physical = {}

    def static_view_proof(callee, caller_id, physical):
        """The structure cell of a static view the callee returns by its carrier.

        Program: linear-MSE training through ``lower_ast_source_to_ssa``;
        ``expand_reduction``'s ``G.reshape((1, 1))`` of the literal seed
        ``G = 1.0``.  The region returns the scalar carrier (``Ret 0``) for
        semantic output 57.  Wrong record: with no runtime reshape row, 57
        was typed from the carrier as scalar ``()``, against its own
        ``value_type_abi`` span ``(1, 1)``
        (``physical concordance disagreement ... 'scalar' versus 'span'``).
        Rule: when the semantic id is not the carrier, the book states a
        structure for the semantic id in the callee's scopes, and the two
        describe the same buffer (``equivalent_physical_layout``) with
        different shapes, that structure is the semantic type.  A structure
        with another layout (an unrelated value sharing the id) is no proof.
        """
        if int(caller_id) == int(physical.id):
            return None
        from .structural_concordance import function_value_structure
        try:
            structure, cell = function_value_structure(callee, int(caller_id))
        except (KeyError, LookupError, ValueError):
            return None
        if cell is None or structure.dtype in {None, '', 'unknown'}:
            return None
        semantic = (
            structure.physical_dtype or structure.dtype,
            tuple(structure.shape or ()), physical.device,
        )
        carrier = _recorded_storage_type(callee, physical)
        if semantic[1] == tuple(carrier[1]) or not equivalent_physical_layout(
            carrier, semantic,
        ):
            return None
        return cell

    def callee_view_ids(caller, callee, instruction, ids):
        """The callee's own value id for each call output, or ``None``.

        A view row is keyed by a value of the CALLEE, so it is read by the
        callee's id for the output.  Two records name that value:

        - one graph copy (a planned region or shell carved from its owner
          states shapes in the owner's ``shape_scope``): caller and callee
          share one numbering, so the call's own ``output_ids`` ARE the
          callee's semantic values.  ``expand_reduction``'s region returns
          its scalar carrier (Ret 0) for semantic output 57; its
          ``callee_output_ids`` names that carrier, and only 57 reaches the
          (1, 1) view (``static_view_proof``).
        - two copies: ids are function-local.  ``callee_output_ids`` (kept
          current through renames by the aggregate ABI and the frame
          linker) is the declared correspondence.  Program: the masked
          training loss linked as ``masked_motion``; its
          ``bw_matmul(g, x, W)`` call declares ``output_ids`` (108, 109)
          and ``callee_output_ids`` (88, 90) over Rets (79, 84).  Wrong
          record: the caller's id was looked up in the callee, where it
          named ``T(A)`` (1, 4); both layouts hold four elements, so the
          static view proof accepted it and gA was typed (1, 4) against
          its own (4, 1) ``value_shape`` row.

        With neither, no callee value is named: the Ret carrier is the output.
        """
        from .identity_concordance import shape_scope_of

        if shape_scope_of(caller) == shape_scope_of(callee):
            return tuple(ids)
        declared = tuple(map(int, instruction.attributes.get('callee_output_ids', ())))
        if len(declared) == len(ids):
            return declared
        return (None,) * len(ids)

    def semantic_view_output(callee, callee_id, physical):
        """Read a computed view's exact result, distinct from its Ret carrier.

        ``callee_id`` is the callee's own value for this output
        (``callee_view_ids``); ``None`` means the call names none and the
        Ret carrier is the output.
        """
        book = current_identity_book()
        if callee_id is None:
            # Program: an entry calling linalg ``solve``; the aggregate
            # passthrough fold rebound ``solve``'s squeezed output 60 (2,) to
            # its storage 58 (2, 1) and the Ret now names 58.  The call names
            # no callee value, so the Ret carrier is the output -- unless the
            # book records that the carrier REPLACED a semantic value with a
            # declared view (AGGREGATE_PASSTHROUGH_REBINDING fact
            # ``(replacement, callee, caller_id, view_shape)``).  Rule: exactly
            # one such view rebinding onto this carrier names the semantic
            # output; two or more name no single one and the carrier stands.
            from .concordance_declarations import AGGREGATE_PASSTHROUGH_REBINDING

            scope = function_scope_of(callee)
            rebinding_page = book.page(AGGREGATE_PASSTHROUGH_REBINDING)
            originals = tuple(
                int(row[1]) for row in rebinding_page.rows()
                if isinstance(row, tuple) and len(row) == 2
                and row[0] == scope
                and isinstance(fact := rebinding_page.latest(row), tuple)
                and len(fact) == 4
                and int(fact[0]) == int(physical.id)
            )
            if len(originals) != 1:
                return physical, None
            callee_id = originals[0]
        caller_id = callee_id
        row = (function_scope_of(callee), callee.name, int(caller_id))
        reshape = book.latest_ref(TENSOR_RUNTIME_RESHAPE_VALIDITY, row)
        unsqueeze = book.latest_ref(TENSOR_RUNTIME_VIEW_GEOMETRY, row)
        if reshape is not None and unsqueeze is not None:
            raise ValueError("one call output has two runtime view geometries")
        proof = reshape or unsqueeze
        if proof is None:
            return physical, static_view_proof(callee, caller_id, physical)
        source_id = int(book.page(proof.page).cell(
            proof.row, proof.column,
        )[1] if unsqueeze is not None else book.page(proof.page).cell(
            proof.row, proof.column,
        )[0])
        seen = {int(caller_id)}
        while source_id != int(physical.id):
            if source_id in seen:
                raise ValueError("cyclic runtime view source identity")
            seen.add(source_id)
            parent_row = (function_scope_of(callee), callee.name, source_id)
            parent = (
                book.latest_ref(TENSOR_RUNTIME_RESHAPE_VALIDITY, parent_row)
                or book.latest_ref(TENSOR_RUNTIME_VIEW_GEOMETRY, parent_row)
            )
            if parent is None:
                raise ValueError("runtime view has no exact physical Ret chain")
            parent_fact = book.page(parent.page).cell(
                parent.row, parent.column,
            )
            source_id = int(
                parent_fact[1] if parent.page == TENSOR_RUNTIME_VIEW_GEOMETRY
                else parent_fact[0]
            )
        return physical, proof

    def source_record(callee, source, view_proof):
        if view_proof is None:
            return (_recorded_type(callee, source),
                    _posted_physical(callee, source),
                    _value_cells((callee, source))[0])
        from .structural_concordance import function_value_structure
        structure, cell = function_value_structure(
            callee, int(view_proof.row[-1]),
        )
        physical = {}
        if structure.declared_storage is not None:
            physical['storage'] = structure.declared_storage
        if structure.rank is not None:
            physical['rank'] = structure.rank
        if structure.arena:
            physical['arena'] = True
        return ((structure.dtype, structure.shape, source.device,
                 structure.physical_dtype), physical, cell)

    def bindings():
        book = current_identity_book()
        for caller in functions.values():
            if accepted_ssa_component(caller):
                continue
            values = function_values(caller)
            instructions = [item for block in caller.blocks.values() for item in block.instrs]
            # Repeated region calls can retain semantic output_ids while the
            # loop's next-iteration Load owns a fresh physical result identity.
            # Follow the actual aggregate/pointer objects to settle every
            # projection instead of typing only the first semantic slot.
            projections = {}
            pointer_origins = {}
            aggregate_calls = {
                id(item.res): item
                for item in instructions
                if item.op == 'Call' and item.res is not None
            }
            for item in instructions:
                if item.op == 'GetElementPtr' and item.res is not None and item.args:
                    position = (item.attributes or {}).get('source_output_id')
                    if position is not None:
                        position = ('source', int(position))
                    if position is None:
                        position = (item.attributes or {}).get('aggregate_index')
                    if position is not None:
                        pointer_origins[id(item.res)] = (id(item.args[0]), position)
            for item in instructions:
                if item.op == 'Load' and item.res is not None and item.args:
                    if (item.attributes or {}).get('source_owned_carrier'):
                        # Program: make(count) returns an owned tensor.  Its
                        # aggregate field zero has a semantic int64 Load and
                        # a distinct ptr Load for the inherited data arena.
                        # The old projection scan typed both from the tensor
                        # Ret, turning the booked ptr carrier into int64.
                        scope = function_scope_of(caller)
                        page = book.page(TENSOR_SOURCE_OWNED_RETURN)
                        origin = pointer_origins.get(id(item.args[0]))
                        call = None if origin is None else aggregate_calls.get(origin[0])
                        outputs = () if call is None else tuple(call.attributes.get('output_ids', ()))
                        positions = () if call is None else tuple(call.attributes.get('output_positions', ()))
                        if origin is None:
                            logical_id = None
                        elif isinstance(origin[1], tuple) and origin[1][0] == 'source':
                            logical_id = origin[1][1]
                        elif len(outputs) == len(positions) and positions.count(origin[1]) == 1:
                            logical_id = outputs[positions.index(origin[1])]
                        else:
                            logical_id = None
                        carrier_rows = tuple(
                            row for row in page.rows()
                            if (
                                row[1] == caller.name
                                and row[0] == scope
                                and call is not None
                                and int(row[2]) == int(call.res.id)
                                and str(call.attributes.get('callee')) == row[3]
                                and logical_id == int(page.latest(row)[4])
                                and int(page.latest(row)[2]) == int(item.res.id)
                            ) or (
                                row[3] == caller.name
                                and call is not None
                                and logical_id == int(row[4])
                                and int(page.latest(row)[0]) == int(item.res.id)
                            )
                        )
                        if (
                            not carrier_rows
                            or str(item.res.dtype) != 'ptr'
                            or _row_physical(caller, item.res).get('physical_dtype') != 'ptr'
                            or call is None
                            or logical_id not in outputs
                        ):
                            raise ValueError(
                                'source-owned aggregate carrier lacks exact ptr receipt'
                            )
                        continue
                    origin = pointer_origins.get(id(item.args[0]))
                    if origin is not None:
                        projections.setdefault(origin[0], []).append((origin[1], item.res))
            for block in caller.blocks.values():
                for instruction in block.instrs:
                    if (instruction.op not in {'Call', 'call'}
                            or instruction.attributes.get('result_convention') != 'ssa.aggregate'):
                        if instruction.op in {'Call', 'call'} and instruction.res is not None:
                            callee = functions.get(str(instruction.attributes.get('callee', '')))
                            if callee is not None:
                                outputs = tuple(emit_outputs(callee.name, callee))
                                if len(outputs) == 1:
                                    # Program: an entry calling linalg
                                    # ``solve``, one non-aggregate result
                                    # whose Ret carrier (58, (2, 1)) stands
                                    # for the squeezed semantic output (60,
                                    # (2,)).  Wrong record: this edge was
                                    # yielded with no view proof, so the
                                    # result was typed from the carrier while
                                    # an aggregate call's projections are read
                                    # through ``semantic_view_output``.  Rule:
                                    # one call output is one call output,
                                    # single or aggregate -- it is read
                                    # through the same callee-view reader.
                                    callee_id = callee_view_ids(
                                        caller, callee, instruction,
                                        (int(instruction.res.id),),
                                    )[0]
                                    source, proof = semantic_view_output(
                                        callee, callee_id, outputs[0],
                                    )
                                    yield caller, instruction.res, callee, source, proof
                        continue
                    callee = functions.get(str(instruction.attributes.get('callee', '')))
                    ids = tuple(map(int, instruction.attributes.get('output_ids', ())))
                    if callee is None or not ids:
                        continue
                    outputs = tuple(emit_outputs(callee.name, callee))
                    positions = tuple(map(
                        int,
                        instruction.attributes.get("output_positions", ()),
                    ))
                    selected = tuple(map(int, instruction.attributes.get('callee_output_ids', ())))
                    slot_of_position = {
                        int(position): slot for slot, position in enumerate(positions)
                    }
                    if positions:
                        # The linker correlates caller aggregate members with
                        # the callee's physical Ret ABI by position.  That is
                        # stronger than numeric identity: caller/callee SSA
                        # ids are function-local, and a callee output may be
                        # collision-freshened after its source-level result
                        # binding was recorded.  Looking up the old semantic
                        # ids then skips type settlement entirely (a matmul
                        # weight gradient whose id matched a helper-local
                        # integer constant was exposed as a scalar).  Preserve
                        # the exact positional contract the linker proved.
                        if (
                            len(positions) != len(ids)
                            or any(
                                position < 0 or position >= len(outputs)
                                for position in positions
                            )
                        ):
                            continue
                        outputs = tuple(outputs[position] for position in positions)
                    elif selected:
                        by_id = {int(value.id): value for value in outputs}
                        if len(selected) != len(ids) or any(value_id not in by_id for value_id in selected):
                            continue
                        outputs = tuple(by_id[value_id] for value_id in selected)
                    elif len(ids) != len(outputs):
                        continue
                    output_pairs = tuple(
                        semantic_view_output(callee, callee_id, source)
                        for callee_id, source in zip(
                            callee_view_ids(caller, callee, instruction, ids),
                            outputs,
                        )
                    )
                    # A per-arm region call (``union_arm_dispatch``) types
                    # its own loads; the joined id is the merge of every
                    # arm's, not this callee's output.
                    for value_id, (source, proof) in zip(ids, output_pairs):
                        if value_id in values and not instruction.attributes.get(
                            'union_arm_dispatch'
                        ):
                            yield caller, values[value_id], callee, source, proof
                    for position, target in projections.get(id(instruction.res), ()):
                        if isinstance(position, tuple):
                            # source_output_id names the caller's semantic
                            # output. Original aggregate indices may have gaps
                            # after dead output removal; the call's explicit
                            # caller/callee correspondence is authoritative.
                            candidates = [pair for value_id, pair in zip(ids, output_pairs)
                                          if value_id == position[1]]
                            if len(candidates) != 1:
                                continue
                            source, proof = candidates[0]
                        elif isinstance(position, int):
                            # ``aggregate_index`` is the PHYSICAL Ret ABI
                            # slot.  When the linker declares
                            # ``output_positions`` the outputs above were
                            # selected by them, so the slot reaches its pair
                            # through that declaration, never by indexing the
                            # selected list.  Program: late_record_alias_frame,
                            # make_metrics's 26 outputs; aggregate
                            # reconciliation retired the two dead ones and
                            # kept positions 2..25.  Wrong record: the Load at
                            # slot 2 (max_flux, Ret value 1, float64) read the
                            # selected list's third pair (Ret slot 4, a bool),
                            # so two writers claimed one field.
                            slot = (
                                slot_of_position.get(position) if positions
                                else position
                            )
                            if slot is None or not 0 <= slot < len(output_pairs):
                                continue
                            source, proof = output_pairs[slot]
                        else:
                            continue
                        yield caller, target, callee, source, proof

        # A planned numerical region is a separate repository function, but
        # its ``source_region_integral`` records each capture as the owner's
        # exact source value identity.  Call-result linking can settle that
        # owner value after the region was carved.  Carry the settled physical
        # type across this recorded capture edge so the region formal and its
        # consumers do not retain the provisional float default.
        for region in functions.values():
            if accepted_ssa_component(region):
                continue
            integral = dict(
                (region.metadata or {}).get("source_region_integral") or {}
            )
            owner = functions.get(str(integral.get("owner") or ""))
            if owner is None:
                continue
            capture_ids = set(map(
                int, integral.get("capture_value_ids") or ()
            ))
            if not capture_ids:
                continue
            owner_values = function_values(owner)
            # Program: a returned record's field read (``m.err``) captured
            # into a region.  ``capture_value_ids`` were cut with the region
            # (the GetAttr projection id, e.g. 17); the record-projection
            # repair later rebinds that projection to the returned-record
            # resident (e.g. ...018) and posts PLANNING_VALUE
            # (owner scope, projection id) -> resident.  Wrong record: the
            # metadata capture id is no longer a value of the owner, so
            # ``owner_values.get(capture_id)`` found nothing and the formal kept
            # its cut-time dtype while the actual was the settled bool/int.
            # Rule: the capture id is resolved through the posted planning
            # value row; no row means the capture id is the resident.
            planning_page = book.page(PLANNING_VALUE)
            for target in region.args:
                value_id = int(target.id)
                if value_id not in capture_ids:
                    continue
                row = (str(owner.name), value_id)
                resident_id = planning_page.latest(row)
                source = owner_values.get(
                    value_id if resident_id is None else int(resident_id)
                )
                if source is None:
                    continue
                planning_cell = book.latest_ref(PLANNING_VALUE, row)
                if planning_cell is not None:
                    capture_planning_cells[id(target)] = (planning_cell,)
                yield region, target, owner, source, None

    exact_values = set()
    # Rule (bounded_fixed_point.py): every ``while changed:`` compiler loop
    # ends by construction.  Program: tests/test_process_graph_function_linking
    # late_record_result_rebinds_aliased_fields_in_following_call_frame.
    # Wrong record: this loop had no guard; one call result was published
    # bool by its call edge and float64 by another writer every round, so
    # ``changed`` never cleared and the loop ran 412 CPU minutes (16,031
    # rounds) with each post rescanning a growing history.  The state is
    # every value this loop has decided, with the type it holds now and the
    # priority of its retained ledger decision: a flip between two writers
    # revisits a completed state and is refused naming the ids, instead of
    # spinning.
    from .bounded_fixed_point import BoundedFixedPoint, bound_for

    published = {}
    settle_guard = BoundedFixedPoint(
        "call-result-type-settlement",
        bound_for(
            "abi", functions=len(functions),
            call_operands=sum(
                1 for function in functions.values()
                for block in function.blocks.values()
                for item in block.instrs
                if item.op in {'Call', 'call', 'Load'} and item.res is not None
            ),
        ),
        scope=("whole-program",), state=(),
    )
    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1
        changed_ids = []
        # Indexed's element type and the call result that publishes it are
        # one connected type constraint, not two unrelated late passes.
        # The compiler heap micro-test settled its int64 base after region
        # carving but still returned float64 views of those integer bytes.
        # Resolve this exact address edge here, then let the existing call
        # edges carry the strengthened proof into the caller in this same
        # fixed point. Raw opaque-pointer Loads keep their declared type.
        for owner in functions.values():
            if accepted_ssa_component(owner):
                continue
            instructions = [item for block in owner.blocks.values() for item in block.instrs]
            addresses = {
                int(item.res.id): item.args[0]
                for item in instructions
                if item.op == 'GetElementPtr' and item.res is not None and item.args
            }
            for item in instructions:
                if (item.op != 'Load' or item.res is None or not item.args
                        or item.attributes.get('lowered_from') not in {'Indexed', 'gather'}):
                    continue
                base = addresses.get(int(item.args[0].id))
                if base is None:
                    continue
                base_type = _recorded_type(owner, base)
                if base_type[0] in {None, '', 'unknown', 'ptr', 'ssa.aggregate'}:
                    continue
                target = item.res
                proposal = (base_type[0], _recorded_type(owner, target)[1],
                            base_type[2], base_type[3])
                identity = (owner.name, int(target.id))
                source_cells = _value_cells((owner, base), (owner, target))
                ledger.propose(
                    identity, 'addressed_element',
                    (owner.name, int(base.id), int(item.args[0].id), proposal),
                    before=_type(target), after=proposal,
                    sources=source_cells, revision_source=source_cells[0],
                )
                winner = ledger.incumbent_target(identity)
                if _publish_type(owner, target, winner, ledger.decision_cell(identity)):
                    changed = True
                    changed_ids.append(identity)
                published[identity] = (_type(target), ledger.incumbent_priority(identity))
                # Rule: accounting is a view of the posted winner.  Program:
                # an addressed element whose winner posted no physical dtype.
                # Wrong record: the base's accounting dtype was copied onto
                # the target with no row behind it.  Rule: only the target's
                # posted row is mirrored.
                posted_target = _row_physical(owner, target)
                if posted_target.get('physical_dtype'):
                    target.accounting = {**dict(target.accounting or {}),
                        'physical_dtype': posted_target['physical_dtype'],
                        'physical_dtype_provenance': ('addressed_element', owner.name, int(base.id))}
        for caller, target, callee, source, view_proof in bindings():
            # Imported bodies remain immutable. Their exact producer proof
            # crosses through the book's digest-qualified import edge; it is
            # now usable evidence for this caller, not a foreign local Ref.
            source_type, source_physical, source_cell = source_record(
                callee, source, view_proof,
            )
            if source_type[0] in {None, '', 'unknown'} and not source_type[1] and source_type[2] is None:
                continue
            # Rule: a call edge's type is a PROPOSAL to the ledger, decided
            # with every other claim on the same value (rules above:
            # callee_output 2, physical_storage / addressed_element 3), and
            # the resident takes the ledger's incumbent.  Program:
            # late_record_result_rebinds_aliased_fields_in_following_call_frame.
            # Wrong record: bd7e7d05 replaced this proposal with a direct
            # publish of the callee's type, so the edge and the
            # addressed_element rule each wrote the same record-field Loads
            # every round (bool, then float64) and the fixed point never
            # settled; the guard refused it as a repeated state.
            identity = (caller.name, int(target.id))
            source_priority = ledger.incumbent_priority((callee.name, int(source.id))) or 1
            rule = 'physical_storage' if source_priority == 3 else 'callee_output'
            previous_priority = ledger.incumbent_priority(identity)
            source_cells = _value_cells((callee, source), (caller, target))
            accepted = ledger.propose(
                identity, rule, (callee.name, int(source.id), source_type),
                before=_recorded_type(caller, target), after=source_type,
                sources=(source_cell, *source_cells[1:])
                + capture_planning_cells.get(id(target), ()) + tuple(
                    cell for cell in (
                        ledger.decision_cell((callee.name, int(source.id))),
                        view_proof,
                    ) if cell is not None
                ),
                revision_source=source_cell,
            )
            winner = ledger.incumbent_target(identity)
            if accepted:
                carried_physical[identity] = source_physical
            if _publish_type(caller, target, winner, ledger.decision_cell(identity),
                             carried_physical.get(identity),
                             () if view_proof is None else (view_proof,)):
                changed = True
                changed_ids.append(identity)
            if ledger.incumbent_priority(identity) != previous_priority:
                changed = True
                changed_ids.append(identity)
            # The guard's state is the value's type AND its retained decision:
            # a round that only changes the decision is progress.
            published[identity] = (_type(target), ledger.incumbent_priority(identity))
            if not (accepted or winner == source_type):
                # A rejected proposal: the incumbent need not have a callee
                # origin, and only an accepted or equal binding lets
                # consumers propagate one.
                continue
            target.accounting = {**dict(target.accounting or {}),
                'ssa_call_result_from': (
                    callee.name,
                    # The semantic view's type comes from view_proof above;
                    # the call's physical storage origin is still its exact
                    # Ret carrier. Root reshape output 5 aliases region 0
                    # carrier 0; naming logical view 5 here made the C
                    # origin walk cycle 5 -> 5 instead of reaching input 0.
                    int(source.id),
                )}
            # Rule: accounting is a view of the target's posted row; a
            # source's accounting dtype with no row behind it is not
            # copied onto the target.
            physical_dtype = _row_physical(caller, target).get('physical_dtype')
            if physical_dtype is not None and previous_priority != 3:
                target.accounting['physical_dtype'] = physical_dtype
                target.accounting['physical_dtype_provenance'] = (
                    'callee_output', callee.name,
                    int(source.id))
            exact_values.add(id(target))
        # Late physical carriage, inside this fixed point.  Program:
        # tests/native_semantics_corpus/c777_bit_xor_then_mod_tuple_return.py
        # (``first_high, first_low = fnv_step(...)`` re-bound in a while loop).
        # Wrong record: the loop-header Phis were minted while the unpacked
        # call results still had no physical dtype; this loop settled the call
        # results later, but nothing carried that settlement onward, so the
        # Phis and the specialized callee's formals they feed kept
        # ``missing_physical_dtype`` and C emission refused
        # (``scalar-physical-layout-unproven``).  Rule (the ``_phi_physical``
        # rule, applied late): a Phi, or a callee formal, with no posted
        # physical dtype takes the physical fields that every incoming row
        # (every call site's actual) has posted and agrees on, with the same
        # dtype and no contradicting posted storage or rank.  A disagreement
        # or any unposted incoming row leaves it untouched.
        # Wrong record (review 005d7a18, comment 1605): a carry set
        # ``changed`` without moving ``published``, so a round whose only
        # progress was a carry handed ``settle_guard.round`` a state it had
        # already seen and the guard refused (period 1).  Rule: each carry
        # is recorded in ``changed_ids`` and ``published``; a target is
        # carried at most once, so the state only grows.
        from .concordance_declarations import FRAME_LINK
        from .ssa_record_return_state import publish_ssa_value_type

        def agreed_physical(target_function, target, pairs):
            if not pairs or any(not hasattr(value, 'id') for _f, value in pairs):
                return None
            if any(str(value.dtype) != str(target.dtype) for _f, value in pairs):
                return None
            rows = [_row_physical(owner, value) for owner, value in pairs]
            if not all(row.get('physical_dtype') for row in rows):
                return None
            layouts = {
                (row.get('physical_dtype'), row.get('storage'), row.get('rank'))
                for row in rows
            }
            if len(layouts) != 1:
                return None
            physical_dtype, storage, rank = next(iter(layouts))
            own = _row_physical(target_function, target)
            if own.get('storage') not in {None, storage}:
                return None
            if own.get('rank') not in {None, rank}:
                return None
            return {'physical_dtype': physical_dtype, 'storage': storage, 'rank': rank}

        def carry_physical(target_function, target, pairs):
            if _row_physical(target_function, target).get('physical_dtype'):
                return False
            physical = agreed_physical(target_function, target, pairs)
            if physical is None:
                return False
            carried = (str(target_function.name), 'physical-carry', int(target.id))
            changed_ids.append(carried)
            published[carried] = (
                physical['physical_dtype'], physical['storage'], physical['rank'],
            )
            publish_ssa_value_type(
                target_function, target, dtype=target.dtype,
                shape=tuple(target.shape), stage=FRAME_LINK,
                sources=_value_cells(*pairs), physical=physical,
            )
            return True

        call_sites = {}
        for owner in functions.values():
            for block in owner.blocks.values():
                for instruction in block.instrs:
                    if instruction.op in {'Call', 'call'}:
                        callee = functions.get(str(instruction.attributes.get('callee') or ''))
                        if callee is not None and not accepted_ssa_component(callee):
                            call_sites.setdefault(callee.name, []).append((owner, instruction))
                    if (instruction.op == 'Phi' and instruction.res is not None
                            and not accepted_ssa_component(owner)):
                        if carry_physical(owner, instruction.res, [
                                (owner, value) for value in instruction.args]):
                            changed = True
        for callee_name, calls in call_sites.items():
            callee = functions[callee_name]
            # As in the settled-call-value loop: a call whose actuals were not
            # realigned to the formals is no positional correspondence.
            if any(len(call.args) != len(callee.args) for _owner, call in calls):
                continue
            for position, formal in enumerate(callee.args):
                if carry_physical(callee, formal, [
                        (owner, call.args[position]) for owner, call in calls]):
                    changed = True
        changed = settle_guard.round(
            changed, changed_ids=changed_ids,
            state=tuple(sorted(published.items(), key=repr)),
        )

    _refresh_scope_occurrences(functions)
    conflicts = tuple(dict(caller=caller.name, value_id=int(target.id),
        retained=_type(target)[:3], retained_storage=_storage_type(target),
        retained_recorded=_recorded_type(caller, target),
        retained_physical=_row_physical(caller, target),
        callee=callee.name, callee_value_id=int(source.id),
        proposed=_type(source)[:3], proposed_storage=_storage_type(source),
        proposed_recorded=_recorded_type(callee, source),
        proposed_physical=_row_physical(callee, source))
        for caller, target, callee, source, view_proof in bindings()
        if source_record(callee, source, view_proof)[0][0]
        not in {None, '', 'unknown'}
        and not equivalent_physical_layout(
            ((source_record(callee, source, view_proof)[0][3]
              or source_record(callee, source, view_proof)[0][0]),
             source_record(callee, source, view_proof)[0][1],
             source_record(callee, source, view_proof)[0][2]),
            _recorded_storage_type(caller, target),
        )
        and not (
            source_record(callee, source, view_proof)[0][:3]
            == _recorded_type(caller, target)[:3]
            and source_record(callee, source, view_proof)[0][3] is None
        ))
    return exact_values, ledger.events, conflicts, rounds
