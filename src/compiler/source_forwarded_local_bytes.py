"""Transfer a child's owned bytes only through an exact direct source return."""
from .concordance_declarations import (
    CALL_RECORD, CANONICAL_VALUE, FORWARDED_LOCAL_BYTES_RETURN, PUBLIC_OWNED_SEQUENCE_RETURN,
    RESULT_STORAGE_BINDING, RETURN_SITE_SLOT, SEQUENCE_DESCRIPTOR, SHELL_HANDOFF,
    SOURCE_ACTIVITY_SCOPE, SOURCE_CALL_RESULT_IDENTITY, SOURCE_OWNED_SEQUENCE_RETURN,
    ForwardedLocalBytesReturn, PublicOwnedSequenceReturn,
)
from .frame_identity_book import _argument_binding_ref, _frame_register_sequence
from .identity_concordance import ConcordanceRefusal, Derived, Mode
from .source_local_bytearray_return import _current_source, _sources as leaf_sources
from .source_owned_record_projection import public_source_entry
from .ssa_record_return_state import map_sequence_descriptor, ssa_value_identity_cell


def _sources(fact):
    return tuple(dict.fromkeys((fact.entry_cell, fact.call_record, fact.call_identity,
        fact.return_slot, *fact.callee_evidence, *fact.frame_members, fact.descriptor_cell,
        fact.owner_cell)))


def _complete_return_edge_copies(module, child, child_id, source):
    """Check each other authored bytes return's exact owned frame copy."""

    from .source_call_return_class import (
        has_multiple_live_return_sites, live_bytes_return_sites,
    )

    read_scope = source.return_slot_cell.row[0]
    book = module.sequence_tables[child].book
    if not has_multiple_live_return_sites(book, read_scope):
        return True
    callee_scope = book.page(SOURCE_ACTIVITY_SCOPE).latest((read_scope,))
    sites = live_bytes_return_sites(book, read_scope, callee_scope)
    if len(sites) < 2 or source.return_slot_cell not in {
            slot for slot, _returned, _class in sites}:
        return False
    function = module.functions[child]
    destination = module.sequence_tables[child].sequences.get(child_id)
    if destination is None or destination.heap_owner_value_id is None:
        return False
    destination_frame = (
        child_id, destination.length_address_id,
        destination.capacity_value_id, destination.heap_owner_value_id,
    )
    for slot, returned, _class in sites:
        if slot == source.return_slot_cell:
            continue
        source_id = int(returned.row[1])
        branches = tuple(
            (block, index) for block in function.blocks.values()
            for index, instruction in enumerate(block.instrs)
            if instruction.op == "Br"
            and instruction.attributes.get("source_control") == "return"
            and tuple(instruction.attributes.get(
                "return_source_value_ids", (),
            )) == (source_id,)
            and instruction.attributes.get("return_site_cell") == slot.row[1]
        )
        if len(branches) != 1:
            return False
        block, branch_index = branches[0]
        copies = tuple(
            (index, instruction)
            for index, instruction in enumerate(block.instrs[:branch_index])
            if instruction.op == "Call"
            and instruction.attributes.get("source_linked")
            and instruction.attributes.get("ssa_sequence_operation") == "replace"
            and instruction.attributes.get("sequence_id") == child_id
            and instruction.attributes.get(
                "return_edge_source_sequence_id"
            ) == source_id
        )
        if len(copies) != 1:
            return False
        copy_index, copy = copies[0]
        if (copy.attributes.get("callee") not in module.functions
                or len(copy.args) != 8
                or len(tuple(copy.attributes.get("callee_input_ids", ()))) != 8
                or tuple(value.id for value in copy.args[:4])
                != destination_frame
                or any(
                    instruction.attributes.get("ssa_sequence_operation")
                    and instruction.attributes.get("sequence_id") == child_id
                    for instruction in block.instrs[copy_index + 1:branch_index]
                )):
            return False
        source_calls = tuple(
            instruction for instruction in block.instrs[:copy_index]
            if instruction.op == "Call" and instruction.res is not None
            and instruction.attributes.get("source_linked")
            and instruction.attributes.get("semantic_result_id") == source_id
            and instruction.res is copy.args[4]
        )
        if len(source_calls) != 1:
            return False
        source_call, = source_calls
        records = tuple(
            record for record in module.call_table[child]
            if record.resolution == "native_call"
            and not record.unresolved_frame_value_ids
            and record.callsite_id == source_call.attributes.get("plan_callsite_id")
            and record.callee_symbol == source_call.attributes.get("callee")
            and len(record.result_bindings) == 1
            and record.result_bindings[0][1] == source_id
        )
        if len(records) != 1:
            return False
        record, = records
        source_child_id = record.result_bindings[0][0]
        source_table = module.sequence_tables.get(record.callee_symbol)
        source_descriptor = (None if source_table is None else
                             source_table.sequences.get(source_child_id))
        if (source_descriptor is None
                or source_descriptor.heap_owner_value_id is None):
            return False
        formals = tuple(source_call.attributes.get("callee_input_ids", ()))
        if len(formals) != len(source_call.args):
            return False
        actuals = dict(zip(formals, source_call.args, strict=True))
        source_frame = (
            *source_descriptor.column_value_ids,
            source_descriptor.length_address_id,
            source_descriptor.capacity_value_id,
            source_descriptor.heap_owner_value_id,
        )
        if (len(source_descriptor.column_value_ids) != 1
                or any(formal not in actuals for formal in source_frame)
                or any((formal, "caller_storage", actuals[formal].id)
                       not in record.frame_bindings
                       for formal in source_frame)
                or tuple(actuals[formal] for formal in source_frame)
                != tuple(copy.args[-4:])):
            return False
    return True


def _concat_leaf(module, child, child_id):
    from .identity_concordance import CorrelationTable
    book = module.sequence_tables[child].book
    public = book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, (child, child_id))
    if public is None:
        return ()
    fact = book.page(public.page).cell(public.row, public.column)
    if (not isinstance(fact, PublicOwnedSequenceReturn) or fact.source_cell.page != SOURCE_OWNED_SEQUENCE_RETURN
            or CorrelationTable._source_owned_sequence_return_findings(module)
            or CorrelationTable._public_owned_sequence_return_findings(module, rows=(public.row,))):
        return ()
    source = book.page(fact.source_cell.page).cell(
        fact.source_cell.row, fact.source_cell.column,
    )
    if not _complete_return_edge_copies(module, child, child_id, source):
        return ()
    returns = [tuple(v.id for v in i.args) for block in module.functions[child].blocks.values()
               for i in block.instrs if i.op == "Ret" and not i.attributes.get("fault_exit")]
    if returns != [(child_id,)]:
        return ()
    return public, fact.source_cell, fact.descriptor_cell, fact.owner_cell


def _direct_result_bookkeeping(function, call, descriptor):
    """Check the initializer and length synchronization of the sole direct call."""
    blocks = [b for b in function.blocks.values() if call in b.instrs]
    if len(blocks) != 1:
        return set()
    ops = blocks[0].instrs
    call_index = ops.index(call)
    zero = set()
    safe = set()
    for index, op in enumerate(ops[:call_index]):
        args = tuple(v.id for v in op.args)
        binding = op.attributes.get("binding")
        constant = op.attributes.get("value")
        if op.op == "Const" and not args and type(constant) is int and constant == 0:
            zero.add(op.res.id)
        elif (op.op == "Store" and binding == "ssa_call_result_sequence_capacity"
              and len(args) == 2 and args[0] in zero and args[1] == descriptor.capacity_value_id
              and op.attributes.get("sequence_id") == descriptor.sequence_id):
            safe.add(id(op))
        elif (op.op == "GetElementPtr" and binding == "ssa_local_sequence_length"
              and len(args) == 2 and args[0] == descriptor.length_address_id and args[1] in zero):
            uses = [i for b in function.blocks.values() for i in b.instrs
                    if any(v.id == op.res.id for v in i.args)]
            if len(uses) == 1 and index + 1 < call_index and uses[0] is ops[index + 1]:
                store = uses[0]
                if (store.op == "Store" and len(store.args) == 2 and store.args[0].id in zero
                        and store.args[1].id == op.res.id and store.attributes.get("binding") == "ssa_local_sequence_initialize"
                        and store.attributes.get("sequence_id") == descriptor.sequence_id):
                    safe.add(id(op))
    for load, store in zip(ops[call_index + 1:], ops[call_index + 2:]):
        if (load.op == "Load" and [v.id for v in load.args] == [descriptor.length_address_id]
                and store.op == "Store" and [v.id for v in store.args] == [load.res.id, descriptor.length_address_id]
                and load.attributes.get("binding") == store.attributes.get("binding") == "linked_sequence_result_length"):
            safe.add(id(store))
    return safe


def _candidate(module, name, data_id, *, prepare=False):
    function = module.functions.get(name)
    table = module.sequence_tables.get(name)
    if function is None or table is None:
        return None
    arguments = {value.id: value for value in function.args}
    if data_id not in arguments and not prepare:
        return None
    entry = public_source_entry(module, name)
    if entry is None:
        return None
    instructions = tuple(i for block in function.blocks.values() for i in block.instrs)
    returns = [tuple(v.id for v in i.args) for i in instructions if i.op == "Ret" and not i.attributes.get("fault_exit")]
    if returns != [(data_id,)]:
        return None
    calls = [i for i in instructions if i.op == "Call" and data_id in {v.id for v in i.args}]
    if len(calls) != 1:
        return None
    call, = calls
    site = call.attributes.get("plan_callsite_id")
    child = call.attributes.get("callee")
    book = table.book
    call_cell = book.latest_ref(CALL_RECORD, (module.call_table.owner, name))
    if call_cell is None:
        return None
    records = [record for record in book.page(CALL_RECORD).cell(call_cell.row, call_cell.column)
               if record.callee_symbol == child and record.caller == name and record.callsite_id == site
               and record.resolution == "native_call" and not record.unresolved_frame_value_ids]
    if len(records) != 1:
        return None
    record, = records
    if len(record.result_bindings) != 1:
        return None
    child_id, result_id = record.result_bindings[0]
    if call.res is None:
        return None
    frame_result = call.attributes.get("result_aliases_frame") and call.res.id == data_id
    if frame_result:
        from .ssa_record_return_state import frame_aliased_result_binding
        try:
            binding = frame_aliased_result_binding(
                call, module.functions[child], book=book, record=record,
            )
        except ConcordanceRefusal:
            return None
        if (binding[0] != child_id or binding[2] is not call.res
                or call.attributes.get("semantic_result_id") != result_id):
            return None
    elif call.res.id != result_id:
        return None
    source_call = book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, (entry[1].source_definition_cell.row, site))
    if source_call is None or book.page(source_call.page).cell(source_call.row, source_call.column) != (
            record.callee_reference, "builtins.bytes", 1):
        return None
    operands = [p for p, _ in book.edges_into(source_call) if p.page == CANONICAL_VALUE]
    if len(operands) > 1:
        # A reached result cites its caller Call and every proved callee
        # return. Only the caller Call owns this public return slot.
        operands = [p for p in operands if p.row[-1] == site and
                    book.page(SOURCE_ACTIVITY_SCOPE).latest((p.row[0],)) == source_call.row[0]]
    if len(operands) != 1:
        return None
    slots = [book.latest_ref(RETURN_SITE_SLOT, row) for row in book.page(RETURN_SITE_SLOT).rows()
             if row[-1] == 0 and book.page(RETURN_SITE_SLOT).latest(row) == operands[0]]
    if len(slots) != 1:
        return None
    leaf = _current_source(module, child, child_id, call_authority=call_cell)
    child_proof = leaf_sources(leaf) if leaf is not None else _concat_leaf(module, child, child_id)
    if not child_proof:
        return None
    data = arguments.get(data_id)
    if data is None:
        resident = table.sequences.get(data_id)
        if (not frame_result and (leaf is not None or resident is None
                                 or resident.heap_owner_value_id is None)):
            return None
        if (call.res.id != data_id
                or [i for i in instructions if i.res is not None and i.res.id == data_id] != [call]):
            return None
        data = call.res
    descriptor = module.sequence_tables[child].sequences[child_id]
    if descriptor.child_table_pool is not None:
        return None
    from ..transmogrifier.ssa import sequence_member_roles
    remap = {}
    member_cells = []
    formals = call.attributes.get("callee_input_ids", ())
    if len(formals) != len(call.args) or len(set(formals)) != len(formals):
        return None
    zipped = dict(zip(formals, (v.id for v in call.args)))
    for formal in sorted(sequence_member_roles(descriptor)):
        bindings = [v for f, kind, v in record.frame_bindings if f == formal and kind == "caller_storage"]
        if len(bindings) != 1 or zipped.get(formal) != bindings[0]:
            return None
        actual = bindings[0]
        binding = book.latest_ref(RESULT_STORAGE_BINDING, (name, site, formal, 0))
        value = ssa_value_identity_cell(function, actual, book=book)
        if value is None or (actual not in arguments and actual != data_id):
            return None
        if leaf is None:
            binding = _argument_binding_ref(book, child, formal, site, caller_symbol=name)
            child_value = ssa_value_identity_cell(module.functions[child], formal, book=book)
            if (binding is None or child_value is None
                    or book.page(binding.page).cell(binding.row, binding.column) != ("caller_storage", actual)
                    or {p for p, _ in book.edges_into(binding)} != {child_value, value}):
                return None
        else:
            if binding is None:
                return None
            stored = book.page(binding.page).cell(binding.row, binding.column)
            if getattr(stored, "page", None) != value.page or stored.row != value.row:
                return None
        remap[formal] = actual
        member_cells.extend((binding, value))
    if remap.get(child_id) != data_id or len(set(remap.values())) != len(remap):
        return None
    mapped = map_sequence_descriptor(descriptor, remap, sequence_id=data_id, child_table_pool=None)
    relevant = set(remap.values())
    bookkeeping = _direct_result_bookkeeping(function, call, mapped) if leaf is None else set()
    for i in instructions:
        used = relevant.intersection(v.id for v in i.args)
        if not used or i is call or id(i) in bookkeeping or (i.op == "Ret" and not i.attributes.get("fault_exit")):
            continue
        if i.op == "Load" and used == {mapped.length_address_id}:
            continue
        return None
    owner = ssa_value_identity_cell(function, mapped.heap_owner_value_id, book=book)
    if ((data.accounting or {}).get("heap_owner_value_id") != mapped.heap_owner_value_id
            or not (data.accounting or {}).get("heap_element_dtype")
            or (leaf is None and data.accounting["heap_element_dtype"] != mapped.column_dtypes[0])
            or not (arguments[mapped.heap_owner_value_id].accounting or {}).get("heap_owner")):
        return None
    return mapped, (entry[0], call_cell, source_call, slots[0], child_proof, tuple(member_cells)), owner, data


def _descriptor_sources(inputs):
    if inputs[4][0].page == PUBLIC_OWNED_SEQUENCE_RETURN:
        # An existing caller arena already names all of its exact SSA values.
        # Its links to the child are published in the forwarding receipt.
        return set(inputs[5][1::2])
    return {inputs[1], *inputs[4], *inputs[5]}


def validated_public_return(module, public):
    name, data_id = public.row
    result = _candidate(module, name, data_id)
    if result is None:
        return None
    mapped, inputs, owner, _ = result
    table = module.sequence_tables[name]
    book = table.book
    desc = book.latest_ref(SEQUENCE_DESCRIPTOR, (table.owner, data_id))
    source = book.latest_ref(FORWARDED_LOCAL_BYTES_RETURN, public.row)
    if desc is None or source is None or table.sequences.get(data_id) != mapped:
        return None
    descriptor_causes = {p for p, _ in book.edges_into(desc)}
    if not _descriptor_sources(inputs).issubset(descriptor_causes):
        return None
    expected = ForwardedLocalBytesReturn(*inputs, desc, owner)
    if (book.page(source.page).cell(source.row, source.column) != expected
            or {p for p, _ in book.edges_into(source)} != set(_sources(expected))
            or book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, public.row) != public
            or book.page(public.page).cell(public.row, public.column) != PublicOwnedSequenceReturn(source, desc, owner)
            or {p for p, _ in book.edges_into(public)} != {source, desc, owner}):
        return None
    return expected


def publish(module, outputs, exports):
    book = module.metadata["identity_book"]
    for name in dict.fromkeys(exports):
        results = tuple(outputs.get(name, ()))
        if len(results) != 1:
            continue
        row = (name, results[0].id)
        if book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, row) is not None:
            continue
        result = _candidate(module, *row, prepare=True)
        if result is None:
            continue
        mapped, inputs, owner, data = result
        table = module.sequence_tables[name]
        incumbent = table.sequences.get(row[1])
        if incumbent is not None and incumbent != mapped:
            continue
        proof = (inputs[1], *inputs[4], *inputs[5])
        if incumbent is None:
            _frame_register_sequence(module.functions[name], table, mapped, *proof, stage=SHELL_HANDOFF)
        desc = book.latest_ref(SEQUENCE_DESCRIPTOR, (table.owner, row[1]))
        if desc is None or not _descriptor_sources(inputs).issubset({p for p, _ in book.edges_into(desc)}):
            continue
        function = module.functions[name]
        if data.id not in {v.id for v in function.args}:
            function.args.append(data)
        fact = ForwardedLocalBytesReturn(*inputs, desc, owner)
        page = book.registry.declare_page(FORWARDED_LOCAL_BYTES_RETURN.name,
                                          FORWARDED_LOCAL_BYTES_RETURN.row_fields, ForwardedLocalBytesReturn)
        source = book.post(page, row, fact, stage=SHELL_HANDOFF,
                           provenance=Derived(_sources(fact)), mode=Mode.CONCORD)
        public = book.post(PUBLIC_OWNED_SEQUENCE_RETURN, row, PublicOwnedSequenceReturn(source, desc, owner),
                           stage=SHELL_HANDOFF, provenance=Derived((source, desc, owner)), mode=Mode.CONCORD)
        if validated_public_return(module, public) is None:
            raise ValueError("forwarded owned bytes lost their source or linked frame")
