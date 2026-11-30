"""Transfer a child's owned bytes only through an exact direct source return."""
from .concordance_declarations import (
    CALL_RECORD, CANONICAL_VALUE, FORWARDED_LOCAL_BYTES_RETURN, PUBLIC_OWNED_SEQUENCE_RETURN,
    RESULT_STORAGE_BINDING, RETURN_SITE_SLOT, SEQUENCE_DESCRIPTOR, SHELL_HANDOFF,
    SOURCE_CALL_RESULT_IDENTITY, ForwardedLocalBytesReturn, PublicOwnedSequenceReturn,
)
from .frame_identity_book import _frame_register_sequence
from .identity_concordance import Derived, Mode
from .source_local_bytearray_return import _current_source, _sources as leaf_sources
from .source_owned_record_projection import public_source_entry
from .ssa_record_return_state import map_sequence_descriptor, ssa_value_identity_cell


def _sources(fact):
    return tuple(dict.fromkeys((fact.entry_cell, fact.call_record, fact.call_identity,
        fact.return_slot, *fact.callee_evidence, *fact.frame_members, fact.descriptor_cell,
        fact.owner_cell)))


def _candidate(module, name, data_id):
    function = module.functions.get(name)
    table = module.sequence_tables.get(name)
    if function is None or table is None:
        return None
    arguments = {value.id: value for value in function.args}
    if data_id not in arguments or not (arguments[data_id].accounting or {}).get("heap_element_dtype"):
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
    if call.res is None or call.res.id != result_id:
        return None
    source_call = book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, (entry[1].source_definition_cell.row, site))
    if source_call is None or book.page(source_call.page).cell(source_call.row, source_call.column) != (
            record.callee_reference, "builtins.bytes", 1):
        return None
    operands = [p for p, _ in book.edges_into(source_call) if p.page == CANONICAL_VALUE]
    if len(operands) != 1:
        return None
    slots = [book.latest_ref(RETURN_SITE_SLOT, row) for row in book.page(RETURN_SITE_SLOT).rows()
             if row[-1] == 0 and book.page(RETURN_SITE_SLOT).latest(row) == operands[0]]
    if len(slots) != 1:
        return None
    leaf = _current_source(module, child, child_id, call_authority=call_cell)
    if leaf is None:
        return None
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
        if binding is None or value is None or actual not in arguments:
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
    for i in instructions:
        used = relevant.intersection(v.id for v in i.args)
        if not used or i is call or (i.op == "Ret" and not i.attributes.get("fault_exit")):
            continue
        if i.op == "Load" and used == {mapped.length_address_id}:
            continue
        return None
    owner = ssa_value_identity_cell(function, mapped.heap_owner_value_id, book=book)
    if ((arguments[data_id].accounting or {}).get("heap_owner_value_id") != mapped.heap_owner_value_id
            or not (arguments[mapped.heap_owner_value_id].accounting or {}).get("heap_owner")):
        return None
    return mapped, (entry[0], call_cell, source_call, slots[0], leaf_sources(leaf), tuple(member_cells)), owner


def validated_public_return(module, public):
    name, data_id = public.row
    result = _candidate(module, name, data_id)
    if result is None:
        return None
    mapped, inputs, owner = result
    table = module.sequence_tables[name]
    book = table.book
    desc = book.latest_ref(SEQUENCE_DESCRIPTOR, (table.owner, data_id))
    source = book.latest_ref(FORWARDED_LOCAL_BYTES_RETURN, public.row)
    if desc is None or source is None or table.sequences.get(data_id) != mapped:
        return None
    descriptor_causes = {p for p, _ in book.edges_into(desc)}
    if not {inputs[1], *inputs[4], *inputs[5]}.issubset(descriptor_causes):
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
        result = _candidate(module, *row)
        if result is None:
            continue
        mapped, inputs, owner = result
        table = module.sequence_tables[name]
        incumbent = table.sequences.get(row[1])
        if incumbent is not None and incumbent != mapped:
            continue
        proof = (inputs[1], *inputs[4], *inputs[5])
        if incumbent is None:
            _frame_register_sequence(module.functions[name], table, mapped, *proof, stage=SHELL_HANDOFF)
        desc = book.latest_ref(SEQUENCE_DESCRIPTOR, (table.owner, row[1]))
        if desc is None or not set(proof).issubset({p for p, _ in book.edges_into(desc)}):
            continue
        fact = ForwardedLocalBytesReturn(*inputs, desc, owner)
        page = book.registry.declare_page(FORWARDED_LOCAL_BYTES_RETURN.name,
                                          FORWARDED_LOCAL_BYTES_RETURN.row_fields, ForwardedLocalBytesReturn)
        source = book.post(page, row, fact, stage=SHELL_HANDOFF,
                           provenance=Derived(_sources(fact)), mode=Mode.CONCORD)
        public = book.post(PUBLIC_OWNED_SEQUENCE_RETURN, row, PublicOwnedSequenceReturn(source, desc, owner),
                           stage=SHELL_HANDOFF, provenance=Derived((source, desc, owner)), mode=Mode.CONCORD)
        if validated_public_return(module, public) is None:
            raise ValueError("forwarded owned bytes lost their source or linked frame")
