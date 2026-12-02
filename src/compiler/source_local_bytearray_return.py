"""Validate the local bytearray birth, all uses and the sole bytes materialization."""
from .concordance_declarations import (
    CANONICAL_VALUE, LOCAL_BYTEARRAY_RETURN, PROCESS_GRAPH_OPERANDS, PUBLIC_OWNED_SEQUENCE_RETURN,
    RETURN_SITE_SLOT, SHELL_HANDOFF, LocalBytearrayReturn, PublicOwnedSequenceReturn,
)
from .identity_concordance import Derived, Mode
from .source_owned_record_projection import public_source_entry
from .source_owned_record_writes import local_bytearray_writes
from .source_sequence_lifetime import _builtin_call, _fact, _same_origin, validated_sequence_lifetime
from .source_sequence_selection import sequence_selection


def _current_source(module, name, sid, *, call_authority=None):
    """Return local producer evidence under a public entry or its checked caller record."""
    if call_authority is not None:
        from .concordance_declarations import CALL_RECORD
        if call_authority.page != CALL_RECORD:
            return None
    function = module.functions.get(name)
    table = module.sequence_tables.get(name)
    if function is None or table is None:
        return None
    descriptor = table.sequences.get(sid)
    if descriptor is None or tuple(descriptor.column_dtypes) != ("int64",) or descriptor.heap_owner_value_id is None:
        return None
    views = [record for record in function.metadata.get("extraction_materializations", ())
             if record.get("source_sequence_id") == sid and record.get("lowering") == "immutable-local-sequence-view"
             and record.get("extraction_identity") == "builtins.bytes"]
    if len(views) != 1:
        return None
    returns = [tuple(int(v.id) for v in op.args) for block in function.blocks.values() for op in block.instrs
               if op.op == "Ret" and not op.attributes.get("fault_exit")]
    if returns != [(sid,)]:
        return None
    entry = (call_authority,) if call_authority is not None else public_source_entry(module, name)
    selected = sequence_selection(module, name, sid)
    if entry is None or selected is None or selected.arms:
        return None
    lifetime = validated_sequence_lifetime(module, name, sid)
    if lifetime is None:
        return None
    life_cell, life = lifetime
    book, birth = table.book, life.source_cell
    if not _builtin_call(book, birth, "builtins.bytearray"):
        return None
    # Only the exact authored append effects may use the new arena before its
    # single immutable return. Any additional reader, alias escape or mutable
    # publication refuses, even if the lowerer discarded that use.
    effects = {op.attributes.get("source_effect_node_id") for block in function.blocks.values() for op in block.instrs
               if op.op == "Call" and op.attributes.get("ssa_sequence_operation") == "append"
               and op.attributes.get("sequence_id") == sid}
    uses, appended, conversions = [], set(), []
    for row in book.page(PROCESS_GRAPH_OPERANDS).rows():
        if row[0] != birth.row[0]:
            continue
        operands = book.latest_ref(PROCESS_GRAPH_OPERANDS, row)
        values = _fact(book, operands)
        roles = [role for arg, role in values if arg.page == CANONICAL_VALUE and _same_origin(book, arg, birth)]
        if not roles:
            continue
        caller = book.latest_ref(CANONICAL_VALUE, row)
        if roles == ["operand"] and row[-1] in effects and _builtin_call(book, caller, "builtins.bytearray.append"):
            appended.add(row[-1])
        elif (roles == ["arg:0"] and {role for _, role in values} == {"arg:0", "callee"}
              and len(values) == 2 and row[-1] == views[0]["source_node_id"] and _builtin_call(book, caller, "builtins.bytes")):
            conversions.append(caller)
        else:
            return None
        uses.extend((caller, operands))
    if appended != effects or len(conversions) != 1:
        return None
    conversion = conversions[0]
    slots = []
    for row in book.page(RETURN_SITE_SLOT).rows():
        slot = book.latest_ref(RETURN_SITE_SLOT, row)
        target = _fact(book, slot)
        if row[-1] == 0 and target.page == CANONICAL_VALUE and _same_origin(book, target, conversion):
            slots.append(slot)
    # A named immutable snapshot returns through its bound name. The lowerer
    # publishes this local view only after its last-write guard accepts the
    # snapshot; the return slot must still resolve to this exact conversion.
    if len(slots) != 1:
        return None
    writers = local_bytearray_writes(module, name, sid)
    if writers is None:
        return None
    return LocalBytearrayReturn(entry[0], life_cell, selected.descriptor_cell, life.owner_cell,
                               slots[0], conversion, tuple(sorted(uses, key=repr)), writers)


def _sources(fact):
    return (fact.entry_cell, fact.lifetime_cell, fact.descriptor_cell, fact.owner_cell, fact.return_slot,
            fact.materialization, *fact.source_uses, *fact.writer_cells)


def validated_public_return(module, cell):
    name, sid = cell.row
    book = module.metadata["identity_book"]
    expected = _current_source(module, name, sid)
    if expected is None or book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, cell.row) != cell:
        return None
    source = book.latest_ref(LOCAL_BYTEARRAY_RETURN, cell.row)
    if source is None or _fact(book, source) != expected:
        return None
    if {p for p, _ in book.edges_into(source)} != set(_sources(expected)):
        return None
    public = _fact(book, cell)
    if (public != PublicOwnedSequenceReturn(source, expected.descriptor_cell, expected.owner_cell)
            or {p for p, _ in book.edges_into(cell)} != {source, expected.descriptor_cell, expected.owner_cell}):
        return None
    return expected


def publish(module, outputs, exports):
    book = module.metadata["identity_book"]
    for name in dict.fromkeys(exports):
        results = tuple(outputs.get(name, ()))
        if len(results) != 1:
            continue
        sid = int(results[0].id)
        row = (name, sid)
        if book.latest_ref(PUBLIC_OWNED_SEQUENCE_RETURN, row) is not None:
            continue
        fact = _current_source(module, name, sid)
        if fact is None:
            continue
        proof_page = book.registry.declare_page(LOCAL_BYTEARRAY_RETURN.name, LOCAL_BYTEARRAY_RETURN.row_fields,
                                                LOCAL_BYTEARRAY_RETURN.fact_type)
        source = book.post(proof_page, row, fact, stage=SHELL_HANDOFF,
                           provenance=Derived(tuple(dict.fromkeys(_sources(fact)))), mode=Mode.CONCORD)
        public = PublicOwnedSequenceReturn(source, fact.descriptor_cell, fact.owner_cell)
        cell = book.post(PUBLIC_OWNED_SEQUENCE_RETURN, row, public, stage=SHELL_HANDOFF,
                         provenance=Derived((source, fact.descriptor_cell, fact.owner_cell)), mode=Mode.CONCORD)
        if validated_public_return(module, cell) is None:
            raise ValueError("local bytearray public result lost its closed source or ownership proof")
