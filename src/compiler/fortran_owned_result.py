"""The Fortran public heap-result boundary uses the repository's verified ports."""
import ctypes

from .ssa_storage_requirements import public_owned_sequence_returns


def single_result(module, name, outputs):
    """Admit only a whole, single immutable bytes result with exact source provenance."""
    if len(outputs) != 1:
        return None
    data_id = int(outputs[0].id)
    table = module.sequence_tables.get(name)
    if table is None or data_id not in table.sequences or table.sequences[data_id].heap_owner_value_id is None:
        return None
    matches = [record for record in module.functions[name].metadata.get("extraction_materializations", ())
               if record.get("source_sequence_id") == data_id
               and str(record.get("lowering", "")).startswith("immutable")
               and record.get("extraction_identity") == "builtins.bytes"]
    from .concordance_declarations import FORWARDED_LOCAL_BYTES_RETURN
    ports = public_owned_sequence_returns(module, name)
    if len(ports) != 1 or ports[0].data_id != data_id:
        return None
    if len(matches) == 1 or (not matches and ports[0].source_cell.page == FORWARDED_LOCAL_BYTES_RETURN):
        return ports[0]
    return None


def publish_release(entry, ports, procedure):
    """Address the existing Fortran packed frame by its published parameter order."""
    names = [parameter.name for parameter in entry.parameters]
    ids = (ports.data_id, ports.length_id, ports.capacity_id, ports.owner_id)
    data, length, capacity, owner = (names.index(f"t{value}") + 1 for value in ids)
    symbol = entry.symbol + "_release_owned_results"
    source = [
        f'  subroutine {procedure}(slots) bind(C, name="{symbol}")',
        "    use iso_c_binding",
        "    type(c_ptr), intent(in) :: slots(*)",
        "    type(c_ptr), pointer :: arena, column",
        "    integer(c_int64_t), pointer :: used, reserved",
        f"    call c_f_pointer(slots({owner}), arena)",
        f"    call c_f_pointer(slots({data}), column)",
        f"    call c_f_pointer(slots({length}), used)",
        f"    call c_f_pointer(slots({capacity}), reserved)",
        "    call turing_heap_release(arena)",
        "    column = c_null_ptr",
        "    used = 0_c_int64_t",
        "    reserved = 0_c_int64_t",
        f"  end subroutine {procedure}",
    ]
    return source, {"release_symbol": symbol, "ports": [*ids, ports.element_dtype]}


def bind_release(library, contract):
    release = getattr(library, contract["release_symbol"])
    release.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    release.restype = None
    return release


def validate_slot_indices(parameters, contract, sequence_id):
    """Bind a declared result only to four distinct, by-reference cells of the exact ABI types."""
    data, length, capacity, owner, dtype = contract["ports"]
    if data != sequence_id or len({data, length, capacity, owner}) != 4:
        raise ValueError("invalid owned sequence port identities")
    slots = {p["name"]: (index, p) for index, p in enumerate(parameters)}
    indices = []
    for value, kind in ((data, "c_void_p"), (length, "c_int64"), (capacity, "c_int64"), (owner, "c_void_p")):
        index, parameter = slots[f"t{value}"]
        if parameter["passing"] != "reference" or parameter["ctypes"] != kind:
            raise ValueError("owned sequence result disagrees with the published slot type")
        indices.append(index)
    return tuple(indices)


def copy_packed_result(contract, indices, packed, release):
    """The packed caller keeps all four physical cells alive until the common host copy completes."""
    import numpy as np
    from .runtime_abi import copy_owned_sequence_results

    ports = contract["ports"]
    try:
        raw = {}
        for value, slot, cell in zip(ports[:4], indices,
                                     (ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64, ctypes.c_size_t), strict=True):
            raw[value] = np.ctypeslib.as_array((cell * 1).from_address(packed[slot]))
        return copy_owned_sequence_results(raw, (ports,))[ports[0]]
    finally:
        release(packed)
