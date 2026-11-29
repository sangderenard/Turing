"""Packed Fortran heap result copies own their memory after native cleanup."""
import ctypes

import numpy as np
import pytest

from src.compiler import fortran_owned_result


def test_packed_result_releases_after_copy_and_after_failed_copy():
    contract = {"ports": [18, 12, 15, 9, "int64"]}
    parameters = [
        {"name": f"t{value}", "ctypes": kind, "passing": "reference"}
        for value, kind in ((9, "c_void_p"), (12, "c_int64"), (18, "c_void_p"), (15, "c_int64"))
    ]
    indices = fortran_owned_result.validate_slot_indices(parameters, contract, 18)
    arena = (ctypes.c_int64 * 2)(0, 255)
    owner = ctypes.c_void_p(ctypes.addressof(arena))
    length, data, capacity = ctypes.c_int64(2), ctypes.c_void_p(owner.value), ctypes.c_int64(2)
    packed = (ctypes.c_void_p * 4)(*(ctypes.addressof(cell) for cell in (owner, length, data, capacity)))
    calls = []

    def release(_packed):
        calls.append(True)
        owner.value = data.value = None
        length.value = capacity.value = 0

    copied = fortran_owned_result.copy_packed_result(contract, indices, packed, release)
    arena[1] = 42
    assert np.array_equal(copied, [0, 255])
    length.value = 1
    with pytest.raises(ValueError):
        fortran_owned_result.copy_packed_result(contract, indices, packed, release)
    assert len(calls) == 2 and length.value == 0 and data.value is None
    parameters[2]["ctypes"] = "c_int64"
    with pytest.raises(ValueError, match="slot type"):
        fortran_owned_result.validate_slot_indices(parameters, contract, 18)


def test_owned_bytes_fortran_project_release(tmp_path, monkeypatch):
    from dataclasses import replace
    from src.compiler.concordance_declarations import SOURCE_OWNED_SEQUENCE_RETURN
    from src.compiler.fortran_c_shell import compile_fortran_module_c_shell, emit_native_c_shell_source
    from src.compiler.project_compilation_product import ProjectCompilationProduct
    from src.compiler.ssa_fortran_backend import FortranEmissionError, emit_module
    from src.compiler.ssa_storage_requirements import public_owned_sequence_returns
    from tests.test_public_owned_sequence_return import lower_owned_tail

    module, outputs, exports = lower_owned_tail()
    name, = exports
    ports, = public_owned_sequence_returns(module, name)
    page = module.metadata["identity_book"].page(SOURCE_OWNED_SEQUENCE_RETURN)
    key = ports.source_cell.row, ports.source_cell.column
    read = page.cell
    fact = read(*key)
    with monkeypatch.context() as changed:
        changed.setattr(page, "cell", lambda row, column: replace(fact, class_cells=fact.class_cells[:-1])
                        if (row, column) == key else read(row, column))
        refused = emit_module(module, outputs=outputs, extra_roots=exports)
        assert any("releases its heap" in item.reason for item in refused.shortfalls)
        assert "owned_sequence_results" not in refused.api.metadata

    emitted = emit_module(module, outputs=outputs, extra_roots=exports)
    assert emitted.complete
    contract = emitted.api.metadata["owned_sequence_results"][name]
    assert contract["ports"] == [ports.data_id, ports.length_id, ports.capacity_id, ports.owner_id, ports.element_dtype]
    with pytest.raises(FortranEmissionError, match="owned sequence result sink"):
        emit_native_c_shell_source(emitted, entrypoint=name)
    built = compile_fortran_module_c_shell(emitted, {}, tmp_path, entrypoint=name, library=True)
    project = ProjectCompilationProduct(tmp_path, {}, {"compress_tail": {
        "native_api": str(built.api_path), "native_library": str(built.executable_path), "native_entrypoint": name}})

    def compress_tail(header, encoded_length, coded_commands, coded_literals):
        return header + encoded_length + coded_commands + coded_literals

    probes = [(b"", b"", b"", b""), (b"\x00\xff", b"\x80", b"abc", b"\x7f"),
              (bytes(range(256)), b"head" * 11, b"Z" * 89, bytes(range(255, -1, -1)))]
    expected = [b"".join(fragments) for fragments in probes]
    caller = project.verify_native_sequence_callable("compress_tail", compress_tail, probes, capacity=256,
                                                     expected_probe_results=expected)
    for _ in range(3):
        assert [caller(*args) for args in probes] == expected
    assert caller.__turing_native_route_counts__["native"] == 12
    assert caller.__turing_native_route_counts__["fallback"] == 0

    # Hold the same packed frame across calls. Its physical pointer/counter
    # cells must remain distinct from the host arrays returned to the caller.
    from src.compiler import runtime_abi
    from src.compiler.ssa_fortran_backend import FortranCoreNative
    core = FortranCoreNative(built.executable_path, emitted.api.entry_point(name), emitted.api)
    feeds = {}
    fragments = dict(zip(("header", "encoded_length", "coded_commands", "coded_literals"), probes[1]))
    table = module.sequence_tables[name]
    for parameter, value_id in module.functions[name].metadata["parameter_names"]:
        fragment = fragments[parameter]
        descriptor = table.sequences[value_id]
        feeds[value_id] = np.frombuffer(fragment, dtype=np.uint8)
        feeds[descriptor.length_address_id] = feeds[descriptor.capacity_value_id] = len(fragment)
    execution = core.prepare_execution(feeds)
    previous = execution.run().buffers[ports.data_id]
    current = execution.run().buffers[ports.data_id]
    assert bytes(previous.tolist()) == bytes(current.tolist()) == expected[1]
    assert not np.shares_memory(previous, current)
    assert all(execution._physical_buffers[value].item() == 0 for value in contract["ports"][:4])
    core._release(execution._pointers)

    def failed_copy(*args):
        raise ValueError("deliberate host copy failure")

    with monkeypatch.context() as changed:
        changed.setattr(runtime_abi, "copy_owned_sequence_results", failed_copy)
        with pytest.raises(ValueError, match="deliberate host copy failure"):
            execution.run()
    assert all(execution._physical_buffers[value].item() == 0 for value in contract["ports"][:4])
    assert bytes(execution.run().buffers[ports.data_id].tolist()) == expected[1]
