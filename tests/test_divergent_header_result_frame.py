"""A return-edge copy consumes the exact frame of its branch's header call."""
from pathlib import Path

import pytest

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _header
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_heap_allocation import project_native_heap_call_contexts
from src.compiler.work_contract import active_contract, scoped_work_contract, with_expansion_policy


def test_divergent_header_return_uses_its_occurrence_frame(monkeypatch, tmp_path):
    source = """def encode(data: bytes, dictionary: bytes) -> bytes:
    if len(data) == 0:
        return _header(0, 0, 0)
    return _header(len(data), 0, 0) + dictionary + data

def root(data: bytes, dictionary: bytes) -> bytes:
    return encode(data, dictionary)
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{"function": "root", "parameter": name, "storage": "span",
                    "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}
                   for name in ("data", "dictionary")],
        "records": {}, "bindings": [],
    })
    with scoped_work_contract(with_expansion_policy(
        active_contract(), dict(inline_depth=0, unroll_depth=0, custom_version_depth=0),
    )):
        module, _, (root,) = lower_ast_source_to_ssa(
            source, "root", name="early_header", extraction_contract=contract,
            python_bindings={"_header": _header},
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    outer, = (r for r in module.call_table[root] if r.resolution == "native_call")
    encode = module.functions[outer.callee_symbol]
    copy_block, copy = next((block, op) for block in encode.blocks.values()
                            for op in block.instrs if "return_edge_source_sequence_id" in op.attributes)
    site = copy.attributes["return_edge_source_sequence_id"]
    headers = [r for r in module.call_table[encode.name] if r.callee_name == "_header"]
    assert len(headers) == 2
    frames = {}
    for header in headers:
        assert header.resolution == "native_call"
        block, call = next((block, op) for block in encode.blocks.values() for op in block.instrs
                           if op.attributes.get("plan_callsite_id") == header.callsite_id and op.op == "Call")
        assert (block is copy_block) == (site == header.callsite_id)
        (returned, _), = header.result_bindings
        descriptor = module.sequence_tables[header.callee_symbol].by_id(returned)
        actuals = dict(zip(call.attributes["callee_input_ids"], call.args, strict=True))
        roles = (*descriptor.column_value_ids, descriptor.length_address_id,
                 descriptor.capacity_value_id, descriptor.heap_owner_value_id)
        frames[header.callsite_id] = [actuals[role] for role in roles]
        for role in (*roles, descriptor.status_address_id):
            assert (role, "caller_storage", actuals[role].id) in header.frame_bindings
    expected = frames.pop(site)
    (other_site, other), = frames.items()
    assert [v.id for v in expected] == [v.id for v in copy.args[-4:]]
    assert {v.id for v in expected}.isdisjoint(v.id for v in other)
    sliced, = (
        op for block in encode.blocks.values() for op in block.instrs
        if op.attributes.get("ssa_sequence_operation") == "append_slice"
        and op.attributes.get("source_sequence_id") == other_site
    )
    assert [v.id for v in sliced.args[-6:-2]] == [v.id for v in other]
    helper = module.functions[sliced.attributes["callee"]]
    assert all(
        op.res.dtype != "unknown" for block in helper.blocks.values()
        for op in block.instrs if op.op == "Load"
    )
    from src.compiler.concordance_declarations import PUBLIC_OWNED_SEQUENCE_RETURN
    from src.compiler.identity_concordance import CorrelationTable
    from src.compiler.source_forwarded_local_bytes import validated_public_return
    from src.compiler.ssa_c_backend import emit_ssa_module_to_c
    from src.compiler.ssa_storage_requirements import public_owned_sequence_returns
    import numpy as np

    assert CorrelationTable._source_eager_bytes_return_findings(module) == []
    ports, = public_owned_sequence_returns(module, root)
    public = module.metadata["identity_book"].latest_ref(
        PUBLIC_OWNED_SEQUENCE_RETURN, (root, ports.data_id),
    )
    assert validated_public_return(module, public) is not None
    artifact = emit_ssa_module_to_c(module, root)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    parameters = dict(module.functions[root].metadata["parameter_names"])
    for data, dictionary in (
        (b"", b""), (b"", b"abc"),
        (b"x", b"abc"), (b"xyz", bytes((0, 255))),
    ):
        execution = artifact.prepare_execution({
            parameters["data"]: np.asarray(list(data), dtype=np.int64),
            parameters["dictionary"]: np.asarray(list(dictionary), dtype=np.int64),
        }).run()
        actual = bytes(int(value) for value in execution.buffers[ports.data_id].reshape(-1))
        expected_bytes = (_header(0, 0, 0) if not data else
                          _header(len(data), 0, 0) + dictionary + data)
        assert actual == expected_bytes, (data, dictionary, actual, expected_bytes, execution.buffers[ports.length_id])

    with monkeypatch.context() as damaged:
        damaged.setattr(copy_block, "instrs", [
            instruction for instruction in copy_block.instrs
            if instruction is not copy
        ])
        assert validated_public_return(module, public) is None
        assert not public_owned_sequence_returns(module, root)

    with monkeypatch.context() as damaged:
        damaged.setattr(sliced, "args", [*sliced.args[:-3], expected[-1], *sliced.args[-2:]])
        with pytest.raises(ValueError, match="conflicts with incumbent ownership"):
            project_native_heap_call_contexts(module.functions)
    with monkeypatch.context() as damaged:
        damaged.setattr(copy, "args", [*copy.args[:-1], other[-1]])
        with pytest.raises(ValueError, match="conflicts with incumbent ownership"):
            project_native_heap_call_contexts(module.functions)
    with monkeypatch.context() as damaged:
        damaged.setitem(copy.attributes, "callee_input_ids", copy.attributes["callee_input_ids"][:-1])
        with pytest.raises(ValueError, match="exact live callee input identities"):
            project_native_heap_call_contexts(module.functions)
